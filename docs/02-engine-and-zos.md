> [← 上一章：初识 DeepInfer](01-overview-and-quickstart.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 3 章：显存精算师 —— KV Cache 与 YOCO →](03-kv-cache-and-yoco.md)

# 第 2 章：请求的一生与零开销调度（ZOS）—— 让 GPU 永不“发呆”的魔法

> **本章阅读时长**：约 25 分钟 · **难度**：★★☆ 进阶
>
> **读完你将收获**：
> 1. 完整追踪一条用户请求从 `LLM.generate()` 进入、穿过 C++20 `Scheduler`、经由无锁 `ShmBroadcast` 下发到多卡 Worker、再从 `RequestOutputPool` 返回的全生命周期。
> 2. 彻底掌握 DeepInfer 最具杀伤力的系统优化之一 —— **零开销异步调度（Zero-Overhead Scheduling, ZOS）**。
> 3. 看懂 C++ 锁顺序、DP 两轮投票、对象池零分配、无锁环形队列和单次打包 NCCL 广播背后的工程细节。

---

## 2.1 一条请求的奇幻漂流：5 站全链路拆解

当你写下短短三行 Python 代码调用 DeepInfer 时，底层的 Python 编排层和 C++20 引擎瞬间就会像精密瑞士手表一样咬合运转起来：

```python
from deepinfer.entrypoints.llm import LLM
from deepinfer.sampling_params import SamplingParams

llm = LLM(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", ...)
outputs = llm.generate(["请介绍一下 DeepInfer。"], SamplingParams(temperature=0.0, max_tokens=128))
```

让我们顺着下面这张全彩架构图，走完这条请求的 5 个关键站点：

![请求的一生与无锁 ShmBroadcast 架构](../assets/fig07-request-lifecycle.svg)

### 第 1 站：`LLM` 入口层（`deepinfer/entrypoints/llm.py`）
- `__init__` 会自动设置 `TOKENIZERS_PARALLELISM=false`（防止多进程 fork 死锁）、关闭冗余统计日志，并通过 `EngineArgs.create_engine_configs()` 计算关键运行期长度上限 `_get_runtime_max_model_len()`（`deepinfer/config.py`）：
  $$\text{runtime\_max\_model\_len} = \text{max\_model\_len} + \text{nextn} + (\text{nextn} + 1 \text{ if ZOS}) + \text{nextn}$$
  > **为什么要多留这么多冗余长度？** 分别覆盖：① 当前步最多 `nextn` 个投机草稿；② ZOS 异步流水线上多出来的那 1 步在途（in-flight）长度；③ DFlash 草稿前向所需的额外窗口！
- `_run_engine()` 循环调用 `llm_engine.step()`，直到 `has_unfinished_requests()` 为 `False`，最后**必须调用一次 `flush_inflight_reqs()`** 把 ZOS 管道里最后一步悬空的输出排干！
- **极易踩坑的对象池细节**：`step()` 返回的其实是一个 `np.ndarray[np.uint64]`，里面装的是 C++ 固定容量对象池 `RequestOutputPool`（`csrc/engine/outputs.hpp`，容量 `10,000`）的裸指针！这些槽位会在**下一步的 `pre_sampler_sync` 里立刻被回收复用**，所以 `LLM._run_engine()` 必须第一时间调用 `RequestOutput.clone(raw_output)` 把数据拷贝出来。

### 第 2 站：`LLMEngine` 总控中心（`deepinfer/engine/llm_engine.py`）
- **初始化阶段**做了四件事：
  1. 启动后台 `MultimodalProcessor` 进程池（如果是视觉语言模型）和 `SOMatcherBuilder` 线程池（结构化输出异步编译）。
  2. `_init_workers()`：CP Rank 0 在当前进程内作为 `driver_worker` 运行，并注入两个回调 `EngineCallbacks(post_process_fn, pre_sampler_sync_fn)`；CP Rank `1 .. cp_size-1` 则通过 `SpawnProcessWithCrashHeader` 启动独立子进程，初始化完毕后调用 `gc.collect(); gc.freeze()` 并进入 `start_slave_worker_loop()` 静待指令。
  3. `_init_cache()`：先做最坏情况显存摸底（`profile_num_available_blocks`），再分配显存池并执行三合一 CUDA/NPU Graph 捕获（详见第 7 章）。
  4. 实例化两套 C++ `BlockManager`（分别管 Paged KV 块与 StateBlock 槽位）、C++ `Scheduler`、`SequenceMetadataPool` 和 `DeferredRelease` 延迟释放器。
- **接单阶段 `add_request()`**：校验 Token 范围、为 Engram 编码 `compressed_prompt_token_ids`、构造 C++ `Sequence`、若有 `so_args` 则异步投递语法编译，最后塞入 `scheduler.add_sequence(seq)`。

### 第 3 站：C++20 `Scheduler` 大脑（`csrc/engine/scheduler.hpp`）
为了把 Python 调度开销降到微秒级，整个 Batch Scheduler 直接用 C++20 编写，内部维护四条队列：
- **`waiting`**：刚到或尚未做完分块 Prefill 的等待队列；
- **`prompted`**：已完成 Prefill（或通过 `fork_seq` 分叉）准备进入 Decode 的队列；
- **`running`**：正在自回归 Decode 的活跃队列；
- **`_prefill_inflight`**：ZOS 模式下**正在 GPU 上飞着的 Prefill 请求**（核心魔法，见下文！）。

执行 `_schedule()` 时，C++ 先**释放 Python GIL**（`py::gil_scoped_release`），再用 `BlockManagerMutexAcquire` 严格按 **`state_manager` → `block_manager`** 的顺序上双锁（`PTHREAD_ERRORCHECK_MUTEX_INITIALIZER_NP` + 20 秒超时保护，彻底杜绝 GIL/互斥锁反转死锁）。

#### 🗳️ 多卡 DP 步型两轮投票协议（`NORMAL` 混合引擎）
在 Data Parallel 集群中，所有 DP Rank 必须同频执行同一种步型（要么全做 Prefill，要么全做 Decode，否则后续 MoE 的 EP All-to-All 通信会直接卡死！）。DeepInfer 设计了一套非常精巧的**两轮投票机制**：
- 每隔 `prefill_attempt_interval`（默认 **70** 步）触发 **ALL 投票点**：只有**所有** DP Rank 都想做 Prefill（显存水位 ≤ 90% 且 `waiting` 队首可调度），全员才切入 Prefill。
- 每隔 `prefill_any_attempt_interval`（默认 **100** 步）触发 **ANY 投票点**：只要**任意一个** DP Rank 想做 Prefill，就全员切入 Prefill（防止某张卡上等待队列饿死）。
- **第二轮防死锁确认**：想做 Prefill 的 Rank 实际尝试 `_schedule_prefill()` 后，再做一次 `MIN` 归约检查是否真的至少有一张卡排出了请求；如果全员都因显存/槽位满而空手而归，立刻优雅回退为 `_schedule_decode()`，绝不陷入 `decode_step = 0` 的死循环！没排到 Prefill 的 Rank 则跑一个轻量空占位步（Placeholder）保持通信同步。

### 第 4 站：超低延迟双平面多卡分发（控制面 + 数据面）
当开启上下文并行（`cp_size > 1`）时，Driver Rank 0 需要把指令和元数据发给所有 Follower Rank。如果用普通的 PyTorch RPC 或多次 `dist.broadcast`，单是 Python 序列化和几十次小张量通信就能吃掉几百微秒！DeepInfer 拆出了两条极致通道：

1. **控制面 —— 无锁 POSIX 共享内存环形队列 `ShmBroadcast`（`csrc/shm_broadcast.cpp`）**
   - 同机多卡下，Rank 0 创建 8 MiB（2 的幂次）的 `/dev/shm/deepinfer_bcst_<pid>_<uuid>`，物理布局极其紧凑：
     `[ Ring Buffer (buf_size 字节) ] [ std::atomic<size_t> head[world_size] ]`
   - **前向唤醒**：Writer 拷完数据（超大消息按 `max_step = buf_size / 2` 分块流水防死锁）后执行 `head[0].store(written, memory_order_release)`；Readers 释放 GIL，使用 x86 `pause` / ARM `yield`（`cpu_relax()`）自旋等待 `head[0].load(memory_order_acquire)`。
   - **反向背压**：Readers 读完更新 `head[rank].store(consumed, memory_order_release)`，Writer 检查所有读指针最小值，确保绝不覆盖慢读者的未读数据。
   - **零残留防泄漏**：所有进程 `mmap` 附着并 `barrier` 后，Rank 0 立刻调用 `shm_unlink`！这样即使进程被 `SIGKILL` 强杀，Linux 内核也会自动回收这 8 MiB 内存；同时 Follower 进程设置了 `PR_SET_PDEATHSIG = SIGKILL`，主进程一挂子进程秒清，绝不留僵尸进程。
2. **数据面 —— 单次打包零拷贝张量广播（`csrc/copy_streams.cpp` + `communication_op.py`）**
   - `copy_streams.h2d_batch()` 在把十几个元数据小张量（≤ 64 KiB）拷贝到 GPU 时，会先把它们按 **256 字节对齐**合并进一块连续的 pinned 暂存区，一次 DMA 拷进**同一块共享显存 Storage**！
   - 随后 `broadcast_tensor_dict()` 中的 `_try_pack_shared_storage()` 检测到它们共用底层 Storage，直接发起**唯一一次 `uint8` `dist.broadcast`** 就把整套元数据张量全发完了！
   - 而在 CUDA Graph Decode 模式下更狠：只需要经 `ShmBroadcast` 发 5 个标量（`is_prompt, type, run_cuda_graph, total_q, num_reqs`），Follower 零拷贝直接重放对应桶大小的图！

---

## 2.2 核心绝活：零开销异步调度（ZOS）如何消灭 GPU 空转气泡？

先打个比方：
- **传统同步模式（`ZOS = 0`）** 就像一位严格串行的厨师长：每炒完一盘菜（`Forward + Sample`），必须把锅停火、等服务员端走品尝打分（`CPU-GPU Sync`）、再手写下一张菜单（`PostProcess + Schedule`），然后才重新点火炒下一盘。结果灶台（昂贵的 SM100 / 950DT）有大把时间都在干烧发呆！
- **DeepInfer 零开销调度（`ZOS = 1`）** 则让服务员和厨师长彻底**错位流水线并行**：当灶台正在猛火炒 **第 $N$ 盘菜** 的同时，前台正好同步核对 **第 $N-1$ 盘菜** 的反馈、顺手洗碗回收餐具（释放池对象 & GC）、并提前把 **第 $N+1$ 盘菜** 的备料单递到灶台边！

来看这张精准对应 `deepinfer/worker/worker.py` 源码的甘特图对比：

![同步调度与 ZOS 零开销异步调度时间轴对比](../assets/fig02-zos-timeline.svg)

### 深入拆解 `Worker.execute_model_step()` 的 4 阶段流水线

打开 `deepinfer/worker/worker.py:89-197`，你会惊叹它的控制流写得像诗一样干净：

```python
# 伪代码浓缩自 deepinfer/worker/worker.py: Worker.execute_model_step()
# 假设此时 CPU 刚调度好第 N 步，而 GPU 上第 N-1 步的 Sample(N-1) 还没跑完！

# 【阶段 1】发射第 N 步前向（全程包裹在 forbid_cuda_sync() 内，严禁任何同步！）
metadata_zos, correction = self._correct_seqlens_qk(seq_metadata_list, scheduler_outputs)
model_output = self.model_runner.execute_main_model(
    ..., metadata_zos=metadata_zos, total_q=total_q
)

# 【阶段 2】趁 GPU 正在猛算 Forward(N)，CPU 并行收尾第 N-1 步！
prev_request_outputs = self._post_process_step(self.prev_step_state)
#   └─ sync(prev.sample_end_evt) → 刷新 CUDAGraphTimer → scheduler.process_outputs(N-1)
#      此刻 C++ Sequence 里的 token、kv 长度、草稿、SO 状态全部更新为最新权威值！

# 【阶段 3】刷新第 N 步采样元数据 + 发射 Sample(N) + 执行清理杂活
if correction is not None:
    correction.ready_evt.synchronize()   # 等待 GPU 算好的 seqlens_q 落入 mapped host 内存
    scheduler_outputs.update_metadata_for_sampling_zos(...)
sampler_output = self.model_runner.execute_sample(...)
self.engine_callbacks.pre_sampler_sync_fn(scheduler_outputs)  # 延迟释放旧块 + 泵送 XGrammar + 定期手动 GC
sample_end_evt = record_event()

# 【阶段 4】保存本步状态，立刻返回第 N-1 步结果，进入第 N+1 步调度！
self.prev_step_state = WorkerStepState(...)
return prev_request_outputs
```

### 🤔 灵魂拷问：第 $N$ 步发射前，CPU 根本不知道第 $N-1$ 步采出了什么 Token、接受了几个草稿，GPU 怎么算得对？！

这正是 ZOS 最拍案叫绝的 **三大“时空错位纠偏”黑科技**（源码位于 `csrc/engine/zos.cpp` 与 `deepinfer/model_executor/input_metadata/prepare_tensor_input_zos.py`）：

1. **秘密武器 ①：CPU 乐观预估 + 显存安全垫（`SequenceScheduleState`）**
   - CPU 在调度第 $N$ 步时，根本不等第 $N-1$ 步结果，而是乐观假设上一步全部猜中（`total_inflight_tokens += nextn + 1`），提前按最大值分配 KV Block，保证显存绝对不会写越界！
   - 同时调用 C++ `prepare_zos_inputs()` 比对当前 batch 和上一步 `prev_seq_metadata_list` 的 `seq_id`，产出一个映射数组 **`remap[i]`**（如果序列 `i` 上一步也在跑，记录它在上一步的下标 `j`；如果是新来的序列，填 `-1`）。

2. **秘密武器 ②：GPU 现场算真实长度 + 现场捞取上一步显存 Token（`ZOS-Fix`）**
   - 在 `Forward(N)` 真正开跑前的几微秒，GPU 流上自动插队跑 3 个极轻量的 TileLang 核：
     - **`compute_seqlens_q_by_confidence_rates`**（开启 DSpark 变长验证时）：直接读取显存里上一步刚产出的 `confidence_rates_gpu[remap[i]]`，现场算出本步每条序列该验几个草稿，**顺手通过 `MappedHostMemoryTensor` 直接零拷贝写进 CPU 的 pinned 内存 `seqlens_q_cpu`**，并打下 `ready_evt`！
     - **`compute_seqlens_k_zos`**：直接在显存里扣掉上一步没被接受的草稿数：
       $$\text{seqlens\_k}[i] \mathrel{-}= (\text{nextn} - \text{prev\_num\_accepted\_tokens}[\text{remap}[i]])$$
       一秒钟把乐观预估长度修正为 100% 精确长度！
     - **`gather_input_ids_zos`**（以及 `gather_engram_tokens_zos`）：对于老序列（`remap[i] >= 0`），直接从显存里的 `prev_sampled_token_ids` + `prev_predict_token_ids` 捞出本步输入 Token；对于新序列（`remap[i] == -1`），才读 CPU 传来的 `fresh_input_ids`！

3. **秘密武器 ③：Prefill 也能无缝重叠！（`_schedule_zos_prologue`）**
   - 很多人以为异步调度只能加速 Decode，其实 DeepInfer 连 **Prefill（含分块 Chunked Prefill）** 都做了重叠！
   - 当第 $N-1$ 步是 Prefill 时，它被放进 `_prefill_inflight`。还没等它后处理完成，第 $N$ 步的 `Scheduler::schedule()` 开头就会调用 `_schedule_zos_prologue()`（`scheduler.hpp:926-956`）：
     - 如果上一步只是**中间分块**，直接把它推回 `waiting.push_front()`，下一步立刻接着算下一块！
     - 如果上一步是**最后一块**，直接把它推进 `running`（并填好占位草稿槽），下一步就能无缝衔接第一个 Decode Step，由 `gather_input_ids_zos` 直接从 GPU 显存接走 Prefill 采出的首 Token！
   - **安全护栏**：如果你要 `abort_request()` 中止一个正飞在 `_prefill_inflight` 里的请求，`LLMEngine.abort_request()` 会**强制先调 `flush_inflight_reqs()`** 等它的 KV 写入落停，绝不提前释放显存引发越界踩踏！

---

## 2.3 魔鬼藏在细节里：DeepInfer 如何管住 Python GC 和隐式同步？

在追求亚毫秒级单步延迟时，Python 有两个臭名昭著的“性能刺客”：

1. **刺客一：随机爆发的 Python 垃圾回收（GC Pause）**
   - **解法**（`deepinfer/worker/base.py`）：`WorkerBase.__init__` 一上来就 `gc.disable()` 禁用自动 GC！Follower 进程初始化完甚至直接 `gc.freeze()` 冻结常驻对象；Driver 则在 `pre_sampler_sync`（此时 GPU 正在忙活！）里每隔 `DEEPINFER_GC_INTERVAL_STEP`（默认 1000 步；纯 Decode 引擎 10000 步）才悄悄手动 `gc.collect()` 一次，把 GC 停顿彻底藏进 GPU 计算时间里！
2. **刺客二：不小心写出的 `.item()` / `.cpu()` 隐式同步**
   - **解法**（`deepinfer/utils.py` + `tests/test_cuda_sync_guards.py`）：`ModelRunner.execute_main_model()` 和 `execute_sample()` 全程运行在 `with forbid_cuda_sync():` 守卫下！底层通过多线程安全的 `_SyncDebugArbiter` 控制 PyTorch 的 `sync_debug_mode="error"`——只要有贡献者在热路径偷偷写了一句会阻塞 CPU-GPU 的操作，程序当场报错现形！

---

## 📝 本章核心速记卡

- **5 站全链路**：`LLM`（必调 `clone()`）→ `LLMEngine`（异步池 + `DeferredRelease`）→ C++ `Scheduler`（释放 GIL + 顺序双锁 + 两轮 DP 投票）→ `ShmBroadcast` + 单次打包 NCCL → `Worker` & `ModelRunner`。
- **ZOS 四字诀**：**乐观预留、GPU 纠偏、错位后处理、零拷贝回写**。
- **工程洁癖**：禁用自动 GC、`SequenceMetadataPool` placement-new 零堆分配、`forbid_cuda_sync()` 热路径零同步守卫。

## 🤔 动手思考题（通向 PR 的第一步）

1. 在 `csrc/shm_broadcast.cpp` 里，为什么 Writer 的分块上限 `max_step_` 设为 `buf_size / 2` 而不是 `buf_size`？（提示：想想如果单条消息刚好等于 `buf_size`，而读者要等整条收完才更新 `head[rank]` 会发生什么？）
2. 去 `deepinfer/utils.py` 看看 `_SyncDebugArbiter` 的多线程裁决规则：如果主线程在 `forbid_cuda_sync()` 里，而此时后台线程进入了 `allow_cuda_sync()`，全局模式应该是什么？为什么不能简单用 `old = get(); set(...); restore(old)`？

---

> [← 上一章：初识 DeepInfer](01-overview-and-quickstart.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 3 章：显存精算师 —— KV Cache 与 YOCO →](03-kv-cache-and-yoco.md)
