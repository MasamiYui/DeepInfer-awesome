> [← 上一章：DSpark 投机解码与采样](06-dspark-speculative-and-sampling.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 8 章：从读者到贡献者 —— DeepInfer PR 实战指南 →](08-contributing-pr-guide.md)

# 第 7 章：算子与硬件抽象 —— 三合一图捕获、TileLang 与 NVIDIA/Ascend 双平台架构

> **本章阅读时长**：约 25 分钟 · **难度**：★★★ 硬核进阶
>
> **读完你将收获**：
> 1. 掌握 DeepInfer 极具巧思的 **共享单一内存池 + 单流三合一设备图捕获** 以及适配 ZOS 的 **乒乓图计时器**。
> 2. 彻底理解 `tilelang_ops/` 的架构规范：自动导出 `*_tl`、懒加载 JIT、`MappedHostMemoryTensor` 零拷贝主机内存，以及 CUDA vs 昇腾核函数差异。
> 3. 看懂 DeepInfer 如何用一套 Python 代码同时榨干 **NVIDIA SM100** 与 **华为昇腾 950DT**（`platform.py`、零初始化硬件探测 `deep_cluster/`、懒加载补丁 `npu_ops/`、增量编译 `BuildExtensionWithAsc`）。
> 4. 学会用 `examples/benchmark.py` 和 `FlopsEstimator` 跑出专业级 Trace 与 Pareto 曲线。

---

## 7.1 生活类比：把“即兴指挥乐团”变成“一键连播三张黑胶唱片”

Decode 阶段每次前向计算极短（往往只有几毫秒），但整个 40 层 V4.1-Flash + 采样验证 + DFlash 草稿加起来要发射几百上千个微小 GPU/NPU Kernel。如果每步都靠 Python 一行行发指令，CPU 发射延迟本身就能拖慢一半速度！

**CUDA / NPU Graph（设备图捕获）** 就像把一整段演出提前录成一张黑胶唱片——运行期 CPU 只需按一次“播放键”（`graph.replay()`），硬件就会以零发射延迟一口气连跑几百个核。

而 DeepInfer 的独特之处在于：**它一次性录了三张紧密衔接的黑胶唱片，并且全部共用同一个唱盘（单流）和同一块显存池！**

![三合一设备图捕获与 TileLang 双硬件抽象栈](../assets/fig05-three-graphs-tilelang.svg)

---

## 7.2 三合一设备图捕获的四大工程巧思（`deepinfer/worker/*_cuda_graph_runner.py`）

在 `WorkerBase.warm_up_model()` 中，三张图严格按依赖顺序捕获：
1. **`CudaGraphRunner`**（主模型前向）→ 2. `profile_decode_perf()`（如果开 DSpark 变长验证，先用主图测延迟曲线！）→ 3. **`TargetSamplingCudaGraphRunner`**（目标模型采样与投机验证，仅 Driver）→ 4. **`DFlashCudaGraphRunner`**（DFlash 草稿前向，当 `nextn > 0`）。

背后隐藏着四个非常漂亮的工程设计：

1. **逆序分桶 + 共享单内存池（省下巨量显存）**：
   - `build_graph_batch_sizes(max_size, interval)` 生成档位：`1, 2, 4, ... (< interval)`，然后按步长 `interval`（默认 `8`）递增直至 `max_size`。
   - 捕获循环严格按 **`reversed(batch_sizes)` 从最大档位开始录**！最大档位分配完峰值工作空间并创建 `graph_memory_pool = graph.pool()` 后，后续所有小档位以及**第 2、3 张图**全部复用这同一个内存池与同一条 `graph_stream`，直接对输入输出张量做切片视图，既省显存又靠单流顺序天然保证第 2 张图先读 `MTPInfoPool`、第 3 张图后覆写 `MTPInfoPool` 零竞争！
2. **适配 ZOS 的乒乓图计时器（`deepinfer/timer.py` + `csrc/graph_timer/`）**：
   - 普通 CUDA Graph 一旦录完，里面的 `cudaEventRecord` 节点就写死了同一组 Event。如果在 ZOS 异步流水线下，上一步图还没读取完时间，下一步图又重放覆写了同一组 Event，计时就会乱套！
   - NVIDIA 端（`DEEPINFER_ENABLE_CUDAGRAPH_TIMER=1`）使用 `torch.cuda.CUDAGraph(keep_graph=True)` + C++ `GraphHandle` 匹配图内事件节点，每次 `replay()` 时调用 **`flip_event_buffer()` 在两套 Event 组（0 / 1）间乒乓切换**，彻底消除 ZOS 异步读写的竞态！（注：NPU 暂不支持 `keep_graph`。）
3. **不污染统计 + 零拷贝直读直写**：
   - 捕获过程全套在 `@eplb.preserve_statistics()` 下，防止热身污染 MoE 负载统计；
   - `TargetSamplingCudaGraphRunner` 直接通过 UVA / 注册锁页内存直读 CPU 的 `SoMaskBuffer.bitmask`，并用 `MappedHostMemoryTensor` 把最终采样结果直接写进 pinned 主机缓冲，彻底干掉显式 D2H 拷贝！
4. **防挂死的优雅关停顺序（`WorkerBase.stop()`）**：
   - 销毁分布式图和进程组非常容易撞上 PyTorch #115388 的 NCCL/CUDAGraph 析构死锁！DeepInfer 总结出了一条铁血顺序：
     `PG.join_device_groups()` → `dist.barrier()` → `userbuffer.close()` → `PLATFORM.shutdown()`（含昇腾 `finalize_shmem`）→ `dist.barrier()` → `destroy_cuda_graphs()` → `cleanup_shm_broadcast()` → `dist.destroy_process_group()` → Follower 调用 `os._exit(0)`。

---

## 7.3 TileLang 算子体系：一套接口、双端内核、测试同源

打开 `deepinfer/model_executor/layers/tilelang_ops/`，你会爱上它极其清爽的模块化组织：

```text
tilelang_ops/
├── __init__.py               # 刻意保持 0 字节！避免 pytest 收集单文件时触发重型导入副作用
├── ops.py                    # 后端自动分发器：按 PLATFORM.tilelang_ops_backend 扫描 cuda/ 或 asc/，自动导出所有 *_tl 符号
├── lazy.py                   # 猴子补丁 tilelang.jit(mode="lazy")，推迟 TVM/Cython 编译至首次调用
├── mapped_host_memory.py     # MappedHostMemoryTensor：仅在核函数调用边界把 pinned CPU 内存伪装成设备指针
├── conftest.py               # 包内 pytest 插件：xdist worker 自动绑卡 + 非 NVIDIA 缺核自动 skip
├── schedule_mtp_varlen.py    # 公共包装 + 纯 PyTorch 参考实现 (*_ref) + 单测 + @benchmark 全部同文件共置！
├── cuda/                     # ~35 个 NVIDIA GPU TileLang 内核 (T.pdl_sync, T.alloc_reducer, Philox...)
└── asc/                      # ~35 个 华为昇腾 Ascend TileLang 内核 (T.SimtVF/SimdVF, 32KB UB 分块...)
```

### 看看同一个算子在 CUDA 与昇腾上如何“因芯制宜”
以 `schedule_mtp_varlen.py`（DSpark 动态变长调度核）为例：
- **NVIDIA SM100 (`cuda/schedule_mtp_varlen.py`)**：3 个融合 `T.Kernel` 阶段，借助 SM100 的 **`T.pdl_sync()`**（Programmatic Dependent Launch 跨核预热）与 `T.alloc_reducer(..., replication="all")` 做并行排名，再用 256 线程共享内存分块 `T.cumsum` 算前缀和。
- **华为昇腾 950DT (`asc/schedule_mtp_varlen.py`)**：按 `tile_kernels.get_num_vec_cores()` 启动持久化 Vector Core，结合 **`T.SimtVF` + `T.SimdVF`**（向量指令 `S.vcmp`/`S.vcadd`/`S.vselr` 做 6-bit 前缀扫描），严格检查 Unified Buffer 容量断言 `n_seq * nextn * 4 <= 32KB`，并用 `T.ascend_sync_inter_arrive/wait` 做核间同步！

> [!WARNING]
> **`MappedHostMemoryTensor` 使用铁律**：它通过 `as_subclass` 共享 pinned CPU 内存但覆写 `.device` 欺骗 TileLang 启动器直接传主机指针（依赖 CUDA UVA / Ascend `pinned_mem_register:True`）。**绝对只能**在调用 TileLang 内核的一瞬间临时包裹，**绝不能**保存为成员变量或传给普通 PyTorch 算子！

---

## 7.4 双硬件抽象栈：NVIDIA SM100 vs. 华为昇腾 Ascend 950DT

DeepInfer 对双平台的支持不是打补丁式的“到处 `if npu`”，而是从模块导入第一行就建立起来的干净分层：

### 1. Import 阶段“零 CUDA / 零 ACL 初始化”纪律（`deepinfer/__init__.py`）
打开 `deepinfer/__init__.py` 第一行就能看到醒目铁律：**严禁在顶层 `import torch` 或初始化 CUDA/ACL！** 它只做四件极轻的事：
1. 在任何绑核修改前抢先快照 `ALLOWED_CPUS = frozenset(os.sched_getaffinity(0))`；
2. 把 `deepinfer/_so/<accelerator>-<arch>`（例如 `nvidia-x86_64` 与 `ascend-aarch64`）追加进 `__path__`，让双端 `.so` 和平共处同一仓库；
3. 配置基础环境变量（`PYTORCH_NVML_BASED_CUDA_CHECK=1`、`CUDA_SCALE_LAUNCH_QUEUES=4x` 等）；
4. 通过模块 `__getattr__` **懒加载**暴露 `deepinfer.PLATFORM`，把真正初始化驱动推迟到 `CUDA_VISIBLE_DEVICES` / `ASCEND_RT_VISIBLE_DEVICES` 配置完毕之后！

### 2. `PlatformGPU` vs. `PlatformNPU`（`deepinfer/platform.py`）与 `npu_ops` 懒补丁

| 抽象维度 | `PlatformGPU` (NVIDIA SM100) | `PlatformNPU` (Huawei Ascend 950DT) |
| :--- | :--- | :--- |
| **TileLang / 通信后端** | `cuda` / `nccl` (`DEEPINFER_NCCL_NUM_SMS=32`) | `asc` / `hccl` (`HCCL_BUFFSIZE=16`, `TASK_QUEUE_ENABLE=0`) |
| **锁页内存注册** | `cudaHostRegister` / `cudaHostUnregister` | `ctypes` 调 `libascendcl.so` 的 `aclrtHostRegisterV2`，强制 `pinned_mem_register:True` |
| **KV 显存分配** | `cuMemAlloc` + `cuMemcpyBatchAsync` | `aclrtMalloc` **1 GiB 巨页** (`_ACL_HBM_MEM_HUGE1G=10`)，启动时全节点对齐剩余 1G 巨页 |
| **PyTorch 迁移与补丁** | 原生 `torch.cuda` | 屏蔽 HF 版本检测后导入 `torch_npu.contrib.transfer_to_npu` + `deepinfer/npu_ops/patch_imports.py`（零污染 `sys.modules` 的一次式 `from ... import ...` 懒代理，当前拦截 ViT `flash_attn` 转调 `npu_fusion_attention`） |
| **C++/设备编译 (`setup.py`)** | `CUDAExtension` + 链接 stub `libcuda.so` | `BuildExtensionWithAsc`：多进程调用 `bisheng --npu-arch=dav-3510` 编 `.asc`，用 SHA-256 + `-MMD` 传递头文件指纹做增量缓存，并自动剥离 `cce-ld` 不支持的链接参数 |

### 3. 零运行时硬件探测与 NUMA 绑核（`deep_cluster/`）
为了在不触碰 CUDA/ACL 上下文的前提下查清卡数、NUMA 亲和性和 CPU 分区，`deep_cluster/` 直接读 Linux 内核接口：
- NVIDIA 读 `/proc/driver/nvidia/gpus`、`/sys/bus/pci/devices/<bus>/numa_node` 和 `ctypes` NVML；
- 昇腾走 `/dev/davinci_manager` ioctl 与 `/sys/class/ubcore/<udma>/device/numa`；
- `deep_cluster/topology/cpu.py` 把物理核均匀分给每张加速卡，并巧妙地**拆开 SMT 主线程与超线程**：推理主 Worker 和 XGrammar 编译用物理主线程，多模态图像解码池用超线程，互不抢 L1/L2 Cache！
- 更棒的是，所有探测函数都支持注入 `_root: Path` 假目录，天生适合写纯 CPU 单元测试！

---

## 7.5 性能压测、Profile Trace 与 MFU 精确核算

想看自己改的代码到底提速了多少？DeepInfer 自带工业级压测工具 `examples/benchmark.py`（详见 `examples/README.md`）：

```bash
# 标准压测：同时测出稳态 Prefill 吞吐、Decode avg_SPS 与 Decode 吞吐
export WORLD_SIZE=1 RANK=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python examples/benchmark.py --decode_num_requests 64 --context_length 32768 --non_cached_tokens 4096

# 开启 128K 长上下文 + YOCO 紧缩截断
python examples/benchmark.py --decode_num_requests 64 --context_length 131072 --yoco_clip

# 导出无缝头尾拼接的 Prefill(2步) + Decode(3步) Profile Trace（绝不污染稳态测速窗口！）
PROFILE=1 python examples/benchmark.py --decode_num_requests 64
```

**三个非常讲究的压测工程细节**：
1. **Prefill / Decode 阶段解耦**：两条管线互不牵制，通过从一条源序列 `fork` 复用共享前缀 KV，精准构造任意命中率的上下文。
2. **避开 Profiler 残余减速与 LB 抖动**：自动把 Decode Profiler 放在整个流程最末尾（避免 Profiler 退出后 7–11% 的残余减速污染测速），并自动剔除与 MoE LB 统计 `all_gather` 碰撞的毛刺区间！
3. **`FlopsEstimator`（`csrc/engine/flops_estimator.hpp`）**：开启 `log_stats` 时，用 $O(1)$ 闭式公式（`floor_prefix` / `capped_prefix`）精确统计 SWA、压缩 MLA、候选块稀疏索引、MoE、MHC、Engram 和 LM Head 的真实有效 TFLOPs（自动适配 YOCO `compact` 截断！），输出准确的 MFU 遥测指标。

---

## 📝 本章核心速记卡

- **三合一图捕获**：主图 + 采样验证图 + DFlash 草稿图按最大档位逆序捕获，共享单内存池与单流，配合乒乓 `CUDAGraphTimer` 适配 ZOS。
- **TileLang 规范**：`ops.py` 自动扫描 `*_tl`，`lazy.py` 推迟编译，公共文件集齐包装、参考实现、单测与 benchmark。
- **双平台支柱**：`__init__.py` 零提前驱动初始化 + `PlatformGPU`/`PlatformNPU` + `deep_cluster/` 零驱动硬件拓扑探测。

## 🤔 动手思考题（通向 PR 的第一步）

1. 打开 `deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py:411`，看看那句 `# TODO: optimize topk case later`；对比一下 `cuda/fused_sample.py`，你发现昇腾端在 Top-K 分支上有哪些可以借鉴的优化空间？
2. 打开 `deepinfer/npu_ops/patch_imports.py`，短短几十行就实现了一个不污染 `sys.modules`、支持自调用绕过和重复注册报错的懒代理拦截器——你能为它补一套 100% 纯 CPU 的单元测试吗？

---

> [← 上一章：DSpark 投机解码与采样](06-dspark-speculative-and-sampling.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 8 章：从读者到贡献者 —— DeepInfer PR 实战指南 →](08-contributing-pr-guide.md)
