> [← 上一章：请求的一生与零开销调度](02-engine-and-zos.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 4 章：解剖 DeepSeek-V4.1-Flash →](04-v41-architecture-attention-mhc-engram.md)

# 第 3 章：显存精算师 —— Paged KV、StateBlock 与 YOCO 有界重放

> **本章阅读时长**：约 25 分钟 · **难度**：★★☆ 进阶
>
> **读完你将收获**：
> 1. 看懂 DeepSeek-V4.1-Flash 如何用 **FP4 + C2 压缩 + 跨层共享** 把长上下文 KV Cache 压榨到极致。
> 2. 彻底分清 DeepInfer 的两套显存池：**`gpu_blocks`（Paged KV 块）** 与 **`gpu_states`（StateBlock 环形槽）**。
> 3. 掌握 C++ `FifoBlockAllocator` vs `BuddyBlockAllocator`、延迟写时拷贝（COW `fork_seq`）与抢占策略。
> 4. 搞懂 **YOCO（You Only Cache Once）有界重放** 的 `mask` 与 `compact` 模式——为什么它能把 Prefill 计算量砍掉近一半，还能保证逐位等价！

---

## 3.1 生活类比：图书馆的“缩微胶片档案柜”与“桌面便利贴”

如果一个用户甩来 128K Token 的超长对话，传统 Transformer 就像每读一页书就把整页彩色高清复印下来塞进书架，几条并发就能把 HBM 显存撑爆。

DeepInfer 的显存管理则像一位极度克制的**图书馆精算师**，它把记忆明确分成两类：

1. **📚 长期压缩档案 —— `gpu_blocks`（Paged KV Cache）**：
   - 把远距离历史信息经过 **MLA 低秩压缩 + C2 两合一门控压缩 + Per-16 FP4 量化**，变成极度袖珍的“缩微胶片”，按每块 **128 Tokens** 分页存放，不仅省显存，还能轻松存入 3FS 存储集群保留 72 小时以上！
2. **📝 近期桌面便利贴 —— `gpu_states`（StateBlock）**：
   - 模型还需要精细关注“刚刚说过的最近 128 个词”（Sliding Window Attention，SWA 滑动窗口）。这部分信息就像贴在桌面上的**环形便利贴**，只保留最新的一个窗口，每写一个新词就覆盖最老的一格，不进分页块池，而是每条活跃序列独占一个固定槽位！

先看这张全彩显存与 YOCO 全景图，把所有数字印在脑海里：

![显存布局全景：Paged KV、StateBlock 与 YOCO 有界重放](../assets/fig03-kv-stateblock-yoco.svg)

---

## 3.2 字节级剖析 `CacheEngine`：每一字节都不浪费

打开 `deepinfer/worker/cache_engine.py`，你会发现 DeepInfer 并没有为每一层分别调用 PyTorch `torch.empty()`（那样会产生大量碎片且难以整块传输），而是直接通过 `deepinfer._C.cuda_utils.alloc_tensor()` 调用底层 **`cuMemAlloc`**（NVIDIA）或 **`aclrtMalloc(..., ACL_MEM_MALLOC_HUGE1G_ONLY)`**（昇腾 1 GiB 巨页！）一次性申请两块巨大的扁平 `uint8` 显存，再自己做指针切片（View）：

### ① `gpu_blocks`：扁平 Paged KV 显存池（`KVCacheManager`）

整块形状为 `[num_gpu_blocks, bytes_per_block]`，其中：
- **Block 0 永久保留作 Padding 哑块**（所有合法分配范围是 `[1, num_blocks - 1]`），专供 CUDA Graph 补齐行和空占位序列安全读写，绝不会污染真实请求！
- **每 Token 极低字节预算**（`v4_modules/cache_common.py`、`doc/inference_deployment_qa.md`）：

| 缓存张量 | 存储位置 | 量化格式与排布 | 每 Token 字节数 | 说明 |
| :--- | :--- | :--- | :---: | :--- |
| **`ca_cache`**（主压缩 KV） | `gpu_blocks` | Per-16 FP4 (`e2m1` 256B + `e4m3` Scale 32B，Token 交错) | **288 B** | 类似 NVFP4 但无全局 Scale；MXFP8 模式下为 528 B |
| **`ica_cache`**（稀疏索引 K） | `gpu_blocks` | MXFP4 (`128` 维：`64B e2m1 + 4B ue8m0`) | **68 B** | 供 DeepSelect / MQA Indexer 做高速稀疏打分 |
| **`swa_cache`**（滑动窗口 KV） | `gpu_states` | MXFP8 (`512B e4m3 + 16B ue8m0`) | **528 B** | 保存在 `StateBlock` 环形缓冲区内 |

- **C2 压缩减半**：当层的 `kv_compress_ratio == 2` 时，每 2 个连续 Token 合并成 1 个压缩 KV 槽，因此一个 128-Token 逻辑块实际只占 **64 个物理压缩槽**！
- **跨层零拷贝别名**：如果两层共享主 KV 或索引 K（`SharedLayerTopology`，第 4 章详解），`KVCacheManager.process()` 会直接复用源层的张量 View，**偏移指针 `_kv_offset` 一字节都不往前走**！
- **硬件友好对齐**：层内切片按 **32 B** 对齐；整块步长 `bytes_per_block` 按 `lcm(128, bytes_per_token)` 对齐，满足 DeepGEMM 对 128B 索引对齐的硬要求。

### ② `gpu_states`：神奇的“低地址落盘、高地址丢弃” `StateBlock`

每条活跃序列分配一个固定大小的 `StateBlock`（总槽位数 `int(max_num_seqs * DEEPINFER_NUM_STATE_SLOTS_RATIO) + 1`，默认倍率 `1.2`），内部按地址**从低到高严格切成两半**：

1. **低地址 — Stored Region（持久化区）**：
   - 存放**前 20 层 Encoder 的 SWA 环形缓存**。
   - **精妙的 134 槽设计**：SWA 窗口是 128 个 Token，但投机解码最多可能越界 5 个 Token，因此环形缓冲区多留了 **6 个冗余槽位**（$128 + 6 = 134$）。
   - 精确大小：`state_size_to_disk = 20 层 × 134 槽 × 528 B = 1,415,040 B`（约 **1.35 MiB / 序列**）。
   - 落盘/存到宿主机内存时，**只需简单截取前缀 `[:state_size_to_disk]`**，无需任何二次重组！
   - 仅在 `KVSTORE_GRAIN = 128` 的整数倍位置打快照（Decode 期间在显存单独开一块 Replica 拷贝区，每跨过一个 128 边界就顺手备份一份，请求结束时直接取最新备份）。
2. **高地址 — Dropped Region（可丢弃区，仅在 P→D 阶段传输）**：
   - 存放**后 20 层 YOCO Consumer 的 SWA 环形缓存**（跨请求时靠有界重放秒速重建，根本不用存！）+ **C2 压缩边界的 FP32 环形累加态** `ca_state / ica_state`（用于跨分块 Prefill 或投机回溯时衔接未凑成对的奇数尾部 Token；而在 128 边界处压缩窗天然对齐，所以落盘根本不需要它！）。

---

## 3.3 C++20 块分配器、延迟 COW 与抢占机制

`LLMEngine` 维护两个独立的 C++ `BlockManager`（`csrc/engine/block_manager.hpp`）：一个管 `gpu_blocks`，一个管 `gpu_states`。

### 两种块分配器：`freelist` vs. `buddy`（`csrc/engine/block_allocator.cpp`）
通过 `DEEPINFER_KV_BLOCK_ALLOCATOR` 切换：
- **`FifoBlockAllocator`（`"freelist"`，默认）**：数组实现的侵入式单向链表 `_next[n]`（`1 → 2 → ... → n-1 → 0`），分配与释放都是绝对的 $O(1)$，零动态堆分配。
- **`BuddyBlockAllocator`（`"buddy"`）**：经典的**二叉伙伴系统**！维护 `_num_orders = bit_width(n - 1)` 级循环双向空闲链表。`allocate_next(last)` 会优先尝试分配紧挨着的 **`last + 1`**，释放时自动通过 `buddy = block_id ^ (1 << order)` 向上合并成连续大块——大幅提升 KV 读取的显存连续性与带宽局部性！

### 延迟写时拷贝（COW：`Scheduler::fork_seq`）
当基准测试（如 `examples/benchmark.py`）或共享前缀采样从一条源序列分叉出 $N$ 条子序列时：
1. `fork_seq()` 并不立刻拷贝显存！它只是把父序列的 `block_table` 和 `state_id` 的引用计数 `ref_counts_[]` 全部 **+1（Pin 住）**。
2. 直到子序列真正被调度上卡写入新 Token 时，调度器才按需触发懒拷贝：
   - 克隆一个新的 `state_id`（记录进 `clone_states`）；
   - 仅对未填满 128 Token 的**最后一个尾巴块**申请新块并加入 `clone_blocks`，前面的整块继续只读共享！
3. `LLMEngine.step()` 调用 `clone_and_zero_states_and_blocks()`，在 CUDA 13+ 上直接用 **`cuMemcpyBatchAsync`** 一次性批量提交所有 D2D 拷贝，并把旧源 ID 交给 `DeferredRelease` 等 `clone_done_evt` 完成后再安全 `unpin_blocks()`！

### 显存不足时的抢占逻辑（源码防踩坑提示！）
在 `_schedule_decode()`（`csrc/engine/scheduler.hpp:666-690`）中，当 `block_manager` 分配不出新块时：
- 调度器将 `running` 按 `output_len` **降序**排列，**从后往前**优先保住输出短的序列，**从前往后**抢占淘汰 **`output_len` 最长的序列**（直接标记为 `FINISHED_PREEMPTED` 并释放资源，因为当前配置强制要求 `stop_preempted_request == True`）。
> [!NOTE]
> **源码阅读彩蛋**：`scheduler.hpp:601` 处的旧注释写着“优先抢占 output 最短”，但实际代码第 669 & 675 行排序和取淘汰者 `running[l]` 抢占的是 **`output_len` 最长**的序列（与 `sequence.hpp:56` 一致）——这类文档/注释与实现的小偏差，本身就是极好的观察切入点！

---

## 3.4 压轴大招：YOCO（You Only Cache Once）与 Decoder SWA 有界重放

这是 DeepSeek-V4.1-Flash 最惊艳的架构与引擎联合优化之一！

### 为什么 Prefill 可以凭空砍掉近一半计算量？
DeepSeek-V4.1-Flash 一共有 **40 层**，分为上下两半（`hugging_face/config.py:_n_prefill_layer`）：
- **前 20 层（Layer 0..19）— Encoder 层**：正常逐层计算完整上下文。
- **后 20 层（Layer 20..39）— Decoder（YOCO Consumer）层**：它们的主压缩 KV（`ca_cache`）**全部直接从第 20 层入口的共享隐藏状态 `shared_hidden` 投影出来**，不再依赖前面几万个 Token 在后 20 层里一层层传上去！

那后 20 层在 Prefill 阶段还缺什么才能开始 Decode 呢？**只缺后 20 层各自的 SWA 滑动窗口 KV（窗口大小 128）！**
- 如果用**朴素精确重算**：第 39 层看最后 128 个词，需要第 38 层最后 256 个词……层层倒推 20 层，一共得重算末尾 $20 \times 128 = \mathbf{2,560}$ 个 Token！
- DeepInfer 的解法叫做 **Decoder SWA 有界重放（Bounded Replay）**：
  - 在后 20 层里，**直接截断只重放末尾 `K = 140` 个 Token**（`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`，必须满足 $K \ge W(128) + \text{max\_backtracking}(12)$），并把窗口内查询位置 $i$ 的可见键范围截断为 $[\max(s, i - 127), i]$！
  - 于是重建成本瞬间变成了**与上下文长度无关、与层数无关的常数**，把长文本 Prefill 的总计算量直接**砍掉将近一半**！

### `mask` 模式 vs. `compact` 模式：怎么证明裁剪后一丝不差？

打开 `csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:143-387` 与 `deepinfer/model_executor/input_metadata/yoco.py`，DeepInfer 提供了三种截断模式（`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE`）：

| 模式 | 行为机制 | 核心用途 |
| :--- | :--- | :--- |
| **`off`** | 关闭截断，后 20 层跑完整序列 | 传统全量基线 |
| **`mask`** | **不删行**，仍跑完整 `total_q` 行，但把前 $L - K$ 行的 SWA 索引掩码全置为 `-1` | 数值精度对拍的“黄金参照物” |
| **`compact`** | **物理紧缩丢弃前 $L - K$ 行**！在 Layer 20 边界执行 `compact_yoco_boundary`：<br>1. 先把未紧缩的 `consumer_full_hidden` 存进 `cross_layer_runtime`，供后 20 层 KV-Source 调用 `_store_yoco_full_kv()` 写入全量上下文的主 KV 和索引 K；<br>2. 把 `hidden_states`、MHC 延迟态、稀疏索引全紧缩为尾段 140 行，后续 Q 投影、SWA 注意力、MoE 全只在 140 行上飞奔！ | **生产默认极速模式（提速近 2×）** |

> [!TIP]
> **极优雅的边角处理**：如果分块 Prefill 的某一个中间块完全落在最后 140 Token 之前怎么办？`prepare_tensor_input_v4.cpp:252` 会巧妙地保留 **1 个占位行**（`clip_prefix = clamp(..., 0, q_len - 1)`）以保证 Sampler 索引不越界，但把它对应的 `yoco_consumer_slot_mapping_store_swa` 设为 `-1`，确保绝不污染 SWA 环形缓存！

### `BlockLoadPlan`：把零散分页与环形回绕抽象成统一加载计划
Prefill 做 Attention 时，需要把不连续的 Paged KV 和回绕的 SWA 环形历史搬成连续缓冲。C++ `BlockLoadPlanBuilder`（`csrc/engine/input_metadata/block_load_plan.cpp`）用仅 4 个 `int32` 的段描述符 `{src_block_id, src_begin, src_end, dst_offset}` 统一了三种源：
1. `append_zero_fill`（`src_block_id = -1`，填零）；
2. `append_paged_range`（遍历物理页表生成 `load_segments_ca`）；
3. `append_ring_range`（跨越环形末尾最多拆成 2 段，生成 `load_segments_swa`，每条序列最多 3 段！）。
最后交由 TileLang `load_paged_kv_cache` 一次拉齐并现场反量化为 BF16！

### 🔬 亲自上手：10 秒单卡验证 YOCO `mask` 与 `compact` 等价性！
DeepInfer 自带两级 YOCO 验证工具（`examples/yoco/yoco_equiv.py`）：

```bash
# L1 元数据等价验证：单卡、无需加载权重、几秒钟跑完！
# 逐元素比对 SWA pivots、可见键集合、写回槽位和压缩键范围
python examples/yoco/yoco_equiv.py mask-compact --keep-tokens 140 --window 128

# L2 端到端对拍（8卡+真实权重）：逐元素比对 logprob、top-K 以及 DFlash 置信度
examples/yoco/run_yoco_equiv_l2.sh --model_name /path/to/compatible-v41-hf --mtp 5 --ep 8 --cp 1
```

---

## 📝 本章核心速记卡

- **双显存池分工**：`gpu_blocks` 存 FP4 主 KV (`288B`) + MXFP4 索引 K (`68B`)，Block 0 作哑块；`gpu_states` (`StateBlock`) 低地址存 20 层 Encoder SWA (`1.41MB` 落盘区)，高地址存 20 层 Consumer SWA + C2 FP32 边界环（丢弃区）。
- **YOCO 核心公式**：`compact` 模式用 `consumer_full_hidden` 写全量 KV，而 Q/SWA/MoE 只算尾段 `140` Token，与 `mask` 模式共享同一份 `yoco_swa_visibility()` 保证数学逐位等价。
- **工程护栏**：`window_size + max_backtracking_tokens <= yoco_prefill_keep_tokens` 在 `ModelRunner.load_model()` 启动期就会强制校验！

## 🤔 动手思考题（通向 PR 的第一步）

1. 打开 `tests/unit/test_yoco_boundary.py`，看看它如何在**纯 CPU、无权重**的环境下，单测验证 YOCO `compact` 与 Mirror-CP 联合运行时的边界重排正确性？
2. 当发生 **Encoder SWA 缓存未命中、但 Paged Block KV 命中** 时（见 `doc/inference_deployment_qa.md:239-245`），为什么只需回退 1 个 128-Token 块重算 SWA，而不需要覆写 Block KV？这对应源码里的哪个字段？（提示：搜索 `swa_valid_start`！）

---

> [← 上一章：请求的一生与零开销调度](02-engine-and-zos.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 4 章：解剖 DeepSeek-V4.1-Flash →](04-v41-architecture-attention-mhc-engram.md)
