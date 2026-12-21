> [← 上一章：解剖 DeepSeek-V4.1-Flash](04-v41-architecture-attention-mhc-engram.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 6 章：DSpark 投机解码、结构化输出与确定性采样 →](06-dspark-speculative-and-sampling.md)

# 第 5 章：百卡协同与动态平衡 —— Wide-EP、Mega MoE 与 EPLB 在线洗牌

> **本章阅读时长**：约 25 分钟 · **难度**：★★★ 硬核进阶
>
> **读完你将收获**：
> 1. 用“算术强度”一针见血搞懂为什么 **Prefill 用小 EP（2–8）、Decode 用宽 EP（64–128）**，以及为什么不用 TP。
> 2. 看透 **Mega MoE** 如何把 Dispatch + FP8×FP4 分组矩阵乘 + SwiGLU + 共享专家 + Combine 融合成单一大核，以及双模态 `bf16_mega_gate` 的奥秘。
> 3. 深入 **EPLB（Expert-Parallel Load Balancer）** 源码：CUDA Graph 统计采集 → 两阶段共激活感知 TileLang 策略 → 仅占 1 层显存的 NVLink `symm_mem` 与昇腾 `ACLSHMEM` UDMA 在线权重热洗牌！

---

## 5.1 生活类比：节假日高速收费站的“潮汐车道”

DeepSeek-V4.1-Flash 拥有高达 **384 个逻辑路由专家**（再加上共享专家）。如果把它们平均分到 64 张卡（Wide-EP64），理想状态下每张卡只管 6 个专家，大家齐头并进。

但真实世界里，用户的提问是有明显“热门偏向”的——比如写代码和数学推理时，可能 40% 的 Token 都疯狂涌向 **7 号专家**！结果就像高速收费站：1 号窗口排起十公里长龙（GPU 1 满头大汗），旁边 63 个窗口空无一人（其他 63 张卡全部干等着做同步 Barrier）——**木桶效应瞬间把百卡超节点拖垮**！

怎么破？DeepInfer 的答案就是给收费站装上 **智能潮汐车道 + 热复制专家（EPLB）**：给每张卡多预留几个“弹性工位”（冗余专家槽），实时统计过去几百步谁最火爆，然后**把最火爆的 7 号专家直接复制出 `#7A`、`#7B` 多个分身，通过超高速 NVLink / UDMA 实时洗牌搬到空闲卡上**！

![EPLB 专家并行动态负载均衡全彩示意图](../assets/eplb-wide-ep.jpg)

---

## 5.2 并行哲学：为什么 Decode 死磕 Wide-EP64–128，却不用 TP？

很多刚接触推理框架的读者会好奇：传统框架（比如早期 vLLM）动辄开 TP=8，为什么 DeepInfer 在 `doc/inference_deployment_qa.md` 里明确说 **“TP 暂不使用，Prefill 用 EP2–8，Decode 用 Wide-EP64–128”**？

用**算术强度（Arithmetic Intensity = 计算量 / 显存搬运量）**算一笔账就豁然开朗：

1. **为什么不用 TP（张量并行）？**
   - TP 切的是每一层的权重矩阵，每层 Attention 和 FFN 都要做昂贵的 `AllReduce` 通信。只要模型显存装得下、延迟达标，TP 的通信开销是纯负收益！
2. **为什么 Prefill 用尽可能小的 EP/DP（2~8）？**
   - Prefill 一次处理几万个输入 Token，哪怕只有 EP4，分到每个专家头上的 Token 数也足够塞满 Tensor Core。把 EP 保持在能放下显存的最小值，既能减少 All-to-All 通信流量，又天然更容易负载均衡。
3. **为什么 Decode 必须上 Wide-EP64–128？**
   - Decode 阶段每条请求每步只出 1~6 个 Token，如果不扩宽 EP，每张卡要存几百个专家权重，每次矩阵乘都严重卡死在 **HBM 显存带宽墙** 上（搬运一整份权重只算了 2 个 Token，极度亏本！）。
   - 拉宽到 **EP64 / DP64** 后，每张卡负责的物理专家锐减到仅 **7 个**（例如 384 逻辑 + 64 冗余 = 448 物理 ÷ 64 = 7 专家/卡），显存搬运量骤降，同时整个超节点汇聚了 **64 倍的全局 Batch**，把每个专家的算术强度猛拉上来，TPS 吞吐飙升！
   - **但为什么超过 EP32 后性能边际收益可能放缓？** 一旦跨过带宽墙不再 memory-bound，更大的 EP 会引入额外的同步通信开销；此外超节点内若多个任务共享 NVLink 会互相干扰，因此官方建议**整台超节点独占给单个 Wide-EP 组**。

---

## 5.3 Mega MoE vs. Unfused Wide-EP（`v4_modules/moe.py` & `mlp.py`）

打开 `deepinfer/model_executor/models/v4_modules/moe.py` 和 `mlp.py`，看看一个 MoE 层内部藏着哪些精细设计：

### 1. 双模态融合路由门控：`TopKGate` → `deep_gemm.bf16_mega_gate`
- **多模态独立偏置**：文本 Token 和图像 Token 的激活分布截然不同！因此路由门控维护两套独立的 FP32 负载均衡偏置——`e_score_correction_bias`（文本）和 `e_score_correction_bias_vl`（视觉），在核内根据 `images_seq_mask` 按 Token 动态切换！
- **单核融合路由 + EPLB 映射**：使用 `sqrtsoftplus` 打分与 `noaux_tc` Top-K 路由，**顺手在同一个核内完成逻辑专家 ID 到冗余物理专家 ID 的随机/均衡映射**（读取 `to_physical_map`、`logical_count`），并把结果直接写进 `sym_buffer.topk_idx / topk_weights`！

### 2. 两条执行通路：尺度域内全融合 vs. 跨域重叠回退

| 执行通路 | 触发条件 | 核心实现与优化绝技 |
| :--- | :--- | :--- |
| **🔥 Mega MoE（主力极速通路）** | `PG.is_within_nvl_domain(ep_group)`（处于同一 NVLink / UB 超节点域内） | 1. 启动时用 `transform_weights_for_mega_moe` 重排 MXFP4 权重；<br>2. 由最大 MoE 规格分配共享 `deep_gemm.SymmBuffer`（DFlash 的小 MoE 直接以 `base=` 复用，零额外显存）；<br>3. 上游 `mega_mhc` **零拷贝**将 FP8 激活直接写入 `SymmBuffer`；<br>4. 一声令下执行 **`deep_gemm.fp8_fp4_mega_moe`**，把 **Dispatch + FP8×FP4 分组 GEMM + SwiGLU + 共享专家 + Combine + 累计专家计数 (`expert_count`)** 全熔成一颗超级持久核！（昇腾 Decode 端自动传入 `low_latency=True`） |
| **🛰️ Unfused Wide-EP（跨域回退）** | 跨出单一 scale-up 域 | 基于 `deep_ep.EPBuffer(allow_hybrid_mode=True)`：<br>1. `ep_buffer.dispatch(..., defer_epilogue=True)` → `m_grouped_fp8_fp4_gemm_nt_contiguous` → `swiglu_forward_and_per_token_cast` → 第二次分组 GEMM；<br>2. **SM 切分计算通信重叠**：用 `limit_num_sms(DEEPINFER_USERBUFFER_COMM_SMS)` 把 SM 划分成两组，**让共享专家 `shared_forward` 和 `ep_buffer.combine` 同时并行**，再通过 `combine(..., bias=shared_out)` 原地融合相加！ |

---

## 5.4 深入 EPLB 三部曲：采集 → 策略规划 → 在线热洗牌

源码位于 `deepinfer/model_executor/eplb/`（`__init__.py`, `policy.py`, `shuffle.py`, `shuffle_ops.py`）和 `csrc/eplb/asc/udma_copy.{cpp,asc}`。最令人赞叹的是：**它不仅平衡主干 40 层的 MoE，还通过 `ExpertLoadBalancerManager` 按布局分组，把 DFlash 草稿模型里尺寸不同的小 MoE 也顺手独立做了负载均衡！**

### 第 1 步：无痛采集 —— 捕获在 CUDA Graph 内部的环形统计窗
- 每次 `fp8_fp4_mega_moe` 跑完，都会顺便把本地各物理专家收到的 Token 数累加进 `expert_count`。
- 在 Decode 的最后一层 MoE（`_finish_decode_step`），TileLang 算子 **`update_eplb_step`** 直接在 **CUDA Graph 内部** 把计数写入定长环形历史窗 `_expert_count_window`——完全不打断图执行！
- **冷启动加速**：首次专家重排会在 `interval // 4` 步提前触发，快速消除冷启动偏斜；热身和 CUDA Graph 捕获阶段则由 `@eplb.preserve_statistics()` 装饰器保护，防止假数据污染真实流量统计！
- **生产黄金配置**（`doc/inference_deployment_qa.md:127-131`）：
  - **Prefill**：每卡起配 4 个冗余专家，100 步统计窗，每 1,000 步重排一次 → 实测不均衡度 `moe_lb`（最慢卡 / 平均负载）= **1.045 ~ 1.074**！
  - **Decode (EP64)**：每卡起配 1 个冗余专家（向上对齐 `ep_size` 后每卡 7 个专家），1,000 步统计窗，每 10,000 步重排一次 → 实测 `moe_lb` = **1.090**！

### 第 2 步：两阶段共激活感知 TileLang 规划（`eplb/policy.py` + `tilelang_ops/eplb_schedule.py`）
很多朴素的负载均衡只看“过去 1000 步的平均负载”，但忽略了一个致命问题：**如果专家 A 和专家 B 平均负载都不高，却总在同一批请求里“同时被激活”（共激活 Co-activation），把它们放同一张卡就会频繁尖峰爆炸！**

DeepInfer 的分布式两阶段策略直接在 GPU/NPU 上用 TileLang 算子毫秒级求得近乎完美的排布：
1. **省显存的分布式聚合**：`_aggregate_local_history` 把第 $l$ 层的历史统计归约到第 $l \bmod \text{ep\_size}$ 张卡上，只复用一块 `[H, E]` 临时缓冲（避免整机 `[H, L, E]` 显存爆炸）。
2. **阶段一 · 逐布峰值贪心复制（`eplb_replicate`）**：
   - 调用 `eplb_replicate_gain_tl` + `eplb_replicate_apply_tl`，把每个冗余名额逐个分给能最大程度压低**全历史每步最大单专家负载之和**的逻辑专家：
     $$\min \sum_{t=1}^{H} \max_{e} \frac{\text{tokens}[t, e]}{\text{count}[e]}$$
3. **阶段二 · 共激活感知批量贪心放置（`eplb_batch_greedy`）**：
   - 把所有物理副本按平均负载降序排列，调用 `eplb_batch_greedy_score_tl` / `place_tl`，逐个放进还有空位的 Rank，直接最小化**整段历史每一步最慢 Rank 的负载之和**：
     $$\min \sum_{t=1}^{H} \max_{r} \sum_{e \in r} \text{load}[e, t]$$
   - 天然躲开共激活热点碰撞！最后全员一次 `dist.all_gather_into_tensor` 汇合全部层的最新映射表。

### 第 3 步：仅占 1 层显存的在线权重热洗牌（`shuffle.py` & `shuffle_ops.py`）
算出新排布后，怎么把几十 GB 的专家权重在不停机的情况下瞬间腾挪到位？如果先申请一整份模型拷贝，显存早就 OOM 了！

DeepInfer 的 **`shuffle.py`** 采用极其优雅的**逐层原地洗牌（1-Layer Mirror Buffer）**：
- 先 `torch.cuda.empty_cache()`，**只申请单层（1 Layer）大小的镜像缓冲**，40 层轮流复用！
- 每层由 `_IntranodePlan.prepare` 精确规划三步动作：
  1. **卡内直拷**（`_plan_intra_copies`）：本卡已有该专家的直接内部移动；
  2. **1 对多均衡拉取**（`_paired_sender`）：本卡缺的专家，如果多个远端卡都有副本，自动均摊发送方，防止某张卡的 NVLink 被同时拉爆；
  3. **本地多副本克隆**（`local_fills`）：如果同一专家要在本卡放多份，拉完一份后本地复制！
- **双硬件极限传输实现**：
  - **NVIDIA GPU (`IpcShuffleOps`)**：基于 PyTorch `_symmetric_memory`（`symm_mem.empty` + `rendezvous` + `handle.get_buffer`），直接跨卡走 **NVLink IPC** `.copy_()` 高速拉取！
  - **华为昇腾 950DT (`NpuUdmaShuffleOps` + `csrc/eplb/asc/udma_copy.{cpp,asc}`)**：基于 `ACLSHMEM` 的 **`ACLSHMEM_DATA_OP_UDMA`**，按 2 MiB 对齐打包镜像（同域 ≤ 8 卡开 4 条直连 MESH QP，跨节点走 CLOS QP），把拷贝描述符按块大小降序压成 SoA 结构体异步拷到 NPU，在独立 `_remote_stream` 上发射手写 AscendC 核 `eplb_udma_fused_peer_dynamic_get_kernel`（`aclshmemi_udma_read` + `aclshmemx_udma_qp_quiet`），**实现远端 UDMA 拉取与本地卡内拷贝完全重叠**！
  - **跨域回退 (`expert_model_parallel_shuffle_inplace`)**：按 `(src_rank - dst_rank) % DEEPINFER_REARRANGE_P2P_GROUPS` 分桶执行 `dist.batch_isend_irecv`。

---

## 📝 本章核心速记卡

- **EP 规模法则**：Prefill 算力密集 → 选最小可放下的 EP2–8；Decode 显存带宽受限 → 拉宽到 Wide-EP64–128 分摊专家权重、提升算术强度。
- **Mega MoE 终极形态**：域内由 `bf16_mega_gate`（支持文本/VL 双偏置）+ `fp8_fp4_mega_moe` 全融合，从 `mega_mhc` 零拷贝接棒；跨域则用 `DeepEP` + `limit_num_sms` 重叠共享专家与 Combine。
- **EPLB 精髓**：Graph 内无感记账 → 两阶段共激活感知 TileLang 规划 → 仅占 1 层显存的 NVLink `symm_mem` / 昇腾 AscendC UDMA 在线洗牌。

## 🤔 动手思考题（通向 PR 的第一步）

1. 运行一下 `python -m pytest -v -s tests/models/test_eplb_policy.py`，观察它是如何检验 EPLB 策略正确性的。
2. 打开 `deepinfer/model_executor/eplb/shuffle.py:237` 附近，查看关于机内 P2P / 广播优化的注释与逻辑——思考当一个热专家需要同时同步给同节点内多张 GPU 时，单发拉取与树形/广播分发各自有什么优劣？

---

> [← 上一章：解剖 DeepSeek-V4.1-Flash](04-v41-architecture-attention-mhc-engram.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 6 章：DSpark 投机解码、结构化输出与确定性采样 →](06-dspark-speculative-and-sampling.md)
