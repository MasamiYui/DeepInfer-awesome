> [← 上一章：显存精算师 —— KV Cache 与 YOCO](03-kv-cache-and-yoco.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 5 章：Wide-EP、Mega MoE 与 EPLB 在线洗牌 →](05-moe-wide-ep-and-eplb.md)

# 第 4 章：解剖 DeepSeek-V4.1-Flash —— MLA+DeepSelect、MHC、Engram 与视觉编码器

> **本章阅读时长**：约 30 分钟 · **难度**：★★★ 硬核进阶
>
> **读完你将收获**：
> 1. 掌握 **DeepSeek-V4.1-Flash** 完整的 40 层结构蓝图与核心张量维度。
> 2. 看懂四大前沿模型与系统联合设计：**MLA + 两级 DeepSelect 稀疏**、**MHC 4 流超连接 (`mega_mhc`)**、**Engram 单边 RDMA 外挂记忆**、**Mirror-CP 8× 压缩并行**。
> 3. 摸清多模态 **Vision Encoder (VE)** 从原始 RGB 字节到 GPU Patchification、前缀缓存跳过、再到嵌入替换的全链路。

---

## 4.1 透视单层内部结构：四车道高架桥上的超级工厂

传统 Transformer 层的残差连接就像一条**单车道乡间小路**（$x \leftarrow x + f(x)$），数据依次经过 Attention 和 FFN。
而当你打开 `deepinfer/model_executor/models/deepseek.py` 和 `v4_modules/` 解剖 **DeepSeek-V4.1-Flash** 时，你会看到一座令人叹为观止的**立体四车道超级交通枢纽**！

先看这张全彩单层剖面图，建立直观空间感：

![DeepSeek-V4.1-Flash 单层内部架构全彩剖面图](../assets/v41-layer-anatomy.jpg)

### DeepSeek-V4.1-Flash 核心参数档案（全部核实自源码）

| 参数项 | 数值 / 配置 | 源码位置 |
| :--- | :--- | :--- |
| **总层数（YOCO 切分）** | **40 层** = 前 20 层 Encoder + 后 20 层 Decoder | `hugging_face/config.py:_n_prefill_layer` |
| **隐藏层维度 `hidden_size`** | **5,120** | `v4_modules/v41f_projections.py` |
| **注意力头数与维度** | **64 头**，`head_dim = 512`（`kv_lora_rank=448` + `rope=64`），`q_lora_rank = 1280` | `v4_modules/attn.py` |
| **分组低秩输出投影** | `o_groups = 8` 组 × `4096 → 1024`，拼接 `8192 → 5120` | `v4_modules/v41f_projections.py` |
| **滑动窗口长度 `window_size`** | **128** | `cache_common.py` |
| **MHC 多流残差宽度 `hc_mult`** | **4**（`hc_shifted = True`） | `v4_modules/hc.py` |
| **MoE 逻辑路由专家数** | **384** + 冗余物理副本 + 共享专家 | `v4_modules/moe.py` |
| **计算精度矩阵** | 线性层/激活 **MXFP8**；MoE 专家权重 **MXFP4** (`fp8×fp4` MMA) | `hugging_face/config.py` |

在 `V41Builder.build_model()`（`v4_modules/builder.py`）中，整张模型由四个模块化组件拼装：
`[0: MultimodalEmbedding]` → `[1..40: MoeDecoderBlockHC]` → `[41: MainPredictHeadHC]` → `[42+: DFlashNextPredictHeadHC]`。

---

## 4.2 混合注意力核心：SWA + FlashMLA + 两级 DeepSelect 稀疏

打开 `deepinfer/model_executor/models/v4_modules/attn.py` 与 `index_attn.py`，V4.1-Flash 的每一层按 `compress_ratios[l]` 分为两类：
- `compress_ratios[l] == 0`：**纯 SWA 滑动窗口层**（只看近处 128 Token，极快！）。
- `compress_ratios[l] in {1, 2}`：**混合双缓存层**（同时关注近处 SWA 窗 + 远处压缩稀疏 MLA！）。

### 1. 一次发射的 Dual-Cache FlashMLA 与 SM100 超级融合核
- **Decode 双缓存一次算完**：`decode_mla_mqa_sparse` 把 `key_cache=kv_cache.swa_cache` 和 `key_cache_extra=kv_cache.ca_cache` 一起喂进单次 `flash_mla.fused_norm_rope_attn_rope_cast` 核——一次性融合 **`q_b_norm` + Q-RoPE + 稀疏双缓存注意力（带 FP32 Attention Sink）+ 尾部 64 维共轭 RoPE + Per-32 FP8 量化（输出 TMA 列主序 UE8M0 Scale）**！
- **SWA 辅助流重叠**：Decode 时 `_prepare_swa_kv` 跑在独立辅助流 `_get_kv_stream` 上，与笨重的 `q_b_proj (1280 → 36864)` 并行隐藏延迟！
- **V41F 硬件专属持久核（`v41f_projections.py`）**：在 NVIDIA SM100 偶数 SM 显卡与 32 核昇腾 NPU 上（非批不变模式），直接启用两大超级融合核：
  - `deep_gemm.experimental.v41f_qkv_lora`：将 `q_a_kv_swa_proj` + `q_a_norm` + `q_b_proj` + `kv_swa_norm` + RoPE + SWA 缓存写入**融成单个持久内核**！
  - `deep_gemm.experimental.v41f_wv_o_proj`：将分组 FP8 Einsum `Wv (8, 4096→1024)` 与 `out_proj (8192→5120)` **一气呵成**！

### 2. 两级 DeepSelect 候选块稀疏（`index_attn.py` + `candidate_blocks.py`）
如果上下文有 128K Token，每层都全量扫一遍索引器（Indexer）打分依然太慢。V4.1-Flash 的解法像“先翻书目录，再查具体页码”：
- **索引 K 复用**：`KProject` 不从 5120 维隐藏态重新投影，而是直接复用主压缩器 `Compressor` 顺手分叉出来（`out_stage="norm"`）的 512 维 `pre_rope_kv`，压缩到 128 维后做 RoPE + MXFP4 存进 `ica_cache`！
- **第一级 — 候选源层（`candidate_source`）粗筛块**：
  - 用 FP4 算子 `fp8_fp4_[paged_]mqa_logits` 计算 $\text{p\_sum} = \text{ReLU}(q \cdot k) \cdot w$；
  - 用 `candidate_block_max` 按块大小 `8` 或 `16` 做最大池化（并把**最后一个有效块分数强行设为 `+inf`**，确保最新上下文永远必选！）；
  - 调用 `deep_select.interface.topk` 选出 `candidate_topk_blocks` 放进跨层共享容器 `cross_layer_runtime.block_candidate_idxs`。
- **第二级 — 下游消费者层（`use_candidate_topk=True`）精筛 Token**：
  - 只在上一级筛出的候选块上运行**稀疏** MQA 打分（`fp8_fp4_[paged_]sparse_mqa_logits`），再用 `deep_select.topk` 挑出最终 `topk_tokens`，并通过 `restore_candidate_indices_inplace` 还原回全局物理 KV 槽位！
- **跨层共享拓扑（`SharedLayerTopology`，`v4_modules/cross_layer.py`）**：严格遵循嵌套包含关系 $\text{index-topk 源} \subseteq \text{index-K 源} \subseteq \text{KV 源}$，且绝不跨越 Layer 20 的 YOCO 边界。

---

## 4.3 三大软硬协同黑科技：MHC、Engram 与 Mirror-CP

看懂下面这张全彩三联技术图，你就拿捏住了 DeepSeek-V4.1-Flash 最核心的算法-系统共同设计精髓！

![DeepSeek-V4.1-Flash 三大系统与模型联合创新：MHC、Engram 与 Mirror-CP](../assets/fig04-mhc-engram-cp.svg)

### 黑科技 ①：MHC 四流超连接与 `mega_mhc` 零拷贝融合（`hc.py`、`mhc_modeling.py`）
- **直观理解**：传统残差连接只有 1 条通道，容易产生信息瓶颈；**Hyper-Connections** 把残差干道拓宽成了 **4 条并行车道** `[n, hc_mult=4, 5120]`。但如果 4 条车道的混合权重任意乱变，深层网络很容易数值爆炸——于是 **Manifold-Constrained HC（MHC）** 在每层子模块前用 **Sinkhorn-Knopp 算法**（`mhc_sinkhorn_fwd`）把 $4 \times 4$ 残差混合矩阵迭代投影到**双随机矩阵流形（Birkhoff 多面体，每行每列和皆为 1）**上，天然锁死深层信号的能量守恒！
- **极致系统优化 — 懒融合 + `deep_gemm.mega_mhc`**：
  - 按理说，一个子层结束要做 `hc_post` 更新 4 流、下一子层开头要做 `hc_pre` + Sinkhorn + `RMSNorm` + FP8 量化，这得读写显存好几趟！
  - DeepInfer 用 `HCLazyPostData` 把上一层的 `hc_post` **故意拖延**到下一层开头，然后调用单个超级核 **`deep_gemm.mega_mhc`**，一次把 `上层 hc_post + 本层 hc_pre + Sinkhorn + RMSNorm + MXFP8 量化` 全部吞掉！用完立刻 `.clear()` 释放中间态压低峰值显存。
  - **更绝的零拷贝交接**：在进入 FFN（MoE）前，`ffn_norm_forward` 会直接向 `DeepseekMoE.fused_norm_cast_kwargs()` 要来目标地址，让 `mega_mhc` 把量化好的 FP8 激活和 UE8M0 Scale **直接写进 Mega MoE 的 `deep_gemm.SymmBuffer` 对称显存区**，连一次拷贝都省了！

### 黑科技 ②：Engram 条件记忆外挂 + 单边 RDMA 隐藏延迟（`engram.py`）
- **直观理解**：大模型参数里其实花了不少容量死记硬背常见词组搭配（N-gram）。**Engram** 就像给模型配了一本外挂的“超大容量速查词典”：根据当前连续 N 个词，用哈希直接去词典里查出固定知识向量，门控注入 4 流主干，让宝贵的 Transformer 算力专注在深度推理上！
- **精妙的工程落地**：
  1. **词表归一与全局素数哈希**：`CompressedTokenizer` 先把原始词表做 `NFKC → 去重音 → 小写 → 压缩空白` 归一（图像占位符统一映射为 `IMAGE_SENTINEL = -1`），再由 `NgramHashMapping` 用 `sympy.nextprime` 给每个 `(层, N, 头)` 分配**全局互不相同的素数表长**，在 GPU 上用 `tile_kernels.engram.engram_hash` 极速哈希。
  2. **ENP 分片 + Host RAM 单边 RDMA 省显存**：这本“词典”太大了，全塞进 HBM 太浪费！在 GPU 上，DeepInfer 建立独立的 **Engram 并行组（ENP，Prefill 用 ENP8，Decode 用 ENP=DP/EP）**，把 FP8 词表按行切分存放在各机 **CPU 锁页内存（Host Pinned RAM）** 中并注册给 RDMA 网卡；只有极小的 UE8M0 Scale 留在显存里通过 NVLink 传。（注：昇腾 NPU 目前暂通过 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=1` 全驻留 HBM。）
  3. **跨层隐藏网络延迟**：整个 `DeepseekModel.forward()` **还没开始算第 0 层**，就抢先调用 `EngramRuntime.fetch()` 让网卡在后台发起**单边 RDMA 读**，把本步需要的词典条目从各机内存异步搬进显存！等主干算到 Engram 层时，数据早已躺好在显存里，直接触发 `embed_hook()` → `fused_kv_projection` → `engram_gate_fwd(..., inplace=True)` 原地门控融合进 4 流残差！

### 黑科技 ③：Mirror-CP（Zigzag CP）均衡切分与 8× 省通信（`cp_compress.py`、`cp.py`）
在长上下文 Prefill 开启 Context Parallelism（`--cp 8`）时，如果直接按顺序切分，排在后面的卡要关注前面所有 Token，计算量是第一张卡的好几倍。
- **Zigzag 首尾配对**：`prepare_cp_mirror` 把序列切成 $2 \times \text{CP}$ 段，Rank $r$ 同时领走第 $r$ 段和倒数第 $r$ 段（如 CP=4 时 Rank 0 领 `S0 + S7`），所有卡的因果注意力总算力**严丝合缝完全相等**！
- **C2 本地预压缩 → 8× 带宽暴降**：切分边界严格对齐完整的 C2 二元组 `[2b, 2b+1]`，保证每对 Token 都在同一张卡上。`prepare_cp_kv_pre_norm` 在跨卡 All-Gather **之前**先在本地做完 Softmax 门控压缩，把 `FP32 (score + latent)` 压成 **BF16、一半长度、一半宽度**——通信量直接缩水 **$2 \times 2 \times 2 = \mathbf{8\times}$**！
- **与 YOCO `compact` 的丝滑联动**：采用“先紧缩、再重排 Zigzag”，如果末尾 140 个保留 Token 恰好全落在某一张 CP 卡上（`yoco_consumer_cp_contrib_owner >= 0`），自动把 `cp.all_gather` 降级为更轻量的 **`cp.broadcast`**！

---

## 4.4 视觉编码器（VE）与多模态全链路（`deepinfer/ve/` & `vision_encoder/`）

DeepSeek-V4.1-Flash 原生支持多图交错输入（还记得 `examples/images/` 里的 `carrots.jpeg` 胡萝卜和 `ribs.jpeg` 排骨吗？）。它的多模态流水线把每一处潜在 CPU/GPU 瓶颈都打磨得滴水不漏：

1. **零图像解码的 Prompt 占位展开（`ve/multimodal_processor.py`）**：
   - CPU 收到请求后先不解码像素，仅按宽高比和 `max_image_tokens` 算出对齐 $14 \times 14$ Patch 的目标网格（结果缓存在 10K 容量的 LRU 中），把 `<image>` 展开为 `[IMAGE_START] + ([IMAGE]*W + [IMAGE_NEW_LINE])*H + [IMAGE_END]` 哨兵序列。
2. **前缀缓存命中零算力跳过（`_compute_and_strip_cached_images`）**：
   - 如果某张图片完全落在已命中的 KV 前缀 `num_cached_tokens` 之内，直接剥离它的原始二进制载荷，连解码和 ViT 前向都不跑，直接复用缓存！
3. **NUMA 绑核异步解码进程池 + 共享显存池 IPC**：
   - 后台进程池利用 `deep_cluster/topology/cpu.py` 自动绑到与主推理线程隔离的 **SMT 逻辑超线程**上并行解码缩放图片，打包为原始 HWC `uint8` RGB 字节流（用 `int64` `cu_raw_bytes` 防止超过 2 GiB 时 `int32` 溢出！），通过 pinned `SharedTorchMemoryPool` 零拷贝递给 Worker。
4. **GPU 现场切块 + 32 层 `deepseek_vit_opt` ViT（`vision_encoder/vit.py`, `fused_linear.py`）**：
   - TileLang `rgb_pad_to_patches` 直接在 GPU 上用 `127` 居中填充、归一化并切成 `[total_patches, 3, 14, 14]` BF16；
   - 送入 32 层 ViT（`EMBED_DIM=1024`, 16 头, 2D Vision RoPE, 全局双向注意力）——在 NVIDIA SM100 上，每个 ViT Block 更是被 `fused_linear.py` 压成仅 **3 个 DeepGEMM 尾融合核**（`proj+bias+add+norm2`、`linear1+SwiGLU`、`linear2+add+norm1`）；
   - 经 TileLang `batch_downsample_tl` 做 $r \times r$ 空间拼接下采样，再过 2 层 `MlpProjector` 映射到 `5120` 维，最后由 `replace_input_embeds`（支持 Mirror-CP！）原地散射回文本 Embedding 槽位。

---

## 📝 本章核心速记卡

- **40 层蓝图**：20 Encoder + 20 YOCO Decoder；`H=5120`, 64 头, `head_dim=512`, `hc_mult=4`, `384` 路由专家。
- **三大联合创新**：**MHC**（Sinkhorn 双随机 + `mega_mhc` 零拷贝对接 Mega MoE）、**Engram**（ENP 宿主机内存分片 + Layer 0 前发单边 RDMA 藏延迟）、**Mirror-CP**（Zigzag 均衡 + C2 本地压缩降 8× 通信）。
- **两级稀疏 + 极速视觉**：DeepSelect 候选块粗筛 → 稀疏 MQA 精筛；VE 支持前缀缓存跳图、NUMA 超线程异步解码和 SM100 三核 ViT 尾融合。

## 🤔 动手思考题（通向 PR 的第一步）

1. 在 `v4_modules/cross_layer.py:165` 附近有一处 `# TODO(candidate):` 注释，去读一读 `SharedLayerTopology` 的校验逻辑，想想为什么 `candidate_source` 必须是 index-module source，且共享不能跨越 `n_prefill_layer`？
2. 看看 `deepinfer/model_executor/models/deepseek_vl.py:181-243`：哪怕某条多模态请求的图片 100% 命中了前缀缓存、跳过了 ViT，为什么代码依然要从 `[vocab_size, vocab_size + 5)` 范围推导出 `images_seq_mask`？（提示：想想 MoE 的双模态门控偏置和 Engram 哈希掩码！）

---

> [← 上一章：显存精算师 —— KV Cache 与 YOCO](03-kv-cache-and-yoco.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 5 章：Wide-EP、Mega MoE 与 EPLB 在线洗牌 →](05-moe-wide-ep-and-eplb.md)
