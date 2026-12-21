<div align="center">

![DeepInfer Hero Banner](assets/hero-banner.jpg)

# 🚀 DeepInfer-awesome：DeepSeek 超大规模推理引擎全彩图文深度教程

**从“超级厨房”直觉到 C++20/TileLang 源码剖析，带你轻松读懂 DeepInfer，并亲手提交你的第一个开源 PR！**

[![Upstream Repo](https://img.shields.io/badge/Upstream-deepseek--ai%2FDeepInfer-2563EB?style=for-the-badge&logo=github)](https://github.com/deepseek-ai/DeepInfer)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-7C3AED?style=for-the-badge)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
[![Hardware](https://img.shields.io/badge/Hardware-SM100%20%7C%20Ascend%20950DT-10B981?style=for-the-badge)](docs/07-graphs-tilelang-and-multi-hardware.md)
[![PR Friendly](https://img.shields.io/badge/Goal-Contributor%20%26%20PR%20Ready-F97316?style=for-the-badge)](docs/08-contributing-pr-guide.md)
[![License](https://img.shields.io/badge/License-MIT-0EA5E9?style=for-the-badge)](LICENSE)

</div>

---

## ✨ 为什么值得花时间学 DeepInfer？

如果说大模型权重决定了智能的“上限”，那么**推理引擎**就决定了这项能力能否以极低成本、极低延迟服务全球数亿用户。

**[DeepInfer](https://github.com/deepseek-ai/DeepInfer)** 是 DeepSeek 开源的生产级超大规模推理框架，直接驱动着 **DeepSeek-V4.1-Flash** 背后的云端集群——单集群日吞吐量高达 **155 万亿（155T）Tokens/天**，并原生支持 **NVIDIA SM100 GPU** 与 **华为昇腾 Ascend 950DT NPU** 双硬件平台。它最初源自 vLLM，并博采 SGLang、TensorRT-LLM 之长，但为了把 DeepSeek-V4.1-Flash 的每一滴算力和显存带宽榨干，它在系统层、显存层、模型层和算子层都做了大量教科书级的极致创新：

- ⚡ **零开销异步调度（ZOS）**：把 CPU 调度、后处理、垃圾回收和元数据准备完全藏在 GPU/NPU 算力背后，消灭“设备空转气泡”。
- 🗜️ **字节级显存精算 + YOCO 有界重放**：Per-16 FP4 主 KV（`288 B/tok`）+ C2 门控 2× 压缩 + Decoder 仅重放尾段 `140` Token，Prefill 计算量直降近一半。
- 🧠 **V4.1-Flash 联合软硬设计**：**MLA + DeepSelect 两级候选块稀疏**、**MHC 4 流双随机超连接 (`mega_mhc`)**、**Engram 网卡单边 RDMA 外挂记忆**、**Mirror-CP 8× 省通信**。
- ⚖️ **Wide-EP64 + Mega MoE + EPLB 在线洗牌**：百卡专家并行 + 双阶段 TileLang 负载均衡策略 + NVLink `symm_mem` / 昇腾 `ACLSHMEM` UDMA 实时权重热迁移。
- 🎯 **DSpark 置信度变长投机解码 + XGrammar 结构化输出 + 批不变确定性采样**：吞吐最高再提 **+11%**，同时保证严格格式约束与逐位可复现。

> [!TIP]
> **没有 SM100 或昇腾 950 卡也能学、也能提 PR 吗？**
> **完全可以！** 本教程专门结合真实上游提交记录，拆解了大量 **纯 CPU 可运行、秒级通过** 的单元测试与工程切入点（如 `tests/unit/`、`deepinfer/environ.py`、`DecodePerfCache`、`XGrammarMatcher`、`deep_cluster` 硬件拓扑模拟等）。学完本教程，哪怕只有一台普通笔记本，你也能写出让 DeepSeek Maintainer 点赞的高质量 PR！

---

## 🗺️ 全彩学习路线图

![DeepInfer 学习路线图](assets/fig01-learning-roadmap.svg)

---

## 📚 教程目录一览

| 章节 | 标题 | 难度 | 核心看点与源码地图 | 配套全彩图示 |
| :---: | :--- | :---: | :--- | :--- |
| **第 1 章** | [初识 DeepInfer —— “超级厨房”全景与快速上手](docs/01-overview-and-quickstart.md) | ★☆☆ | E/P/D 分离架构、3FS 72h 缓存、仓库目录寻宝图、`build.sh` 编译与首个离线推理 | `epd-architecture.jpg` |
| **第 2 章** | [请求的一生与零开销调度（ZOS）—— 让 GPU 永不发呆](docs/02-engine-and-zos.md) | ★★☆ | `LLM` → `LLMEngine` → C++ `Scheduler`、两轮 DP 投票、ZOS 四阶段流水线、无锁 `ShmBroadcast` | `fig07-request-lifecycle.svg`<br>`fig02-zos-timeline.svg` |
| **第 3 章** | [显存精算师 —— Paged KV、StateBlock 与 YOCO 有界重放](docs/03-kv-cache-and-yoco.md) | ★★☆ | `Fifo/Buddy` 块分配器、COW `fork_seq`、`StateBlock` 持久/丢弃分区、YOCO `mask` vs `compact` | `fig03-kv-stateblock-yoco.svg` |
| **第 4 章** | [解剖 DeepSeek-V4.1-Flash —— MLA、MHC、Engram 与视觉编码器](docs/04-v41-architecture-attention-mhc-engram.md) | ★★★ | 40 层蓝图、DeepSelect 候选块、Sinkhorn `mega_mhc`、Engram 单边 RDMA、Mirror-CP 与 ViT | `v41-layer-anatomy.jpg`<br>`fig04-mhc-engram-cp.svg` |
| **第 5 章** | [百卡协同与动态平衡 —— Wide-EP、Mega MoE 与 EPLB 在线洗牌](docs/05-moe-wide-ep-and-eplb.md) | ★★★ | Prefill 小 EP vs Decode 宽 EP、双模态 `bf16_mega_gate`、TileLang 均衡策略、NVLink/UDMA 洗牌 | `eplb-wide-ep.jpg` |
| **第 6 章** | [加速与精准兼得 —— DSpark 投机解码、结构化输出与确定性采样](docs/06-dspark-speculative-and-sampling.md) | ★★★ | DFlash 块扩散 + Markov/Confidence 头、GPU 变长调度核、XGrammar 零拷贝掩码、定点 Philox 批不变 | `dspark-speculative.jpg` |
| **第 7 章** | [算子与硬件抽象 —— 三合一图捕获、TileLang 与双硬件架构](docs/07-graphs-tilelang-and-multi-hardware.md) | ★★★ | 单池三图捕获 + 乒乓计时、`ops.py`/`lazy.py` 自动分发、`PlatformGPU` vs `PlatformNPU`、Benchmark 压测 | `fig05-three-graphs-tilelang.svg` |
| **第 8 章** | [从读者到贡献者 —— DeepInfer PR 实战指南与高价值切入点](docs/08-contributing-pr-guide.md) | 🛠️ **PR** | `ruff`/`clang-format`/`stubgen`、Sync Guard 铁律、3 个真实 PR 拆解、精选 Good First PR 清单 | `fig06-pr-workflow.svg` |

---

## 🧭 按你的目标选择阅读方式

- 🌱 **如果你刚接触大模型推理系统**：按顺序精读 **第 1 → 2 → 3 章**，每章都配有生动的生活类比和全彩图解，零门槛建立对 Paged KV、异步调度和 E/P/D 分离的直觉。
- ⚡ **如果你是 AI Infra / 系统性能工程师**：重点深挖 **第 2 章（ZOS & ShmBroadcast）→ 第 3 章（内存与 YOCO）→ 第 5 章（Mega MoE & EPLB）→ 第 7 章（三合一 CUDA Graph & TileLang）**，每一处都精确标注到函数名和行号。
- 🧠 **如果你关注模型结构与前沿算法**：直奔 **第 4 章（V4.1-Flash / MHC / Engram / DeepSelect）** 与 **第 6 章（DSpark / 置信度调度 / 定点确定性采样）**，看清前沿论文结构在真实生产代码里的落地形态。
- 🛠️ **如果你准备本周就提一个 PR**：速览 **第 1 章** 建立目录地图，然后精读 **第 7 章（双平台与构建）** 和 **第 8 章（PR 实战手册）**，直接挑选清单里的 Good First PR 开干！

---

## ⚡ 常用核心环境变量速查表

在阅读源码或运行实验时，几乎所有行为开关都集中在 `deepinfer/environ.py` 的 `envs` 懒加载描述符中：

| 环境变量 | 默认值 | 核心作用 | 详见章节 |
| :--- | :---: | :--- | :---: |
| `DEEPINFER_ACCELERATOR` | `nvidia` | 选择硬件平台：`nvidia` 或 `ascend` | 第 1 / 7 章 |
| `DEEPINFER_MODEL_DIR` | `None` | 指定本地模型权重目录（优先于旧变量 `DEEPINFER_HF_MODEL_DIR`） | 第 1 章 |
| `DEEPINFER_USE_MODELSCOPE` | `0` | 设为 `1` 从 ModelScope 魔搭社区拉取权重 | 第 1 章 |
| `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` | `1` (Normal/Completion) | 开启零开销异步调度（ZOS） | 第 2 章 |
| `DEEPINFER_KV_BLOCK_ALLOCATOR` | `freelist` | KV 块分配器：`freelist`（O(1) 链表）或 `buddy`（伙伴连续分配） | 第 3 章 |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `off` | YOCO Prefill 截断模式：`off` / `mask` / `compact` | 第 3 章 |
| `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | `140` (推荐) | YOCO 尾段保留长度（必须 ≥ SWA 窗 + 最大回溯长度） | 第 3 章 |
| `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` | `None` | EPLB 冗余专家下限（自动向上取整至 `ep_size` 整数倍） | 第 5 章 |
| `DEEPINFER_USE_NEXTN_DECODE` | `5` | DSpark/DFlash 最大草稿长度（设为 `0` 关闭投机解码） | 第 6 章 |
| `DEEPINFER_ENABLE_MTP_VARLEN` | `0` | 开启基于置信度的动态变长投机验证 | 第 6 章 |
| `DEEPINFER_BATCH_INVARIANT` | `0` | 开启批不变推理（配合 `seq_seed` 实现完全确定性采样） | 第 6 章 |
| `DEEPINFER_DISABLE_SYNC_GUARD` | `0` | 仅本地调试用：关闭 `forbid_cuda_sync()` 同步守卫 | 第 8 章 |

---

## 🙏 致谢与声明

- 本教程所有源码分析、架构参数与工程规范均基于开源仓库 [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) 实时代码深度梳理而成，力求“**生动而不失严谨，浅出而能深入源码**”。
- 如果你在阅读中发现任何笔误、上游源码变动或有更好的图解想法，欢迎随时提交 Issue 或 PR 共建！

---

<div align="center">

👉 **准备好了吗？让我们从 [第 1 章：初识 DeepInfer 与快速上手](docs/01-overview-and-quickstart.md) 出发！**

</div>
