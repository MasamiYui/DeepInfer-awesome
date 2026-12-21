> [← 上一章：Wide-EP、Mega MoE 与 EPLB](05-moe-wide-ep-and-eplb.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 7 章：三合一图捕获、TileLang 与双硬件架构 →](07-graphs-tilelang-and-multi-hardware.md)

# 第 6 章：加速与精准兼得 —— DSpark 投机解码、结构化输出与确定性采样

> **本章阅读时长**：约 28 分钟 · **难度**：★★★ 硬核进阶
>
> **读完你将收获**：
> 1. 彻底搞懂 **DSpark / DFlash** 如何用“并行块扩散草稿 + 置信度头 + 变长验证 GPU 核”把高并发 Decode 吞吐最高再提 **+11%**。
> 2. 看清 **XGrammar 结构化输出** 如何做到异步编译、KMP 延迟触发、投机回滚、零拷贝主机位掩码以及单请求异常隔离。
> 3. 揭秘 **批不变推理（Batch-Invariant）** 与 **定点 Philox4_32_10 确定性采样** 背后的数学魔法——为什么不管 Batch 怎么混排、怎么拆分，结果都能逐位完全一致！

---

## 6.1 生活类比：懂分寸的“速记小助手”（DSpark 变长投机解码）

大模型逐字吐 Token 之所以慢，是因为每次只生成 1 个词就要把几百亿参数全搬出来算一遍。**投机解码（Speculative Decoding）** 的思路很聪明：先请一位轻量级的“速记小助手（Draft Model）”一口气猜出后面 5 个词，再让“大老板（Target Model）”并行看一眼打勾验证，猜对几个就白赚几个！

但传统**定长投机解码（Fixed-5）**有个大毛病：**不分难易，永远硬塞 5 个词给大老板审！**
- 遇到 `"for i in range(len(arr)):"` 这种送分题，5 个词全猜对，稳赚！
- 遇到发散创意写作，第 3 个词开始助手自己心里都在打鼓（把握只有 20%），却还要占着大老板宝贵的验证算力——**高并发时白白浪费 30% 验证计算！**

**DeepInfer 的 DSpark（置信度调度变长验证）** 给小助手装上了一颗 **“自知之明芯片”（Confidence Head）**：小助手不仅一口气并行猜出 5 个词，还会诚实给每个词打上把握分（95%、88%、80%、35%、18%），系统再把全 Batch 所有请求的候选词放一起按**期望收益**排个队，只把最划算的高置信前缀放行给大老板验！

![DSpark 置信度调度变长投机解码全彩图解](../assets/dspark-speculative.jpg)

---

## 6.2 深入 DFlash 草稿模型与变长验证双层调度器

### 1. DFlash 怎么一口气并行“草拟” 5 个词？（`models/mtp/dflash.py`）
与传统自回归串行跑 5 次小模型不同，**DFlash** 采用极速的**并行块扩散草稿（Parallel Block-Diffusion Drafting）**：
1. **主干特征零开销喂料（`main_cache`）**：主模型选定的若干目标层（`dspark_target_layer_ids`）会顺手把 MHC 4 流做 FP32 均值归约存进 `dflash_input`；在 `DeepseekModel.forward()` 末尾（**直接捕获在主模型 CUDA Graph 里面！**），`DFlash.update_main_cache()` 一次性投影所有草稿层的 KV 并写入它们的 SWA 环形缓存——甚至连拒绝位置都不需要掩码，因为下次草拟前会自动覆盖！
2. **并行块前向**：构造输入 `[golden_token, noise_token_id, ..., noise_token_id]`（默认长 `5`），通过单核 `get_fused_dflash_get_input` 拼装草稿位置和双向注意力索引，`DFlashDecoderLayer` 运行 `decode_mla_mqa_sparse(..., causal=False)`（所有草稿槽互相双向可见 + 因果可见主干 SWA 窗）+ 轻量 MoE！
3. **一阶 Markov 头 + 置信度头（`DFlash.sample_drafts`）**：
   - 一次性算完 5 个位置的基础 Logits 后，极轻地循环 `step_i = 0..4`：
     - **`MarkovGPTHead`**：把刚采出的草稿 Token 做低秩嵌入叠加到下一位 Logits 上，捕捉相邻词强依赖；
     - **`ConfidenceHead`（`tilelang_ops/dflash.py:confidence_head_fused`）**：在 FP32 下计算当前草稿被主模型接受的预测概率 $\sigma\big(\text{clamp}([\text{hidden}, w_1] W / T_i, -60, 60)\big)$（支持按步配置独立温度 `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`）；
     - 采样并写入固定显存池 **`MTPInfoPool`**（Slot `0` 永久保留作不可变 Padding 槽）与 mapped pinned host 缓冲！
   - 整套 `DFlash.run_drafts` 由 `DFlashCudaGraphRunner` 按 `num_seqs` 分桶捕获进 CUDA Graph。

### 2. 当 DSpark 遇上 ZOS 异步调度：CPU 定总盘子 + GPU 现场分蛋糕！
开启 `DEEPINFER_ENABLE_MTP_VARLEN=1` 后，出现了一个微妙难题：在 ZOS 异步流水线下，CPU 调度第 $N$ 步时，第 $N-1$ 步的置信度还在 GPU 显存里没传回来！DeepInfer 用**精巧的两级分工**完美化解：

1. **第一级 · CPU 总预算优化器（`csrc/engine/mtp_varlen.hpp:MTPVarlen::schedule`）**：
   - 结合启动期实测的 `DecodePerfCache` 曲线（`(graph_size, baseline_ms)`，带原子落盘与 2 小时清理宽限期）+ 在线自适应斜率估时器 `ForwardRuntimeEstimator`（**两层双堆 `std::multiset` 动态中位数**，按上下文长度动态修正斜率！）+ `SamplerRuntimeEstimator`。
   - 用滞后 2 步（`N-2` 步）的置信度评估每个 CUDA Graph 档位的“**期望产词数 / 预估毫秒数**”，挑出吞吐最高的总 Token 预算 `best_bsz`（`total_q`），还支持三种 DP 同步策略（`disable` / `simple` 上中位数 / `complex` 区间内 `SUM(expected)/MAX(time)` 全局最优！）。
2. **第二级 · GPU 现场排座 TileLang 核（`tilelang_ops/schedule_mtp_varlen.py`）**：
   - 第 $N$ 步前向开跑前，GPU 用 3 个融合 Phase 在微秒内根据**最新的 `N-1` 步显存置信度**精确分配每条请求的验证长度 `seqlens_q[pid]`：
     - **Phase 1（Remap + 前缀积）**：融合 ZOS `remap` 查出每条请求上一步的置信度（新请求补 `0.0`），算累乘前缀积 $C_{i, j} = \prod_{k \le j} p_{i, k}$——保证高收益集合天然是合法前缀！
     - **Phase 2（全局并行精确排名）**：每个 Block 并行将自己的候选前缀积与全 Batch 所有 $n_{\text{seq}} \times \text{nextn}$ 项比较计数（确定性平局按扁平下标打破；CUDA 用 `T.alloc_reducer`，昇腾在 32KB UB 内用 `S.vcmp/S.vcadd` 向量核），把排进前 `total_q - n_seq` 的位置计入 `seqlens_q[pid] = 1 + wins`！
     - **Phase 3（分段前缀和 + 零拷贝直写主机）**：256 线程单 CTA 算出 `cu_seqlens_q`，同时通过 `MappedHostMemoryTensor` **把 `seqlens_q_cpu` 直接写回主机 pinned 内存**，省掉一次 D2H 拷贝！

### 📊 真实生产收益（来自 `doc/inference_deployment_qa.md:309-316`，Open-PerfectBlend，EP64/DP64）

| 每卡并发请求数 | Fixed-5 均验证长 | **变长均验证长** | 均接受长度 (定长 vs 变长) | 估算吞吐 (tok/s/rank) | **动态变长净收益** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 5.00 | **4.44** | 3.32 vs 3.24 | 4,891 → 4,816 | -1.5% |
| 32 | 5.00 | **3.65** | 3.25 vs 3.17 | 8,964 → 9,111 | **+1.6%** |
| 48 | 5.00 | **3.94** | 3.30 vs 3.26 | 12,032 → 12,467 | **+3.6%** |
| **60 (生产工作点)** | 5.00 | **3.58** | 3.30 vs 3.21 | 13,730 → **14,466** | **+5.4%** 🔥 |
| 72 | 5.00 | **3.24** | 3.29 vs 3.12 | 14,962 → **15,961** | **+6.7%** 🔥 |
| **96** | 5.00 | **3.24** | 3.30 vs 3.15 | 16,817 → **18,660** | **+11.0%** 🚀 |

> **一句话总结**：验证算力白白省下约 **30%**，平均接受长度几乎不变，并发越高赚得越猛！

---

## 6.3 结构化输出（Structured Outputs）：像给模型戴上“零延迟铁轨”

还记得源码 `examples/_structured_output.py` 里那个有趣的测试吗？你故意让模型“写一首关于紫色拖鞋和时间旅行的长诗，不要用英文”，却给它套上 EBNF 约束 `root ::= "answer=" ("yes" | "no") ";level=" [1-3]`——模型就会乖乖只吐出像 `answer=yes;level=2` 这样分毫不差的合法结果！

```python
from deepinfer.sampling_params import SamplingParams

params = SamplingParams(
    temperature=0,
    max_tokens=128,
    so_args={"schema_type": "json", "schema": '{"type":"object","properties":{"color":{"enum":["red","green","blue"]}},"required":["color"]}'},
)
```

为了不让语法校验拖慢推理引擎，DeepInfer 在 `deepinfer/structure_output/` 里塞进了四层工程巧思：

1. **异步 NUMA 绑核编译池（`so_matcher_builder.py` & `compiler.py`）**：
   - 把 JSON Schema / Regex / EBNF 编译成 `xgrammar` 自动机非常吃 CPU，绝不能卡主调度线程！
   - `SOMatcherBuilder` 把编译任务丢进专用 `ThreadPoolExecutor`（默认 4 核 `DEEPINFER_SO_BUILDER_CPUS`，自动绑核绑 NUMA），主线程在 `pre_sampler_sync` 时非阻塞 `pump()` 收菜；超时（默认 20s）或语法非法会自动转成 `aborted_matcher`，并默认设 `10 GiB` 缓存上限防止 CVE-2025-32381 无界 OOM。
2. **KMP 延迟触发 + 投机多步回滚（`matcher.py:XGrammarMatcher`）**：
   - 如果模型先输出思考链 `<think>...</think>`，之后才进入 JSON 约束，怎么做到精准衔接？`XGrammarMatcher` 内置 **KMP 前缀匹配状态机**监控 `trigger_token_ids`（配合可选的 `bound_token_id` 边界强制推送），而且把 `max_rollback_tokens` 设为 `nextn + 2`，完整记录 `_progress_history`，完美支持**投机验证时一口气前瞻试探 5 步再一键 `rollback(steps)` 退回！**
3. **零拷贝主机位掩码（`mask.py:SoMaskBuffer` + `tilelang_ops/structure_output.py`）**：
   - 启动时一次性分配 pinned CPU 位掩码 `[max_num_seqs * (nextn + 1), ceil(vocab / 32)] int32` 与 `row_mask`。
   - GPU 侧 `apply_token_bitmask` 通过 `MappedHostMemoryTensor` 直接越过 PCIe 读取 pinned 位掩码，**无需显式 H2D 搬运整张大位图**；遇到非结构化输出行（`row_mask[r] == False`）更是直接跳过零访存！
4. **单请求错误隔离 + 全掩码 EOS 兜底（Commit `cdd32f0`）**：
   - 如果某个畸形语法导致所有合法词全被屏蔽（全 `-inf`），Sampler 会安全回落到 `eos_token_id`；如果连 EOS 都被语法拒绝，**绝不能在 CP Rank 0 直接抛 Python 异常**（否则其他 CP Rank 会在 NCCL 集合通信里永久死锁！），而是把该请求的 `so_status[idx] = -1` 做局部优雅中止！

---

## 6.4 批不变推理与确定性采样：向浮点误差宣战！

普通推理引擎里有一个著名玄学：**同一个 Prompt、同一个随机种子、温度设为 0，单跑时输出 A，放进 64 并发大 Batch 里却输出了 B！** 根源在于 GEMM 分块累加顺序随 Batch Size 漂移，以及浮点并行归约的非结合律。

DeepInfer 用组合拳 **`DEEPINFER_BATCH_INVARIANT=1` + 固定 `seq_seed`** 彻底终结了这一玄学（并由 `tests/models/test_batch_invariant.py` 每日回归守护）：

1. **计算层批不变**：开启 `DEEPINFER_BATCH_INVARIANT=1` 后，Worker 启动时自动打开 `torch.use_deterministic_algorithms(True)`，并关闭会随 Batch 变动切分策略的非确定性持久核（如部分 V41F 融合路径）。
2. **采样层 —— 定点数学 + 独立 Philox4_32_10 随机流（`tilelang_ops/random_sampling.py` & `fused_sample.py`）**：
   - **定点量化消除浮点漂移**：把 FP32 概率量化为 `uint32` 定点权重 $w_i = \min(\lfloor p_i \cdot 2^{31} \rfloor, 2^{31}-1)$（拒绝采样限制总质量上限 `REJECTION_MAX_MASS = 3_000_000_000`，确保乘积 $Z_p Z_q \le 9 \times 10^{18}$ 稳稳装进精确 `int64`！），再用**两级分组 CDF 树**精确查找采样结果。
   - **独立无偏随机流**：基于 cuRAND `Philox4_32_10` 配合**无偏拒绝取模** `randint`，每个序列的位置 `pos` 严格按 `(seq_seed, 3*pos + 0/1/2)` 生成彼此独立的 Target / NextN / Rejection 随机流——**结果只取决于该序列自身的 `seq_seed` 和位置 `pos`，与同 Batch 其他 63 个请求毫无关系！**
   - **虚拟外部质量（`draft_outside_mass`）**：开启 `DEEPINFER_SAMPLER_FORCE_TOPK > 0`（如 4096）加速采样时，为了不扭曲投机拒绝采样的数学分布，`remap_draft_topk()` 会把落在目标 Top-K 之外的草稿概率质量聚合成一个虚拟候选 `-1` (`draft_outside_mass`) 参与精确拒绝判定！
   - **硬核到极致的单元测试**：`tilelang_ops/random_sampling.py` 里甚至内置了 **`mode="rng"` 穷举调试模式**（`vocab_size=512, scale_bits=14`），在测试里把每一个整数 RNG 状态穷举一遍，用数学级精度证明采样分布和拒绝率 100% 吻合理论值！

---

## 📝 本章核心速记卡

- **DSpark 核心公式**：DFlash 块扩散草拟 + `ConfidenceHead` 打分 → CPU `MTPVarlen` 定总预算 `total_q` → GPU `schedule_mtp_varlen` 按前缀积排名分配 `seqlens_q` 并零拷贝写回主机 → 高并发吞吐最高 **+11%**。
- **XGrammar 工程落地**：独立 NUMA 线程池编译 + KMP 延迟触发与投机回滚 + 零拷贝 host 位掩码 + 局部异常隔离（绝不拖死 CP/NCCL）。
- **批不变与确定性**：定点 $2^{31}$ 概率量化 + 独立 Philox 流 + 虚拟 `draft_outside_mass`；只需 `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0` + 固定 `seq_seed` 即可逐位复现。

## 🤔 动手思考题（通向 PR 的第一步）

1. 打开 `deepinfer/structure_output/matcher.py`，阅读 `_kmp_failure` 和 `rollback()` 的实现：目前 `tests/unit/` 里还没有纯 CPU 的 `XGrammarMatcher` 状态机单元测试——你能设计一组用例覆盖 `trigger_token_ids` + `bound_token_id` + 多步 `rollback` 吗？（这在第 8 章就是现成的高价值 PR！）
2. 看看 `deepinfer/worker/decode_perf_cache.py`：为什么缓存过期清理要额外留一个 **2 小时宽限期（`ttl_s + 7200`）**？想想多节点并发读共享文件系统时的竞态条件！

---

> [← 上一章：Wide-EP、Mega MoE 与 EPLB](05-moe-wide-ep-and-eplb.md) | 🏠 [返回教程目录](../README.md) | 下一章：[第 7 章：三合一图捕获、TileLang 与双硬件架构 →](07-graphs-tilelang-and-multi-hardware.md)
