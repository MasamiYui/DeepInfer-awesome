> 🏠 [返回教程目录](../README.md) | 下一章：[第 2 章：请求的一生与零开销调度（ZOS） →](02-engine-and-zos.md)

# 第 1 章：初识 DeepInfer —— 从零理解千亿级大模型的“超级厨房”与快速上手

> **本章阅读时长**：约 15 分钟 · **难度**：★☆☆ 入门
>
> **读完你将收获**：
> 1. 用一个生动比喻彻底搞懂现代大规模 LLM 推理系统的 **E/P/D 分离架构** 与 **3FS KV 缓存池**。
> 2. 掌握 DeepInfer 的核心定位、关键生产指标以及与 vLLM / DeepSeek Recipe 的关系。
> 3. 拥有一张清晰的 **DeepInfer 源码寻宝地图**，知道改任何功能该去哪个目录。
> 4. 亲手完成源码编译、权重下载（Hugging Face / ModelScope）并跑通第一个离线推理示例。

---

## 1.1 先听一个故事：如果把大模型推理比作一家日供 155 万亿道菜的“超级厨房”

想象你经营着一家全球最火爆的餐厅（服务 DeepSeek-V4.1-Flash），每天要处理海量顾客的点单：

- 有的顾客甩过来一本 300 页的书（超长 Prompt + 5 张高清图片），说：“帮我总结并改写成 JSON！”
- 有的顾客正和你你一言我一语地连续对话（多轮 Agent / Chatbot），每个字都要毫秒级吐出来。

如果只用一个全能厨师从头干到尾（传统单机混布），很快就会灾难重重：**切菜备料（Prefill）** 极其吃刀工和瞬时算力（计算密集型），而 **小火慢炖逐字出菜（Decode）** 却极其吃灶台数量和端盘子速度（显存带宽密集型），两者互相抢锅、互相卡脖子！

DeepSeek 给出的工业级答案，就是把后厨拆成 **三条高度专业化的流水线 + 一个超大冷库**：

![DeepSeek-V4.1-Flash 生产级 E/P/D 分离推理架构](../assets/epd-architecture.jpg)

对照上面的全彩架构图，看看每个工位在干什么：

1. **🛎️ 前台翻译官 — DeepSeek Recipe**（独立开源仓库 `deepseek-ai/deepseek-recipe`，Rust 编写）：
   - 负责把 OpenAI Chat Completions / Responses / Messages 等各种 API 协议转换成模型认识的 Token 序列，并把吐出的 Token 流式解析成正文、思考链 `</think>` 和工具调用 JSON。
   - **安全与加速绝活**：显式记录 `<｜User｜>`、`<｜image｜>` 等特殊控制 Token 的位置，普通文本按段并行 BPE 编码，既防止用户文本注入假控制符，又大幅压缩长文本分词延迟。
2. **🚦 总调度前台 — Entrypoint & 三大 Load Balancer**：
   - 先查本地 `kvcache-store` 元数据做前缀哈希匹配，算出命中的缓存长度，再把请求精准路由给对应的视觉、Prefill 和 Decode 集群。
3. **🖼️ 视觉备菜间 — Vision Encoder (VE) Service**：
   - 专门把图片切成 $14 \times 14$ 像素的 Patch 编码成向量。通常**单卡实例**就能搞定，而且可以用更便宜的卡！负载按单机内图像 Patch 数最少来均衡。
4. **🔪 猛火切配区 — Prefill Service（EP2–8 / DP2–8）**：
   - 一次性把几万个输入 Token 吞下去算完，生成初始 KV Cache。
   - **为什么用尽量小的 EP/DP（2~8 卡）？** 因为 Prefill 本身 Token 数已经很大，每个专家都吃得饱饱的；小 EP 组不仅让负载均衡更容易，还能大幅减少 NVLink 通信流量！
5. **🍲 百灶齐开慢炖区 — Decode Service（Wide-EP 64–128）**：
   - 负责逐 Token 自回归生成，优化目标是高吞吐 + 低单用户延迟（TBT/TPS）。
   - **为什么要用超宽的 Wide-EP（64~128 卡超级节点）？** 因为 Decode 阶段每次只算几个 Token，瓶颈卡在“从显存搬运几百个 MoE 专家权重”。把 384 个专家摊到 64~128 张卡上，每张卡只需搬极少权重，同时把更多并发请求凑成大 Batch，瞬间把显存受限变成算力高效利用！
6. **❄️ 72 小时超级冷库 — 3FS External KV Cache Storage**：
   - 生产集群配备约 **100 PiB** SSD（每 GPU 约 14.4 TB 逻辑容量，采用 `10+2` 纠删码容忍双节点宕机，读时并发发 11 份请求、任意 10 份返回即解码）。
   - **TTL 策略**：Agent 流量保留 **72 小时**（完美跨越周末，周一回来继续命中！），Chatbot 流量保留 **7 天**。
   - **神奇的解耦设计**：因为 KV Cache 存在独立的 3FS 存储集群，**任何一台 Prefill 机器都能命中任意前缀**，彻底消除“前缀亲和路由 vs. 负载均衡”的千古矛盾！

---

## 1.2 DeepInfer 的三大设计目标与硬核战绩

打开仓库里的 `doc/inference_deployment_qa.md`，你能看到 DeepInfer 从第一天起就锚定的三大工程目标：

| 设计目标 | 核心落地体现 |
| :--- | :--- |
| **1. 多厂商加速器支持** | 同一套框架原生压榨 **NVIDIA SM100 GPU** 与 **华为昇腾 Ascend 950DT NPU** 的极限性能。 |
| **2. 围绕常规硬件组织 P/D** | Prefill 用普通 8 卡机（如 4 GPU / 8 NPU），Decode 用 64–128 卡常规超节点，不依赖奇异定制拓扑。 |
| **3. 超过 72 小时的 KV 保留** | 配合 V4.1-Flash 极致的 FP4/C2 KV 压缩，把海量历史上下文变成可跨天复用的资产。 |

**真实生产数据一瞥**（来源：`doc/inference_deployment_qa.md`）：
- 单集群日处理量：**155 Trillion Tokens / 天**。
- 闲时定价下单卡每小时产出收益：昇腾 950DT-PC16 UBL128 达 **\$17.6 / 卡·时**，NVIDIA SM100 达 **\$47.5 / 卡·时**。
- 最小推荐高效部署单元：P/D 算力比约 **1 : 1**；若 Decode 采用 EP64，则最小高效单元为 **64 卡 Prefill + 64 卡 Decode**（当然，开发和离线测试 1~8 卡照样能跑！）。

> [!NOTE]
> **开源版 DeepInfer 包含什么、不包含什么？**
> - **已完整开源**：驱动生产级性能的全部**离线推理核心引擎**——C++20 零开销调度器（ZOS）、Paged KV / StateBlock 内存引擎、DeepSeek-V4.1-Flash 完整模型与视觉编码器、DSpark 变长投机解码、YOCO SWA 有界重放、EPLB 策略与在线权重洗牌、批不变与确定性采样、XGrammar 结构化输出、全套 NVIDIA/Ascend TileLang 算子与底层核库子模块。
> - **暂未完全开源**（因与内部集群基础设施强耦合）：3FS 外部 KV 存储集群服务、跨机全局 E/P/D 负载均衡器与服务化网关。不过引擎里已经预留了完善的钩子（如 `LLMEngine` 中的 `do_save_kvcache`、`copy_decode_states`、`init_pd_split` 等虚方法）。

---

## 1.3 源码寻宝地图：1 分钟看清 DeepInfer 仓库结构

如果你把 `https://github.com/deepseek-ai/DeepInfer.git` 克隆到本地，会看到下面这张非常整洁的“藏宝图”。每一层职责分明，绝不拖泥带水：

```text
DeepInfer/
├── csrc/                               # ⚡ C++20 / CUDA / AscendC 极致性能内核 (编译为 deepinfer._C)
│   ├── engine/                         #    调度器、显存块管理、ZOS 修正、元数据构建与 FLOPs 估算
│   │   ├── scheduler.hpp               #    核心 Batch Scheduler（队列、DP投票、COW、抢占）
│   │   ├── zos.cpp / zos.hpp           #    Zero-Overhead Scheduling 输入拼装与采样刷新
│   │   ├── block_allocator.{hpp,cpp}   #    Fifo & Buddy 两种 O(1)/连续显存块分配器
│   │   ├── block_manager.hpp           #    引用计数 BlockManager 与防死锁顺序双锁
│   │   ├── mtp_varlen.hpp              #    DSpark 动态变长验证 CPU 预算优化器与双堆中位数
│   │   ├── flops_estimator.hpp         #    O(1) 闭式 Attention/Linear FLOPs 与 MFU 统计
│   │   └── input_metadata/             #    prepare_tensor_input_v4.cpp (YOCO截断) & block_load_plan.cpp
│   ├── eplb/asc/udma_copy.{cpp,asc}    #    昇腾 AscendC UDMA 专家权重融合拉取核
│   ├── graph_timer/                    #    CUDA / Ascend 设备图内微秒级事件计时器
│   └── shm_broadcast.{hpp,cpp}         #    POSIX /dev/shm 无锁单写多读 (SPMC) 环形队列
│
├── deepinfer/                          # 🐍 Python 编排层、模型定义、Runtime 与 TileLang 算子
│   ├── __init__.py                     #    ⚠️ 严禁提前 import torch！懒加载 PLATFORM & 多架构 _so 路径
│   ├── environ.py                      #    全部环境变量的集中式懒加载描述符 (envs.*)
│   ├── platform.py                     #    PlatformGPU vs PlatformNPU 统一硬件抽象
│   ├── entrypoints/llm.py              #    面向用户的离线推理入口 LLM.generate()
│   ├── engine/llm_engine.py            #    引擎总控：多 Worker 启停、延迟释放、步进驱动
│   ├── worker/                         #    Worker、ModelRunner、CacheEngine、三合一 GraphRunner
│   ├── model_executor/
│   │   ├── models/deepseek.py          #    DeepSeek-V4.1-Flash 主干与 YOCO 边界切换
│   │   ├── models/deepseek_vl.py       #    多模态封装与前缀缓存图像跳过
│   │   ├── models/v4_modules/          #    MLA, DeepSelect, C2压缩, MHC, Engram, MoE, YOCO
│   │   ├── models/mtp/dflash.py        #    DFlash 块扩散草稿模型 + Markov/Confidence 头
│   │   ├── models/vision_encoder/      #    32层 ViT + SM100 尾融合 + 空间下采样对齐
│   │   ├── eplb/                       #    EPLB 策略调度器 + NVLink symm_mem / UDMA 洗牌
│   │   ├── parallel_utils/             #    DP/CP/EP/ENP 通信组、Mirror-CP 与 UserBuffer
│   │   └── layers/tilelang_ops/        #    35+ 算子：公共包装+测试、cuda/ 与 asc/ 双端内核
│   ├── structure_output/               #    XGrammar 异步编译、KMP 触发状态机、零拷贝掩码
│   ├── ve/                             #    多模态预处理进程池与分块 Prefill 切片
│   └── npu_ops/                        #    昇腾 NPU 懒加载 import 补丁机制
│
├── deep_cluster/                       # 🖥️ 零驱动初始化硬件探测（PCI/sysfs/ioctl）与 NUMA/CPU 绑核
├── vendor/                             # 🔥 底层高性能算子库子模块 (FlashMLA, DeepGEMM, DeepEP, DeepSelect)
├── examples/                           # 🎯 离线推理、Benchmark、Pareto 扫描与 YOCO 等价验证脚本
├── eval/                               # 📊 AIME / GPQA / HLE 评测与打分套件
├── tests/                              # ✅ pytest 测试矩阵 (unit / engine / worker / models / sync_guards)
├── scripts/                            # 🛠️ 编译、vendor 构建、clang-format、pybind11 stub 生成脚本
└── doc/inference_deployment_qa.md      # 📖 官方权威 V4.1-Flash 生产部署问答手册
```

---

## 1.4 动手实战：环境搭建、编译与跑通第一个离线推理

> [!IMPORTANT]
> **系统前置条件**：
> - **操作系统**：Linux（NVIDIA 需 x86_64；昇腾需 aarch64 主机）
> - **编译器与 Python**：GCC ≥ 13.0，**Python 3.12**（官方建议新建一个干净的空 Python 3.12 虚拟环境）
> - **加速栈**：NVIDIA SM100 需 **CUDA ≥ 13.2**；华为昇腾 950 需 **CANN 9.3**

### 第一步：克隆仓库与一键编译

`build.sh` 会自动完成三件大事：① 安装对应平台的 Python 依赖（`requirements-nvidia.txt` 或 `requirements-ascend.txt`）；② 编译并安装 `vendor/` 下的底层算子库（FlashMLA、DeepGEMM、DeepEP、DeepSelect，昇腾端还会构建 `cann-shmem`）；③ 编译 C++20 扩展 `deepinfer._C` 并软链到 `deepinfer/_so/<accelerator>-<arch>/`。

```bash
git clone https://github.com/deepseek-ai/DeepInfer.git
cd DeepInfer

# 1. 创建并激活干净的 Python 3.12 环境
conda create -n deepinfer python=3.12 -y
conda activate deepinfer

# 2. 声明目标硬件平台（昇腾平台请改为 ascend；运行时也必须保持此环境变量！）
export DEEPINFER_ACCELERATOR=nvidia

# 3. 一键全量编译（支持 GPU/NPU .so 共存于同一工作区！）
./build.sh
```

> [!TIP]
> **日常开发快速增量重编**：如果你只是改了 `csrc/` 下的 C++ 代码，不需要重编 `vendor/`，直接运行：
> ```bash
> make build-nvidia   # 或 make build-ascend
> ```
> 如果改了 pybind11 导出接口，别忘了顺手执行 `make stubgen` 更新 `deepinfer/_C/*.pyi` 类型存根（第 8 章会详讲注意事项）。

### 第二步：准备权重并跑通 `offline_inference.py`

默认模型为 `deepseek-ai/DeepSeek-V4.1-Flash-1017`。DeepInfer 支持三种权重加载方式（由 Commit `5393484` 新增了 ModelScope 支持）：

```bash
# 方式 A：直接从 Hugging Face 自动下载（默认）
export WORLD_SIZE=1 RANK=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python examples/offline_inference.py --ep 8

# 方式 B：国内高速镜像 —— 从 ModelScope 魔搭社区下载
pip install modelscope
DEEPINFER_USE_MODELSCOPE=1 python examples/offline_inference.py --ep 8

# 方式 C：指向已下载好的本地权重目录（离线无网可用）
DEEPINFER_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
    python examples/offline_inference.py --ep 8
```

你还可以灵活切换并行拓扑与功能验证：

```bash
# 体验 EP2 + DP8 数据并行
python examples/offline_inference.py --ep 2 --dp 8

# 体验 EP2 + CP8 均衡上下文并行（Mirror-CP）
python examples/offline_inference.py --ep 2 --cp 8

# 同时跑通正则 / JSON Schema / EBNF 结构化输出回归检查！
python examples/offline_inference.py --ep 8 --check_structured_output
```

### 第三步：看懂第一份输出日志

运行成功后，终端会输出类似如下的信息（同时测试了纯文本、单图、三图、五图多模态样本）：

```text
DP 0; INPUT: 'What is shown in this image? Answer: '; OUTPUT: 'Carrots.';
output_tokens=18; accept_rate=68%; decode_ppl=1.142857
```

其中三个指标非常关键：
- **`accept_rate`**：DSpark 投机解码的草稿接受率，直接反映每次前向平均能白赚多少个 Token。
- **`decode_ppl`**：$\exp(-\text{mean}(\text{generated token logprobs}))$，这是 DeepInfer 在 `tests/models/offline_decode_ppl.json` 中用于**逐位数值回归指纹验证**的核心黄金指标！
- **`DP 0`**：表明当前输出由哪个数据并行（DP）Rank 产出（`examples/_launch.py` 会自动拉起多个 DP 进程）。

---

## 📝 本章核心速记卡

- **生产大格局**：E/P/D 分离 + 3FS 72h 外部 KV 存储 + DeepSeek Recipe 前置编解码。
- **为什么 Prefill 小 EP、Decode 宽 EP**：Prefill 算力密集、小 EP 降通信易均衡；Decode 带宽受限、Wide-EP64–128 分摊专家权重并放大有效 Batch。
- **双平台基因**：`DEEPINFER_ACCELERATOR` 控制 NVIDIA SM100 与 Huawei Ascend 950DT 切换，两套编译产物可共存于 `deepinfer/_so/`。

## 🤔 动手思考题（通向 PR 的第一步）

1. 打开 `deepinfer/environ.py`，找一找 `DEEPINFER_USE_MODELSCOPE` 是怎么定义的？为什么 DeepInfer 不用散落各处的 `os.getenv(...)`，而要统一用 `EnvVar` 描述符？
2. 看看 `tests/unit/test_model_path.py`，你会发现它**完全不需要 GPU 就能在 1 秒内运行**！试着想想：它如何用 `monkeypatch` 测试昇腾 NPU 的设备可见性逻辑？

---

> 🏠 [返回教程目录](../README.md) | 下一章：[第 2 章：请求的一生与零开销调度（ZOS） →](02-engine-and-zos.md)
