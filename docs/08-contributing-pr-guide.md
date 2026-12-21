> [← 上一章：三合一图捕获、TileLang 与双硬件架构](07-graphs-tilelang-and-multi-hardware.md) | 🏠 [返回教程目录](../README.md)

# 第 8 章：从读者到贡献者 —— DeepInfer PR 实战指南与高价值切入点

> **本章阅读时长**：约 25 分钟 · **难度**：🛠️ 实战通关
>
> **读完你将收获**：
> 1. 掌握 DeepInfer 完整的本地开发、代码格式化、编译、Stub 存根生成与分级 pytest 验证命令。
> 2. 熟记 Maintainer 审 PR 时最看重的 **5 条工程铁律**，一次过审少走弯路。
> 3. 通过解剖 **3 个真实已合入的上游 PR**，学会 DeepSeek 风格的 Commit 写法、代码边界与测试套路。
> 4. 拿到一份**直接可动手的 Good First PR 精选菜单**（包含大量**纯 CPU 笔记本就能跑通测试**的高价值任务！）。

---

## 8.1 全景流程：一次优雅 PR 的 6 个关卡

把下面这张全彩流程表收藏在手边，每次准备提 PR 前逐关打钩，就能避开 95% 的常见 CI 翻车：

![DeepInfer 开源贡献者 PR 实战全流程与质量红线](../assets/fig06-pr-workflow.svg)

---

## 8.2 本地开发与验证命令速查手册（`CONTRIBUTING.md` + `Makefile`）

所有命令均在 `DeepInfer` 仓库根目录执行：

### 1. 代码格式化与严格静态检查（提交前必跑！）
```bash
# Python：Ruff 0.15（行宽 140，强制开启 ANN 严格类型标注 & TID251 禁用导入检查！）
ruff check --fix && ruff format                          # 一键格式化
ruff check --no-cache && ruff format --check --no-cache  # CI 同款严格检查

# C++ / CUDA / AscendC（clang-format 22，行宽 140，C++20）
bash scripts/format_csrc.sh          # 一键格式化 csrc/ 下 *.cpp *.hpp *.cu *.asc
bash scripts/format_csrc.sh --check  # CI 同款检查

# 或者偷懒一键全格式化
make format
```

### 2. C++ 扩展重编与 pybind11 类型存根（`.pyi`）更新
凡是修改了 `csrc/` 下的代码或新增/改动了 pybind11 绑定，**必须同步重编并更新 `deepinfer/_C/*.pyi`**：
```bash
make build-nvidia    # 或 make build-ascend（增量重编 deepinfer._C）
make stubgen         # 运行 scripts/gen_stub.sh 重新生成 deepinfer/_C/*.pyi
```
> [!IMPORTANT]
> **防踩坑小秘密**：`scripts/gen_stub.sh` 在 NVIDIA 环境下会预加载 `${CUDA_HOME}/lib64/stubs/libcuda.so`（所以无卡主机也能跑！），并且会自动**备份并恢复 NPU 专属的 `deepinfer/_C/eplb.pyi`**！提 PR 前务必执行 `git diff deepinfer/_C/` 确认没有误删 `eplb.pyi` 里的昇腾接口定义！

### 3. 分层运行 Pytest 测试矩阵
DeepInfer 严格区分 `tests/`（pytest 自动收集）与 `examples/`（重型脚本，不进 pytest 收集），并通过三个核心 Marker 标注轻量 CI 测试：

| Marker | 适用范围 | 运行命令 |
| :--- | :--- | :--- |
| `@pytest.mark.ci` | GPU 核心轻量 CI 用例 | `python -m pytest -v -s -m ci tests` |
| `@pytest.mark.ci_npu` | NPU 核心轻量 CI 用例 | `python -m pytest -v -s -m ci_npu tests` |
| **`[ci, ci_npu]` 双标** | **纯 CPU / 平台无关 / 双端均需运行的核心测试** | 同时被 GPU 与 NPU CI 收集！ |
| 无硬件纯单测快跑 | 开发机直接验证 `tests/unit/`、`tests/test_cuda_sync_guards.py` 等 | `python -m pytest -v -s tests/unit` |
| 单算子 TileLang 验证 | 验证自己改的单个算子（含 `*_ref` 对拍） | `python -m pytest -v -s deepinfer/model_executor/layers/tilelang_ops/<op>.py` |

> [!TIP]
> **环境变量测试自动隔离**：`tests/conftest.py` 内置了 `autouse=True` 的 `_clean_env` Fixture，每个测试结束后会自动还原 `os.environ` 并调用 `deepinfer.environ.rearm_all()` 重置所有 `EnvVar` 懒加载缓存——写单测时放心用 `monkeypatch.setenv(...)`，绝不污染其他用例！

---

## 8.3 必背的 5 条 DeepInfer 工程铁律

在动笔写第一行代码前，把这 5 条铁律刻进 DNA 里：

1. **🚫 铁律一：热路径零隐式同步（`forbid_cuda_sync()`）**
   - `ModelRunner.execute_main_model()` 和 `execute_sample()` 全程开启严格同步守卫！**绝不允许**在模型前向或采样路径里写 `.item()`、阻塞 `.cpu()` 或 `torch.cuda.synchronize()`！
   - 合法的生命周期同步（如 Graph 捕获、EPLB 权重洗牌）必须显式包上 `@allow_cuda_sync()`；本地临时排查才允许加 `DEEPINFER_DISABLE_SYNC_GUARD=1`。
2. **🚫 铁律二：Import 阶段严禁初始化 CUDA / ACL**
   - `deepinfer/__init__.py` 以及 `deep_cluster/` 绝不能顶层 `import torch`，保证在子进程 fork、设置可见设备号和 NUMA 绑核前，不意外触发驱动上下文初始化。
3. **🚫 铁律三：环境变量统一走 `deepinfer/environ.py` 的 `EnvVar`**
   - 不要在热代码里散落 `os.getenv(...) == "1"`！统一用 `EnvVar.bool` / `.int` / `.float` / `.choice` 注册到 `class envs`，享受集中文档、线程安全缓存和严格布尔校验（只接受 `0/1/true/false/""`，错拼如 `"yes"` 直接抛出清晰 `ValueError`）。
4. **🚫 铁律四：多卡集群内单请求错误必须“局部隔离”**
   - 例如结构化输出在 CP Rank 0 校验失败时，**绝不能直接 `raise` 异常**（会导致其他 CP/DP Rank 永久卡死在 NCCL/HCCL 通信里！），必须通过状态码（如 `so_status[idx] = -1`）优雅中止该请求，并在全掩码 Logits 时安全回退 `eos_token_id`。
5. **🚫 铁律五：严禁随手“刷掉” `offline_decode_ppl.json` 基线**
   - `tests/models/offline_decode_ppl.json` 是精确到逐位的数值指纹（按 `平台 → short/long → DP rank` 索引）。只有确认权重/算子有正当变更并在 NVIDIA 和 Ascend 双端分别复核数值后，才能更新对应平台条目；**绝不能**为了消掉测试红灯而盲目覆盖基线！

---

## 8.4 解剖 3 个真实上游 PR：学习 DeepSeek Maintainer 的标准范式

打开 `git log`，我们直接剖析 `deepseek-ai/DeepInfer` 仓库里最近合入的 3 个风格迥异的真实提交，看清什么叫“教科书级 PR”：

### 案例 ① · 外科手术式小修：`fix: validate boolean environment variables with strict parsing (#218)`（Commit `5537415`）
- **改动规模**：仅改 1 个文件 `deepinfer/environ.py`（`+8 / -1` 行）。
- **亮点**：聚焦单一痛点——原本布尔解析把任意非 `"0"` 字符串当 `True`，用户手误写 `DEEPINFER_ENABLE_MTP_VARLEN=false` 反而开启了开关！PR 把 `_bool()` 改成白名单校验，并在 `ValueError` 里明确带上环境变量名和非法值。
- **启示**：**小而精的防御性校验 PR 极受欢迎，审阅极快！**

### 案例 ② · 社区友好特性 + 纯 CPU 单测：`feat(examples): support model downloads from ModelScope`（Commit `5393484`）
- **改动规模**：10 个文件（`+73 / -34` 行），覆盖 `environ.py`、`examples/`、`eval/`、`README.md`。
- **最赞亮点**：没有停留在“能跑就行”，而是专门新增了一个**零硬件依赖的纯 CPU 单测 `tests/unit/test_model_path.py`**，打上 `pytestmark = [pytest.mark.ci, pytest.mark.ci_npu]`，用 `monkeypatch` 验证环境变量优先级以及昇腾 ACL 设备可见性初始化顺序！
- **启示**：**任何配置、工具或示例增强，只要附带一个干净的 `tests/unit/` 纯 CPU 单测，合并率飙升！**

### 案例 ③ · 垂直打穿的硬核 Bugfix：`fix(sampler): fall back to EOS for fully masked logits`（Commit `cdd32f0`）
- **改动规模**：13 个文件（`+197 / -82` 行），是一次教科书级的“全栈垂直切片”：
  - **双端 TileLang 算子同步改**：`tilelang_ops/cuda/{fused_sample,sampler}.py` + `tilelang_ops/asc/{fused_sample,sampler}.py`；
  - **公共包装与参考对拍测试同步改**：`tilelang_ops/{fused_sample,sampler}.py`；
  - **上层 Sampler & 结构化输出局部容错同步改**：`target_sampling.py`、`sampler.py`、`structure_output/mask.py`（EOS 被语法拒时置 `so_status = -1`）、`llm_engine.py`。
- **启示**：修改核心算子或采样契约时，**切记检查 CUDA + Ascend 双端、参考实现、以及异常边界隔离！**

---

## 8.5 四套“拿来就用”的 PR 实战配方

### 配方 A：纯 CPU 单元测试 PR（零显卡、零门槛、最推荐首单！）
1. 在 `tests/unit/` 新建 `test_<module>.py`，顶部声明：
   ```python
   import pytest

   pytestmark = [pytest.mark.ci, pytest.mark.ci_npu]
   ```
2. 遵循 `tests/unit/test_topology_bind.py` 和 `tests/unit/test_yoco_boundary.py` 的套路：用 `tmp_path` 与 `monkeypatch` 隔离外部依赖（如 `dist`、`_libnuma`、sysfs `_root`），确保全套用例在 **1 秒内确定性通过**。
3. 运行 `python -m pytest -v -s tests/unit/test_<module>.py` 与 `ruff check --no-cache && ruff format --check --no-cache`。

### 配方 B：新增或增强一个环境变量
1. 在 `deepinfer/environ.py` 的 `class envs` 中用 `EnvVar.{bool,int,float,str,str_or_none,choice}` 声明，并写清中文/英文 docstring；
2. 同步补充 `tests/unit/` 单测（自动受 `_clean_env` 保护）以及对应 `README.md` / `examples/README.md` 说明。

### 配方 C：新增或优化双端 TileLang 算子
1. 在 `tilelang_ops/cuda/<op>.py` 与 `tilelang_ops/asc/<op>.py` 中实现以 **`_tl` 结尾**的工厂函数（带 `@tilelang.jit(execution_backend="cython", ...)`，以便 `ops.py` 自动扫描导出）；
2. 在 `tilelang_ops/<op>.py` 同文件放齐 4 件套：**公开封装函数**、**纯 PyTorch `<op>_ref()` 参考实现**、**参数化 `test_<op>()`**（覆盖边界/Padding/不可变性/批不变）、**`@pytest.mark.benchmark` `test_<op>_benchmark()`**；
3. 若用到 `MappedHostMemoryTensor`，严格限定在内核调用处临时包装，并清晰注释同步事件生命周期。

### 配方 D：修改 C++ 引擎 / pybind11 接口
1. 修改 `csrc/` 代码，严格遵守 `Lockable` 锁序（`state_manager` 先于 `block_manager`）与无 GIL 持锁规范；
2. 依次运行：`bash scripts/format_csrc.sh` → `make build-nvidia`（或 `make build-ascend`）→ `make stubgen`；
3. 用 `git diff deepinfer/_C/` 确认生成的 `.pyi` 精确无误（未误删 `eplb.pyi`）后一并提交！

---

## 8.6 精选 Good First PR 源码切入点清单（全部真实核查自当前仓库！）

我们直接帮你把当前 `deepseek-ai/DeepInfer` 代码库里**真实存在、高价值、边界清晰**的切入点挖了出来，按硬件门槛从低到高排序，任选一个就能开启你的第一次贡献：

| # | 推荐任务方向 | 硬件门槛 | 精准源码位置 | 具体动手思路 |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **补全 `deepinfer/environ.py` 严格解析单测** | 💻 **仅需 CPU** | `deepinfer/environ.py`<br>新建 `tests/unit/test_environ.py` | 覆盖 `_bool` 非法值报错、`EnvVar.choice`、`DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` 长度不匹配、`DEEPINFER_MAX_TOP_LOGPROBS` 8 字节向上取整及 `get_runtime_backtracking_tokens`！ |
| **2** | **补全 `DecodePerfCache` 并发与过期单测** | 💻 **仅需 CPU** | `deepinfer/worker/decode_perf_cache.py`<br>新建 `tests/unit/test_decode_perf_cache.py` | 用 `tmp_path` + mock `dist` 测试文件名解析、TTL 过期、**2 小时清理宽限期 (`ttl_s + 7200`)**、损坏 JSON 降级和 batch_sizes 不匹配拒绝！ |
| **3** | **补全 `XGrammarMatcher` 状态机与回滚单测** | 💻 **仅需 CPU** | `deepinfer/structure_output/matcher.py`<br>新建 `tests/unit/test_so_matcher.py` | 测试 `_kmp_failure` 边界、`trigger_token_ids` + `bound_token_id` 强制推送、以及投机多步前瞻后的精确 `rollback(steps)`！ |
| **4** | **补全 `npu_ops/patch_imports.py` 懒补丁单测** | 💻 **仅需 CPU** | `deepinfer/npu_ops/patch_imports.py`<br>新建 `tests/unit/test_patch_imports.py` | 验证不污染 `sys.modules`、重复目标注册报错、替换模块内部自引用自动绕过、以及首次调用才触发懒解析！ |
| **5** | **补全 `deep_cluster/hardware/` 拓扑模拟单测** | 💻 **仅需 CPU** | `deep_cluster/hardware/{device,nvidia,ascend}.py` | 这些模块已经贴心预留了 `_root: Path` 依赖注入参数！只需在 `tmp_path` 构造假 `/proc` 与 `/sys` 树即可测完多平台探测与 NUMA 解析！ |
| **6** | **修正 `scheduler.hpp` 抢占注释偏差 & 图分桶边界单测** | 💻 **仅需 CPU** | `csrc/engine/scheduler.hpp:601`<br>`deepinfer/worker/cuda_graph_runner.py` | 核实并修正 L601 注释与 L669 实际淘汰最长 `output_len` 的表述偏差；并为 `build_graph_batch_sizes` / `select()` 补齐边界单测。 |
| **7** | **完善 `SharedLayerTopology` 候选块约束校验** | 💻 **CPU / GPU** | `deepinfer/model_executor/models/v4_modules/cross_layer.py:165` | 源码中明确留有 `# TODO(candidate):` 注释，可结合 `tests/unit/` 补齐跨层候选块配置的严格边界校验！ |
| **8** | **昇腾 NPU 算子 TODO 优化** | 🔴 **需 Ascend 950** | `tilelang_ops/asc/fused_sample.py:411`<br>`layers/rotary_embedding.py:98` | 源码实存两处性能 TODO：优化昇腾 `fused_sample` 的 `topk` 路径、优化 `rotary_embedding` 在 `head_num == 1` 时传 `positions=None` 的快路径！ |

> [!TIP]
> **提 PR 前的一个小建议**：在动手做较大的改动（如 #7、#8）前，建议先去 [deepseek-ai/DeepInfer Issues](https://github.com/deepseek-ai/DeepInfer/issues) 搜索是否已有相关讨论，或者开一个简洁清晰的 Issue 简述你的方案，确认与 Maintainer 方向一致后再动工！

---

## 8.7 附赠：高通过率 PR 描述模板与提交前自查清单

提交 PR 时，遵循 **Conventional Commits**（如 `test(unit): add unit tests for DecodePerfCache TTL and cleanup` 或 `fix(scheduler): align preemption comment with longest-output eviction`），并套用下面这份清晰模板：

```markdown
## Summary
- 简要说明本 PR 解决的问题或新增的能力（1-3 条要点）。

## Motivation & Invariants
- 为什么需要这个改动？它维护或修复了什么系统不变量？
- 对 NVIDIA GPU 与 Ascend NPU 双端的影响说明（无影响也请明确注明）。

## Verification
- [x] `ruff check --no-cache && ruff format --check --no-cache`
- [ ] `bash scripts/format_csrc.sh --check`（若改动 `csrc/`）
- [ ] `make stubgen` 且确认未误改动 `deepinfer/_C/eplb.pyi`（若改动 pybind11）
- [x] `python -m pytest -v -s tests/unit/test_xxx.py`（附上关键通过输出）
- [x] 确认热路径未引入隐式同步（未触发 `forbid_cuda_sync()`）
```

---

<div align="center">

## 🎉 恭喜你通关《DeepInfer 深度教程》！

从 E/P/D “超级厨房”全景，到 C++20 零开销调度、字节级显存精算与 YOCO 减半魔法，再到 DeepSeek-V4.1-Flash 的 MHC / Engram / DeepSelect / Wide-EP EPLB / DSpark 投机解码与双硬件算子栈——**你现在已经站在了当今大模型推理系统工程的最前沿！**

🚀 **去挑一个 Good First PR，把你的名字写进 `deepseek-ai/DeepInfer` 的 Contributors 列表里吧！**

[← 上一章：三合一图捕获与双硬件架构](07-graphs-tilelang-and-multi-hardware.md) | 🏠 [返回教程首页](../README.md)

</div>
