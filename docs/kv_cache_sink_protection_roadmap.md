# KIVI Sink-Aware KV Cache 量化优化路线规划

> 依据：当前仓库实现、《KV Cache量化优化.md》研究方案、`docs/benchmark_runner.md` 与现有 LongBench/efficiency 基准入口。
>
> 目标：将研究设想推进为可验证、可复现实验、可写论文的工程实现。
>
> **2026-12-08 重心调整**：由“层间异质性 Sink 保护预算分配 + 解码期延迟量化”调整为 **“固定 FP 预算下的 KV Cache 保护：模型级前缀检测、层间 sink 保护分配，以及近端残差窗与远端保护的预算切分”**（`B_l = fp + P_l + R`）。M4 以可解释负结果收口，新增 M4.5 承载前缀登记表与等字节切分实验。详见 `docs/project_pivot.md`。
>
> 状态日期：2026-12-08（模型策略：Llama-first，Qwen2.5 后置到 M5.5，见第 10 节）

---

## 1. 项目现状盘点

### 1.1 已具备的基础

| 能力 | 当前状态 | 相关位置 |
|---|---|---|
| KIVI 模型实现 | 已支持 Llama / LongChat / Mistral 的 KIVI 路径，包含 K/V 量化、recent FP residual window、Flash/CUDA attention 路径 | `models/llama_kivi.py`、`models/mistral_kivi.py`、`quant/` |
| 统一 benchmark 入口 | 规划中：当前 checkout 尚未包含 `benchmark.py` / `benchmarks/`；现有入口为 `pred_long_bench.py` + `eval_long_bench.py` | `pred_long_bench.py`、`eval_long_bench.py` |
| LongBench 评价 | 已有 8 任务默认子集与 LongBench-E 13 任务；样本筛选需改代码 | `pred_long_bench.py`、`config/` |
| 效率评价 | `mem_spd_test.py` 提供固定 batch/长度下的耗时与 CUDA peak memory | `mem_spd_test.py` |
| 数据/模型解析 | 当前直接使用 HF `datasets` / `from_pretrained`；ModelScope 优先解析在路线中规划 | `utils/data.py`、`utils/process_args.py` |
| 研究设计 | 已明确研究问题、核心创新、baseline、消融、风险与 8 周初步计划 | `KV Cache量化优化.md` |

### 1.2 尚未具备的关键能力

1. **Attention 统计采集**：当前推理路径未提供统一的层/头/token attention score hook，Flash attention 下不能直接拿到完整注意力矩阵。
2. **Sink 分数与层间预算分配**：尚未实现 token sink score、top-M attention mass、KIVI fake-quant 重构误差和最大余数预算分配。
3. **Token 级保护路径**：当前 KIVI residual/full cache 基本按连续位置切分；尚未支持每层 scattered token indices 与 protected FP pool。
4. **Decode 延迟量化机制**：尚未实现解码期 score 更新、观察窗、滑出决策、动态 FP slot 与低频重排。
5. **Fake-quant 精度原型**：尚未提供“protected token 保持 FP、其他 token KIVI quantize/dequantize 后拼回”的独立原型。
6. **逻辑双池 cache 与分段 attention**：尚未实现 FP protected pool、KIVI quantized pool、recent FP window 的三段统一索引与 online softmax 合并。
7. **基准扩展**：当前 runner 已有 LongBench、synthetic efficiency 与 WikiText-2 PPL（`ppl_eval.py`），尚缺 RULER/NIAH、GSM8K、MBPP/HumanEval 等研究方案要求的评测。
8. **可复现实验管理**：当前 CSV 主要记录量化配置和总体指标，尚不足以完整记录 sink 策略、预算向量、校准集、随机种子、校准开销和 metadata 开销。

---

## 2. 总体目标与研究判断

### 2.1 总目标

在固定 KIVI 量化设定与固定有效 FP byte budget 下验证：

1. 基于层间 sink 依赖分数的 token 保护，相对 KIVI 全量化 baseline 能恢复多少全 FP 收益（以 `all_prefill` 为保护族上界；它保护全部 prefill token、decode token 仍量化，LongBench 另用真实 FP16 参考），并用一个“层间统一固定窗口（32 层保护同一段位置 2–11，320 槽）”的对照说明 sink attention 信号的不可替代性；`key_norm` 属于 **proxy 模式**的方法，只作旧版 proxy 诊断、**永不作为对照组**（proxy 模式后续会优化）；层间异质分配作为方法设定保留，但其实测单独贡献仅作方向性证据；
2. 在每层固定 FP 预算 `B_l = fp + P_l + R` 下，近端残差窗 `R` 与远端保护 `P_l` 的最优切分是什么（M4 已用可解释负结果关闭“decode 延迟量化”分支，见 `docs/project_pivot.md`）；
3. 模型级前缀先验 `fp` 能否自动检测、可移植地替代手工设定，并在同等 PPL 下节省预算；
4. 该方法在精度、显存、延迟和 metadata 开销之间能否取得可解释 trade-off。

### 2.2 技术主线

```text
Stage A: 可观察
    hook / fallback proxy 采集层、头、token attention 统计

Stage B: 可分配
    离线估计 layer score A_l / E_l / L_l
    检测模型级前缀长度 fp，写入登记表
    按 FP byte budget 生成 P_l，满足 B_l = fp + P_l + R

Stage C: 可保护
    fake-quant：protected token 保持 FP，其他 token KIVI 量化后反量化
    验证算法精度收益

Stage D: 可切分（2026-12-08 替代原“可解码”）
    近端残差窗 R 与远端保护 P_l 的等字节切分
    decode 回归 KIVI 原生，无观察窗、无动态槽

Stage E: 可系统化
    logical dual-pool cache + segmented attention
    真实显存/延迟 kernel 原型
```

### 2.3 分阶段主张控制

为避免系统实现风险影响研究结论，路线采用“结论逐级解锁”的方式：

| 阶段 | 允许的论文/报告主张 |
|---|---|
| Fake-quant 原型 | 只报告精度变化与理论 FP byte accounting，不声称真实显存节省或端到端加速 |
| Logical dual-pool | 可报告逻辑显存占用、Python/PyTorch 原型开销与正确性验证 |
| Segmented kernel | 才可报告端到端 latency、peak memory 与 tokens/s |

---

## 3. 路线阶段规划

## M0：Llama 原始项目跑通、基线冻结与模型策略确认

**周期建议：0.5–1 周**

### 目标

先在 Llama 路径上把原始 KIVI 项目完整跑通，获得可信、可复现的 FP16/BF16 与 KIVI 默认基线；同时确认整体模型策略为 **Llama-first（L1）**：M1–M5 全部在 `meta-llama/Llama-3.1-8B-Instruct` 上完成并冻结，Qwen2.5 的移植与跨模型复跑后置到 M5.5（见第 10 节）。M0 不接入 Qwen，避免把模型移植风险混入算法验证。

### 任务

#### M0.1 跑通 Llama 路径的原始项目

1. 安装与编译：
   - 按 `pyproject.toml` 安装主包：`pip install -e .`；
   - 编译 CUDA 算子：`cd quant && pip install -e .`；
   - 记录 GPU 型号、CUDA / PyTorch / Transformers / flash-attn 版本。
2. 静态检查：`python -m compileall models quant utils metrics.py`。
3. 示例链路：
   - `python example.py`（Llama-3.1-8B-Instruct，GSM8K 5-shot）；
   - `python long_context_example.py`（passkey 检索）；
   - `python mem_spd_test.py`（耗时与 peak memory；脚本默认是 Llama-2-7b，当前只做 Llama-3.1-8B，需显式传 `--model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct`）。
4. LongBench 链路：
   - 用 Llama-3.1-8B-Instruct 跑一组 smoke（Llama-2-7b 自 2026-11-26 起暂停，见 M0.2）；
   - 确认预测与评分链路正常，记录异常样本与长度。
5. 固定 KIVI 参数并记录：`k_bits`、`v_bits`、`group_size`、`residual_length`，确认 `residual_length` 是 `group_size` 的整数倍。
6. 整理 Llama 路径限制清单：
   - eager 路径仅支持 MHA，GQA 必须走 flash 路径；
   - 推理路径强制 `config.use_flash=True`；
   - 依赖固定在 `transformers==4.43.x`；
   - Llama-3.x 必须使用 fast tokenizer（根目录只有 `original/tokenizer.model`，slow 路径会报 `TypeError: not a string`）。

#### M0.2 确认模型策略（Llama-first，Qwen 后置）

1. 与用户确认第 10 节的 L1 执行模式：M1–M5 只使用 `meta-llama/Llama-3.1-8B-Instruct` 作为唯一模型。**Llama-2-7b（原 MHA 回归角色）自 2026-11-26 起暂停**，不进入 M0–M5 的任何实验、基线表与验收；MHA / eager 路径在本轮不做验证，留作后续需要时再补。
2. 确认 Qwen2.5 的角色：`Qwen/Qwen2.5-1.5B-Instruct` 用于 M5.5 移植开发与低成本复跑，`Qwen/Qwen2.5-7B-Instruct` 为最终主模型候选，但**不在 M0–M5 执行**。
3. 产出选型记录：模型 revision、选择理由、M5.5 的 Go/No-Go 条件与降级方案（见 10.3–10.4）。
4. 明确不做的事：M0 不新增 `models/qwen2_kivi.py`，不修改模型 loader，不引入 Qwen 专用 tokenizer/chat template 逻辑。

#### M0.3 冻结基线

1. 保存 FP16/BF16、KIVI 2-bit、可选 KIVI 4-bit 的 baseline。
2. 记录 seed、dtype、GPU、CUDA 版本、代码 commit 与 dirty 状态、完整配置。
3. 同配置重复运行至少 3 次，确认波动可解释。
4. **补充连续指标 PPL**：LongBench 的 F1/ROUGE/accuracy 粒度太粗，4k 截断下 2-bit 平均只掉 0.59 分，与评分噪声同量级；WikiText-2 的 perplexity 是逐 token 连续损失，对量化误差更灵敏。**必须在 decode 步测量**：KIVI 的 prefill attention 用的是全精度 K/V，量化只写进 cache 供后续步读取，任何"每窗一次 prefill"的指标（PPL、logits 差、hidden 差）对 2/4/16 bit 都恒等。PPL 一律**相对同一 commit 的 FP16 报告 delta**，不报绝对值。

> **执行约定（2026-11-26）**：先用单次评分结果冻结 `baseline_v1`（FP16 51.32 / KIVI-2bit 50.73 / KIVI-4bit 51.18，LongBench 8 任务、4k 截断），M1–M5 以此为对照锚；第 3 条「重复 3 次」推迟到有时间时补跑，补完发布 `baseline_v2`，`baseline_v1` 标记 superseded 但保留。详见 `docs/m0_llama_baseline.md` 第 3.1 节。

**为什么第 4 条只做 PPL、不做 RULER/NIAH**：仓库原本没有任何 PPL / RULER runner（见 1.2 节的评测缺口）。24GB 的 3090 已把 LongBench 截到 4096，而 NIAH / RULER 的价值在 32k–128k，4k 下几乎是送分题；同时长上下文的显存瓶颈是 `T × vocab` 的 logits 张量（4k ≈ 1.0GB、32k ≈ 7.8GB、120k ≈ 28.7GB，已超过整卡容量），而不是 KV（KIVI-2bit 每 token 约 16KB，FP16 为 128KB）。因此 M0 只补一个便宜且灵敏的 PPL 锚点，RULER / NIAH 仍留在 M3。

### 建议文件与模块

```text
config/model2path.json      # 补充 Llama-3.1-8B 与 Llama-2-7b 的路径/别名
config/model2maxlen.json    # 补充两个模型的 LongBench 有效长度
scripts/verify_llama_baseline.py  # 可选：Llama prefill/decode/9 元组 cache smoke
docs/                       # 记录环境、基线命令、模型策略与选型结论
```

Qwen2.5 相关文件（`models/qwen2_kivi.py`、Qwen loader 分支、Qwen 配置）统一在 M5.5 引入，不在 M0 创建。

### Llama 基线检查清单

1. **模型加载**
   - 使用 `LlamaForCausalLM_KIVI`，并设置 `config.use_flash=True`；
   - 量化参数必须在 `from_pretrained` 之前写入 config；
   - Llama-3.1-8B 走 GQA flash 路径（M0–M5 唯一验证路径）。eager / MHA 路径（原计划用 Llama-2-7b 覆盖）已暂停，不在 M0–M5 验收范围内。
2. **Cache 边界**
   - prefill 覆盖 `T <= R`、`T > R`、`T % R == 0` 三种切分；
   - decode 1 步与 `R+1` 步后，cache 形状与末位 `kv_seq_len` 正确。
3. **Tokenizer / prompt**
   - Llama-3.1 使用 `apply_chat_template`（Llama-2 原始 prompt 路径暂停）；
   - 生成参数在 FP 与 KIVI 之间保持完全一致。
4. **数值与功能验证**
   - KIVI 与 FP16 的 logits/PPL 偏差在预期范围，无 NaN；
   - 验证 `residual_length` 边界、RoPE 后 K 位置、causal mask 与 batch padding。
5. **基线命令**
   - `example.py`、`long_context_example.py` 与 LongBench smoke 各跑一次；
   - 保存模型 revision、tokenizer 配置、chat template hash 与生成参数。

### 验收标准

Llama 原始项目跑通：

- [x] `python -m compileall models quant utils metrics.py` 通过（2026-11-22，macOS / CPU-only）；
- [ ] CUDA 算子编译成功，`quant/gemv.py` 自测通过（待 GPU）；
- [ ] `example.py`、`long_context_example.py`、`mem_spd_test.py` 至少各成功运行一次（待 GPU）；
- [x] LongBench 预测与评分链路跑通（2026-11-26，Llama-3.1-8B 的 FP16 / KIVI-2bit / KIVI-4bit 均完成 8/8 任务预测并评分）；
- [ ] 已记录环境版本、KIVI 参数与 Llama 路径限制清单（固定参数与限制清单已完成，环境数值待 GPU 填写，见 `docs/m0_llama_baseline.md`）。

模型策略：

- [x] 已与用户确认 L1：M1–M5 使用 Llama-3.1-8B，Qwen2.5 后置到 M5.5；
- [x] 有书面选型记录，包含 Qwen 的角色、Go/No-Go 与降级方案（`docs/m0_llama_baseline.md`）；
- [x] M0 未引入任何 Qwen 专用代码或配置（已 grep 确认）；
- [x] 模型范围收敛：2026-11-26 起只在 `Llama-3.1-8B-Instruct` 上做实验，Llama-2-7b 暂停。

基线冻结：

- [x] Llama-3.1-8B 的 FP16 / KIVI-2bit / KIVI-4bit baseline 预测与分数已记录，并已冻结为 **`baseline_v1`**（51.32 / 50.73 / 51.18，见 `docs/m0_llama_baseline.md` 第 3.1、6.3 节）；
- [ ] 同配置重复运行至少 3 次，波动可解释（当前 2 次运行、仅 1 次评分；已按 `baseline_v1` 临时冻结，重跑后发布 `baseline_v2`）；
- [ ] PPL 补充指标已记录（FP16 参考 + KIVI-2bit / 4bit 的 delta）；`ppl_eval.py` 已就绪，命令见本节第 7 步，待 GPU 执行；
- [x] 失败 run 也落盘并保留错误原因（`scripts/m0_baseline.py run` 已落盘 30 次 `rc=1`，原因待汇总）；
- [x] 主模型与主量化配置已明确，后续实验不随意改变（L1 + KIVI 2/2/32/128，见 `docs/m0_llama_baseline.md`）。

### M0 当前实施状态

**进行中：Llama-3.1-8B 的 LongBench 预测与评分已完成；3 次重复、示例链路与峰值显存待补。** 2026-11-22 记录，2026-11-26 更新：

- M0.1 Llama 原始项目跑通：
  - ✅ 静态检查 `python -m compileall models quant utils metrics.py` 通过（macOS / CPU-only 环境）；
  - ✅ 模型配置补齐：`config/model2maxlen.json` 增加 `Llama-3.1-8B-Instruct` / `Meta-Llama-3.1-8B-Instruct`（原 120000；2026-11-25 因 3090 24GB 显存下调为 4096）与 `Llama-2-7b-ms`（4096），`config/model2path.json` 增加对应别名；
  - ✅ 兼容性修复：Llama-2 默认 ModelScope id 改为 `modelscope/Llama-2-7b-ms`（原 `LLM-Research/llama-2-7b-hf` 不存在）；Llama-3.x 改走 fast tokenizer（`utils/tokenizer_utils.py`），避免 slow tokenizer 在无根目录 `tokenizer.model` 时报 `TypeError: not a string`；
  - ✅ 基线记录工具 `scripts/m0_baseline.py`（`check` / `env` / `run`）；
  - ✅ 数据集本地优先 + ModelScope：`utils/modelscope_hub.py` 新增 `load_long_bench_task` / `load_gsm8k_split`。下载前依次检查 `--data_dir`（或 `LONGBENCH_DATA_DIR` / `GSM8K_DATA_DIR`）、`<cache_dir>/longbench/data` 与 `<cache_dir>/gsm8k` 的已解压副本、本机 ModelScope snapshot；都没有才下载 LongBench `ZhipuAI/LongBench` 的 `data.zip`（约 114 MB）或 `modelscope/gsm8k` 声明的 jsonl。`pred_long_bench.py` / `example.py` 不再访问 `huggingface.co`（`--data_source hf` 仍可显式切回）；
  - ✅ 默认下载目录：未显式传 `--cache_dir` 时，ModelScope 模型落 `~/data/modelscope/`，HF 模型落 `~/data/hf/hub/`，HF 数据集落 `~/data/hf/datasets/`，LongBench / GSM8K 解压副本落 `~/data/datasets/{longbench,gsm8k}/`；根目录可用 `KIVI_DATA_DIR` 覆盖；
  - ⏳ CUDA 算子编译、`quant/gemv.py`、`example.py`、`long_context_example.py`、`mem_spd_test.py` 待 GPU 机器执行（LongBench 预测与评分链路已于 2026-11-26 跑通）。
- M0.2 模型策略确认：✅ 已与用户确认 **L1**；书面选型记录见 `docs/m0_llama_baseline.md`；M0 未引入任何 Qwen 代码/配置（已 grep 确认）。
- M0.3 基线冻结：✅ 2026-11-26 在 8×RTX 3090 上完成 Llama-3.1-8B 的 FP16 / KIVI-2bit / KIVI-4bit 各 2 次完整预测（`rc=0`，8/8 任务），并对第 2 次预测评分；**该结果已指定为 `baseline_v1`**（FP16 51.32 / KIVI-2bit 50.73 / KIVI-4bit 51.18），M1–M5 以它为对照锚，详见 `docs/m0_llama_baseline.md` 第 3.1、6.3 节。⏳ 仍缺：PPL 补充指标（`ppl_eval.py` 已就绪，待执行）、第 3 次重复与独立评分（重跑后发布 `baseline_v2`）、峰值显存（需 `mem_spd_test.py`）、`example.py` / `long_context_example.py` 示例链路。Llama-2-7b 组暂停执行。

非 GPU 环境说明：当前开发机为 macOS、无 NVIDIA GPU、CPU-only torch 2.15，项目依赖（transformers / datasets / modelscope / triton / flash-attn）未安装，因此 GPU 项无法在本机完成。

### M0 验证命令

非 GPU 部分（当前机器可执行）：

```bash
# 静态检查
python -m compileall models quant utils metrics.py

# 数据集加载：本地优先，缺失时才从 ModelScope 下载（无 GPU 即可验证）
# 第二次执行应只打印 loading ...，不再出现 downloading
python - <<'PY'
from utils.modelscope_hub import load_long_bench_task, load_gsm8k_split
print(len(load_long_bench_task("qasper", cache_dir="./cached_models")))
print(len(load_gsm8k_split("test", cache_dir="./cached_models")))
PY

# 默认下载根目录：默认 ~/data，KIVI_DATA_DIR 可覆盖
KIVI_DATA_DIR= python - <<'PY'
from utils.modelscope_hub import default_data_root
print(default_data_root())
PY

# 固定量化配置校验（residual_length 必须是 group_size 的整数倍）
python scripts/m0_baseline.py check \
    --k-bits 2 --v-bits 2 --group-size 32 --residual-length 128

# 环境 / 版本 / git 状态记录（GPU 机器上执行，结果补入 docs/m0_llama_baseline.md）
python scripts/m0_baseline.py env --out results/m0_baselines/env.json
```

当前验证状态（2026-11-22）：静态检查通过；`m0_baseline.py check` 对冻结配置返回 `ok: true`、对 `residual_length=100, group_size=32` 正确报错。CUDA、示例、LongBench 与基线重复运行均待 GPU 执行，结果将补入 `docs/m0_llama_baseline.md`。

### M0 GPU 验证命令（待执行）

以下命令需要在具备 NVIDIA GPU、CUDA toolkit 与完整依赖的机器上按顺序执行；结果补回 `docs/m0_llama_baseline.md`。

#### 1. 安装与编译

```bash
conda create -n sinkbudget python=3.10 -y
conda activate sinkbudget
pip install --upgrade pip
pip install -e .

# CUDA 扩展必须关闭 build isolation，否则隔离构建环境里没有 torch
cd quant
pip install -e . --no-build-isolation
cd ..
```

#### 2. 环境记录与配置校验

```bash
python scripts/m0_baseline.py env --out results/m0_baselines/env.json
python scripts/m0_baseline.py check \
    --k-bits 2 --v-bits 2 --group-size 32 --residual-length 128
```

#### 3. 静态检查与 CUDA 算子自测

```bash
python -m compileall models quant utils metrics.py

# 注意：quant/gemv.py 与 quant/test.py 顶部硬编码了 CUDA_VISIBLE_DEVICES=2，
# 运行前按机器情况调整。
python quant/gemv.py
(cd quant && python test.py)
```

#### 4. 示例链路

```bash
python example.py
python long_context_example.py
python mem_spd_test.py
```

#### 5. LongBench smoke（Llama-3.1-8B）

```bash
bash scripts/long_test.sh 0 2 2 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct
python eval_long_bench.py --model Meta-Llama-3.1-8B-Instruct_4096_2bits_group32_residual128
```

Llama-2-7b 的对应命令（`bash scripts/long_test.sh 0 2 2 32 128 modelscope/Llama-2-7b-ms`）自 2026-11-26 起暂停，仅保留备查。

#### 6. 基线矩阵：每个配置重复 3 次

成功与失败尝试都由 `scripts/m0_baseline.py run` 落盘到 `results/m0_baselines/`。

Llama-2-7b-ms（ModelScope 默认；HF 等价 `meta-llama/Llama-2-7b-hf`）—— **自 2026-11-26 起暂停，不执行**，命令保留备查：

```bash
python scripts/m0_baseline.py run --name llama2_fp16_longbench --repeat 3 -- \
    bash scripts/long_test.sh 0 16 16 32 128 modelscope/Llama-2-7b-ms
python scripts/m0_baseline.py run --name llama2_kivi2_longbench --repeat 3 -- \
    bash scripts/long_test.sh 0 2 2 32 128 modelscope/Llama-2-7b-ms
python scripts/m0_baseline.py run --name llama2_kivi4_longbench --repeat 3 -- \
    bash scripts/long_test.sh 0 4 4 32 128 modelscope/Llama-2-7b-ms
```

Llama-3.1-8B-Instruct

```bash
python scripts/m0_baseline.py run --name llama31_fp16_longbench  -- \
    bash scripts/long_test.sh 0 16 16 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct
python scripts/m0_baseline.py run --name llama31_kivi2_longbench  -- \
    bash scripts/long_test.sh 0 2 2 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct
python scripts/m0_baseline.py run --name llama31_kivi4_longbench  -- \
    bash scripts/long_test.sh 0 4 4 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct
```

三张 3090 并行跑三组配置（推荐；每组独立 `--out-dir`，避免 `env.json` / `manifest.jsonl` 并发覆盖）：

```bash
mkdir -p logs

nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m0_baseline.py run \
    --out-dir results/m0_baselines/llama31_fp16 \
    --name llama31_fp16_longbench --repeat 2 -- \
    bash scripts/long_test.sh 4 16 16 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct \
    > logs/llama31_fp16.log 2>&1 &

nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m0_baseline.py run \
    --out-dir results/m0_baselines/llama31_kivi2 \
    --name llama31_kivi2_longbench --repeat 2 -- \
    bash scripts/long_test.sh 5 2 2 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct \
    > logs/llama31_kivi2.log 2>&1 &

nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m0_baseline.py run \
    --out-dir results/m0_baselines/llama31_kivi4 \
    --name llama31_kivi4_longbench --repeat 2  -- \
    bash scripts/long_test.sh 7 4 4 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct \
    > logs/llama31_kivi4.log 2>&1 &

wait
```

- 三组分别占 GPU 0/1/2，各自独立加载 8B 模型，不做模型切分；
- 首次并行前先确认 LongBench 数据已缓存，避免三个进程同时下载/解压；
- 先做链路 smoke 时可把 `--repeat 3` 改为 `--repeat 1`；
- `wait` 只等三组结束，不合并结果；分数仍需分别跑 `eval_long_bench.py`。

注意：`long_test.sh` 每次运行会覆盖同名 `pred/` 目录。若需保留逐次分数，把评分与结果复制接进 `run` 命令：

```bash
python scripts/m0_baseline.py run --name llama31_kivi2_r1 --repeat 1 -- \
    bash -c 'bash scripts/long_test.sh 0 2 2 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct && \
             python eval_long_bench.py --model Meta-Llama-3.1-8B-Instruct_4096_2bits_group32_residual128 && \
             cp pred/Meta-Llama-3.1-8B-Instruct_4096_2bits_group32_residual128/result.json \
                results/m0_baselines/llama31_kivi2_r1_result.json'
```

#### 7. PPL 补充基线

LongBench 在 4k 截断下降幅太小（2-bit 平均 −0.59），需要连续指标补充判读。`ppl_eval.py` 用 WikiText-2 算逐 token 的**续写损失（在 decode 步测量）**，**固定相对 FP16 报告 delta**。

```bash
# 1) FP16 参考（先跑这个，后面都以它为基准）
nohup python ppl_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 16 --v_bits 16 \
    --json_out results/sink/ppl/llama31_fp16_4k.json

# 2) KIVI-2bit / 4bit，直接打印 delta
nohup python ppl_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --reference results/sink/ppl/llama31_fp16_4k.json \
    --json_out results/sink/ppl/llama31_kivi2_4k.json

nohup python ppl_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 4 --v_bits 4 \
    --reference results/sink/ppl/llama31_fp16_4k.json \
    --json_out results/sink/ppl/llama31_kivi4_4k.json
```

口径（不要改，否则跨阶段不可比）：

- **只在 decode 步测量**。KIVI 的 prefill attention 用的是刚投影出来的全精度 K/V，量化发生在其后、只写进 cache（`models/llama_kivi.py` 里 `_flash_attention_forward` 在前，打包在后）。因此"每窗一次 prefill"的 PPL 对 2/4/16 bit **逐位相同**——2026-11-27 实测三组 `nll_sum` 完全一致，就是在这一步踩的坑。脚本现在的口径是「512 token 前缀 prefill + 2048 步 teacher-forced decode」，每个评分位置都读取量化后的历史。
- 报告的指标是**「给定前缀后的续写损失」**，不是标准 WikiText PPL：三组之间可比，但**不能**与 KIVI 论文的 PPL 绝对值相比。JSON 里 `metric` 字段固定标注。
- 窗口 `--windows 8`，在语料上等距取；贪心解码、无采样，`--batch_size 8` 只影响并发窗口数，不影响数值。
- 不能改成"整块 chunk + past 一起喂"：KIVI 的 decode 分支断言 `value_full_length == residual_length + 1`，只支持单 token 增量。
- 数据三级优先：`--data_file` → `<KIVI_DATA_DIR>/datasets/wikitext/wikitext-2-raw-v1_test.txt` → 本地 `wikitext.py` 数据集脚本（`datasets.load_dataset`，不经过 `modelscope.msdatasets`，规避 `datasets==2.16.1` 的 `LargeList` 导入失败）。首次跑完缓存成纯文本，之后离线可跑。
- 只报相对 FP16 的 `delta`，不报绝对 PPL：instruct 模型续写 WikiText 的绝对值没有意义。
- `--reference` 与 `--json_out` 不得指向同一文件（脚本已加硬检查；出现 `delta: +0.0000 (+0.00%)` 说明自比了）。
- 显存：前缀 prefill 的 logits 是 `windows × prefill_length × vocab`，8×512 时约 1.0 GB；权重 15 GB，整机约 19 GB。默认参数下每个配置约 3–5 分钟（2048 步 decode）。

#### 8. 结果归档

- 把各 `--out-dir` 下的 `env.json`（如 `results/m0_baselines/llama31_fp16/env.json`）中的 GPU / CUDA / 依赖版本填入 `docs/m0_llama_baseline.md` 第 4 节；
- 把 3 次重复的分数与波动填入第 6.3 节；
- 把 PPL 的 `delta`（FP16 / KIVI-2bit / KIVI-4bit）填入第 6.3 节，JSON 放在 `results/sink/ppl/`；
- 把失败 run 的 `returncode` / `stderr` 与原因填入第 8 节；
- 全部通过后，把本节 M0 验收勾选更新为完成。

---

## M1：Attention 统计与 Sink 分数原型

**周期建议：1 周**

### 目标

先实现“可观察”，解决所有后续策略依赖的核心数据源。

### M1 架构图

M1 的关键边界是：**校准在独立进程内完成，KIVI 推理路径完全不变**。exact 与 proxy 只是 token score 的两种来源，后续的 top-M、`A_l`、跨样本聚合与相关性报告共用同一套代码。

```mermaid
flowchart TD
    subgraph DATA["校准数据（与评测集隔离）"]
        D1["LongBench narrativeqa（默认，非评测任务）"]
        D2["--calibration-jsonl（外部 held-out 集）"]
        GUARD["EVAL_TASKS 泄漏守卫"]
        D1 --> GUARD
        D2 --> GUARD
    end

    subgraph CAL["独立校准进程：kivi_sink/bench/calibration.py（不加载 KIVI 量化路径）"]
        MODEL["HF AutoModelForCausalLM<br/>eager（exact/both）或 SDPA（proxy）"]
        GUARD --> MODEL

        MODEL --> EXACT["exact：output_attentions=True<br/>attn [L, H, T, T]"]
        MODEL --> PROXY["proxy：只读 forward hook<br/>捕获 self_attn.k_proj 输出"]

        EXACT --> AS1["attention_stats.py<br/>attention_mass_from_weights"]
        PROXY --> AS2["attention_stats.py<br/>key_norm_scores（RoPE 不变）"]

        AS1 --> SCORE["token score [T]<br/>在 heads 与 query 范围上平均"]
        AS2 --> SCORE

        SCORE --> AL["sink_score.py<br/>每层 top-M → A_l"]
        AL --> AGG["跨样本聚合：mean / median / std<br/>bootstrap CI / 样本间 Spearman"]

        AS1 -. "both：同一次 eager forward" .-> CORR["exact vs proxy Spearman"]
        AS2 -. "both：同一次 eager forward" .-> CORR
    end

    subgraph OUT["产物（独立文件，不写入模型 checkpoint）"]
        JSON["calibration.json<br/>config / metadata / samples / layers / correlation"]
        CSV["calibration.csv<br/>逐层 A_l 统计"]
        NPZ["token_scores.npz（可选）"]
    end
    AGG --> JSON
    AGG --> CSV
    SCORE --> NPZ

    subgraph KIVI["KIVI 推理 / M0 基线路径（M1 不修改）"]
        ENTRY["example.py / long_context_example.py<br/>pred_long_bench.py / mem_spd_test.py"]
        MAIN["*_KIVI 模型 + flash attention<br/>+ 9 元组量化 cache"]
        ENTRY --> MAIN
    end
    CAL -. "无调用 / 无 hook / 无 import" .-> KIVI
```

读图要点：

- **exact** 走 HF eager 的 `output_attentions=True`，直接得到 causal attention 矩阵；**proxy** 走 SDPA + 只读 `k_proj` hook，用 key norm 作为 flash-compatible 替代。两种模式都不修改模型输出。
- `both` 模式在同一次 eager forward 中同时收集 exact attention 与 `k_proj`，因此可以逐层报告 token score 的 Spearman 相关性和逐样本 `A_l` 相关性。
- 所有产物写到 `results/sink/calibration/`，与模型权重、KIVI cache、M0 基线记录分离；校准进程不会向 KIVI 路径注册 hook，也不会改变基准/生成进程。

### 任务

1. 新建 calibration 模块，不侵入 KIVI 主路径：
   ```text
   kivi_sink/
     __init__.py
     attention_stats.py
     sink_score.py
     bench/calibration.py
   ```
2. 支持两种统计模式：
   - **exact mode**：小模型或单层诊断使用 eager/sdpa attention，导出 attention score；
   - **flash-compatible mode**：主模型若无法直接取 attention，则使用 fallback proxy，并单独验证 proxy 与 exact score 的相关性。
3. 实现 token sink score：
   - 对 prefill query 和 head 求平均；
   - 可配置使用全部 query 或最后 25% query；
   - 按 batch sample 独立统计，避免跨样本混淆。
4. 实现层间 sink 依赖：
   - 每层取 token score top-M；
   - 累加 attention mass；
   - 跨校准样本 mean / median 聚合；
   - 输出稳定性指标与 bootstrap 区间。
5. 建立校准数据入口：
   - 第一阶段可使用 LongBench 长输入任务外的公开校准集；
   - 必须与测试集隔离，避免数据泄漏。
6. 增加单元测试：
   - causal mask 正确性；
   - score 归一化范围；
   - top-M 排序；
   - 多 batch/多 head 聚合。

### 关键设计约束

- Hook 只读，不改变模型权重与生成结果；
- exact mode 用于算法研究，不作为第一阶段效率结论依据；
- score 缓存使用独立文件，不混入模型 checkpoint。
- **M1 只新增 `kivi_sink/` 与 `tests/`，不修改 `models/`、`quant/`、`pred_long_bench.py`、`eval_long_bench.py`、`utils/` 的默认执行路径**；M0 的 LongBench / smoke / `mem_spd_test.py` 指标必须能在 M1 后原样复现。
- exact mode 通过独立的校准进程（独立加载 HF eager/sdpa 模型，或只读 `register_forward_hook` 重算 QK^T）实现；**不得放宽 `LlamaAttention_KIVI` 的 `use_flash=True` 断言，不得让 KIVI 主路径退回 sdpa/eager**。
- 不在 attention forward 热路径插入统计分支；需要 hook 时只在**校准进程**内注册，基准/生成进程不注册任何 hook。
- 模块 import 时不修改全局状态（随机种子、`torch.backends.*`、`torch.use_deterministic_algorithms`、默认 dtype 等）；校准 seed 仅在校准进程内设置。
- 新增依赖只进入测试/校准的可选依赖，**不改变 `pyproject.toml` 中 torch / transformers / flash-attn 的版本约束**。
- 校准数据加载不改变 `utils/modelscope_hub.py` 等共享 loader 的既有行为；如需扩展，新增参数默认保持现状。

### 交付物

- `kivi_sink/attention_stats.py`
- `kivi_sink/sink_score.py`
- `kivi_sink/bench/calibration.py`
- `kivi_sink/bench/report.py`
- `tests/test_sink_score.py`、`tests/test_report.py`
- 校准统计 JSON/CSV 示例

### 验收标准

- [ ] 能为每个样本输出每层 token score；
- [ ] 能汇总得到 `A_l` 与跨样本稳定性；
- [ ] exact 与 proxy 模式的 Spearman 相关报告可用；
- [ ] 校准过程不改变原模型输出。
- [ ] 路径隔离检查：`git diff <M0 基线冻结 commit>..<M1 commit> -- models/ quant/ pred_long_bench.py eval_long_bench.py utils/` 为空，或只包含已记录且不影响默认执行路径的改动；
- [ ] M0 回归检查：用 M0 冻结的配置与 seed 重跑 LongBench、`mem_spd_test.py` 与 `ppl_eval.py`，分数在既定容差内，耗时与峰值显存无系统性变化；若有变化，记录原因并重新基线化，不允许静默覆盖 M0 数字。对照锚为 `baseline_v1`（FP16 51.32 / KIVI-2bit 50.73 / KIVI-4bit 51.18）；PPL 以 FP16 的 delta 为准。**注意**：`baseline_v1` 是单次评分、没有方差，因此容差只能先按约定值取（建议 LongBench 逐任务 ±1.0 分、平均 ±0.5 分，贪心解码下理想值应为 0；PPL 建议相对 delta ±0.5%），等 `baseline_v2` 有 3 次重复后再换成实测方差。

### M1 指标验证

校准产物由 `kivi_sink/bench/calibration.py` 生成，统一用 `kivi_sink/bench/report.py` 计算 M1 指标并给出 `pass / warn` 告警。M1 验证的不是精度收益，而是“统计量是否可用”。

#### 指标定义与判读

| 指标 | 来源字段 | 含义 / 判读 |
|---|---|---|
| `A_l` | `layers[].{exact,proxy}_A_mean` | 每层 top-M token 的归一化分数占比；exact 模式下即 top-M attention mass |
| 层间异质性 | `A_l` 的 range / CV / `excess_over_uniform` | range 与 CV 越大，层间差异越明显；`excess_over_uniform = mean(A_l) - top_M/T` 表示相对均匀分配的额外集中度 |
| 跨样本稳定性 | `correlation.*_layer_A_stability_spearman` | 校准样本之间 `A_l` 排序的一致性；低于阈值说明预算向量可能随样本翻转 |
| proxy token 相关性 | `correlation.token_spearman_per_layer` | exact 与 key-norm proxy 在逐 token 分数上的 Spearman |
| proxy 层分数相关性 | `correlation.layer_A_spearman_per_sample` | 两种分数得到的 `A_l` 排序是否一致 |
| CI 宽度 | `layers[].*_ci_low/high` | bootstrap 均值区间宽度，反映样本量是否足够 |

默认工程护栏：token Spearman ≥ 0.5、layer-A Spearman ≥ 0.5、跨样本稳定性 ≥ 0.7、可用样本数 ≥ 3；均可在命令行覆盖。这些阈值只用于发现实现或数据问题，不作为研究结论。

#### 当前可执行（CPU，无需模型）

```bash
python -m compileall kivi_sink tests
python -m unittest discover -s tests -v          # 67 项，含指标 report 的正负例

# 合成数据：验证指标计算与告警链路（随机 Q/K，不是研究信号）
python -m kivi_sink.bench.calibration --synthetic --mode both \
    --samples 3 --synthetic-layers 4 --max-length 64 --top-m 2 \
    --output results/sink/calibration/synthetic.json
python -m kivi_sink.bench.report \
    --input results/sink/calibration/synthetic.json \
    --min-samples 3 \
    --json-out results/sink/calibration/synthetic.report.json
```

合成数据的 proxy 相关性与稳定性通常低于阈值，这是预期结果：它只证明 report 的告警逻辑有效，不能据此判断 key-norm proxy 在真实模型上无效。

#### 研究指标（GPU，待执行）

```bash
# 1) exact 与 proxy 在同一次 eager forward 中采集
python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode both --max-length 512 --samples 8 \
    --output results/sink/calibration/llama31_both.json \
    --save-token-scores results/sink/calibration/llama31_both.npz

# 2) 计算 M1 指标与告警
python -m kivi_sink.bench.report \
    --input results/sink/calibration/llama31_both.json \
    --min-samples 8 \
    --json-out results/sink/calibration/llama31_both.report.json

# 3) 长上下文 proxy 校准（不物化 attention）
python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode proxy --max-length 4096 --samples 16 \
    --output results/sink/calibration/llama31_proxy.json
python -m kivi_sink.bench.report \
    --input results/sink/calibration/llama31_proxy.json --min-samples 16
    
python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode exact --max-length 512 --samples 8 \
    --output results/sink/calibration/llama31_exact.json

python -m kivi_sink.bench.report \
    --input results/sink/calibration/llama31_exact.json --min-samples 8

# 4) 前缀感知：固定保护前 K 个 token，拆出 prefix mass c_l 与残差 A_l
#    Llama-3-Instruct 取 K=2（BOS + start-header）；换模型 / template 需重扫前缀
python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode both --max-length 512 --samples 8 --force-prefix 2 --device 7\
    --output results/sink/calibration/llama31_both_prefix2.json \
    --save-token-scores results/sink/calibration/llama31_both_prefix2.npz \
    > logs/m1_prefix2.log 2>&1 &
python -m kivi_sink.bench.report \
    --input results/sink/calibration/llama31_both_prefix2.json --min-samples 8
```

判读顺序：

1. 先看 `layer_heterogeneity` 与 `excess_over_uniform`。若 `A_l` 接近 `top_M/T` 且层间 range 很小，说明层间 sink 差异不显著，按风险表转向 `E_l` 或 head 级统计。
2. 若 `A_l` 的层间差异几乎全部由前几个位置的 `prefix mass c_l` 贡献（`A_l ≈ c_l`、层排序高度相关），说明 full `A_l` 度量的是“固定前缀吸走多少注意力”，而不是可分配的次级 sink。此时固定保护前 `K` 个 token，并用 `force_prefix>0` 输出的残差 `A_l` 与 `c_l` 分开解读；残差 `A_l` 的跨样本稳定性与 exact-proxy 相关性单独看，不要沿用 full `A_l` 的结论。
3. 再看 `proxy_token_spearman` / `proxy_layer_spearman`。若相关性不足，exact 仅用于短窗口诊断，长上下文结论必须换更强 proxy（如 logit-LSE / activation outlier）。
4. 同时看 `cross_sample_stability` 与 `ci_width`。稳定性低时增加校准样本、改用 median 聚合或缩小 query 范围，并报告多校准集一致性。
5. 最后执行 M0 回归与路径隔离检查；`report` 只读取校准 JSON，不加载模型、不修改任何基线产物。

---

## M2：Fake-quant 保护与层间预算分配

**周期建议：1–1.5 周**

### 目标

在不修改 CUDA kernel 的情况下验证核心算法收益。

### M2 架构图

M2 的关键边界是：**离线算预算，在线用运行时 patch 验证，评测只跑 PPL**。`models/`、`quant/`、CUDA kernel 与 `use_flash=True` 断言都不改动；fake-quant 保留一份 FP 参照，因此精度信号可用，但没有显存/速度收益。

```mermaid
flowchart TD
    subgraph CAL["校准（独立进程，与评测集隔离）"]
        M1["M1 calibration JSON<br/>full / residual A_l"]
        CTX["LongBench narrativeqa<br/>或 --calibration-jsonl held-out 文本"]
        MEAS["kivi_sink.bench.measure<br/>prototype prefill（全 FP，不走量化 kernel）"]
        CTX --> MEAS
        MEAS --> VEC["A_l：top-M attention mass<br/>E_l：K/V fake-quant 重构误差"]
        M1 --> VEC
    end

    subgraph PLAN["离线预算（CPU 可独立运行）"]
        VEC --> ALLOC["kivi_sink.allocation<br/>最大余数法 → P_l<br/>uniform / random / reverse /<br/>attention / quant_error / combined"]
        ALLOC --> SPLIT["约束 1 ≤ P_l ≤ P_max<br/>S_l + D_l 按 eta 拆分<br/>force_prefix 不参与 P_l"]
        SPLIT --> PLANJSON["kivi_sink.config<br/>budget plan JSON（P/S/D/R）<br/>等 FP byte 校验"]
    end

    subgraph RUN["在线 prefill / decode（kivi_sink.prototype，运行时 patch）"]
        PLANJSON --> OPT["每层 LayerOptions<br/>budget = force_prefix + P_l"]
        OPT --> PATCH["enable_fake_quant<br/>替换 self_attn.forward<br/>（disable 可原样还原）"]
        PATCH --> SEL["kivi_sink.selection<br/>固定前缀 + 残差 top-S / 固定窗口<br/>attention / oracle / key_norm /<br/>random / first / fixed_window"]
        SEL --> CACHE["fake-quant cache<br/>K per-channel / V per-token<br/>scale-preserving：保护 token 覆盖回 FP"]
        CACHE --> ATTN["prototype attention<br/>量化池（替换后）+ FP 残差 / recent window<br/>普通 matmul + 单次 softmax"]
    end

    subgraph EVAL["评测（scripts/m2_oracle.py）"]
        ATTN --> PPL["decode-based WikiText PPL<br/>baseline / 各分配策略 / all_prefill"]
        PPL --> OUT["JSON：plans + A_l/E_l + PPL<br/>delta_vs_baseline + peak_mem"]
        OUT --> JUDGE["判读顺序<br/>all_prefill 上界 → sink attention vs KIVI baseline →<br/>层间统一固定窗口对照"]
    end

    KIVI["真实 KIVI：models/*_kivi.py + quant/ + kivi_gemv<br/>use_flash=True 断言（M2 不修改）"]
    CACHE -. "数值契约：与 quant/new_pack.py pack/unpack 对齐" .-> KIVI
    ATTN -. "fused GEMV 对齐 / 显存收益留到 M4 kernel" .-> KIVI
```

读图要点：

- **三条边界**：离线预算（CPU，可 `--plans_only` 无模型运行）→ 在线 prefill/decode（`enable_fake_quant` 逐实例 patch `self_attn.forward`）→ PPL 评测。patch 只作用于本次进程，`disable_fake_quant` 可恢复原 forward，`models/` 与 `quant/` 的源码不变。
- **A_l / E_l 来源**：`A_l` 可复用 M1 的 calibration JSON（注意 `query_fraction`/`top_m` 要与本次一致），也可用 `--measure_only` 按 M2 口径重测；`E_l` 是同一份 K/V 在 prefill 调度下的 fake-quant 重构误差。两者都通过 `--a_l_json`/`--e_l_json` 进入分配器。
- **预算口径**：`P_l = S_l + D_l` 是唯一可自由分配的槽位；`force_prefix`（默认 2）每层固定保护、不参与 `P_l`；`R` 是 recent FP window，不占 `P_l` 但计入 FP byte。所有策略 `ΣP_l` 相同，比较才满足等 FP byte。
- **保护语义**：先按全量 token 算 K per-channel / V per-token 的 scale/min，非保护 token 用 fake-quant 值，保护 token 覆盖回原始 FP——保护谁不改变其余 token 的量化网格。
- **两条正交轴**：`--configs` 只选层间分配策略，`--selection` 只选 token（`oracle` 是保护上界参照，`key_norm` 是 proxy 模式的 flash-compatible proxy、只作诊断且永不作为对照组，`fixed_window` 是层间统一固定位置对照）。不要把它们混写进同一个参数。
- **数值契约**：fake-quant cache 与 `quant/new_pack.py` 的 pack/unpack 对齐；attention 用普通 matmul 而非 fused GEMV，因此 M2 只证明“量化数值 + 调度语义”正确，真实 kernel 对齐与显存收益留到 M4。
- 模块职责与更多细节见 `docs/m2_fake_quant_protection.md`；命令与验收状态见下文“M2 实现与验证”。

### 任务

1. 实现 KIVI fake-quant 工具：
   - K per-channel；
   - V per-token；
   - quantize → dequantize → 拼回 FP tensor；
   - 保持与 KIVI 主实现一致的 group 语义。
2. 实现 scale-preserving protection：
   - 按原始 KIVI 流程计算 scale；
   - protected token 不参与 fake-quant 后的低精度替换；
   - 非保护 token 保持原 KIVI 语义。
3. 实现在线 prefill token 选择：
   - 每层选择 top `S_l`；
   - 默认强制 position 0；
   - 支持 current-sequence attention score 与 oracle score。
4. 实现层间分配：
   - attention-only：`A_l`；
   - quant-error-only：`E_l`；
   - combined：`L_l = A_l * (1 + lambda * E_l)`；
   - uniform、random、reverse；
   - 最大余数法保证总预算；
   - 约束 `1 <= P_l <= P_max`；
   - 动态槽位比例 `eta`。
5. 实现预算序列化：
   ```json
   {
     "model": "...",
     "calibration_set": "...",
     "metric": "combined",
     "lambda": 0.5,
     "total_budget": 256,
     "P": [4, 10, 2],
     "S": [3, 8, 1],
     "D": [1, 2, 1],
     "R": 128
   }
   ```
6. 先做 oracle 小规模验证：
   - top 1/2/4/8；
   - 若 oracle 无收益，及时停止复杂工程并回到指标设计。

### 建议文件

```text
kivi_sink/
  fake_quant.py
  allocation.py
  selection.py
  config.py
models/*_kivi.py       # 只加最小 hook/开关，不直接大改主路径
tests/test_allocation.py
tests/test_fake_quant.py
```

### 验收标准

- [ ] fake-quant 输出与原 KIVI 数值路径在容差内一致；
- [ ] protected token 的 K/V dtype/数值保持 FP；
- [ ] 所有分配策略满足相同总 FP byte budget；
- [ ] sink attention token 保护相对 KIVI baseline 产生可复现的正向信号，并接近 `all_prefill` 上界；
- [ ] 层间分配策略差异可量化（方向性证据即可；当前 budget-only 全距 0.0018）。

### M2 实现与验证（2026-11-27；2026-12-01 同步命令）

实现落在 `kivi_sink/` 与 `scripts/m2_oracle.py`，**不修改 `models/`、`quant/` 或 `use_flash=True` 断言**：prototype 在 runner 内通过 `enable_fake_quant` 逐实例 patch `self_attn.forward`。因此 `models/*_kivi.py` 的“最小 hook/开关”以运行时 patch 的形式实现，而不是改动主路径。

| 模块 | 对应任务 |
|---|---|
| `kivi_sink/fake_quant.py` | K per-channel / V per-token quantize→dequantize；scale-preserving 保护；E_l |
| `kivi_sink/config.py` | budget plan（P/S/D/R/force_prefix/eta/lambda）、JSON、FP byte 预算 |
| `kivi_sink/allocation.py` | 最大余数分配；uniform/random/reverse/attention/quant_error/combined |
| `kivi_sink/selection.py` | 固定前缀 + 残差 top-S；attention/oracle/key_norm/random/first/fixed_window |
| `kivi_sink/prototype.py` | fake-quant attention、KIVI prefill/decode 调度、patch 入口 |
| `kivi_sink/bench/measure.py` | 从 prefill 提取 A_l / E_l |
| `scripts/m2_oracle.py` | plan + PPL oracle runner（`--plans_only` 可无模型运行） |

验证命令：

```bash
# CPU：静态检查 + 154 项单元测试（不需要 GPU/模型）
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v

# CPU：只构建预算方案；确认 P/S/D 与等 FP byte 约束
python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --plans_only --num_layers 32 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --e_l_json results/sink/m2/llama31_e_l.json \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform,attention,quant_error,combined \
    --json_out results/sink/m2/plans.json

# GPU：单独产出 A_l/E_l 校准文件（供上面的 --plans_only / --a_l_json / --e_l_json）
mkdir -p logs
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 --force_prefix 2 \
    --measure_only --calibration_samples 8 --calibration_max_length 512 \
    --calibration_out results/sink/m2/llama31_e_l.json \
    > logs/m2_measure.log 2>&1 &

# GPU：oracle go/no-go（4 窗口，512 prefill + 512 decode；nohup 保持进程）
# --device 按机器调整
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 512 --windows 4 \
    --total_budget 256 --force_prefix 2 --selection attention \
    --configs baseline,uniform,random,reverse,attention,all_prefill \
    --json_out results/sink/m2/llama31_oracle_smoke.json \
    > logs/m2_oracle_smoke.log 2>&1 &

# GPU：正式口径（8 窗口，2048 decode）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 --selection attention \
    --configs baseline,uniform,random,reverse,attention,quant_error,combined \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_oracle.json \
    > logs/m2_oracle.log 2>&1 &

# GPU：token 选择规则对比（同一分配策略，--selection 是全局开关）
# oracle = attention × per-token quant error；key_norm = flash-compatible proxy（仅旧版 proxy 诊断，非对照）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs attention --selection oracle \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_oracle_selection.json \
    > logs/m2_oracle_selection.log 2>&1 &

# GPU：层间统一固定窗口对照（非本方法的固定 token 基线）
# 32 层都保护绝对位置 [2, 12)，320 槽；不用 force_prefix，也不读任何分数
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 320 --force_prefix 0 \
    --configs baseline,uniform \
    --selection fixed_window --selection_offset 2 \
    --json_out results/sink/m2/llama31_uniform_fixed_window.json \
    > logs/m2_uniform_fixed_window.log 2>&1 &

nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 1 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs attention --selection key_norm \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_keynorm_selection.json \
    > logs/m2_keynorm_selection.log 2>&1 &
```

注意：`--configs` 只接受层间分配策略；`oracle`/`key_norm`/`random`/`first`/`fixed_window` 是 `--selection` 的 token 选择模式，写进 `--configs` 会报错。比较 token 选择规则时，用同一个分配策略（如 `--configs attention`）分别以 `--selection attention` / `--selection oracle` 重跑；`key_norm` 只作旧版 proxy 诊断，**不进入对照组**；`fixed_window` 用 `--force_prefix 0 --total_budget 320 --selection_offset 2`，32 层保护同一段位置 2–11。

判读顺序（2026-12-01 修订）：先看 `baseline` vs `all_prefill` 的上界收益；再看 sink attention 保护相对 KIVI baseline 恢复了多少；最后用“层间统一固定窗口（位置 2–11，320 槽）”的对照说明收益不是来自任意额外 FP 存储。主对照不用任何本项目分数，也不共享 `force_prefix`，因此它与主方法的差异同时包含前缀收益；若要把“attention 选 token”单独隔离，用同预算、同无前缀的 budget-only attention（fp=0，320 槽）与 fixed_window 比较（M2 8×2048：7.0608 vs 7.3477，差 +0.2869）。`key_norm` 属于 **proxy 模式**，只保留为旧版 proxy 诊断，**永不进入对照组**；proxy 模式后续会优化。层间分配策略（uniform / random / reverse / attention-only / quant-error-only / combined）实测差异在噪声内（budget-only 全距 0.0018），只作诊断记录、不进入主表；`oracle` 与 `attention` 相近（差约 0.006），仅作 token 选择上界参考。fake-quant 没有显存/速度收益，正向信号只用于决定是否进入 M4 kernel。完整数据见 `docs/sink_protection_results.md`。

#### force_prefix 消融（前缀贡献 vs 层间预算贡献）

所有正式口径都固定 `--force_prefix 2`（每层前 2 个 token 恒保护），合计 `2×32=64` 槽，占总保护槽 `320` 的 20%；而 BOS 通常是每层最强的 sink。因此“attention≈uniform≈random”很可能被固定前缀掩盖。用下面的 4 点分解把两种贡献分开（等 FP 预算 `320 = force_prefix×32 + total_budget`）：

| 实验 | force_prefix | total_budget | 隔离的量 |
| --- | --- | --- | --- |
| baseline | 0 | 0 | 纯 2-bit |
| prefix-only | 2 | 0 | 只保护前缀（P_l=0） |
| budget-only | 0 | 320 | 只靠层间分配选 token |
| full | 2 | 256 | 当前口径（=320 槽） |

一键脚本（`nohup` 脱离终端保活，GPU 号/模型可传参；同一张卡上**顺序**执行三个作业，逐个跑完再跑下一个，避免 ~20GB×3 并发 OOM）：

```bash
bash scripts/m2_force_prefix_ablation.sh <GPU_ID> LLM-Research/Meta-Llama-3.1-8B-Instruct
# 产物：results/sink/m2/llama31_{prefix_only,budget_only,full_320}.json
# 日志：logs/m2_{prefix_only,budget_only,full_320}.log
```

脚本内三条命令与上表一一对应（`--force_prefix 2 --total_budget 0` / `--force_prefix 0 --total_budget 320` / `--force_prefix 2 --total_budget 256`），并让每个作业按自身 `force_prefix` 自动重测 `A_l`（`query_fraction=0.25`，避免复用 qf=1.0 的 `llama31_both_prefix2.json`）。

实测结论（2026-12-01，8×2048 口径，baseline 7.4027）：

- prefix-only = 7.1076（Δ+0.2950），full attention = 7.0577（Δ+0.3450）→ 固定前缀贡献主方法增益的 **85.5%**（占 `all_prefill` 上界 79.5%）；
- `all_prefill` = 7.0314（Δ+0.3713）→ full attention 恢复 **92.9%** 的全保护收益；
- budget-only attention = 7.0608（Δ+0.3419），六种分配策略全距仅 **0.0018** → **层间分配在该 benchmark 上不敏感**；
- 同预算、无前缀（fp=0，320 槽）：budget-only attention 7.0608 vs fixed_window 7.3477（Δ+0.0550），差 **+0.2869** → **选 token 的信号是决定性的**；
- 同预算、有前缀（fp=2，256 槽）：full attention 7.0577 vs full random 7.1069（Δ+0.2957），差 **+0.0492**；random 相对 prefix-only 只改善 **0.0007** → 随机多保护 token 几乎无效；
- 因此主叙事收敛为“sink attention 选 token 的保护收益 + 层间统一固定窗口对照”；`key_norm` 属 proxy 模式，只作旧版 proxy 诊断且**永不进入对照组**（proxy 模式后续会优化），层间异质分配保留为方法设定，但只作方向性证据。

> token 选择若用 `key_norm`，先看 `kivi_sink.bench.report` 新增的 `proxy_residual_recall`（残差区 recall@m / Jaccard，与运行时 top-m 口径一致）。当前实测 key_norm 的 recall@4/8 = 0.000（chance≈0.008/0.016），说明该 flash-compatible proxy 在修好（离群通道白化 / head 聚合方式）之前不能用于 M4。该数字属于**旧版 proxy**：proxy 模式后续会继续优化，但 `key_norm` 无论是否修好都**不进入对照组**。

验收状态（2026-12-01 更新）：

- [x] protected token 的 K/V 数值保持 FP（CPU 单测）；
- [x] 所有分配策略满足相同总 FP byte budget（CPU 单测）；
- [x] sink attention token 保护相对 KIVI baseline 产生可复现正向信号（+0.3450 PPL，8×2048）；
- [x] 全 FP 收益恢复比例的确定值：`all_prefill` 8×2048 = 7.0314（+0.3713），full attention 恢复 **92.9%**；
- [ ] fake-quant 与真实 KIVI fused kernel 的端到端容差（待 GPU；cache 层已与 `quant/new_pack.py` 对齐，Triton 测试已就绪）；
- [x] 层间分数-保护收益相关性：各分配策略差异在噪声内（budget-only 全距 0.0018），仅作方向性证据。

完整说明见 `docs/m2_fake_quant_protection.md`。

---

## M3：主 baseline 矩阵与长上下文精度实验

**周期建议：1–1.5 周；若包含“静态 top-k vs 在线选择”消融与 MultiAlloc 外部对照，按 2 周排。**

### 目标

回答研究问题 1（2026-12-01 定调）：相同 FP budget 下，sink attention token 保护相对 KIVI default 恢复多少全 FP 收益（以 `all_prefill` 为保护族上界；LongBench 另用真实 FP16）；相对“层间统一固定窗口（32 层固定保护位置 2–11，320 槽）”对照的优势多大；并把 prefix、selection、layer allocation 三个来源拆开。`key_norm` 属 proxy 模式，只作旧版 proxy 诊断、**永不作为对照组**；层间异质分配作为方法设定保留，其单独贡献作方向性证据。M3 仍是静态 prefill 保护，decode 动态槽位留到 M4。

### 任务

1. 扩展 `benchmark.py` 或新增 experiment runner，**层间分配与 token 选择保持两条正交轴**：
   - 层间分配 `--configs`：M3 只跑 `attention`（主方法）与 `uniform`（层间异质性消融）；`baseline` / `all_prefill` 作为特殊表行；`random` / `reverse` / `quant_error` / `combined` 不在 M3 重跑，只引用 M2 的 PPL 诊断（层间分配全距 0.0018）。代码保留这些选项供附录复核；
   - token 选择 `--selection`：M3 主实验只跑 `attention`（主方法）、`fixed_window`（主对照）、`random`（机会基线）；`oracle` / `first` 可选、不进主表；`key_norm` 只作旧版 proxy 诊断，不进入 M3；
   - `force_prefix`、`total_budget`、`selection_offset`、`eta`、`lambda`、`top_m`；**主方法固定 `force_prefix=0, total_budget=320`**，`force_prefix=2` 只作为前缀观察行 `prefix_attention`；
   - budget plan 路径与校准集 ID。
2. 公平对比与口径：
   - 相同模型 / tokenizer / 生成参数；相同 KIVI bits / group_size / residual window；相同有效 FP byte budget；
   - LongBench 沿用 M0 的 4096 max_length，不与其他 120k 结果混表；
   - 报告 metadata / 索引开销；
   - deterministic 方法（attention / uniform / fixed_window / first / all_prefill）不跑多 seed；`random` 至少 3 seeds 取平均并报波动。
3. 主矩阵（四组主表 + 上界/机制拆解）：
   - FP16/BF16（真实全精度；LongBench 用 `baseline_v1` 的 51.32）；
   - KIVI default；
   - **本方法**：$A_l$ 层间异质预算 + attention 选 token，**不设固定前缀**（`force_prefix=0`，320 槽）；
   - **主对照**：层间统一 `fixed_window`（32 层固定保护位置 2–11，320 槽，`force_prefix=0`，不读任何分数）。
   - 上界与机制拆解（附表，不冒充主对照）：
     - `all_prefill`：保护全部 prefill token，是保护族内的上界；decode token 仍走量化，**不等同于 FP16**；
     - 主方法（fp=0，320 槽）↔ fixed_window：同预算、同无前缀，隔离“选 token”信号；
     - `prefix_attention`（fp=2，256 槽）与 prefix-only（fp=2，0 槽）：**固定前缀是发现结论，不是设计项**。前者保留旧设置，用同 320 槽比较强制前缀是否带来额外收益；后者量化 0、1 单独的贡献；
     - full random（fp=0，320 槽）：随机选 token 的机会基线；
     - 层间异质性消融：`uniform` 分配 + attention 选 token（fp=0，320 槽，一次），与主方法比较；`random` / `reverse` / `quant_error` / `combined` 只引用 M2 的 PPL 诊断（全距 0.0018），不在 M3 重跑；
     - 旧版 `key_norm`：proxy 模式诊断，**永不进入对照组**。
4. 优先评测仓库已有 LongBench 长输入短输出任务；沿用 `pred_long_bench.py` / `eval_long_bench.py` 的 8 任务口径（或 M3 明确子集），评分口径与 M0 一致。
5. 补充 PPL 与 RULER/NIAH runner：
   - PPL 复用 decode-based WikiText-2 口径（512 prefill + 2048 decode，8 窗口；与 M0/M2 一致），相对 FP16 报 delta；
   - RULER/NIAH：先实现可复现小子集（24GB 单卡下受 logits 张量限制，先做 ≤8k 的版本）；**M3 实际收口为 ≤4k 单 needle、仅主方法，结论限定“未破坏检索”**，8k 与参考行不再作为 M3 阻塞项；
   - 输出逐任务分数与平均分。
6. 机制消融：**静态组内 top-k vs 在线 prefill 选择**。静态版用与在线版相同的 attention 分数，但保护位置由校准集冻结；在线版按当前序列重新选 token。用同一预算、同一 prefix 口径比较，隔离的是“选择时机”而不是分数差异。
7. 外部 baseline：MultiAlloc。优先在相同 KV 预算与相同量化后端下复现；若其实现绑定自身的层比特配置，则报告原文数字并明确标注预算口径差异，不把不同口径的数字直接混表。
8. 结果表格必须区分：算法收益、额外 FP 存储、校准/在线统计开销；并单列 selection / layer allocation / prefix 观察三个来源。**prefix 不是方法组件**：以 `method` vs `prefix_attention`（同 320 槽）和冻结产物的 `prefix_hits` 报告“层间异质选择会自然选中 0、1”，`prefix_only` 只作单独贡献参考。

### 实验记录建议

```text
results/sink/
  plans/*.json
  runs/*.jsonl
  summaries/*.csv
```

### 验收标准

> **实现状态（2026-12-04，收口）**：主方法口径固定为 **A_l 分配 + 在线 attention 选择 + 不设固定前缀（fp=0, 320 槽）**。PPL 全矩阵已重跑；主方法 LongBench 51.12；NIAH 主方法 ≤4k 45/45，结论为“未破坏检索”。**LongBench 其余机制行与 NIAH 8k/参考行按决定不再跑**，对照组已足够。

- [x] 主矩阵完成（收口口径）：PPL 全矩阵；LongBench 主表为 FP16、KIVI default、`method`、`fixed_window`；NIAH 为主方法 ≤4k 无退化检查；其余机制行由 PPL 回答、不在 LongBench 重复；
- [x] M3 不重跑 `random` / `reverse` / `quant_error` / `combined` 分配策略；正文引用 M2 的 PPL 诊断（层间分配全距 0.0018）并注明；
- [x] 明确声明 deterministic 方法不跑多 seed；`random` 至少 3 seeds 并报均值 / 波动（`kivi_sink/bench/m3.py` 的 `run_seeds` / `aggregate_seed_records`）；
- [x] 主表格包含精度（LongBench / PPL / NIAH）、理论 FP bytes/token、metadata 估计（**PPL 全矩阵 + LongBench 主表 + 主方法 NIAH 无退化检查已齐；NIAH 结论限定 ≤4k 单 needle**）；
- [x] LongBench 主表同时给出 Δ 相对 `baseline_v1` 的 FP16（51.32）与 KIVI-default（50.73）两列（**method 与 fixed_window 两列已出；其余机制行按决定不跑**）；
- [x] 量化三个差值：本方法 vs KIVI default；本方法 vs `fixed_window`；本方法 vs `prefix_attention`（**PPL +0.3392 / +0.2842 / +1.8e-5；LongBench method vs KIVI +0.39、vs fixed +0.29**）；
- [x] 固定前缀作为**发现结论**明确：无强制前缀时层间异质选择自然选中 0、1；`prefix_hits = 32/32 layers`，`method vs prefix_attention` PPL 差 1.8e-5；`prefix_only` 单独 +0.2950。LongBench 的 prefix_attention 行未单独重跑，但 PPL 与逐层位置已足以支撑该结论；
- [x] 层间异质性只跑 `attention` vs `uniform` 一次，结合 M2 的 0.0018 给出“噪声内 / 外”的明确结论（**uniform 7.0626 vs method 7.0635，差 0.0009，噪声内 → 无检出收益**）；
- [x] “静态 top-k vs 在线选择”机制消融有明确结果（**static 7.1048 vs method 7.0635，在线好 +0.0413；static 仅略好于 prefix_only 0.0028，远好于 random 0.2833**）；
- [x] `key_norm` 不进入对照组；其数字仅作旧版 proxy 诊断；
- [x] MultiAlloc 的预算口径差异在表注中说明（本阶段明确标注**未复现**：其预算粒度绑定层比特配置，不与 FP 保护槽位直接换算，数字不混表）。

### M3 验证命令

设计、口径、矩阵与限制见 `docs/m3_main_matrix.md`。CPU 与 GPU 命令如下。

```bash
# CPU：静态检查、单测、只构建预算方案与 metadata、NIAH 用例、合并空表
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v
python scripts/m3_matrix.py \
    --plans_only --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --num_layers 32 --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m3/plans_only
python scripts/niah_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --cases_only --lengths 1024,2048 --depths 0,0.5,1 --case_seeds 0 \
    --json_out results/sink/m3/niah/cases.json
python scripts/m3_summary.py \
    --ppl_json results/sink/m3/matrix.json \
    --longbench_root pred --niah_dir results/sink/m3/niah \
    --out_md results/sink/m3/summaries/combined.md

# GPU：单卡顺序执行 PPL → LongBench → NIAH（nohup 保持 ssh 断开后继续）
mkdir -p logs
nohup bash scripts/m3_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m3_all.log 2>&1 &
tail -f logs/m3_all.log

# GPU：PPL 主矩阵（full_random 自动 3 seeds；冻结静态选择）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --freeze_static_out results/sink/m3/plans/static_selection.json \
    --out_dir results/sink/m3 --resume > logs/m3_ppl.log 2>&1 &

# GPU：LongBench 主方法与主对照（先预测，再用 M0 评分器）
for method in method fixed_window; do
  nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
      python scripts/m3_longbench.py \
      --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
      --device 4 --k_bits 2 --v_bits 2 --method "$method" \
      --a_l_json results/sink/calibration/llama31_both_prefix2.json \
      --max_length 4096 --prefill_chunk 512 --resume \
      > "logs/m3_longbench_${method}.log" 2>&1
  run=$(ls -td "pred/Meta-Llama-3.1-8B-Instruct_m3-${method}_"* | head -1)
  python eval_long_bench.py --model "$(basename "$run")"
done

# GPU：NIAH 子集（≤8k，单 needle）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/niah_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --method method \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --lengths 1024,2048,4096,8192 --depths 0,0.25,0.5,0.75,1 \
    --case_seeds 0,1,2 --prefill_chunk 512 --resume \
    --json_out results/sink/m3/niah/method.json > logs/m3_niah_method.log 2>&1 &
```

---

## M4：Decode 延迟量化与动态槽位仿真

> **状态（2026-12-08）：已收口，可解释负结果。**
> 三个口径（PPL / GSM8K / multi_news）与观察窗 16/32/64 扫描均未观察到收益；`multi_news` 逐样本配对为 6/6 负、均值 −0.23、p=0.43、CI [−0.47, +0.01]。
> 机制层原因：KIVI 的 128 步残差窗已经内置延迟量化；V 侧在短输出任务上不生效，K 侧有通道但每层仅 1 个动态槽。
> 原“decode 延迟量化”主张由 **近端/远端预算切分** 取代，后续工作见新增的 **M4.5** 与 `docs/project_pivot.md`。本节保留作为负结果归档。

**周期建议：1–1.5 周（已完成）**

### 目标

回答研究问题 2：新生成 token 是否需要观察期与动态 keep/quantize 决策。

### 任务

1. 实现 decode score 更新：
   - exact attention 可得时累积 attention；
   - 否则使用 key similarity / activation outlier proxy；
   - 记录 score 更新频率与开销。
2. 实现 recent observation window：
   - 新 token 先 FP；
   - 滑出观察窗时一次性决策。
3. 实现单向精度转换：
   - FP → low-bit；
   - 已量化 token 不恢复 FP；
   - 动态 FP slot 中的低分 token 可被替换并量化。
4. 实现两种第一版策略：
   - threshold-only；
   - score-rank replacement。
5. 低频重排作为可选增强，不作为阻塞项。
6. 先做 simulation / fake-quant：
   - 用张量索引模拟 cache 状态迁移；
   - 统计 keep/quantize/evict 次数；
   - 验证不会出现越界、重复保护、causal mask 泄漏。
7. 长输出任务接入：
   - GSM8K；
   - MBPP/HumanEval 可先小规模；
   - LongBench 中输出较长的任务。

### 建议文件

```text
kivi_sink/
  decode_policy.py
  dynamic_slots.py
  metrics.py
tests/test_decode_policy.py
benchmarks/gsm8k.py
benchmarks/ruler.py
```

### 验收标准

- [x] decode 每步额外计算与内存可测量（`kivi_sink/metrics.py`，CPU 单测已覆盖；GPU 数字已出，见"M4 GPU 第二批结果"）；
- [x] 状态迁移满足预算约束与单向转换规则（`dynamic_slots.validate()` + CPU 单测 + 仿真）；
- [x] Full dynamic method 与 Combined static + recent window 可直接对比（`kivi_sink/bench/m4.py` 同预算校验）；
- [x] 长输出任务显示出观察窗必要性，或得到可解释负结果（2026-12-07：**负结果**，且已排除"窗口没触发"这一解释——`obs_window=16/32/64` 扫描后精度差异 ≤2 题、组内配对 p ≥ 0.25；可解释归因为收益全部来自 prefill 保护，且 `D_l=1` 的动态槽容量与观察窗存储开销进一步压低了动态策略的上限）。

### M4 实现与验证（2026-12-02）

实现边界：M4 **默认关闭**（`LayerOptions.decode_policy=None`），关闭时 prototype 的 decode 数值与 M3 逐位一致（`tests/test_m4_prototype.py::test_zero_capacity_matches_policy_off`）。9 元组 cache 契约未改，观察窗/动态槽状态挂在 attention module 上并由每次 prefill 重置。仍是 fake-quant 仿真，不声明显存/延迟收益。

已落地模块：

```text
kivi_sink/
  decode_policy.py     # threshold / score_rank、attention gather、key_norm proxy
  dynamic_slots.py     # 观察窗 ring、动态槽、单向/预算/因果断言、read 覆盖
  metrics.py           # keep/quantize/evict、score update、ms/step、M4-only bytes
  bench/m4.py                # 模式注册表、P=S+D 公平预算、LayerOptions 构造
  prototype.py         # decode 分支 opt-in 接入
scripts/
  m4_simulate.py       # CPU 状态迁移仿真
  m4_matrix.py         # PPL 矩阵（512 + 2048，8 windows）
  m4_longbench.py      # LongBench 长输出任务
  m4_gpu_runs.sh       # 单卡顺序、nohup 保持
benchmarks/gsm8k.py    # GSM8K 长输出准确率
tests/
  test_decode_policy.py test_dynamic_slots.py test_metrics.py
  test_m4.py test_m4_prototype.py test_m4_matrix.py
  test_gsm8k.py test_m4_longbench.py
```

M4 矩阵（`kivi_sink.bench.m4.M4_MODES`）：`kivi_default`、`combined_static`（`force_prefix + P_l` 静态）、`dynamic_immediate`（`obs_window=0` 消融）、`dynamic_threshold`、`dynamic_score_rank`、`dynamic_key_norm`。后四个把 `D_l` 从 prefill 静态保护移到 decode 动态槽，`force_prefix + S_l + D_l` 与 `force_prefix + P_l` 严格相等。

> 口径注意（2026-12-05，2026-12-07 更新）：第一批 M4 结果里的 `combined_static` 用的是 **旧 M3 计划（fp=2, total 256）**，不是 2026-12-03 后固定下来的 M3 主方法（fp=0, 320）。对齐口径的重跑已经完成：PPL 在 `results/sink/m4_v2/ppl_align320/`，GSM8K 在 `results/sink/m4_v2/gsm8k_obs{16,32,64}/`，LongBench `multi_news` 在 `results/sink/m4_v2/lb_obs{16,32,64}/`（预测已出、评分待补）；两种口径下 static 的 PPL 一致（7.06349 vs 7.06350），跨 M3 主表读数不再受限。

#### CPU 验证命令（无需 GPU / 模型权重）

```bash
# 静态检查 + 全部单测（新增 M4 单测约 60 项）
python -m compileall kivi_sink scripts benchmarks tests
python -m unittest discover -s tests -v

# 状态迁移仿真：keep/quantize/evict 计数 + 越界/重复保护/单向/causal 断言
python scripts/m4_simulate.py \
    --steps 256 --slots 4 --obs_window 32 --policy score_rank \
    --json_out results/sink/m4/sim_rank.json
python scripts/m4_simulate.py \
    --steps 256 --slots 2 --obs_window 8 --policy threshold \
    --threshold 0.5 --score_mode key_norm \
    --json_out results/sink/m4/sim_threshold.json

# 只构建 plan / S-D 分配 / metadata，不加载模型
python scripts/m4_matrix.py \
    --plans_only --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --num_layers 32 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4/plans_only

# 长输出 runner 的 build_only 检查
python benchmarks/gsm8k.py --build_only \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4
python scripts/m4_longbench.py --build_only \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4
```

#### GPU 验证命令（单卡 24GB；`nohup` 保持 ssh 断开后继续）

```bash
mkdir -p logs
nohup bash scripts/m4_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m4_all.log 2>&1 &
tail -f logs/m4_all.log

# 或分阶段：PPL
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --modes kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank,dynamic_key_norm \
    --out_dir results/sink/m4 --resume > logs/m4_ppl.log 2>&1 &

# 分阶段：GSM8K（先 200 条小规模）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python benchmarks/gsm8k.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --modes kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank \
    --limit 200 --max_new_tokens 256 --prefill_chunk 512 \
    --out_dir results/sink/m4 --resume > logs/m4_gsm8k.log 2>&1 &

# 分阶段：LongBench 长输出任务
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --modes combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank \
    --tasks samsum,multi_news,qmsum,lcc,repobench-p \
    --max_samples 50 --max_length 4096 --prefill_chunk 512 \
    --out_dir results/sink/m4 --resume > logs/m4_longbench.log 2>&1 &
```

产物：`results/sink/m4/{matrix.json,gsm8k.json,longbench.json,plans/,runs/,summaries/}`、`pred/<run_name>/`（用 `python eval_long_bench.py --model <run_name>` 评分）。设计、状态机、指标与限制见 `docs/m4_decode_policy.md`。

#### M4 GPU 首批结果（2026-12-05）

- [x] GSM8K 5-shot 200 条（`--stop_at_question`）：KIVI 70.5% → `combined_static` 76.0%（+5.5，配对 p=0.071）；dynamic 76.5–77.0%，相对 static +0.5–1.0（p=0.69–1.0）；
- [x] LongBench 5 任务子集（各 50 条）：FP16 41.14 / KIVI 39.67 / static 41.02 / dynamic 41.31–41.39；dynamic 相对 static +0.29–0.37，任务噪声内；
- [x] `ms_per_step` 模拟开销：immediate 3.17 ms/step，threshold 1.81，score_rank 1.87；
- [x] `combined_static` vs dynamic 的 PPL delta（`results/sink/m4/matrix.json` 已生成，见下节）；
- [x] **观察窗必要性（`obs_window=16/32/64` 扫描已跑）**：结论为**否**——三个窗口之间 GSM8K 差异 ≤2 题（p ≥ 0.25），PPL 差异 ≤0.005；
- [ ] `dynamic_key_norm` 与 exact attention 的排序相关性（proxy 诊断）；
- [x] 与 M3 新主方法（fp=0, 320）对齐重跑：GSM8K 与 PPL 已完成；`multi_news` LongBench 预测已出，**评分待补**。

**阶段性结论**：预填充保护方向稳定为正；**当前数据不能证明 decode 延迟量化必要**。`dynamic_immediate`（每 token 立即决策）也没有优于 static，且耗时约为 static 的 1.8 倍。

#### M4 GPU 第二批结果（2026-12-07）

产物：`results/sink/m4/matrix.json`（旧口径 fp=2 / B=256）、`results/sink/m4_v2/ppl_align320/`（对齐主方法 fp=0 / B=320，obs=32）、`results/sink/m4_v2/gsm8k_obs{16,32,64}/`、`results/sink/m4_v2/lb_obs{16,32,64}/`。

PPL 矩阵（8 窗口 × 512 prefill + 2048 decode，FP16 = 6.9165）：

| mode | PPL (fp=2, B=256) | PPL (fp=0, B=320) | Δ vs static（320） | gap FP16 | ms/step |
| --- | --- | --- | --- | --- | --- |
| `kivi_default` | 7.4027 | 7.4027 | −0.3392 | 0.4863 | — |
| `combined_static` | 7.0635 | 7.0635 | 0.0000 | 0.1470 | — |
| `dynamic_immediate` | 7.0582 | 7.0563 | +0.0072 | 0.1399 | 11.21 |
| `dynamic_threshold` | 7.0606 | 7.0596 | +0.0040 | 0.1431 | 10.85 |
| `dynamic_score_rank` | 7.0526 | 7.0614 | +0.0021 | 0.1450 | 11.21 |
| `dynamic_key_norm` | 7.0575 | 7.0607 | +0.0028 | 0.1443 | 10.85 |

GSM8K 观察窗扫描（`fp=0, B=320`，各 200 条）：

| obs | `combined_static` | `dynamic_threshold` | `dynamic_score_rank` | threshold ms/step | score_rank ms/step |
| --- | --- | --- | --- | --- | --- |
| 16 | 76.5% (153) | 77.0% (154) | 76.0% (152) | 2.69 | 2.92 |
| 32 | 76.5% (153) | 76.0% (152) | 77.5% (155) | 2.41 | 2.59 |
| 64 | 76.5% (153) | 76.0% (152) | 76.5% (153) | 2.04 | 2.14 |

配对 McNemar：窗口内 static vs dynamic、窗口间同 mode，全部 p ≥ 0.25；相对 `kivi_default`（70.5%）全部 p = 0.024 ~ 0.080。

判读：

- prefill 保护被重复验证：PPL 7.4027 → 7.0635，GSM8K +5.5 ~ +7.0 分；
- decode 延迟量化在 PPL（≤0.007）与 GSM8K（≤1.0 分，p ≥ 0.25）上都没有可测收益；
- **排除"窗口没触发"这一解释后，观察窗必要性仍未成立**：窗口变小 → 决策变多（obs=16 的 quantized 445,408 vs obs=64 的 174,080）→ 开销变大（2.92 → 2.14 ms/step），精度不变；
- `D_l = 1`（`eta=0.1`）使 `threshold` 退化为"只保第一个 token"（kept 恒为 6,400 = 200×32×1，槽满只拒绝），`score_rank` 退化为"保一个 + 替换"（evicted ≈ kept − 6,400）；下一轮需先调 `eta` 再评估动态槽；
- 观察窗的仿真字节开销随窗口线性增长（obs=16/32/64：2.23 / 4.33 / 8.52 MB），相对 320 槽 FP 预算（1.31 MB）已是 1.7–6.5 倍，M5 必须合并核算。

待补（命令见下节）：

- [ ] `multi_news` 观察窗扫描的 LongBench 评分：预测在 GPU 机器的 `pred/Meta-Llama-3.1-8B-Instruct_m4-obs{16,32,64}-*` 下，同步后跑 `python eval_long_bench.py --model <run_name>`；
- [ ] 阈值扫描（`gsm8k_thr*`）、GSM8K 500 条复跑（`gsm8k_n500`）；
- [ ] `key_norm` 与 exact attention 的排序相关性。

#### M4 补充实验命令（2026-12-05）

以下命令统一使用 **M3 新主方法口径**（`force_prefix=0, total_budget=320`）和 `--decode_obs_window` 覆盖；`dynamic_immediate` 的 `obs_window=0` 不会被覆盖。所有作业在单卡上**顺序**执行，`nohup` 保活。

#### 1）补 PPL 矩阵（旧口径 + 对齐主方法口径）

```bash
# 旧口径补全（可直接复用已有 m4 计划）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --out_dir results/sink/m4 --resume > logs/m4_ppl.log 2>&1 &

# 对齐 M3 新主方法（fp=0, 320）并使用 obs_window=32
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --force_prefix 0 --total_budget 320 --decode_obs_window 32 \
    --out_dir results/sink/m4_v2/ppl_align320 --resume \
    > logs/m4_ppl_align320.log 2>&1 &
```

#### 2）观察窗扫描（GSM8K，16/32/64，200 条）

```bash
nohup bash -c '
set -e
for w in 16 32 64; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID python benchmarks/gsm8k.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 1 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --force_prefix 0 --total_budget 320 \
    --modes combined_static,dynamic_threshold,dynamic_score_rank \
    --decode_obs_window "$w" --limit 200 --max_new_tokens 256 \
    --stop_at_question --out_dir "results/sink/m4_v2/gsm8k_obs${w}" --resume
done
' > logs/m4_gsm8k_obs_sweep.log 2>&1 &
```

#### 3）阈值扫描（GSM8K，obs_window=32）

```bash
nohup bash -c '
set -e
for t in 0.05 0.1 0.2; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID python benchmarks/gsm8k.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --force_prefix 0 --total_budget 320 \
    --modes combined_static,dynamic_threshold \
    --decode_obs_window 32 --decode_threshold "$t" \
    --limit 200 --max_new_tokens 256 --stop_at_question \
    --out_dir "results/sink/m4_v2/gsm8k_thr${t}" --resume
done
' > logs/m4_gsm8k_thr_sweep.log 2>&1 &
```

#### 4）扩大 GSM8K 样本量（500 条，obs_window=32）

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python benchmarks/gsm8k.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --force_prefix 0 --total_budget 320 \
    --modes kivi_default,combined_static,dynamic_threshold,dynamic_score_rank \
    --decode_obs_window 32 --limit 500 --max_new_tokens 256 \
    --stop_at_question --out_dir results/sink/m4_v2/gsm8k_n500 --resume \
    > logs/m4_gsm8k_n500.log 2>&1 &
```

#### 5）长输出任务（multi_news，obs_window 扫描）

```bash
nohup bash -c '
set -e
for w in 16 32 64; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/m4_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 2 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --force_prefix 0 --total_budget 320 \
    --modes combined_static,dynamic_threshold,dynamic_score_rank \
    --tasks multi_news --max_samples 200 \
    --decode_obs_window "$w" --run_suffix "m4-obs${w}" \
    --out_dir "results/sink/m4_v2/lb_obs${w}" --resume
  for m in combined_static dynamic_threshold dynamic_score_rank; do
    python eval_long_bench.py --model \
      "Meta-Llama-3.1-8B-Instruct_m4-obs${w}-${m}_4096_2bits_group32_residual128"
  done
done
' > logs/m4_lb_obs_sweep.log 2>&1 &
```

#### 6）key_norm proxy 诊断（PPL）

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --force_prefix 0 --total_budget 320 --decode_obs_window 32 \
    --modes combined_static,dynamic_score_rank,dynamic_key_norm \
    --out_dir results/sink/m4_v2/ppl_keynorm --resume \
    > logs/m4_ppl_keynorm.log 2>&1 &
```

说明：

- `--decode_obs_window` 只覆盖使用默认窗口的 `dynamic_threshold` / `dynamic_score_rank` / `dynamic_key_norm`；`dynamic_immediate` 保持 `obs_window=0`；
- `--run_suffix` 现在会把 mode 追加到目录名（`m4-obs32-dynamic_score_rank`），多 mode 扫描不会互相覆盖；
- `--force_prefix 0 --total_budget 320` 会按 `force_prefix=0` 读取 full `A_l`，与 M3 新主方法一致；旧结果（fp=2, 256）仍保留在 `results/sink/m4_v2/gsm8k`，不要与新目录混表。

---

## M4.5：FP 预算切分与前缀自动检测（2026-12-08 新增）

**周期建议：1–1.5 周**

> 完整背景、四阶段流程与取舍理由见 `docs/project_pivot.md`。

### 目标

在 M4 收口后，把问题改写为两个可正面回答的子问题：

1. **前缀先验能否自动获得**：`fp` 由模型、模板、校准集共同决定，不应手工硬编码；检测一次、登记复用，并保证"低估便宜、高估昂贵"的偏保守判据。
2. **预算该给近端还是远端**：在每层固定 `B_l = fp + P_l + R` 下，扫描 `(R, P_l)` 的等字节切分，给出设计规则。

### 任务

1. `kivi_sink/prefix_registry.py`：登记表读写、`prefix_token_ids` 校验、`schema_version`；key 为 `(model_id, template_hash, calibration_hash)`（**已完成**，含 `tests/test_prefix_registry.py`）。
2. 校准侧 `detect_prefix()`：逐层 `c_l(k)` 曲线，判据 `k* = min k s.t. #{l: c_l(k) ≥ τ} ≥ θ·L`；`K_max=8, τ=0.5, θ=0.5` 起步，结果附证据（**已完成**；Llama-3.1 现有校准分数检出 `fp=2`，支持层数 29/32）。
3. 预算 schema：`B_l = fp + P_l + R`，取消 `D_l`；`fp` 计入预算（**已完成**，`schema_version=2`，v1 计划自动迁移）。
4. 选择区间 `[fp, T−r_side)`：V 用 `r_v = min(T, R)`，K 用 `r_k = T % R`（**已完成**，`residual_side` 默认 `"v"`）。
5. M4 代码下线：`bench/m4.py` 模式表收缩为静态族；`decode_policy.py` / `dynamic_slots.py` 停止引用；M5 `DynamicOverlay` 停用（**已完成**，仅保留归档模块与历史脚本）。
6. `scripts/prefix_overlap.py`：保护槽与残差尾部重叠诊断（**已完成**，含 `tests/test_prefix_overlap.py`）。
7. 在线 prefill 接入：`kivi_sink/prefix_runtime.py` 校验每条序列的前 `fp` 个 token，batch 全匹配才启用、否则降级 0；`enable_fake_quant` 保存 `m2_base_options` 供逐 batch 重写（**已完成**：m2/m3/m4 PPL、GSM8K 与 m3/m4 LongBench）。
8. E2 等字节 runner：`kivi_sink/bench/e2.py` 定义网格/汇总，`scripts/e2_equal_byte.py` 串行跑 `(R, P_l)` 网格并输出 `summary.{json,csv,md}`（**已完成**；默认 `uniform` 作精确等字节对照，`attention` 可选。GPU 结果 2026-12-09：`B_l=64/128` 等字节改善 0.307/0.342，64 token/层即反超 `R=1024`，`B_l=128` 内部最优很平，见 `results/sink/m45/e2/summary.md`）。
9. E4 长残差窗对照 runner：`kivi_sink/bench/e4.py` 配对统计，`scripts/e4_residual_window.py` 跑 `R=1024, kivi_default` 预测、评分并与 `R=128 + 320` 保护行做逐样本配对比较（**已完成**；GPU 结果 2026-12-10：保护 − `R=1024` = +0.21 / [−0.25,+0.67]，registry 行 −0.05 / [−0.55,+0.46]，点估计平手；严格 `margin=0` 非劣未通过，需登记 margin 或补样本）。

### 验收标准

- [x] E0 重叠诊断：`R=128`、`T=512` 下 V 侧静态索引重叠 46.56% > 5%，确认阶段 3 按侧排除残差窗（2026-12-08）；
- [x] E1 GPU 回归 4/4 通过：default 检出 `fp=2`（29/32 层支持）、no_template / no_bos 检出 `fp=1`、system 检出 `fp=2`，四个用例 bootstrap 均 1000/1000，4 个 registry key 互异；PPL 7.0635 由相同 `fp` 与前缀 token id 等价沿用（显式重跑可选）；
- [x] 登记表在换模板时不会误用旧值（key 含 `template_hash` / `calibration_hash`；单测与 E1 汇总脚本均检查 key 互异）；
- [x] 在线接入：batch 内前缀 token id 全部匹配才启用 `fp`，否则降级为 0，并把 `fp` 个前缀槽均匀并入 `P_l`（`P_l' = P_l + fp`）以保持每层 `B_l` 不变；plan `force_prefix` 与条目 `fp` 不一致时早失败；
- [x] 等字节曲线产出：`B_l ∈ {32,64,128}` × `(R, P_l)` 切分（2026-12-09；`uniform` 10 个 cell：`B_l=64/128` 最优切分分别为 `(32,32)`/`(96,32)`，较全残差降 0.307/0.342 PPL；`R=0` 近似点已排除）；
- [x] 至少一个任务指标（`multi_news`）复现"保护不输大残差窗"（2026-12-10；200 条配对：保护 − `R=1024` = +0.21 / [−0.25,+0.67]、registry 行 −0.05 / [−0.55,+0.46]，sign test 不显著；严格 `margin=0` 非劣未通过，待登记 margin）；
- [x] M4 负结果与切分结论写入 `docs/project_pivot.md` 与 `docs/sink_protection_results.md`。

### 验证命令

```bash
# CPU：静态检查 + 单测
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v

# CPU：前缀重叠诊断（E0）。runs.jsonl 不落逐 token 索引，因此用静态冻结
# 索引（真实 qf=0.25 选择）或逐位置分数 + plan 重建后统计。
python scripts/prefix_overlap.py \
    --positions_json results/sink/m3/plans/static_selection.json \
    --lengths 512 --residual_length 32 64 128 256 \
    --json_out results/sink/m45/e0/overlap_static.json
python -m unittest tests.test_prefix_overlap -v

# CPU：登记表 + detect_prefix + 新 schema + 静态模式表
python -m unittest tests.test_prefix_registry tests.test_allocation tests.test_m4 -v
python -m kivi_sink.bench.calibration --synthetic --mode both \
    --samples 2 --synthetic-layers 3 --max-length 16 --top-m 2 \
    --detect-prefix --prefix-k-max 4 --output /tmp/synthetic_detect.json

# GPU：前缀检测回归（E1）——四个模板/BOS 用例在同一个 nohup wrapper 里
# 串行执行；完整命令（含 GPU= 变量）见 README 的 E1 小节。
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python -m kivi_sink.bench.calibration \
    --device 7 --model LLM-Research/Meta-Llama-3.1-8B-Instruct --mode exact \
    --max-length 512 --samples 8 --detect-prefix --prefix-k-max 8 \
    --prefix-tau 0.5 --prefix-theta 0.5 --prefix-bootstrap 1000 \
    --prefix-registry results/sink/m45/e1/registry_default.json \
    --chat-template auto --output results/sink/m45/e1/default.json \
    > logs/e1_default.log 2>&1 &
# 其余三个用例：--chat-template none / none+--no-special-tokens /
# always+--system-prompt "..."，各自写 registry_{no_template,no_bos,system}.json，
# 输出到 no_template.json / no_bos.json / system.json（完整命令见 README）。
# CPU 汇总（--registry 可重复，脚本会合并）：
python scripts/e1_prefix_regression.py \
    --case default=results/sink/m45/e1/default.json \
    --case no_template=results/sink/m45/e1/no_template.json \
    --case no_bos=results/sink/m45/e1/no_bos.json \
    --case system=results/sink/m45/e1/system.json \
    --expect default=2 --expect no_template=0,1 --expect no_bos=0,1 \
    --expect system=any \
    --registry results/sink/m45/e1/registry_default.json \
    --registry results/sink/m45/e1/registry_no_template.json \
    --registry results/sink/m45/e1/registry_no_bos.json \
    --registry results/sink/m45/e1/registry_system.json \
    --json_out results/sink/m45/e1/summary.json

# GPU：等字节切分（E2）完整网格，串行；输出 summary.{json,csv,md}
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/e2_equal_byte.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --allocations uniform --budgets 32,64,128 \
    --out_dir results/sink/m45/e2 > logs/e2_grid.log 2>&1 &

# CPU：只重算汇总（不加载模型）
python scripts/e2_equal_byte.py --summarize_only \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --allocations uniform --out_dir results/sink/m45/e2

# GPU：E4 长残差窗对照（R=1024，无保护）+ 评分 + 配对汇总
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/e4_residual_window.py --run \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 2 --k_bits 2 --v_bits 2 --residual_length 1024 \
    --out_dir results/sink/m45/lb_r1024 > logs/e4_r1024.log 2>&1 &

# CPU：已有预测时只重算配对（可显式登记非劣 margin；默认 0）
python scripts/e4_residual_window.py \
    --protected_pred pred/Meta-Llama-3.1-8B-Instruct_m3-method_4096_2bits_group32_residual128/multi_news.jsonl \
    --residual_pred pred/Meta-Llama-3.1-8B-Instruct_m45-r1024-kivi_default_4096_2bits_group32_residual1024/multi_news.jsonl \
    --margin 1.0
```

---

## M5：Logical dual-pool cache 与分段 attention

**周期建议：1–2 周**

### 目标

把 fake-quant 的逻辑保护变成接近真实 cache 结构，但不立即修改底层 CUDA kernel。

> 优先级提示（2026-12-08 更新）：M4 已以可解释负结果收口，M5 的三段结构与新框架完全对齐——`QUANTIZED` / `PROTECTED`（对应 `fp + P_l`）/ `RECENT`（对应 `R`）**就是** `B_l = fp + P_l + R` 的实现形态。因此：
>
> - `DynamicOverlay` 与动态槽相关路径停用，不再作为第四段；
> - 显存账本必须把 `R`（每层 `R` 个、层均匀）与 `P_l + fp`（层异质）**分列**，并给出逐层 `B_l`；
> - `R` 是全局参数，改变它会改变三段比例与分段 attention 的切分点；**E5 已完成（2026-12-10）**：`scripts/m5_validate.py --residual-lengths 32,128,256 --seq-len 512 --steps 300 --budget 32` 三档全部通过，并逐档检查三段 partition、FP/quant/metadata 账本与空 `DynamicOverlay` 的 no-op 性质；
> - 前缀登记表产出的 `fp` 直接进入 `PROTECTED` 段，不需要额外的 overlay 机制。

### 任务

1. 定义每层 cache 状态：
   ```text
   FP protected pool: scattered token indices
   KIVI quantized pool: compressed K/V + scale/min
   recent FP window: contiguous latest R tokens
   ```
2. 保证三段互斥，处理边界：
   - protected token 位于 recent window；
   - recent token 滑出并进入 dynamic slot；
   - dynamic slot token 被替换并量化；
   - batch padding 与 left/right padding；
   - RoPE 后 K 与原始 V 的位置对应。
3. 实现分段 attention：
   - FP segment 普通 attention；
   - quantized segment dequantize 后 attention；
   - online softmax 合并；
   - causal mask 正确。
4. 实现逻辑显存统计：
   - FP pool bytes；
   - quantized pool bytes；
   - scale/min/metadata；
   - effective bits/token。
5. 建立正确性测试：
   - 与 fake-quant dense attention 输出对齐；
   - 与 FP attention 在空量化池/空保护池时对齐；
   - 多步 decode 后索引一致。
6. 性能测试仅报告原型开销，不冒充 kernel 收益。

### 建议文件

```text
kivi_sink/
  cache_state.py
  dual_pool_cache.py
  segmented_attention.py
  memory_accounting.py
tests/test_dual_pool.py
```

### 验收标准

- [x] 三段 cache 无重复、无遗漏（`SegmentLayout.validate()` + `tests/test_cache_state.py`，2026-12-04）；
- [x] 多步 decode 后 attention 输出与 dense fake-quant 参考一致（CPU 合成张量，`tests/test_dual_pool.py` + `scripts/m5_validate.py`，decode 误差约 `3e-8`）；
- [x] 理论显存与实际 tensor 元素数一致（`kivi_sink/memory_accounting.py` + `MemoryAccountingTest`）；
- [x] E5：`R=32/128/256` 扫描下三段 partition、分段 attention 与账本一致，空 `DynamicOverlay` 为 no-op（2026-12-10，`scripts/m5_validate.py --residual-lengths`）；
- [x] 能稳定完成长上下文生成（2026-12-10，标准口径 GPU 验证：同 plan PPL dual 7.0557 vs dense 7.0542（+0.0015，0.02%）；LongBench 200 条/任务均值 50.85 vs 对齐 fake-quant 50.94（−0.09，1600 条配对 CI [−0.221,+0.023]，p=0.116）；`results/sink/m5/standard/`）。

### M5 实现与验证（2026-12-04）

实现落在 `kivi_sink/`，**`models/`、`quant/`、CUDA kernel 与 `use_flash=True` 断言均未修改**。M5 默认关闭（`LayerOptions.dual_pool=False`），关闭时 M3/M4 数值不变；开启时 prototype 在 decode 读取阶段改用 `DualPoolCache.segments()` + `segmented_attention`，9 元组 cache 仍照常维护以兼容外层契约。

| 模块 | 对应任务 |
|---|---|
| `kivi_sink/cache_state.py` | 三段互斥/覆盖的 `SegmentLayout`；protected-in-recent 归入 recent |
| `kivi_sink/fake_quant.py` | 新增 `quantize_*_codes` / `dequantize_*_codes`，原 `fake_quantize_*` 数值不变 |
| `kivi_sink/dual_pool_cache.py` | 压缩 codes + scale/min、散落 FP 池、recent window、K/V 联合 attention 分区、M4 动态槽 overlay、`validate()` |
| `kivi_sink/segmented_attention.py` | FP / quant 分段 + online softmax 合并、GQA、2D/4D mask、dense 概率输出 |
| `kivi_sink/memory_accounting.py` | 逐 tensor 字节、scale/min/metadata、effective bits/token、理论打包 payload |
| `kivi_sink/prototype.py` | `append → 读 → finalize` 时序接入；dense/dual 逐 token 对齐 |
| `scripts/m5_validate.py` | 合成张量 dense vs dual 正确性 + 显存报告；`--residual-lengths` 做 E5 的 `R` 扫描 |
| `scripts/m5_gpu_runs.sh` | 单卡 validate → PPL → LongBench，`nohup` 保活 |

关键设计点：

- K/V 的 `quant_len` 不同（K 按 `residual_length` 分块，V 每步滑 1 token），因此**每侧独立三段布局**；attention 另用“任一侧 FP 即 FP”的联合分区（`attention_layouts`）保证 K/V 按绝对位置配对。联合 FP 段中另一侧的 value 可能来自反量化；这是计算分组，不代表两侧共享精度边界。
- decode 必须先 `append` 到 recent、读取、再 `finalize_step`；窗口刚满 `residual_length` 的那一步仍以 FP 读取，与 dense 路径一致。
- 保护 token 在 recent 时归入 recent，不额外占槽；滑出 recent 时才拷贝进 FP 池并跳过 low-bit code。
- M4 动态槽 overlay 已在 M4.5 停用：prototype 不再生成 overlay，`segments()` 始终以 `dynamic=None` 读取；归档实现仍保留，E5 用零容量 overlay 验证其 no-op 性质。
- `memory_accounting` 只统计 dual-pool cache 的 tensor；同时保留的 9 元组 dense cache 不计入，因此**不能据此声称显存节省**。

验证命令（完整说明见 `docs/m5_dual_pool_cache.md`）：

```bash
# CPU：静态检查 + 456 项单测（5 skip）+ 合成张量 correctness/账本
python -m compileall kivi_sink scripts benchmarks tests
python -m unittest discover -s tests -v
python scripts/m5_validate.py \
    --seq-len 32 --steps 16 --budget 5 --selection fixed_window \
    --json-out results/sink/m5/validate.json

# CPU：E5 的 R 扫描（partition / 分段 attention / 账本 / 空 overlay no-op）
python scripts/m5_validate.py --residual-lengths 32,128,256 \
    --seq-len 512 --steps 300 --budget 32 \
    --json-out results/sink/m5/e5_residual_scan.json

# GPU：一键 validate → PPL(combined_static, --dual_pool) → LongBench smoke
mkdir -p logs
nohup bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m5_all.log 2>&1 &
tail -f logs/m5_all.log

# 或直接复用现有 runner
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --prefill_length 512 --decode_length 512 --windows 2 \
    --total_budget 320 --force_prefix 0 \
    --modes combined_static --dual_pool \
    --out_dir results/sink/m5/ppl --resume > logs/m5_ppl.log 2>&1 &

nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 5 --k_bits 2 --v_bits 2 --method method --dual_pool \
    --run_suffix m5-dual-method --max_samples 5 --max_length 4096 \
    --prefill_chunk 512 > logs/m5_longbench.log 2>&1 &
run=$(ls -td pred/*_m5-dual-method_* | head -1)
python eval_long_bench.py --model "$(basename "$run")"

# GPU：标准口径（8×2048 PPL dual on/off + 200 条/任务 LongBench）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID bash -c '
set -euo pipefail
GPU=4; MODEL=LLM-Research/Meta-Llama-3.1-8B-Instruct; OUT=results/sink/m5/standard
mkdir -p logs "$OUT"
COMMON="--model_name_or_path $MODEL --device $GPU --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 --a_l_json results/sink/calibration/llama31_both_prefix2.json --fp16_json results/sink/ppl/llama31_fp16.json --prefill_length 512 --decode_length 2048 --windows 8 --total_budget 320 --force_prefix 0 --modes combined_static --resume"
python scripts/m4_matrix.py $COMMON --dual_pool --out_dir "$OUT/ppl_dual"
python scripts/m4_matrix.py $COMMON --out_dir "$OUT/ppl_dense"
python scripts/m3_longbench.py --model_name_or_path "$MODEL" --device "$GPU" \
    --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --method method --dual_pool --run_suffix m5-dual-method-200 \
    --max_samples 200 --max_length 4096 --prefill_chunk 512 --resume
run=$(ls -td pred/*_m5-dual-method-200_* | head -1)
python eval_long_bench.py --model "$(basename "$run")"
cp "$run/result.json" "$OUT/longbench_dual_method.json"
' > logs/m5_standard.log 2>&1 &
```

标准口径结果（2026-12-10，`results/sink/m5/standard/`）：

- **PPL（8×2048）**：dense 7.05423 vs dual 7.05570，Δ +0.00147（+0.02%）；距 fp16 0.13776 / 0.13923；耗时 378.6 s vs 939.1 s（2.48×，原型开销）。
- **当前 dense 基准 7.0542** 比 M3 记录的 7.0635 低 0.0093（同 plan；差异来自 residual-aware 选择区间修复，M3 的 `selection_offset=2` 对 attention 不生效）。
- **LongBench 200 条/任务**：M5 dual 均值 50.85 vs `m3-method` 前 200 条 50.94（Δ −0.09）；1600 条配对 Δ −0.090，95% CI [−0.221, +0.023]，符号检验 p=0.116；仅 `multi_news` 名义 p=0.040。`m3-method` 为 12-04 旧代码，纯 dual-pool 对齐证据以 PPL on/off 为准；待补当前代码的 200 条 dual-off 行。
- **账本**：protected FP 10.49 MB（= metadata×8）、recent FP 133.69 MB、quant codes 1.27 GB（uint8 未打包）、metadata 14.94 MB，合计 1.59 GB；`effective_bits_per_token ≈ 19,389` vs fp16 32,768（约 59%）。9 元组 dense cache 仍同时维护，不能据此声称显存节省。

当前状态：CPU 正确性、partition、账本、E5 `R` 扫描与标准口径 GPU 验证全部通过。M5 完成后进入 **M5.5（Qwen2.5 移植与跨模型复跑）**，详见第 10 节；M5.5 不阻塞 M6/M7 的 Llama 结果整理。

---

## M6：效率系统化与 kernel 原型

**周期建议：1–2 周，允许降级**

### 目标

在精度结论成立后，评估真实系统价值。该阶段是高风险增量，不应阻塞论文主体。

### 任务

1. 先做 profiling：
   - attention 时间；
   - score 更新时间；
   - index 维护时间；
   - quantize/dequantize 时间；
   - Python 开销占比。
2. 确定 kernel 修改范围：
   - decode 优先，prefill 其次；
   - 单 batch/固定 head 维度优先；
   - 避免一开始追求完整 vLLM 集成。
3. kernel 原型需求：
   - scattered FP indices；
   - FP/quantized 双格式；
   - online softmax；
   - decode slot 更新；
   - 与 RoPE 后 K/V layout 兼容。
4. 对照组：
   - KIVI 原路径；
   - dense dequantize path；
   - logical dual-pool；
   - segmented kernel。
5. 若 kernel 无法按期完成，正式降级为：
   - fake-quant accuracy；
   - logical dual-pool correctness；
   - theoretical memory accounting；
   - profiling bottleneck 分析。

### 交付物

- profiling 报告；
- kernel prototype 或降级说明；
- latency/tokens/s/peak memory 表。

### 验收标准

- [x] 有明确 profile 热点（GPU 实测已定位：dense/dual-pool 热点 `quantize_dequantize` 约 45.7%/45.6%；Triton 路径热点 `index_maintenance` 49.4%（110.7 ms/step），kernel `attention` 本体仅 7.1%（15.9 ms/step，vs dual 87.0）；torch reference 热点 `attention` 66.0%）
- [x] 若报告加速，必须包含相同输出长度与相同 KV 状态（`bench/m6.py` 强制 `same_output_length` / `same_timed_tokens` / `output_equivalence` / `kv_state_equivalence`；GPU 实测 batch=1 Triton 157.6 vs dual 182.9 ms/step，结构 KV 状态一致、kernel 行 max logit diff=0.078 <=0.1；但 `logical_dual_pool` 行 0.125 >0.1 使 `output_equivalence`/`speedup_requires_same_state` 为 false，需先修正指标/阈值再刷新报告）
- [x] 不因 Python 原型开销得出错误的 kernel 结论（timing pass 与 profiling pass 分离；CUDA section sync 只用于相对占比；torch reference 明确标注非 kernel；无 Triton 实测时自动写入 degradation 列表）

### M6 实现与验证（2026-12-16）

实现落在 `kivi_sink/` 与 `scripts/`，**不修改 `models/`、`quant/`、CUDA kernel 与 9 元组 cache 契约**；`LayerOptions.decode_kernel` 默认 `None`，关闭时 M3/M4/M5 数值不变。

| 模块 | 对应任务 |
|---|---|
| `kivi_sink/profiling.py` | `SectionProfiler`：attention / score_update / index_maintenance / quantize_dequantize / python_overhead（派生）、`enable_profiling`/`collect_profile`、merge |
| `kivi_sink/kernel_attention.py` | `KernelRowView`、`build_kernel_view`、torch 分块 reference kernel、`fused_decode_step`、`cache_state_signature` |
| `kivi_sink/triton_segmented.py` | GPU Triton decode kernel（FP 段 + quant 段 fused dequant + online softmax，`HAS_TRITON` guard） |
| `kivi_sink/prototype.py` | `LayerOptions.decode_kernel`（`torch`/`triton`，要求 `dual_pool=True`）；section 计时 hook 与 decode kernel 分派 |
| `kivi_sink/bench/m6.py` | 4 个 control 注册、profile breakdown/hotspot、等价性/降级门禁、markdown/csv/json 渲染 |
| `scripts/m6_profile.py` | synthetic / model 两模式 runner：先 un-profiled timing pass（latency/tokens/s/peak mem/输出/state digest），再 profiling pass |
| `scripts/m6_gpu_runs.sh` | 单卡 validate → torch → triton，`nohup` 保活 |
| `scripts/m4_matrix.py`、`scripts/m3_longbench.py`、`scripts/m3_matrix.py`、`scripts/m4_longbench.py`、`kivi_sink/bench/m4.py` | 新增 `--decode_kernel`（需配合 `--dual_pool`），让 PPL / LongBench 走 fused kernel 路径 |
| `tests/test_m6.py` | profiler、kernel view 分区与取值、torch/Triton 等价（Triton 在无 GPU 时 skip）、报告门禁、synthetic CLI |

CPU 合成结果（`results/sink/m6/profile_cpu.{json,md,csv}`，1 层 stub、float32、512 prefill + 64 decode、10 槽/层）：dense 0.298 ms/step、logical dual-pool 0.795 ms/step、segmented kernel torch reference 1.129 ms/step；两组双池输出差 `2.2e-8`、最终 `DualPoolCache` 摘要完全一致。torch reference 的 `attention` section 包含逐 chunk Python 循环，因此 CPU 上慢于 dual-pool；报告自动进入降级模式（`triton_measured=false`），不发布加速声明。

验证命令：

```bash
# CPU：静态检查 + 单测 + 合成 profiling/等价性报告
python -m compileall kivi_sink scripts benchmarks tests
python -m unittest discover -s tests -v
python scripts/m6_profile.py --synthetic \
    --prefill_length 512 --decode_steps 64 --profile_steps 32 \
    --warmup_steps 2 --residual_length 128 --group_size 32 \
    --slots_per_layer 10 --force_prefix 0 \
    --json_out results/sink/m6/profile_cpu.json \
    --md_out results/sink/m6/profile_cpu.md \
    --csv_out results/sink/m6/profile_cpu.csv

# GPU：单卡顺序 validate -> torch -> triton（nohup 保持 ssh 断开后继续）
mkdir -p logs
nohup bash scripts/m6_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m6_all.log 2>&1 &
tail -f logs/m6_all.log

# GPU：PPL / LongBench 走 Triton kernel 路径（与 --dual_pool 同时给出）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --prefill_length 512 --decode_length 512 --windows 2 \
    --total_budget 320 --force_prefix 0 \
    --modes combined_static --dual_pool --decode_kernel triton \
    --out_dir results/sink/m6/ppl_triton --resume \
    > logs/m6_ppl_triton.log 2>&1 &

nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --method method \
    --dual_pool --decode_kernel triton \
    --run_suffix m6-triton-method --max_samples 200 \
    --max_length 4096 --prefill_chunk 512 > logs/m6_lb_triton.log 2>&1 &
run=$(ls -td pred/*_m6-triton-method_* | head -1)
python eval_long_bench.py --model "$(basename "$run")"
```

GPU 实测（2026-12-16/17，Llama-3.1-8B-Instruct，2-bit，`R=128`，10 槽/层，fp16；产物 `results/sink/m6/profile_gpu_{torch,triton}.*`、`ppl_triton_formal/`、`pred/..._m6-triton-method_.../`）：

- **Profiling（batch=1，512 prefill + 128 decode，warmup=16）**：`profile_gpu_triton` 同轮 kivi_default 79.4、dense 92.0、logical dual-pool 182.9、segmented kernel（Triton）**157.6 ms/step**（6.35 tok/s，相对 dual 1.16×，相对 dense 0.58×；峰值显存 15.47 GB；max logit diff 0.078，结构 KV 状态一致）。torch reference 为 457.1 ms/step。
- **Decode section**：dense/dual 热点 `quantize_dequantize`（45.7%/45.6%）；Triton 路径热点 `index_maintenance` **49.4%（110.7 ms/step）**，`attention` 仅 **7.1%（15.9 ms/step）**（相对 dual 87.0 ms/step 约 5.5×，相对 torch reference 430.5 ms/step 约 27×），`quantize_dequantize` 22.3%（50.0 ms/step），`python_overhead` 21.2%（47.5 ms/step）。prefill 热点 dual/Triton 均为 `DualPoolCache.from_prefill` 的 `quantize_dequantize` 约 68%。
- **正式 PPL（8×2048，batch=8）**：Triton **7.05134** vs M5 dense 7.05423 / dual 7.05570（差 −0.041% / −0.062%；距 fp16 0.13487）；逻辑账本 total `1,587,705,856 B` 与 M5 标准逐字节一致。耗时 1591.9 s vs dual 939.1 s / dense 378.6 s（batch=8 下 Triton 慢 1.70×/4.20×）。
- **LongBench（Triton，8 任务 ×200 条）**：均值 **50.911** vs M5 dual 50.851 / M3 200 条 50.941（−0.03 / +0.06）；逐任务变化均在 ±0.18 内（qasper 相对 M5 +0.45，但与 M3 42.22 对齐）；4D additive decode mask 修复后真实 `model.generate` 全部任务跑通。
- **batch 依赖**：batch=1 时 Triton 端到端比 M5 dual 快 1.16×；batch=8 正式 PPL 慢 1.70×，原因是 Triton wrapper 按 batch row 在 Python 循环 `build_kernel_view` + kernel launch，且长序列（2560 token）放大索引构建与逐 token 循环开销。
- **门禁现状**：`profile_gpu_triton` 的 `claim_scope = segmented kernel prototype (Triton backend)`、`triton_measured=true`、`degradation=[]`；`kv_state_equivalence=true`；`output_equivalence=false` 仅因 `logical_dual_pool` 的 max logit diff=0.125 > 默认 tolerance 0.1（kernel 行 0.078 通过、`kivi_default` 已排除），并级联使 `speedup_requires_same_state=false`。
- 峰值显存 15.35–15.52 GB 由权重主导，9 元组 dense cache 仍维护，**无显存收益声明**。

### M6 后续工作（未完成，按优先级）

1. **报告门禁与计时稳定性**
   - 将 `output_equivalence` 从 128k vocab 上的 max 绝对 logit 差改为更稳健的指标（`mean_abs_diff` + top-1 一致率；或模型默认 tolerance 提到 0.2），解决 `logical_dual_pool` 0.125 > 0.1 的误报并让 `speedup_requires_same_state` 与 `claim_scope` 一致；
   - `scripts/m6_profile.py` 增加 repeat 取中位数（当前单次计时跨轮约 5–15% 抖动），刷新 `profile_gpu_{torch,triton}` 为新门禁格式与稳定数字。
2. **Triton kernel 性能优化（decode 优先）**
   - 缓存/预分配 `KernelRowView` 的位置索引、`group_ids` 与 FP/recent 连续缓冲区，移除每层每步的 `torch.unique / searchsorted / FP gather`（当前 `index_maintenance` 占 49.4%，约 110.7 ms/step，是第一瓶颈）；
   - batch 并行：消除 Triton wrapper 的逐 row Python 循环，把 batch 放进 grid 或批量布局，恢复 batch=8 PPL 吞吐（当前比 M5 dual 慢 1.70×）；
   - decode slot 更新 kernel 化：融合/替换 `finalize_step` 的 V 每步滑出量化与 K 块量化（当前 `quantize_dequantize` 占 22.3%），并做 bit packing（codes 仍 uint8，物理大小比 2-bit 理论值大 4×）；
   - 去掉 prototype 同时维护的 9 元组 dense cache 镜像，之后才有真实显存收益可报；
   - 可选：优化 prefill 侧 `DualPoolCache.from_prefill`（prefill `quantize_dequantize` 约 67%）；扩展 padding batch mask 支持（当前仅无 padding / 全零 4D decode mask）；评估是否需要 CUDA 实现（若 Triton 优化后仍达不到目标，或需要与 KIVI 现有 CUDA `kivi_gemv`/cache 接口深度集成）。
3. **系统集成与主张收口**
   - 将 compact cache + Triton decode kernel 接入 `models/llama_kivi.py` 与 `quant/` 真实路径（当前仍是 `kivi_sink/prototype.py` 运行时 patch），支持真实 `generate`/batch/padding；
   - 在 batch=1 与 batch=8 两个口径下重测延迟/tokens/s/peak memory，并验证与 KIVI 原生路径、dense fake-quant 的对照；只有通过同输出长度与结构 KV 状态检查后才报告加速；
   - 补充 LongBench/PPL 在优化版本上的回归与文档更新（M7 前冻结数字与 commit）。

---

## M7：消融、论文与复现包

**周期建议：1 周**

### 目标

把实验从“能跑”整理成可信研究结论。

### 任务

1. 补齐全消融：
   - 总预算 `P`；
   - top-M；
   - lambda；
   - dynamic slot 比例 eta；
   - recent window R；
   - decode 重排间隔 T；
   - 校准样本数；
   - query 范围。
2. 重新冻结代码与预算文件：
   - 不允许实验后无记录地修改 plan；
   - 保存 git commit 与配置 hash。
3. 汇总图表：
   - 层间预算分布；
   - attention mass 分布；
   - 预算-精度曲线；
   - oracle gap；
   - keep/quantize 比例；
   - memory/latency trade-off；
   - 校准稳定性。
4. 论文叙事：
   - 问题：全局统一 sink 保护忽略层间异质性与 decode 新 token 的观察期；
   - 方法：离线预算分配 + 在线 token 选择 + 延迟量化；
   - 证据：相同 FP byte budget 下的 baseline 矩阵与消融；
   - 边界：fake-quant / logical pool / kernel 的主张分层。
5. 复现包：
   - 一键安装；
   - 一键下载模型/数据；
   - 一键跑 smoke；
   - 一键生成主表；
   - README 明确 GPU 与依赖版本。

### 验收标准

- [ ] 主表每个数字可由日志与配置追溯；
- [ ] 消融覆盖核心超参；
- [ ] 负结果或降级结论明确；
- [ ] 第三方能在相同 GPU 环境复现 smoke test。

---

## 4. 推荐目录演进

当前仓库已有 `models/`、`quant/`、`benchmarks/`。建议新增独立 `kivi_sink/`，避免一开始大改上游 KIVI 模型代码：

```text
kivi_sink/
  __init__.py
  config.py               # SinkConfig 与实验配置
  bench/calibration.py          # 校准流程
  attention_stats.py      # exact/proxy attention 统计
  sink_score.py           # token score / layer score
  fake_quant.py           # KIVI fake-quant 与 protected mask
  allocation.py           # 层间预算分配
  selection.py            # prefill token selection
  decode_policy.py        # decode 决策
  dynamic_slots.py        # 动态槽位状态机
  cache_state.py          # 三段 cache 元数据
  dual_pool_cache.py      # logical dual-pool
  segmented_attention.py  # 分段 attention
  memory_accounting.py    # 显存与 metadata 统计

benchmarks/
  runner.py               # 现有 LongBench/efficiency
  sink_runner.py          # sink 实验编排
  ppl.py
  ruler.py
  gsm8k.py
  codegen.py

tests/
  test_sink_score.py
  test_allocation.py
  test_fake_quant.py
  test_decode_policy.py
  test_dual_pool.py

results/sink/
  plans/
  runs/
  summaries/
```

---

## 5. 关键里程碑与时间线

以研究方案原有 8 周计划为基础，按 **Llama-first（L1）** 调整为更可执行的节奏：M0–M5 全部在 `Llama-3.1-8B-Instruct` 上完成并冻结，Qwen2.5 的移植与跨模型复跑放在 M5.5：

| 时间 | 里程碑 | 关键输出 | Go / No-Go |
|---|---|---|---|
| 第 0.5–1 周 | M0 Llama 跑通、基线冻结与模型策略确认 | Llama-3.1-8B 基线（Llama-2 已暂停）、环境记录、L1 选型记录 | Llama smoke 通过且 L1 经用户确认；否则先解决环境问题 |
| 第 1.5–2 周 | M1 可观察 | token score、`A_l`、proxy 相关性 | 层间分数存在非平凡差异；否则转向 head 级或误差项 |
| 第 3 周 | M2 可保护 | fake-quant、预算分配、oracle 验证 | oracle 保护必须有增益；否则重新定义 score |
| 第 4–5 周 | M3 主矩阵 | 相同预算 baseline 对比（Llama） | 主方法（A_l 分配 + 在线选择，fp=0, 320）稳定优于 KIVI default；主方法显著优于 fixed_window（同预算无前缀）；固定前缀作为发现结论（选择自然覆盖 0、1）；层间分配差异如实标注（噪声内亦可） |
| 第 5–6 周 | M4 decode | 观察窗与动态槽位（Llama） | 长输出任务显示动态保护必要性 |
| 第 6–7 周 | M5 logical cache | 三段 cache 与正确性测试（Llama） | 输出对齐 fake-quant；否则保留 dense simulation |
| 第 7–8.5 周 | M5.5 Qwen2.5 移植 + 1.5B/7B 冒烟 | `qwen2_kivi.py`、cache 契约与移植 smoke | 冒烟通过；否则 Llama 保底 |
| 第 8.5–10 周 | M5.5 Qwen 最小集复跑 | 主矩阵与核心对比在 Qwen 上复跑 | 结论与 Llama 一致，或差异可解释 |
| 第 10–11.5 周 | M6/M7 系统与论文 | profiling/kernel 或降级、消融、初稿 | kernel 只作增量，不阻塞论文主体 |

---

## 6. 实验优先级

### 必做实验

1. FP16/BF16 与 KIVI default；`all_prefill` 作为保护族上界单独列出（不等同于 FP16）；
2. 本方法：$A_l$ 层间异质预算 + attention 选 token；
3. 层间统一 `fixed_window` 主对照（fp=0，320 槽，位置 2–11，不读分数）；
4. 机制拆解：主方法（fp=0, 320）vs `fixed_window`（隔离 selection）、`prefix_attention` / prefix-only（固定前缀作为发现结论）、full random；
5. 层间异质性消融：`uniform` 分配一次；`random` / `reverse` / `quant-error-only` / `combined` 只引用 M2 PPL 诊断（全距 0.0018），M3 不重跑；
6. 静态组内 top-$k$ vs 在线 prefill 选择；
7. oracle token selection（可选，不进主表）；
8. MultiAlloc 外部 baseline（预算口径允许时复现，否则单列并注明差异）；
9. combined static vs full dynamic（dynamic 在 M4 验证）；
10. 核心预算与 eta 消融。

### 应做实验

1. recent window `R`；
2. top-M；
3. lambda；
4. 校准样本数；
5. exact query vs last 25% query；
6. proxy 与 exact score 相关性（`key_norm` 仅作 proxy 诊断，**永不作为对照组**）。

### 可选实验

1. K-only / V-only 保护诊断；
2. recalibrated protection；
3. 第二量化器泛化；
4. head 级预算分配；
5. 低频重排间隔 T；
6. segmented kernel 端到端效率。

---

## 7. 主要风险与降级方案

| 风险 | 信号 | 应对 |
|---|---|---|
| 层间 sink 依赖差异不显著 | `A_l` 方差小、预算向量接近 uniform | 加入 `E_l`、head 级统计或转向实证分析 |
| attention mass 不能预测量化代价 | oracle 有收益但 attention 排序无效 | 调整 top-M/query 范围，提升量化误差项权重 |
| 校准不稳定 | bootstrap 方差大、预算向量变化剧烈 | 增加样本、median 聚合、报告多校准集一致性 |
| Flash attention 拿不到 score | exact hook 成本过高 | 使用 proxy 并报告相关性；exact 仅用于小模型/代表层 |
| scattered cache 破坏 KIVI kernel 假设 | CUDA 原型复杂度失控 | 先 fake-quant 和 logical pool，不声称 kernel 收益 |
| decode 每步统计开销过高 | tokens/s 明显下降 | 降低 score 更新频率、使用 proxy、只统计候选 token |
| 动态 FP slot 收益不足 | 长输出任务无差异 | 将 decode 延迟量化定位为负结果或条件性收益 |
| Qwen2.5 后置移植拖延 | M5.5 的 `qwen2_kivi.py` 与 GQA/RoPE/chat template 验证超时 | 保持 Llama-3.1 为主模型，Qwen 降级为 future work；M0–M5 不引入 Qwen |
| benchmark 泄漏或不可比 | 校准与测试重叠、预算不一致 | 严格分离数据集，统一 effective FP byte budget |
| 论文主张超出实现 | 只有 fake-quant 却报告加速 | 按 M2/M5/M6 分层限制 claim |

---

## 8. 立即可执行的第一批任务

建议从以下 9 个小型 PR/commit 开始，每个保持独立可回滚：

1. **跑通 Llama 原始项目并记录基线**
   - 不改代码，按 README 执行 `example.py`、`long_context_example.py`、`mem_spd_test.py` 与 LongBench smoke；
   - 记录环境版本、KIVI 参数与 Llama 路径限制。
2. **确认 L1 模型策略并补齐 Llama 配置**
   - 与用户确认 M1–M5 使用 Llama-3.1-8B，Qwen2.5 后置到 M5.5；
   - 在 `config/model2maxlen.json` 补充 Llama-3.1-8B 条目，产出选型记录。
3. **实验元数据增强**
   - 修改：`benchmarks/csv_logger.py`、`benchmark.py`
   - 内容：记录 seed、GPU、依赖版本、配置 hash。
4. **创建 `kivi_sink.config`**
   - 定义 `SinkConfig`；
   - 统一 CLI 字段与 JSON schema；
   - 增加 config 校验。
5. **实现 token sink score 纯函数**
   - 不加载模型，先用随机 attention tensor 测试；
   - 支持 query 范围和 head 聚合。
6. **实现预算分配纯函数**
   - proportional + largest remainder；
   - `P_min/P_max`；
   - static/dynamic 拆分；
   - deterministic random seed。
7. **实现 KIVI fake-quant 独立工具**
   - 对齐 `quant/` 的 group 语义；
   - 输出量化误差 `E_l^K`、`E_l^V`。
8. **新增 calibration runner**
   - 加载少量样本；
   - exact/proxy 模式；
   - 保存 score 与层分数。
9. **新增 sink experiment runner**
   - 挂接现有 LongBench；
   - 先支持 uniform/oracle 小规模验证；
   - 结果写入独立 JSONL。

---

## 9. 成功标准

### 研究成功

- 在相同有效 FP byte budget 下，combined allocation 相比 uniform/random/reverse 带来稳定精度提升；
- oracle gap 被量化，说明当前排序规则仍有改进空间但方向正确；
- decode 动态策略在长输出任务上优于静态保护或 KIVI recent window；
- 负结果同样被清晰归因，而不是混杂实现 bug 或预算不公平。

### 工程成功

- 每个核心模块有单元测试；
- 主要实验可由脚本复现；
- fake-quant、logical pool、kernel 的能力边界清晰；
- 显存与延迟报告包含 metadata、校准开销和在线统计开销。

### 论文成功

- 方法主张、实验矩阵和实现阶段一致；
- 不把 fake-quant 结果解释为真实加速；
- 提供层间异质性与 decode 观察期的可解释证据；
- 复现包足以支持 smoke test 和主表抽查。

---

## 10. 模型迁移策略：Llama-first → Qwen 移植（L1：全 Llama 验证后移植）

> 本节定义模型迁移策略，并已并入 M0.2 与第 5 节时间线；核心判断不变：Qwen2.5-7B 是最终主模型候选，但只在 M5.5 进入。
>
> **执行模式：L1。** M1–M5 全部在 `Llama-3.1-8B-Instruct` 上完成并通过验收、冻结结果后，再进入 M5.5 的 Qwen2.5 移植与跨模型复跑。L2（M1–M2 后立即移植）仅作为进度压力下的降级选项，不作为默认。
>
> 修订日期：2026-11-21

### 10.1 为什么采用 Llama-first + L1

1. **上游 KIVI 已提供 Llama 路径的现成入口**：`example.py`、`long_context_example.py` 可直接作为算法正确性的第一参照。
2. **算法归因最干净**：M1–M5 全部在同一个模型上完成，任何收益/负结果都发生在同一条已验证的量化与 cache 路径上；不会把“模型移植 bug”混进“算法有效性”的结论。
3. **Qwen2.5 不需要升级依赖**：Qwen2.5 走 `qwen2` 架构，当前 `transformers==4.43.1` 已有 `Qwen2ForCausalLM`；真正需要升级依赖的是 Qwen3 / Llama-4，暂不作为第一版目标。
4. **移植阶段独立可控**：M5.5 有明确的输入（Llama 上已冻结的算法与实验配置）、输出（Qwen 上的 baseline 与复跑结果）和 Go/No-Go 门；失败时 Llama 保底，不拖垮论文主线。

L1 的代价是主矩阵需要在 Qwen 上再跑一遍。为控制成本，M5.5 只复跑“论文主表 + 核心结论”所需的最小集合，不在 Qwen 上重复全部消融（见 M5.5.5）。

### 10.2 模型角色与冻结顺序

| 角色 | 模型 | 用途 | 进入阶段 | 基线冻结 |
| --- | --- | --- | --- | --- |
| 开发宿主 | `meta-llama/Llama-3.1-8B-Instruct` | M1–M5 全部创新模块、GQA、长上下文 | M0.1 | 首个冻结 |
| MHA 回归（**暂停**） | `meta-llama/Llama-2-7b-hf` | MHA 路径回归、LongBench 兼容 | 暂停（2026-11-26） | 不冻结 |
| Qwen 移植开发 | `Qwen/Qwen2.5-1.5B-Instruct` | 移植正确性、低成本复跑 | M5.5 | 移植后冻结 |
| 最终主模型候选 | `Qwen/Qwen2.5-7B-Instruct` | 论文主表、M3/M4/M5 复跑 | M5.5 | 移植通过后冻结 |
| 跨模型泛化 | `meta-llama/Llama-3.1-8B-Instruct` | 第二 family、泛化表 | M5.5/M7 | 复用开发宿主基线 |
| 可选第二 family | `mistralai/Mistral-7B-Instruct-v0.2` | 已有实现，低成本第三模型 | M7 可选 | 可选 |
| 暂缓 | Qwen3-8B / Llama-4 | 需要新 transformers，单独分支 | 仅硬性要求时 | 不阻塞 |

原则：

- 同一模型、同一 revision、同一 tokenizer、同一生成参数才可比较；
- 每个模型单独冻结 FP16/BF16 与 KIVI baseline，不同模型的数字不混表；
- Qwen2.5-7B 成为主模型的前提是 M5.5 验收门全部通过；否则 Llama-3.1 继续作为主模型，Qwen 降级为 future work；
- M5.5 开始后，Llama 上的算法实现、预算文件与主结果进入冻结状态；只允许带 changelog 的 bug fix，不允许无记录地调整参数。

### 10.3 新阶段 M5.5：Qwen2.5 移植与跨模型复跑

**插入位置：M5 之后、M6 之前。** 启动条件：M1–M5 在 Llama-3.1-8B 上全部通过验收，且主结果已按 10.7 的冻结门归档。

**周期建议：2–3 周（移植 1–2 周 + Qwen 复跑 1–1.5 周），超时则降级，不阻塞 M6/M7。**

#### M5.5.1 抽出模型无关层

目标：避免 Qwen 移植时复制第三份量化/缓存代码。

建议新增：

```text
models/kivi_common.py
  split_prefill_kv(...)          # prefill 的 K/V 切分规则
  quantize_k_cache(...)          # K per-channel 量化 + 转置
  quantize_v_cache(...)          # V per-token 量化
  update_k_cache(...)            # decode 的 K 窗口/整块量化
  update_v_cache(...)            # decode 的 V 滑窗/逐 token 量化
  build_kivi_cache(...)          # 9 元组组装
  validate_cache_contract(...)   # shape/dtype/长度断言
```

要求：

- 只搬运现有 `llama_kivi.py` / `mistral_kivi.py` 中与模型无关的分支；
- 不改变数值路径与 cache 9 元组契约；
- Llama 路径重构后必须通过 M0 的 smoke test，以及 M1–M5 已冻结的主结果回归；
- 如果重构风险过高，允许先保留 Llama 实现不动，在 `qwen2_kivi.py` 中复制逻辑；把“抽公共层”作为 M6 的可选整理项，不作为 M5.5 的阻塞项。

#### M5.5.2 新增 `models/qwen2_kivi.py`

按 `llama_kivi.py` 的层级复制，适配 Qwen2：

| 组件 | 适配点 |
| --- | --- |
| `Qwen2Attention_KIVI` | Qwen2 的 `q_proj/k_proj/v_proj` **带 bias**，`o_proj` 无 bias；不要直接复用 `config.attention_bias` |
| RoPE | 按 4.43 的 `Qwen2RotaryEmbedding` / `apply_rotary_pos_emb` 用法接入 |
| MLP / Norm | 复用 `Qwen2MLP`、`Qwen2RMSNorm` |
| GQA | 量化路径依赖 CUDA kernel 的 `ratio = nh/nh_kv`；FP16 路径用 `repeat_kv` |
| mask | 复用 `_prepare_4d_causal_attention_mask`；Qwen2.5-7B 默认不启用 sliding window（以 config 为准） |
| cache | 保持 9 元组与末位 `kv_seq_len` 约定 |
| generate | `prepare_inputs_for_generation` 兼容 `DynamicCache → legacy tuple` |

约束：

- 不升级 `transformers`；Qwen2.5 使用 `qwen2` 架构；
- 不修改 `quant/` 的量化格式与 CUDA kernel；
- 版本相关字段统一 `getattr(config, ..., default)`，不把版本判断散落在模型文件里。

#### M5.5.3 Qwen2.5-1.5B 冒烟

- [ ] `python -m compileall models quant utils metrics.py` 通过；
- [ ] 2bit/4bit、`group_size=32/64`、`residual_length=32/128` 至少各一组；
- [ ] prefill `T <= R`、`T > R`、`T % R == 0` 三种切分正确；
- [ ] decode 1 步、decode `R+1` 步 cache 形状正确；
- [ ] GQA ratio = 6（1.5B）下无 head 维错误；
- [ ] 同一 K/V 张量经 Llama/Qwen 量化器得到逐元素一致的 code/scale/mn；
- [ ] KIVI 与 FP16 的 logits/PPL 偏差在预期范围，无 NaN；
- [ ] 8K 上下文生成 smoke 通过；
- [ ] batch=1、无 padding 为必过；left padding 只记录问题，不作为第一版阻塞项。

#### M5.5.4 Qwen2.5-7B 基线与 Go/No-Go

- 在 7B 上复跑 LongBench 子集 / NIAH / GSM8K smoke；
- 记录 KIVI-2 / KIVI-4 的精度、峰值显存、tokens/s；
- 与 Llama-3.1-8B 的 KIVI 退化幅度对比，确认没有“移植导致的异常退化”。

**Go 条件（全部满足）：**

- [ ] 1.5B 与 7B 冒烟全部通过；
- [ ] 7B 的 KIVI-4 平均分与 FP16 差距不超过 Llama 同配置差距的 1.5 倍；KIVI-2 若差距更大，需给出可解释原因；
- [ ] 至少 3 个随机种子或确定性任务结果稳定；
- [ ] 移植 + 复跑总耗时不超过 3 周。

**No-Go 处理：**

- 保留 Llama-3.1 作为论文主模型，Qwen 移植转为并行/后置任务；
- M7 中把 Qwen 写成 future work，不把未验证的 Qwen 数字放进主表；
- 不因为“模型更新”而牺牲 baseline 的可复现性。

#### M5.5.5 Qwen 复跑最小集

L1 不在 Qwen 上重复全部消融。必须复跑：

- [ ] **M3 主矩阵**：FP16、KIVI default、本方法（A_l 分配 + attention 选 token，不设固定前缀）、`fixed_window` 主对照、`prefix_attention`（前缀发现结论）；其余分配策略与 `key_norm` 旧版 proxy 诊断可不重复；
- [ ] **M4 核心对比**：combined static + recent window vs full dynamic，至少一个长输出任务；
- [ ] **M5 正确性与代表性精度**：dual-pool 与 dense fake-quant 对齐；一个代表性预算下的精度对比；
- [ ] 层间 `A_l` 异质性与预算分布图，用于和 Llama 对比。

可以不重复：

- 全部预算/lambda/top-M/eta 消融（保留在 Llama 上）；
- 全部校准稳定性实验（Qwen 只做主配置 + 一个敏感性点）；
- kernel profiling（M6 以 Qwen2.5-7B 为主即可）。

### 10.4 L1 与 L2 的取舍

| 模式 | 做法 | 优点 | 代价 | 状态 |
| --- | --- | --- | --- | --- |
| **L1：全 Llama 后再移植** | M1–M5 全部在 Llama 完成并冻结，再跑 M5.5，并在 Qwen 复跑最小集 | 算法归因最干净；Qwen 风险后置 | 主矩阵跑两遍，约 +2–3 周 | **已选择** |
| L2：M1–M2 后移植 | M1–M2 在 Llama 证明信号；M2.5 移植；M3–M5 直接在 Qwen 做主实验 | 少跑一遍主矩阵，模型风险早暴露 | 算法 bug 与移植 bug 更容易混在一起 | 仅作降级备选 |

执行约定：

- 默认按 **L1**；只有在时间硬约束、且 M2 的 oracle 信号已经非常稳定时，才与用户确认后切 L2；
- 切 L2 必须记录原因，并把已完成的 Llama 结果保留为交叉验证，不得删除。

### 10.5 对现有阶段的具体修改

| 阶段 | 修改 |
| --- | --- |
| M0.2 | 已并入 M0：`Llama-3.1-8B-Instruct` 是唯一模型；Llama-2-7b（MHA 回归）自 2026-11-26 起暂停；Qwen 移植在 M5.5 执行，M0 不接入 Qwen |
| M1 | 在 Llama-3.1-8B 上实现；exact/proxy 统计同时保留 |
| M2 | 在 Llama-3.1-8B 上完成 fake-quant 与 oracle；oracle 正向是继续 M3 的 Go 条件 |
| M3 | 主矩阵在 Llama-3.1-8B 上完成并冻结；这是 L1 的核心证据 |
| M4 | 在 Llama-3.1-8B 上完成 decode 延迟量化与动态槽位 |
| M5 | 在 Llama-3.1-8B 上完成 logical dual-pool 与分段 attention 正确性 |
| **M5.5（新增）** | Qwen2.5 移植 + 1.5B/7B 冒烟 + Qwen 最小集复跑；Go/No-Go 决定论文主模型 |
| M6 | 若 M5.5 Go：profile 以 Qwen2.5-7B 为主；否则以 Llama-3.1-8B 为主，Qwen 只进附录 |
| M7 | 若 Go：主表 Qwen2.5-7B，泛化表 Llama-3.1-8B（可选 Mistral）；若 No-Go：主表 Llama-3.1-8B，Qwen 列入 future work；消融表需注明模型 |

### 10.6 时间线

M0–M5 与 M5.5 的完整时间安排已并入第 5 节，本节不再单独维护。插入关系只有一条：**M5 验收通过后进入 M5.5；M5.5 不阻塞 M6/M7。**

如果 M5.5 在 3 周内未通过 Go，按 Llama-only 收尾：M0–M5 的 Llama-3.1 结果已冻结，M6/M7 直接以 Llama-3.1 为主模型完成，不再等待 Qwen；Qwen 结果只作为附录/未来工作。

### 10.7 新增验收与测试清单

#### L1 冻结门（M5 结束时）

- [ ] M1–M5 的验收标准全部在 Llama-3.1-8B 上通过；
- [ ] Llama 的 FP16/KIVI baseline、预算文件、校准统计、主矩阵结果已归档；
- [ ] 每条主结果都有 git commit、配置 hash、seed 与运行命令；
- [ ] 冻结后只允许带 changelog 的 bug fix，不允许无记录地调参；
- [ ] 已明确 Qwen 复跑最小集（M5.5.5）。

#### 模型移植正确性

- [ ] 同一随机 K/V 张量，Llama 与 Qwen 的 `triton_quantize_and_pack_along_last_dim` 输出逐元素一致；
- [ ] 9 元组每项 shape/dtype 与 `Tq/p`、`Tq/g` 公式一致；
- [ ] `T <= R`、`T > R`、`T % R == 0` 三种 prefill 切分正确；
- [ ] decode 后 K/V 的 `Tq + Tf == kv_seq_len`；
- [ ] GQA ratio = 4（Llama-3.1）、6（Qwen2.5-1.5B）、7（Qwen2.5-7B）均通过；ratio = 1 的 MHA 路径（原 Llama-2）已暂停；
- [ ] batch=1、无 padding 必过；padded batch 不作为第一版阻塞项。

#### 研究结论一致性

- [ ] Qwen2.5-7B 上 `combined > uniform/random/reverse`，或给出可解释的负结果；
- [ ] 层间 `A_l` 异质性在 Qwen 上仍存在；
- [ ] decode 延迟量化的收益/负结果在 Qwen 上可复现；
- [ ] Llama-3.1 与 Qwen2.5 的结论差异被记录并解释，而不是隐藏；
- [ ] 若 M5.5 Go：主表使用 Qwen2.5-7B，Llama-3.1-8B 只作为泛化/交叉验证，不混表；若 No-Go：Llama-3.1-8B 为主表，Qwen 列入 future work。

### 10.8 提交拆分建议

```text
m0: record Llama-3.1 baseline and environment
m0: add Llama-3.1 entry to model2maxlen
m1: add attention stats and sink score prototype
m2: add fake-quant and layer-wise budget allocation
m3: add sink baseline matrix on Llama
m4: add decode delayed quantization simulation
m5: add logical dual-pool cache and segmented attention
m5.5: add qwen2_kivi model file
m5.5: add Qwen2.5-1.5B smoke tests
m5.5: add Qwen2.5-7B KIVI baseline
m5.5: rerun sink matrix on Qwen2.5
m6: profile Qwen2.5 KIVI and sink path
m7: finalize ablations and paper tables
```

### 10.9 一句话结论

**按 L1 执行：M1–M5 全部在 Llama-3.1-8B 上跑通并冻结，确保算法结论干净；随后用独立的 M5.5 把 Qwen2.5 接进来，只复跑论文主表与核心结论。Qwen 通过验收后成为论文主模型，Llama 作为第二 family；Qwen 不通过则 Llama 保底，不阻塞 M6/M7。**
