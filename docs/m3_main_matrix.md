# M3：主 baseline 矩阵与长上下文精度实验

> 对应路线图：`docs/kv_cache_sink_protection_roadmap.md` 的 M3。
> 状态日期：2026-12-04。**主方法口径已固定；PPL 全矩阵与主方法 LongBench 已重跑；NIAH 仅主方法 ≤4k 且饱和，8k 与参考行待补**（本机为 macOS，无 CUDA）。

---

## 1. 范围与主方法口径

M3 回答研究问题 1：**相同 FP budget 下，sink attention token 保护相对 KIVI default 恢复多少全 FP 收益；相对“层间统一固定窗口”对照的优势多大；并把 selection、layer allocation 与固定前缀三个来源拆开。**

**主方法口径（2026-12-03 固定）**：

```text
主方法 = A_l 层间异质分配 + 在线 attention 选 token + 不设固定前缀
         320 个 FP 槽位，force_prefix=0
```

- **不设固定前缀**。位置 0、1 不被强制保护；如果当前 prefill 的 attention 分数把它们排进 top-P_l，它们自然会被选中。
- **固定前缀不是设计项，而是一个发现结论**：做层间异质选择时，各层会自然选中 0、1。旧设置 `prefix_attention`（`force_prefix=2` + 256 动态槽）与主方法（`force_prefix=0` + 320 动态槽）总槽位相同，若两者 PPL 等价，就说明强制前缀被选择过程吸收、不是额外收益。冻结产物会记录 `prefix_hits`（多少层选中位置 0/1）作为逐层证据。
- `prefix_only`（只强制保护 0、1）仍保留，用于量化“固定前缀单独能拿多少”。

边界：

- 仍是**静态 prefill 保护**：保护集合在 prefill 时确定，decode 期不换槽位（M4）；
- 全部受保护行使用 M2 的 fake-quant prototype（`kivi_sink/prototype.py`），只测**精度**，不声称显存或速度收益；
- FP16 / KIVI default 的 LongBench 数字继续引用 `baseline_v1`（51.32 / 50.73）；PPL 的 FP16 参考来自 `results/sink/ppl/llama31_fp16.json`；
- `key_norm` 是 proxy 模式诊断，**永不进入对照组**；`random` / `reverse` / `quant_error` / `combined` 层间分配不重跑，正文引用 M2 的层间分配全距 **0.0018**；
- MultiAlloc 本阶段**未复现**：其实现绑定自身层比特配置，预算口径与“FP 保护槽位”不可直接换算。表中不混入其数字，正文注明“未复现，口径不同”。

判读以 **PPL 为主、LongBench 为辅、NIAH 作检索锚点**。LongBench 的 F1/ROUGE 会把量化误差离散化，0.5 分量级的差异不能当结论；PPL 的灵敏度约为 LongBench 的 6 倍（M0）。

---

## 2. 主矩阵（`kivi_sink/bench/m3.py:M3_MATRIX`）

| 行 | 层间分配 | token 选择 | force_prefix | 动态槽位 | 总槽位 | 角色 |
| --- | --- | --- | --- | --- | --- | --- |
| `fp16` | — | — | — | — | — | 真实全精度参考（LongBench 51.32） |
| `kivi_default` | — | — | 0 | 0 | 0 | KIVI-2bit 基线（PPL 7.4027） |
| **`method`** | `attention` | `attention` | **0** | **320** | 320 | **主方法：A_l 分配 + 在线选择，不固定前缀** |
| **`fixed_window`** | `uniform` | `fixed_window` `[2,12)` | 0 | 320 | 320 | 主对照（层间统一、不读分数、无前缀） |
| `all_prefill` | — | `first`（全 prefill） | 0 | 512/层 | 16384 | 保护族上界；decode token 仍量化 |
| `prefix_attention` | `attention` | `attention` | 2 | 256 | 320 | 旧设置 / 前缀观察：64 槽被强制给 0、1 |
| `prefix_only` | — | 仅前缀 | 2 | 0 | 64 | 强制前缀单独的贡献 |
| `full_random` | `attention` | `random` | 0 | 320 | 320 | 机会基线，**3 seeds 取均值/波动** |
| `uniform_attention` | `uniform` | `attention` | 0 | 320 | 320 | 层间异质性消融：只把 A_l 换成均匀 |
| `static_attention` | `attention` | `static`（校准冻结） | 0 | 320 | 320 | 静态 top-k vs 在线选择，只换选择时机 |

要点：

- 主方法与主对照都是 **320 槽且 `force_prefix=0`**（主方法按 A_l 分配；对照每层 10 槽），FP byte budget 相同，差值**只来自选哪些 token**；
- 原先的 `budget_only_attention`（fp=0, 320）现在就是主方法本身，不再单列；原主方法（fp=2, 256）改名为 `prefix_attention`，只用于“强制前缀是否必要”的观察；
- 固定前缀的发现口径：比较 `method` 与 `prefix_attention`（同 320 槽），并用冻结产物的 `prefix_hits` 报告有多少层在无强制前缀时仍选中 0、1；`prefix_only` 只回答“单独强制 0、1 值多少”；
- `fixed_window` 每层保护绝对位置 `[2, 12)`，不读任何 token 分数，也不保护 0、1；
- `full_random` / `uniform_attention` / `static_attention` 都与主方法同预算、同无前缀，唯一变量分别是选择方式、层间分配、选择时机；
- `all_prefill` 只在 PPL 主矩阵中运行。LongBench 的 prompt 长度逐样本变化，固定 `LayerOptions.budget` 无法表示“保护全部 prefill”，因此 LongBench/NIAH 不跑该行，文档明确它只是保护族上界。

---

## 3. 公平性口径与开销口径

固定项：

| 项 | 值 |
| --- | --- |
| 模型 / tokenizer | `LLM-Research/Meta-Llama-3.1-8B-Instruct` |
| KIVI | `k_bits=2, v_bits=2, group_size=32, residual_length=128` |
| PPL | WikiText-2 续写，8 窗口 ×（512 prefill + 2048 decode），16,384 个评分 token |
| LongBench | 8 个英文任务，`max_length=4096`（`baseline_v1` 口径） |
| 生成 | greedy，`num_beams=1`，LongBench 的 per-task `max_gen` 不变 |
| 确定性方法 | attention / uniform / fixed_window / prefix / all_prefill 只跑 1 次，`std=None` |
| 随机方法 | `full_random` 跑 seeds 0/1/2，报均值与样本标准差 |

PPL 的 Δ 约定：`improvement_vs_kivi = PPL_kivi − PPL_method`（正值为改善）；`gap_to_fp16 = PPL_method − PPL_fp16`（正值表示劣于 FP16）。LongBench 的 Δ 用任务分数（`method − baseline`，正值为改善）。`scripts/m3_summary.py` 额外输出三个验收差值（PPL，正值表示前者更好）：`method vs KIVI`、`method vs fixed_window`、`method vs forced-prefix attention`。

固定前缀的判读：

- `method vs prefix_attention`：同 320 槽，若差值在噪声内，说明强制前缀不提供额外收益；
- `prefix_only`：只强制保护 0、1，量化“固定前缀单独值多少”；
- 冻结产物的 `prefix_hits`：无强制前缀时，多少层仍自然选中位置 0/1，是上述结论的逐层证据；
- LongBench 的 `prefix_attention` / `prefix_only` 行走同一评分器与同一 prompt；若差异小于任务评分噪声（M0 观察到 2bit 的任务分差已接近噪声量级），按“不可比/噪声内”处理，不强行解释。

理论开销（`kivi_sink.bench.m3.budget_metadata`，Llama-3.1-8B：`num_kv_heads=8, head_dim=128, fp16`）：

```text
kv_bytes_per_token      = 2 × 8 × 128 × 2 = 4096 B          # K + V，一层一个 token
protected_bytes_total   = Σ_l (force_prefix + P_l) × 4096
fp_bytes_per_token      = protected_bytes_total / prefill_length   # 边际 FP 开销
residual_bytes_total    = 32 × 128 × 4096 = 16 MiB          # 所有行共享
selection_index_bytes   = Σ_l (force_prefix + P_l) × 4      # 仅分数选择行
selection_mask_bytes    = 32 × prefill_length               # 若用布尔 mask
```

| 行 | 保护槽位 | 边际 FP B/token（prefill=512） | 索引 B/行 |
| --- | --- | --- | --- |
| `kivi_default` | 0 | 0 | 0 |
| `prefix_only` | 64 | 512 | 0（隐式前缀） |
| `fixed_window` | 320 | 2560 | 0（隐式窗口） |
| `method` / `prefix_attention` / `full_random` / `uniform_attention` / `static_attention` | 320 | 2560 | 1280（分数选择） |
| `all_prefill` | 16384 | 131072（= FP16 KV 每 token 128 KiB） | 0（隐式连续） |

注意：`all_prefill` 的边际值等于 FP16 KV 成本，但 decode token 仍走量化，因此它**不是** FP16 等价物。

开销分栏：

- **算法收益**：PPL / LongBench / NIAH 三列；
- **额外 FP 存储**：`fp_bytes_per_token`（边际）与 `fp_bytes_total`（含共享 recent window）；
- **在线选择开销**：`selection_index_bytes`（每 batch row 的索引）与可选的 `selection_mask_bytes_prefill`；
- **校准开销**：一次性离线成本，默认复用 `results/sink/calibration/llama31_both_prefix2.json`，不按 token 计入；需要现场校准时由 `--calibration_out` 落盘，耗时由运行日志记录。

---

## 4. 代码链路

```mermaid
flowchart TD
    subgraph CFG["矩阵定义（CPU）"]
        REG["kivi_sink/bench/m3.py<br/>M3_MATRIX + budget_metadata"]
    end
    subgraph PLAN["离线预算"]
        AL["M1 residual/full A_l"] --> BP["allocation.build_plan<br/>P_l = S_l + D_l"]
        REG --> BP
        BP --> PLANJSON["results/sink/m3/plans/*.json"]
    end
    subgraph RUN["在线 prefill（fake-quant prototype）"]
        PLANJSON --> OPT["LayerOptions<br/>budget = force_prefix + P_l<br/>主方法 force_prefix=0"]
        OPT --> SEL["selection.py<br/>attention / fixed_window / random / static"]
        SEL --> CACHE["fake-quant K/V cache<br/>protected tokens FP"]
        CACHE --> ATTN["chunked eager prefill<br/>_prefill_attend"]
    end
    subgraph EVAL["三条评测链路"]
        ATTN --> PPL["scripts/m3_matrix.py<br/>decode-based PPL + seeds"]
        ATTN --> LB["scripts/m3_longbench.py<br/>pred/&lt;run&gt;/ → eval_long_bench.py"]
        ATTN --> NIAH["scripts/niah_eval.py<br/>≤8k single-needle"]
        PPL --> SUM["scripts/m3_summary.py<br/>combined table"]
        LB --> SUM
        NIAH --> SUM
    end
```

关键实现：

| 文件 | 作用 |
| --- | --- |
| `kivi_sink/bench/m3.py` | 冻结矩阵（主方法 fp=0/320；`prefix_attention` 前缀观察行）、seed 规则、FP byte / 索引元数据、CSV/markdown 聚合 |
| `kivi_sink/selection.py` | 新增 `static` 模式：冻结位置、越界丢弃、按位置回填 |
| `kivi_sink/prototype.py` | `prefill_chunk` 分块 eager prefill；`LayerOptions.static_positions` |
| `scripts/m3_matrix.py` | PPL 主矩阵；随机 3 seeds；静态选择冻结 |
| `scripts/m3_longbench.py` | 受保护 LongBench 预测，写入 `pred/<run_name>/` |
| `scripts/niah_eval.py` | 1024/2048/4096/8192 × depth 0–1 × case seeds 的 NIAH |
| `scripts/m3_gpu_runs.sh` | GPU 顺序编排（nohup 脱离终端） |
| `scripts/m3_summary.py` | 合并 PPL / LongBench / NIAH 为一张表 |

`scripts/m3_matrix.py` 复用 `scripts/m2_oracle.py` 的模型加载、语料切窗和 PPL 函数（按路径 import），保证与 M0/M2 的 512+2048 口径逐位一致。受保护行统一走 prototype；参考行 KIVI default 也走 prototype 的零预算路径，使各行的“量化数值 + 测量流程”只差保护集合。

---

## 5. CPU 验证（无需 GPU）

```bash
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v

# 只构建预算方案与 metadata（不加载模型）
python scripts/m3_matrix.py \
    --plans_only \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --num_layers 32 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m3/plans_only

# 生成 NIAH 用例（只需 tokenizer，不加载权重）
python scripts/niah_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --cases_only --lengths 1024,2048 --depths 0,0.5,1 --case_seeds 0 \
    --json_out results/sink/m3/niah/cases.json

# 合并表（输入缺失时渲染 '-'，不会伪造数字）
python scripts/m3_summary.py \
    --ppl_json results/sink/m3/matrix.json \
    --longbench_root pred \
    --niah_dir results/sink/m3/niah \
    --out_md results/sink/m3/summaries/combined.md
```

---

## 6. GPU 命令（RTX 3090 24GB，nohup 保活）

### 6.1 一键顺序编排

```bash
mkdir -p logs
# stage: ppl | longbench | niah | all
nohup bash scripts/m3_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m3_all.log 2>&1 &
tail -f logs/m3_all.log
```

脚本在一个 GPU 上**顺序**执行（每个进程约 20GB，不能并发）：PPL 主矩阵 → LongBench 受保护行 → NIAH。任意阶段失败后可用 `--resume` 语义重跑（PPL 的 `runs/runs.jsonl`、LongBench 的 `pred/<run>/`、NIAH 的 JSON 都支持续跑）。

### 6.2 PPL 主矩阵（单独）

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --freeze_static_out results/sink/m3/plans/static_selection.json \
    --out_dir results/sink/m3 --resume \
    > logs/m3_ppl.log 2>&1 &
```

输出：`results/sink/m3/matrix.json`、`plans/*.json`、`runs/runs.jsonl`、`summaries/ppl_summary.{csv,md}`。`full_random` 自动跑 3 seeds；其余行单 seed。

### 6.3 LongBench 受保护行

每行一个进程，写完 `pred/<run_name>/` 后用 M0 同一评分器打分：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --method method --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --max_length 4096 --prefill_chunk 512 --resume \
    > logs/m3_longbench_method.log 2>&1 &

# 预测完成后评分（run_name 见日志 / pred/ 目录）
python eval_long_bench.py --model Meta-Llama-3.1-8B-Instruct_m3-method_4096_2bits_group32_residual128
```

主对照：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --method fixed_window --max_length 4096 --prefill_chunk 512 --resume \
    > logs/m3_longbench_fixed_window.log 2>&1 &
```

`full_random` 需要 3 个 selection seed：分别用 `--method full_random --seed 0/1/2 --run_suffix m3-full_random-s0/1/2` 运行并各自评分。`static_attention` 需先完成 6.2 的冻结（或显式传 `--static_selection_json`）。

### 6.4 NIAH 子集（24GB 显存）

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/niah_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --method method --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --lengths 1024,2048,4096 --depths 0,0.25,0.5,0.75,1 \
    --case_seeds 0,1,2 --prefill_chunk 512 --generation low_memory --resume \
    --json_out results/sink/m3/niah/method.json \
    > logs/m3_niah_method.log 2>&1 &
```

M3 的 NIAH 范围已收口为 **≤4k、单 needle、仅主方法**：45/45 全对，结论是“未破坏检索”，不是方法排序。8192 档与 fp16/kivi/fixed 参考行按决定不跑；如后续需要，可用同一命令把 `--lengths` 扩到 8192（低显存路径已支持）。

**显存说明**：`--generation low_memory` 是默认值，也是 24GB 单卡跑 8k 的关键。HF `model.generate` 会在 prefill 上计算 `[T, vocab]` logits（8192×128256×fp16 ≈ 2.1GB），叠加 16GB 权重和 fake-quant 的 FP 副本后很容易 OOM。低显存路径改为：

1. 用 `model.model(...)` 跑 prefill，只取最后一个 token 的 hidden state；
2. 只对该 token 应用 `lm_head`（logits ≈ 0.26MB）；
3. 用返回的 cache 逐步贪心 decode，每步同样只算一个 token 的 logits。

脚本还默认设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并在每个 case 后 `empty_cache()`。若仍然 OOM：

- 把 `--lengths` 降到 `1024,2048,4096`（roadmap 允许 ≤8k，4096 档已覆盖主要长度梯度）；
- 8k 档只对 `fp16` / `kivi_default` 参考行跑，受保护行报 ≤4k；
- 确认没有其他进程占卡：`nvidia-smi -i 7`。

FP16 与 KIVI default 的 NIAH 参考行用 `--method fp16` / `--method kivi_default` 各跑一次；`full_random` 用 `--seed 0/1/2` 输出到不同 JSON。

### 6.5 合并主表

```bash
python scripts/m3_summary.py \
    --ppl_json results/sink/m3/matrix.json \
    --longbench_root pred \
    --niah_dir results/sink/m3/niah \
    --out_md results/sink/m3/summaries/combined.md \
    --out_csv results/sink/m3/summaries/combined.csv
```

---

## 7. 静态 top-k vs 在线选择（机制消融）

- **在线**（`method`）：每个 prefill 用当前序列的最后 `query_fraction` 个 query 的 attention mass，在全部 320 个槽位上选 top-P_l；
- **静态**（`static_attention`）：用同样的 attention 分数，在**校准集第一个 prefill** 上选一次，冻结每层的位置；评测序列复用这些绝对位置，越界位置丢弃，不足槽位按位置顺序回填；
- 两者都是 `force_prefix=0`、`total_budget=320`、A_l 层分配相同，唯一差异是**选择时机**。

冻结产物在 6.2 中自动写到 `results/sink/m3/plans/static_selection.json`（`samples=1` 时来自第一个校准 prefill；`--static_calibration_samples N` 可合并多次 prefill 的选择并去重）。由于主方法不再强制前缀，冻结产物会记录 `prefix_hits`：

```text
prefix_hits = {
  "position_0_layers": <选中位置 0 的层数>,
  "position_1_layers": <选中位置 1 的层数>,
  "num_layers": 32
}
```

它直接回答“层间异质选择是否自然把 0、1 选进来”。若 `position_0_layers` / `position_1_layers` 接近 32，且 `method ≈ prefix_attention`，则固定前缀属于发现结论而不是设计组件。

---

## 8. 结果汇总

### 8.1 PPL（2026-12-03 全矩阵重跑）

`method` 以 fp=0/320 重跑（7.0635）；`prefix_attention`（旧 fp=2/256）也重跑为 7.0635；`full_random` / `uniform_attention` / `static_attention` 已按 fp=0/320 重跑。cuda:7，峰值显存 20.33GB。

| 方法 | 口径 | PPL | ΔPPL vs KIVI | 备注 |
| --- | --- | --- | --- | --- |
| FP16 | 16 bit | 6.9165 | — | M0 参考 |
| KIVI default | fp=0, 0 槽 | 7.4027 | 0 | 基线 |
| **method** | fp=0, 320 槽 | **7.0635** | **+0.3392** | 主方法（2026-12-03 重跑） |
| fixed_window | fp=0, 320 槽 | 7.3477 | +0.0550 | 主对照 |
| all_prefill | 全 prefill | 7.0314 | +0.3713 | 上界 |
| prefix_attention | fp=2, 256 槽 | 7.0635 | +0.3392 | 旧设置；与主方法差 **1.8e-5** |
| prefix_only | fp=2, 0 槽 | 7.1076 | +0.2950 | 强制前缀单独贡献 |
| **full_random (3 seeds)** | fp=0, 320 槽 | **7.3881 ± 0.0051** | **+0.0146** | 重跑；seed 0/1/2 = 7.3829/7.3884/7.3930 |
| **uniform_attention** | fp=0, 320 槽 | **7.0626** | **+0.3401** | 重跑；层间异质性消融 |
| **static_attention** | fp=0, 320 槽 | **7.1048** | **+0.2979** | 重跑；静态 top-k |

判读：

- **主方法恢复 `all_prefill` 收益的 91.4%**（0.3392 / 0.3713），恢复 KIVI→FP16 损失的 69.8%。
- **固定前缀被选择过程完全吸收**：冻结产物 `prefix_hits = {position_0_layers: 32, position_1_layers: 32, num_layers: 32}`，即无强制前缀时 **32/32 层都自然选中位置 0 和 1**；`method` 与 `prefix_attention` 同 320 槽，PPL 只差 **1.8e-5**。这从逐层位置和 PPL 两个角度支持“固定前缀是发现结论，不是设计组件”。
- **层间异质性仍无线索**：`uniform_attention` 7.0626 vs `method` 7.0635，uniform 名义上还低 **0.0009**，远在 M2 的 0.0018 噪声带内。A_l 分配本身没有检出收益。
- **选 token 是决定性的**：`method` vs fixed_window **+0.2842**。
- **随机选 token 的无前缀版本大幅退化**：`full_random` 7.3881 ± 0.0051，比旧口径（fp=2/256，7.1029）差很多，甚至比 fixed_window（7.3477）和 prefix_only（7.1076）都差。说明旧随机基线的收益几乎全部来自强制前缀；320 个随机槽本身几乎没有价值。主方法比随机均值好 **+0.3246**，约为 3-seed 波动的 64 倍。
- **静态冻结位置迁移性差**：`static_attention` 7.1048，比在线选择差 **+0.0413**，仅比 prefix_only 好 0.0028、比随机好 0.2833。冻结位置能保留部分 sink，但远不如在线重选。

### 8.2 LongBench（2026-12-03 重跑）

`m3-method` 预测已按新口径重跑（`run_meta.plan`：fp=0，ΣP=320），旧的 fp=2/256 预测被覆盖；`result.json` 已用同一评分器重新生成。`m3-fixed_window` 仍为 fp=0/320。

8 任务口径、`max_length=4096`、评分器与 `baseline_v1` 一致。平均分：

| 方法 | LongBench 平均 | Δ vs KIVI | Δ vs FP16 | 恢复 KIVI→FP16 差距 |
| --- | --- | --- | --- | --- |
| FP16 | 51.32 | — | 0 | — |
| KIVI default | 50.73 | 0 | −0.59 | 0% |
| **method（fp=0, 320）** | **51.12** | **+0.39** | −0.20 | **66.7%** |
| `fixed_window` | 50.84 | +0.11 | −0.48 | 17.9% |

逐任务：

| 任务 | FP16 | KIVI | method | fixed_window |
| --- | --- | --- | --- | --- |
| triviaqa | 89.26 | 90.08 | 90.34 | 89.98 |
| qasper | 41.78 | 41.49 | 42.22 | 41.51 |
| trec | 68.50 | 68.50 | 68.50 | 68.50 |
| samsum | 44.82 | 44.14 | 43.61 | 44.01 |
| lcc | 62.30 | 61.03 | 61.62 | 61.49 |
| repobench-p | 55.03 | 52.50 | 53.94 | 52.33 |
| qmsum | 21.73 | 21.48 | 21.47 | 21.85 |
| multi_news | 27.12 | 26.63 | 27.28 | 27.02 |
| **平均** | **51.32** | **50.73** | **51.12** | **50.84** |

判读：

- 新主方法比 KIVI 高 **+0.39**、比 fixed_window 高 **+0.29**，恢复 KIVI→FP16 差距的 **66.7%**；fixed_window 只恢复 17.9%。LongBench 方向与 PPL 一致。
- 收益集中在 `repobench-p +1.44`、`qasper +0.73`、`multi_news +0.65`、`lcc +0.59`（vs KIVI）；`samsum −0.53` 是明显负项，`qmsum` 基本持平。
- 与旧 fp=2/256 的 LongBench 51.07 相比，新主方法 51.12 只高 0.05，方向与 PPL 的“前缀冗余”一致；但 LongBench 单次评分、无误差棒，0.2–0.3 分级的差异只能作指示性证据。
- `fixed_window` 的收益主要来自 `lcc +0.46`、`multi_news +0.39`、`qmsum +0.37`，但在 `repobench-p −0.17` 上为负。

数据质量：`m3-fixed_window` 的 `lcc/repobench-p/qmsum/samsum` 预测文件曾带重复/损坏尾部，已截断到预期样本数（500/200）并提交清理；`m3-method` 文件干净（500/200）。旧 `result.json` 与重跑预测不一致，已重新评分。

**范围决定（2026-12-04）**：LongBench 不再跑其余机制行（`prefix_attention` / `prefix_only` / `uniform_attention` / `full_random` / `static_attention`）。主表只保留 FP16、KIVI default、`method`、`fixed_window`；层间分配、前缀、随机与静态选择的消融由 PPL 回答，对照组已经足够。`scripts/m3_gpu_runs.sh` 的 LongBench stage 只跑 `method` 与 `fixed_window`。

### 8.3 NIAH（结论：≤4k 单 needle 未破坏检索）

`results/sink/m3/niah/method.json` 已有主方法结果：

| 项 | 值 |
| --- | --- |
| 长度 | 1024 / 2048 / 4096 |
| 深度 | 0 / 0.25 / 0.5 / 0.75 / 1 |
| case seeds | 0 / 1 / 2 |
| 样本数 | 45 |
| 总准确率 | **1.000** |
| 分长度 / 分深度 | 全部 **1.000** |

**M3 结论（2026-12-04 定稿）**：主方法在 ≤4k 单 needle NIAH 上 45/45 全对，**未破坏检索能力**。该子集已经饱和，不能用于方法排序，因此 M3 不再补 8192 与参考行，也不把它当作“优于 KIVI”的证据。

限制必须写清楚：

- 只覆盖 **≤4k、单 needle、固定 “magic number” 提示**；
- 不覆盖 8k–128k、multi-needle、variable tracking 或完整 RULER；
- 结论是“无退化检查通过”，不是“检索收益”。

该 artifact 生成时脚本尚未记录 `generation` 字段；当前脚本已补上，后续若要重跑可核对是否走 low-memory 路径。

---

## 9. 验收状态

- [x] 主矩阵 runner 实现：`kivi_sink/bench/m3.py` + `scripts/m3_matrix.py`；
- [x] 主方法口径固定为 **A_l 分配 + 在线 attention 选择 + `force_prefix=0`（320 槽）**；
- [x] 层间分配与 token 选择两条正交轴；`attention` vs `uniform` 层间消融；
- [x] `fixed_window` 主对照（32 层 × `[2,12)`，320 槽，`force_prefix=0`）；
- [x] `all_prefill`、`prefix_attention`（前缀观察）、prefix-only、full random、uniform 行，以及 3-seed 聚合；
- [x] 静态 top-k vs 在线选择的实现与冻结产物格式（含 `prefix_hits`）；
- [x] LongBench 受保护路径（prototype + chunked prefill），输出接入原评分器；
- [x] ≤8k NIAH 子集 runner；
- [x] PPL / LongBench / NIAH 合并表与 CSV；
- [x] 理论 FP bytes/token 与 selection index 开销；
- [x] 确定性方法单 seed、`full_random` ≥3 seeds 的规则与 `std=None` 语义；
- [x] 不重跑 `random` / `reverse` / `quant_error` / `combined` 层间分配，引用 M2 的 0.0018；
- [x] `key_norm` 不进入对照组；
- [x] MultiAlloc 标注未复现及口径差异；
- [x] PPL 全矩阵（新口径）：method 7.0635，fixed_window 7.3477，full_random 7.3881±0.0051，uniform 7.0626，static 7.1048；
- [x] `prefix_hits`：32/32 层在无强制前缀时选中位置 0/1；method 与 prefix_attention 差 1.8e-5；
- [x] 主方法 LongBench：51.12（+0.39 vs KIVI，+0.29 vs fixed_window，恢复 66.7% 差距）；
- [x] LongBench 其余机制行（prefix_attention / prefix_only / uniform / full_random / static）**按范围决定不跑**；主表只保留 method / fixed_window / 两基线；
- [x] NIAH：主方法 ≤4k 45/45 全对，结论为“未破坏检索”；按决定不补 8k 与参考行；
- [x] 三个差值（method−KIVI、method−fixed_window、method−prefix_attention）：PPL 为 +0.3392 / +0.2842 / +1.8e-5；LongBench 为 method−KIVI +0.39、method−fixed_window +0.29。

---

## 10. 已知限制

1. **没有显存 / 延迟收益**：prototype 保留完整 FP 副本，cache 不是双池实现；M3 只回答精度。
2. **LongBench 受保护行比上游 KIVI 慢**：prefill 用分块 eager attention 取分数；`prefill_chunk=512` 时 4k 序列在 24GB 上可跑，但端到端耗时明显高于 flash 路径。不要用它比较速度。
3. **LongBench 仍是 4096 截断**，不能与 120k 的 LongBench 结果混表。
4. **静态选择只冻结一次校准 prefill**：位置对长 prompt 的覆盖率有限；回填规则是位置顺序，不是分数。这是机制消融，不是新方法。
5. **NIAH 是单 needle 子集**，不是完整 RULER；只回答“检索信号是否被保护改善”，不覆盖 multi-needle / variable tracking。`context_length` 指 haystack+needle，末尾的问题与 BOS 另计，因此 8192 档的总 prompt 略高于 8k（约 8.2k）。
6. **NIAH 范围限定在 ≤4k 单 needle**：M3 只声明“未破坏检索”，不覆盖 8k、multi-needle 或完整 RULER。`--generation low_memory` 已支持 8k，若后续要扩展，按 6.4 的命令加大 `--lengths`。
7. **短于预算的 prompt 会截断保护集合**：LongBench 个别提示可能短于 320 token，prototype 会把预算截到当前 prefill 长度（`fixed_window` 同时截断窗口），不会报错，但该样本实际保护槽位少于计划。表注应说明这一点。
8. **PPL 基线走 prototype 零预算路径**，与真实 fused GEMV 存在 fp16 累加顺序差异；M3 的所有行共享这一路径，行间可比，绝对值与 `ppl_eval.py` 的 7.4027 只差实现噪声。
9. MultiAlloc 未复现；不同预算口径的数字不混表。
