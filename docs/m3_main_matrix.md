# M3：主 baseline 矩阵与长上下文精度实验

> 对应路线图：`docs/kv_cache_sink_protection_roadmap.md` 的 M3。
> 状态日期：2026-12-01。**实现与 CPU 验证已完成；GPU 主矩阵待执行**（本机为 macOS，无 CUDA）。

---

## 1. 范围与判读口径

M3 回答研究问题 1：**相同 FP budget 下，sink attention token 保护相对 KIVI default 恢复多少全 FP 收益；相对“层间统一固定窗口”对照的优势多大；并把 prefix、selection、layer allocation 三个来源拆开。**

边界：

- 仍是**静态 prefill 保护**：保护集合在 prefill 时确定，decode 期不换槽位（M4）；
- 全部受保护行使用 M2 的 fake-quant prototype（`kivi_sink/prototype.py`），只测**精度**，不声称显存或速度收益；
- FP16 / KIVI default 的 LongBench 数字继续引用 `baseline_v1`（51.32 / 50.73）；PPL 的 FP16 参考来自 `results/sink/ppl/llama31_fp16.json`；
- `key_norm` 是 proxy 模式诊断，**永不进入对照组**；`random` / `reverse` / `quant_error` / `combined` 层间分配不重跑，正文引用 M2 的 budget-only 全距 **0.0018**；
- MultiAlloc 本阶段**未复现**：其实现绑定自身层比特配置，预算口径与“FP 保护槽位”不可直接换算。表中不混入其数字，正文注明“未复现，口径不同”。

判读以 **PPL 为主、LongBench 为辅、NIAH 作检索锚点**。LongBench 的 F1/ROUGE 会把量化误差离散化，0.5 分量级的差异不能当结论；PPL 的灵敏度约为 LongBench 的 6 倍（M0）。

---

## 2. 主矩阵（`kivi_sink/m3.py:M3_MATRIX`）

| 行 | 层间分配 | token 选择 | force_prefix | 动态槽位 | 总槽位 | 角色 |
| --- | --- | --- | --- | --- | --- | --- |
| `fp16` | — | — | — | — | — | 真实全精度参考（LongBench 51.32） |
| `kivi_default` | — | — | 0 | 0 | 0 | KIVI-2bit 基线（PPL 7.4027） |
| **`method`** | `attention` | `attention` | 2 | 256 | 320 | 主方法 |
| **`fixed_window`** | `uniform` | `fixed_window` `[2,12)` | 0 | 320 | 320 | 主对照（层间统一、不读分数、不共享前缀） |
| `all_prefill` | — | `first`（全 prefill） | 0 | 512/层 | 16384 | 保护族上界；decode token 仍量化 |
| `budget_only_attention` | `attention` | `attention` | 0 | 320 | 320 | 隔离 selection：与 fixed_window 同预算、同无前缀 |
| `prefix_only` | — | 仅前缀 | 2 | 0 | 64 | 拆分固定前缀贡献 |
| `full_random` | `attention` | `random` | 2 | 256 | 320 | 机会基线，**3 seeds 取均值/波动** |
| `uniform_attention` | `uniform` | `attention` | 2 | 256 | 320 | 层间异质性消融（一次） |
| `static_attention` | `attention` | `static`（校准冻结） | 2 | 256 | 320 | 静态 top-k vs 在线选择 |

要点：

- 主方法与主对照都是 **320 槽**（`32×2+256` 与 `32×10`），FP byte budget 相同；
- `fixed_window` 每层保护绝对位置 `[2, 12)`，不读任何 token 分数，也不保护 0、1；
- `budget_only_attention` 与 `fixed_window` 槽位相同、都不含前缀，差值**只来自选哪些 token**；
- `prefix_only` 用 `force_prefix=2, total_budget=0`，直接暴露 BOS / 模板头部的固定收益；
- `static_attention` 用与在线版相同的 attention 分数，但位置由校准 prefill 冻结，隔离“选择时机”；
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

PPL 的 Δ 约定：`improvement_vs_kivi = PPL_kivi − PPL_method`（正值为改善）；`gap_to_fp16 = PPL_method − PPL_fp16`（正值表示劣于 FP16）。LongBench 的 Δ 用任务分数（`method − baseline`，正值为改善）。`scripts/m3_summary.py` 额外输出三个验收差值（PPL，正值表示前者更好）：`method vs KIVI`、`method vs fixed_window`、`budget-only attention vs fixed_window`。

固定前缀贡献：PPL 上由 `prefix_only` 与 `method` 的差直接给出（M2 8×2048 为 0.2950 / 0.3450 = 85.5%）；LongBench 的 `prefix_only` 行走同一评分器与同一 prompt，可与 `method` 行直接比较。若 LongBench 上两者差异小于任务评分噪声（M0 观察到 2bit 的任务分差已接近噪声量级），文档按“不可比/噪声内”处理，不强行解释。

理论开销（`kivi_sink.m3.budget_metadata`，Llama-3.1-8B：`num_kv_heads=8, head_dim=128, fp16`）：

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
| `method` / `fixed_window` / `budget_only` / `full_random` / `uniform` / `static` | 320 | 2560 | 1280（分数选择）/ 0（固定窗口、前缀） |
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
        REG["kivi_sink/m3.py<br/>M3_MATRIX + budget_metadata"]
    end
    subgraph PLAN["离线预算"]
        AL["M1 residual/full A_l"] --> BP["allocation.build_plan<br/>P_l = S_l + D_l"]
        REG --> BP
        BP --> PLANJSON["results/sink/m3/plans/*.json"]
    end
    subgraph RUN["在线 prefill（fake-quant prototype）"]
        PLANJSON --> OPT["LayerOptions<br/>budget = force_prefix + P_l"]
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
| `kivi_sink/m3.py` | 冻结矩阵、seed 规则、FP byte / 索引元数据、CSV/markdown 聚合 |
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

### 6.4 NIAH 子集

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/niah_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --method method --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --lengths 1024,2048,4096,8192 --depths 0,0.25,0.5,0.75,1 \
    --case_seeds 0,1,2 --prefill_chunk 512 --resume \
    --json_out results/sink/m3/niah/method.json \
    > logs/m3_niah_method.log 2>&1 &
```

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

- **在线**（`method`）：每个 prefill 用当前序列的最后 `query_fraction` 个 query 的 attention mass 选 top-S；
- **静态**（`static_attention`）：用同样的 attention 分数，在**校准集第一个 prefill** 上选一次，冻结每层的位置；评测序列复用这些绝对位置，越界位置丢弃，不足槽位按位置顺序回填；
- 两者 `force_prefix`、`total_budget`、层分配完全相同，唯一差异是**选择时机**。

冻结产物在 6.2 中自动写到 `results/sink/m3/plans/static_selection.json`（`samples=1` 时来自第一个校准 prefill；`--static_calibration_samples N` 可合并多次 prefill 的选择并去重）。

---

## 8. 结果汇总（GPU 待执行）

主表由 `scripts/m3_summary.py` 自动生成；以下为占位结构与 M2 的先验参考。**M2 数字只用于标定预期，不是 M3 结论**，M3 复跑后替换。

| 方法 | PPL | ΔPPL vs KIVI | LongBench | ΔLB vs FP16 | NIAH | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16/BF16 | 6.9165（M0） | — | 51.32（`baseline_v1`） | 0 | 待跑 | 参考 |
| KIVI default | 7.4027（M2） | 0 | 50.73（`baseline_v1`） | −0.59 | 待跑 | 参考 |
| **本方法** | 待跑（M2 参考 7.0577） | 待跑（M2 +0.3450） | 待跑 | 待跑 | 待跑 | 主方法 |
| fixed_window | 待跑（M2 参考 7.3477） | 待跑（M2 +0.0550） | 待跑 | 待跑 | 待跑 | 主对照 |
| all_prefill | 待跑（M2 参考 7.0314） | 待跑 | —（不跑） | — | — | 上界 |
| budget-only attention | 待跑（M2 参考 7.0608） | 待跑 | 待跑 | 待跑 | 待跑 | 隔离 selection |
| prefix-only | 待跑（M2 参考 7.1076） | 待跑 | 待跑 | 待跑 | 待跑 | 前缀贡献 |
| full random（3 seeds） | 待跑（M2 参考 7.1069） | 待跑 | 待跑 | 待跑 | 待跑 | 机会基线 |
| uniform + attention | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 | 层间异质性 |
| static top-k | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 | 选择时机 |

M2 的先验结论（8×2048，仅 PPL）：`method` 恢复 `all_prefill` 收益的 92.9%；同预算无前缀时 attention 选 token 比 fixed_window 好 +0.2869；随机多保护 token 相对 prefix-only 只改善 0.0007。

---

## 9. 验收状态

- [x] 主矩阵 runner 实现：`kivi_sink/m3.py` + `scripts/m3_matrix.py`；
- [x] 层间分配与 token 选择两条正交轴；`attention` vs `uniform` 层间消融；
- [x] `fixed_window` 主对照（32 层 × `[2,12)`，320 槽，`force_prefix=0`）；
- [x] `all_prefill`、budget-only、prefix-only、full random、uniform 行，以及 3-seed 聚合；
- [x] 静态 top-k vs 在线选择的实现与冻结产物格式；
- [x] LongBench 受保护路径（prototype + chunked prefill），输出接入原评分器；
- [x] ≤8k NIAH 子集 runner；
- [x] PPL / LongBench / NIAH 合并表与 CSV；
- [x] 理论 FP bytes/token 与 selection index 开销；
- [x] 确定性方法单 seed、`full_random` ≥3 seeds 的规则与 `std=None` 语义；
- [x] 不重跑 `random` / `reverse` / `quant_error` / `combined` 层间分配，引用 M2 的 0.0018；
- [x] `key_norm` 不进入对照组；
- [x] MultiAlloc 标注未复现及口径差异；
- [ ] **GPU 主矩阵执行**：PPL / LongBench / NIAH 数字待 3090 机器填充；
- [ ] 三个差值（method−KIVI、method−fixed_window、budget-only−fixed_window）的最终显著性判读（GPU 后）。

---

## 10. 已知限制

1. **没有显存 / 延迟收益**：prototype 保留完整 FP 副本，cache 不是双池实现；M3 只回答精度。
2. **LongBench 受保护行比上游 KIVI 慢**：prefill 用分块 eager attention 取分数；`prefill_chunk=512` 时 4k 序列在 24GB 上可跑，但端到端耗时明显高于 flash 路径。不要用它比较速度。
3. **LongBench 仍是 4096 截断**，不能与 120k 的 LongBench 结果混表。
4. **静态选择只冻结一次校准 prefill**：位置对长 prompt 的覆盖率有限；回填规则是位置顺序，不是分数。这是机制消融，不是新方法。
5. **NIAH 是单 needle 子集**，不是完整 RULER；只回答“检索信号是否被保护改善”，不覆盖 multi-needle / variable tracking。`context_length` 指 haystack+needle，末尾的问题与 BOS 另计，因此 8192 档的总 prompt 略高于 8k（约 8.2k）。
6. **短于预算的 prompt 会截断保护集合**：LongBench 个别提示可能短于 320 token，prototype 会把预算截到当前 prefill 长度（`fixed_window` 同时截断窗口），不会报错，但该样本实际保护槽位少于计划。表注应说明这一点。
7. **PPL 基线走 prototype 零预算路径**，与真实 fused GEMV 存在 fp16 累加顺序差异；M3 的所有行共享这一路径，行间可比，绝对值与 `ppl_eval.py` 的 7.4027 只差实现噪声。
8. MultiAlloc 未复现；不同预算口径的数字不混表。
