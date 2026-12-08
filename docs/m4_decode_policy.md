# M4：Decode 延迟量化与动态槽位（实现说明）

> **状态（2026-12-08）：已收口，可解释负结果。** 本文件保留为机制与实验归档，不再作为项目主线。
> 三个口径（PPL / GSM8K / `multi_news`）与观察窗 16/32/64 扫描均未观察到收益；后续工作改为固定 FP 预算下的 `B_l = fp + P_l + R` 切分，见 `docs/project_pivot.md` 与 roadmap 的 **M4.5**。

对应路线文档：`docs/kv_cache_sink_protection_roadmap.md` 的 M4 阶段。
本文件记录实现边界、状态机语义、M4 矩阵、验证命令与待跑 GPU 清单。

## 1. 目标与边界

M4 回答研究问题 2：**新生成 token 是否需要观察期与动态 keep/quantize 决策**。

- M3 只做静态 prefill 保护：主方法把 `force_prefix + P_l` 个槽位在 prefill 时一次性选好，decode 完全沿用 KIVI 默认调度。
- M4 是增量能力：**默认关闭**（`LayerOptions.decode_policy=None`）。关闭时 `kivi_sink/prototype.py` 的 decode 路径与 M3 完全一致，不创建观察窗、不创建动态槽、不改变任何数值。`tests/test_m4_prototype.py::test_zero_capacity_matches_policy_off` 对逐 token 输出做了逐位回归。
- M4 不修改 KIVI 的 9 元组 cache 契约。观察窗与动态槽状态挂在 attention module 上（prototype-local），由每次 prefill 重置；`kv_seq_len` 仍是 `past_key_values[0][-1]`。
- 仍是 fake-quant 仿真：只用于精度与机制验证，不构成显存/延迟收益声明。

## 2. 预算语义与公平性

设计文档定义 `P_l = S_l + D_l`，`force_prefix` 在 `P_l` 之外。M4 两种族严格同预算：

| 模式 | prefill 静态槽 | decode 动态槽 | 合计 |
| --- | --- | --- | --- |
| `combined_static`（M3 主方法） | `force_prefix + P_l` | 0 | `force_prefix + P_l` |
| `dynamic_*` | `force_prefix + S_l` | `D_l` | `force_prefix + S_l + D_l` |

`kivi_sink/bench/m4.py:mode_metadata` 输出 `prefill_slots / dynamic_slots / total_slots / fair_budget_slots`，测试与 `--plans_only` 都会校验 `total_slots` 在两种族间相等。`D_l` 来自 `allocation.py:split_slots`（默认 `eta=0.1`）。

## 3. 状态机

每个 layer、每个 batch row 维护：

1. **观察窗**：容量 `obs_window`（默认 `residual_length`），内部实际分配 `obs_window + 1` 个槽，保证即将滑出的 token 仍能接收当前 query 的 attention 后再决策。
2. **动态 FP 槽**：容量 `D_l`，保存被 keep token 的 FP K/V、绝对位置、决策时分数和有效 mask。
3. **一次性决策历史**：`decided` 记录已决策位置；`admitted` 记录曾经进入动态槽的位置。量化/被替换的 token 不会重新获得 FP。

每步顺序（`fake_quant_attention_forward` 的 decode 分支）：

```text
append 新 token 的 FP K/V 到观察窗
  -> 读 cache（静态保护覆盖 + 动态槽覆盖 + KIVI recent FP window）
  -> attention；若 score_mode=attention，累积最后一层 query 的 attention mass
  -> finalize：滑出观察窗的 token 做一次 keep/quantize 决策
  -> KIVI 默认 K 分块量化 / V 滑出 1 token
```

- `obs_window=residual_length` 时，决策步与 V 的自然滑出步对齐。
- `obs_window=0` 是“生成当步立即决策”的消融（`dynamic_immediate`），仍会看到自身 query。
- 动态槽覆盖只作用于已经存在的 cache 索引；尚未量化的位置由 KIVI recent FP window 覆盖，后续量化后自动生效。
- 决策时断言 `position < observed_len`，从构造上排除 causal mask 泄漏；位置必须逐行严格递增 1。

### 单向规则

- 新 token 先 FP；
- 决策 `keep` 写入动态槽；
- 决策 `quantize` 或后续被替换的 token 只保留低比特版本；
- `decided` / `admitted` 两个集合在 `validate()` 中断言重复决策、重新保护、越界、未来位置。

## 4. 两种第一版策略

### threshold-only

```text
keep  iff  score >= threshold  且存在空闲动态槽
else  quantize
```

槽满时不再替换。`dynamic_threshold` 使用该策略。`threshold` 是绝对阈值；attention 分数随序列长度变化，通常需要按任务/长度扫描，默认 `0.0`（任何正 attention 都保留）。

### score-rank replacement

```text
有空槽: keep
槽满:   若 candidate_score > min(dynamic_scores): keep 并替换最小分
        否则 quantize
```

`dynamic_score_rank` 与 `dynamic_key_norm` 使用该策略。分数并列时不替换（严格大于），保证确定性。

### 分数来源

- `attention`：观察窗内每步累积 `probabilities[:, :, -1, :]` 在 token 位置的 head 平均；可选指数衰减 `score_decay`。
- `key_norm`：token 当前 FP K 行的 RoPE 不变范数，head 平均。它是 flash-compatible proxy，只作诊断，**不作为对照组**。

### 可选低频重排

`decode_reorder_every=N` 每 N 个 decode step 按分数降序压缩动态槽布局。只改变槽位排列，不改变成员、不改变数值。默认关闭，不阻塞 M4。

## 5. 模块与注入点

| 文件 | 作用 |
| --- | --- |
| `kivi_sink/decode_policy.py` | 策略配置、分数 gather/累积、threshold/rank 决策、重排顺序 |
| `kivi_sink/dynamic_slots.py` | 观察窗 ring buffer、动态槽状态机、单向/预算/因果断言、read 覆盖 |
| `kivi_sink/metrics.py` | `DecodeMetrics` 计数器、`decode_overhead_bytes`、跨 prefill 累积读取 |
| `kivi_sink/prototype.py` | decode 分支接入；关闭时零开销、零数值变化 |
| `kivi_sink/bench/m4.py` | M4 模式注册表、`S/D` 公平预算、`LayerOptions` 构造、metadata |
| `scripts/m4_simulate.py` | CPU 状态迁移仿真与不变量检查 |
| `scripts/m4_matrix.py` | PPL 矩阵（512 prefill + 2048 decode，8 windows） |
| `benchmarks/gsm8k.py` | GSM8K 长输出准确率与运行指标 |
| `scripts/m4_longbench.py` | LongBench 长输出任务预测入口 |
| `scripts/m4_gpu_runs.sh` | 单卡顺序 GPU 编排，`nohup` 保持 ssh 断开后继续 |

## 6. M4 矩阵

`kivi_sink.bench.m4.M4_MODES`：

| mode | prefill | decode policy | score | 说明 |
| --- | --- | --- | --- | --- |
| `kivi_default` | 无 | 无 | - | 上游 KIVI 参考 |
| `combined_static` | `force_prefix + P_l` | 无 | - | M3 主方法；动态行的直接基线 |
| `dynamic_immediate` | `force_prefix + S_l` | score_rank | attention | `obs_window=0`，观察窗消融 |
| `dynamic_threshold` | `force_prefix + S_l` | threshold | attention | 第一版阈值策略 |
| `dynamic_score_rank` | `force_prefix + S_l` | score_rank | attention | M4 主方法 |
| `dynamic_key_norm` | `force_prefix + S_l` | score_rank | key_norm | proxy 诊断 |

## 7. 指标

`kivi_sink.metrics.DecodeMetrics` 记录：

- `steps`、`decisions`、`kept`、`quantized`、`evicted`、`admitted_to_free_slot`；
- `threshold_rejects` / `rank_rejects`；
- `score_updates`、`reorders`、`observations`；
- `peak_used_slots`、`peak_observation_tokens`；
- `policy_seconds` 与派生 `ms_per_step`。

`decode_overhead_bytes` 单独报告 M4-only 张量（观察窗 + 动态槽 + 位置/分数/mask 记账），**不包含**所有方法都要付的 KIVI recent FP window。注意这是仿真开销，不是部署显存收益。

## 8. 验证命令

### CPU（无需 GPU / 模型权重）

```bash
python -m compileall kivi_sink scripts benchmarks tests
python -m unittest discover -s tests -v

# 状态迁移仿真：计数 keep/quantize/evict，检查越界、重复保护、单向、causal
python scripts/m4_simulate.py \
    --steps 256 --slots 4 --obs_window 32 --policy score_rank \
    --json_out results/sink/m4/sim_rank.json

# 只构建 plan 与每个 mode 的 S/D、metadata（不加载模型）
python scripts/m4_matrix.py \
    --plans_only --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --num_layers 32 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4/plans_only

# 长输出 benchmark 的 build_only 检查
python benchmarks/gsm8k.py --build_only \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4
python scripts/m4_longbench.py --build_only \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4
```

### GPU（单卡 24GB，`nohup` 保持 ssh 断开后继续）

```bash
mkdir -p logs
nohup bash scripts/m4_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m4_all.log 2>&1 &
tail -f logs/m4_all.log
```

分阶段：

```bash
# PPL：kivi_default / combined_static / dynamic_* 同口径
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --modes kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank,dynamic_key_norm \
    --decode_obs_window 32 \
    --out_dir results/sink/m4 --resume > logs/m4_ppl.log 2>&1 &

# GSM8K 长输出（先小规模，再放全量）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python benchmarks/gsm8k.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --modes kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank \
    --limit 200 --max_new_tokens 256 --prefill_chunk 512 \
    --stop_at_question --decode_obs_window 32 \
    --out_dir results/sink/m4 --resume > logs/m4_gsm8k.log 2>&1 &

# LongBench 长输出任务
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --modes combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank \
    --tasks samsum,multi_news,qmsum,lcc,repobench-p \
    --max_samples 50 --max_length 4096 --prefill_chunk 512 \
    --decode_obs_window 32 \
    --out_dir results/sink/m4 --resume > logs/m4_longbench.log 2>&1 &
```

`--decode_obs_window` 只覆盖使用默认窗口的 dynamic 模式（threshold / score_rank / key_norm）；`dynamic_immediate` 始终保持 0。**16/32/64 窗口扫描、阈值扫描、500 条 GSM8K 与 multi_news 长输出命令**见 roadmap M4 的“补充实验命令”；当前 128 窗口在 GSM8K 上基本不触发。

LongBench 仍由 M0 评分器打分；每个 mode 的 run 名形如
`Meta-Llama-3.1-8B-Instruct_m4-dynamic_score_rank_4096_2bits_group32_residual128`：

```bash
python eval_long_bench.py --model <run_name>
```

### GSM8K 停止条件（2026-12-04 修复）

5-shot `Question:/Answer:` 前缀是一个连续问答流。模型答完目标题后不会 EOS，而是继续生成下一道 `Question:`；旧版 runner 直接取整段文本最后一个数字，导致 `kivi_default` 只有 2/200（约 1%），所有模式一起失效。这不是量化或 M4 策略问题。

修复：

- `benchmarks/gsm8k.py` 默认启用 `--stop_at_question`：token 后缀命中 `\nQuestion:` / `\n\nQuestion:` 时停止；
- 解码后再 `truncate_at_next_question()` 截断一次，作为 token 边界的安全网；
- stop 开关写入 run meta 与 `gsm8k.json` 的 contract；旧结果（无该字段）不能与新结果 resume 混用。

修复后重跑（建议新目录，避免旧 jsonl 被 resume 逻辑复用）：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python benchmarks/gsm8k.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --modes kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank \
    --limit 200 --max_new_tokens 256 --stop_at_question \
    --out_dir results/sink/m4_v2 --resume \
    > logs/m4_gsm8k_v2.log 2>&1 &
```

**旧的 `results/sink/m4/gsm8k/*.jsonl` 与 `gsm8k.json` 全部作废**，不要引用其 0–1% 数字。

### GPU 结果（2026-12-04/05）

**GSM8K 5-shot，200 条，`--stop_at_question`**：

| mode | accuracy | correct | mean new tokens | seconds | ms/step | kept | quantized | evicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `kivi_default` | 70.5% | 141/200 | 86.9 | 1477 | — | — | — | — |
| `combined_static` | 76.0% | 152/200 | 83.7 | 1554 | — | 0 | 0 | 0 |
| `dynamic_immediate` | 76.5% | 153/200 | 83.7 | 2776 | 3.17 | 31,094 | 519,626 | 24,494 |
| `dynamic_threshold` | 77.0% | 154/200 | 83.2 | 2034 | 1.81 | 791 | 21,673 | 0 |
| `dynamic_score_rank` | 77.0% | 154/200 | 83.3 | 2094 | 1.87 | 2,741 | 19,947 | 1,950 |

配对 McNemar（同一 200 条、逐样本）：

- `kivi_default` vs `combined_static`：onlyA=10，onlyB=21，**p=0.071**。预填充保护 +5.5 分，方向正向，但 200 条下未到 0.05 显著；需要 500–1000 条才能定论。
- `combined_static` vs `dynamic_immediate`：4 vs 5，p=1.000；
- `combined_static` vs `dynamic_threshold` / `dynamic_score_rank`：2 vs 4，p=0.688；
- `dynamic_threshold` vs `dynamic_score_rank`：correctness 完全相同（0/0）。

**LongBench 长输出子集（每任务 50 条；samsum / multi_news / qmsum / lcc / repobench-p）**：

| 任务 | FP16 | KIVI | static | immediate | score_rank | threshold |
| --- | --- | --- | --- | --- | --- | --- |
| samsum | 46.67 | 45.67 | 44.98 | 46.15 | 45.52 | 45.52 |
| multi_news | 25.99 | 25.66 | 26.50 | 25.88 | 25.90 | 25.99 |
| qmsum | 21.32 | 21.08 | 20.53 | 20.58 | 20.65 | 20.64 |
| lcc | 63.10 | 60.60 | 66.76 | 66.76 | 66.76 | 66.76 |
| repobench-p | 48.62 | 45.34 | 46.34 | 47.60 | 47.74 | 47.74 |
| **平均** | **41.14** | **39.67** | **41.02** | **41.39** | **41.31** | **41.33** |

判读：

- **预填充保护有效**：`combined_static` 在 GSM8K +5.5 分（p=0.071）、LongBench 子集 +1.35 分（主要来自 repobench/lcc/samsum）。方向与 M3 一致。
- **延迟量化没有显著收益**：dynamic 相对 static 在 GSM8K 只高 0.5–1.0 分，配对检验 p=0.69–1.0；LongBench 平均只高 0.29–0.37 分，单任务波动内。
- **观察窗在大多数样本上没有触发**：GSM8K 平均只生成约 84 个 token，小于 `obs_window=128`，只有少数长回答会触发决策；`dynamic_threshold` / `dynamic_score_rank` 的 `quantized` 只有约 2 万（32 层合计），而 `dynamic_immediate`（obs_window=0）是 51.9 万。LongBench 5 个任务里只有 `multi_news` 稳定超过 128 token，而它上面 dynamic 反而略低于 static（25.88–25.99 vs 26.50）；lcc/repobench 只生成 20–25 个词，动态策略几乎完全不参与。
- **因此当前结果不能证明“delayed quantization 必要”**。`dynamic_immediate` 是“每个 token 只看自己一步”的极端消融，它也没有优于 static，且耗时约为 static 的 1.8 倍；要检验真正的观察窗，需要把 `obs_window` 调到 16/32/64 或选稳定 >128 token 的任务，而不是沿用 128。
- 当前 GSM8K/LongBench 的 `combined_static` 计划是 **M4 分支的旧 M3 设置（fp=2, total 256）**，不是 2026-12-03 后的 `fp=0, 320` 主方法；M4 内部公平性成立，但跨 M3 主表比较前需要重跑对齐。

### GPU 结果（2026-12-07 第二批：PPL 矩阵 + 观察窗扫描）

对应产物：

- `results/sink/m4/matrix.json`：PPL 矩阵，旧口径（`force_prefix=2, total_budget=256`）；
- `results/sink/m4_v2/ppl_align320/`：PPL 矩阵，对齐 M3 新主方法（`force_prefix=0, total_budget=320`），`obs_window=32`；
- `results/sink/m4_v2/gsm8k_obs{16,32,64}/`：GSM8K 观察窗扫描（`fp=0, B=320`，各 200 条）；
- `results/sink/m4_v2/lb_obs{16,32,64}/`：LongBench `multi_news` 观察窗扫描（`fp=0, B=320`，各 200 条，**预测已出，评分待补**）。

#### PPL 矩阵（8 窗口 × 512 prefill + 2048 decode，FP16 参考 6.9165）

| mode | PPL (fp=2, B=256) | PPL (fp=0, B=320) | Δ vs static（320 口径） | gap FP16 | kept / quantized / evicted | ms/step |
| --- | --- | --- | --- | --- | --- | --- |
| `kivi_default` | 7.4027 | 7.4027 | −0.3392 | 0.4863 | — | — |
| `combined_static` | 7.0635 | 7.0635 | 0.0000 | 0.1470 | 0 / 0 / 0 | — |
| `dynamic_immediate` | 7.0582 | 7.0563 | +0.0072 | 0.1399 | 2,160 / 521,872 / 1,904 | 11.21 |
| `dynamic_threshold` | 7.0606 | 7.0596 | +0.0040 | 0.1431 | 256 / 515,584 / 0 | 10.85 |
| `dynamic_score_rank` | 7.0526 | 7.0614 | +0.0021 | 0.1450 | 2,150 / 513,690 / 1,894 | 11.21 |
| `dynamic_key_norm` | 7.0575 | 7.0607 | +0.0028 | 0.1443 | 2,931 / 512,909 / 2,675 | 10.85 |

判读：

- **prefill 保护在 PPL 上稳定有效**：7.4027 → 7.0635（Δ = −0.3392），与 FP16 的差距从 0.4863 缩到 0.1470。
- **decode 延迟量化对 PPL 没有贡献**：dynamic 相对 static 的差在 −0.002 ~ +0.007 PPL（< 0.1%），而且两种口径下排序会互换（256 口径最好的是 `dynamic_score_rank` 7.0526，320 口径最好的是 `dynamic_immediate` 7.0563），说明这 0.005 量级的差异在噪声内。
- **两种预算口径的 static 行几乎相同**（7.06349 vs 7.06350），说明"与 M3 主方法对齐"没有改变 prefill 保护的结论，M4 与 M3 的表可以横向读。
- **代价**：dynamic 相对 static 多 10.4–11.3 ms/step（纯 Python 状态机仿真开销），PPL 矩阵单模式总耗时约为 static 的 2.3 倍。

#### GSM8K 观察窗扫描（`fp=0, B=320`，各 200 条，`--stop_at_question`）

| run | mode | accuracy | correct | mean tokens | ms/step | kept | quantized | evicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| obs=16 | `combined_static` | 76.5% | 153/200 | 84.5 | — | 0 | 0 | 0 |
| obs=16 | `dynamic_threshold` | 77.0% | 154/200 | 84.2 | 2.69 | 6,400 | 445,408 | 0 |
| obs=16 | `dynamic_score_rank` | 76.0% | 152/200 | 84.0 | 2.92 | 32,016 | 418,192 | 25,616 |
| obs=32 | `combined_static` | 76.5% | 153/200 | 84.5 | — | 0 | 0 | 0 |
| obs=32 | `dynamic_threshold` | 76.0% | 152/200 | 84.4 | 2.41 | 6,176 | 345,376 | 0 |
| obs=32 | `dynamic_score_rank` | 77.5% | 155/200 | 84.5 | 2.59 | 27,692 | 324,340 | 21,516 |
| obs=64 | `combined_static` | 76.5% | 153/200 | 84.5 | — | 0 | 0 | 0 |
| obs=64 | `dynamic_threshold` | 76.0% | 152/200 | 84.5 | 2.04 | 4,224 | 174,080 | 0 |
| obs=64 | `dynamic_score_rank` | 76.5% | 153/200 | 84.1 | 2.14 | 16,967 | 158,809 | 12,743 |

配对 McNemar（精确检验，同 200 条逐样本）：

| 对比 | onlyA | onlyB | p |
| --- | --- | --- | --- |
| obs=16 static vs threshold | 1 | 2 | 1.000 |
| obs=16 static vs score_rank | 1 | 0 | 1.000 |
| obs=16 threshold vs score_rank | 3 | 1 | 0.625 |
| obs=32 static vs threshold | 1 | 0 | 1.000 |
| obs=32 static vs score_rank | 0 | 2 | 0.500 |
| obs=32 threshold vs score_rank | 0 | 3 | 0.250 |
| obs=64 static vs threshold | 1 | 0 | 1.000 |
| obs=64 static vs score_rank | 0 | 0 | 1.000 |
| obs=64 threshold vs score_rank | 0 | 1 | 1.000 |
| 三个窗口之间（同 mode 互比） | 0–4 | 0–5 | 0.250–1.000 |

与 `kivi_default`（同 200 条，70.5%）的配对检验：obs=16/32/64 的 static 与 dynamic 全部为 +5.5 ~ +7.0 分，p = 0.024 ~ 0.080（`dynamic_score_rank`@obs=32 为 p=0.024，`dynamic_threshold`@obs=16 为 p=0.029）。

判读：

- **static 行在三个窗口下逐样本完全一致**（都是 153/200）——它是 prefill-only 行，与观察窗无关，同时说明同一配置的推理是确定性的（跨目录对比可复现）。
- **窗口大小对精度无显著影响**：dynamic 行在 16/32/64 之间只差 1–2 题（76.0% ~ 77.5%），所有配对 p ≥ 0.25。
- **收益全部来自 prefill 保护**：相对 KIVI default 所有保护模式都是 +5.5 分以上且 p < 0.1；dynamic 相对 static 的额外收益在 0 ~ +1.0 分之间且不显著。
- **窗口越小 → 决策越多 → 代价越高，精度不涨**：kept/quantized 从 obs=16 的 32,016/418,192 降到 obs=64 的 16,967/158,809，ms/step 从 2.92 降到 2.14，精度反而没有单调改善。
- **观察窗必要性仍未被证明**。GSM8K 平均输出 84 token，即使 `obs=16` 仍有相当比例样本在第一次决策前就结束；剩下能稳定超过 128 token 的任务只有 `multi_news`。
- **动态槽容量是硬约束**：`eta=0.1`、`P_l ≈ 8–13` → `D_l = 1`。obs=16 时 `dynamic_threshold` 的 kept 恒为 6,400 = 200 样本 × 32 层 × 1 槽，槽满后只能拒绝（`threshold_rejects` 445,408），无法替换；`dynamic_score_rank` 可替换（kept 32,016、evicted 25,616）。若要真正利用动态槽，需要调大 `eta` 或把 `P_l` 分给更多层。

#### LongBench `multi_news` 观察窗扫描（`fp=0, B=320`，各 200 条）

三组预测已生成，manifest 在 `results/sink/m4_v2/lb_obs{16,32,64}/longbench.json`（`combined_static` / `dynamic_threshold` / `dynamic_score_rank`，`max_length=4096`，仅 `multi_news`）。**评分待补**：预测文件在跑实验的 GPU 机器的 `pred/` 下，本机 `pred/` 尚未同步，评分命令见 §8。

decode 侧计数（32 层合计，从 manifest 的 `decode_metrics` 聚合）：

| obs | mode | decisions | kept | quantized | evicted | ms/step | observation bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | `dynamic_threshold` | 2,695,552 | 6,400 | 2,689,152 | 0 | 89.96 | 2,228,224 |
| 16 | `dynamic_score_rank` | 2,696,704 | 33,409 | 2,663,295 | 27,009 | 104.62 | 2,228,224 |
| 32 | `dynamic_threshold` | 2,599,744 | 6,400 | 2,593,344 | 0 | 93.56 | 4,325,376 |
| 32 | `dynamic_score_rank` | 2,590,752 | 30,997 | 2,559,755 | 24,597 | 98.89 | 4,325,376 |
| 64 | `dynamic_threshold` | 2,383,328 | 6,400 | 2,376,928 | 0 | 93.20 | 8,519,680 |
| 64 | `dynamic_score_rank` | 2,364,800 | 29,309 | 2,335,491 | 22,909 | 101.67 | 8,519,680 |

判读：

- `threshold` 的 kept 恒为 6,400 = 200 × 32 × 1，与 GSM8K 一致——**`D_l=1` 的容量下 threshold 策略只会占满一次，之后永远拒绝**；`score_rank` 允许替换（kept ≈ 6,400 + evicted）。
- 仿真开销在 `multi_news` 上是 GSM8K 的 30–50 倍（90–105 ms/step vs 2–3 ms/step），因为 `multi_news` 的 decode 长度在千级，状态机每步都要跑 32 层。
- **观察窗的字节开销随窗口线性增长**：observation bytes 2.23 MB（obs=16）→ 4.33 MB（32）→ 8.52 MB（64），已经是 320 槽 FP 预算（1.31 MB）的 1.7–6.5 倍。M5 实现真 cache 时必须单独核算这部分，否则 M4 的"省显存"叙事会被它抵消。

#### 第二批之后的待补项

- `multi_news` 的 LongBench 评分（pred/ 同步后执行 §8 的 `eval_long_bench.py`）；
- 阈值扫描（`results/sink/m4_v2/gsm8k_thr*`）与 500 条 GSM8K 复跑（命令见 roadmap M4 补充实验）；
- `dynamic_key_norm` 与 exact attention 的排序相关性（proxy 诊断）。

## 9. 验收状态

- [x] decode 每步额外计算与内存可测量（`DecodeMetrics` / `decode_overhead_bytes` / `ms_per_step`）；
- [x] 状态迁移满足预算约束与单向转换规则（`dynamic_slots.validate()` + CPU 单测 + 仿真）；
- [x] `combined_static` 与 full dynamic 同预算、可直接对比（`kivi_sink.bench.m4` + `scripts/m4_matrix.py`）；
- [x] 观察窗消融 `dynamic_immediate` 已实现；
- [x] GSM8K v2（`--stop_at_question`）与 LongBench 子集 GPU 数字已出：static 在 GSM8K +5.5 分（p=0.071）；dynamic 相对 static 无显著收益（p=0.69–1.0）；
- [x] PPL 矩阵已跑（`results/sink/m4/matrix.json` 与 `results/sink/m4_v2/ppl_align320/matrix.json`）：prefill 保护把 PPL 从 7.4027 降到 7.0635，dynamic 相对 static 差 ≤0.007 PPL；
- [x] `obs_window=16/32/64` 扫描已跑（GSM8K，`fp=0, B=320`）：三个窗口之间 precision 差异 ≤2 题，配对 p ≥ 0.25；**观察窗必要性仍未被证明**（这次是"窗口大小无关"，不再是"窗口没触发"）；
- [x] 与 M3 新主方法（fp=0, 320）对齐的 GSM8K / PPL 已跑完；两种口径下 static 的 PPL 一致（7.06349 vs 7.06350）；
- [ ] LongBench `multi_news` 观察窗扫描的**评分**待补（预测已生成，pred/ 尚未同步到本机）；
- [ ] `dynamic_key_norm` 与 exact attention 的排序相关性（proxy 诊断，待跑）；
- [ ] 阈值扫描与 GSM8K 500 条复跑（命令见 roadmap M4 补充实验）；
- [ ] `D_l = 1` 的动态槽容量是否需要调大（`eta` 或预算再分配），否则 threshold 策略只会占满一次。

## 10. 已知限制

- 仍是 fake-quant 仿真：cache 中是 dequant 后的完整张量，M4 的状态机开销是 Python/torch 模拟开销。
- 观察窗实现是逐层 Python 状态机；真实 kernel 需要把 slot 管理与 attention 融合，`ms_per_step` 只用于相对开销。
- batch 要求各 row 等长（生成与 PPL 都满足）；不等长 padding 需要额外的 per-row ring。
- 不兼容 beam search 的 `_reorder_cache`（与现有 prototype 相同限制）。
- `threshold` 是绝对分数，跨长度/模型需要重扫；`score_rank` 不受分数尺度影响。
- `key_norm` 只作 proxy 诊断，不进入对照组。
- **MBPP/HumanEval 未接入**：pass@1 需要执行模型生成的代码，超出本阶段 fake-quant 仿真的安全边界。M4 的长输出验证使用 GSM8K 与 LongBench 长输出子集；代码任务留到有沙箱执行器时再接。
- **观察窗默认 128 对当前任务太长**：GSM8K 平均输出 ~84 token，LongBench 子集 4/5 任务更短；多数样本在窗口滑出前就结束，dynamic 行实际只得到更少的 prefill 槽。后续实验应显式扫描 `obs_window=16/32/64`，并记录每任务的输出长度分布。
- **窗口扫描后结论更弱而非更强**：`obs_window=16/32/64` 在 GSM8K 上差异 ≤2 题（p ≥ 0.25），说明即使让观察窗频繁触发，延迟量化也没有带来可测收益。当前 M4 只能主张"prefill 保护有效"，不能主张"decode 延迟量化有效"。
- **动态槽容量 `D_l=1` 是当前实现的硬上限**：`eta=0.1` 下 `P_l≈8–13` 只切出 1 个动态槽，`threshold` 策略因此退化为"只保第一个 token"，`score_rank` 退化为"保一个 + 不断替换"。若要评估动态槽本身，需要先改预算切分（如 `eta=0.3`）再重跑。
- **观察窗的仿真字节开销不可忽略**：`observation_bytes_total` 在 obs=16/32/64 下分别是 2.23/4.33/8.52 MB，是 320 槽 FP 预算（1.31 MB）的 1.7–6.5 倍；M5 落真 cache 时需要把它和"省下来的量化槽"放在同一个账本里。
- **M4 结果基于旧 M3 计划**：`combined_static` 是 fp=2 / total 256，不是当前 M3 主方法 fp=0 / 320；跨阶段表格不能直接混读。
