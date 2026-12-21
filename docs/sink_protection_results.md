# Sink 保护结果汇总（按路线阶段）

> 本文只汇总**能支撑主叙事的可对照数据**，按 `docs/kv_cache_sink_protection_roadmap.md` 的阶段组织（M0 基线 / M1 校准与 proxy / M2 fake-quant 保护）。
> 原始产物在 `results/sink/` 下；每个数字都标注了它来自哪个文件与哪一档口径。
> 数据日期：2026-12-01（含 8×2048 `all_prefill` / `fixed_window` / `random` 补充实验）。

## 0. 口径与数据来源

| 项 | 值 |
| --- | --- |
| 模型 | `LLM-Research/Meta-Llama-3.1-8B-Instruct`（32 层，8 KV heads，head_dim 128） |
| 量化 | KIVI 2-bit（K per-channel / V per-token），`group_size=32`，`residual_length=128` |
| 启动命令 | `python scripts/m2_oracle.py`（见 roadmap M2） |
| PPL 口径 | decode-based WikiText-2 续写；8 窗口 ×（512 prefill + 2048 decode），共 16384 个 decode token |
| 校准 | LongBench `narrativeqa`，`query_fraction=0.25`，`force_prefix=2`，`top_m=4` |
| 单次显存 | peak ≈ 20.3 GB（`results/sink/m2/*.json` 的 `peak_mem_gb`） |

所有 PPL 数字都来自同一 baseline（`baseline = 7.4027`），可直接相减比较。`delta = baseline - method`，正值表示相对原生 KIVI 2-bit 有改善。

---

## M0：KIVI 基线

| 基线 | 模型 / 口径 | LongBench（相对 FP16） | PPL（相对 FP16） | 备注 |
| --- | --- | --- | --- | --- |
| FP16 / BF16 KV | Llama-3.1-8B，`docs/m0_baseline_v1.md` | 0（参考） | 0（参考） | 参考基线 |
| KIVI-2bit | 同上 | −1.14% | +7.03% | 2-bit 损失真实存在 |
| KIVI-4bit | 同上 | −0.27% | +0.19% | 基本无损 |
| KIVI-2bit（本汇总口径） | decode WikiText-2，8×2048，`llama31_oracle.json` | — | **7.4027** | 本文所有 Δ 的基准 |

2-bit 的损失真实存在，也正是 sink 保护要抢回的空间。

---

## M1：校准与 proxy 有效性

来源：`results/sink/calibration/llama31_both_prefix2.json`（8 样本，`query_fraction=1.0`，`top_m=4`）。

**层间异质性是真实且稳定的，exact attention 可信。**

| 指标 | 值 | 说明 |
| --- | --- | --- |
| exact $A_l$ min | 0.407 | layer 0（每层 top-4 attention mass） |
| exact $A_l$ max | 0.874 | layer 2 |
| exact $A_l$ mean | 0.697 | 32 层平均 |
| 跨样本稳定性（pairwise Spearman） | 0.989 | 层间排序在样本间高度一致 |

**key_norm（旧版 proxy）作为 flash-compatible proxy 目前不可用。** 它是 **proxy 模式**的方法，后续会继续优化；本组数据只代表旧版 proxy，且 `key_norm` 永远不进入对照组。

| 指标 | 值 | 判读 |
| --- | --- | --- |
| token 级 Spearman（exact vs key_norm） | −0.485，32/32 层全为负 | 反相关，不可用 |
| 层间 $A_l$ Spearman | −0.236（去前缀后 +0.058） | ≈不相关 |
| proxy 跨样本稳定性 | 0.452 | 不稳定 |
| 残差区 `recall@4` | 0.000（chance 0.0078） | 256 个单元全为 0 |
| 残差区 `recall@8` | 0.000（chance 0.0156） | 256 个单元全为 0 |

（残差区 top-m 命中率来自 `kivi_sink.bench.report` 的 `proxy_residual_recall`。）

**结论**：token 选择必须用 exact attention 分数；旧版 key_norm proxy 在修复（离群通道白化 / head 聚合）之前不能替代 attention 信号。它是 proxy 模式的方法，后续会优化，但无论优化与否都**不进入对照组**。

---

## M1 proxy：抽样 query attention（`sampled_query`，2026-12-21）

**产物**：`results/sink/calibration/llama31_proxy_sampledq.{json,csv}`（校准，`--mode both`）、`results/sink/m2/llama31_oracle_sampledq.json`（PPL 选择）。

**口径**：Llama-3.1-8B-Instruct，KIVI 2-bit，group size 32，residual length 128；校准 `max_length=512`、8 样本、`query_fraction=0.25`、`num_proxy_queries=16`、`proxy_query_mode=stratified`；PPL 为 8 窗口 ×（512 prefill + 2048 decode），320 个散落保护槽，`force_prefix=0`，`configs attention`，`selection sampled_query`。

### 1. 校准：proxy 与 exact 的相关性

| 指标 | sampled_query proxy | 旧版 key_norm |
| --- | ---: | ---: |
| token 级 Spearman（逐层均值；范围） | **0.9374**（0.9059–0.9720） | −0.485（32/32 层为负） |
| 层间 $A_l$ Spearman（逐样本均值） | **0.9955** | −0.236（去前缀 +0.058） |
| 残差区 `recall@4`（均值；中位；范围） | **0.7148**（0.7188；0.625–0.8125） | 0.000 |
| 残差区 `jaccard@4` | **0.5839** | — |
| 残差区 chance recall | 0.0078 | 0.0078 |
| proxy 跨样本稳定性 Spearman | **0.9763** | 0.452 |
| exact 跨样本稳定性 Spearman | 0.9809 | — |

判读：

- token 级相关性从反相关（−0.485）提升到 0.94 左右；层间 $A_l$ 排序与 exact 几乎一致（0.9955），说明 proxy 可直接支撑 `A_l` 分配、前缀 `c_l(k)` 检测等依赖层分数的下游用途；
- 残差区 recall@4 约为 chance 的 **91 倍**，说明它选回了 exact 认为重要的 sink token（key_norm 为 0）；跨样本稳定性 0.9763 接近 exact 的 0.9809，抽样 query 平均没有引入明显额外噪声；
- 达到文档草案的门禁（建议 recall@8 ≥ 0.25、层 $A_l$ Spearman ≥ 0.6）；本表按 `top_m=4` 报告的是 recall@4。

### 2. PPL 选择端到端

| 配置 | PPL | Δ vs KIVI 7.4027 | 恢复 all_prefill 上界收益（7.4027→7.0314） | 耗时 (s) | 峰值显存 (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| KIVI default（全量化） | 7.4027 | — | — | — | — |
| exact attention 选择（M3 主方法，12-03 旧口径） | 7.0635 | +0.3392 | 91.4% | — | — |
| **sampled_query 选择（本次）** | **7.05416** | **+0.34854** | **93.9%** | **360.95** | **20.33** |
| key_norm 选择（旧 proxy，不同层计划） | 7.1104 | +0.2923 | — | — | — |
| all_prefill（prefill 全保护上界） | 7.0314 | +0.3713 | 100% | — | — |
| FP16 | 6.9165 | — | — | — | — |

判读：

- sampled_query 相对 key_norm 改善约 **0.056 PPL**，恢复到与 exact attention 同一水平（恢复 93.9% 的 all_prefill 收益）；
- 数值上比 12-03 的 exact attention 行低 0.0093，但二者不是同一次运行/同一 commit，**不能据此主张 proxy 优于 exact**；需要同 commit 同 plan 重跑 `--selection attention` 作严格对照；
- 耗时 360.95 s（约 6 分钟，与 8×2048 单配置历史耗时量级一致），说明 sampled_query 的额外 prefill 计算开销很小；峰值显存 20.33 GB，接近 24GB 卡上限，长上下文/大 batch 需注意 OOM 或用 `--proxy-chunk-size` 分块。

### 3. 结论与待补

- **结论**：抽样 query attention proxy 在相关性、残差区 recall、稳定性和 PPL 端到端四个口径上都达到"可替代 exact attention 信号"的水平，旧 key_norm 不可用的问题得到解决；flash 路径的只读 Q/K hook 已验证接入点（默认关闭）。
- **待补**：① 同 commit 重跑 exact attention 对照；② 扫 `--num-proxy-queries`（1/4/8/16/32）与 `--query_fraction`（0.25/0.5/1.0）确定成本/精度拐点；③ LongBench 8 任务上跑 sampled_query 选择；④ 4k/8k 长上下文校准与在线开销 profiling；⑤ 多 seed / 误差棒与结果归档。

---

## M2：Fake-quant 保护（主结果）

来源：`llama31_oracle.json`（层分配）、`llama31_full_320.json`（qf=0.25 口径）、`llama31_keynorm_selection.json`、`llama31_ceiling.json`、`llama31_uniform_fixed_window.json`、`llama31_uniform_random.json`。

### M2.1 主表（对照）

| 方法 | 层间预算 | sink token 精度 | PPL | Δ vs KIVI baseline |
| --- | --- | --- | --- | --- |
| KIVI default（全量化） | 无 | 无额外保护 | 7.4027 | — |
| **Sink Attention 保护（主方法）** | 按 $A_l$ 层间异质分配 | selected K/V FP，attention 选 token | **7.0577** | **+0.3450** |
| 层间统一固定窗口（对照） | 每层相同预算 | selected K/V FP，32 层都固定保护位置 2–11 | 7.3477 | +0.0550 |
| Full FP（all_prefill，上界） | 无 | 每层全部 512 个 prefill token 保护 | 7.0314 | +0.3713 |

> 主方法 = `--configs attention --selection attention`（`full_320`，qf=0.25）。
> 主对照是“所有层固定保护同一段窗口”的 `--configs uniform --selection fixed_window --force_prefix 0 --total_budget 320 --selection_offset 2`（位置 2–11，320 槽）；它不用任何本项目创新的分数，也不与主方法共享 0、1 前缀。更干净的“只比较选 token”对照是同预算无前缀的 budget-only attention（7.0608，见 M2.2/M2.3）。

**key_norm 的定位（2026-12-01 定调，全项目适用）**：`key_norm` 是 **proxy 模式**的 token 选择方法，**不是对照组，且永远不进入对照组**。proxy 模式后续会继续优化（离群通道白化、head 聚合方式等）；本文中的 `7.1104` / `+0.2923` / `+0.0469` 等 key_norm 数字都属于**旧版 proxy**，只用于记录当时 proxy 与 exact attention 的差距，不能作为任何新方法的对照，也不能与优化后的 proxy 混读。

**要点**：在约 2% 的 token 预算下（320 / (32×512) ≈ 1.95%），sink attention 保护把 PPL 从 7.4027 压到 7.0577（+0.3450）；同为逐层选 token 的**旧版 key_norm proxy** 停在 7.1104（+0.2923）。两者相差约 **+0.05**（同一 qf=1.0 层计划下为 +0.0469，见 M2.4），只说明“当时的 key_norm proxy 比 attention 差”，不构成对照结论。主对照“层间统一固定窗口”已跑完：7.3477（+0.0550），与这里的 +0.05 不是同一个比较。

### M2.2 相对 FP 上界的恢复

正式 8×2048 口径（`llama31_ceiling.json`，baseline 7.4027）：

| 方法 | 预算口径 | PPL | Δ vs baseline | 占 all_prefill 收益 |
| --- | --- | --- | --- | --- |
| baseline | — | 7.4027 | — | — |
| all_prefill（prefill 全保护上界） | 每层 512 个 prefill token | 7.0314 | +0.3713 | 100% |
| **sink attention（主方法）** | fp=2, 256 | **7.0577** | **+0.3450** | **92.9%** |
| random 选 token | fp=2, 256 | 7.1069 | +0.2957 | 79.6% |
| prefix-only | fp=2, 0 | 7.1076 | +0.2950 | 79.5% |
| budget-only attention | fp=0, 320 | 7.0608 | +0.3419 | 92.1% |
| fixed_window（位置 2–11，主对照） | fp=0, 320 | 7.3477 | +0.0550 | 14.8% |

判读：

- 主方法在约 2% 的 token 预算下恢复了 **92.9%** 的 `all_prefill` 收益。早期 smoke 口径（4×512）已由本组 8×2048 数据取代，不再引用。
- **同预算、同 `force_prefix=0`**：attention 选 token（budget-only）7.0608 vs fixed_window 7.3477，差 **+0.2869**。两组槽位完全相同（320 槽）、都不保护 0、1，差异只来自“选哪些 token”。
- **同预算、同 `force_prefix=2`**：attention 7.0577 vs random 7.1069，差 **+0.0492**；random 相对 prefix-only 只改善 **0.0007**，说明“随机多保护 token”几乎没有收益，收益必须来自选对 token。
- fixed_window 的 320 个固定位置（2–11）比只保护 0、1 的 prefix-only 还差 **0.2401**，说明非 sink 的固定位置即使占 FP 槽位，收益也很低。

### M2.3 分解：前缀 vs 层间预算

来源：`llama31_prefix_only.json`、`llama31_budget_only.json`、`llama31_full_320.json`、`llama31_uniform_random.json`、`llama31_uniform_fixed_window.json`（等 320 槽预算：`force_prefix×32 + total_budget`）。

| 实验 | force_prefix | total_budget | token 选择 | PPL | Δ vs baseline |
| --- | --- | --- | --- | --- | --- |
| baseline | 0 | 0 | — | 7.4027 | — |
| prefix-only | 2 | 0（只保护每层前 2 token） | — | 7.1076 | +0.2950 |
| budget-only attention | 0 | 320 | attention | 7.0608 | +0.3419 |
| budget-only fixed_window | 0 | 320 | 固定位置 2–11 | 7.3477 | +0.0550 |
| full attention | 2 | 256 | attention | 7.0577 | +0.3450 |
| full random | 2 | 256 | random（逐层） | 7.1069 | +0.2957 |

- **固定前缀贡献了主方法收益的约 85.5%**：只保护每层前 2 个 token 就拿到 0.2950 / 0.3450（占 `all_prefill` 上界的 79.5%）；剩余 256 个层间分配槽位再贡献约 +0.0499。
- **同预算、无前缀时，选 token 是决定性的**：budget-only attention 7.0608 vs budget-only fixed_window 7.3477，差 **+0.2869**；两组都是 320 槽且都不保护 0、1。
- **同预算、有前缀时，随机选 token 几乎无效**：full random 7.1069 只比 prefix-only 好 **0.0007**，而 full attention 比 prefix-only 好 **0.0499**。也就是说，额外 256 个 FP 槽位只有在“选对 token”时才有价值。
- **层间分配策略区分度很弱**：budget-only（fp=0）下 uniform / random / reverse / attention / quant_error / combined 的 PPL 全距仅 **0.0018**（attention 7.0608 名义最优，uniform 7.0626 名义最差）。因此这些策略不进入主表，只作为诊断记录。

### M2.4 proxy 模式诊断：旧版 key_norm（非对照组）

本节只记录**旧版 proxy** 与 exact attention 的差距，不构成对照组；`key_norm` 属于 proxy 模式的方法，proxy 模式后续会优化，本文数字不能用于新方法的对照。同一层计划下只换 `--selection`（`llama31_oracle_selection.json` / `llama31_keynorm_selection.json`）：

| selection | PPL | 相对 attention |
| --- | --- | --- |
| attention（主方法） | 7.0635 | — |
| oracle（attention × 量化误差） | 7.0578 | −0.0057（几乎无差） |
| key_norm（旧版 proxy，非对照） | 7.1104 | **+0.0469（明显更差）** |

结论：attention mass 本身已接近 oracle 的 token 选择；旧版 key_norm proxy 与 attention 差距较大。这只说明**当时 proxy 的质量**，不代表优化后的 proxy；`key_norm` 永不进入对照组，主对照是“层间统一固定窗口”（见 M2.1：7.3477，+0.0550）。

> 口径说明：本表三行来自同一份 qf=1.0 的层计划（`llama31_oracle.json` 的 attention + 两个 `*_selection.json`），所以内部可比。主表主方法的 7.0577 用的是 qf=0.25 自测 A_l 的层计划，二者相差约 0.006，来自 A_l 口径而非 token 选择；uniform 层计划不受 A_l 影响，两次均为 7.0646。

---

## 结论

1. **主结论（叙事主线）**：在固定 KIVI 量化下，用 sink attention 分数保留少量 token 的高精度，相对原生 KIVI 全量化 baseline 有稳定收益。M2 旧口径（fp=2, 256）为 **+0.3450 PPL**、恢复 **92.9%** 的 `all_prefill` 收益；M3 固定新口径（fp=0, 320）后主方法为 7.0635（**+0.3392**，恢复 91.4%）。
2. **层间异质预算分配与固定前缀的定位**：方法上保留“层间异质预算分配”的框架（attention 分配名义最优），但实测其单独贡献在噪声内（全距 0.0018），主证据落在“**sink attention 选 token**”上。M2 的“固定前缀贡献 85.5%”是旧设置下的分解；M3 已把口径固定为**主方法不设固定前缀**，固定前缀降级为发现结论：层间异质选择会自然选中 0、1，`method` 与 `prefix_attention` 同 320 槽时 PPL 只差 1.8e-5。
3. **选 token 的信号不可替代**：同预算、无前缀时，attention 选 token（7.0608）比固定窗口对照（7.3477）好 **+0.2869**；同预算、有前缀时，attention（7.0577）比 random（7.1069）好 **+0.0492**，而 random 相对 prefix-only 只改善 0.0007。`key_norm` 是 proxy 模式的方法，**永不进入对照组**；其 7.1104 属于旧版 proxy，proxy 模式后续会优化。

## 补充实验与待补项

以下命令在仓库根执行，`--device 7` 换成实际卡号。每个作业峰值显存约 20GB，**逐条执行、等上一条结束再启下一条**（不要同时粘贴全部，同一张卡并发会 OOM）。命令全部用 `nohup`，ssh 断开后进程继续；若 `python` 不在 PATH，把它换成 conda 环境的绝对路径。

2026-12-01 已完成：第 1 项（`all_prefill`）、第 2 项（`fixed_window`）、第 4 项中的 `random`。其余仍待跑，命令保留可直接复用。

### 1. FP 上界（`all_prefill`）—— 已完成

给“相对 `all_prefill` 的恢复百分比”定值：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,all_prefill --selection attention \
    --json_out results/sink/m2/llama31_ceiling.json \
    > logs/llama31_ceiling.log 2>&1 &
```

结果：baseline 7.4027 → `all_prefill` **7.0314（+0.3713）**；产物 `results/sink/m2/llama31_ceiling.json`。

### 2. 层间统一固定窗口（主对照）—— 已完成

32 层都保护绝对位置 2–11，共 320 槽，不用 `force_prefix`，不读任何 token 分数：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 320 --force_prefix 0 \
    --configs baseline,uniform \
    --selection fixed_window --selection_offset 2 \
    --json_out results/sink/m2/llama31_uniform_fixed_window.json \
    > logs/llama31_uniform_fixed_window.log 2>&1 &
```

结果：baseline 7.4027 → fixed_window **7.3477（+0.0550）**；产物 `results/sink/m2/llama31_uniform_fixed_window.json`。

### 3. `key_norm` 旧版 proxy 诊断（非对照组）—— 待跑

只用于记录旧版 proxy 与 exact attention 的差距；`key_norm` 是 proxy 模式的方法，后续 proxy 会优化，本实验**不作为对照组**。旧版数据已有（7.1104，见 M2.4 与 `llama31_keynorm_selection.json`），下面是落成独立 uniform 产物的命令：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform --selection key_norm \
    --json_out results/sink/m2/llama31_uniform_keynorm.json \
    > logs/llama31_uniform_keynorm.log 2>&1 &
```

### 4. token 机会 / 位置基线

**random（已完成）**：随机选 token，作为“任意额外 FP 存储”的机会基线：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform --selection random \
    --json_out results/sink/m2/llama31_uniform_random.json \
    > logs/llama31_uniform_random.log 2>&1 &
```

结果：baseline 7.4027 → random **7.1069（+0.2957）**；相对 prefix-only（7.1076）只改善 0.0007。

**first（待跑）**：固定前缀之后按位置取 token，作为纯位置基线：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform --selection first \
    --json_out results/sink/m2/llama31_uniform_first.json \
    > logs/llama31_uniform_first.log 2>&1 &
```

### 5. 稳健性：16 窗口复核 —— 待跑

`attention` / `uniform` / `key_norm` / `fixed_window` / `first` / `all_prefill` 的 PPL 是确定性的（`window_starts` 与校准样本选取都是确定的；`--seed` 只影响 `random` 分配与 `random` 选 token），改 seed 不会改变这些方法的数值。要检验 0.002–0.007 量级的差距是否泛化，应换评测数据（约 2× decode token）：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 16 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform,attention,all_prefill --selection attention \
    --json_out results/sink/m2/llama31_windows16.json \
    > logs/llama31_windows16.log 2>&1 &
```

### 6. `random` 多 seed 平均 —— 待跑

`random` 选 token 本身随机，需要多 seed 取平均（其它确定性方法不需要）。下面三条逐条执行：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform --selection random --seed 0 \
    --json_out results/sink/m2/llama31_uniform_random_seed0.json \
    > logs/llama31_uniform_random_seed0.log 2>&1 &
```

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform --selection random --seed 1 \
    --json_out results/sink/m2/llama31_uniform_random_seed1.json \
    > logs/llama31_uniform_random_seed1.log 2>&1 &
```

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform --selection random --seed 2 \
    --json_out results/sink/m2/llama31_uniform_random_seed2.json \
    > logs/llama31_uniform_random_seed2.log 2>&1 &
```

### 产物

| 产物 | 状态与用途 |
| --- | --- |
| `llama31_ceiling.json` | **已完成**：`all_prefill` 7.0314（+0.3713），计算恢复百分比 |
| `llama31_uniform_fixed_window.json` | **已完成**：层间统一固定窗口 7.3477（+0.0550），主对照 |
| `llama31_uniform_keynorm.json` | **待跑**：旧版 key_norm proxy 诊断（非对照组；旧数据 7.1104） |
| `llama31_uniform_random.json` | **已完成**：random 7.1069（+0.2957），token 机会基线 |
| `llama31_uniform_first.json` | **待跑**：纯位置基线 |
| `llama31_windows16.json` | **待跑**：16 窗口复核，检验小差距是否泛化 |
| `llama31_uniform_random_seed{0,1,2}.json` | **待跑**：`random` 选 token 的多 seed 平均 |

---

## M3：主 baseline 矩阵（PPL 全矩阵 + 主方法 LongBench；NIAH 饱和）

M3 的矩阵与三条评测链路已冻结在 `kivi_sink/bench/m3.py` / `scripts/m3_*.py`，完整口径见 `docs/m3_main_matrix.md`。

**主方法口径（2026-12-03 固定）**：`A_l` 层间异质分配 + 在线 attention 选 token + **不设固定前缀**（`force_prefix=0`，320 槽）。固定前缀不是设计项，而是一个发现结论：层间异质选择会自然选中位置 0、1。旧设置保留为 `prefix_attention`（fp=2，256 动态槽，总 320 槽），用于检验强制前缀是否带来额外收益。

| 行 | 层间分配 | token 选择 | force_prefix | 槽位 | 状态 |
| --- | --- | --- | --- | --- | --- |
| `method` | `attention` | `attention` | **0** | **320** | **PPL 7.0635**；LongBench **51.12**；NIAH 1.000（≤4k） |
| `fixed_window` | `uniform` | `fixed_window [2,12)` | 0 | 320 | PPL 7.3477；LongBench 50.84 |
| `prefix_attention` | `attention` | `attention` | 2 | 256+64 | PPL 7.0635；前缀观察 |
| `prefix_only` | — | 前缀 | 2 | 0+64 | PPL 7.1076 |
| `all_prefill` | — | 全 prefill | 0 | 512/层 | PPL 7.0314（仅 PPL） |
| `full_random` | `attention` | `random`（3 seeds） | 0 | 320 | **PPL 7.3881 ± 0.0051** |
| `uniform_attention` | `uniform` | `attention` | 0 | 320 | **PPL 7.0626** |
| `static_attention` | `attention` | 冻结 top-k | 0 | 320 | **PPL 7.1048** |

PPL 判读（8×2048，2026-12-03 重跑）：

- 主方法 vs KIVI default **+0.3392**，恢复 `all_prefill` 收益的 **91.4%**，恢复 KIVI→FP16 损失的 69.8%；
- 主方法 vs fixed_window **+0.2842**；主方法 vs random **+0.3246**（约为 3-seed 波动的 64 倍）；
- **固定前缀被选择过程完全吸收**：冻结产物 `prefix_hits` 显示 **32/32 层**在无强制前缀时都选中位置 0/1；`method` 与 `prefix_attention` 同 320 槽，PPL 差 **1.8e-5**。`prefix_only` 单独为 +0.2950；
- **随机选 token 的无前缀版本大幅退化**：`full_random` 7.3881，比旧 fp=2/256 的 7.1029 差很多，甚至差于 fixed_window（7.3477）和 prefix_only（7.1076）。旧随机基线的收益几乎全部来自强制前缀，320 个随机槽本身几乎没有价值；
- **层间分配仍无信号**：`uniform_attention` 7.0626 名义上还比 method 低 0.0009，远在 0.0018 噪声带内；
- **静态冻结位置迁移性差**：`static_attention` 7.1048，比在线差 +0.0413，仅略好于 prefix_only。

LongBench（2026-12-03 重跑主方法）：

| 方法 | 平均 | Δ vs KIVI | Δ vs FP16 | 恢复 KIVI→FP16 差距 |
| --- | --- | --- | --- | --- |
| FP16 | 51.32 | — | 0 | — |
| KIVI default | 50.73 | 0 | −0.59 | 0% |
| **method（fp=0, 320）** | **51.12** | **+0.39** | −0.20 | **66.7%** |
| `fixed_window` | 50.84 | +0.11 | −0.48 | 17.9% |

- 收益集中在 `repobench-p +1.44`、`qasper +0.73`、`multi_news +0.65`、`lcc +0.59`（vs KIVI）；`samsum −0.53`；
- 与旧 fp=2/256 的 51.07 相比，新主方法 51.12 只高 0.05，方向与 PPL 的前缀冗余结论一致；
- LongBench 单次评分、无误差棒，0.2–0.3 分差只作指示性证据；
- `m3-fixed_window` 的 `lcc/repobench-p/qmsum/samsum` 曾带重复/损坏尾部，已按预期样本数截断并提交清理；`m3-method` 干净；旧 `result.json` 已按重跑预测重新评分；
- **范围决定（2026-12-04）**：LongBench 不再跑其余机制行（prefix_attention / prefix_only / uniform / full_random / static）；主表保留 FP16、KIVI、method、fixed_window 已足够，其余消融由 PPL 回答。

NIAH（2026-12-04 定稿，主方法）：

- 长度 1024/2048/4096、深度 0–1、seeds 0–2，共 45 case，**45/45 全对**；
- **结论：≤4k 单 needle 未破坏检索能力**；该子集已饱和，不能用于方法排序；
- 按决定不再补 8192 与参考行；结论仅限 ≤4k 单 needle，不推广到完整 RULER。

不重跑 `random` / `reverse` / `quant_error` / `combined` 层间分配；沿用 M2 的层间分配全距 0.0018。`key_norm` 不进入对照组。MultiAlloc 明确**未复现**（预算粒度不同，不混表）。

---

## M4：Decode 延迟量化（GSM8K / LongBench 首批）

来源：`results/sink/m4_v2/gsm8k.json`、`pred/*_m4-*` 的 5 任务子集（每任务 50 条）。注意：M4 的 `combined_static` 仍是旧 M3 计划（fp=2, total 256），不是当前 M3 主方法（fp=0, 320）。

GSM8K 5-shot，200 条，`--stop_at_question`：

| mode | accuracy | correct | mean tokens | seconds | ms/step |
| --- | --- | --- | --- | --- | --- |
| KIVI default | 70.5% | 141/200 | 86.9 | 1477 | — |
| combined_static | 76.0% | 152/200 | 83.7 | 1554 | — |
| dynamic_immediate | 76.5% | 153/200 | 83.7 | 2776 | 3.17 |
| dynamic_threshold | 77.0% | 154/200 | 83.2 | 2034 | 1.81 |
| dynamic_score_rank | 77.0% | 154/200 | 83.3 | 2094 | 1.87 |

配对 McNemar：KIVI vs static p=0.071（+5.5 分，方向正向但 200 条未显著）；static vs dynamic 的 onlyA/onlyB 为 2–5，p=0.69–1.0；threshold 与 score_rank 的 correctness 完全相同。

LongBench 5 任务子集（`samsum/multi_news/qmsum/lcc/repobench-p`，各 50 条）：

| 方法 | 平均 |
| --- | --- |
| FP16 | 41.14 |
| KIVI default | 39.67 |
| combined_static | 41.02 |
| dynamic_immediate | 41.39 |
| dynamic_score_rank | 41.31 |
| dynamic_threshold | 41.33 |

判读：

- 预填充保护（static）在 GSM8K +5.5 分、LongBench 子集 +1.35 分，方向与 M3 一致；
- **延迟量化没有显著收益**：dynamic 相对 static 在 GSM8K +0.5–1.0 分（p≥0.69），LongBench +0.29–0.37 分（任务噪声内）；
- **观察窗在大多数样本上没有触发**：GSM8K 平均输出 ~84 token < `obs_window=128`；threshold/rank 的 `quantized` 约 2 万（32 层合计），immediate 为 51.9 万。LongBench 只有 `multi_news` 稳定超过 128 token，而它上面 dynamic 反而略低于 static；lcc/repobench 只生成 20–25 个词，动态策略几乎不参与。
- 结论：当前 M4 结果不能证明 delayed quantization 必要；下一步需要 `obs_window=16/32/64` 扫描或稳定 >128 token 的任务。

---

## M4 第二批：PPL 矩阵与观察窗扫描（2026-12-07）

来源：`results/sink/m4/matrix.json`（旧口径 fp=2 / B=256）、`results/sink/m4_v2/ppl_align320/`（对齐主方法 fp=0 / B=320，obs=32）、`results/sink/m4_v2/gsm8k_obs{16,32,64}/`（GSM8K 观察窗扫描，各 200 条）、`results/sink/m4_v2/lb_obs{16,32,64}/`（LongBench `multi_news` 观察窗扫描，各 200 条，预测已出、评分待补）。

PPL（8 窗口 × 512 prefill + 2048 decode，FP16 = 6.9165）：

| mode | PPL (fp=2, B=256) | PPL (fp=0, B=320) | Δ vs static（320） | gap FP16 | ms/step |
| --- | --- | --- | --- | --- | --- |
| KIVI default | 7.4027 | 7.4027 | −0.3392 | 0.4863 | — |
| combined_static | 7.0635 | 7.0635 | 0.0000 | 0.1470 | — |
| dynamic_immediate | 7.0582 | 7.0563 | +0.0072 | 0.1399 | 11.21 |
| dynamic_threshold | 7.0606 | 7.0596 | +0.0040 | 0.1431 | 10.85 |
| dynamic_score_rank | 7.0526 | 7.0614 | +0.0021 | 0.1450 | 11.21 |
| dynamic_key_norm | 7.0575 | 7.0607 | +0.0028 | 0.1443 | 10.85 |

GSM8K 观察窗扫描（`fp=0, B=320`，200 条，`--stop_at_question`）：

| obs | mode | accuracy | correct | mean tokens | ms/step | kept | quantized | evicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | combined_static | 76.5% | 153/200 | 84.5 | — | 0 | 0 | 0 |
| 16 | dynamic_threshold | 77.0% | 154/200 | 84.2 | 2.69 | 6,400 | 445,408 | 0 |
| 16 | dynamic_score_rank | 76.0% | 152/200 | 84.0 | 2.92 | 32,016 | 418,192 | 25,616 |
| 32 | combined_static | 76.5% | 153/200 | 84.5 | — | 0 | 0 | 0 |
| 32 | dynamic_threshold | 76.0% | 152/200 | 84.4 | 2.41 | 6,176 | 345,376 | 0 |
| 32 | dynamic_score_rank | 77.5% | 155/200 | 84.5 | 2.59 | 27,692 | 324,340 | 21,516 |
| 64 | combined_static | 76.5% | 153/200 | 84.5 | — | 0 | 0 | 0 |
| 64 | dynamic_threshold | 76.0% | 152/200 | 84.5 | 2.04 | 4,224 | 174,080 | 0 |
| 64 | dynamic_score_rank | 76.5% | 153/200 | 84.1 | 2.14 | 16,967 | 158,809 | 12,743 |

判读：

- **prefill 保护是唯一被重复验证的收益**：PPL 上 7.4027 → 7.0635（Δ −0.3392，FP16 差距从 0.4863 缩到 0.1470）；GSM8K 上所有保护模式相对 KIVI default +5.5 ~ +7.0 分（p = 0.024 ~ 0.080）。
- **decode 延迟量化在所有口径下都没有可测收益**：PPL 相对 static 差 ≤0.007；GSM8K 相对 static 差 0 ~ +1.0 分且配对 p ≥ 0.25。
- **观察窗大小本身也不构成变量**：`obs_window=16/32/64` 之间 GSM8K 差异 ≤2 题（p ≥ 0.25），PPL 差异 ≤0.005；窗口越小决策越多、仿真越慢（ms/step 2.92 → 2.14），精度并不随之提高。第一批"窗口没触发"的解释被排除后，结论反而更硬：**delayed quantization 在本设定下没有价值**。
- **动态槽容量限制了策略本身**：`eta=0.1`、`P_l≈8–13` → `D_l=1`，`threshold` 的 kept 恒为 6,400（200×32×1）且槽满后只拒绝不替换，`score_rank` 退化为"保一个 + 替换"（evicted ≈ kept − 6,400）。下一轮需要先改预算切分（`eta`）再评估动态槽。
- **观察窗的仿真字节开销随窗口线性增长**（obs=16/32/64：2.23 / 4.33 / 8.52 MB），相对 320 槽 FP 预算（1.31 MB）已是 1.7–6.5 倍，M5 落真 cache 时必须合并核算。
- 待补：`multi_news` 的 LongBench 评分（pred/ 需从 GPU 机器同步）、阈值扫描、GSM8K 500 条复跑、`key_norm` 排序相关性。

### M4 第二批：`multi_news` 逐样本评分（2026-12-08）

9 组预测（3 窗口 × 3 模式，各 200 条）已合入 `pred/`。重算与 `result.json` 逐位一致；`combined_static` 三窗口的 200 条生成文本逐字相同（确定性），且等于 M3 主方法（27.28）。

| 窗口 | combined_static | dynamic_threshold | dynamic_score_rank |
| --- | --- | --- | --- |
| 16 | 27.28 | 27.07 | 27.09 |
| 32 | 27.28 | 27.04 | 27.04 |
| 64 | 27.28 | 26.94 | 27.07 |

逐样本配对（对 static）：

| 窗口 | 模式 | 均值 Δ | 95% bootstrap CI | 更好/更差 | 符号检验 p |
| --- | --- | --- | --- | --- | --- |
| 16 | threshold | −0.20 | [−0.49, +0.09] | 80/102 | 0.119 |
| 16 | score_rank | −0.18 | [−0.48, +0.11] | 87/89 | 0.940 |
| 32 | threshold | −0.23 | [−0.51, +0.03] | 82/101 | 0.183 |
| 32 | score_rank | −0.24 | [−0.53, +0.06] | 82/97 | 0.295 |
| 64 | threshold | −0.33 | [−0.62, −0.05] | 78/101 | 0.100 |
| 64 | score_rank | −0.20 | [−0.49, +0.08] | 86/98 | 0.417 |

6 组按样本平均：均值 **−0.23**，中位数 −0.08，95% CI **[−0.47, +0.01]**，92 好 / 104 差 / 4 平，符号检验 **p=0.43**。

噪声标尺：同一批 200 条上 FP16 = 27.12，**低于** 2-bit 的 static（27.28），说明该任务噪声至少 ±0.16；KIVI 全量化 26.63，static 相对它是 +0.65。−0.23 约为这一有效增益的 1/3，落在噪声带内。

结构性线索：Δ 与 static 得分负相关（−0.14），static 最高四分位的样本 Δ=−0.68，最低四分位 +0.09 —— 更像"dynamic 行少了 32 个 prefill 槽"在起作用，而不是 decode 策略本身有害。

**结论**：M4 收口为可解释负结果。项目重心转为固定 FP 预算下的 `B_l = fp + P_l + R` 切分，见 `docs/project_pivot.md` 与 roadmap 新增的 M4.5。

---

## M4.5：E0 保护槽 / 残差尾部重叠诊断（2026-12-08）

**脚本**：`scripts/prefix_overlap.py`（CPU，离线；单测 `tests/test_prefix_overlap.py`，17 例）。
**口径**：`overlap = |selected ∩ [T−r_side, T)| / |selected|`，`r_v = min(T,R)`，`r_k = T%R`（`T<R` 取 `T`；`T%R==0` 为 0）。分母只算可选槽，前缀 `fp` 不计入（它在序列头部，永不与尾部重叠）。

现有 `runs.jsonl` 只记录 selection 模式、不落逐 token 索引，因此用两个离线来源：

- **静态冻结索引** `results/sink/m3/plans/static_selection.json`：320 槽、`force_prefix=0`、`T=512`，由真实 `query_fraction=0.25` attention 冻结——唯一持久化的真实选择索引；
- **在线仿真**：`llama31_both_prefix2.npz` 逐位置分数 + `top-P_l` 重建（保存分数用 `qf=1.0`，只作下界）。

### 结果（T=512）

| 来源 | R=32 | R=64 | R=128 | R=256 |
| --- | ---: | ---: | ---: | ---: |
| 静态冻结索引（qf=0.25） | 0.31% | 3.44% | **46.56%** | 68.75% |
| 在线仿真（qf=1.0） | 0.00% | 0.00% | 0.73% | 6.79% |

`R=128` 静态索引逐层：32/32 层均有尾部重叠，中位数 50%，最大 83.33%，前几层最高；冻结位置有 138/320 落在 `[384,448)`。

K 侧（静态索引，`R=128`）：`T=320/384/448/480/512` 对应 `r_k=64/0/64/96/0`，重叠 5.00% / 0% / 43.12% / 46.25% / 0%。

### 判读

- qf=1.0 的在线仿真比真实 qf=0.25 选择低两个数量级，不能用于判据；以静态索引为准。
- `R=128` 时约一半 V 保护槽白花，远超 5% 门禁 → 阶段 3 必须排除 V 尾部。
- K 在 `T % R != 0` 时同样浪费 43–46% → 按侧排除：K 的上界用 `T − (T%R)`；`T%R==0` 时退化为 `T`，无需特判。
- 局限：单条校准序列的冻结索引 + fake-quant 逻辑槽，任务侧收益仍需 E2/E4 复现；`R` 同时改变 K 块量化粒度（pivot §6.1）。

**产物**：`results/sink/m45/e0/overlap_{method,prefix256,static,static_k_t_sweep,prefix256_k_t_sweep}.{json,md}`。

---

## M4.5：E1 前缀检测回归（2026-12-08）

**脚本**：`kivi_sink/prefix_registry.py:detect_prefix[_bootstrap]` + `scripts/e1_prefix_regression.py`（CPU 汇总）；四个 GPU 校准用例各写一个 registry，汇总时合并。
**口径**：Llama-3.1-8B-Instruct，`--mode exact --max-length 512 --samples 8`，`k_max=8, τ=0.5, θ=0.5`（需 ≥16/32 层支持），每个用例 1000 次 bootstrap。

| 用例 | 检出 `fp` | 支持层（k=1..4） | bootstrap | registry key |
| --- | ---: | --- | --- | --- |
| default（chat template） | 2 | 0 / 29 / 29 / 29 | `{2: 1000}` | `a6abe0f4…` |
| no_template | 1 | 26 / 26 / 26 / 27 | `{1: 1000}` | `7123980a…` |
| no_bos（`--no-special-tokens`） | 1 | 25 / 25 / 25 / 26 | `{1: 1000}` | `5db2c192…` |
| system prompt | 2 | 0 / 29 / 29 / 29 | `{2: 1000}` | `f6315f07…` |

`e1_prefix_regression.py` 的 26 项检查全部通过：`fp` 符合期望、token id 长度、bootstrap 稳定性与 `matches_full`、registry 条目/值、4 个 key 与 4 个 template hash 互异。

### 判读

- **`fp` 是“模型 + 模板”属性**：默认模板为 2，去掉 chat header 后降为 1，说明第二个槽是 `<|start_header_id|>` 而不是模型级 sink。
- **去 BOS 不是 `fp=0`**：裸文本的第一个内容 token 仍是 sink（25/32 层支持 `k=1`），检测器给出 1。登记表对未知模板的保守默认值可以仍是 0（少 1 槽/层，在线选择可重选），但不应把“无模板”等同于 0。
- **system prompt 不改 `fp` 但改 key**：前两个 token 仍是 BOS + header，检测值 2；`template_hash` 纳入 system prompt 后 key 不同，旧条目不会被静默复用。
- **稳定性只覆盖抽样波动**：1000 次 bootstrap 都基于同一组 8 个 narrativeqa 样本，不覆盖换校准集/任务的波动。
- **未直接测 PPL**：默认用例检出 `fp=2` 且前缀 token id 与手工 `fp=2` 相同，plan 等价，7.0635 可沿用；如需显式证据，用同一 plan 重跑一行 `combined_static`。
- **尚未端到端接入**：plan 的 `force_prefix` 仍来自命令行，`resolve_prefix()` 未进入在线 prefill；检测→登记→prefill 校验/降级属于阶段 3。

**产物**：`results/sink/m45/e1/{default,no_template,no_bos,system}.json`、`registry_*.json`、`summary.{json,md}`（`summary.md` 已入库）。

---

## M4.5：阶段 3 在线前缀校验接入（2026-12-08）

**模块**：`kivi_sink/prefix_runtime.py`（`load_prefix_entry` / `batch_matches_prefix` / `apply_prefix_to_model`），`enable_fake_quant` 额外保存 `m2_base_options`，使每个 prefill batch 都能从“计划原始值”重写 `force_prefix` 与 `budget`。

**行为**：runner 通过 `--prefix_registry` + `--a_l_json` 中的 `registry_identity`（或 `--prefix_key`）解析条目；batch 内**所有**序列的前 `fp` 个 token 都匹配才启用 `fp`，否则该 batch 降级为 0，并把 `fp` 个前缀槽均匀并入各层散落保护预算（`P_l' = P_l + fp`，`force_prefix=0`，`budget = fp + P_l` 不变），使每层 FP 预算 `B_l = fp + P_l + R` 在降级前后保持不变。plan 的 `force_prefix` 与条目 `fp` 不同则早失败；统计写入 record 的 `prefix` 字段（`entry_fp` / `matched_sequences` / `degraded_sequences` / `used_fp`，单次调用另返回 `reallocated_fp`）。

**已接入**：`scripts/m2_oracle.py`、`scripts/m3_matrix.py`、`scripts/m4_matrix.py`（PPL 路径共用 m2 的 `_run_ppl`）、`benchmarks/gsm8k.py` 与 `m3_longbench.py` / `m4_longbench.py`（后者通过 `pred_long_bench.get_pred(pre_forward=...)` 在 `generate` 前逐样本校验）。

**协议后果（重要）**：

- PPL 语料按 `add_special_tokens=False` 分词，默认 chat-template 条目（`fp=2`，BOS+header）在 WikiText 上必然校验失败 → 降级 0。
- `no_template` 条目（`fp=1`，BOS）能匹配 GSM8K 等带 BOS 的原始文本；`no_bos` 条目的 `prefix_token_ids` 是某条校准文本的首 token，内容不同即不匹配。
- 因此“启用 registry 的 PPL”与“手工 `--force_prefix 2` 的旧 PPL”不是同一协议：前者在 PPL 上实际是 `fp=0` + `P_l + 2`（前缀槽均匀并入散落预算，每层总预算仍为 `fp + P_l`），后者强制保护前 2 个 token。论文比较时必须显式说明，不能把两者混表。
- 降级本身是安全的：位置 0 重新进入 `[0, T−r_side)`，M3 的静态索引显示 32/32 层都会重新选中位置 0；且总 FP 槽位 `B_l` 与匹配时相同。

**测试**：`tests/test_prefix_runtime.py`（12 例）覆盖 key/identity 解析、batch 全匹配/降级、`B_l` 不变（前缀槽均匀并入 `P_l`）、零预算跳过与 plan/entry 不一致报错；`tests/test_m2_oracle.py` 覆盖 PPL 循环中的匹配与降级统计。

---

## M4.5：E2 等字节切分与 E4 长残差窗对照（2026-12-10）

### E2：`(R, P_l)` 等字节网格

**脚本**：`scripts/e2_equal_byte.py` + `kivi_sink/bench/e2.py`；`uniform` 分配（每层 `P_l` 相同，`B_l = R + P_l` 严格成立）。
**口径**：Llama-3.1-8B-Instruct，KIVI 2-bit，group 32；PPL harness 为 8 窗口 ×（512 prefill + 2048 decode）= 16384 token；10 个 cell，GPU 串行约 59 分钟。
**参照**：fp16 6.9165；KIVI 2-bit `R=1024` 7.2044；KIVI 2-bit `R=128` 7.4027。

| `B_l` | R | P_l | 实际 `B_l` | PPL | Δ vs 全残差 | 趋势 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 32 | 0 | 32 | 7.4636 | 0 | 仅一个精确点 |
| 32 | 32 | 32 | 64 | 7.1115 | −0.3520 | R=0 近似 |
| 64 | 64 | 0 | 64 | 7.4187 | 0 | — |
| 64 | 32 | 32 | 64 | **7.1115** | **−0.3071** | protection-favoured |
| 64 | 32 | 64 | 96 | 7.1141 | −0.3046 | R=0 近似 |
| 128 | 128 | 0 | 128 | 7.4027 | 0 | — |
| 128 | 96 | 32 | 128 | **7.0611** | **−0.3416** | interior optimum |
| 128 | 64 | 64 | 128 | 7.0656 | −0.3371 | |
| 128 | 32 | 96 | 128 | 7.1136 | −0.2890 | |
| 128 | 32 | 128 | 160 | 7.1072 | −0.2954 | R=0 近似 |

### 判读

- **等字节重分配稳定有效**：`B_l=64` 与 128 的最优点分别降低 0.307 / 0.342 PPL，约恢复 `R=128 → fp16` 差距（0.4862）的 63% / 70%。
- **最小可用预算约 64 token/层**：32 token/层（7.4636）仍不如 `R=1024`（7.2044）；64 token/层的最优点（7.1115）反超 0.093；128 token/层反超 0.143。即“小残差窗 + 少量散落保护”用 1/8–1/16 的 FP 预算即可胜过大残差窗。
- **B=128 的内部最优很平**：`(96,32)` 与 `(64,64)` 只差 0.0045；`(32,96)` 退化到 7.1136，说明 `R` 不宜压到 32（同时改变 K 分块量化粒度）。
- **与主方法对齐**：主方法（`R=128` + 320 槽，`uniform` 之外的分层 `A_l` 分配）为 7.0635，与 E2 最优点 7.0611 相差 0.0024。约 130 FP token/层之后 PPL 基本饱和，继续增加保护槽的边际收益很小。
- **口径限制**：只跑 `uniform`；单语料、单 seed；`R` 同时改变 K 的块量化粒度（每 `R` 个 token 一块），等字节比较混杂“FP 占比”与“块大小”；`R=0` 近似点实际多 32 槽，已排除在趋势判定之外。

**产物**：`results/sink/m45/e2/summary.{json,csv,md}` 与 10 个 `b{B}_r{R}_p{P}_uniform*.json`。

### E4：`R=1024` 残差窗 vs `R=128 + 320` 保护

**脚本**：`scripts/e4_residual_window.py` + `kivi_sink/bench/e4.py`；`multi_news` 200 条，`max_length=4096`，逐样本 Rouge-L 配对（bootstrap 10000、95% CI、exact sign test）。

| 配置 | 每层 FP token | Rouge-L |
| --- | ---: | ---: |
| `R=128`，无保护 | 128 | 26.63 |
| `R=1024`，无保护 | 1024 | 27.06 |
| `R=128` + 320 槽（`m3-method`，12-04） | 138 | 27.28 |
| `R=128` + 320 槽（registry `combined_static`，12-10） | 138 | 27.01 |

| 比较 | mean Δ | 95% CI | 胜/负/平 | sign test `p` |
| --- | ---: | --- | --- | ---: |
| 保护（m3）− `R=1024` | +0.21 | [−0.25, +0.67] | 95/105/0 | 0.525 |
| 保护（registry）− `R=1024` | −0.05 | [−0.55, +0.46] | 94/106/0 | 0.437 |
| 保护（m3）− 纯 `R=128` | +0.64 | [+0.24, +1.04] | 123/77/0 | 0.001 |
| `R=1024` − 纯 `R=128` | +0.43 | [+0.01, +0.84] | 111/89/0 | 0.137 |

### 判读

- **点估计是平手**：8×（按每层总 FP token 为 7.4×）残差窗没有超过保护；保护相对纯 `R=128` 的 +0.64 显著（`p=0.001`）。
- **严格非劣未通过**：默认 `margin=0` 要求 CI 下界 ≥ 0，实测为 −0.25 / −0.55；若预先登记 `margin=1.0` Rouge-L 则两行都通过，否则需要补任务或样本。这是 E4 门禁唯一待定口径。
- **短样本偏向残差窗**：33/200 条 <1024 token，`R=1024` 在这些样本的 prefill 上全部保留 FP，接近 16-bit；保护行的总账被这部分样本拉平。按长度分桶（保护 m3 − `R=1024`）：`<512` n=6 −0.58、`512–1024` n=27 +0.65、`1024–2048` n=92 −0.10、`2048–4096` n=61 +0.50、`>4096` n=14 +0.57；单桶 CI 均跨 0，只能作为趋势参考。
- **旧保护行偏保守**：`m3-method` 预测早于 E0 的按侧排除修复，`R=128`/`T=512` 下约 46.56% 的 V 槽与残差尾重叠；修复后的 registry 行同样平手，结论不依赖旧行。
- **单任务**：目前只有 `multi_news`，不能外推到全部 LongBench。

**产物**：`results/sink/m45/lb_r1024/longbench.json`、`pred/...m45-r1024.../multi_news.jsonl`、`results/sink/m45/e4/summary.{json,md}`。

### 产物修正（同批）

- `pred/Meta-Llama-3.1-8B-Instruct_m4-combined_static_4096_2bits_group32_residual128/result.json` 原先停留在 12-05 的 50 条口径（multi_news 26.5）；用当前 200 条预测重新评分后为 **27.01**，其余 4 个任务仍为 50 条口径，数值不变。
- E2 的 `summary.{json,csv,md}` 已重新汇总，`seconds/tokens` 从 `results[allocation]` 读取（此前为 null）；10 个 cell 共约 58.6 分钟。

---

## M5：逻辑双池标准口径验证（2026-12-10）

**数据**：`results/sink/m5/standard/`（`validate.json`、`ppl_dual/`、`ppl_dense/`、`longbench_dual_method.json`）；200 条 LongBench 预测在 `pred/Meta-Llama-3.1-8B-Instruct_m5-dual-method-200_4096_2bits_group32_residual128/`。
**配置**：Llama-3.1-8B-Instruct，KIVI 2-bit，group 32，`R=128`，`fp=0`，`B=320`，plan fingerprint `de3a3ab60a7b89ac`（`B_total=4416`）；PPL 为 8 窗口 ×（512 prefill + 2048 decode）= 16384 token。

### 1. PPL：同 plan dense vs dual-pool

| 行 | PPL | 距 fp16 (6.9165) | 耗时 | 相对 dense |
| --- | ---: | ---: | ---: | ---: |
| dense fake-quant（`dual_pool=false`） | 7.05423 | 0.13776 | 378.6 s | — |
| dual-pool（`dual_pool=true`） | 7.05570 | 0.13923 | 939.1 s | **+0.00147 (+0.02%)** |

- 两行同 plan、同 seed、同代码，只差 `dual_pool`；差值来自分段 attention / fp16 累加顺序，量化参数与选择完全相同。
- **当前 dense 基准为 7.0542**，比 M3 记录的 7.0635 低 0.0093；两行 plan 相同，差异来自 12-08 之后的 residual-aware 选择区间修复（M3 记录的 `selection_offset=2` 对 attention 模式不生效）。引用旧 7.0635 时需注明是旧选择口径。
- 2.48× 耗时是纯 PyTorch 原型开销，不是性能结论。
- GPU `validate.json`（默认小尺寸 `seq_len=32`、16 步、`R=8`）：`passed=true`，prefill 误差 0、decode 最大绝对误差 `2.98e-8`，partition / ledger / 空 overlay no-op 均为 true。

### 2. LongBench：200 条/任务的逐样本配对

M5 dual 与 `m3-method` 的前 200 条逐样本 `answers` 全部对齐（8/8 任务）；`m3-method` 是 12-04 旧代码（E0 按侧排除修复之前），因此该对比混杂代码版本，纯 dual-pool 对齐证据以上面的 PPL on/off 为准。

| 任务 | M3 (200) | M5 dual (200) | Δ (M5−M3) | 95% CI | M5 胜/负/平 | sign p |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| lcc | 61.24 | 61.06 | −0.18 | [−0.62, +0.07] | 2/2/196 | 1.000 |
| multi_news | 27.28 | 27.09 | −0.19 | [−0.44, +0.08] | 67/94/39 | 0.040 |
| qasper | 42.22 | 41.76 | −0.46 | [−1.28, +0.00] | 0/2/198 | 0.500 |
| qmsum | 21.47 | 21.38 | −0.09 | [−0.29, +0.11] | 13/13/174 | 1.000 |
| repobench-p | 52.87 | 52.96 | +0.09 | [−0.16, +0.38] | 3/1/196 | 0.625 |
| samsum | 43.61 | 43.72 | +0.11 | [−0.21, +0.49] | 10/7/183 | 0.629 |
| trec | 68.50 | 68.50 | 0.00 | [0, 0] | 0/0/200 | 1.000 |
| triviaqa | 90.34 | 90.34 | 0.00 | [0, 0] | 0/0/200 | 1.000 |
| **pooled (n=1600)** | **50.94** | **50.85** | **−0.090** | [−0.221, +0.023] | 95/119/1386 | 0.116 |

判读：

- 整体无显著差异（pooled CI 跨 0，符号检验 p=0.116）；按 M3 全量 `result.json` 均值 51.12 去比会得到 −0.27，但 `lcc`/`repobench-p` 是 500 条 vs 200 条，不能用。
- 只有 `multi_news` 名义 p=0.040（67 胜 / 94 负 / 39 平）；8 任务多重比较后不稳健，且 CI 跨 0。按长度分桶（<1024 / 1024–2048 / 2048–4096 / >4096）差值为 −0.04 / −0.07 / −0.43 / −0.22，无集中趋势。
- 多数任务的差异由极少数样本驱动：`qasper` 只有 2/200 条预测文本不同（两条 QA-F1 分别 33.3→13.3、94.1→22.2），`lcc` 4 条、`repobench-p` 4 条、`trec`/`triviaqa` 0 条；`multi_news` 161/200 条文本变化但变化样本平均分差仅 −0.23，符合长输出贪心解码对微小数值差异敏感的特征。

### 3. 逻辑账本（PPL dual 记录的 `dual_pool_memory`）

batch=8、最终长度 2559、32 层汇总：

| 项 | 字节 |
| --- | ---: |
| protected FP | 10,485,760（= metadata `protected_bytes_total` × 8） |
| recent FP | 133,693,440 |
| quant codes（uint8 未打包） | 1,269,563,392 |
| quant scale/min | 159,023,104 |
| metadata | 14,940,160 |
| **total** | **1,587,705,856** |
| bit-packed 理论 payload | 317,390,848 |

`effective_bits_per_token ≈ 19,389`，对比 fp16 的 32,768（约 59%）。限制：prototype 同时维护 9 元组 dense cache，不能据此声称显存节省；uint8 codes 比 2-bit 理论值大 4×；`theoretical_payload_bytes` 只是 kernel 布局参考。

### 4. 结论与待补

- M5 标准口径验证通过：同 plan PPL 差 0.0015（0.02%），LongBench 200 条对齐均值 −0.09（CI 跨 0），partition / 账本 / 空 overlay 检查通过。
- 待补：当前代码的 200 条 LongBench dual-off 对照（隔离代码版本，现有 `m3-method` 为旧口径）；>2k decode 稳定性与显存增长曲线。

---

## M6：Profiling 与 fused decode kernel 原型（2026-12-16）

**数据**：`results/sink/m6/profile_cpu.{json,md,csv}`；`scripts/m6_profile.py --synthetic --prefill_length 512 --decode_steps 64 --profile_steps 32 --residual_length 128 --group_size 32 --slots_per_layer 10 --force_prefix 0`。
**配置**：单层 stub（8 query heads / 2 KV heads / head_dim 64）、float32、KIVI 2-bit、`group_size=32`、`R=128`、prefill 512 + decode 64（warmup 2）、每层 10 个散落槽、attention 在线选择。

### 1. 四/三对照延迟与等价性（synthetic，仅 torch backend）

| control | ms/step | tokens/s | 相对 dense | 相对 dual | max diff | KV state |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| dense_dequant | 0.298 | 3355.4 | 1.00× | 2.67× | 0 | - |
| logical_dual_pool | 0.795 | 1257.6 | 0.37× | 1.00× | 2.2e-8 | ref |
| segmented_kernel (torch) | 1.129 | 885.8 | 0.26× | 0.70× | 2.2e-8 | 一致 |

- 两条双池路径（logical dual-pool 与 fused torch reference）`DualPoolCache` 最终摘要完全一致（positions / codes / scale / min / FP values / recent 全部逐 tensor SHA-256 一致）；输出差仅 float32 舍入。
- `kivi_default` 不可在 CPU 合成 stub 下测量；其端到端延迟/显存需在 GPU model 模式（`scripts/m6_gpu_runs.sh`）补齐。

### 2. Decode section 占比（profiling pass，32 步）

| control | attention | index_maintenance | quantize_dequantize | python_overhead | 热点 |
| --- | ---: | ---: | ---: | ---: | --- |
| dense_dequant | 28.8% | 1.3% | 53.8% | 16.1% | quantize_dequantize |
| logical_dual_pool | 28.8% | 1.0% | 63.6% | 6.6% | quantize_dequantize |
| segmented_kernel (torch) | 71.8% | 15.7% | 7.9% | 4.6% | attention |

判读：M2/M5 路径的 decode 热点在稠密重建/反量化；fused view 把它降到 7.9%，但 torch reference 的逐 chunk Python 循环使 `attention` 占比升到 71.8%（CPU 上慢于 dual-pool）。这正是「不因 Python 原型开销得出错误 kernel 结论」的门禁场景：未测 Triton backend 时报告自动标记 `degraded`（`triton_measured=false`），不发布加速声明。

### 3. GPU 实测（2026-12-16/17）

**数据**：`results/sink/m6/profile_gpu_torch.*`、`profile_gpu_triton.*`、`ppl_triton/`、`ppl_triton_formal/`，以及 `pred/Meta-Llama-3.1-8B-Instruct_m6-triton-method_4096_2bits_group32_residual128/`（8 任务 ×200 条）。

#### 3.1 Timing / 显存（Triton profiling 同轮，cuda:7，warmup=16，batch=1）

| control | backend | ms/step | tokens/s | × vs dense | × vs dual | 峰值显存 (GB) | max logit diff | state (struct) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| kivi_default | cuda_kivi | 79.425 | 12.6 | 1.16× | 2.30× | 15.355 | 2.315（info） | - |
| dense_dequant | torch | 91.970 | 10.9 | 1.00× | 1.99× | 15.443 | 0 | - |
| logical_dual_pool | torch | 182.940 | 5.5 | 0.50× | 1.00× | 15.517 | 0.125 | yes |
| segmented_kernel | triton | **157.558** | 6.35 | 0.58× | **1.16×** | 15.473 | 0.078 | yes |

- torch reference（`profile_gpu_torch` 独立一轮）为 457.104 ms/step（2.2 tok/s，0.41× dual），峰值 15.473 GB；两轮 kivi/dense/dual 的单次计时存在约 5–15% 抖动。
- Decode section：dense/dual 热点为 `quantize_dequantize`（45.7% / 45.6%）；Triton 路径热点为 `index_maintenance` **49.4%（110.7 ms/step）**，`attention` 仅 **7.1%（15.9 ms/step）**，`quantize_dequantize` 22.3%（50.0 ms/step），`python_overhead` 21.2%（47.5 ms/step）。Triton attention section 相比 M5 dual 的 87.0 ms/step 约 **5.5×**，相比 torch reference 430.5 ms/step 约 27×。
- Prefill：dense 热点 `python_overhead` 32.3%；dual 与 Triton 均为 `quantize_dequantize` 约 68%（`DualPoolCache.from_prefill`）。
- 峰值显存 15.35–15.52 GB 由 8B fp16 权重主导（逻辑双池账本约 52 MB），且 9 元组 dense cache 仍维护，不构成显存收益证据。

#### 3.2 正式 PPL（8 窗口 × 512 prefill + 2048 decode = 16384 token）

| 行 | PPL | 距 fp16 (6.9165) | 耗时 (s) | 相对 dense | 相对 dual |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 dense fake-quant | 7.05423 | 0.13776 | 378.6 | 1.00× | 0.40× |
| M5 logical dual-pool | 7.05570 | 0.13923 | 939.1 | 2.48× | 1.00× |
| **M6 Triton kernel** | **7.05134** | **0.13487** | **1591.9** | **4.20×** | **1.70×** |

- 精度对齐：Triton 相对 dense/dual 为 −0.00289 / −0.00436（−0.041% / −0.062%），属 fp16 累加顺序差。
- 逻辑账本与 M5 标准逐字节一致：total `1,587,705,856 B`（protected FP `10,485,760`、recent FP `133,693,440`、quant codes `1,269,563,392`、scale/min `159,023,104`、metadata `14,940,160`；theoretical payload `317,390,848`）。
- 耗时边界：正式 PPL 是 batch=8；Triton wrapper 按 batch row 在 Python 循环构建 view + launch，batch=8 扩展性差（batch=1 profile 为 157.6 ms/step，比 dual 快 1.16×；batch=8 PPL 反而比 dual 慢 1.70×），且长序列到 2560 token 放大了索引构建与 token 循环开销。
- 短 smoke（512+512×2）：5.05780 vs M5 dual 5.05404（+0.074%，160.9 s vs 109.9 s）；该记录 `gap_to_fp16=-1.8587` 因 fp16 参考口径不同不可引用。

#### 3.3 LongBench（Triton kernel，200 条/任务）

| 任务 | M3 method (200) | M5 dual-pool (200) | M6 Triton (200) | M6 − M3 | M6 − M5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lcc | 61.24 | 61.06 | 61.06 | −0.18 | 0.00 |
| multi_news | 27.28 | 27.09 | 27.18 | −0.10 | +0.09 |
| qasper | 42.22 | 41.76 | 42.21 | −0.01 | +0.45 |
| qmsum | 21.47 | 21.38 | 21.39 | −0.08 | +0.01 |
| repobench-p | 52.87 | 52.96 | 52.91 | +0.04 | −0.05 |
| samsum | 43.61 | 43.72 | 43.70 | +0.09 | −0.02 |
| trec | 68.50 | 68.50 | 68.50 | 0.00 | 0.00 |
| triviaqa | 90.34 | 90.34 | 90.34 | 0.00 | 0.00 |
| **均值** | **50.941** | **50.851** | **50.911** | **−0.03** | **+0.06** |

#### 3.4 门禁现状与判读

- `profile_gpu_triton` 的 `claim_scope = segmented kernel prototype (Triton backend)`，`triton_measured=true`，`degradation=[]`；`kv_state_equivalence=true`（结构摘要一致；kernel 值摘要漂移为 fp16 传导预期）。
- `output_equivalence=false` 仅因为 `logical_dual_pool` 行 max logit diff=0.125 > 默认 tolerance 0.1；`segmented_kernel` 自身 0.078 通过，`kivi_default` 已排除。`speedup_requires_same_state=false` 为该失败的级联结果。下一步应改为 mean abs diff/top-1 一致率或调整 tolerance 后刷新报告。
- 结论：**Triton kernel 精度与任务指标已验证对齐（PPL 8×2048 与 LongBench 8×200），batch=1 decode 相对 M5 dual 有 1.16× 端到端收益、kernel attention section 快约 5.5×；但 batch>1/长序列尚未成立（正式 PPL 慢 1.70×），且仍慢于 dense/KIVI，峰值显存无收益。**

### 4. 待办（未完成）

- 修正 `output_equivalence` 指标/阈值并刷新 `profile_gpu_{torch,triton}`；增加重复计时取中位数降低 5–15% 抖动；
- Triton 优化：缓存/预分配 `KernelRowView` 索引与 FP/recent 缓冲（消除 49.4% 的 `index_maintenance`）；batch 维度进入 kernel grid（消除逐 row Python 循环，修复 batch=8 的 1.70× 慢）；
- 将 `finalize_step` 量化/滑出与 bit packing kernel 化（当前 `quantize_dequantize` 22.3%），并去掉 prototype 的 9 元组 dense cache 镜像后才有显存收益可谈；
- prefill 侧 `DualPoolCache.from_prefill`（prefill 约 67% quantize_dequantize）与 padding mask 支持；真实 KIVI 路径集成；必要时再评估 CUDA 实现。
