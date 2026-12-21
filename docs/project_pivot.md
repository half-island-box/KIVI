# 项目重心转换：从 decode 延迟量化到 FP 预算切分

> 状态日期：2026-12-08
> 适用分支：`sink_budget`
> 关联文档：`docs/kv_cache_sink_protection_roadmap.md`、`docs/m4_decode_policy.md`、`docs/sink_protection_results.md`、`docs/report_latex_content.md`

---

## 0. 一句话

项目重心由「层间异质的 sink 保护预算分配 + decode 期延迟量化」调整为：

> **固定 FP 预算下的 KV Cache 保护：模型级前缀检测、层间 sink 保护分配，以及近端残差窗与远端保护的预算切分。**

三支柱按证据强度排序：

| 支柱 | 现有证据 | 强度 |
| --- | --- | --- |
| 近端/远端预算切分 | 5.4% FP 配比的保护（PPL 7.0635）优于 40% FP 配比的残差窗（7.2044） | 强，但需任务侧复现 |
| 前缀先验 | 258 槽（fp=2+256）≈ 320 槽（fp=0）的 PPL 7.0635 | 强 |
| 层间异质分配 | 320 槽下 uniform 7.0626 vs method 7.0635（−0.0009） | 弱，降级为机制描述 |
| 在线 token 选择 | 相对随机/固定窗口 0.04–0.32 | 强，但接近已有工作 |

统一预算等式：

```text
B_l = fp（结构先验） + P_l（内容重要性） + R（时间近邻）
```

- `fp`：模型级常量，各层相同，由自动检测写入登记表；
- `P_l`：层间异质，`P_l ∝ A_l`；
- `R`：全局系统参数（`group_size` 的整数倍），各层相同。

---

## 1. 触发：M4 的三条实验证据

| 口径 | 决策是否真正生效 | dynamic vs static |
| --- | --- | --- |
| PPL（2048 decode） | 生效 | +0.002 ~ +0.011（略好，分辨率以下） |
| GSM8K（84 token） | V 侧不生效（128 步残差窗未走到） | p ≥ 0.25 |
| `multi_news`（200 条 × 3 窗口） | 完全生效 | 6/6 为负，均值 −0.23，配对 p=0.43，95% CI [−0.47, +0.01] |
| 观察窗 16/32/64 | — | 无系统性差异 |

机制层解释（详见 `docs/m4_decode_policy.md`）：

1. KIVI 的残差窗已经内置了 128 步的"延迟量化"，decode 新 token 在 128 步内始终以 FP 读取；
2. V 侧严格 128 步，GSM8K 平均输出 84 token，决策在 EOS 前不会生效；
3. K 侧是块量化（年龄 1–128 步），有一定作用面，但当前实现每层只有 `D_l=1` 个动态槽，而一次块 flush 会压掉 128 个 token；
4. 因此被检验的是一个"10% 预算、每层 1 槽"的削弱版本，且其理论上限本来就低（`all_prefill` 显示不保护 decode token 只损失 0.032 PPL）。

---

## 2. 旧框架的三个问题

1. **decode 延迟量化是一个独立机制主张**，负结果会直接否定主张本身，没有回旋余地。
2. **层间异质分配同样是弱证据**：`uniform_attention` 7.0626 vs `method` 7.0635，贡献 −0.0009；把它放在标题第一位容易被审稿人质疑。
3. **前缀是硬编码的模型假设**（Llama-3-Instruct 取 2），换模型或换模板即失效，不可移植。

---

## 3. 新框架：三段预算与四阶段流程

### 3.1 四阶段流程（定稿）

#### 阶段 1：离线校准（模型级，一次）

**做三件事**：

1. KIVI 网格校准（per-channel K / per-token V 的 scale、min）；
2. 逐位置注意力统计 → 层 sink 依赖 `A_l`（full / residual 两口径，由逐位置分数现算）；
3. **前缀自动检测**：对 `k = 1..K_max` 计算每层前缀质量 `c_l(k)`，取最小 k 使得满足 `c_l(k) ≥ τ` 的层数 `≥ θ·L`；检出值写为 `fp`。

**登记表**：key 为 `(model_id, template_hash, calibration_hash)`，value 含 `fp`、`prefix_token_ids`、证据曲线、`schema_version`。新模型默认 `fp = 0`；判据偏保守（低估只多花几个槽，高估每层白扔槽）。

**产物**：`A_l`、逐位置分数、登记表条目。

#### 阶段 2：层间预算分配（每次实验/部署配置一次）

```text
R        全局统一，group_size 的整数倍（如 128）
P_total  = B_total − L·(fp + R)
P_l      ∝ A_l，ΣP_l = P_total（最大余数，层间异质）
B_l      = fp + P_l + R
```

**相对原流程**：取消 `D_l`；`R` 从 decode 内部参数提升为预算项；`fp` 计入 `B_l`（原实现加在 `P_l` 之上）；跨模型比较固定 `B_l`。

#### 阶段 3：在线 prefill（每条序列）

1. 校验前缀：序列前 `fp` 个 token 与登记表一致才启用，否则降级 `fp = 0`；
2. 保护集合 = `[0, fp)` ∪ 在 `[fp, T − r_side)` 上按当前序列注意力选出的 top-`P_l`（E0 结论：`r_v = min(T,R)`，`r_k = T % R`）；
3. 写三段 cache：`QUANTIZED` / `PROTECTED` / `RECENT`。

**已接入（2026-12-08；2026-12-21 修正降级口径）**：`kivi_sink/prefix_runtime.py` 在 `enable_fake_quant` 保存的 `m2_base_options` 之上按 batch 重写每层选项。runner 从 `--prefix_registry` + `--a_l_json` 的 `prefix_detection.registry_identity`（或显式 `--prefix_key`）解析条目；batch 内所有序列的前 `fp` 个 token 都匹配才启用 `fp`，否则该 batch 降级为 0，并把释放出的 `fp` 个前缀槽均匀并入各层散落保护预算（`P_l' = P_l + fp`，`force_prefix=0`、`budget=fp+P_l` 保持不变），使每层 FP 预算 `B_l = fp + P_l + R` 在匹配与降级两种情况下相同。已接入 `m2_oracle.py`、`m3_matrix.py`、`m4_matrix.py`（PPL）、`benchmarks/gsm8k.py`、`m3_longbench.py` 与 `m4_longbench.py`（后者通过 `pred_long_bench.get_pred(pre_forward=...)` 在 `generate` 前逐样本校验）。plan 的 `force_prefix` 必须等于条目 `fp`，否则早失败，避免静默扩大预算。

**口径提醒**：PPL 语料按 `add_special_tokens=False` 分词，chat-template 条目（`fp=2`，BOS+header）在 WikiText PPL 上会校验失败并降级为 0；`no_template` 条目（`fp=1`，BOS）能匹配 GSM8K 这类带 BOS 的原始文本，但匹配不了无 BOS 的 PPL。降级是安全的（位置 0 重新进入候选，在线选择通常会重选，且 `B_l` 不变），但**不能用“混合了 prefix 校验”的结果去等价对照手工 `--force_prefix` 的旧数**。

**已定（E0，2026-12-08）**：按侧排除各自的预填残差窗。V 用 `r_v = min(T, R)`，K 用 `r_k = T % R`（`T < R` 时为 `T`；`T % R == 0` 时无残差窗）。选择区间为 `[fp, T − r_side)`。依据见 §5 的 E0 结果：静态冻结选择在 `R=128`、`T=512` 下有 **46.56%** 的保护槽落在 V 残差尾部；K 在 `T % R != 0` 时同样有 43–46% 落在其残差窗内。`T % R == 0` 时 K 的残差窗为空，区间退化为 `[fp, T)`，无需特判。

#### 阶段 4：decode（每步，回归 KIVI 原生）

1. 新 token 的 K/V 追加进残差窗；
2. 窗口到期按 KIVI 原生规则量化（K 块量化、V 每步滑出 1 个）；
3. 静态保护集合不变。

**相对原流程**：删除观察窗、动态槽、keep/quantize 决策与不可逆转换规则；M4 的 `decode_policy.py` / `dynamic_slots.py` 从主链路下线，M5 的 `DynamicOverlay` 通路停用。

### 3.2 新旧对照

| 阶段 | 原流程 | 新流程 |
| --- | --- | --- |
| 1 离线校准 | KIVI 网格 + `A_l` | + 前缀自动检测与登记 |
| 2 层间预算 | `P_l = S_l + D_l` | `B_l = fp + P_l + R`，取消 `D_l` |
| 3 在线 prefill | 在 `[fp, T)` 选 `P_l` 个 | 在 `[fp, T−R)` 选，前缀来自登记表 |
| 4 decode | 观察窗 + 动态槽 + 不可逆决策 | 回归 KIVI 原生残差窗，无决策 |

---

## 4. 分阶段改动计划（对齐 roadmap）

| roadmap 阶段 | 状态 | 新动作 |
| --- | --- | --- |
| M0 基线冻结 | 完成 | 无 |
| M1 统计与层分数 | 完成 | **增量**：校准产物增加逐位置分数与 `c_l(k)` 曲线 |
| M2 fake-quant 与预算 | 完成 | **增量**：计划 schema 改为 `(fp, R, P_l)`，取消 `D_l` |
| M3 主矩阵 | 完成 | 无（结果继续作为 prefill 保护主表） |
| M4 decode 延迟量化 | **收口** | 负结果归档，代码移出主链路 |
| **M4.5（新）** | 未开始 | 前缀登记表 + residual-aware 选择 + `(R, P)` 等字节实验 |
| M5 dual-pool cache | 完成 | 三段结构不变；`DynamicOverlay` 停用；账本分列 `R` 与 `P`；标准 GPU 验证通过（PPL +0.0015，LongBench −0.09） |
| M6 kernel 原型 | 实现完成并通过 GPU 验证（Triton 精度/LongBench 对齐；性能优化待做） | 新增 section profiler 与 compact fused decode kernel（`decode_kernel` 默认关闭；torch reference + Triton），未改变精度链路 |

### 4.1 M4.5 的具体工作项

| # | 工作项 | 产物 |
| --- | --- | --- |
| 1 | `kivi_sink/prefix_registry.py`：登记表读写、token id 校验、schema 版本 —— **已完成** | 新模块 + 单测 |
| 2 | 校准侧 `detect_prefix()`：`c_l(k)` 曲线 + 阈值判定 + 证据记录 —— **已完成**（现有 Llama 校准分数检出 `fp=2`，29/32 层支持） | `docs/m1_sink_calibration.md` 增补 |
| 3 | `build_plan` 支持 `(fp, R, P_l)`，导出 `B_l` —— **已完成**（schema v2，v1 自动迁移） | `kivi_sink/allocation.py` |
| 4 | 选择区间改为 `[fp, T−r_side)` —— **已完成**（`residual_side="v"`，可切 `k`/`none`） | `kivi_sink/selection.py` |
| 5 | M4 代码下线：`bench/m4.py` 模式表收缩为静态族；`decode_policy` / `dynamic_slots` 停止引用 —— **已完成** | 代码清理 |
| 6 | `scripts/prefix_overlap.py`：保护槽与残差尾部重叠诊断（E0）—— **已完成** | 新脚本 + 单测 |
| 7 | 等字节实验 runner：`(R, P)` 网格 | `scripts/m2_oracle.py` 复用 |

### 4.2 受影响文件清单

```text
新增  kivi_sink/prefix_registry.py
新增  scripts/prefix_overlap.py
修改  kivi_sink/bench/calibration.py       # c_l(k) 曲线 + detect_prefix
修改  kivi_sink/allocation.py              # B_l = fp + P_l + R, 取消 D_l
修改  kivi_sink/selection.py               # eligible 上界 T - r_side
修改  kivi_sink/bench/m4.py                # 模式表收缩
修改  kivi_sink/memory_accounting.py       # R 与 P 分列
停用  kivi_sink/decode_policy.py
停用  kivi_sink/dynamic_slots.py
停用  kivi_sink/dual_pool_cache.py:DynamicOverlay
```

---

## 5. 要补跑的 bench

### E0：保护槽与残差尾部重叠诊断（CPU，离线）

**目的**：量化"保护槽落在残差尾部"的比例，决定阶段 3 是否需要按 K/V 分侧排除。

**做法**：新增 `scripts/prefix_overlap.py`。`runs.jsonl` 实际只记录 selection 模式、不落逐 token 索引，因此脚本读取静态冻结索引（唯一持久化的真实选择）或由逐位置分数 + plan 重建在线选择，再按 `T`、`R` 统计：

```text
overlap_ratio = |protected ∩ [T−R, T)| / |protected|
```

**判读**：V 侧重叠比例若 > 5%，则阶段 3 应排除尾部；K 侧重叠是否处理取决于 `T % R` 的分布。

**成本**：小时级，无需 GPU。

#### E0 结果（2026-12-08）

`scripts/prefix_overlap.py` 已落地（`tests/test_prefix_overlap.py` 覆盖几何、静态回填与判据）。现有 `runs.jsonl` 只记录 selection 模式、不落逐 token 索引，因此以两个可离线复现的来源诊断：

1. **静态冻结索引**（`results/sink/m3/plans/static_selection.json`，`force_prefix=0`、320 槽、`T=512`，由 `query_fraction=0.25` 的真实 attention 选择冻结）——这是唯一持久化的真实选择索引；
2. **在线选择仿真**（`llama31_both_prefix2.npz` 的逐位置分数 + plan，按 `top-P_l` 重建）。

`T=512`、每层 320 槽合计，V 侧残差窗重叠：

| 来源 | R=32 | R=64 | R=128 | R=256 |
| --- | ---: | ---: | ---: | ---: |
| 静态冻结索引（qf=0.25） | 0.31% | 3.44% | **46.56%** | 68.75% |
| 在线仿真（qf=1.0 分数） | 0.00% | 0.00% | 0.73% | 6.79% |

在线仿真在 `R=128` 给出 0.73%，与静态索引的 46.56% 相差两个数量级。原因是保存的逐位置分数用 `query_fraction=1.0` 聚合（全部 query 平均，早期位置占主导），而实际 runner 用 `query_fraction=0.25`（只看最后 25% query，近端 token 权重高）。逐层统计支持静态索引这一侧：`R=128` 时 32/32 层都有尾部重叠，中位数 **50%**、最大 83.33%，且前几层最高；冻结位置在 `[384,448)` 一带堆积了 138/320 槽。因此**以静态索引为准，qf=1.0 仿真只应作为下界参考**。

K 侧按 `r_k = T % R` 扫描（静态索引，`R=128`）：

| T | 320 | 384 | 448 | 480 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `r_k = T % R` | 64 | 0 | 64 | 96 | 0 |
| K 重叠比例 | 5.00% | 0.00% | 43.12% | 46.25% | 0.00% |

**结论**：阶段 3 必须按侧排除预填残差窗——V 用 `[fp, T−R)`，K 用 `[fp, T−(T%R))`（`T%R==0` 时即 `[fp, T)`）。若不做排除，`R=128` 下约一半的 V 保护槽是白花的；K 在 `T` 非 `R` 整数倍时同样浪费 43–46%。产物：`results/sink/m45/e0/overlap_{method,prefix256,static,...}.json|md`。

> 注：该结论来自 fake-quant 逻辑槽计数与单条校准序列的冻结索引，任务侧收益仍需 E2/E4 的真实 PPL/LongBench 复现；`R` 同时改变 K 的块量化粒度（§6.1），等字节比较时需说明。

### E1：前缀检测回归（CPU/小 GPU）

| 用例 | 期望 |
| --- | --- |
| Llama-3.1-8B-Instruct 默认模板 | 检出 `fp = 2`，与手工 `fp=2` 的 PPL 一致（7.0635） |
| 去掉 BOS / 无 chat template | 检出 `fp = 0` 或 1 |
| 带 system prompt 的模板 | 重新检测，验证 key 必须包含 template hash |
| 校准样本 10 次 bootstrap | 检出长度稳定 |

**状态（2026-12-08）：GPU 回归完成，全部通过。**
校准新增 `--no-special-tokens`、`--system-prompt`、`--prefix-bootstrap`；`scripts/e1_prefix_regression.py` 汇总四个用例，检查 `fp`、bootstrap 稳定性、`prefix_token_ids` 与登记表 key 互异。GPU 结果（Llama-3.1-8B-Instruct，512×8 样本，1000 次 bootstrap）：

| 用例 | 检出 `fp` | 支持层（k=1..4） | bootstrap 分布 | registry key |
| --- | ---: | --- | --- | --- |
| default（chat template） | 2 | 0 / 29 / 29 / 29 | `{2: 1000}` | `a6abe0f4…` |
| no_template | 1 | 26 / 26 / 26 / 27 | `{1: 1000}` | `7123980a…` |
| no_bos（`--no-special-tokens`） | 1 | 25 / 25 / 25 / 26 | `{1: 1000}` | `5db2c192…` |
| system prompt | 2 | 0 / 29 / 29 / 29 | `{2: 1000}` | `f6315f07…` |

判读：

- **默认模板检出 `fp=2`**，与离线分数一致（`k=1` 在 32 层全部低于 τ=0.5，`k=2` 有 29/32 层支持）；1000 次重采样没有一次改变结论。
- **去掉模板后 `fp` 降到 1**：第二个保护槽是 chat header 的 `<|start_header_id|>`，不是模型级 sink，说明 `fp` 是“模型 + 模板”的属性而非模型常数。
- **去掉 BOS 仍是 `fp=1`，不是 0**：第一个内容 token 本身就是 sink（25/32 层支持 `k=1`）。因此“无模板即 `fp=0`”不成立；登记表对未知模板的默认值仍可保守取 0（每层少保护 1 个槽，在线选择通常能把它重新选出来），但检测器在裸文本上会给出 1。
- **system prompt 仍是 `fp=2`，但 key 改变**：前两个 token 仍是 BOS + header，检测值不变；`template_hash` 把 system prompt 纳入 key，旧条目不会静默复用，E1 的 4/4 互异断言通过。
- bootstrap 稳定性只覆盖“同一校准集的抽样波动”（8 个 narrativeqa 样本），不覆盖换数据集/换任务的波动；论文里不宜把它表述为跨校准集稳定。
- **未直接测 PPL 7.0635 对照**：检出 `fp=2` 且前缀 token id 与手工 `fp=2` 一致，构造出的 plan 相同，因此该行可等价沿用；若要显式记录，需在 GPU 上用同一 plan 重跑一行 `combined_static`。
- **登记表已接入在线 prefill（阶段 3）**：`prefix_runtime.py` 按 batch 校验前 `fp` 个 token，全匹配才启用、否则降级 0 并把 `fp` 个前缀槽均匀并入 `P_l`（保持 `B_l` 不变）；m2/m3/m4 PPL、GSM8K 与 m3/m4 LongBench 已接入。GSM8K 等价验证：manual fp=1 与 registry 的 `combined_static` 均为 77.0%，registry 200/200 匹配、0 降级。

### E2：`(R, P)` 等字节扫描（GPU，主实验）

**目的**：固定 `B_l`，回答"近端还是远端更值得花字节"。

**配置**：`B_l ∈ {32, 64, 128}`，每档按 `R + P_l = B_l` 切分（`R` 为 32 的倍数）：

| B_l | 切分（R, P_l） |
| --- | --- |
| 128 | (128,0) (96,32) (64,64) (32,96) (0→32 近似,128) |
| 64 | (64,0) (32,32) (0→32,64) |
| 32 | (32,0) (0→32,32) |

**实现（2026-12-09）**：`kivi_sink/bench/e2.py` 定义网格与汇总，`scripts/e2_equal_byte.py` 串行跑完整网格并输出 `summary.{json,csv,md}`。

- 默认 `--allocations uniform`：每层 `P_l` 精确相等，`B_l = R + P_l` 严格成立，是干净的等字节对照；
- `--allocations attention` 可额外跑主方法的 `A_l` 分配，此时每层 `B_l` 有异质性，汇总会报告 `B_actual` 的 min–max；
- `R=0` 用 `R=32` 近似，实际 `B_l` 会多出 32 槽（`approx_zero_r`），汇总中标出并**排除在趋势判定之外**，不把它当作等字节点；
- `--summarize_only` 可离线重算汇总；每个 cell 的 JSON 保留在 `out_dir/b{B}_r{R}_p{P}_{alloc}.json`。

```bash
# 主曲线：uniform，10 个 cell，串行
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/e2_equal_byte.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --allocations uniform --budgets 32,64,128 \
    --out_dir results/sink/m45/e2 > logs/e2_grid.log 2>&1 &

# 可选：同时跑主方法的 attention 分配（20 个 cell）
# --allocations uniform,attention
```

> `total_budget` 是模型级 `P_total = L · P_l`（`L=32`），脚本自动换算；`R` 不计入该参数。

**判读**：对每个 `B_l` 画精确等字节点（排除 `R=0` 近似）的 PPL–R 曲线；若极小值落在中间 `R`，说明存在最优切分；若单调偏向 `R=B_l`（全部给残差窗），说明远端保护不值得；若偏向最小 `R`，说明残差窗不值得。`summary.md` 的 `Best split per B_l` 会给出 `residual_favoured` / `protection_favoured` / `interior_optimum`。

#### E2 结果（2026-12-09）

10 个 `uniform` cell，GPU 串行约 59 分钟（prefill 512 + decode 2048 × 8 窗口 = 16384 token）。同一 harness 的参照行：fp16 **6.9165**、KIVI 2-bit `R=1024` **7.2044**。

| `B_l` | 精确等字节最优点 | PPL | 全残差 (`R=B_l`) | 同字节改善 |
| ---: | --- | ---: | ---: | ---: |
| 32 | (R=32, P_l=0) | 7.4636 | 7.4636 | — |
| 64 | (R=32, P_l=32) | 7.1115 | 7.4187 | −0.3071 |
| 128 | (R=96, P_l=32) | 7.0611 | 7.4027 | −0.3416 |

- **等字节重分配有稳定收益**：`B_l=64/128` 分别降低 0.307/0.342 PPL，约恢复 `R=128 → fp16` 差距的 63%/70%；两者都优于 8× 字节的 `R=1024`（7.2044），分别好 0.093/0.143。
- **最小可用预算约 64 token/层**：32 token/层（7.4636）仍不如 `R=1024`；64 token/层即可反超。
- **`B_l=128` 的“内部最优”很平**：`(96,32)` 与 `(64,64)` 只差 0.0045；`(32,96)` 退化到 7.1136，说明 `R` 不宜压到 32（同时也改变 K 分块量化粒度）。三个 `R=0` 近似点（实际多 32 槽）按口径排除在趋势之外。
- **与主方法对齐**：主方法（`R=128` + 320 槽）7.0635 与 E2 最优点 7.0611 持平。在约 130 FP token/层附近 PPL 已饱和，继续增加保护槽的边际收益很小。
- **局限**：只跑了 `uniform` 分配（`--allocations attention` 未跑）；单 PPL 语料、单 seed；`R` 同时改变 K 的块量化粒度，等字节比较混杂了“FP 占比”与“块大小”两个因素。

产物：`results/sink/m45/e2/summary.{json,csv,md}` 与 10 个 cell JSON。

### E3：`R=32` 端点（近似"即时量化"）

`R` 必须是 `group_size=32` 的整数倍，`R=32` 是可运行的最小值，用于近似"新 token 立即量化"。若要真正的 `R=0`，需改 `_update_decode_cache` 的分支，作为可选扩展。

### E4：长残差窗任务侧对照（GPU，一次）

**实现（2026-12-09）**：`scripts/e4_residual_window.py --run` 会跑 `R=1024, kivi_default` 的 `multi_news` 预测、调用 `eval_long_bench.py` 评分，并与已有的 M3 保护行（`R=128 + 320`，27.28）做逐样本 Rouge-L 配对比较（bootstrap CI、胜负、符号检验），输出 `results/sink/m45/e4/summary.{json,md}`。

```bash
# 大残差窗参照；脚本内部串行：m4_longbench -> eval -> 配对汇总
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/e4_residual_window.py --run \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 2 --k_bits 2 --v_bits 2 --residual_length 1024 \
    --out_dir results/sink/m45/lb_r1024 \
    > logs/e4_r1024.log 2>&1 &

# CPU：已有预测时只重算配对比较
python scripts/e4_residual_window.py \
    --protected_pred pred/<m3-method run>/multi_news.jsonl \
    --residual_pred pred/<m45-r1024 run>/multi_news.jsonl
```

**注意这不是等字节比较**：对照行的残差窗是保护行的 8 倍（1024 vs 128；按每层总 FP token 算为 1024 vs 138 ≈ 7.4×）；E4 检验的是“把近端预算加到 8 倍，能否超过远端保护”。判读：若保护在配对检验中仍然不输（`mean Δ >= -margin` 且 CI 下界不越界），则“salience 优于 recency”在任务指标上成立。

#### E4 结果（2026-12-10）

`multi_news` 200 条、`max_length=4096`。`R=1024` 残差行由 `--run` 产出（27.06）；保护行有两种：`m3-method`（12-04 预测，`R=128` + 320 槽，`fp=0`）27.28，登记表 `combined_static`（12-10 预测，`fp=2` + 256 散落槽 = 320 槽）27.01。逐样本 Rouge-L 配对（bootstrap 10000、95% CI）：

| 比较 | mean Δ | 95% CI | 胜/负/平 | 符号检验 `p` |
| --- | ---: | --- | --- | ---: |
| 保护（m3）− `R=1024` | +0.21 | [−0.25, +0.67] | 95/105/0 | 0.525 |
| 保护（registry）− `R=1024` | −0.05 | [−0.55, +0.46] | 94/106/0 | 0.437 |
| 保护（m3）− 纯 `R=128` | +0.64 | [+0.24, +1.04] | 123/77/0 | 0.001 |
| `R=1024` − 纯 `R=128` | +0.43 | [+0.01, +0.84] | 111/89/0 | 0.137 |

按原始输入长度分桶（保护 m3 − `R=1024`）：`<512` n=6 −0.58；`512–1024` n=27 +0.65；`1024–2048` n=92 −0.10；`2048–4096` n=61 +0.50；`>4096`（截断到 4096）n=14 +0.57。单桶 CI 均跨 0，只有整体配对支持“平手”。

判读：

- **点估计成立**：8×（实际 7.4×）残差窗没有超过保护；保护相对纯 `R=128` 的 +0.64 是显著的（`p=0.001`）。
- **严格非劣未通过**：默认 `margin=0` 要求 CI 下界 ≥ 0，实测下界为 −0.25 / −0.55。若预先登记 `margin=1.0` Rouge-L，两行都通过；否则需要补任务/样本。这是 E4 门禁唯一待定口径。
- **短样本偏向残差窗**：33/200 条样本 <1024 token，`R=1024` 在这些样本的 prefill 上全部保留 FP（接近 16-bit），保护行的总账被这部分样本拉平；长上下文桶的点估计为正，但单桶样本量不足。
- **`m3-method` 行早于 E0 的按侧排除修复（12-08）**：在 `R=128`、`T=512` 下约 46.56% 的 V 保护槽与残差尾重叠，因此该行对保护偏保守；登记表行是修复后代码，结论不依赖旧行。
- **单任务限制**：目前只有 `multi_news` 一个任务，不能外推到全部 LongBench。

产物：`results/sink/m45/lb_r1024/longbench.json`、对应的 `pred/` 预测、`results/sink/m45/e4/summary.{json,md}`。

### E5：M5 兼容性回归（CPU）

在 `scripts/m5_validate.py` 中增加 `--residual-lengths` 扫描（32/128/256），确认三段 partition、分段 attention 与账本在 `R` 变化时仍然一致；同时确认 `DynamicOverlay` 停用后数值不变。

**结果（2026-12-10）**：`--residual-lengths 32,128,256 --seq-len 512 --steps 300 --budget 32` 三档全部通过。prefill 误差为 0，decode 最大绝对误差 `7.5e-8`；每档 `quant + fp + recent == length`、`fp + quant + metadata == total`，零容量 `DynamicOverlay` 与 `dynamic=None` 的四段读出逐元素相同。长度 812 时 K 最近窗为 `length % R`（12/44/44），V 为 `min(length, R)`（32/128/256）。产物：`results/sink/m5/e5_residual_scan.json`、`tests/test_m5_validate.py`。

### M5：标准口径 GPU 验证（2026-12-10）

`results/sink/m5/standard/`；Llama-3.1-8B-Instruct，2-bit，group 32，`R=128`，`fp=0`，`B=320`，plan `de3a3ab60a7b89ac`。

- **PPL（8×2048）**：同 plan、同代码，只差 `dual_pool` → dense **7.05423** vs dual **7.05570**，Δ **+0.00147（+0.02%）**；距 fp16（6.9165）为 0.13776 / 0.13923；耗时 378.6 s vs 939.1 s（2.48×，纯 PyTorch 原型开销）。
- **当前 dense 基准为 7.0542**，比 M3 记录的 7.0635 低 0.0093：同 plan 下差异来自 12-08 之后的 residual-aware 选择区间修复（M3 的 `selection_offset=2` 对 attention 模式不生效）。
- **LongBench（200 条/任务）**：M5 dual 均值 **50.85** vs `m3-method` 前 200 条 **50.94**，Δ **−0.09**；1600 条逐样本配对 Δ −0.090，95% CI [−0.221, +0.023]，胜/负/平 95/119/1386，符号检验 `p=0.116`；仅 `multi_news` 名义 `p=0.040`（多重比较后不稳健）。`m3-method` 为 12-04 旧代码，纯 dual-pool 对齐证据仍是上面的 PPL on/off。
- **账本**：`protected_fp_bytes = 10.49 MB`（= `metadata.protected_bytes_total × 8`）、`recent_fp_bytes = 133.69 MB`、`quant_codes = 1.27 GB`（uint8 未打包）、`metadata = 14.94 MB`，合计 `1.59 GB`；`effective_bits_per_token ≈ 19,389` vs fp16 32,768（约 59%）。9 元组 dense cache 仍同时维护，不能据此声称显存节省。
- **待补**：当前代码的 200 条 LongBench dual-off 对照（隔离代码版本）；>2k decode 稳定性与显存增长曲线。

产物：`results/sink/m5/standard/`、`pred/Meta-Llama-3.1-8B-Instruct_m5-dual-method-200_4096_2bits_group32_residual128/`。

---

### M6：Profiling 与 fused decode kernel 原型（2026-12-16/17）

`kivi_sink/profiling.py` 提供按 `prefill`/`decode` 分 phase 的 section profiler（attention / score_update / index_maintenance / quantize_dequantize / 派生 python_overhead）。`scripts/m6_profile.py` 对每个 control 先跑未挂 profiler 的 timing pass（latency、tokens/s、CUDA peak memory、输出差与 `DualPoolCache` 结构 state digest），再跑 separate profiling pass（避免 CUDA sync 放大延迟）。`kivi_sink/kernel_attention.py` 的 `KernelRowView` 直接从 M5 compact 存储构造联合 FP 段与 quant 段，不重建长度 `T` 的稠密读张量；torch 分块 reference 与 M5 `segmented_attention` 数值对齐；`kivi_sink/triton_segmented.py` 提供 GPU Triton decode kernel（可选 import）。`LayerOptions.decode_kernel` 默认 `None`，`--decode_kernel` 已接入 PPL/LongBench runner（需配合 `--dual_pool`）。

- **CPU 合成**（`results/sink/m6/profile_cpu.md`）：dense 0.298 / dual-pool 0.795 / torch reference 1.129 ms/step；输出差 `2.2e-8`，双池 final state digest 相同；decode 热点 dense/dual 为 `quantize_dequantize`（53.8%/63.6%），torch reference 为 `attention`（71.8%）。
- **GPU profiling**（`profile_gpu_triton` 同轮，batch=1，warmup=16）：kivi 79.4 / dense 92.0 / logical dual 182.9 / Triton **157.6 ms/step**（1.16× vs dual，0.58× vs dense；峰值 15.47 GB；max logit diff 0.078，结构 KV 状态一致）。Triton decode 热点为 `index_maintenance` **49.4%（110.7 ms/step）**，`attention` 仅 **7.1%（15.9 ms/step）**（相对 dual 87.0 ms/step 约 5.5×），`quantize_dequantize` 22.3%，`python_overhead` 21.2%；torch reference 为 457.1 ms/step。
- **精度**：正式 PPL（8×2048）Triton 7.05134 vs M5 dense 7.05423 / dual 7.05570（−0.041% / −0.062%，距 fp16 0.13487），逻辑账本 1,587,705,856 B 逐字节一致；LongBench（8 任务 ×200 条）均值 50.911 vs M5 dual 50.851 / M3 200 条 50.941。
- **性能边界**：batch=1 Triton 快于 M5 dual 1.16×，但 batch=8 正式 PPL 因逐 row Python 循环慢 1.70×（1591.9 s vs 939.1 s），且仍慢于 dense/KIVI；峰值显存 15.35–15.52 GB 由权重主导（9 元组 dense cache 仍维护），无显存收益声明。
- **门禁**：`profile_gpu_triton` 已升级 `claim_scope=segmented kernel prototype (Triton backend)`、`degradation=[]`、`kv_state_equivalence=true`；`output_equivalence=false` 仅因 `logical_dual_pool` max logit diff=0.125 > 默认 0.1（kernel 行 0.078 通过），需改指标/阈值后刷新。
- **后续（详见 roadmap M6 后续工作）**：缓存/预分配 `KernelRowView` 索引与缓冲消除 `index_maintenance`；batch 进入 kernel grid 修复 batch=8；kernel 化 `finalize_step` 量化与 bit packing；去掉 dense cache 镜像；padding mask/prefill 支持与真实 KIVI 路径集成；必要时再评估 CUDA。详见 `docs/m6_kernel_profiling.md`。

## 5.1 推荐执行顺序与门禁

| # | 动作 | 依赖 | 门禁（通过条件） |
| --- | --- | --- | --- |
| 1 | E0 重叠诊断 | `scripts/prefix_overlap.py`（已实现） | **完成**：`R=128` 下 V 侧 46.56% 重叠 → 阶段 3 按侧排除 |
| 2 | 代码改造 1–5（登记表、schema、选择区间、M4 下线） | 无 | **完成**：400 CPU 单测全绿；`build_plan` 输出 `(fp, R, P_l, B_l)`；M4 decode 路径已下线 |
| 2b | 阶段 3 在线接入（registry 校验 + 降级） | 2 | **完成**：`prefix_runtime.py` 接入 m2/m3/m4 PPL、GSM8K 与 m3/m4 LongBench；batch 全匹配才启用 `fp`，否则降级 0 且前缀槽均匀并入 `P_l`、`B_l` 不变；GSM8K 等价验证 77.0% vs 77.0%、0 降级 |
| 3 | E1 前缀检测回归 | 代码改造 2 | **完成**：默认检出 2；去模板/去 BOS 均检出 1（最低档）；4/4 key 互异；bootstrap 1000/1000 |
| 4 | E2 `(R, P)` 等字节（GPU；`scripts/e2_equal_byte.py` 已实现，默认 uniform） | 无 | **完成（2026-12-09）**：B=64/128 等字节改善 0.307/0.342；64 token/层即反超 `R=1024`；B=128 内部最优很平 |
| 5 | E4 长任务对照（GPU） | 无 | **点估计完成（2026-12-10）**：`R=1024` 未超过保护（+0.21 / −0.05，符号检验不显著）；严格 margin=0 非劣未通过，需登记 margin（建议 1.0）或补样本 |
| 6 | M5 对齐 + E5 + **M5 的标准口径 GPU 验证** | 代码改造 5 | **完成（2026-12-10）**：同 plan PPL dual 7.0557 vs dense 7.0542（+0.0015，0.02%）；LongBench 200 条均值 50.85 vs 50.94（−0.09，CI 跨 0）；账本分列 `R`/`P`；E5 `R` 扫描通过 |
| 7 | **M6** kernel 原型 | 6 | **原型完成并通过 GPU 验证（2026-12-16/17）**：Triton PPL 7.05134 vs dense 7.05423 / dual 7.05570，LongBench 8×200 均值 50.911 vs M5 dual 50.851；`profile_gpu_triton` 显示 kernel attention 段 15.9 vs dual 87.0 ms/step（约 5.5×），batch=1 端到端快 1.16×；热点转移到 `index_maintenance` 49.4%，batch=8 正式 PPL 慢 1.70×；门禁 metric 修正与后续优化见 roadmap M6 后续工作 |

要点：

- M6 的原型与 GPU 验证已于 2026-12-16/17 补齐（PPL、LongBench、Triton profiling）；但 9 元组 dense cache 仍同时维护，显存结论只能按逻辑账本口径表述，性能加速目前只在 batch=1 相对 M5 dual 成立（1.16×），batch>1 与端到端系统收益待后续优化。
- E2 与代码改造可以并行：`scripts/m2_oracle.py` 直接消费 `plan.P`，不创建 decode policy（`--eta` 对其无影响），因此今天就能跑，不需要等 schema 改造。
- `--total_budget` 是全模型合计，`P_l = total_budget / L`；例如 `P_l=64` → `--total_budget 2048`。`R` 不计入该参数。
- E4 的 `R=1024` 参照行用 `--modes kivi_default`（无 plan），与已测的 `R=128 + 320` 保护行（27.28）对比。

---

## 6. 口径与风险

1. **`R` 不只改 FP 覆盖，还改 K 的分块量化粒度**（每 `R` 个 token 一整块）。等字节比较混杂了"FP 占比"与"块大小"两个因素，论文中必须说明，或增加固定块大小的控制实验。
2. **`R` 必须为 `group_size` 的整数倍**，`R=0` 需要改代码。
3. **所有精度结论仍来自 fake-quant 仿真**，显存与延迟声明要等 M5/M6；`B_l` 是逻辑槽计数，不是真实显存占用。
4. **层间异质分配不作为主卖点**，除非 E2/紧预算实验显示其在 `P_l` 很小时重新变得显著。
5. **前缀登记表必须带模板与校准集哈希**，否则换模板会静默复用错误前缀。
