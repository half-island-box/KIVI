# M2：Fake-quant 保护与层间预算分配

> 对应路线图：`docs/kv_cache_sink_protection_roadmap.md` 的 M2。
> 状态日期：2026-11-27。CPU 可验证部分已完成；真实模型 PPL / oracle 收益待 GPU。

---

## 1. 范围与边界

M2 回答的是“**保护算法值不值得做**”，不是“能省多少显存 / 快多少”。

- 不修改 `models/`、`quant/`、CUDA kernel，也不放宽 `use_flash=True` 断言；
- 用纯 PyTorch 的 fake-quant 复现 KIVI 的 **量化数值**与 **prefill/decode 缓存调度**，但保留一份 FP 缓存，因此没有显存和速度收益；
- 不接入 LongBench：M2 的 oracle bench 是 decode-based PPL；LongBench 主矩阵在 M3；
- 不实现 decode 期动态槽位替换：`D_l` 只做预算拆分与序列化，在线替换留到 M3/M4。

## 2. 架构

```mermaid
flowchart TD
    subgraph CAL["校准（独立、与评测集隔离）"]
        M1["M1 calibration JSON<br/>full / residual A_l"] --> SCORES
        CALTEXT["narrativeqa / --calibration-jsonl"] --> MEAS["kivi_sink.bench.measure<br/>prototype prefill"]
        MEAS --> SCORES["A_l（top-M mass）<br/>E_l（K/V 重构误差）"]
    end

    subgraph PLAN["离线预算（kivi_sink.allocation / config）"]
        SCORES --> ALLOC["最大余数分配 P_l<br/>uniform/random/reverse/<br/>attention/quant_error/combined"]
        ALLOC --> SPLIT["S_l + D_l，force_prefix 独立记账"]
        SPLIT --> PLANJSON["budget plan JSON"]
    end

    subgraph RUN["在线 prefill（kivi_sink.prototype）"]
        PLANJSON --> OPTIONS["每层 LayerOptions<br/>budget = force_prefix + P_l"]
        OPTIONS --> PATCH["enable_fake_quant<br/>patch self_attn.forward"]
        PATCH --> SELECT["kivi_sink.selection<br/>attention/oracle/key_norm/random/first/fixed_window<br/>固定前缀 + top-S 残差 / 固定窗口"]
        SELECT --> CACHE["fake-quant cache<br/>K per-channel / V per-token<br/>protected tokens 保持 FP"]
        CACHE --> ATTN["普通 attention（matmul）"]
    end

    subgraph EVAL["评测（scripts/m2_oracle.py）"]
        ATTN --> PPL["decode-based WikiText PPL<br/>baseline / 各策略 / all_prefill"]
        PPL --> OUT["JSON：plans + A_l/E_l + PPL + delta"]
    end

    KERNEL["真实 KIVI + kivi_gemv（M2 不改）"]
    ATTN -. "数值参照，后续 kernel 对齐" .-> KERNEL
```

读图要点：

- **A_l/E_l 的来源**：A_l 用 prototype 的 prefill 注意力（全 FP，等价于 exact）；E_l 用同一份 K/V 的 fake-quant 重构误差。两者都在 `kivi_sink.bench.measure` 中一次 prefill 得到。
- **预算**：`P_l` 只含可自由分配的动态槽位；`force_prefix`（Llama-3-Instruct 取 2）每层固定保护，不计入 `P_l`；`R` 是 recent FP window，不占 `P_l` 但计入 FP byte。
- **在线选择**：prefill 时按当前序列分数选 top-S；`oracle` 用 `attention × per-token quant error`，是保护目标本身的上界；`key_norm` 是 flash-compatible proxy，属于 **proxy 模式**的方法，只作诊断、**永不作为对照组**（proxy 模式后续会优化，现有 key_norm 数据属于旧版 proxy）；`fixed_window` 不读分数，32 层统一保护同一段连续位置，用作“层间统一固定 token”对照。
- **数值契约**：fake-quant 的 K/V 与 `quant/new_pack.py` 的 pack/unpack 对齐（Triton 环境下的测试直接比较），attention 用普通 matmul，因此与 fused GEMV 只在累加顺序/dtype 上有小偏差。

## 3. 模块

| 文件 | 作用 |
|---|---|
| `kivi_sink/fake_quant.py` | K per-channel / V per-token 的 quantize→dequantize；scale-preserving token 保护；E_l 计算 |
| `kivi_sink/config.py` | `BudgetPlan`（P/S/D/R/force_prefix/eta/lambda）校验与 JSON 序列化；FP byte 预算 |
| `kivi_sink/allocation.py` | 最大余数分配；uniform/random/reverse/attention/quant_error/combined；S/D 拆分 |
| `kivi_sink/selection.py` | 固定前缀 + 残差 top-S；attention/oracle/key_norm/random/first/fixed_window |
| `kivi_sink/prototype.py` | fake-quant attention forward、缓存调度、可 patch 的 `enable_fake_quant` |
| `kivi_sink/bench/measure.py` | 从 prototype prefill 提取 A_l / E_l |
| `scripts/m2_oracle.py` | 组装 plan、patch 模型、跑 PPL、输出 JSON |

## 4. 量化与保护语义

- K：`key.transpose(2,3)` 后按 token 维分组，`scale=(max-min)/(2^bits-1)`，`round((x-min)/scale)`；与 `quant_and_pack_kcache` 一致。
- V：沿 `head_dim` 分组，与 `quant_and_pack_vcache` 一致。
- **scale-preserving protection**：先按全量 token 算 scale/min，非保护 token 用 fake-quant 值，保护 token 直接覆盖为原始 FP。这样“保护哪些 token”和“非保护 token 的量化网格”解耦。
- 常数分组（scale=0）返回 `mn`，不传播 NaN；这是 Python 侧的数值稳定处理，KIVI 的 Triton 路径不会遇到（post-RoPE K 组非常数）。
- decode 调度：K 的 FP 窗口攒满 `residual_length` 后整块量化；V 每步把最老的一个 token 量化并滑出。与 `models/llama_kivi.py` 的 `LlamaFlashAttention_KIVI` 一致。

## 5. 预算口径

```text
P_l = S_l + D_l                 # 可自由分配的槽位
每层保护 token 数 = force_prefix + P_l
FP byte = Σ_l (force_prefix + S_l + D_l + R) × (K_token_bytes + V_token_bytes)
```

- `force_prefix` 是强制项，不参与 `P_l ∝ L_l`，避免把预算浪费在必然保护的 token 上；
- `eta` 把 `P_l` 拆成 `S_l`、`D_l`（默认 `D_l = max(1, round(eta·P_l))`）；
- `combined` 默认把 A_l、E_l 先归一化到层均值 1，再算 `A_l(1+λE_l)`，使 λ 与校准集尺度无关；`--no_normalize_components` 使用原始设计公式；
- 所有策略的 `ΣP_l` 相同，且 `force_prefix`、`R` 固定，因此 FP byte 预算相同。

## 6. 验证命令

### 6.1 CPU（无需模型 / GPU）

```bash
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v     # 154 项

# 只构建预算方案，不加载模型（需要 a_l/e_l 或 --num_layers）
python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --plans_only --num_layers 32 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --e_l_json results/sink/m2/llama31_e_l.json \
    --total_budget 256 --force_prefix 2 \
    --configs baseline,uniform,attention,quant_error,combined \
    --json_out results/sink/m2/plans.json \
    --plan_out results/sink/m2/plan
```

### 6.2 GPU（真实模型，nohup 保持 ssh 断开后继续）

```bash
mkdir -p logs

# 快速 go/no-go：4 个窗口、512 prefill + 512 decode
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 512 --windows 4 \
    --total_budget 256 --force_prefix 2 --selection attention \
    --configs baseline,uniform,random,reverse,attention,all_prefill \
    --json_out results/sink/m2/llama31_oracle_smoke.json \
    > logs/m2_oracle_smoke.log 2>&1 &

# 正式口径：8 个窗口、2048 decode
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 --selection attention \
    --configs baseline,uniform,random,reverse,attention,quant_error,combined \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_oracle.json \
    > logs/m2_oracle.log 2>&1 &

# token 选择规则对比：--selection 是全局开关，不是 --configs 的一项
# （oracle = attention × per-token quant error；key_norm = flash-compatible proxy）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 \
    --configs attention --selection oracle \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_oracle_selection.json \
    > logs/m2_oracle_selection.log 2>&1 &

# 层间统一固定窗口对照：32 层都保护绝对位置 [2, 12)，320 槽，不用 force_prefix
# 这是“非本方法”的固定 token 基线，不与主方法共享 0、1 前缀
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 320 --force_prefix 0 \
    --configs baseline,uniform \
    --selection fixed_window --selection_offset 2 \
    --json_out results/sink/m2/llama31_uniform_fixed_window.json \
    > logs/m2_uniform_fixed_window.log 2>&1 &
```

- `--configs` 只接受层间**分配策略**（baseline/uniform/random/reverse/attention/quant_error/combined/all_prefill）；`oracle`、`key_norm`、`random`、`first`、`fixed_window` 是 `--selection` 的 token 选择模式，写进 `--configs` 会直接报错。
- 校准默认使用 LongBench `narrativeqa`（与评测集隔离）；`--calibration_jsonl` 可换本地 held-out 集；`--a_l_json`/`--e_l_json` 可复用已有产物。
- 复用 M1 的 `--a_l_json` 时，确认它的 `query_fraction` / `top_m` 与本次参数一致；M1 默认 `query_fraction=1.0`，M2 默认 `0.25`（更接近 decode）。不一致时用下面的 `--measure_only` 以 M2 口径重测。
- 单独产出校准文件（供上面的 `--plans_only` 使用）：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 --force_prefix 2 \
    --measure_only --calibration_samples 8 --calibration_max_length 512 \
    --calibration_out results/sink/m2/llama31_e_l.json \
    > logs/m2_measure.log 2>&1 &
```

- `--selection key_norm` 用 RoPE 不变的 key norm 作为 flash-compatible proxy；它是 proxy 模式的方法，只作旧版 proxy 诊断，**不进入对照组**，proxy 模式后续会优化。`--selection oracle` 用 `attention × token quant error`；`--selection fixed_window` 不读分数，所有层保护 `[selection_offset, selection_offset + budget)` 这段连续位置。
- `all_prefill` 是“整段 prefill 都保护”的上界，用来判断剩余收益空间。
- M2 的 PPL 是 `ppl_eval.py` 同一口径（prefill + teacher-forced decode），baseline 是未保护的 KIVI-2bit；与 FP16 的对比仍用 `ppl_eval.py`。

### 6.3 LongBench（当前仍是未修改的基线路径）

M2 没有改 `pred_long_bench.py`，因此 LongBench 仍然跑未保护的 KIVI/FP16 基线；受保护路径的 LongBench 接线在 M3 完成。基线与 M0 一致（GPU 命令用 nohup）：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    bash scripts/long_test.sh 4 2 2 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct \
    > logs/longbench_kivi2.log 2>&1 &
# 预测完成后评分
python eval_long_bench.py --model LLM-Research/Meta-Llama-3.1-8B-Instruct
```

M2 的 oracle 结论只来自 PPL；在 M3 接入 LongBench 前，不要把 M2 的 PPL delta 直接解读成任务分数收益。

### 6.4 与真实 KIVI 的数值对齐（GPU，待执行）

```bash
# fake-quant 的 pack/unpack 对齐测试（Triton 可用时自动执行，否则 skip）
python -m unittest tests.test_fake_quant -v
```

真实 fused kernel 与 fake-quant attention 的端到端容差检查需要 GPU；M2 只保证 cache 数值与 pack/unpack 一致，attention 侧用 matmul 替代 GEMV，差异应在 fp16 累加噪声量级。

## 7. 判读

1. 先看 `baseline`（未保护 KIVI-2bit）与 `all_prefill`（全保护）的 PPL 差：这是保护机制的**上界收益**。8×2048 实测：baseline 7.4027 → `all_prefill` 7.0314（+0.3713）。
2. 若 `attention` / `oracle` 的 delta 接近 0，或与 `uniform`/`random` 无法区分，说明在固定总预算下 token 级选择没有可利用信号，按风险表停止复杂工程，转向 decode 延迟量化。
3. 若 `oracle` 明显高于 `attention`，说明“按注意力选 token”不是保护目标的好代理，应该用 `attention × quant error` 或更强的 proxy。
4. 比较 `attention`（层间分配）与 `uniform`：差值回答研究问题 1；若差值小于窗口间波动，先增加 windows 或用配对窗口。
5. `quant_error`/`combined` 只有在 E_l 来自独立校准集时才可作为正式结果；用测试语料测 E_l 只做诊断。
6. 注意 fake-quant 没有显存收益；M2 的正向信号只说明“值得在 M4 做 kernel”。
7. 层间统一固定窗口对照用 `--configs uniform --selection fixed_window --force_prefix 0 --total_budget 320`，实测 7.3477（+0.0550）。它与主方法的差异同时包含“前缀保护”和“attention 选 token”；但同预算、同 `force_prefix=0` 的 budget-only attention 为 7.0608，两者差 **+0.2869**，因此这组对照已经能干净地隔离“选 token”的信号，不需要再跑共享前缀的固定窗口。
8. 同预算、同 `force_prefix=2` 时，full attention 7.0577 vs full random 7.1069（差 +0.0492）；random 相对 prefix-only 仅改善 0.0007，说明随机多保护 token 几乎无效。

## 8. 当前状态

- [x] fake-quant K/V 参考实现，CPU 与显式循环参考逐位一致；Triton 环境下与 `quant/new_pack.py` 对齐（测试已就绪，待 GPU 执行）；
- [x] scale-preserving token 保护、E_l 计算；
- [x] 预算向量、最大余数分配、S/D 拆分、等 FP byte 校验、JSON 序列化；
- [x] 固定前缀 + 残差 top-S 的在线 prefill 选择（attention/oracle/key_norm/random/first）；
- [x] 层间统一固定窗口对照（fixed_window，`--selection_offset` 指定绝对起点）；
- [x] fake-quant attention 原型（prefill FP 读出、decode 量化读出、保护 token 保持 FP）；
- [x] A_l/E_l 测量与 oracle PPL runner（含 `--plans_only` CPU 路径）；
- [x] GPU 主结果（8×2048）：baseline 7.4027 / `all_prefill` 7.0314 / attention 7.0577 / random 7.1069 / `fixed_window` 7.3477；oracle 选择 7.0578（与 attention 差约 0.006）；
- [ ] 逐层 `A_l` 与单层保护收益的相关性（待补）。
- [ ] fake-quant 与真实 KIVI fused kernel 的端到端数值容差（待 GPU）；
- [ ] LongBench 接线（M3）。

## 9. 已知限制

1. prototype 的 prefill attention 物化 `[B, heads, T, T]`，默认 512 prefill；4096 prefill 需要显著更多显存，建议降低 batch 或窗口。
2. 缓存是完整 FP + 量化值副本，**不代表**真实显存占用；`fp_byte_budget` 只是预算口径，不是实测。
3. `D_l` 目前只进入 plan，decode 期动态替换未实现；M2 的保护集合在 prefill 时固定。
4. `key_norm` 是 **proxy 模式**的方法，在 M1 的 exact 对比中相关性不足，**永远不作为对照组**；本文件中的 key_norm 数字都属于旧版 proxy。proxy 模式后续会优化（离群通道白化 / head 聚合等），M2 默认仍用 `attention`（prefill 权重可得），真实 flash 部署需要换更强 proxy。
5. 校准文本与 PPL windows 应分离；默认 narrativeqa 与 WikiText 不同源，但 `--calibration_jsonl` 需自行保证。
6. 数值上 fake-quant + matmul 与 fused GEMV 不完全逐位一致，最终结论需在真实路径复验。
