# M5：Logical dual-pool cache 与分段 attention（实现说明）

对应路线文档：`docs/kv_cache_sink_protection_roadmap.md` 的 M5 阶段。
本文件记录三段 cache 的定义、更新时序、分段 attention、逻辑显存口径、验证命令与限制。

## 1. 目标与边界

M5 把 M2/M3 的 fake-quant 逻辑保护推进为接近真实 cache 的三段结构：

```text
FP protected pool   散落的 sink 保护 token（FP K/V）
KIVI quantized pool 压缩的 K/V codes + per-group scale/min
recent FP window    最近 residual_length 个 FP token
```

三层边界：

- **默认关闭**：`LayerOptions.dual_pool=False`。关闭时 `kivi_sink/prototype.py`
  的 prefill/decode 数值与 M3/M4 逐位一致，不创建 `m5_cache`。
- **不修改 `models/`、`quant/` 与 CUDA kernel**：M5 仍是纯 PyTorch 逻辑原型；
  `use_flash=True` 断言和 9 元组 cache 契约都不变。
- **不声明显存或延迟收益**：只报告逻辑 tensor 字节数与原型正确性；真实 kernel
  与端到端效率留到 M6。

## 2. 三段 cache

### 2.1 每侧独立布局

K 与 V 的 KIVI 调度边界不同：

- prefill：K 量化到 `T - T % residual_length`，V 量化到 `max(0, T - residual_length)`；
- decode：K 每攒满一个 `residual_length` 块整体量化，V 每步滑出 1 个 token。

因此 K/V 的 `quant_len` 可以不同。`kivi_sink/cache_state.py:SegmentLayout`
对每一侧、每个 batch row 记录：

```text
quantized = [0, quant_len) \ protected_quant
protected = protected positions < quant_len      （需要额外 FP 槽）
recent    = [quant_len, length)
```

三者互斥且覆盖全部位置；`protected` 中位于 recent window 的位置归入
`recent`（它们本来就是 FP，不占额外槽位）。`SegmentLayout.validate()` 会检查
无重复、无遗漏。

### 2.2 联合 attention 分区

K/V 的 `quant_len` 不同，但 attention 必须按绝对位置配对 K/V。M5 因此再定义一个
**联合分区**（`DualPoolCache.attention_layouts`）：

```text
FP 段   = 任一側为 FP 的位置（recent 或 protected）
quant 段 = 两侧都已量化的位置
```

FP 段中另一侧的 value 可能来自反量化；这是计算分组，不表示两侧共享精度边界。
联合分区的 `SegmentLayout(quant_len=min(K.quant_len, V.quant_len), protected=...)`
仍然是一个合法三段划分。

### 2.3 存储

`kivi_sink/dual_pool_cache.py`：

- `QuantizedKRow`：uint8 codes `[heads, head_dim, tokens]` + 每 group 的
  scale/min；`group_ids` 保留原始 KIVI token-group，保护 token 被 compact 掉后
  code 网格不变。
- `QuantizedVRow`：uint8 codes `[heads, tokens, head_dim]` + per-token
  per-channel-group scale/min。
- `_FPRow`：散落保护位置的 FP K/V。
- recent window：FP 张量。
- `DynamicOverlay`：M4 动态槽的只读 overlay；读取时把动态 FP 位置从 quant 段
  移到 FP 段，未命中的旧 low-bit code 保留但不再被读取（与 M4 `tracker.protect`
  语义一致）。

## 3. 更新时序

dense prototype 的 decode 顺序是：先把新 token 拼进 FP window → attention 读取 →
再做 K 分块量化 / V 滑出。M5 严格复刻：

```text
append(key, value)        新 token 进入 recent FP window（不量化）
segments(dynamic)         构造 FP/quant 分段并读取
segmented_attention(...)  online softmax
tracker.finalize_step()   M4 决策（若启用）
finalize_step()           K 满块量化 / V 滑出 1 token
```

因此“窗口刚到 `residual_length` 的那一步”仍然以 FP 读取；下一步才进入 quant 段。
`tests/test_dual_pool.py::PrototypeEquivalenceTest` 对 prefill 与多步 decode 的
逐 token 输出做了 dense vs dual 对照。

### 边界处理

实现与测试覆盖：

- 保护 token 位于 recent window：归入 recent，不额外占 FP 槽；
- recent token 滑出：若它是静态保护 token，就从 FP window 拷贝到 protected pool，
  同时不写 low-bit code；
- 动态槽 token 被替换：overlay mask 变 False 后自动回落到 quant code；
- batch padding：联合分段按绝对位置构造，HF 2D/4D attention mask 在
  `segmented_attention` 中按位置 gather；
- RoPE 后的 K 与原始 V：cache 接收的已经是 post-RoPE K/原始 V，位置索引一致。

## 4. 分段 attention

`kivi_sink/segmented_attention.py` 对 FP 段和 quant 段分别计算 float32 logits，
用 online softmax 合并：

```text
m_new = max(m, m_seg)
l_new = l * exp(m - m_new) + l_seg * exp(m_seg - m_new)
acc_new = acc * exp(m - m_new) + acc_seg * exp(m_seg - m_new)
```

支持 GQA（`repeat_kv`）、causal mask、2D/4D HF attention mask，并可返回 dense
概率张量供 M4 分数累积使用。`segment_to_dense` 只用于测试/验证，不进入运行时。

数值上，单段/or 混合段的结果与 dense `_attend` 在 float32 下误差约 `3e-8`
（`scripts/m5_validate.py` 默认配置）。

## 5. 逻辑显存口径

`kivi_sink/memory_accounting.py:dual_pool_memory` 汇总实际 tensor：

| 字段 | 含义 |
|---|---|
| `protected_fp_bytes` | 散落保护池 K/V |
| `recent_fp_bytes` | recent FP window |
| `quant_codes_bytes` | uint8 code 张量（物理存储） |
| `quant_scale_bytes` | scale/min |
| `metadata_bytes` | position/group-id 索引 + Python 静态位置列表 |
| `tensor_bytes` / `total_bytes` | 实际 tensor 字节（后者含 Python 元数据） |
| `quant_payload_bits` | `codes × bits` 的理论 payload |
| `theoretical_payload_bytes` | 按 bits 打包后的 payload 字节 |
| `effective_bits_per_token` | `total_bytes × 8 / (batch × length)` |
| `stored_quant_bits_per_token` | 仅 uint8 code 的 bits/token |
| `fp16_bits_per_token` | `2 × heads × head_dim × 16` |

`tests/test_dual_pool.py::MemoryAccountingTest` 断言
`report["tensor_bytes"] == sum(numel × element_size)`，即“理论账本”与真实 tensor
元素数一致。注意：M5 仍同时维护 M2 的 9 元组 dense cache 以保持外层契约，那部分
**不计入** dual-pool 账本；这些字节是逻辑原型开销，不是部署收益。

## 6. 模块

```text
kivi_sink/
  cache_state.py         # SegmentLayout：三段互斥/覆盖检查
  fake_quant.py          # 新增 quantize_*_codes / dequantize_*_codes（原有 fake-quant 数值不变）
  dual_pool_cache.py     # 压缩池、FP 池、recent window、动态 overlay、验证
  segmented_attention.py # online softmax 分段 attention + dense 概率
  memory_accounting.py   # 逐 tensor 逻辑显存与 per-token bits
  prototype.py           # LayerOptions.dual_pool 接入（默认关闭）
scripts/
  m5_validate.py         # 合成张量 dense vs dual 正确性 + 显存报告
  m5_gpu_runs.sh         # 单卡 validate → PPL → LongBench（nohup 保活）
tests/
  test_cache_state.py test_segmented_attention.py test_dual_pool.py
```

## 7. 验证命令

### CPU（无需 GPU / 模型）

```bash
python -m compileall kivi_sink scripts benchmarks tests
python -m unittest discover -s tests -v

# 合成张量：dense vs dual 的 prefill + 多步 decode 对齐、partition 校验、显存账本
python scripts/m5_validate.py \
    --seq-len 32 --steps 16 --budget 5 \
    --selection fixed_window --selection-offset 0 \
    --json-out results/sink/m5/validate.json
# 期望：passed=true，decode_max_abs_error < 1e-4（float32 通常 ~3e-8）

# attention 长输出/不同 bit 宽度的额外 smoke
python scripts/m5_validate.py --seq-len 64 --steps 32 --budget 8 \
    --selection attention --tolerance 1e-3

# float16 + 4k（GPU 数值环境更接近这个配置）
python scripts/m5_validate.py --dtype float16 --seq-len 4096 --steps 128 \
    --budget 16 --selection attention --tolerance 1e-2 \
    --json-out results/sink/m5/validate_4k_fp16.json

# E5：R=32/128/256 扫描（同一 dense-vs-dual harness；每个 R 都检查三段
# partition、FP/quant/metadata 账本，以及空 DynamicOverlay 是否为 no-op）。
# 300 步 decode 保证每个 R 至少跨过一个完整 K 块。
python scripts/m5_validate.py --residual-lengths 32,128,256 \
    --seq-len 512 --steps 300 --budget 32 \
    --json-out results/sink/m5/e5_residual_scan.json
```

### GPU（24GB 单卡；`nohup` 保持 ssh 断开后继续）

```bash
mkdir -p logs

# 一键：validate + PPL(combined_static, --dual_pool) + LongBench smoke
nohup bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m5_all.log 2>&1 &
tail -f logs/m5_all.log

# 或分阶段
bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct validate
bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct ppl
bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct longbench
# 环境变量：PPL_DECODE_LENGTH / PPL_WINDOWS / LB_MAX_SAMPLES / LB_TASKS / M5_OUT

# 直接跑 PPL（等价于 m5_gpu_runs.sh 的 ppl 阶段）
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

# 直接跑 LongBench（预测 + M0 评分器）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --method method --dual_pool \
    --run_suffix m5-dual-method --max_samples 5 --max_length 4096 \
    --prefill_chunk 512 \
    > logs/m5_longbench.log 2>&1 &
run=$(ls -td pred/*_m5-dual-method_* | head -1)
python eval_long_bench.py --model "$(basename "$run")"
```

产物：`results/sink/m5/validate.json`、`results/sink/m5/ppl/{matrix.json,plans/,runs/}`、
`pred/<run_name>/` 与 `results/sink/m5/longbench_*.json`。

## 8. 当前状态与限制

已通过（2026-12-04，CPU；单测计数更新于 2026-12-10）：

- 三段 cache 划分无重复、无遗漏（`test_cache_state.py`）；
- 分段 attention 与 dense attention 在 FP-only / quant-only / 混合 / causal /
  2D、4D mask / GQA 下一致（`test_segmented_attention.py`）；
- dual-pool cache 重建的 dense read 与 prototype 逐元素一致；
- prefill + 多步 decode（含保护 token 从 recent 移入 FP 池、M4 动态槽 overlay）
  与 dense fake-quant 输出一致；
- 逻辑显存账本与真实 tensor 字节数一致；
- 4k 合成长上下文（prefill 4096 + 128 步 decode，budget 16）稳定通过：
  float32 `decode_max_abs_error ≈ 9.7e-8`（`results/sink/m5/validate_4k.json`），
  float16 `≈ 6.1e-5`（`results/sink/m5/validate_4k_fp16.json`）；
- 全仓 `python -m unittest discover -s tests`：456 项通过（5 项 skip）；
- **E5 `R` 扫描（2026-12-10）**：`R=32/128/256` 三档全部通过。prefill 误差为 0，decode 最大绝对误差 `7.5e-8`；每档的三段 partition 计数闭合（`quant + fp + recent == length`）、账本满足 `fp + quant + metadata == total` 且与真实 tensor 字节一致；零容量 `DynamicOverlay` 与 `dynamic=None` 的四段读出逐元素相同（M4 是否停用不影响数值）。长度 812 时 K 最近窗为 `length % R`（12/44/44），V 为 `min(length, R)`（32/128/256）。产物：`results/sink/m5/e5_residual_scan.json`。

标准口径 GPU 验证（2026-12-10，`results/sink/m5/standard/`；Llama-3.1-8B-Instruct，KIVI 2-bit，group 32，`R=128`，`fp=0`，`B=320`，plan `de3a3ab60a7b89ac`）：

| 项 | dense fake-quant | dual-pool | 差异 |
| --- | ---: | ---: | ---: |
| PPL（8×2048，16384 token） | 7.05423 | 7.05570 | **+0.00147 (+0.02%)** |
| 距 fp16 (6.9165) | 0.13776 | 0.13923 | +0.00147 |
| 耗时 | 378.6 s | 939.1 s | 2.48× |
| GPU validate | — | passed（prefill 0 / decode 2.98e-8；partition/ledger/no-op 均为 true） | — |

- 两行同 plan、同 seed、同代码，只差 `dual_pool`；差值来自分段 attention/fp16 累加顺序，量化参数与选择完全相同。
- 当前 dense 基准是 **7.0542**，比 M3 记录里的 7.0635 低 0.0093：两行 plan 相同，差异来自 12-08 之后的 residual-aware 选择区间修复（M3 的 `selection_offset=2` 对 attention 模式不生效）。
- LongBench（每任务 200 条，`pred/..._m5-dual-method-200_...`）：M5 dual 均值 **50.85**，`m3-method` 前 200 条为 **50.94**，Δ = **−0.09**。逐样本配对 1600 条：平均差 −0.090，95% CI [−0.221, +0.023]，胜/负/平 = 95/119/1386，符号检验 `p=0.116`；只有 `multi_news` 名义 `p=0.040`（67/94/39），8 任务多重比较后不稳健。注意 `m3-method` 是 12-04 旧代码预测，因此这一对比混杂了代码版本；纯粹的 dual-pool 对齐证据是上表的 PPL on/off。
- 逻辑账本（batch=8，最终长度 2559，32 层汇总）：protected FP `10,485,760 B`（与 metadata `protected_bytes_total × 8` 一致）、recent FP `133,693,440 B`、quant codes `1,269,563,392 B`、quant scale/min `159,023,104 B`、metadata `14,940,160 B`，合计 `1,587,705,856 B`；bit-packed 理论 payload `317,390,848 B`；`effective_bits_per_token ≈ 19,389`（fp16 为 32,768，约 59%）。

仍待补：

- 当前代码的 200 条 LongBench dual-off 对照，用于把 dual-pool 与代码版本分开（现有 `m3-method` 只能作旧口径参照）；
- 更长 decode（>2k）下的稳定性与逻辑显存增长曲线；
- 正式结果表中的账本展示（PPL record 已写入 `dual_pool_memory`）。

限制：

- 逻辑原型同时维护 9 元组 dense cache，不能据此声称显存节省；
- uint8 code 未做 bit packing（比 2-bit 理论值大 4×）；`theoretical_payload_bytes` 只是 kernel 布局参考；
- 联合分区为计算分组，FP 段内另一侧可能已量化；
- 动态槽 overlay 已停用；空 overlay 为 no-op，但归档代码仍保留。
