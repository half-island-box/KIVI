# M6：效率系统化与 kernel 原型（实现说明）

对应路线文档：`docs/kv_cache_sink_protection_roadmap.md` 的 M6 阶段。
本文件记录 profiling 口径、fused segmented decode kernel 原型、对照组与等价性门禁、CPU 合成结果、GPU 验证命令与限制。

## 1. 目标与边界

M6 在精度结论（M2–M5）成立后评估系统价值：先做 profiling 定位热点，再实现 decode 优先的 kernel 原型。范围按 roadmap 收敛为：

- **decode 优先、prefill 其次**：kernel 原型只覆盖 decode 的单 query 路径（`q_len=1`），prefill 沿用已有路径；
- **单 batch / 固定 head_dim 优先**：Triton kernel 支持任意 batch（逐 row 启动）但 head_dim 用 `next_power_of_2` 的 `BLOCK_D` 特化（Llama-3.1 为 128）；
- **不做完整 vLLM 集成**：只替换 fake-quant 原型的 decode attention 读取阶段，不改 `models/`、`quant/` 与 9 元组 cache 契约；
- **不越权声明**：仍然保留 9 元组 dense cache，因此峰值显存是原型测量，不是部署收益；torch reference backend 不是 CUDA kernel，**不得把它的耗时当作 kernel 加速结论**；
- **允许正式降级**：若 Triton/CUDA 实测未完成，M6 以「profiling 热点 + 逻辑双池正确性 + 理论账本 + 降级说明」收尾（roadmap M6 第 5 条）。`kivi_sink/bench/m6.py` 会在 `triton_measured=false` 时自动写入 `degradation` 列表。

## 2. 架构

```mermaid
flowchart TD
    subgraph IN["输入：同一份 decode 状态"]
        PREFILL["prefill K/V + 在线选择"]
        CACHE["DualPoolCache<br/>quant codes + FP pool + recent"]
    end

    PREFILL --> CACHE

    subgraph VIEW["kernel_attention.py"]
        KV["build_kernel_view<br/>FP 段（protected+recent+对侧反量化）<br/>quant 段（compact codes+scale/min）"]
        TORCH["torch reference<br/>分块 dequant + online softmax"]
        TRITON["triton_segmented.py<br/>fused dequant + online softmax"]
    end
    CACHE --> KV
    KV --> TORCH
    KV --> TRITON

    subgraph PROF["profiling.py"]
        SP["SectionProfiler<br/>attention / score_update /<br/>index_maintenance / quantize_dequantize /<br/>python_overhead"]
    end
    PROT["prototype.py<br/>LayerOptions.dual_pool + decode_kernel"] --> SP
    PROT --> TORCH
    PROT --> TRITON
    PROT -. "对照：dense_dequant<br/>(M2 9 元组路径)" .-> DENSE["dense read + _attend"]
    PROT -. "对照：logical_dual_pool<br/>(M5 路径)" .-> LOGICAL["segments() + segmented_attention"]
    PROT -. "对照：kivi_default<br/>(原始 KIVI 路径)" .-> KIVI["models/llama_kivi.py<br/>CUDA kivi_gemv + flash"]

    SP --> RPT["scripts/m6_profile.py<br/>两遍测量：un-profiled 计时 + profiling pass"]
    TORCH --> RPT
    TRITON --> RPT
    RPT --> OUT["bench/m6.py<br/>profile.json/.csv/.md<br/>latency / tokens/s / peak mem 表"]
```

关键点：

- 两个 backend 共享同一个 `KernelRowView`：`torch` 是 CPU/GPU 数值参考，`triton` 是 GPU kernel 原型；
- 对照四组与 roadmap 对应：`kivi_default`、`dense_dequant`、`logical_dual_pool`、`segmented_kernel`；
- `kivi_default` 是原生路径，没有 Python section profiler，只测端到端延迟/tokens/s/显存；
- profiling 数据只用于**相对占比**，绝对延迟来自另一遍未挂 profiler 的计时。

## 3. 模块

```text
kivi_sink/
  profiling.py          # SectionProfiler + enable/collect/disable、merge_profiles
  kernel_attention.py   # KernelRowView、build_kernel_view、torch fused kernel、
                        # fused_decode_step、cache_state_signature
  triton_segmented.py   # 可选 Triton decode kernel（HAS_TRITON guard）
  prototype.py          # LayerOptions.decode_kernel + section hooks + kernel dispatch
  bench/m6.py           # 对照组注册表、summary/acceptance/degradation、md/csv/json 渲染
scripts/
  m6_profile.py         # synthetic / model 两模式 runner（CPU/GPU）
  m6_gpu_runs.sh        # 单卡 validate -> torch -> triton，nohup 保活
tests/
  test_m6.py            # profiler、kernel view、torch/Triton 等价、报告与 CLI 单测
```

## 4. Profiling 口径

`SectionProfiler` 在每个 attention 的 `fake_quant_attention_forward` 内部按 phase（`prefill`/`decode`）累计真实耗时 section；`forward_seconds` 是整个 attention forward（含投影、RoPE、o_proj）的墙钟时间：

| section | 覆盖内容 |
| --- | --- |
| `attention` | prefill eager attention、dense decode `_attend`、M5 `segmented_attention`、M6 fused decode kernel 的注意力计算 |
| `score_update` | prefill 的在线 token 选择 `_select_for_layer` 与诊断统计 `_record_stats`（decode 阶段 M4 已下线，恒为 0） |
| `index_maintenance` | `DualPoolCache.append`、长度/拼接簿记、`build_kernel_view` 的索引整理与 FP 段 gather |
| `quantize_dequantize` | prefill/decode 的 K/V 量化、`_prefill_cache`/`_update_decode_cache`、`finalize_step` 的块量化、`segments()` 的稠密重建与反量化 |
| `python_overhead` | 派生字段：`forward_seconds − Σ(四个 section)`，包含 q/k/v/o 投影、RoPE 与 Python glue（下限 0） |

两条重要口径：

1. **两遍测量**。`scripts/m6_profile.py` 对每个 control 先跑一遍不挂 profiler 的 timing pass（测 latency、tokens/s、peak memory、收集输出与 cache state digest），再跑一遍挂 profiler 的 profiling pass（`profile_steps` 步）。`sync_cuda=True` 会在每个 section 前后 `torch.cuda.synchronize()`，绝对时间被放大，所以不能拿它报延迟。
2. **零侵入默认路径**。`enable_profiling(model)` 才给 attention 挂 `m6_profiler`；未挂时 prototype 只做一次 `getattr`，数值与 M3/M4/M5 一致（`decode_kernel=None` 默认关闭）。

## 5. Kernel 原型

### 5.1 紧凑读视图 `KernelRowView`

`build_kernel_view(cache, row)` 把 `DualPoolCache` 的三段存储整理成 kernel 可读的两段式布局，**不重建长度为 `T` 的稠密读张量**：

1. **quant 段**：K/V 量化池共享同一组 compacted 位置（静态保护集合从两侧同时剔除，位置按升序追加，因此位置列表一致；`validate=True` 时检查）；保留 KIVI 原始 code 布局（K `[H,D,N]` per-channel，V `[H,N,D]` per-token）与 scale/min、K 的 `group_ids`；
2. **FP 段**：联合 FP 位置 = K FP 池 ∪ V FP 池 ∪ K recent ∪ V recent，按绝对位置排序；每侧逐位置取值：
   - FP 池 / recent → 直接取 FP；
   - 若某位置仅一侧为 FP（例如 `T=512,R=128` 时 K 在 `[384,512)` 仍是量化池，V 是 recent），另一侧从 code 反量化补齐。

这覆盖了 roadmap 的“scattered FP indices + FP/quantized 双格式 + 与 RoPE 后 K/V layout 兼容”：cache 接收的已经是 post-RoPE K 与原始 V，位置与 K/V 一一对应；kernel 读取时按绝对位置对齐。

### 5.2 torch reference（CPU/GPU）

`_torch_row_attention` 与 M5 `segmented_attention` 数学等价（先 FP 段、后 quant 段，在线 softmax 合并），但：

- 逐 token tile（`block_size=64`）处理，logits/反量化临时量只占 tile；
- quant 段直接对 tile 内的 codes 反量化，不做长度为 `T` 的 scatter；
- 支持 GQA（按 query-head 分组展开 KV head）、2D/4D attention mask、causal/query_positions；
- 支持任意 batch（逐 row 处理，不跨 row padding）。

`fused_decode_step(cache, query, key, value, ...)` 把 `append → fused decode attention → finalize_step` 串成一步，覆盖 roadmap 的“decode slot 更新”（槽位维护仍在 cache schedule，Triton 原型只融合 attention 读取）。

### 5.3 Triton kernel（GPU）

`kivi_sink/triton_segmented.py` 的 `_segmented_decode_kernel` 每个 program 负责一个 query head（GQA 下映射到 `kv_head = pid // groups`）：

- FP 段：`BLOCK_N × BLOCK_D` 加载 K/V，`qk = sum(k*q)`，在线 softmax 更新 `m/l/acc`；
- quant 段：K codes 以 `[BLOCK_D, BLOCK_N]` 读取，按 `group_ids` gather scale/min 后融合反量化；V codes 按 token/group 读取并融合反量化；同一组 `m/l/acc` 继续合并；
- 输出 `acc / l`（`l` 向量以 `[1]` 形状保存避免 Triton loop-carried 类型漂移）；
- 使用显式 stride 参数，避免为 compacted K code 做整块 contiguous 拷贝；`k_codes` 只需 `scale/min/group_ids` 即可寻址。

限制（已在封装中显式报错/回退）：Triton 路径要求 `query_len == 1`、无 causal 特殊查询位置、attention mask 为 None、全可见 2D padding mask，或 HF `generate` 在无 padding 时传入的全零 4D additive decode mask（`shape[-2] == 1`）；存在 padding 的 mask 请用 `kernel="torch"`。Triton 未安装/无 CUDA 时模块可正常 import，`fused_decode_attention(..., kernel="triton")` 抛出明确错误。

### 5.4 等价性门禁

所有 control 共享同一份输入与 decode 步数；`scripts/m6_profile.py` 记录：

- `output_length = prefill_length + warmup_steps + decode_steps`（必须一致）；
- `timed_steps` / `tokens`（必须一致）；
- `output_max_abs_diff`（相对参考 control 的最大绝对差，默认阈值：synthetic `1e-3`、model `0.1`，`--tolerance` 可覆盖）；
- `state_digest` = **结构摘要**（`cache_state_structure`：长度、`quant_len_k/v`、quant/FP 位置、`group_ids`、recent 形状、各存储 tensor shape；不含值），`logical_dual_pool` 与 `segmented_kernel` 必须完全一致；
- `state_value_digest` = **值摘要**（`cache_state_signature`：对 codes、scale/min、FP 值、recent 张量字节做 SHA-256），仅作参考信息。fp16 teacher-forced decode 中 attention 的浮点舍入差会经下一步 hidden state 传导到新投影的 K/V，因此值摘要可能漂移，不作为等价门禁；
- `output_comparable=false` 的 control（`kivi_default`：0 保护槽，与受保护组配置不同）仍输出 `max diff` 供参考，但不参与 `output_equivalence` 门禁；
- `segmented_kernel` 的 `backend` 为 `torch` 或 `triton`；只有 `backend == "triton"` 且实际测到耗时，`triton_measured` 才为 true，`degradation` 清空，`claim_scope` 才会从“prototype comparison / profiling only”升级为 kernel 原型声明。

> 已知口径问题（2026-12-17）：在 128k vocab 上取全部 decode 步的 max 绝对 logit 差对离群值/计时窗口敏感（warmup=16 时 `logical_dual_pool` 为 0.125 > 0.1，kernel 行 0.078 通过）。后续计划改为 `mean_abs_diff` + top-1 一致率（或调整 tolerance）并刷新报告。

## 6. 验证命令

### 6.1 CPU（无需 GPU / 模型）

```bash
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v
python -m unittest tests.test_m6 -v

# 合成张量：三组 control（dense / logical dual / fused torch reference）
# 同时输出 timing、token/s、输出等价与 KV state digest 校验、section profile
python scripts/m6_profile.py --synthetic \
    --prefill_length 512 --decode_steps 64 --profile_steps 32 \
    --warmup_steps 2 --residual_length 128 --group_size 32 \
    --slots_per_layer 10 --force_prefix 0 \
    --json_out results/sink/m6/profile_cpu.json \
    --md_out results/sink/m6/profile_cpu.md \
    --csv_out results/sink/m6/profile_cpu.csv
```

### 6.2 GPU（24GB 单卡；`nohup` 保持 ssh 断开后继续）

```bash
mkdir -p logs
# 一键：validate（含 Triton 单测）→ torch backend → triton backend
nohup bash scripts/m6_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m6_all.log 2>&1 &
tail -f logs/m6_all.log

# 分段执行：validate | torch | triton
bash scripts/m6_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct validate
bash scripts/m6_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct triton
```

也可以直接调用 runner（`--kernel_backend triton` 时要求 CUDA 与已安装 Triton）：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m6_profile.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --prefill_length 512 --decode_steps 128 --profile_steps 32 \
    --slots_per_layer 10 --force_prefix 0 \
    --kernel_backend triton \
    --json_out results/sink/m6/profile_gpu.json \
    --md_out results/sink/m6/profile_gpu.md \
    --csv_out results/sink/m6/profile_gpu.csv \
    > logs/m6_profile.log 2>&1 &
```

精度回归（PPL 与 LongBench）可让已有 runner 走 fused kernel 路径；`--decode_kernel` 必须与 `--dual_pool` 同时给出：

```bash
# PPL（4 个 control 中的 combined_static 行，triton kernel 路径）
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

# LongBench（method 行，triton kernel 路径；预测后用 M0 评分器）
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

## 7. CPU 合成验证结果（2026-12-16）

产物：`results/sink/m6/profile_cpu.{json,md,csv}`；命令为 6.1。合成 stub：1 层、8 query heads / 2 KV heads / head_dim 64、float32、KIVI 2-bit、`group_size=32`、`R=128`、prefill 512 + decode 64（warmup 2）、每层 10 个散落槽、attention 在线选择。

| control | backend | ms/step | tokens/s | 相对 dense | 相对 dual | max diff | KV state |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| dense_dequant | torch | 0.298 | 3355.4 | 1.00× | 2.67× | 0 | - |
| logical_dual_pool | torch | 0.795 | 1257.6 | 0.37× | 1.00× | 2.2e-8 | ref |
| segmented_kernel | torch | 1.129 | 885.8 | 0.26× | 0.70× | 2.2e-8 | 一致 |

decode section 占比（profiling pass，32 步）：

| control | attention | index_maintenance | quantize_dequantize | python_overhead | 热点 |
| --- | ---: | ---: | ---: | ---: | --- |
| dense_dequant | 28.8% | 1.3% | 53.8% | 16.1% | quantize_dequantize |
| logical_dual_pool | 28.8% | 1.0% | 63.6% | 6.6% | quantize_dequantize |
| segmented_kernel | 71.8% | 15.7% | 7.9% | 4.6% | attention |

判读：

- **等价性通过**：两条双池路径最终 `DualPoolCache` 摘要完全一致；输出差 2.2e-8（float32 舍入）；`same_output_length` / `same_timed_tokens` / `output_equivalence` / `kv_state_equivalence` 均为 true。
- **热点明确（CPU 合成口径）**：M2/M5 路径大部分时间在 `quantize_dequantize`（重建/反量化），M6 torch reference 把反量化融进分块 attention 后该占比降到 7.9%，但它的 `attention` section 含逐 chunk Python 循环，因此在 CPU 上反而更慢（0.70× dual）。这正是“**不因 Python 原型开销得出错误的 kernel 结论**”的案例：报告自动标记 `triton_measured=false` 并进入降级模式，不发布加速声明。
- **GPU/Triton 实测待补**：真实模型 4 control（含 `kivi_default`）、峰值显存与 Triton backend 的延迟表由 6.2 的命令产出；在完成前，M6 的主张按降级口径限定为 profiling 热点 + 逻辑双池正确性 + 理论账本。
- prefill profile 同样已采集（`profile_cpu.md`）：三组的 prefill 热点均在 `attention` 或 `quantize_dequantize`（双池构建），`score_update` 占比很小；长上下文 prefill 仍建议后续优化对称路径。

## 8. GPU 实测结果（2026-12-16/17）

数据：
- `results/sink/m6/profile_gpu_torch.{json,md,csv}`（torch backend，cuda:7，warmup=16）
- `results/sink/m6/profile_gpu_triton.{json,md,csv}`（Triton backend，cuda:7，warmup=16）
- `results/sink/m6/ppl_triton/`（512+512×2 PPL smoke）与 `results/sink/m6/ppl_triton_formal/`（8×2048 正式口径）
- `pred/Meta-Llama-3.1-8B-Instruct_m6-triton-method_4096_2bits_group32_residual128/`（LongBench 8×200 条）

配置：Llama-3.1-8B-Instruct，KIVI 2-bit，group 32，`R=128`，`prefill_length=512`，`decode_steps=128`，`profile_steps=32`，`warmup_steps=16`，`slots_per_layer=10`，`force_prefix=0`，batch 1，fp16。

### 8.1 GPU 计时与显存（Triton profiling 同轮四对照）

| control | backend | ms/step | tokens/s | × vs dense | × vs dual | 峰值显存 (GB) | max logit diff | state (struct) | state (values) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| kivi_default | cuda_kivi | 79.425 | 12.6 | 1.16× | 2.30× | 15.355 | 2.315（info） | - | - |
| dense_dequant | torch | 91.970 | 10.9 | 1.00× | 1.99× | 15.443 | 0 | - | - |
| logical_dual_pool | torch | 182.940 | 5.5 | 0.50× | 1.00× | 15.517 | 0.125 | yes | yes |
| segmented_kernel | triton | 157.558 | 6.35 | 0.58× | 1.16× | 15.473 | 0.078 | yes | no（fp16 漂移） |
| segmented_kernel | torch | 457.104 | 2.2 | 0.20× | 0.41× | 15.473 | 0.047 | yes | no（fp16 漂移） |

（torch 行来自 `profile_gpu_torch.*` 的独立一轮；该轮 kivi/dense/dual 分别为 88.616/89.190/187.574 ms/step。跨轮存在约 5–15% 单次计时抖动，同一文件内相对排序稳定。）

decode section 占比（Triton 同轮 `profile_gpu_triton`）：

| control | attention | index_maintenance | quantize_dequantize | python_overhead | 热点 |
| --- | ---: | ---: | ---: | ---: | --- |
| dense_dequant | 14.1% (17.6 ms/step) | 2.4% (3.0) | 45.7% (57.3) | 37.8% (47.4) | quantize_dequantize |
| logical_dual_pool | 34.3% (87.0 ms/step) | 1.9% (4.9) | 45.6% (115.5) | 18.2% (46.1) | quantize_dequantize |
| segmented_kernel (triton) | **7.1% (15.9 ms/step)** | **49.4% (110.7 ms/step)** | 22.3% (50.0) | 21.2% (47.5) | **index_maintenance** |

prefill section 占比：dense 热点 `python_overhead` 32.3%（attention 13.2%、score_update 24.9%、quantize_dequantize 29.6%）；dual 与 triton 均为 `quantize_dequantize` 约 68%，来自 `DualPoolCache.from_prefill` 构建 compact 存储。

判读：

- **Triton kernel 本体有效**：attention section 从 M5 dual 的 87.0 ms/step 降到 15.9 ms/step（约 **5.5×**），相对 torch reference 的 430.5 ms/step 约 27×。
- **当前最大瓶颈转到 `index_maintenance`（49.4%）**：`build_kernel_view()` 在每个 decode step、每层、每个 batch row 上重复 `torch.unique / searchsorted / FP 段 gather / 临时分配`，torch reference 同一项 114.8 ms/step，说明该 Python 开销与后端无关，是下一步第一优化目标。
- **`quantize_dequantize` 仍占 22.3%（50.0 ms/step）**：`finalize_step` 的 V 滑出/K 块量化仍为 PyTorch fake-quant，且 9 元组 dense cache 同时维护。
- **batch=1 下 Triton 端到端已快于 M5 dual（157.6 vs 182.9 ms/step，1.16×）**，但仍慢于 dense（92.0 ms/step，0.58×）与原生 KIVI（79.4 ms/step，0.50×）；峰值显存 15.35–15.52 GB 由权重主导，**无显存收益声明**。

### 8.2 正式精度：PPL（8×2048）与 LongBench（8×200）

正式 PPL（`ppl_triton_formal`，plan `de3a3ab60a7b89ac`，8 窗口 × (512 prefill + 2048 decode) = 16384 token）：

| 行 | PPL | 距 fp16 (6.9165) | 耗时 (s) | 相对 dense | 相对 dual |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 dense fake-quant | 7.05423 | 0.13776 | 378.6 | 1.00× | 0.40× |
| M5 logical dual-pool | 7.05570 | 0.13923 | 939.1 | 2.48× | 1.00× |
| **M6 Triton kernel** | **7.05134** | **0.13487** | **1591.9** | **4.20×** | **1.70×** |

- Triton 与 M5 dense/dual 的 PPL 差 −0.00289 / −0.00436（−0.041% / −0.062%），属于 fp16 分块累加顺序差，**精度对齐**。
- `dual_pool_memory` totals 与 M5 标准逐字节一致（total `1,587,705,856 B`：protected FP 10,485,760、recent FP 133,693,440、quant codes 1,269,563,392、scale/min 159,023,104、metadata 14,940,160；理论 bit-packed payload 317,390,848 B）。
- 短协议 smoke（512+512×2）为 5.05780 vs M5 dual 5.05404（+0.074%），仅作冒烟；其 `gap_to_fp16 = −1.8587` 因 fp16 参考来自 8×2048 口径而不可引用。

LongBench（method 行，200 条/任务，Triton kernel）：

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

Triton 路径在真实 `model.generate`（4096 上下文、`prefill_chunk=512`、HF 4D decode mask）下全部任务完成，任务指标与 M3/M5 在噪声内一致。

### 8.3 batch 依赖与性能结论边界

- **batch=1 decode**：Triton 比 M5 dual 快 1.16×；kernel attention 本体快约 5.5×，但 `index_maintenance` 占 49.4%，限制了进一步收益。
- **batch=8 正式 PPL**：Triton 1591.9 s 比 M5 dual 939.1 s 慢 1.70×、比 dense 378.6 s 慢 4.20×。原因是 Triton wrapper 在 Python 中逐 batch row 循环 `build_kernel_view` + kernel launch，batch=8 时每层每步变成 8 次调用；同时正式协议序列长度到 2560，quant 段约 2000+ token，放大了索引构建与 token 循环开销。粗算 batch=1 的 0.158 s/step 线性外推 batch=8 约 1.26 s/step，而实际 PPL 约 3.11 s/step，说明 batch 扩展性差且长序列代价更高。
- 因此当前正确结论是：**kernel 数值/任务指标已验证，batch=1 相对 M5 dual 有 1.16× 端到端收益，但尚未在 batch>1/长序列下成立，且仍慢于 dense 与原生 KIVI**；待优化项见 roadmap M6 后续清单。

### 8.4 门禁现状

`profile_gpu_triton` 报告：
- `claim_scope = segmented kernel prototype (Triton backend)`，`triton_measured=true`，`degradation=[]`；
- `kv_state_equivalence=true`（结构摘要一致；kernel 值摘要不同属 fp16 传导预期）；
- `output_equivalence=false`：唯一失败项是 `logical_dual_pool` 的 max logit diff=0.125 > 默认 tolerance 0.1；`segmented_kernel` 自身 diff=0.078 通过，`kivi_default` 已排除；
- `speedup_requires_same_state=false` 是上述失败的级联结果；建议把门禁改为 mean abs diff / top-1 一致率或把模型默认 tolerance 调到 0.2 后刷新报告（代码改动待做，当前未修改）。

## 9. 当前状态与限制

已通过（2026-12-16/17）：

- CPU 单测：`python -m unittest discover -s tests` **481 项通过（6 skip）**；合成 harness 等价性、KV 状态摘要、profile hotspot 与 acceptance 全绿；
- torch fused kernel 与 M5 `segmented_attention`、M2 dense fake-quant 在 prefill + 多步 decode、GQA、batch=2、保护 token 在 recent / 跨 K 块边界下对齐；Triton kernel 支持无 padding 的全零 4D additive decode mask（修复 LongBench `generate` 报错）；
- GPU Triton 路径：正式 PPL 7.05134 vs M5 dense 7.05423 / dual 7.05570；LongBench 8×200 均值 50.911 vs M5 dual 50.851 / M3 200 条 50.941；逻辑账本逐字节一致；
- GPU profiling：M2/M5 decode 热点 `quantize_dequantize`（约 45%）；Triton 路径热点 `index_maintenance` 49.4%（110.7 ms/step），attention 本体 7.1%（15.9 ms/step，vs dual 87.0）；
- batch=1 decode 端到端 Triton 157.6 ms/step vs M5 dual 182.9 ms/step（1.16×）；
- PPL / LongBench runner 的 `--decode_kernel`（`torch`/`triton`）路径可用，默认 `None` 时行为不变。

待补 / 限制：

1. **门禁指标**：`output_equivalence` 因 `logical_dual_pool` max logit diff=0.125 >0.1 误报；需改 metric/tolerance 并刷新 `profile_gpu_{torch,triton}`；计时仍为单次 pass（跨轮 ~5–15% 抖动），需要 repeat/中位数。
2. **Triton 性能优化**：`index_maintenance` 110.7 ms/step（49.4%）来自每层每步 `build_kernel_view` 的 `unique/searchsorted/gather`；需缓存/预分配位置索引与 FP/recent 缓冲；batch>1 需消除逐 row Python 循环并把 batch 放进 kernel grid（否则正式 PPL batch=8 仍慢 1.70×）。
3. **decode slot 更新与量化**：`finalize_step` 的 V 滑出/K 块量化仍是 PyTorch（`quantize_dequantize` 50 ms/step，22.3%）；未做 bit packing（codes 仍 uint8）；prefill 侧 `DualPoolCache.from_prefill` 占 prefill 约 67%。
4. **系统集成与显存**：prototype 同时维护 9 元组 dense cache，峰值显存 15.35–15.52 GB 由权重主导，无部署显存收益声明；尚未接入 `models/` 与 `quant/` 主路径。
5. **Triton 原型范围**：只融合 decode attention 读取，`query_len=1`；支持 None / 全可见 2D / 全零 4D decode mask，padding batch 仍需 `kernel="torch"`；未做 prefill kernel。
6. **KIVI 原生对比**：`kivi_default` 只有端到端指标，无 per-section 分解；跨 control 比较必须在同一文件内使用相同输出长度/timed tokens/结构 KV 状态。
