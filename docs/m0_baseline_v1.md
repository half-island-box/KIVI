# M0 基线数据汇总（`baseline_v1`）

> 数据日期：2026-11-26（LongBench）/ 2026-11-27（PPL）
> 所属路线：`docs/kv_cache_sink_protection_roadmap.md` M0
> 详细过程记录见 `docs/m0_llama_baseline.md`；本文件只汇总**可引用的数字**与判读口径。

## 1. 结论摘要

1. **KIVI-2bit 在 LongBench 上看起来几乎无损（平均 −1.14%），但在 decode 期的续写损失上劣化 +7.03%。** 两者不矛盾：LongBench 的 F1/ROUGE/accuracy 是被截断、被离散化之后的分数，把量化误差稀释掉了。
2. **PPL 的灵敏度约为 LongBench 的 6 倍**（2bit：7.03% vs 1.14%）。后续 M2/M3 的判读应以 PPL 为主指标、LongBench 为辅，否则 0.5 分量级的差异无法与评分噪声区分。
3. **KIVI-4bit 基本无损**：LongBench −0.27%，PPL +0.19%。如果目标是"不掉分"，4bit 已经够；2bit 的损失是真实存在的，也正是 sink 保护要抢回来的空间。
4. **代价是延迟**：两个独立测量（LongBench 端到端、PPL decode）都指向 KIVI 约为 FP16 的 **1.75–1.9 倍耗时**。KIVI 换的是显存，不是速度。

## 2. 口径与环境

| 项 | 值 |
|---|---|
| 模型 | `LLM-Research/Meta-Llama-3.1-8B-Instruct`（ModelScope） |
| 量化配置 | FP16(16/16) / KIVI-2bit(2/2) / KIVI-4bit(4/4)，`group_size=32`，`residual_length=128` |
| LongBench 代码 | commit `b977049`，分支 `sink_budget`，dirty 仅未跟踪的 `uv.lock` |
| PPL 代码 | commit `2488a82`（decode 期测量版本） |
| 硬件 | 8× RTX 3090 23.57 GiB；LongBench 三组并行（GPU 4/5/7），PPL 在 GPU 7（KIVI-4bit 在 GPU 3） |
| 软件 | torch 2.4.1+cu124 / transformers 4.43.1 / flash-attn 2.7.4.post1 / triton 3.0.0 / Python 3.10.22 |

**LongBench**：8 个英文任务（triviaqa / qasper / trec / samsum / lcc / repobench-p / qmsum / multi_news），`max_length = 4096`。这个长度与 KIVI 原文一致（原文对非 Mistral 模型就是 4096），但**与 LongBench 官方默认的 120k 不一致**，不能与其他 120k 结果混表。

**PPL**：WikiText-2 raw test，8 个等距窗口，每窗「512 token 前缀 prefill + 2048 步 teacher-forced decode」，共 16,384 个评分 token。它**不是标准 WikiText PPL**，而是"给定 512 token 前缀后的续写损失"；三组之间可比，但**不能与 KIVI 论文的 PPL 绝对值相比**。之所以必须在 decode 步测量，见第 5 节。

## 3. LongBench 结果

### 3.1 汇总

| 配置 | 平均分 | 相对 FP16 | 备注 |
|---|---|---|---|
| FP16 | **51.32** | — | 单次评分 |
| KIVI-2bit | **50.73** | −0.59（−1.14%） | |
| KIVI-4bit | **51.18** | −0.14（−0.27%） | |

### 3.2 逐任务

| 任务 | 指标 | FP16 | KIVI-2bit | Δ(2bit) | KIVI-4bit | Δ(4bit) |
|---|---|---|---|---|---|---|
| triviaqa | F1 | 89.26 | 90.08 | +0.82 | 89.33 | +0.07 |
| qasper | F1 | 41.78 | 41.49 | −0.29 | 41.81 | +0.03 |
| trec | accuracy | 68.50 | 68.50 | 0.00 | 68.50 | 0.00 |
| samsum | ROUGE-L | 44.82 | 44.14 | −0.68 | 44.21 | −0.61 |
| lcc | edit sim | 62.30 | 61.03 | −1.27 | 61.88 | −0.42 |
| repobench-p | edit sim | 55.03 | 52.50 | −2.53 | 54.94 | −0.09 |
| qmsum | ROUGE-L | 21.73 | 21.48 | −0.25 | 21.61 | −0.12 |
| multi_news | ROUGE-L | 27.12 | 26.63 | −0.49 | 27.16 | +0.04 |
| **平均** | | **51.32** | **50.73** | **−0.59** | **51.18** | **−0.14** |

判读：

- 2bit 的损失集中在**长上下文代码任务**：`repobench-p −2.53`、`lcc −1.27`；短答案任务（triviaqa / qasper / trec）几乎无损，triviaqa 甚至 +0.82。这与"量化误差通过长距离注意力累积"的预期一致。
- 4bit 在所有任务上都在 ±0.6 以内，属于正常波动。
- `trec` 三组逐位相同（68.50 = 137/200）。trec 是单标签分类、评分前会截到第一个换行，量化翻转概率低；但三组完全一致仍值得抽查几条预测确认不是同一份文件被重复评分。

## 4. PPL 结果

| 配置 | mean NLL | PPL | 相对 FP16 | 耗时 | 峰值显存 |
|---|---|---|---|---|---|
| FP16 | 1.93391 | **6.9165** | — | 87.0 s | 19.97 GB |
| KIVI-2bit | 2.00185 | **7.4027** | **+0.4863（+7.03%）** | 163.0 s | 18.08 GB |
| KIVI-4bit | 1.93583 | **6.9298** | +0.0133（+0.19%） | 166.8 s | 18.15 GB |

评分 token 数均为 16,384，窗口配置相同，因此三组严格可比。

判读：

- **2bit 的劣化是两个指标里唯一清晰可测的**：+7.03% 的续写损失，远大于 LongBench 的 1.14%。
- **4bit 的 +0.19% 落在噪声量级**（只有 8 个窗口、无重复测量），可以说"与 FP16 等价"，但不要写成"零损失"。
- 这个 7% 就是 M2/M3 要抢回来的目标空间。如果 sink 保护能让 2bit 的 PPL 从 7.40 拉回 7.0 附近，那就是一个可发表的结果。

## 5. 两个指标为什么差 6 倍

**LongBench 的分数是有损压缩过的度量**：F1 / ROUGE / accuracy 只在答案层面比较，长上下文的错误只要不改变最终答案就不可见；4k 截断还让部分任务不再依赖长距离信息（`lcc` 平均长度本就短于 4k，却掉得第二多，说明**代码类任务对量化最敏感**，而不是长度本身）。

**PPL 是逐 token 的连续损失**，每个位置的 logit 偏移都会进入 NLL，没有取整、没有阈值、没有截断。

还有一条必须记住的教训：**KIVI 的 prefill attention 用的是全精度 K/V**，量化只写进 cache、供后续步读取（`models/llama_kivi.py` 中 `_flash_attention_forward` 在前，打包在后）。因此任何"每窗一次 prefill"的指标——包括最朴素的 PPL、logits 差、hidden state 差——对 2/4/16 bit 都是**逐位相同**的。2026-11-27 首版 PPL 三组 `nll_sum` 完全一致，就是这个原因；指标必须落在 decode 步。

## 6. 运行时与显存

| 测量 | FP16 | KIVI-2bit | KIVI-4bit |
|---|---|---|---|
| LongBench 总耗时（8 任务） | 11371.8 s | 19753.9 s（1.74×） | 20017.5 s（1.76×） |
| PPL 耗时（16,384 token） | 87.0 s | 163.0 s（1.87×） | 166.8 s（1.92×） |
| PPL 峰值显存 | 19.97 GB | 18.08 GB | 18.15 GB |

- **延迟**：两个独立负载都指向约 **1.8 倍**。这是 KIVI 在 3090 上的真实代价，论文里必须和"省显存"分开陈述。
- **显存**：PPL 这组终于拉开了约 **1.9 GB（9%）** 的差距，因为 8 窗口 × 2560 token 的 KV 有 2.6 GB。而在 256 token 的 `mem_spd_test` 里三者几乎一样（18.1–18.4 GB），因为 15 GB 权重压倒一切——**显存结论对上下文长度极其敏感，报数字必须带长度**。
- 不要拿这些显存数字和 KIVI 原文比：原文效率实验在 **A100 80GB** 上做，KV 主导显存；这里是 24GB + 8B 权重主导，测量区间完全不同。

## 7. 局限与待补

1. **LongBench 只有一次评分**（`--repeat 2` 的第 2 次预测；第 3 次重复与独立评分未做），因此**没有误差棒**。roadmap 要求的"重复 ≥3 次、波动可解释"尚未满足。
2. **PPL 只有 8 个窗口、16,384 token**，足够看出 7% 的差距，但不足以讨论 0.2% 量级的差异（4bit）。要判 4bit 是否真无损，需要增加窗口数或重复测量。
3. **窗口数、窗口位置都没有做敏感性分析**。
4. 缺 RULER / NIAH 等长上下文检索评测（M3 再补）。
5. `trec` 三组完全相同，待抽查原始预测确认。

## 8. 复现命令

```bash
# LongBench（三组并行，结果在 results/m0_baselines/llama31_*）
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m0_baseline.py run --out-dir results/m0_baselines/llama31_fp16 \
    --name llama31_fp16_longbench --repeat 2 -- \
    bash scripts/long_test.sh 4 16 16 32 128 LLM-Research/Meta-Llama-3.1-8B-Instruct \
    > logs/llama31_fp16.log 2>&1 &

# 评分（pred/ 目录名必须与 --model 一致）
python eval_long_bench.py --model Meta-Llama-3.1-8B-Instruct_4096_16bits_group32_residual128

# PPL：先 FP16 参考，再 KIVI，--reference 与 --json_out 不得同路径
nohup python ppl_eval.py --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 16 --v_bits 16 \
    --json_out results/sink/ppl/llama31_fp16.json > logs/ppl_fp16.log 2>&1 &

nohup python ppl_eval.py --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --reference results/sink/ppl/llama31_fp16.json \
    --json_out results/sink/ppl/llama31_kivi2.json > logs/ppl_kivi2.log 2>&1 &
```

原始记录：

- LongBench：`results/m0_baselines/llama31_{fp16,kivi2,kivi4}/`（`manifest.jsonl` + 逐次 JSON）
- 分数：`pred/Meta-Llama-3.1-8B-Instruct_4096_{16,2,4}bits_group32_residual128/result.json`
- PPL：`results/sink/ppl/llama31_{fp16,kivi2,kivi4}.json`
