# 抽样 Query Attention Proxy：方案设计与实施计划

> 对应路线图：`docs/kv_cache_sink_protection_roadmap.md` 的 M1（proxy 模式）与 `docs/m1_sink_calibration.md`。
> 状态日期：2026-12-21。状态：**P1–P3 代码已实现；P2 GPU 校准与 P3 GPU PPL 已通过，效果达到可替代 exact 的水平；P4 只读 hook 已加入 KIVI flash attention（默认关闭），4k 长上下文与默认路径回归待执行**。结果见 `docs/sink_protection_results.md` 的「M1 proxy：抽样 query attention」小节。

---

## 1. 背景与问题

exact 校准通过 `output_attentions=True` 物化完整因果注意力矩阵 `[H, T, T]`，用于短窗口诊断和 proxy 的 ground truth，但显存和计算随 $T^2$ 增长，长上下文与 flash attention 路径不可用。现行 proxy 是 **key-norm**（per-token key 范数，在 KV heads 上平均），实测不可用：

| 指标（M1，Llama-3.1-8B-Instruct，8 样本） | 实测 |
| --- | --- |
| token 级 Spearman（exact vs key_norm） | −0.485，32/32 层全为负 |
| 层间 $A_l$ Spearman | −0.236（去前缀后 +0.058） |
| proxy 跨样本稳定性 | 0.452 |
| 残差区 `recall@4` / `recall@8` | 0.000 / 0.000（chance 0.0078 / 0.0156） |
| 选 token PPL（同层计划） | 7.1104 vs attention 7.0635（+0.0469） |

失败原因：注意力 logit 是 $q\cdot k$ 的交互，key norm 只保留模长、丢失方向与 query 对齐；外层 attention sink 更可能是"方向与多数后期 query 对齐"，而非模长最大；同时对 KV heads 简单平均会稀释 sink head 信号。

**目标**：设计一个 flash-compatible 的 attention proxy，在**不物化 $T\times T$ 矩阵、不依赖 flash attention 返回注意力权重**的前提下，尽量复现 exact token sink score，用于：

1. 离线校准（`A_l`、`c_l(k)`、前缀检测 `fp`）；
2. 在线 prefill 的 token 选择（替代 exact attention 信号）；
3. 长上下文（4k 以上）校准与代理有效性诊断。

## 2. 方案总览

核心思想：**保留 exact attention 的定义与计算方式，只把"对全部 query 求平均"替换为"对少量抽样 query 求平均"**。每个抽样 query 的整行注意力仍然精确计算（`softmax(causal QK^T / sqrt(d))`），不经过低秩近似，也不改变 KIVI 的 cache 契约。

```mermaid
flowchart LR
    H["hidden_states"] --> QP["q_proj / k_proj<br/>+ RoPE"]
    QP --> Q["Q: [B, Hq, T, d]"]
    QP --> K["K: [B, Hkv, T, d]"]
    Q -->|"抽样 s 个 query 位置 S"| QS["Q_sel: [B, Hq, s, d]"]
    K --> KV["repeat_kv → [B, Hq, T, d]"]
    QS --> LOG["logits = Q_sel · K^T / √d<br/>causal + padding mask"]
    KV --> LOG
    LOG --> SM["softmax (fp32)<br/>每个 query 独立归一化"]
    SM --> AVE["对 s 个 query 与 heads 平均"]
    AVE --> SCORE["token sink score ŝ_l,i"]
    SCORE --> DOWN["A_l / c_l(k) / fp 检测 / 在线选 token"]
```

读图要点：

- 只需要 RoPE 之后的 $Q$、$K$（attention forward 内已有的局部张量，与 flash attention 消费的完全一致）；
- 只算 $s$ 行注意力，不要求返回完整注意力矩阵；
- 计算与显存随 $T$ 线性增长，不是 $O(T^2)$。

## 3. 具体设计

### 3.1 分数定义

exact token sink score（与 `kivi_sink/attention_stats.py`、`proposal.tex` 口径一致）：

$$
s_{l,i} = \frac{1}{|Q|}\sum_{q\in Q}\sum_{h}\alpha_{q,h,i},\qquad
\alpha_{q,h,i} = \frac{\exp(q_{q,h}\cdot k_{i,h}/\sqrt d)}
{\sum_{j\le q}\exp(q_{q,h}\cdot k_{j,h}/\sqrt d)}
$$

其中 $Q$ 是参与统计的 query 位置集合（由 `query_fraction` 决定，默认与 exact 相同），$j\le q$ 为 causal mask。

抽样 proxy 取 $S\subseteq Q$，$|S|=s\ll |Q|$：

$$
\hat s_{l,i} = \frac{1}{|S|}\sum_{q\in S}\sum_{h}\alpha_{q,h,i}
$$

与 exact 的差别只来自 query 平均的抽样误差；当 $S=Q$（$s\ge |Q|$）时，二者在浮点误差内等价。

### 3.2 Query 抽样策略

**默认：固定 query 窗口内等距分层抽样（确定性）。**

1. 窗口与 exact 口径一致：`query_fraction` 定义窗口长度 $W=\lceil T\cdot \text{fraction}\rceil$，窗口位置为 $[T-W,\,T-1]$（取最后比例，至少 1 个 query）。当前校准默认 `query_fraction=0.25`，proxy 复用同一参数。
2. 在窗口内取 $s$ 个位置：
   - 若 $s\ge W$，取窗口内全部位置（退化为 exact）；
   - 否则 $q_k = \text{start} + \left\lfloor \dfrac{k\,(W-1)}{s-1}\right\rfloor$，$k=0,\dots,s-1$（$s=1$ 时取窗口最后一个位置 $T-1$）。
   - 位置去重并升序，保证确定性、跨样本可复现。
3. 默认建议 $s=16$；可用参数扫 $s\in\{1,4,8,16,32\}$ 选择成本/精度拐点。

**备选/消融：**

- $s=1$、取最后一个 query（等价于 decode 第一步的注意力视图），成本最低，作为有偏对照；
- 窗口内分层随机：把窗口分成 $s$ 段、每段固定 seed 随机取一个位置；
- 全窗口均匀分层（`query_fraction=1.0`），观察窗口选择对 sink 排序的影响。

### 3.3 计算细节

对每层、每个校准样本：

1. **取 post-RoPE 的 $Q,K$**：必须使用经过 `apply_rotary_pos_emb` 之后的张量；$q\cdot k$ 依赖方向，RoPE 前的 $k\_proj$ 输出不等价于注意力 logits。
2. **GQA**：$H_q$ 个 query head 对 $H_{kv}$ 个 KV head；将 $K$ 按 `repeat_kv` 扩展到 $H_q$（或按 group 计算后求和），保持与 exact 相同的 head 聚合方式（对 heads 求和）。
3. **Mask**：对每个抽样 query $q$，屏蔽 $j>q$ 的 key（causal）以及 padding 无效 token（2D/4D `attention_mask`、`lengths`）；被屏蔽位置置 `-inf`。
4. **精度**：logits 与 softmax 在 fp32 计算（与 exact / segmented attention 的 fp32 口径一致）；输入 Q/K 可先转 fp32（$Q_{sel}$ 很小，$K$ 分块后转换）。
5. **每个 query 独立归一化后再平均**：先对每个 $q\in S$ 计算该行 softmax 概率，再对 $s$ 个 query 和 heads 求和/平均；**不能**把不同 query 的 logits 拼成一行做 softmax，也不能用 online softmax 把多个 query 合并成同一组 running max/sum。
6. **分块（$T$ 很大时）**：沿 key 维分块计算每个抽样 query 的 logits，用该 query 自己的 running max/sum 做 online 归一化，最后再跨 query 平均；内存峰值 $O(H_q\cdot s\cdot B_T)$。

参考伪代码：

```python
# q: [Hq, T, d], k: [Hkv, T, d]  (post-RoPE, fp32)
k = repeat_kv(k, Hq // Hkv)                     # [Hq, T, d]
S = sample_query_positions(T, s, query_fraction)  # 长度 s，升序
scores = torch.zeros(T, device=q.device, dtype=torch.float32)
for qpos in S:
    logits = (q[:, qpos, :] @ k.transpose(-1, -2)) / math.sqrt(d)  # [Hq, T]
    logits = logits.masked_fill(mask_after(qpos), float("-inf"))
    p = torch.softmax(logits, dim=-1)           # 每个 query 独立归一化
    scores += p.sum(dim=0)                      # 对 heads 求和
scores /= len(S)                                # token sink score ŝ_l,i
```

### 3.4 工程接入点与 flash 兼容性

**KIVI 模型（本仓库，fork 副本）**：`models/llama_kivi.py` 的 `LlamaFlashAttention_KIVI.forward` 在 RoPE 之后、调用 `_flash_attention_forward` 之前已经有 `query_states` 与 `key_states`（形状分别为 `[B, Hq, T, d]`、`[B, Hkv, T, d]`）。在这一点加默认关闭的只读校准分支，直接读取这两个张量计算 proxy，不需要修改 flash kernel、不触碰 9 元组 cache、不改变注意力输出。

**标准 HF 模型（校准进程的独立模型）**：若不修改模型代码，可注册只读 hook：

- hook `self_attn.q_proj` 与 `self_attn.k_proj` 输出，拿到 pre-RoPE 的 Q/K；
- hook `self_attn.rotary_emb`（或从层输入）拿到 `cos/sin` 与 `position_ids`，补一次 RoPE；
- 再按 3.3 计算抽样 query 注意力。

两种方式都只读、不修改模型输出；proxy 计算放在校准进程或默认关闭的运行时开关内。

**在线 prefill 选择（后续阶段）**：KIVI prefill 在 attention 之后才量化写入 cache，因此可以在 `apply_rotary_pos_emb` 之后、cache 更新/量化之前用同一套计算得到当前序列的代理分数，再交给"哪些 token 进入 FP protected pool"的判定。离线校准与在线选择共用同一个分数函数。

### 3.5 开销估算

以 $T=4096$、$H_q=32$（Llama-3.1-8B GQA）、$d=128$、$s=16$ 为例：

| 方案 | 每层 logits 元素数 (fp32) | 显存/层 | 相对完整 QK^T 计算量 | 随 $T$ 增长 |
| --- | --- | --- | --- | --- |
| exact（$T\times T$） | $32\times4096^2$ | ~2.1 GB | 100% | $O(T^2)$ |
| 抽样 query（$s=16$） | $32\times16\times4096$ | ~8 MB（分块更低） | ~0.4% | $O(T)$ |
| key-norm | $O(T)$ | 可忽略 | 可忽略 | $O(T)$ |

抽样 proxy 不要求 flash attention 返回权重，也不依赖完整注意力矩阵；对 $T$ 没有平方级限制，适合 4k 以上校准与在线 prefill。

### 3.6 模块与接口设计

计划新增：

```text
kivi_sink/
  sampled_query_proxy.py     # sample_query_positions / sampled_query_attention_scores
  bench/calibration.py       # 增加 --proxy_method sampled_query 及参数透传
  selection.py               # 增加 selection=sampled_query（proxy token 选择）
  bench/report.py / proxy_metrics.py  # 复用 recall@m / jaccard@m / 相关性报告
tests/
  test_sampled_query_proxy.py
```

接口草案：

```python
def sample_query_positions(
    seq_len: int,
    num_queries: int = 16,
    query_fraction: float = 0.25,
    mode: str = "stratified",       # "stratified" | "last" | "random"
    seed: int = 0,
) -> torch.Tensor: ...

def sampled_query_attention_scores(
    query: torch.Tensor,            # [B, Hq, T, d] post-RoPE
    key: torch.Tensor,              # [B, Hkv, T, d] post-RoPE
    query_positions: torch.Tensor,  # [B, T] absolute position ids
    *,
    valid_mask: Optional[torch.Tensor] = None,   # [B, T] bool
    num_queries: int = 16,
    query_fraction: float = 0.25,
    mode: str = "stratified",
    chunk_size: Optional[int] = None,            # 沿 key 维分块
) -> torch.Tensor:                                # [B, T] float32 scores
```

校准 CLI（已实现，在现有 `kivi_sink/bench/calibration.py` 参数基础上增加）：

```text
--mode proxy --proxy-method sampled_query
--num-proxy-queries 16 --query-fraction 0.25
--proxy-query-mode {stratified,last,random} --proxy-query-seed 0
--proxy-chunk-size 0
```

选择端到端 CLI（已实现）：`scripts/m2_oracle.py --selection sampled_query --proxy_num_queries 16 --query_fraction 0.25`（另支持 `--proxy_query_mode` / `--proxy_query_seed` / `--proxy_chunk_size`）。

校准 JSON 中 proxy 字段复用现有 schema，并记录 `proxy_method`、`proxy_num_queries`、`proxy_query_mode`、`proxy_chunk_size`，便于复现。KIVI flash 路径的只读 hook 点为 `LlamaFlashAttention_KIVI.forward` 中 RoPE 之后、flash attention 之前：仅当调用方在 attention 实例上设置 `sampled_proxy_hook` 可调用对象时才触发，默认路径不做任何额外工作。

## 4. 实现阶段划分与计划

| 阶段 | 内容 | 交付物 | 验收标准 |
| --- | --- | --- | --- |
| **P1 核心算法与单测（CPU，约 1–2 天）** | 实现 `sample_query_positions` 与 `sampled_query_attention_scores`（确定采样、GQA、causal/padding mask、分块、fp32）；构造合成 Q/K 与已知 attention 数据 | `kivi_sink/sampled_query_proxy.py`、`tests/test_sampled_query_proxy.py` | 当 $s\ge W$ 时与 exact `attention_mass_from_weights` 误差 < 1e-5；mask/GQA/分块等价；输出非负、归一化；确定性可复现 |
| **P2 校准侧接入与 proxy 有效性（GPU，约 2–3 天）** | 在独立校准进程接入 post-RoPE Q/K 采集（KIVI fork 只读分支或 HF hook）；支持 `--proxy_method sampled_query`；用 `--mode both`/同一样本评估 proxy 与 exact 相关性；扫 $s$ 与 `query_fraction` | `bench/calibration.py` 扩展、GPU 校准 JSON、proxy 指标报告 | 残差区 `recall@4/8`、`jaccard@4/8`、残差 token Spearman、层 $A_l$ Spearman、跨样本稳定性全部产出；`recall@8` 明显高于 chance（对照 key_norm=0），建议 ≥0.25；层 $A_l$ Spearman ≥0.6（阈值可按实测校准） |
| **P3 选择端到端验证（GPU，约 1–2 天）** | 将 sampled_query 接入 token 选择路径，跑同层计划 PPL：对照 attention 7.0635 与 key_norm 7.1104；扫 $s\in\{1,4,8,16,32\}$ 与窗口；记录额外耗时 | `selection.py` 扩展、PPL 对照结果、开销测量 | PPL 明显优于 key_norm、向 attention 靠近（建议至少恢复 key_norm→attention 差距的 50%，即 ≤7.087）；额外 prefill 开销可接受（建议 <5% 或绝对时间记录后定阈值） |
| **P4 KIVI flash 路径只读接入与回归（约 1–2 天）** | 在 `models/llama_kivi.py` 的 RoPE 后 / flash 前加默认关闭的只读 proxy 分支；验证默认关闭时输出逐位不变、9 元组 cache 不变；评估 4k 及以上长上下文校准与在线 prefill 可行性 | 默认关闭开关、回归测试记录 | 默认路径 FP16 / KIVI default / M3 主方法结果与改动前一致（容差内）；proxy 分支不改变 attention 输出、不改变 cache 9 元组；4k 校准可运行且无 OOM |
| **P5 归档与文档（约 1 天）** | 汇总 proxy 有效性、PPL 与开销结果到 `docs/sink_protection_results.md`；更新 `docs/m1_sink_calibration.md`（proxy 章节）与报告相关内容；如不达标，给出改进/回退结论 | 结果小节、更新后的文档 | 所有数字有产物路径与命令；结论明确（采用 / 不采用 / 需继续优化） |

**总工期估计：约 1–1.5 周**（GPU 实验结果依赖集群可用时间）。

**里程碑门禁：**

- **Gate 1（P1 结束）**：核心函数单测全通过，与 exact 的等价性测试通过；
- **Gate 2（P2 结束）**：proxy 有效性指标齐全且残差区 recall 明显高于 chance；否则先分析失败原因（采样窗口、head 聚合、RoPE/GQA bug）再决定是否进入 P3；
- **Gate 3（P3 结束）**：PPL 相对 key_norm 有明确改善；记录最优 $s$/窗口的成本收益；
- **Gate 4（P4 结束）**：默认路径无回归、cache 契约不变。

## 5. 风险与应对

| 风险 | 表现 | 应对 |
| --- | --- | --- |
| Query 抽样偏差 | 只取最后 query 或最后窗口时，排序与 exact 有系统性差异 | 默认分层等距；扫 `query_fraction`（0.25/0.5/1.0）与 `s`；必要时改为全窗口分层或分层随机并固定 seed；在报告中同时给出多个窗口的结果 |
| RoPE / GQA / mask 实现错误 | proxy 相关性异常偏低或与 exact 不等价 | P1 用合成数据做因果掩码、GQA、分块与等价性单测；P2 先用 `--mode both` 同一次 forward 对照逐层验证 |
| 长序列显存/延迟 | $s$ 大或 $T$ 很长时临时 logits 过大 | 沿 key 维分块（`chunk_size`），每 query 独立 online 归一化；按层算完即释放；记录峰值与耗时 |
| 精度不足以替代 attention | PPL 接近 key_norm 或 recall 仍低 | 增加 $s$ / 改窗口；调整 head 聚合或按 head 加权；与 activation outlier 等辅助信号组合；若仍不达标，回退为"仅用于长上下文诊断"并明确结论 |
| 对默认推理路径的侵入 | 影响 KIVI cache 契约或基线复现 | proxy 计算默认关闭、只读；不改 9 元组与量化流程；P4 做逐位/容差回归 |

## 6. 验证命令

CPU 单测（已通过）：

```bash
python -m unittest tests.test_sampled_query_proxy -v
python -m unittest discover -s tests -v
python -m kivi_sink.bench.calibration --synthetic --mode both \
    --proxy-method sampled_query --num-proxy-queries 16 \
    --query-fraction 0.25 --samples 2 --max-length 64 \
    --output results/sink/calibration/synthetic_sampledq.json
```

GPU 校准（proxy 有效性，独立校准进程；GPU 任务用 `nohup` 保持后台运行）：

```bash
mkdir -p logs
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --mode both \
    --proxy-method sampled_query --num-proxy-queries 16 \
    --query-fraction 0.25 --max-length 512 --samples 8 \
    --output results/sink/calibration/llama31_proxy_sampledq.json \
    > logs/proxy_sampledq_calibration.log 2>&1 &
```

GPU 选择端到端 PPL（同层计划，对照 attention 7.0635 / key_norm 7.1104）：

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 1 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 320 --force_prefix 0 --selection sampled_query \
    --proxy_num_queries 16 --query_fraction 0.25 \
    --configs attention \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_oracle_sampledq.json \
    > logs/m2_oracle_sampledq.log 2>&1 &
```

## 7. 当前实现状态（2026-12-21）

- `kivi_sink/sampled_query_proxy.py`：`sample_query_positions`、`sampled_query_attention_scores`、`apply_rope_qk` 已实现；
- `tests/test_sampled_query_proxy.py`：19 项 CPU 单测通过（全量 proxy 与 exact 等价、分块等价、GQA、padding mask、RoPE、capture hooks 等；全量 500 项测试通过）；
- `kivi_sink/bench/calibration.py`：`--proxy-method sampled_query` 及采样参数、`SampledQueryCapture`（hook q/k_proj + position_embeddings/rotary_emb，支持 eager 与 SDPA）、合成模式均已接入；
- `kivi_sink/prototype.py` / `kivi_sink/selection.py` / `scripts/m2_oracle.py`：`mode/--selection sampled_query` 已接入在线选择与 PPL runner（`proxy_num_queries` 等参数）；
- `models/llama_kivi.py`：`LlamaFlashAttention_KIVI.forward` 增加默认关闭的只读 `sampled_proxy_hook` 调用点；
- **GPU P2 已通过**（`llama31_proxy_sampledq.json`，8×512，s=16，qf=0.25）：token Spearman 0.9374、层 $A_l$ Spearman 0.9955、残差区 recall@4 0.7148（chance 0.0078）、稳定性 0.9763；
- **GPU P3 已通过**（`llama31_oracle_sampledq.json`，320 槽，`configs attention`）：PPL **7.05416**（vs exact attention 旧口径 7.0635 / key_norm 7.1104 / KIVI default 7.4027），耗时 360.95 s，峰值 20.33 GB；
- **待 GPU 执行**：同 commit exact attention 对照、$s$/`query_fraction` 扫描、LongBench 8 任务、4k/8k 长上下文与默认路径回归。
