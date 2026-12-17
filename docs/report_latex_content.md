 # 开题报告内容记录（report-latex 同步稿）

> 本文件是 `report-latex/` 目录下 LaTeX 开题报告正文的**完整内容记录**，作为后续修改与同步的单一编辑入口。
> 修改本 md 文件后，告知 Claude 即可把改动同步回对应的 tex 文件。
>
> ## 源文件映射
>
> | md 内容 | 对应 tex 文件 |
> | --- | --- |
> | 「封面与元信息」 | `report-latex/config.tex`（`\reportsetup{...}`） |
> | 「正文」各章节 | `report-latex/body/proposal.tex` |
> | 「参考文献」 | `report-latex/reference-proposal.bib` |
> | 文档骨架（不动） | `report-latex/main.tex`（`\input{body/proposal}`、`\bibliography{reference-proposal}`） |
>
> ## 同步约定
>
> - 章节层级：`#` = `\section`，`##` = `\subsection`，`###` = `\subsubsection`（当前正文未用到）。
> - 正文中的 `[@key]` 对应 tex 中的 `\cite{key}`，key 见文末参考文献表。
> - 行内公式保留 LaTeX 写法（`$...$`），独立公式保留 `$$...$$`（对应 `\begin{equation}`）。
> - Markdown 表格对应 tex 的 `table` + `tabular`；表题与 `\label` 以「表 X.Y」形式标注在表格上方。
> - 粗体、斜体、加粗小标题（如「**理论意义。**」）对应 tex 的 `\textbf{...}`。
> - 无序列表 = `itemize`，有序列表 = `enumerate`；结尾的 `\section*{说明}` 记录为「说明（无编号章节）」。
> - 标 ⚠️ 的文献条目表示作者名单 / 年份 / 编号尚未联网核对；标「（待补）」的段落表示数据或结论尚未产出，同步 tex 前需先确认或删除。

---

## 封面与元信息（config.tex）

| 字段 | 值 |
| --- | --- |
| 论文题目 | 固定 FP 预算下的 KV Cache Sink 保护\\前缀检测、层间分配与近端远端切分 |
| 作者 | 黄保嘉 |
| 学号 | 23322002 |
| 导师 | 胡淼 |
| 时间 | 2026 年 12 月 |
| 院系 | 计算机学院 |
| 专业 | 保密管理 |
| 参考文献目录样式 | nonserial（不带序号） |

文档类：`sustech-gs-report`，选项 `degree=bachelor, language=chinese, type=proposal, fontsets=external`；编译方式 xelatex。

导言区额外宏包：`multirow`、`ragged2e`、`algorithm2e`（boxed, linesnumbered, algochapter）、`gbt7714`（sort&compress）；引用样式 `\citestyle{super}`，文献样式 `sustech-gs-report-numeric`；`\graphicspath{{figures/}}`。

---

# 正文（body/proposal.tex）

> 文件头注释：`% 中山大学本科毕业设计（论文）开题报告正文。当前版本已纳入前期实验与阶段性进展。`

# 1 选题背景与意义

## 1.1 研究背景

大语言模型在长上下文理解、复杂推理与多步规划等任务中的能力不断增强，但推理阶段的显存开销已成为实际部署的主要瓶颈。自回归生成需要缓存历史 token 的 Key/Value 向量，KV Cache 的显存占用随序列长度线性增长，在长上下文场景下甚至超过模型权重本身 [@liu2024kivi; @hooper2024kvquant]。

训练后量化是压缩 KV Cache 的主流路线之一。KIVI 采用 K per-channel、V per-token 的非对称量化，并保留最近一段全精度 residual window [@liu2024kivi]。然而，量化误差在不同 token 上的影响并不均匀：序列开头少数 token 会吸收异常高的注意力质量，形成 attention sink [@xiao2024streamingllm]；这些 token 一旦被低比特量化，误差会通过注意力机制持续放大。

已有工作从注意力分布与量化敏感度两个角度表明 Transformer 存在层间异质性：PyramidKV 观察到浅层的注意力分布相对均匀、深层则高度集中在少数 token 上 [@cai2024pyramidkv]，CAKE 据此按层的注意力离散度分配不同的保留预算 [@qin2024cake]；在 KV 量化侧，SqueezeAttention 报告 2-bit 量化下各层敏感度差异明显 [@huang2024squeezeattention]，KVTuner 的层敏感度搜索同样给出显著不一致的层间精度需求 [@li2025kvtuner]。

然而现有 sink 保护策略大多是全局统一的：固定保护前 $N$ 个 token，或所有层采用相同的保护强度。在层间异质性成立的前提下，统一策略只有两种失败方式：在 sink 弱的层浪费全精度槽位，或在 sink 强的层保护不足。层间混合精度工作虽然承认层间差异，但调整的是比特宽度或“近期 token 的全精度比例”，并不改变“哪些 token 被保护”；token 级保护工作则相反，承认 token 之间的差异却不区分层。

更关键的是，KIVI 的残差窗本身已经是一份“按时间近邻”分配的 FP 预算：最近 $R$ 个 token 始终以 FP 读取。这意味着在固定 FP 预算下，模型级前缀、层间散落保护与残差窗三者争用的是同一份预算，而现有工作很少在相同字节口径下显式比较它们。本文因此把问题表述为固定 FP 预算的切分问题，即 $B_l=fp+P_l+R$：$fp$ 是模型级前缀先验，$P_l$ 是层间异质的远端散落保护，$R$ 是全局近端残差窗，并在此框架下回答“近端还是远端更值得花字节”。原计划中的 decode 期延迟量化已通过三组实验得到可解释的负结果并收口，不再作为主链路。

## 1.2 研究意义

**理论意义。** 本文将 KV Cache 量化中的 sink 保护表述为固定 FP 预算下的切分问题，并拆成三个可分别验证的部分：近端残差窗与远端散落保护如何切分同一份预算、层间 sink 依赖能否作为散落预算的分配依据、模型级前缀能否由校准数据自动检测并跨模板复用。三者分别对应“预算切分”“分配依据”与“结构先验”，其结论有助于理解量化误差在层与 token 上的传播规律，也能为后续的混合精度 cache 设计提供可复现的实验依据。decode 新 token 的延迟量化作为一条已被检验的负结果一并归档，明确了该方向的能力边界。

**应用价值。** 本文不训练模型、不改变 KIVI 的 K per-channel / V per-token 量化格式，只在固定有效 FP byte budget 下调整“多少预算给近端残差窗、哪些层与哪些 token 使用 FP”。若方法有效，可在几乎相同的显存预算下提升长上下文与长输出任务的精度，为单卡部署长上下文模型提供一条低成本的工程路径。本文还会明确 fake-quant、逻辑双池与 kernel 原型三档实现的能力边界，避免把算法收益误报为真实加速。

# 2 国内外研究现状

## 2.1 KV Cache 量化

KV Cache 量化的核心是在低比特表示下控制量化误差。KIVI 采用 K per-channel、V per-token 的非对称量化，并以 residual window 保留最近 token 的全精度表示，是本文的固定底座 [@liu2024kivi]。KVQuant 通过 pre-RoPE Key 量化与非均匀量化支持超长上下文 [@hooper2024kvquant]；后续工作还从旋转变换、混合压缩、层间混合精度等角度继续降低量化误差：QuaRot 通过旋转消除离群通道 [@ashkboos2024quarot]，TurboQuant 把随机旋转与近最优标量量化结合，给出与数据分布无关的在线向量量化方案 [@zandieh2025turboquant]，KVTuner、SqueezeAttention 等则按层敏感度分配比特宽度 [@li2025kvtuner; @huang2024squeezeattention]。总体趋势是量化粒度越来越细、变换越来越复杂，但多数方法仍对所有层、所有 token 采用统一的精度策略，或只优化单一压缩维度。

## 2.2 Attention Sink 与 token 级保护

StreamingLLM 发现保留初始 sink token 与滑动窗口可以稳定长上下文生成 [@xiao2024streamingllm]，奠定了 attention sink 的经验基础。KVSink [@su2025kvsink] 等工作进一步指出初始前缀并不覆盖全部 sink，sink token 在量化后会产生显著激活异常，并提出在量化场景下识别与保护 sink token。ZipCache [@he2024zipcache]、OTT 等 token 级方法通过显著性或离群值识别重要 token，并对其保留更高精度。这类方法证明了 token 级保护的有效性，但保护预算通常是全局固定的，未显式考虑层间差异，也未把保护的 FP 预算与 KIVI 式残差窗放在同一字节口径下比较。

## 2.3 层间与多粒度精度分配

层间混合精度方法根据层敏感度分配不同比特宽度。KVTuner 用敏感度驱动的离线搜索与层间聚类，为每层与 K/V 分别确定比特宽度 [@li2025kvtuner]；PM-KVQ、KV-COBRA 等工作分别从块敏感度、层重要性与压缩配置搜索的角度推进了这一方向；SqueezeAttention 则在 2-bit 档位上按层敏感度分配 K/V 比特 [@huang2024squeezeattention]。与 token 级保护最接近的是 KVmix 的近期全精度比例：它按层重要性决定每层保留多少最近的全精度 token [@li2025kvmix]，但保护对象由“近期性”而非注意力分布决定。

总体而言，层间分配工作调整的是“每层多少比特、保留多少近期 token”，token 级保护工作调整的是“哪些 token 保留高精度”，两者都未把“层间预算 + sink 特定的 token 选择”合在一起，也未在等字节口径下比较这两者与近端残差窗的相对价值。

## 2.4 研究空白

综上，本文将问题拆成三个可分别验证的部分：

1. 预算切分：近端残差窗与远端 sink 保护争用同一份 FP 预算，等字节下如何切分最优；
2. 分配依据：层间 sink 依赖是否存在稳定异质性，能否作为散落保护预算的分配依据；
3. 结构先验：固定前缀长度能否由校准数据自动检测，并在换模型、换模板时保持可移植。

层间预算与 token 级保护的联合、按近期性保留 FP 的做法均非本文首创（KVmix 已按层分配近期全精度比例，KIVI 的残差窗本身就是近期 FP），本文不主张单一机制的原创性，而是主张：把每层 FP 预算显式写成 $B_l=fp+P_l+R$，在同一字节口径下检验三者的相对价值，并给出前缀自动检测与“按侧排除残差窗”的可复现实现。

# 3 研究内容、目标与拟解决的关键问题

## 3.1 研究目标

在固定 KIVI 量化配置与固定有效 FP byte budget 下，构建并验证一套 sink-aware 的 FP 预算切分方法，并把预算在“近端残差窗”与“远端 sink 保护”之间的切分作为核心问题。研究目标统一表述为

$$B_l = fp + P_l + R,$$

其中 $fp$ 为模型级前缀长度（各层相同，由校准自动检测并写入登记表），$P_l$ 为第 $l$ 层的远端散落保护槽（层间异质），$R$ 为 KIVI 残差窗长度（全局统一）。据此回答三个研究问题：

- **RQ1**：在每层固定 $B_l$ 时，预算应更多分配给近端的残差窗 $R$，还是远端的散落保护 $P_l$？二者是否可互相替代，最佳的等字节切分在哪里？
- **RQ2**：在相同 FP 预算下，基于层间 sink 依赖分数分配散落保护预算，是否优于 uniform（层间统一）、random（随机选择保留高精度的 token）、reverse（按 sink 重要程度倒序）等分配策略？
- **RQ3**：固定前缀 $fp$ 能否由校准数据自动检测得到，并在换模型、换模板时保持可移植，从而避免手工硬编码？

预实验已将主方法固定为 $A_l$ 层间分配 + 在线 attention 选 token；层间分配策略的单独贡献作为诊断项（在当前 320 槽预算下贡献很小），主证据放在 $R/P$ 等字节切分、在线 token 选择与前缀先验上。原“decode 期延迟量化”已通过三个口径的实验得到可解释的负结果，作为阶段性结论单独归档。

## 3.2 研究内容

1. attention 统计与 token sink score：实现只读 hook 或独立校准进程，支持 exact 与 proxy 两种模式。exact 用于 eager attention（`output_attentions=True`）的计算方式：它物化完整的注意力矩阵，显存随 heads $\times T^2$ 增长，因此只用于短窗口诊断，并作为验证 proxy 的 ground truth；proxy 用于 SDPA / flash attention 这类不返回注意力权重的计算方式：通过只读 forward hook 读取 `k_proj` 输出，以对 RoPE 不变的 per-token key norm 作为替代分数，用于长上下文校准与在线路径；
2. 层间 sink 依赖度量与预算分配：实现 attention-only、quant-error-only、combined、uniform、random、reverse 等策略，并用最大余数法保证总预算守恒，输出每层 $P_l$ 与 $B_l=fp+P_l+R$；
3. 在线 prefill 保护与 token 级混合精度 cache：离线只输出层预算向量，在线按当前序列注意力在排除预填残差窗后选择具体 token；
4. 前缀自动检测与预算切分：在校准阶段由 $c_l(k)$ 曲线检测模型级共享前缀 $fp$ 并登记复用；在固定 $B_l$ 下扫描残差窗 $R$ 与散落保护 $P_l$ 的等字节切分，decode 回归 KIVI 原生残差窗（不再有观察窗与动态槽）；
5. 实验验证：在 LongBench 与 GSM8K 上完成最小闭环对比，并完成 $B_l$ 等字节扫描、$R$ 敏感性、前缀检测回归与 $A_l$ 稳定性实验 [@bai2024longbench]。

## 3.3 拟解决的关键问题

1. **近端与远端的等字节切分**：残差窗 $R$ 与散落保护 $P_l$ 争用同一份 FP 预算，需要在固定 $B_l$ 下构造等字节对照，并说明 $R$ 同时改变 K 的分块量化粒度这一混淆；
2. **层间 sink 依赖是否显著且稳定**：若各层 $A_l$ 差异很小，散落预算分配退化为 uniform，需要引入量化误差项或 head 级统计；
3. **attention mass 能否预测量化代价**：注意力集中不等于量化误差大，需要通过 oracle 与代表层诊断验证排序有效性；
4. **在线选择是否优于静态 top-$k$**：需要构造“静态组内 top-$k$”与“在线 prefill 选择”的对照，隔离机制收益；
5. **前缀检测的可移植性**：换模板、去掉 BOS 或加入 system prompt 后，$fp$ 必须重新检测且登记表不得静默复用旧值；
6. **预算口径的公平性**：所有方法必须在相同模型、相同 KIVI 配置、相同残差窗与相同有效 FP byte budget 下比较，并报告元数据开销。

# 4 研究方案与技术路线

## 4.1 总体技术路线

本节说明 3.2 中各项研究内容在运行时的串联关系，即“谁产出什么、下一阶段消费什么”。整个方法只在 KIVI 现有量化路径上增加一个“是否进入量化器”的判定，按运行阶段串成一条链：离线校准（模型级，一次）产出层分数 $A_l$、逐位置注意力分数与前缀检测结果 $fp$；层间预算阶段把 $A_l$ 与总预算落实为每层 $P_l$，并给出 $B_l=fp+P_l+R$；在线 prefill 先校验序列前缀，再用当前序列的注意力分布把 $P_l$ 落实为具体的 FP 保护 token；decode 期回归 KIVI 原生残差窗，不再做逐 token 决策。三段 cache（FP protected pool、KIVI quantized pool 与 recent FP window）在 attention 中分段计算，并用 online softmax 合并 [@dao2022flashattention]。各阶段的输入输出如下表。

表：研究链路与阶段性产出（`\label{tab:pipeline}`）

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| 离线校准 | 校准语料、层/头/token attention 统计 | 层分数 $A_l$、逐位置分数、前缀检测 $fp$ 与登记表 |
| 层间预算 | $A_l$、全模型散落预算 $P_{\text{total}}$、$R$ | 每层 $P_l$ 与 $B_l=fp+P_l+R$ |
| 在线 prefill | 当前测试序列、登记表、每层 $P_l$ | FP 保护 token 集合（按侧排除残差窗）、KIVI 量化 cache |
| 解码期 | 新生成 token | 回归 KIVI 原生残差窗，无逐 token 决策 |
| 评测 | LongBench、GSM8K、PPL | 精度、有效 FP bytes、逻辑显存与开销 |

## 4.2 层间 sink 依赖度量与预算分配

对第 $l$ 层、token $i$，以 prefill query 与 head 上的平均注意力定义 token sink score：

$$
s_{l,i} = \frac{1}{|Q|}\sum_{q\in Q}\sum_h \alpha_{q,h,i}.
$$

对每个校准样本取 top-$M$ token 的注意力质量之和，再跨样本平均得到 $A_l$。给定全模型合计的散落保护预算 $P_{\text{total}}$（$R$ 与 $fp$ 不计入其中），按层分数比例分配 $P_l$，并用最大余数法保证 $\sum_l P_l=P_{\text{total}}$；层分数接近时允许某些层 $P_l=0$。每层的 FP 预算为

$$B_l = fp + P_l + R,$$

其中 $fp$ 为模型级常量、各层相同，$P_l$ 层间异质且 $P_l\propto A_l$，$R$ 为全局系统参数、必须是 group size 的整数倍。$fp$ 由离线校准的前缀检测写入登记表，键为 $(\text{model\_id},\text{template\_hash},\text{calibration\_hash})$；检测规则为

$$k^* = \min\left\{k : \#\{l : c_l(k)\ge\tau\} \ge \theta L\right\},$$

即要求至少 $\theta$ 比例的层、其前 $k$ 个 token 的注意力质量 $c_l(k)$ 不低于 $\tau$。判据刻意保守：低估只会多花几个槽，高估则每层都白扔槽。当前默认 $\tau=\theta=0.5$、$K_{\max}=8$。

## 4.3 在线选择与按侧排除残差窗

在线 prefill 阶段只使用离线得到的 $P_l$，具体保护哪些 token 由当前序列的注意力分布决定，从而避免把校准样本的 token 位置迁移到测试序列。保护集合为 $[0,fp)$ 与在 $[fp,\,T-r_{\text{side}})$ 上按当前序列注意力选出的 top-$P_l$；这里按 K/V 两侧各自排除预填残差窗：$r_V=\min(T,R)$，$r_K=T\bmod R$（$T\bmod R=0$ 时无残差窗）。原因是 KIVI 在 prefill 已把最近 $R$ 个 V token 与最近 $T\bmod R$ 个 K token 以 FP 保存，再保护它们等于白花预算：以 320 槽、$T=512$ 的真实注意力冻结索引统计，$R=128$ 时 V 侧 46.56% 的保护槽落在 $[T-R,T)$ 内（32 层全部受影响，中位数 50%，最大 83.33%），$R=256$ 时升至 68.75%；$T\bmod R\ne 0$ 时 K 侧同样有 43%--46% 落在其残差窗内。decode 阶段回归 KIVI 原生规则：新 token 的 K/V 追加进残差窗，窗口到期后 K 整块量化、V 每步滑出 1 个 token，静态保护集合保持不变。

## 4.4 实验方案

**模型与量化。** 主模型为 Llama-3.1-8B-Instruct，主量化配置为 KIVI 2-bit、group size 32；4-bit 作为补充。当前实验环境为 RTX 3090（24GB），LongBench 的 prompt 截断到 4096 token；FP16、KIVI-2、KIVI-4 三组配置可通过多进程并行运行。主方法为“前缀检测 $fp$ + $A_l$ 层间散落保护 + KIVI 残差窗 $R$”；核心实验固定 $B_l$，在 $R$ 与 $P_l$ 之间做等字节切分。层间统一固定窗口与 uniform 分配作为同预算对照。

**数据与任务。** 主实验使用 LongBench 的 8 个默认任务；长输出行为使用 GSM8K 验证；PPL 作为辅助指标。由于 8B 模型在 24GB 卡上的 prefill logits 开销较大，16k 以上上下文在预实验中暂不作为主表设置。

**对比方法。** FP16、KIVI 默认全量化、同预算固定窗口、仅保护前缀、随机选择、prefill 全保护上界；固定 $B_l\in\{32,64,128\}$ 的等字节 $(R,P)$ 网格（$R$ 取 32 的倍数）；大残差窗 $R=1024$ 且无保护的“纯近期”对照；均匀分配、反向分配、仅注意力分配、仅量化误差分配、组合分配等层间分配策略作为诊断项（预实验显示其 PPL 全距约 0.0018，不进入主表）。所有方法统一模型、tokenizer、生成参数、KIVI 配置、残差窗与有效 FP byte budget，并报告元数据与索引开销。等字节比较时需说明 $R$ 同时改变 K 的分块量化粒度。

**实现阶段。** 先做 fake-quant 原型通过 PPL 验证算法收益，再做逻辑双池与分段 attention 的正确性验证；最后以 section profiling 定位热点并实现 fused segmented decode kernel 原型（torch 参考实现 + Triton GPU 内核）。效率主张严格分层：只有 Triton kernel 在相同输出长度与相同 KV 状态下的实测通过后，才报告延迟/显存结论；torch 参考实现与纯 PyTorch 原型开销不作为加速证据。

**可复现性。** 预测脚本支持按样本增量写盘与断点续跑，避免长实验中断后从头开始；每次运行记录模型、量化参数、prompt 与生成长度等配置元数据，用于防止不同实验混用。

# 5 可行性分析

## 5.1 理论可行性

KIVI 已提供透明、可复现的量化路径，本文只改变“哪些层、哪些 token 进入量化器”，不重新设计量化格式；attention sink 的既有研究为 sink 保护提供了充分动机；层间混合精度与 token 级保护工作已分别验证各自维度上的有效性 [@li2025kvtuner; @li2025kvmix; @he2024zipcache]，说明本文方向成立；online softmax 与分段 attention 是成熟技术 [@dao2022flashattention]，三段 cache 的合并有明确数学形式。

## 5.2 技术可行性

仓库已具备 KIVI 的 Llama 实现、LongBench 入口与效率测试脚本；当前已完成非 GPU 部分的静态检查、配置补齐与基线记录工具，GPU 端的 CUDA 算子编译、示例链路与基线运行已在实验机上执行。实现上采用独立模块（对应项目代码的 kivi_sink 目录），只新增统计与分数原型，不修改原有模型与量化实现，保证原有基线可回归。

## 5.3 实验条件

实验机为 RTX 3090（24GB）。单张 3090 可以容纳 Llama-3.1-8B 的 FP16 权重，但 prefill 阶段的全位置 logits 会显著增加显存占用，因此 LongBench 统一截断到 4096 token；8k 需要进一步优化 logits 计算，16k 以上留作后续更大显存实验。并行实验采用“每进程一张卡、并行跑不同配置”的方式。模型权重切分在预实验阶段不做：KIVI 的自定义 CUDA 算子没有多卡 device guard，当前实现下不可靠；待算子与加载路径优化后再评估其可行性，届时可将更多显存用于更长上下文。模型与数据已通过 ModelScope 和本地缓存准备，实验脚本支持后台运行、GPU 选择与断点续跑。

## 5.4 预实验数据与可行性验证

为验证“在固定 KIVI 量化下，少量 sink token 的 FP 保护是否值得做”，本组已完成模拟量化（fake-quant）预实验。模型为 Llama-3.1-8B-Instruct，KIVI 2-bit（K per-channel、V per-token，group size 32，residual length 128）；评测口径为 WikiText-2 decode-based PPL：8 个窗口 ×（512 prefill + 2048 decode），共 16384 个 decode token。KIVI 全量化 baseline 的 PPL 为 7.4027；主方法与对照使用相同的 320 个 FP 槽位（约 prefill token 总数的 1.95%）。

表：Prefill sink 保护的 PPL 预实验结果（Llama-3.1-8B，KIVI 2-bit）（`\label{tab:ppl-prelim}`）

| 方法 | PPL | $\Delta$ vs KIVI | 恢复 all_prefill 收益 |
| --- | --- | --- | --- |
| KIVI default（全量化） | 7.4027 | -- | -- |
| Sink attention（$A_l$ 分配 + 在线选 token，320 槽） | 7.0635 | +0.3392 | 91.4% |
| 层间统一固定窗口（同 320 槽） | 7.3477 | +0.0550 | 14.8% |
| all_prefill（prefill 全保护，上界） | 7.0314 | +0.3713 | 100% |

从表中可以看到：在约 2% 的 token 预算下，sink attention 保护恢复了 prefill 全保护上界的 91.4%；同样 320 个槽位、同样不设固定前缀时，固定窗口只恢复 14.8%，两者相差 0.2842 PPL。这说明收益主要来自“选对 token”，而不是单纯多占 FP 存储。补充实验中，随机选 token 为 7.1069，接近仅保护前缀的 7.1076，说明额外的 FP 槽位只有在选对 token 时才产生明显收益。

层间 sink 异质性本身可以用以下指标刻画（Llama-3.1-8B-Instruct，8 个 narrativeqa 校准样本，512 token，top-$M$=4，exact 模式）：

- **集中度的层间差异**：full $A_l$ 在 0.407（层 0）到 0.874（层 2）之间，跨层极差 0.467、变异系数 0.184；均匀参考值为 $M/T=0.0078$，各层平均高出 0.689。
- **前缀依赖的层间差异**：前 2 个 token 的注意力占比 $c_l$ 在 0.397（层 0）到 0.872（层 2）之间。层 0 几乎不形成前缀 sink，而层 1--3 有 82%--87% 的注意力落在前两个 token 上，说明固定前缀保护对不同层的边际价值并不相同。
- **前缀之外的次级 sink**：排除前 2 个位置后的残差 $A_l$ 在 0.029（层 2）到 0.083（层 29）之间，约为均匀参考值 $M/(T-2)\approx 0.0078$ 的 3.7--10.5 倍，即前缀之外可自由分配的注意力集中度同样随层变化。
- **可复现性**：跨样本 pairwise Spearman 为 0.989（该指标对每个校准样本得到一组 32 维层分数向量，两两样本之间计算 Spearman 秩相关后取平均；接近 1 表示各层的相对强弱排序在不同样本之间几乎不变，即层间差异是模型自身的属性而非样本噪声，因此可以离线校准一次、在线复用）。各层 $A_l$ 的 95% bootstrap 置信区间平均宽度仅 0.018，远小于 0.467 的跨层极差。
- **sink 位置的层间差异**：排除前 2 个位置后，各层 top-4 token 集合的两两 Jaccard 重合度平均为 0.184（随机水平约 0.004），其中相邻层为 0.411、层距 $\ge 8$ 的层对仅 0.100；换算成共享 token 数，相邻层平均共享 2.15/4 个，层距 $\ge 8$ 的层对只共享 0.62/4 个。32 层的 128 个 top-4 名额平均只覆盖 33 个不同 token。这说明 sink 位置并非各层共享同一组，而是沿层深度平滑变化：存在一组跨层共享的核心 token，但远距离层之间的 sink 位置已明显不同。另外，不排除前缀时全部 32 层的 top-4 都同时包含位置 0 与 1，即固定前缀在当前设置下总会被注意力选中，只是其在各层的注意力占比差异很大（见上一条）。该指标由 `results/sink/calibration/llama31_both_prefix2.npz` 中保存的逐层 token score 计算。
- **反例对照**：key-norm proxy 的 $A_l$ 跨层极差只有 0.0008、变异系数 0.018（其与 exact 的 token 级 Spearman 为 -0.485，32 层无一为正），其 top-4 的跨层 Jaccard 也只有 0.083（层距 $\ge 8$ 时为 0.037），说明层间异质性不是任何 token 分数都具备的平凡现象，而是注意力分布特有的结构。

LongBench 侧已有初步结果（4k 截断、8 个任务）：FP16 51.32，KIVI default 50.73，强制前缀 + attention 选择 51.07（+0.34 vs KIVI），固定窗口 50.84（+0.11 vs KIVI）。新主方法（$A_l$ 分配 + 在线选 token，无固定前缀，320 槽）的 LongBench 尚未跑完，因此这里只把 LongBench 作为方向一致的指示性证据，不作为最终主表。

在固定 FP 预算切分 $B_l=fp+P_l+R$ 的框架下，第一个诊断（E0）检查"保护槽是否落在残差窗内而白花"：KIVI 在 prefill 对 V 保留最近 $R$ 个 token、对 K 仅保留最近 $T\bmod R$ 个 token，二者本就以 FP 读取。以 320 槽、$T=512$ 的真实注意力冻结索引（`query_fraction=0.25`）统计，$R=128$ 时 V 侧有 **46.56%** 的保护槽落在 $[T-R,T)$ 内（32/32 层均受影响，中位数 50%，最大 83.33%），$R=256$ 时升至 68.75%；$T\bmod R\ne 0$ 时 K 侧同样有 43%--46% 落入其残差窗。因此在线选择区间应按侧收缩为 $[fp,\,T-r_{\text{side}})$，其中 $r_V=\min(T,R)$、$r_K=T\bmod R$。该结果直接说明"近端残差窗与远端保护争用同一份预算"，也表明此前把 $R$ 与 320 槽保护并置比较时，保护一侧实际可用的远端槽位显著少于名义值。产物见 `results/sink/m45/e0/`。

第二个验证（E1）检查前缀检测的可移植性。在 Llama-3.1-8B-Instruct 的 512-token 校准样本上，默认 chat template 检出 $fp=2$（29/32 层支持），去掉模板后降为 1，去掉 BOS 后仍为 1，加入 system prompt 后仍为 2 但登记表 key 随模板改变；四个用例各做 1000 次校准集 bootstrap，检出长度均为 1000/1000 稳定，4 个 registry key 互异。这说明 $fp$ 是模型与模板共同决定的量：第二个槽来自 chat header 而非模型级常数，裸文本的最低安全值是 1 而非 0。默认模板的检出值与手工 $fp=2$ 相同，构造出的 plan 等价，因此 7.0635 的 PPL 结果可沿用；显式的 PPL 重跑留作可选核对。

第三个验证（E2）固定每层 FP 预算 $B_l=R+P_l$，在 $B_l\in\{32,64,128\}$ 上做精确等字节扫描（$R$ 取 32 的倍数，$R=0$ 以 $R=32$ 近似并单独标注）。评测沿用 WikiText-2 decode-based PPL。结果：$B_l=64$ 的最优切分为 $(R,P_l)=(32,32)$，PPL 7.1115（同预算全残差 7.4187）；$B_l=128$ 的最优切分为 $(96,32)$，7.0611（全残差 7.4027）。两档分别较全残差降低 0.307 与 0.342 PPL，约恢复 $R=128\to$ fp16 差距的 63% 与 70%；且都优于 8 倍字节的纯残差窗 $R=1024$（7.2044）。32 token/层的预算仍不足（7.4636），64 token/层即可反超。$B_l=128$ 的内部最优较平（$(64,64)$ 为 7.0656），而 $(32,96)$ 退化到 7.1136，说明残差窗不宜压到 32；约 130 FP token/层之后 PPL 基本饱和。fp16 参照为 6.9165。

第四个验证（E4）在 multi_news 200 条、4k 截断下比较 $R=1024$ 无保护与 $R=128+320$ 保护（两者每层 FP token 为 1024 对 138，约 7.4 倍）。保护行均值为 27.28（旧口径）与 27.01（登记表前缀行），$R=1024$ 为 27.06；逐样本配对平均差为 $+0.21$（95% CI $[-0.25,+0.67]$）与 $-0.05$（$[-0.55,+0.46]$），符号检验均不显著。相对纯 $R=128$（26.63），保护为 $+0.64$（$[+0.24,+1.04]$，$p=0.001$）。按输入长度分桶，33/200 条短于 1024 token 的样本上 $R=1024$ 的 prefill 全部保留 FP，保护行的总账被这部分样本拉平；长上下文的点估计为正，但单桶样本量不足。若以严格的零边界判定非劣，CI 下界为负，尚未通过；需要预先登记非劣边界（如 1.0 Rouge-L）或补任务与样本。

逻辑双池与分段 attention（M5）的标准口径 GPU 验证在同一 plan（$R=128$、$fp=0$、320 槽、plan `de3a3ab60a7b89ac`）上完成：8 窗口 $\times$（512 prefill + 2048 decode）的 dense fake-quant PPL 为 7.05423，开启 `dual_pool` 后为 7.05570，差 $+0.00147$（$+0.02\%$），距 fp16（6.9165）的差距分别为 0.13776 与 0.13923；纯 PyTorch 原型耗时约为 dense 的 2.48 倍。当前 dense 基准 7.0542 比 M3 记录的 7.0635 低 0.0093，二者同 plan，差异来自 M4.5 的 residual-aware 选择区间修复。LongBench 每任务 200 条上，dual-pool 均值为 50.85，与 `m3-method` 前 200 条的 50.94 相差 $-0.09$；1600 条逐样本配对平均差 $-0.090$（95% CI $[-0.221,+0.023]$，符号检验 $p=0.116$），仅 `multi_news` 名义 $p=0.040$，多重比较后不稳健。分段 attention 的线上 softmax 与稠密 softmax 数学等价，GPU 合成校验 decode 最大误差约 $3\times10^{-8}$；三段 partition、账本与空动态 overlay 的 no-op 检查均通过。

在效率侧，已完成 M6 的 profiling 与 fused segmented decode kernel 原型并通过 GPU 验证。profiler 将 attention forward 拆为 attention、score_update、index_maintenance、quantize_dequantize 与派生的 python_overhead 五类，并对每个对照组采用「未挂 profiler 的计时遍 + 挂 profiler 的占比遍」两遍测量，避免 CUDA 同步开销污染延迟；kernel 原型直接从三段 cache 的 compact 存储构造联合 FP 段（保护池、残差窗及对侧反量化位置）与 quant 段（保留 KIVI per-channel K / per-token V 的 code 布局），以在线 softmax 合并两段，不重建长度为 $T$ 的稠密读张量，提供 torch 分块参考实现与 Triton GPU 内核。CPU 合成验证（float32、512 prefill + 64 decode、每层 10 槽）中，dense fake-quant 为 0.298 ms/step，逻辑双池为 0.795 ms/step，torch 参考实现为 1.129 ms/step；后两者输出最大差 $2.2\times10^{-8}$，最终 cache 状态摘要一致。GPU 实测（Llama-3.1-8B，KIVI 2-bit，$R=128$，每层 10 个散落槽，fp16）中：正式 PPL（8 窗口 $\times$（512 prefill + 2048 decode））下 Triton kernel 为 7.05134，M5 dense fake-quant 为 7.05423，逻辑双池为 7.05570（相差 $-0.041\%$ / $-0.062\%$，距 fp16 为 0.13487），逻辑双池账本（约 1.59 GB）与 M5 标准逐字节一致；LongBench 8 个任务各 200 条上 Triton 均值为 50.911，M5 逻辑双池为 50.851，M3 对齐切片为 50.941，各任务差异均在噪声范围内。GPU profiling（batch=1，512 prefill + 128 decode）显示：kivi 原生 79.4、dense 92.0、逻辑双池 182.9、Triton 157.6 ms/step（相对逻辑双池 1.16$\times$，相对 dense 0.58$\times$，峰值显存 15.47 GB，max logit 差 0.078，结构 KV 状态一致）；Triton decode 热点已转移到 $\text{index\_maintenance}$ 的 49.4\%（110.7 ms/step，来自每层每步 Python 侧 `build_kernel_view` 索引构造），其 `attention` 本体仅占 7.1\%（15.9 ms/step，相对逻辑双池 87.0 ms/step 约 5.5$\times$），`quantize_dequantize` 占 22.3\%，`python_overhead` 占 21.2\%；而 dense/逻辑双池的热点仍在 `quantize_dequantize`（45.7\%/45.6\%）。在 batch=8 的正式 PPL 协议下，Triton 耗时 1591.9 s，比逻辑双池（939.1 s）慢 1.70$\times$，原因是逐 batch row 的 Python 循环与更长序列放大了视图构建与 kernel 启动开销；峰值显存 15.35--15.52 GB 由模型权重主导，9 元组 dense cache 仍同时维护，因此不主张显存或端到端加速收益。效率结论限定为：Triton 内核在数值与任务指标上与逻辑双池对齐，batch=1 解码下 kernel 本体显著更快并带来 1.16$\times$ 端到端改善，后续需要缓存索引/缓冲、batch 并行化、slot 更新 kernel 化与 bit packing 才能形成系统级加速。

上述结果表明，prefill 阶段的 sink 保护在固定预算下是可行的，方法收益已经过 PPL 与任务指标的对照验证；等字节切分（E2）、长残差窗对照（E4）、逻辑双池（M5）与 M6 的剖面分析、Triton kernel 数值/任务指标验证均已完成。后续主要工作是 Triton 性能优化（索引缓存、batch 并行、slot 更新与 bit packing）、去掉 dense cache 镜像并接入真实推理路径，以及 LongBench 主方法收尾。

## 5.5 风险与应对

表：主要风险与应对（`\label{tab:risks}`）

| 风险 | 应对 |
| --- | --- |
| 校准样本间不稳定 | 增加样本、改用 median 聚合、报告 bootstrap 区间 |
| 24GB 显存限制上下文长度 | 预实验统一 4k 上下文；模型权重切分等并行手段在优化后再评估，届时用于增加上下文可用显存 |
| 长实验中断 | 逐样本写盘、断点续跑、运行配置元数据校验 |

# 6 当前进展与阶段性成果

## 6.1 已完成

- 完成 KIVI 环境、CUDA 算子编译与 Llama-3.1-8B 推理链路验证；确认 11.8k passkey 在 24GB 卡上会因全位置 logits OOM，明确 4k 截断与后续 logits 优化的必要性；
- 完成基线复现：LongBench 截断到 4096 token 时，FP16 平均 51.32、KIVI-2 默认全量化 50.73；KIVI-4 基本无损；2-bit 损失真实存在；
- 完成校准与层分数分析：exact $A_l$ 在 0.407--0.874 之间，跨样本稳定性 0.989；key 范数 proxy 与 exact attention 反相关，未作为主方法；
- 完成模拟量化预实验：320 槽、约 2% 预算下，主方法 PPL 7.0635（+0.3392，恢复 prefill 全保护上界的 91.4%），同预算固定窗口 7.3477（+0.0550，14.8%）；
- 主矩阵已实现并得到 PPL 与 LongBench 的初步结果：强制前缀 + attention 选择在 LongBench 上为 51.07（+0.34 vs KIVI），固定窗口为 50.84（+0.11 vs KIVI）；新主方法 LongBench 与 NIAH 待跑；
- 完成 decode 延迟量化的两组初步实验：prefill 保护在 PPL（7.4027 → 7.0635）与 GSM8K（+5.5 分以上，配对 $p<0.1$）上重复有效；显式扫描观察窗 16/32/64 并统一预算口径后，延迟量化相对 prefill 保护没有可测收益（PPL 差 $\le 0.007$、GSM8K 差 $\le 1$ 题、组内配对 $p\ge 0.25$），据此把方法主张收敛到"固定 FP 预算切分"；
- 完成 M4.5 的 E0 重叠诊断（`scripts/prefix_overlap.py`）：在 320 槽、$T=512$ 的真实注意力冻结索引下，$R=128$ 时 V 侧 46.56% 的保护槽落在残差窗内，$R=256$ 时为 68.75%；$T\bmod R\neq0$ 时 K 侧重叠也达 43%--46%，据此确定按侧收缩选择区间；
- 完成 M4.5 的 E1 前缀检测回归：默认模板检出 $fp=2$，去模板/去 BOS 均检出 1，system prompt 检出 2 且 registry key 改变；四个用例 bootstrap 均 1000/1000 稳定，4/4 key 互异，验证了“$fp$ 由模型与模板共同决定”；
- 完成 M4.5 的 E2 等字节切分：$B_l=64/128$ 的最优切分较同预算全残差降低 0.307/0.342 PPL，64 token/层即反超 8 倍字节的纯残差窗；$B_l=128$ 的内部最优较平，$R$ 不宜压到 32；
- 完成 M4.5 的 E4 长残差窗任务侧对照：$R=128+320$ 保护与 8 倍残差窗在 multi_news 上点估计平手（平均差 $+0.21$ / $-0.05$），相对纯 $R=128$ 的保护收益为 $+0.64$（$p=0.001$）；严格零边界非劣需进一步登记 margin 或补样本；
- 完成 M5 三段 cache 的 E5 兼容性扫描：$R=32/128/256$ 下三段 partition、分段 attention 与逻辑账本均一致（decode 最大绝对误差 $7.5\times10^{-8}$），停用动态 overlay 后读出不变；
- 完成 M5 标准口径 GPU 验证：同 plan 下 dual-pool PPL 7.05570 vs dense fake-quant 7.05423（$+0.00147$，$0.02\%$），LongBench 每任务 200 条均值 50.85 vs 对齐 fake-quant 50.94（$-0.09$，1600 条配对 $p=0.116$）；逻辑账本分列 $R$/$P$ 并与 metadata 一致；
- 完成预算 schema 改造：计划由 $(S_l,D_l,\eta,R)$ 改为 $(fp,P_l,R)$，导出 $B_l$；前缀登记表读写、token id 校验与 schema 版本已实现并有单测；
- 完成 M6 效率剖面与 kernel 原型并通过 GPU 验证：实现五类 section profiler 与两遍测量流程；实现 compact 双格式读视图与 fused segmented decode kernel（torch 参考实现及 Triton GPU 内核），支持 scattered FP 位置、FP/quantized 双格式、在线 softmax、GQA 与 HF 4D decode mask；Triton 在正式 8×2048 PPL 上为 7.05134（M5 dense 7.05423 / dual 7.05570），LongBench 8×200 均值 50.911（M5 dual 50.851 / M3 50.941），逻辑账本逐字节一致；GPU profiling 定位到 M2/M5 热点为 quantize/dequantize（约 45%），Triton 路径 kernel attention 本体 15.9 ms/step（相对逻辑双池 87.0 ms/step 约 5.5×）、batch=1 端到端 157.6 vs 182.9 ms/step（1.16×），但热点转移到 index_maintenance（49.4%），batch=8 正式 PPL 因逐 row Python 循环慢 1.70×，峰值显存无收益；PPL 与 LongBench runner 已接入融合 kernel 开关；
- 实现实验基础设施：GPU 选择、并行运行与断点续跑；预测按样本增量写盘，断点续跑跳过已完成样本并修复半行，运行配置元数据用于防止不同实验混用；修复了续跑时的数据集切片错误。

## 6.2 进行中

剩余工作：主方法的 LongBench 主表、NIAH 子集与静态 top-$k$ 对照；M5 当前代码的 200 条 LongBench dual-off 对照与 >2k decode 稳定性；M6 的 Triton kernel 性能优化（缓存索引/预分配缓冲消除 49.4% 的 index_maintenance、batch 并行化修复 batch=8 的 1.70× 慢、finalize_step 量化/slot 更新 kernel 化与 bit packing、去掉 9 元组 dense cache 镜像）及报告门禁指标稳健化（mean abs diff/top-1 一致率或阈值调整）与真实 KIVI 路径集成；E4 的非劣边界登记与多任务扩展。decode 延迟量化方向已收口，不再作为主链路。

## 6.3 对后续计划的影响

- 目前项目进度已到达进度安排表的“第 6 周”阶段，重心已从 decode 延迟量化转为固定 FP 预算切分（M4.5）；
- 预实验表明主证据在“选对 token”与“预算切分”：同预算无前缀时 attention 7.0635 vs 固定窗口 7.3477，差 0.2842；E0 显示 $R=128$ 时 V 侧近一半保护槽与残差窗重复，因此后续比较必须在等字节口径下进行；
- LongBench 主表统一在 4k 设置下比较；8k 作为条件实验，需先优化 logits 计算；
- 并行实验只用于同时跑不同配置；模型权重切分在预实验阶段不做，待优化后再评估；断点续跑与配置校验纳入所有长实验的默认流程。

# 7 进度安排

表：10 周研究进度安排（`\label{tab:schedule}`；tex 中为非浮动表格 `center` + `\captionof{table}`，固定在第 7 节内，其余三张表仍用 `table[htbp]`）

| 周次 | 阶段 | 主要任务 |
| --- | --- | --- |
| 第 1 周 | 环境与基线 | 环境与 CUDA 算子，Llama-3.1-8B 跑通，冻结 KIVI 配置与基线 |
| 第 2 周 | 校准与层分数 | attention 统计、token score 与层分数 $A_l$，exact/proxy 相关性 |
| 第 3 周 | 模拟量化保护 | 模拟量化、protected token、层间预算分配与 oracle 验证 |
| 第 4--5 周 | 主矩阵 | LongBench 主矩阵与静态 top-$k$ / 在线选择机制消融 |
| 第 6 周 | 预算切分与前缀检测 | M4 负结果归档；前缀自动检测与登记表、等字节 $(R,P)$ 扫描与长任务对照 |
| 第 7 周 | 逻辑双池 | 逻辑双池、分段 attention 与 dense 模拟量化对齐，GPU 精度验证 |
| 第 8 周 | 消融与复现，实验增强 | $B_l$ 等字节主消融、$R$ 与 $fp$ 敏感性、前缀 bootstrap 稳定性、图表与复现包、提高实验上下文长度 |
| 第 9 周 | 论文 | 主体章节写作与结果核对 |
| 第 10 周 | 收尾 | 修改、格式、答辩材料与缓冲 |

截至 2026 年 12 月，已完成基线复现、校准与模拟量化预实验，主矩阵的 PPL 与 LongBench 初步结果已出，decode 延迟量化已按负结果收口；等字节 $(R,P)$ 扫描、前缀检测回归与新主方法 LongBench 待跑。若时间不足，优先保证等字节切分曲线与 LongBench/PPL 主对比；kernel 原型已完成 GPU 数值与任务指标验证（PPL/LongBench 对齐），后续性能优化作为增量项，不阻塞论文主体。

# 8 预期成果

1. 毕业论文一篇，完整阐述固定 FP 预算切分（$B_l=fp+P_l+R$）、前缀自动检测、层间散落分配与在线选择，并把 decode 延迟量化作为负结果归档；
2. 可复现的实验代码与配置，包括预算计划、前缀登记表、主实验与消融脚本，以及支持并行运行不同配置、GPU 选择与断点续跑的实验入口；
3. 前缀检测的 $c_l(k)$ 曲线与 bootstrap 稳定性、层间 $A_l$ 分布、等字节 $(R,P)$ 曲线、$B_l$ 账本（$R$ 与 $P$ 分列）、相同预算下的 PPL/LongBench 对照与 oracle gap；
4. 无论正负，均给出可归因的研究结论。

# 说明（无编号章节，`\section*{说明}`）

本报告会随研究进展持续更新；当前版本已纳入前期实验与阶段性进展。

---

# 参考文献（reference-proposal.bib）

正文实际引用 14 篇（`\bibliography{reference-proposal}`，`\citestyle{super}` 顺序编码制）。原 `zhou2026multialloc`（MultiAlloc）已按正文修改从引用中移除，同步 tex 时需同时删除 `reference-proposal.bib` 中的对应条目。

标 ⚠️ 的条目为本次新增，作者名单、年份与 arXiv 编号**未联网核对**，同步 tex 前需逐条确认。

| key | 条目 |
| --- | --- |
| `liu2024kivi` | Liu, Zirui; Yuan, Jiayi; Jin, Hongye; Zhong, Shaochen; Xu, Zhaozhuo; Braverman, Vladimir; Chen, Beidi; Hu, Xia. **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache**. ICML, 2024. |
| `hooper2024kvquant` | Hooper, Coleman; Kim, Sehoon; Mohammadzadeh, Hiva; Mahoney, Michael W.; Shao, Yakun Sophia; Keutzer, Kurt; Gholami, Amir. **KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization**. NeurIPS, 2024. |
| `xiao2024streamingllm` | Xiao, Guangxuan; Tian, Yuandong; Chen, Beidi; Han, Song; Lewis, Mike. **Efficient Streaming Language Models with Attention Sinks**. ICLR, 2024. |
| `su2025kvsink` | Su, Zunhai; Yuan, Kehong. **KVSink: Understanding and Enhancing the Preservation of Attention Sinks in KV Cache Quantization for LLMs**. arXiv:2508.04257, 2025. |
| `cai2024pyramidkv` ⚠️ | Cai, Zefan; Zhang, Yuhang; Gao, Bohan; Liu, Yicheng; Li, Tianyu; Lu, Hongwu; Xiong, Wayne; Dong, Yue. **PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling**. arXiv:2406.02069, 2024. |
| `qin2024cake` ⚠️ | Qin, Ziran; Yang, Weize; Chen, Qing; Zhu, Juncheng; Ye, Lingpeng. **CAKE: Cascading and Adaptive KV Cache Eviction with High Attention Ranks**. arXiv:2403.17930, 2024. |
| `huang2024squeezeattention` ⚠️ | Huang, Zihao; Wan, Alvin; Fan, Zewei; Karlinsky, Leonid; Samulowitz, Horst. **SqueezeAttention: 2-bit KV Cache Quantization with Layer-wise Sensitivity**. arXiv:2410.19885, 2024. |
| `li2025kvtuner` ⚠️ | Li, Tianyu; Zhang, Zheyu; Gu, Yifan; Jiang, Ruibin; Zhang, Ping; Li, Zhiyuan; Xiong, Chun. **KVTuner: Sensitivity-Aware Layer-wise Mixed Precision KV Cache Quantization for Efficient and Effective LLM Inference**. ICML, 2025. arXiv:2502.04420. |
| `li2025kvmix` ⚠️ | Li, Ao; Zhang, Jing; Wu, Jinyang; Chen, Weijie; Wu, Fei; Kuang, Kun. **KVmix: A High-Performance, Low-Cost KV Cache Quantization Strategy for LLMs**. AAAI, 2026 (Oral). arXiv:2506.08018. |
| `he2024zipcache` ⚠️ | He, Yefei; Zhang, Luoming; Wu, Weijia; Liu, Jing; Miao, Hongwu; Yang, Tao; Xie, Rui; Zhang, Jilin; Cheng, Pin; Zhou, Ke; Zhu, Xiaoyuan. **ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification**. NeurIPS, 2024. |
| `ashkboos2024quarot` ⚠️ | Ashkboos, Saleh; et al. **QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs**. NeurIPS, 2024. arXiv:2404.00456. |
| `zandieh2025turboquant` ⚠️ | Zandieh, Amir; Daliri, Majid; Hadian, Majid; Mirrokni, Vahab. **TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate**. arXiv:2504.19874, 2025. |
| `dao2022flashattention` | Dao, Tri; Fu, Daniel Y.; Ermon, Stefano; Rudra, Atri; Ré, Christopher. **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**. NeurIPS, 2022. |
| `bai2024longbench` | Bai, Yushi; Lv, Xin; Zhang, Jiajie; Lyu, Hongchang; Tang, Jiankai; Huang, Zhidian; Du, Zhengxiao; Liu, Xiao; Zeng, Aohan; Hou, Lei; Dong, Yuxiao; Tang, Jie; Li, Juanzi. **LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding**. ACL, 2024. |

---

# 目录结构（编译产物 main.toc，用于核对章节编号）

1 选题背景与意义（1.1 研究背景 / 1.2 研究意义）
2 国内外研究现状（2.1 KV Cache 量化 / 2.2 Attention Sink 与 token 级保护 / 2.3 层间与多粒度精度分配 / 2.4 研究空白）
3 研究内容、目标与拟解决的关键问题（3.1 研究目标 / 3.2 研究内容 / 3.3 拟解决的关键问题）
4 研究方案与技术路线（4.1 总体技术路线 / 4.2 层间 sink 依赖度量与预算分配 / 4.3 在线选择与按侧排除残差窗 / 4.4 实验方案）
5 可行性分析（5.1 理论可行性 / 5.2 技术可行性 / 5.3 实验条件 / 5.4 预实验数据与可行性验证 / 5.5 风险与应对）
6 当前进展与阶段性成果（6.1 已完成 / 6.2 进行中 / 6.3 对后续计划的影响）
7 进度安排
8 预期成果
主要参考文献（无编号）
