# Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE 深度精读

> **论文**：Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE
> **作者**：Chongjun Tu、Wei Cheng、Peng Ye、Yicheng Rong、Gang Yu、Difan Zou、Tao Chen（通讯作者；复旦大学等）
> **arXiv ID**：2612.37744（v1）
> **发表时间**：2026-12-22
> **许可协议**：代码 Apache-2.0；权重遵循各基座模型许可（如 Qwen Community License 1.0）
> **代码仓库**：https://github.com/Transl9/Nested-MoE；模型 https://huggingface.co/collections/Transl/nested-moe

## 第 1 章 概述

### 1.1 一句话定位

Nested-MoE 解决「一个预训练 MoE 要服务多种内存档位」的部署问题：不训练多份 checkpoint、不做宽度切片，而是让每层专家按统一序排序后取前缀，导出**严格嵌套的完整专家子模型族**（$M_{64}$ 的专家池是 $M_{128}$ 的子集），配合两阶段轻量后训练——训练自由的反向专家排序 + 验证器保护的联合蒸馏——在 7 个多模态 MoE 骨干、9 个基准上，半容量子模型保留教师 93.0%–98.4% 的均值精度（Qwen3.5-35B-A3B 为 97.1%，权重内存 65.4 GiB → 35.4 GiB，−45.9%）。

![Figure 1: Overview of Nested-MoE and accuracy–memory frontier across hardware tiers (panel a)](Figures/2026-12-25-nested-moe-fig1a.jpg)

*图1（论文 Figure 1a）：单一 65.4 GiB checkpoint 经专家排序后按前缀导出，覆盖 edge/桌面/服务器/云四个档位，替代 8 份共 238 GiB 的独立 checkpoint（存储 −73%）。*

![Figure 1: Accuracy–memory frontier on Qwen3.5-35B-A3B (panel b)](Figures/2026-12-25-nested-moe-fig1b.jpg)

*图2（论文 Figure 1b）：九基准精度-常驻内存前沿。$M_{128}$（35.4 GiB，−45.9%）保留 97.1% 教师精度，$M_{64}$（20.4 GiB，−68.8%）保留 82.9%；宽度切片 supernet（MoSE、Star Elastic）在压缩区大幅掉点。*

### 论文图表总览

| 编号 | 内容 | 章节 |
|------|------|------|
| **Figure 1** | 总览 + 精度-内存前沿（Qwen3.5-35B-A3B） | 第 1 章 |
| **Figure 2** | 两阶段方法总览（Stage 1 排序 + Stage 2 掩码蒸馏） | 第 3 章 |
| **Figure 3** | 7 骨干训练自由排序结果 + 基线排名面板 | 第 5 章 |
| **Figure 4** | 结束位置约束消融（4 子图，(d) 为逐预算精度增益） | 第 6 章 |
| **Figure 5** | 掩码统计与逐容量增益（3 子图，(c) 为消融对比） | 第 6 章 |
| **Table 1** | Qwen3-VL-30B / Qwen3.5-35B 排序与恢复主表 | 第 5 章 |
| **Table 2** | 其余 5 骨干恢复结果 | 第 5 章 |
| **Table 3** | Stage-1 组件消融 | 第 6 章 |
| **Table 4** | Stage-2 蒸馏与掩码规则消融 | 第 6 章 |
| **Table S2** | 训练成本（GPU-hours） | 第 6 章 |

### 1.2 核心贡献

1. **重校准反向专家排序（Stage 1，训练自由）**：每层从完整 $E$ 个专家出发反向贪心删除，得到服务全部预算的单一专家序 $\pi_\ell$。删除代价基于带符号跨专家交互的 Gram 矩阵（能捕捉「两个大输出近似抵消」的负交互），每个预算边界重算各层输入以跟踪跨层激活漂移，并以结束位置保留约束保护推理闭合（reasoning closure）——`</think>` 与 `<|im_end|>` 边界处的重构误差不得超过全响应相对水平。
2. **验证器保护的联合蒸馏（Stage 2）**：每步采样两个预算 $b < b'$，两子模型用同一冻结教师的离线响应做 forward KL 蒸馏；小模型 $M_b$ 先无梯度独立 probe，通过确定性验证（格式 + 最终答案匹配）则只屏蔽大模型 $M_{b'}$ 在该 prompt 上对重叠专家的直接权重梯度。教师目标不变、不需要第二份全模型梯度缓冲，一次训练同时更新全部 8 个预算的子模型。
3. **跨架构验证**：7 个多模态 MoE 骨干（Qwen3-VL/3.5/3.6/3.8、GLM-5.3-Flash、DeepSeek-V4.1-Flash，每层 128–512 个路由专家）× 9 基准 × 8 预算（1/16–1 全量），恢复后均值全部超过宽度切片 supernet 10.08–35.74 分，7 骨干中 6 个超过 Sandwich KD。

### 1.3 关键结果速览

| 配置 | 结果 | 来源 |
|------|------|------|
| Qwen3.5-35B-A3B 半容量（$M_{128}$, 35.4 GiB, −45.9%） | 均值 70.97 vs 教师 73.11（保留 97.1%） | §4.3 |
| Qwen3.5-35B-A3B 四分之一容量（$M_{64}$, 20.4 GiB, −68.8%） | 保留教师精度的 82.9% | Figure 1 |
| DeepSeek-V4.1-Flash 半容量 | 保留 98.4%，内存 −134.5 GiB（−28.8%） | Abstract |
| 恢复后 8 预算均值 vs 宽度切片（Star Elastic/MoSE） | 7 骨干全部领先 10.08–35.74 分 | §4.3 |
| 恢复后 8 预算均值 vs Sandwich KD | 7 骨干中 6 个领先 | §4.3 |
| DeepSeek-V4.1-Flash 24 专家档 | Stage-1 后 18.00 → 恢复后 38.61（+20.61 分） | §4.3 |
| 训练成本（Qwen3.5-35B，Verified） | 752.0 GPU-hours（约 2.2× Plain KD 的 339.9） | Appendix A.5 |
| 1/16 容量空答案率（Qwen3.5-35B） | Nested-MoE 12.0% vs Star Elastic 29.6% vs MoSE 52.8% | §4.3 |

方法层面的关键洞察有三点：其一，**专家删除的代价与删除顺序相关**——两个输出近似抵消的专家，先删一个后删另一个反而降低重构误差，单遍无符号准则（激活范数、路由质量）看不到这一点；其二，**删除专家会改变深层输入**，在全模型上校准的排序随预算降低而失效，需要在每个预算边界重算输入；其三，**多预算联合训练存在不对称梯度冲突**——大模型的更新可以破坏小模型已答对的 prompt，用「小模型独立 probe + 答案验证」作为掩码触发信号，比无条件掩码和梯度外科都更便宜且更准。

## 第 2 章 研究背景与相关工作

### 2.1 MoE 的内存瓶颈

稀疏 Mixture-of-Experts（MoE）架构在每层存储 E 个 routed experts，router 依据 token 隐藏状态选出 top-k 个专家处理该 token，以「扩展参数量、控制每 token 计算量」的方式成为前沿多模态大语言模型（MLLM）的主干架构。

稀疏激活降低的是 per-token FLOPs，而非内存占用：无论专家是否被激活，全部 routed experts 都必须常驻 GPU 内存。Qwen3.5-35B-A3B 即为典型：每层 256 个 routed experts 中每个 token 仅激活 8 个（k=8），BF16 权重仍占用 65.4 GiB。

本文实验覆盖的七个多模态 MoE 骨干均呈现高专家数、低激活比例的结构：

| 骨干 | 每层专家数 E | 每 token 激活数 k |
|------|------------|------------------|
| Qwen3-VL-30B-A3B-Thinking | 128 | 8 |
| Qwen3.5-35B-A3B | 256 | 8 |
| Qwen3.6-35B-A3B | 256 | 8 |
| Qwen3.5-122B-A10B | 256 | 8 |
| Qwen3.8-Flash-Next | 512 | 10 |
| GLM-5.3-Flash | 288 | 8 |
| DeepSeek-V4.1-Flash | 384 | 6 |

部署侧的约束来自异构硬件的内存上限：同一预训练模型需要覆盖边缘设备（edge devices）、桌面 GPU、单卡服务器与云 GPU 四类档位（Fig. 1a）。逐档维护独立模型的两条路径成本均不可行：

1. 每个档位预训练一个独立 MoE，训练开销随档位数倍增。
2. 从单一模型逐档压缩并各自存储：即使压缩本身开销有限，适配与存储成本仍随档位倍增。论文 Fig. 1a 的量化对比：八个预算各存一个 checkpoint 共计 238 GiB，而单一 65.4 GiB 的权重共享 checkpoint 覆盖全部八个档位，存储减少 73%。

按预算缩减专家数与常驻内存的对应关系（Qwen3.5-35B-A3B，Fig. 1b）：保留半数专家的 M_128 占 35.4 GiB（较全模型 −45.9%），保留四分之一专家的 M_64 占 20.4 GiB（−68.8%）。

由此得出问题设定：将一个预训练 MoE 改造为单一权重共享模型，按预算导出与各内存档位匹配的独立 checkpoint。

### 2.2 MoE 压缩现有路线与缺陷

**动态专家跳过与自适应 top-k 路由**。推理时跳过部分专家或动态调整激活专家数，降低 per-token FLOPs，但全部 routed experts 仍驻留 GPU 内存，内存占用不变，无法服务低内存档位。

**专家合并与可微剪枝**。前者合并相似专家的权重，后者依据学习到的重要性分数选择保留专家。两者都修改剩余专家权重，且要支持多个内存预算就必须为每个预算单独执行一次压缩流程，各预算的压缩结果之间互不共享。

**训练自由整专家剪枝**。删除整个 routed experts 而不改动剩余专家权重，保留预训练投影形状。论文将其分为单遍（single-pass）与多遍（multi-pass）两类准则：

- 单遍：在完整模型状态上一次性打分排序，包括选择频率（Frequency）、路由质量（Routing mass）、专家激活范数（EAN）、router 加权激活范数（REAP），以及以「每个专家输出与 router 加权混合之差」度量可替换性的 RCS、RCS-LOO 与 RAZOR。
- 多遍：NAEE 在每层把缓存输入重新路由到候选专家子集，选取层内重构误差最低的子集。

单遍准则的失效机理：删除一层专家会同时改变该层的路由与补偿行为、以及更深层的输入；在完整模型状态上校准的排序随预算收紧而失真。NAEE 缓解了层内评估的粒度问题，但它在逐层评估候选子集时不刷新更深层的输入，跨层激活漂移仍被忽略。

此外，单遍与多遍准则都用 token 级平均聚合重构误差，掩盖推理与答案边界处少数位置的预测质量，低估终止标记（</think 与 <|im_end|>），导致紧预算下推理链断裂与空答案。

Table 1 中两个 Qwen 骨干的训练自由排序结果（8 个预算等权均值、9 基准）。论文的对比覆盖 7 个单遍准则与 NAEE 共 8 个剪枝 baseline；Nested-MoE 的 frozen 排序在 7 个骨干中的 5 个上取得 8 预算均值第一，并在 6 个骨干上超过 NAEE：

| 排序方法 | 类型 | Qwen3-VL-30B Mean | Qwen3.5-35B Mean |
|---------|------|-------------------|------------------|
| Frequency | 单遍 | 23.31 | 29.97 |
| Routing mass | 单遍 | 28.00 | 34.22 |
| EAN | 单遍 | 28.13 | 41.04 |
| NAEE | 多遍 | 36.01 | 43.72 |
| REAP | 单遍 | 33.11 | 44.99 |
| RCS | 单遍 | 32.10 | 45.47 |
| RCS-LOO | 单遍 | 33.49 | 43.61 |
| RAZOR | 单遍 | 32.07 | 43.87 |
| Nested-MoE（Stage 1 排序） | 反向多遍 | 41.50 | 46.88 |
| （参考）冻结 teacher（全容量） | — | 67.71 | 73.11 |

重压缩区间上排序质量差距扩大：Qwen3-VL-30B-A3B-Thinking 每层保留 48 个专家时，Nested-MoE 与 NAEE 分别为 56.38 与 56.22（差 0.16 分）；压缩到 32 个专家时差距扩大到 12.23 分（46.13 vs 33.90）。

Nested-MoE 对应的设计选择：反向（从全模型逐预算边界删除）排序用带符号跨专家交互刻画删除代价，在每个预算边界重算各层输入以跟踪跨层激活漂移，对结束位置施加单独的保留约束；每层得到单一专家序，服务全部预算并构成严格嵌套的专家子集。

### 2.3 弹性与嵌套模型族

用单一 checkpoint 服务多预算的第二类路线是权重共享 supernet：Once-for-All 系方法在网络宽度或深度维度上共享权重；Transformer 子模型也可通过嵌套 FFN 块或低秩子空间共享权重；后训练方法（Flextron 等）从单一预训练语言模型导出不同尺寸的子模型。面向 MoE 的两个代表方法：

- **Star Elastic**：改变 embedding 维度与专家 FFN 宽度，每层专家数保持固定；
- **MoSE**：联合训练全宽与采样宽度的专家 FFN。

宽度切片路线的结构性缺陷与量化证据（恢复训练均为 125 次更新）：

| 证据 | 数值 |
|------|------|
| 约 35.4 GiB 常驻内存处 9 基准均分（Qwen3.5-35B-A3B） | MoSE 54.61 vs Nested-MoE 70.97 |
| 恢复后 8 预算均值差距（7 骨干） | vs Star Elastic 与 MoSE +10.08–35.74 分；vs 各骨干更强者 +10.08–19.19 分 |
| 1/16 容量空答案率（Qwen3.5-35B-A3B 多模态基准） | Nested-MoE 12.0% / Star Elastic 29.6% / MoSE 52.8% |
| Star Elastic 学习路由塌缩 | 96-expert checkpoint 超 64-expert 预算 12.5%（Qwen3.8-Flash-Next）、超 24-expert 预算 26.5%（DeepSeek-V4.1-Flash） |

缺陷的机理：其一，切内部宽度破坏预训练线性投影与残差流（residual stream）的对齐，轻量后训练无法恢复被破坏的投影。

全容量时 MoSE 与 Nested-MoE 分数接近（74.31 vs 73.97），重度压缩区间差距扩大（35.4 GiB 处 54.61 vs 70.97），低预算下进一步表现为推理链断裂与空答案。

其二，学习的宽度路由把多个紧预算映射到同一个超预算 checkpoint，无法严格满足目标内存。

Nested-MoE 的替代设计是不切宽度、嵌套每层常驻专家池。每层共享一个专家序 $\pi_\ell$，预算 $b$ 取其前缀：

$$S_\ell(b) = \{\pi_\ell(1), \ldots, \pi_\ell(b)\}, \quad S_\ell(b) \subset S_\ell(b') \quad (b < b')$$

每 token 激活数 k 与每个保留专家的宽度保持不变；共享权重（vision encoder、attention 层、always-active shared experts）内存恒定，保留专家及对应 router 行的内存随 b 线性增长；导出即选取前 b 个专家与相应 router 行，严格命中每个目标预算。

### 2.4 蒸馏与共享参数梯度冲突

多预算联合训练涉及教师目标的稳定性与共享参数上的梯度冲突两个问题。

语言模型蒸馏的常规形态：教师对固定响应或学生 rollout 提供 token 级反馈；部分方法对比教师与学生响应、或交替采样两个模型的输出。权重共享模型的训练侧则通过调整预算采样概率（Star Elastic）、跨宽度平均损失（MoSE）或重加权子模型损失来平衡各预算。

**教师目标漂移**。沿袭 US-Net 的 Sandwich KD 用全模型作为 in-place 教师监督较小子模型；全模型同时从硬标签学习，即使输入前缀相同，其软目标也会随训练变化，小子模型得到的监督信号不稳定。

**不对称梯度冲突**。嵌套结构下，短前缀 $S_\ell(b)$ 构成小子模型的全部 routed pool；在大子模型中，同一批专家与更多专家协作。常规多预算蒸馏中，改善大子模型的一个更新可能破坏小子模型在该 prompt 上已经正确的预测。

**梯度外科的代价**。模型级梯度手术（gradient surgery）可缓解上述冲突，但可能需要额外的梯度缓冲，并改变 dense 层的更新。

Nested-MoE 对三个问题分别给出对应设计：

1. 教师完全冻结，每步均匀采样两个不同预算 $b < b'$，两个子模型蒸馏自同一批离线教师响应（每条训练 prompt 一条响应，每 batch 一次教师 forward pass），forward KL 目标在训练中保持不变。
2. 小子模型对每条 prompt 做无梯度独立 probe，确定性验证器检查响应格式并将最终答案与 ground truth 比对。
3. 验证通过的 prompt 上，反向传播时仅屏蔽大子模型对重叠 routed experts 的直接权重梯度（被标记行的权重梯度清零，输入梯度保留，两个子模型的 router 仍可更新），不分配第二个全模型梯度缓冲。

与 Sandwich KD 的实测对比（同一 Stage-1 排序起点、125 次更新后，8 预算均值 × 9 基准）：

| 骨干 | Sandwich KD | Nested-MoE | 差值 |
|------|-------------|------------|------|
| Qwen3-VL-30B-A3B-Thinking | 50.66 | 53.50 | +2.85 |
| Qwen3.5-35B-A3B | 61.02 | 62.22 | +1.20 |
| Qwen3.6-35B-A3B | 60.42 | 60.65 | +0.23 |
| Qwen3.5-122B-A10B | 64.08 | 64.82 | +0.74 |
| Qwen3.8-Flash-Next | 68.10 | 68.65 | +0.55 |
| GLM-5.3-Flash | 61.50 | 62.83 | +1.33 |
| DeepSeek-V4.1-Flash | 67.33 | 67.05 | −0.28 |

Nested-MoE 在 7 个骨干中的 6 个上高于 Sandwich KD；Qwen3-VL-30B-A3B-Thinking 上差距最大且在全部 8 个预算上更高。对比随目标预算变化：半容量处 Nested-MoE 在 6/7 骨干上更高；1/16 容量处 Sandwich KD 在 6 个骨干上更高。
## 第 3 章 嵌套表述与 Stage 1：重校准反向专家排序


### 3.1 嵌套子模型族的定义

设预训练 MoE 教师为 $T_0$，共 $L$ 个 MoE 层，每层 $E$ 个路由专家、每 token 激活 $k$ 个。Nested-MoE 不改注意力层、视觉编码器与共享专家，只改变每层驻留的路由专家数 $b$：子模型 $M_b$ 每层保留 $b$ 个专家（$k \le b \le E$），每 token 仍激活 $k$ 个。

每层共享同一个专家序 $\pi_\ell$，前 $b$ 个构成专家池 $S_\ell(b) = \{\pi_\ell(1), \ldots, \pi_\ell(b)\}$，因此对 $b < b'$ 严格有 $S_\ell(b) \subset S_\ell(b')$。以 Qwen3.5-35B-A3B（$E=256$）为例，$M_{64}$ 与 $M_{128}$ 分别保留 64/128 个专家，且 $M_{64}$ 的池是 $M_{128}$ 的子集。导出 $M_b$ 只需取出每层前 $b$ 个专家权重及其 router 行——共享权重内存不变，专家部分随 $b$ 线性缩放。router 在 $b$ 个候选中按原生规则选 top-$k$：

$$
y_{\ell}^{b}(h) = \sum_{e \in \mathcal{T}_{\ell}^{b}(h)} w_{\ell,e}^{b}(h)\, o_{\ell,e}(h), \tag{1}
$$

其中 $w_{\ell,e}^{b}(h)$ 是 backbone 原生路由规则在 $S_\ell(b)$ 内分配的权重；$b = E$ 时式 (1) 退化为全池路由。注意**池嵌套不等于激活嵌套**：同一 token 在不同预算下可能激活不同专家，这正是后续梯度冲突的来源。

### 3.2 带符号删除代价：Gram 矩阵与交叉交互

Stage 1 保持 $T_0$ 冻结，从 $b_0 = E$ 逐步降到 $b_J$。每个转移 $b_j \to b_{j+1}$ 两步：

1. **重校准**：在一组固定的多模态推理轨迹上（论文用 300 条）单遍前向，收集**当前子模型** $M_{b_j}$ 各 MoE 层的输入——因为前面各层已在缩小后的池内路由，深层输入已经漂移。
2. **删除**：逐层贪心删除 $b_j - b_{j+1}$ 个专家，最小化重构误差，并受结束位置约束（3.3 节）。

代价计算的关键是**带符号的交叉交互**。设 $h = h_{\ell,t}^{(j)}$ 为层 $\ell$ 在位置 $t$ 的输入，重构目标用冻结的**父模型 router**在同一输入上对全部 $E$ 个专家计算（保留与已删专家的交互，否则 $M_{b_j}$ 里这些专家权重为零、交互不可见），并固定 top-$k$ 门控直到下次重校准。专家 $e$ 的加权输出记 $u_{\ell,e,t}^{(j)} = w_{\ell,e}^{E}(h)\, o_{\ell,e}(h)$（不在 top-$k$ 内则为零）。对每个位置只需计算被选中的 $k$ 个专家，形成 $E \times E$ Gram 矩阵：

$$
G_{\ell,ee'}^{(j)} = \sum_{t \in \mathcal{C}} \left\langle u_{\ell,e,t}^{(j)},\, u_{\ell,e',t}^{(j)} \right\rangle, \tag{2}
$$

$\mathcal{C}$ 为校准位置集合。设 $D$ 为层 $\ell$ 已删除的专家集合：固定门控下，位置 $t$ 缺失的输出是 $\sum_{e \in D} u_{\ell,e,t}^{(j)}$，其平方范数在 $\mathcal{C}$ 上求和恰为 $\sum_{e,e' \in D} G_{\ell,ee'}^{(j)}$（Gram 矩阵的 $D \times D$ 子块）。删除 $e \notin D$ 对该误差的改变量因此是：

$$
\Delta_{\ell}^{(j)}(e \mid D) = G_{\ell,ee}^{(j)} + 2 \sum_{e' \in D} G_{\ell,ee'}^{(j)}. \tag{3}
$$

第一项是专家 $e$ 自身的输出能量（无符号范数类准则只看这一项）；第二项是与已删专家的**符号交互**——若 $e$ 与某已删专家输出近似反相抵消，该项为负，删除 $e$ 反而降低总误差。这正是「近似抵消专家对」的检测机制，也是 RCS/RAZOR 等单遍可替换性评分缺失的信息。反向删除从 $D = \varnothing$、误差为零起步，避免了贪心前向选择的大初始残差。

### 3.3 结束位置保留约束

均匀 token 聚合的删除代价会在关键位置掩盖大误差：`</think>`（推理转最终答案）与 `<|im_end|>`（响应结束）处的预测错误可能让整条推理链输出不了最终答案——典型症状是模型重复输出直到 token 上限。这类位置在校准 token 中占比不足 1%，低平均代价完全可以掩盖其重构误差暴涨。

论文将输出保留率定义为（省略 $\ell, j$ 下标，$G^m$ 为子集 $\mathcal{C}_m$ 上的 Gram 矩阵）：

$$
R_{m}(D) = 1 - \frac{\sum_{e,e' \in D} G_{ee'}^{m}}{\sum_{e,e'=1}^{E} G_{ee'}^{m}}, \quad m \in \{\mathrm{resp},\ \mathrm{end}\}, \tag{4}
$$

即「1 − 归一化平方重构误差」。候选专家 $e$ 可删除（admissible）的判据是删除后结束位置的相对误差不超过全响应水平：

$$
R_{\ell,\mathrm{end}}^{(j)}(D \cup \{e\}) \ge R_{\ell,\mathrm{resp}}^{(j)}(D \cup \{e\}), \tag{5}
$$

阈值由同次删除的响应保留率**自动设定**，无需手工调参。每次删除取满足式 (5) 中代价式 (3) 最小者；若无满足者，取最大化 $R_{\ell,\mathrm{end}}(D \cup \{e\})$ 的专家。

### 3.4 排序构造流程

每个预算边界更新 Gram 矩阵但**保留此前的删除记录** $D$：例如某层从 256 删到 192（$D$ 有 64 个）后，评估继续删除到 128 时，用 $M_{192}$ 的输入去计算候选与这 64 个已删专家的交互。到达最小预算 $b_J$ 后，把删除序列反转即得到完整序 $\pi_\ell$——**越早删除的专家排在序尾**。整个过程无权重更新、无合并，300 条轨迹前向一遍即可在逐层独立并行完成。

![Figure 2: Overview of Nested-MoE](Figures/2026-12-25-nested-moe-fig2.jpg)

*图3（论文 Figure 2）：两阶段总览。上：Stage 1 从大预算到小预算逐步删除专家，每个边界重算层输入，先按结束位置约束过滤候选、再按带符号重构代价 $\Delta(e|D)$ 从 Gram 矩阵贪心删除，删除序列反转得到每层共享的 $\pi_\ell$。下：Stage 2 固定 $\{\pi_\ell\}$，每步采样嵌套前缀的两个预算，从同一冻结教师分布蒸馏；$M_b$ 的 probe 通过验证（$v_q=1$）时只掩掉 $M_{b'}$ 对重叠专家的直接权重梯度。*

与多遍基线 NAEE 的关键差异：NAEE 在每层用缓存输入重路由候选子集选最低重构误差，但**不刷新深层输入**（全模型上缓存一次），且按 token 平均聚合误差会掩盖结束位置错误；Nested-MoE 在每个预算边界重算输入（跟踪漂移）、用带符号交互（捕捉抵消对）、并显式约束结束位置（保推理闭合）。

## 第 4 章 Stage 2：验证器保护的联合蒸馏

### 4.1 共享教师监督

Stage 2 固定 $\{\pi_\ell\}$，可训练权重 $\theta$ 从 $T_0$ 初始化（视觉编码器与教师冻结，$M_E$ 也在训练中）。每个训练 prompt $x_q$ 由冻结教师**离线生成一条**响应 $y_q^T$；一个 batch 内单次教师前向即可同时为两个预算提供全词表分布。每步均匀采样两个不同预算 $b < b'$，两子模型按同一响应做单位温度的 forward KL 蒸馏，等权相加：

$$
\mathcal{L}_{s} = \frac{1}{N} \sum_{q} \sum_{t=1}^{|y_{q}^{T}|} D_{\mathrm{KL}}\!\left(p_{0}(\cdot \mid c_{q,t}^{T}) \,\|\, p_{\theta}^{(s)}(\cdot \mid c_{q,t}^{T})\right), \tag{6}
$$

其中 $c_{q,t}^T = (x_q, y_{q,<t}^T)$ 为教师响应的前缀，$N = \sum_q |y_q^T|$ 为 batch 内教师响应 token 总数，$s \in \{b, b'\}$。与 Sandwich KD/US-Net 的本质区别：教师目标**不随训练漂移**（Sandwich KD 用 in-place 全模型做教师，其软目标随硬标签学习而变化）。

### 4.2 不对称梯度冲突与选择性掩码

冲突来源：$S_\ell(b)$ 是 $M_b$ 的**全部**专家池，但在 $M_{b'}$ 中这些专家只与更多专家协同工作。常规多预算联合蒸馏下，一个改善 $M_{b'}$ 的更新可能破坏 $M_b$ 已正确的预测。

解法是「验证器保护的掩码」：每次更新前，$M_b$ 对每个 prompt 无梯度地生成一条 probe $y_q^S$（不进入损失）。确定性验证器检查：① 响应正常终止；② 恰好一个 `</think>` 分隔符；③ 分隔符后的最终答案非空且与 ground truth 归一化后完全一致。三者全过则 $v_q = 1$。**通过时仅屏蔽 $M_{b'}$ 在该 prompt 上对重叠专家的直接权重梯度**；$M_b$ 仍可更新这些专家，$M_{b'}$ 也可更新非重叠的 $S_\ell(b') \setminus S_\ell(b)$ 部分，两者都能更新 router。

设 $\mathcal{W}_b$ 为所有层中 $S_\ell(b)$ 内路由专家的 gate/up/down 投影权重集合，$g_q^{(s)}$ 为 prompt $x_q$ 在预算 $s$ 下对某权重块 $W$ 的逐 token KL 梯度和，则批梯度为：

$$
\widetilde{g} = \frac{1}{2N} \sum_{q} \left\{ \begin{array}{ll} g_{q}^{(b)} + (1 - v_{q})\, g_{q}^{(b')}, & W \in \mathcal{W}_{b}, \\[4pt] g_{q}^{(b)} + g_{q}^{(b')}, & \text{otherwise}. \end{array} \right. \tag{7}
$$

### 4.3 反向传播实现：清零行而非梯度外科

式 (7) 的实现不需要第二份全模型梯度缓冲，也**不改前向激活**：把每个 prompt 的验证位与其 token 一起分发进 $M_{b'}$ 的前向；对重叠专家的投影 $Y = XW^\top$，用标记矩阵把已验证 prompt 对应的输出梯度行清零得到 $\widehat{H}$，权重梯度取 $\widehat{H}^\top X$，而输入梯度仍用原始 $H$ 计算 $HW$。等价于对权重引入 stop-gradient 缩放 $\overline{W}_q = \mathrm{sg}(W) + (1 - v_q)[W - \mathrm{sg}(W)]$（论文附录 A.4 的式 (S3)），前向不变、反向直接梯度乘 $(1-v_q)$。分母保持 $2N$ 不变，避免掩码后放大剩余梯度贡献。

### 4.4 训练配置

七个骨干共享同一 15,965 prompt 训练集（Vision-SR1-47K、ViRL39K、MMFineReason-123K 共 491,876 条候选经去重/基准去污染/格式过滤/域分层采样构建；不过滤答案正确性）；每个骨干的教师各自离线生成响应。训练仅 **125 次 AdamW 更新**（batch 128，峰值学习率 $2 \times 10^{-5}$），一次运行同时训练全部 8 个预算的子模型。probe 生成是主要额外开销——Verified 总成本约为 None（Plain KD）的 2.2 倍（Qwen3.5-35B：752.0 vs 339.9 GPU-hours，见 6.4 节）。

## 第 5 章 实验结果

### 5.1 实验设置

七个多模态 MoE 骨干覆盖三个模型家族、每层 128–512 个路由专家：

| 骨干 | 每层专家 $E$ | 每 token 激活 $k$ |
|:---|:---:|:---:|
| Qwen3-VL-30B-A3B-Thinking | 128 | 8 |
| Qwen3.5-35B-A3B | 256 | 8 |
| Qwen3.6-35B-A3B | 256 | 8 |
| Qwen3.5-122B-A10B | 256 | 8 |
| Qwen3.8-Flash-Next | 512 | 10 |
| GLM-5.3-Flash | 288 | 8 |
| DeepSeek-V4.1-Flash | 384 | 6 |

每个骨干 8 个内存预算：$b/E \in \{1/16, 1/8, 3/16, 1/4, 3/8, 1/2, 3/4, 1\}$。九个基准：MMStar、MathVision-mini、MMMU、MMBench-EN、MathVista-mini、ChartX QA、OmniSpatial（多模态 7 项）+ FrontierScience、GPQA-Diamond（纯文本科学推理 2 项），报告均值对 9 项等权。排序基线 8 个（Frequency、Routing mass、EAN、REAP、RCS、RCS-LOO、RAZOR 单遍 + NAEE 多遍）；恢复基线为 Star Elastic、MoSE（宽度切片 supernet）与 Sandwich KD，全部使用 125 次更新与相同 8 档 BF16 预算，完整专家蒸馏基线均从 Nested-MoE 的 Stage-1 排序出发（隔离排序差异，只比恢复方法）。

### 5.2 训练自由排序（Stage 1 alone）

恢复训练之前，Nested-MoE 的排序在 7 个骨干中 5 个取得最高 8 预算均值；对最强多遍基线 NAEE 在 6 个骨干上占优。压缩越深优势越大：Qwen3-VL-30B 上对 NAEE 的均值优势为 5.49 分（全 8 预算），只看保留 ≤25% 专家的四个最低预算时扩大到 11.01 分；48 专家档两者接近（56.38 vs 56.22），32 专家档拉开到 12.23 分（46.13 vs 33.90）。DeepSeek-V4.1-Flash 上排序在四个最低预算（24–96 专家）全部第一，且 9 个基准的 8 预算均值均为第一。

![Figure 3: Training-free expert ordering on seven backbones](Figures/2026-12-25-nested-moe-fig3.jpg)

*图4（论文 Figure 3）：7 骨干训练自由排序的逐预算九基准均值（(a)–(g) 各骨干），插图为 Nested-MoE 与该骨干最强基线的 8 预算均值对比；右下角面板为 Nested-MoE 对 8 个剪枝基线在各档预算的排名。GLM-5.3-Flash 在最高预算档（288 专家，400.58 GiB）上 RAZOR 均值 78.90 略高于 Nested-MoE 77.57，是排序阶段少数被反超的点。*

### 5.3 恢复结果主表（Table 1：Qwen3-VL-30B 与 Qwen3.5-35B）

Qwen3-VL-30B-A3B-Thinking（冻结教师均值 67.71）：

| 方法 | 阶段 | MMStar | MathVision mini | MMMU | MMBench EN | MathVista mini | ChartX QA | Omni Spatial | Frontier Sci. | GPQA Diamond | Mean |
|------|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| NAEE（最强剪枝基线） | Frozen | 43.83 | 34.09 | 38.83 | 53.27 | 46.38 | 37.07 | 29.48 | 10.47 | 30.68 | 36.01 |
| Nested-MoE | Frozen | 50.51 | 40.25 | 42.81 | 61.63 | 55.93 | 46.08 | 33.48 | 9.77 | 33.02 | 41.50 |
| Star Elastic† | Recovered | 56.49 | 28.21 | 43.12 | 77.99 | 59.95 | 50.79 | 40.32 | 3.28 | 26.39 | 42.95 |
| MoSE† | Recovered | 43.99 | 21.26 | 36.04 | 63.87 | 43.44 | 37.97 | 32.75 | 5.47 | 23.61 | 34.27 |
| Sandwich KD | Recovered | 63.89 | 45.39 | 48.47 | 81.23 | 70.46 | 59.77 | 42.84 | 8.52 | 35.35 | 50.66 |
| Nested-MoE | Recovered | 64.93 | 50.70 | 54.22 | 81.75 | 70.62 | 59.90 | 44.30 | 10.55 | 44.57 | 53.50 |

Qwen3.5-35B-A3B（冻结教师均值 73.11）：

| 方法 | 阶段 | MMStar | MathVision mini | MMMU | MMBench EN | MathVista mini | ChartX QA | Omni Spatial | Frontier Sci. | GPQA Diamond | Mean |
|------|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| RCS（最强单遍剪枝基线） | Frozen | 52.76 | 42.27 | 43.22 | 62.99 | 60.65 | 54.67 | 37.27 | 16.88 | 38.57 | 45.47 |
| Nested-MoE | Frozen | 54.42 | 49.22 | 43.01 | 62.58 | 64.81 | 57.40 | 40.64 | 13.67 | 36.17 | 46.88 |
| Star Elastic† | Recovered | 56.34 | 25.12 | 39.61 | 77.24 | 61.71 | 58.58 | 39.25 | 5.55 | 21.72 | 42.79 |
| MoSE† | Recovered | 54.86 | 27.63 | 42.31 | 72.88 | 56.67 | 54.18 | 38.51 | 10.16 | 30.05 | 43.03 |
| Sandwich KD | Recovered | 72.14 | 58.72 | 58.71 | 86.44 | 79.94 | 70.75 | 53.78 | 19.84 | 48.86 | 61.02 |
| Nested-MoE | Recovered | 73.03 | 64.14 | 60.14 | 86.84 | 79.78 | 70.95 | 54.31 | 19.61 | 51.14 | 62.22 |

（†为宽度切片 supernet；表中所有数值均为 8 预算等权平均，Mean 为 9 基准等权平均，来自论文 Table 1。）恢复使 Qwen3.5-35B 的 8 预算均值提升 +15.34（46.88 → 62.22），Qwen3-VL-30B 提升 +12.01（41.50 → 53.50）。最难的 FrontierScience/GPQA-Diamond 仍是短板：教师 33.12/75.25 对应恢复后 Nested-MoE 19.61/51.14，即最重压缩下纯文本科学推理损失最大。

### 5.4 其余五个骨干（Table 2，8 预算均值）

| 骨干 | Frozen (Stage 1) | Star Elastic† | MoSE† | Sandwich KD | Nested-MoE |
|------|:---:|:---:|:---:|:---:|:---:|
| Qwen3.6-35B-A3B | 45.27 | 41.69 | 41.47 | 60.42 | **60.65** |
| Qwen3.5-122B-A10B | 51.60 | 47.69 | 51.79 | 64.08 | **64.82** |
| Qwen3.8-Flash-Next | 53.81 | 55.99* | 51.99 | 68.10 | **68.65** |
| GLM-5.3-Flash | 47.76 | 47.48 | 46.52 | 61.50 | **62.83** |
| DeepSeek-V4.1-Flash | 62.58 | 56.97* | 31.31 | **67.33** | 67.05 |

（*为 Star Elastic 学习路由未能收缩到目标预算的超预算 checkpoint：Qwen3.8 上 96 专家超 64 专家档 12.5%，DeepSeek 上超 24 专家档 26.5%；DeepSeek 是 Nested-MoE 唯一输给 Sandwich KD 的骨干，差距 0.28 分。）

### 5.5 与基线的核心对比结论

- **vs 宽度切片 supernet**：全 7 骨干领先 10.08–35.74 分；对每骨干更强的那个基线也有 10.08–19.19 分。根源是宽度切片破坏预训练投影与残差流对齐：同样 ~35.4 GiB 档，MoSE 54.61 vs Nested-MoE 70.97（+16.36 分）。1/16 容量空答案率 12.0% vs 29.6%（Star Elastic）/52.8%（MoSE），说明推理闭合问题在重压缩下主导宽度切片的失效。学习路由的预算塌缩（5.4 节注）使宽度切片无法严格满足目标内存，而前缀导出天然严格达标。
- **vs Sandwich KD**：7 骨干中 6 个胜出，最大优势在 Qwen3-VL-30B（+2.85 分且 8 档全胜）；DeepSeek 67.05 vs 67.33 基本持平。分预算看互有胜负：1/16 容量 Sandwich 在 6 骨干更高，半容量 Nested-MoE 在 6/7 骨干更高——即「极小预算下 Sandwich 的端点训练有帮助，中间预算下共享冻结教师 + 掩码保护更稳」。
- **逐预算曲线（Qwen3.5-35B recovered Mean）**：16 专家 41.72 → 32 专家 52.66 → 48 专家 56.30 → 64 专家 60.60 → 96 专家 68.09 → 128 专家 70.97 → 192 专家 73.43 → 256 专家 73.97。恢复的最大增益出现在 1/16 与 1/8 档（DeepSeek 24 专家从 18.00 升至 38.61）；七个骨干恢复增益等权平均 12.9 分。

## 第 6 章 消融与训练成本

### 6.1 Stage-1 组件消融（Qwen3.5-35B-A3B，Table 3）

| 阶段 | 结束约束 | 输入重校准 | MMStar | MathVision mini | MMMU | MMBench EN | MathVista mini | ChartX QA | Omni Spatial | Frontier Sci. | GPQA Diamond | Mean | Δ |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Frozen | × | √ | 54.27 | 49.22 | 42.81 | 61.70 | 63.71 | 56.28 | 40.25 | 13.75 | 34.53 | 46.28 | −0.60 |
| Frozen | √ | × | 54.10 | 48.52 | 41.85 | 61.71 | 62.71 | 57.14 | 40.18 | 14.77 | 34.53 | 46.17 | −0.71 |
| Frozen | √ | √ | 54.42 | 49.22 | 43.01 | 62.58 | 64.81 | 57.40 | 40.64 | 13.67 | 36.17 | 46.88 | Ref. |
| Recovered | × | √ | 72.13 | 62.17 | 58.65 | 85.97 | 80.16 | 71.71 | 54.00 | 18.44 | 46.40 | 61.07 | −1.15 |
| Recovered | √ | × | 72.83 | 62.13 | 58.79 | 86.24 | 79.30 | 70.78 | 54.33 | 20.08 | 49.37 | 61.54 | −0.68 |
| Recovered | √ | √ | 73.03 | 64.14 | 60.14 | 86.84 | 79.78 | 70.95 | 54.31 | 19.61 | 51.14 | 62.22 | Ref. |

结论：**输入重校准**在恢复前 +0.71 分、恢复后 +0.68 分；**结束位置约束**恢复后效应更大——恢复前 +0.60 分（32 专家档 +3.55 分），125 次更新后 +1.15 分（61.07 → 62.22，96 专家档 +2.41 分）。附录 C.1 的完整组合消融显示去掉带符号删除边际会再降 0.52 分。约束作用于答案形成机制的直接证据：38 条 held-out 序列上，结束位置的平均重构误差从 0.309 降到 0.172，而全响应误差几乎不变（0.193 → 0.185）；`</think>` 八 token 窗口内的冻结 KL 平均下降 19.0%；16 专家档下含候选答案的响应占比从 20.2% 升至 39.5%。

![Figure 4: Per-budget accuracy gains of the ending-position constraint (panel d)](Figures/2026-12-25-nested-moe-fig4d.jpg)

*图5（论文 Figure 4d）：加入结束位置约束后，125 次更新在全部 8 个预算档都取得精度增益（灰→蓝），96 专家档增益最大（+2.41 分）。约束的收益主要经由「保住分隔符 → 验证器更早识别正确答案 → 掩码更早生效」这条链路放大。*

### 6.2 Stage-2 掩码规则消融（Table 4，Mean/Δ 列）

固定同一 Stage-1 排序、相同初始权重/教师响应/预算对与 2N 归一化，125 次更新：

| 骨干 | 掩码规则 | Mean | Δ（vs None） |
|------|------|:---:|:---:|
| Qwen3-VL-30B-A3B-Thinking | Single-budget KD | 52.84 | −0.50 |
| Qwen3-VL-30B-A3B-Thinking | None（Plain KD） | 53.34 | Ref. |
| Qwen3-VL-30B-A3B-Thinking | All（无条件掩码） | 53.37 | +0.03 |
| Qwen3-VL-30B-A3B-Thinking | Random（同数量随机） | 53.24 | −0.10 |
| Qwen3-VL-30B-A3B-Thinking | Verified（Nested-MoE） | **53.50** | +0.16 |
| Qwen3.5-35B-A3B | Single-budget KD | 61.62 | +0.26 |
| Qwen3.5-35B-A3B | None（Plain KD） | 61.36 | Ref. |
| Qwen3.5-35B-A3B | All（无条件掩码） | 61.94 | +0.58 |
| Qwen3.5-35B-A3B | Random（同数量随机） | 62.01 | +0.65 |
| Qwen3.5-35B-A3B | Verified（Nested-MoE） | **62.22** | +0.85 |

关键观察：**无掩码的双预算蒸馏不保证优于单预算 KD**（Qwen3.5-35B 上 61.36 低于 61.62）——梯度冲突是真实的。Verified 比无条件 All 高 0.13/0.28 分、比同数量 Random 高 0.26/0.21 分，说明收益来自「选对了要保护的 prompt」而非「屏蔽了梯度流量」。Verified 在 Qwen3.5-35B 的全部 8 档预算都优于 None，且把 7 个压缩子模型全部抬到单预算 KD 之上；32 专家档从 51.47（single-budget）→ 50.62（None）→ 52.66（Verified），冲突在该档最严重、掩码收益 +2.04 分。

![Figure 5: Per-budget accuracy differences of masking rules (panel c)](Figures/2026-12-25-nested-moe-fig5c.jpg)

*图6（论文 Figure 5c）：Qwen3.5-35B 上 None/All/Verified 相对 single-budget KD 的逐预算差。低预算区（16–32 专家）None 明显为负（冲突破坏），Verified 转正且领先；高预算区三者趋同。*

### 6.3 验证统计与掩码行为

Verified 与 Random 在 Qwen3.5-35B 上都屏蔽 25.2% 的 prompt，但覆盖的 teacher token 比例不同：Verified 覆盖 15.3%、Random 25.6%——被小模型验证通过的 prompt 倾向有更短的教师响应。验证通过率随预算上升：16 专家 17.2% → 96/128 专家约 30%。诊断实验（1,408 对 16 专家配对 probe，前 32 次更新）中，结束位置约束把无效边界率从 41.2% 降到 35.2%；1,408 对中 164 对验证结果不同，其中 130 对双方边界合法（两排序各 65 次通过），34 对只有一方边界合法（约束排序 26 vs 8）——即整个净增 18 次验证通过全部来自边界合法性的改善，且有 5 例小模型答案本已正确、仅因分隔符损坏而无法触发掩码。

### 6.4 训练成本（Table S2）

| 骨干 | 掩码规则 | Mean | GPU-hours | 相对工作量 |
|------|------|:---:|:---:|:---:|
| Qwen3-VL-30B-A3B-Thinking | None（Plain KD） | 53.34 | 204.8 | 0.45× |
| Qwen3-VL-30B-A3B-Thinking | All（无 probe） | 53.37 | 192.8 | 0.42× |
| Qwen3-VL-30B-A3B-Thinking | Verified | 53.50 | 457.4 | 1.00× |
| Qwen3.5-35B-A3B | None（Plain KD） | 61.36 | 339.9 | 0.45× |
| Qwen3.5-35B-A3B | All（无 probe） | 61.94 | 342.2 | 0.46× |
| Qwen3.5-35B-A3B | Verified | 62.22 | 752.0 | 1.00× |

probe 生成占 Verified 训练时间的一半以上，总成本约 2.2× None。预算受限时的实用替代：无 probe 的 All 变体成本与 None 相当（0.42–0.46×），在 Qwen3.5-35B 上保留 Verified 相对 None 平均增益的 67.4%，但 32 专家档比 Verified 低 1.18 分。一次 Stage-2 运行产出整个 8 预算家族，摊薄到单个 checkpoint 的成本远低于逐预算独立训练。

## 第 7 章 代码仓库与部署

### 7.1 仓库与 CLI

官方实现（Apache-2.0）提供 `nmoe` 命令行工具，核心工作流是「导出即部署」：`nmoe export --model Qwen3.5-35B-A3B --source exports/M64 --experts 32 --output exports` 从已导出的 64 专家模型直接切出 32 专家模型——前缀嵌套保证专家序共享，无需再训练或再下载。仓库含 docs/TRAINING.md（自训）、docs/INFERENCE.md（部署/推荐预算）、docs/MEMORY.md（显存估算）、results/device-memory.csv 与 results/budgets.csv（71 组测量）；另有简体中文 README。

### 7.2 HF 模型家族与显存范围

| HF 模型（Transl/Nested-MoE-*） | 全池 | 可保留专家/层 | 权重显存（GiB） |
|------|:---:|:---:|:---:|
| Qwen3-VL-30B-A3B-Thinking | 128 | 8–128 | 7.23–57.87 |
| Qwen3.5-35B-A3B | 256 | 16–256 | 9.11–65.39 |
| Qwen3.6-35B-A3B | 256 | 16–256 | 9.11–65.39 |
| Qwen4-35B-A3B（论文外新增） | 256 | 16–256 | 47.96–104.24 |
| Qwen3.5-122B-A10B | 256 | 16–256 | 25.73–228.29 |
| Qwen3.8-Flash-Next | 512 | 32–512 | 119.37–330.42 |
| GLM-5.3-Flash | 288 | 18–288 | 53.03–584.77 |
| DeepSeek-V4.1-Flash | 384 | 24–384 | 224.31–476.58 |

（显存为单 GPU 全部 BF16 权重、不含 KV cache 与运行时开销。）论文发表后作者补充测了 Qwen4-35B-A3B 的 15 个尺寸（含 7 个训练中未采样的档位），说明前缀导出对训练外预算具备插值泛化。

### 7.3 复现要点

训练侧的三个关键超参数：Stage-1 校准轨迹 300 条（每个预算边界重用）；Stage-2 训练集 15,965 prompt（三源清洗后域分层采样，与评测基准无题目重叠）；125 次 AdamW 更新、batch 128、峰值学习率 $2 \times 10^{-5}$。需要 ground truth 的确定性验证器意味着训练数据必须带参考答案（开放生成数据退化为 Plain KD）；复现 Verified 完整流程需预留约 2.2× Plain KD 的算力。
## 第 8 章 局限性与延伸阅读

### 8.1 方法论局限

**1. 确定性验证器依赖 ground truth**

- Stage 2 的选择性掩码依赖确定性验证器：检查小模型 probe 的格式与最终答案是否匹配 ground truth。开放性（open-ended）prompt 无从验证，退化为普通联合蒸馏（论文 §5 Limitations）。
- probe 生成在 Verified 配置下占训练时间一半以上（App A.5）。
- 验证器判定覆盖有限：probe 通过率从 16 experts 的 17.2% 到 96/128 experts 的约 30%，Verified 实际屏蔽 25.2% 的 prompts（折合 15.3% 的 teacher tokens）。
- 该机制在紧预算处不可省：32 experts 时普通联合蒸馏（None）均值 50.62 反而低于单预算独立蒸馏的 51.47，只有 Verified 升到 52.66。
- 论文给出的改进方向（§5）：轻量学习式验证器或更廉价的代理信号，以更低成本把选择性掩码扩展到更广的指令数据。

成本-收益对照（Table S2；GPU-hours 为单个模型族全部 8 档的一次 125-update 训练，不含离线教师生成、初始化、导出与评测）：

| 配置（Qwen3.5-35B / VL-30B） | GPU-hours | 八预算 Mean | Δ vs None |
|------|------|------|------|
| None（Plain KD） | 339.9 / 204.8 | 61.36 / 53.34 | Ref. |
| All（无条件掩码，无 probe） | 342.2 / 192.8 | 61.94 / 53.37 | +0.58 / +0.03 |
| Random（count-matched） | 754.2 / 451.9 | 62.01 / 53.24 | +0.65 / −0.10 |
| Verified（默认） | 752.0 / 457.4 | 62.22 / 53.50 | +0.85 / +0.16 |

- 默认 Verified 为最后约 1/3 的掩码增益支付约 2.2× 算力：免 probe 的 All 成本仅 0.42–0.46× Verified，却保留 67.4% 的平均增益（35B 上 8 个预算全部超过 None）。
- Random 对照说明增益并非全部来自验证信号：35B 上 Random 相对 None +0.65 分，已接近 Verified 的 +0.85 分；VL-30B 上 Random −0.10 分而 Verified +0.16 分。论文的直接证据是 32-expert 档 Verified 超出 All 1.18 分（未取整，Table S10）。
- Verified 设为默认的机理原因（App A.5）：unverified prompts 上两个子模型都仍可更新重叠专家，兼顾保护与学习。

**2. 每层统一保留同数专家**

- 8 档预算（b/E ∈ {1/16,…,1}）在所有 MoE 层统一保留 b 个专家，非均匀逐层预算未探索（§5）。
- Stage 1 本身就是逐层独立排序（每层有自己的删除序 π_ℓ 与 Gram 代价），逐层敏感度差异客观存在；论文推测非均匀预算可进一步提升紧档位精度，但未给出实验。
- Stage 2 每步均匀采样两个预算 b < b'（§3.3），采样策略同样固定为均匀，未探索偏向紧档位的采样。

**3. 仅针对 BF16 专家权重**

- 全部内存收益来自保留专家数量的变化（65.4 GiB → 35.4 GiB，−45.9%）。
- 激活专家数 k 与每专家宽度保持不变，所有报告的节省均为 resident BF16 weight memory（如 DeepSeek-V4.1-Flash 半容量 −134.5 GiB/−28.8%）；attention/KV-cache 与激活显存不在优化范围，权重节省不等于端到端显存节省。
- 量化与 KV-cache 压缩被视为正交方向，组合效果未验证（§5）；端侧系统已普遍叠加低比特权重（见 8.2 ESPA 的 FP4/NVFP4），组合后能否等比放大 −45.9% 论文未给出数据。

**4. 评测局限：最难基准上的恢复增益有限**

- 9 基准中 teacher 绝对分最低的列是 Frontier Sci.（Qwen3.5-35B 33.12、Qwen3-VL-30B 31.25，为全表最低），GPQA-Diamond（75.25/73.74）同处低分段；其余 7 列在 59.03–93.33 之间（Table 1）。

Frontier Sci. 列的恢复证据（Table 1）：

| 项目 | Qwen3-VL-30B | Qwen3.5-35B |
|------|------|------|
| teacher | 31.25 | 33.12 |
| frozen Nested-MoE | 9.77 | 13.67 |
| recovered Nested-MoE | 10.55 | 19.61 |
| Δ recovered vs frozen | +0.78 | +5.94 |
| Mean Δ（同行） | +12.01 | +15.34 |

- 恢复整体平均提升 12.9 分，Frontier Sci. 上的增益最小，远未同比例恢复。
- frozen 阶段在硬基准上不敌部分单遍基线：35B 的 Frontier Sci. 13.67 低于 RAZOR 17.27 与 RCS 16.88，GPQA 36.17 低于 REAP 43.69、RCS 38.57、RAZOR 38.07。
- 弱点呈骨干依赖而非跨骨干稳定：VL-30B 的 frozen GPQA 33.02 为全部 frozen 方法中最高。
- recovered 阶段 Frontier Sci. 在 3/7 骨干上低于 Sandwich KD：Qwen3.5-35B 19.61 vs 19.84、GLM-5.3-Flash 16.80 vs 18.05、DeepSeek-V4.1-Flash 30.00 vs 31.41（Table 1/2）。
- Table 2 五骨干 recovered Frontier Sci. 落在 16.80–30.00 分，同期八预算 Mean 为 60.65–68.65 分，最难基准的绝对水平仍远低于其他列。
- GPQA-Diamond 的恢复增益正常（VL-30B +11.55 分、35B +14.96 分），受限集中在 Frontier Sci.。

### 8.2 与本仓库已精读论文的关系

**ESPA（arXiv:2612.29160）：端侧超内存推理，视角互补**

- ESPA 在 24 GiB 消费级 GPU 上运行万亿参数 MoE，不做任何参数削减：DeepSeek-V4-Pro 的 23,424 个路由专家以 4-bit 共 765.6 GiB 存于 SSD/host，GPU 仅保留 85–110 个固定专家槽位，host cache 160 GiB（覆盖 20.7% 专家）。
- 61 层、每层激活 6/384 个专家、每 token 访问 366 个专家；CUDA graph capture 122 区域、约 12,000 次 kernel launch/token，单 token 延迟 553 ms、吞吐 1.81 tok/s。
- 核心原则是消除冗余数据搬运：数据跨慢边界（SSD→host→GPU）至多一次，之后复用。
- Nested-MoE 走相反路线：直接缩小必驻权重（65.4 GiB → 35.4 GiB，−45.9%），换取零流式搬运开销。
- 组合点一：Nested-MoE 缩小常驻集合后，ESPA 的流式搬运只需覆盖更小的溢出部分。
- 组合点二：ESPA 全线使用 FP4/NVFP4 量化，恰是 Nested-MoE §5 承认未验证的正交组合。

**Meta Expert（arXiv:2610.27598）：跨层专家共享**

- Meta Expert 让多层路由到同一组跨层共享专家，压缩的是总存储量与检索开销；其共享轴是「层」。
- Nested-MoE 的共享轴是「预算」：前缀专家池 S_ℓ(b) ⊂ S_ℓ(b') 使 8 档子模型共享同一套专家权重。
- 两个共享轴正交，「跨层共享 + 预算前缀」的组合论文未涉及。

**MobileMoE（arXiv:2605.27358）：端侧 MoE**

- 面向端侧设备的 MoE 设计。Nested-MoE 的 8 档导出（Qwen3.5-35B 对应 9.11–65.39 GiB VRAM）为这类部署提供逐档内存阶梯。

### 8.3 延伸阅读表

| 论文 | 关系 | 一句话 |
|------|------|--------|
| Star Elastic | 宽度切片 supernet，主要对照基线 | 固定每层专家数、切 embedding 维度与专家 FFN 宽度；学习式宽度路由把紧预算塌缩到超预算 checkpoint（Qwen3.8 超 12.5%、DeepSeek 超 26.5%），恢复后八预算均值落后 Nested-MoE 10.08–35.74 分 |
| MoSE | 宽度切片 supernet，主要对照基线 | 专家 FFN 在全宽与采样宽度下联合训练；35.4 GiB 处 54.61 vs Nested-MoE 70.97，1/16 容量多模态基准空答案率 52.8%（Nested-MoE 12.0%） |
| NAEE | 训练自由多遍剪枝，最强 frozen 基线 | 每层把缓存输入重路由到候选专家子集、取重构误差最低者；token 平均掩盖推理/答案边界处的大误差，frozen 八预算均值在 6/7 骨干上被 Nested-MoE 超过（VL-30B 41.50 vs 36.01、35B 46.88 vs 43.72） |
| Sandwich KD / US-Net | 多宽度蒸馏，最强 recovered 基线 | 用作为 in-place teacher 的全模型监督子模型，教师软目标随训练漂移；Nested-MoE 改用冻结教师 + 验证器门控梯度掩码，6/7 骨干占优，但 1/16 容量时 Sandwich KD 在 6 个骨干上更高 |
| Once-for-All | supernet 思想源头 | 权重共享 supernet 一次训练、按目标硬件弹性采样宽度/深度导出子网络；Nested-MoE 把「单一权重共享族」移植到 MoE——不切宽度、按前缀保留完整专家 |
| RCS / RAZOR | 可替换性评分训练自由剪枝 | 按专家输出与 router 加权混合输出之差单遍打分；不刷新深层输入、不约束终止位置，紧预算下失真（VL-30B frozen Mean：RCS 32.10 / RCS-LOO 33.49 / RAZOR 32.07 vs Nested-MoE 41.50），但近全容量时仍可最强（GLM-5.3-Flash 288-expert 档 400.58 GiB：RAZOR 78.90 vs 77.57） |
