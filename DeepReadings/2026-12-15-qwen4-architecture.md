# On the Design of Qwen3.8-Next Architecture 深度精读 —— Qwen4 家族架构设计报告

> **论文**：On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability
> **作者**：Qwen Team（Alibaba Group）；Core Contributors：Zihan Qiu、Zekun Wang、Xiao Li、Yanpeng Li、Yang Xu、Yixuan Wang、Huaqing Zhang、Rui Men、Bo Zheng†、Dayiheng Liu†（†通讯作者）+ 26 位贡献者
> **arXiv ID**：2608.30320（v1）
> **发表时间**：2026-08-31
> **许可协议**：权重随模型发布（Qwen4-35B-A3B 已于 2026-12-04 开源）
> **代码仓库**：https://github.com/QwenLM/Qwen4；FlashQLA：https://github.com/QwenLM/FlashQLA

## 第 1 章 概述

### 1.1 一句话定位

Qwen Team 的 Qwen3.8-Flash-Next 架构技术报告——**Qwen4 家族的官方架构设计文档**（官方 repo 明言 Qwen4 开源系列与旗舰 Qwen4-Max 共享本文的架构与训练技术）：一个 125B 总参 / 6B 激活的稀疏 MoE 模型，外加 51B 放在主机内存的 n-gram 嵌入表，以 **1/3 激活参数、1/3 训练 token、约 1/9 训练 FLOPs** 追平上代 397B-A17B 旗舰，且全程零 loss spike、不依赖 qk-clip/SwiGLU-clip 等显式稳定性手段。

### 论文图表总览

| 编号 | 内容 | 章节 |
|------|------|------|
| **Figure 1** | 架构总览（GDN+QSA 交替、GR 残差、n-gram 层、MTP） | 第 1 章 |
| **Figure 2** | GDN token mixer 完整数据通路 | 第 3 章 |
| **Figure 3** | QSA 压缩索引器与稀疏核心注意力 | 第 3 章 |
| **Figure 7** | GR 增强的跨层信息通路分解 | 第 4 章 |
| **Figure 13** | 生产运行前 276B token 的三组对照验证 | 第 7 章 |
| **Table 1** | 注意力架构消融（Full/SWA/GDN hybrid） | 第 3 章 |
| **Table 2** | QSA vs 全注意力：短上下文 8 基准 | 第 3 章 |
| **Table 3** | QSA vs 全注意力：RULER/MRCR 长上下文 | 第 3 章 |
| **Table 5** | 残差读写消融（Pre-norm→mHC→GR） | 第 4 章 |
| **Table 6** | GR vs AttnRes 家族 | 第 4 章 |
| **Table 7/8/9** | n-gram 位置 / 词表（固定预算 / 追加参数） | 第 5 章 |
| **Table 10** | 新 scaling law 五组学习率对照 | 第 6 章 |
| **Table 11** | 14 基准主结果（vs 27B-Base / 397B-Plus-Base） | 第 8 章 |

### 1.2 核心贡献

1. **三轴联合评估方法论**：每个架构改动同时沿「loss+下游基准 / 训练-prefill-decode 成本 / 最优超参与训练稳定性」三条轴评估，并显式报告三轴不一致的案例——这是贯穿全文的设计哲学，也是它区别于常规架构报告的核心。
2. **四大架构组件的系统性消融**：GDN+QSA 混合注意力（1/4 层全局注意力在继续预训练时替换为块级稀疏 QSA）；Gated Residual 四分支残差流（把表达能力集中在「读」，删除分支混合算子）；Layer 2 单层 n-gram 嵌入（容量外挂在加速器之外）；Muon 优化器（含融合参数拆分、Canzona 分布式正交化、CUDA graph 整步捕获）。
3. **Scaling law 重拟合与两个反直觉结论**：新架构+优化器把最优 batch size 和学习率双双上移（10.8B 上验证 batch 预测 +7.2×10⁻³ loss 改善）；batch-size warmup 在 Muon 下不再必要（爬坡变体反而差 2.5–3.5×10⁻⁴ 且多花 18.8% 优化器步）。
4. **稳定性压力测试协议与机制定位**：恒定 2×/4× 学习率在中规模复现生产级失稳；4× 压力下 AdamW 基线每万步 183 次 spike，Muon+GR 零 spike 零越阈；单变量对照把稳定裕度归因到 sigmoid 门提供的显式重缩放。

### 1.3 关键结果速览

- **效率对齐**（Tab. 11）：14 基准对 397B-A17B 的 Qwen3.7-Plus-Base 赢 8 项、落后最多 2.6 分（MATH 72.78 vs 74.38、MultiPL-E 79.09 vs 81.68）；对同代 Qwen3.8-27B-Base **14/14 全胜**。
- **长上下文**（Tab. 3）：RULER 512K–1M 从 90.08 升至 93.00；MRCR 512K 从 30.66 升至 40.53、1M 从 20.71 升至 26.44（QSA 替换全注意力后不降反升）。
- **内核速度**：FlashQLA 对 FLA Triton 前向 2–3×、反向约 2×；QSA 在 1M 上下文对 FlashInfer paged GQA prefill 7.6×、decode 4.9×。
- **训练稳定性**（Fig. 13）：生产前 276B token，GR 降 loss 0.026、完整配方再降 0.032（合计 0.058）；gated 组 1000 步窗内梯度范数 std 低 4.3–4.7×；全部训练无一次 loss spike。

![Figure 1: Qwen3.8-Flash-Next architecture](Figures/2026-12-15-qwen4-architecture-fig1.png)

*图1：论文 Figure 1——架构总览。token 混合按四层一组交替（3 层 GDN + 1 层 QSA）；每个子层经 GR 读写（拓宽残差流 + elementwise 门控读）；Layer 2 的 n-gram 嵌入层经主机内存预取扩容；MTP 模块在投机解码步间复用 QSA 索引。*

## 第 2 章 研究背景与动机

本章交代报告的问题设定、方法论与相关工作坐标：2.1 说明要打破的算力墙与本报告在 Qwen 系列中的位置；2.2 给出贯穿全文的三轴联合评估方法论；2.3 按五条技术线梳理前置工作并标注本文的差异化；2.4 提炼「耦合系统」的设计哲学。后续第 3–7 章的组件精读均以本章为参照系。

### 2.1 效率困境：旗舰模型的算力墙

上一代旗舰 Qwen3.7-Plus 以 397B 总参数、17B 激活参数定义了 Qwen 系列的质量上限，但其成本构成了一面明确的算力墙：17B 激活意味着沉重的训练 FLOPs 与解码期显存流量，继续沿密集激活路线放大参数的边际收益不断递减。

Qwen3.8-Flash-Next 因此把设计目标表述为一个约束优化问题：在约 1/3 激活参数、约 1/3 训练 token、约 1/9 训练 FLOPs 的预算下追平这台旗舰。

最终形态是一个 125B 总参数的稀疏 MoE 模型，每 token 激活 6B 参数，另有 51B 参数的 n-gram 嵌入表放在主机内存按需预取，以及 4B 参数的 MTP 模块；原生 262K 上下文，经 YaRN 扩展至 1M。

结果：14 个预训练基准上 8 项领先上代旗舰，其余 6 项落后至多 2.6 分（如 MMLU 90.36 对 90.43、MATH 72.78 对 74.38、MultiPL-E 79.09 对 81.68），同时 14/14 全面胜过同代 27B 稠密基座。

架构改进叠加 6B 对 17B 的激活参数差距，也带来显著更低的推理成本——性能/效率权衡在训练与推理两端同时成立。

本报告的位置需要放在 Qwen 系列的架构预览传统中理解：「-Next」命名自 Qwen3-Next 起即标记下一代架构的预研载体——本报告沿用的 zero-centered RMSNorm 正是「Following Qwen3-Next」继承而来，Qwen3.5 的结构与超参配方则是本次要替换的上一代基线。

Qwen3.8-Flash-Next 延续了这一模式：Qwen4 开源系列直接「build upon Qwen3.8-Flash-Next」，继承其架构与训练技术（Qwen4-35B-A3B 已于 2026-12-04 开源），向上衔接 2026-11-11 预览的闭源旗舰 Qwen4-Max（2.4T 总参数、A71B 激活）。

因此这份报告在写作定位上就是 Qwen4 家族的官方架构设计文档，其中的消融方法学比单一模型规格更具传承价值。

### 2.2 三轴联合评估方法论

报告的核心方法学主张是：一次架构改动同时触及三件事——模型在下游任务上能做什么、训练与服务它各花多少钱、训练运行是否在大规模下保持最优与稳定。

据此每个候选改动都沿三条轴评估：

- 其一，loss 与下游基准。报告约定两者同向时仅报 loss，背离时必须两者并报。
- 其二，成本按训练、prefill、decode 三个阶段分别核算，不作笼统的「快慢」判断。
- 其三，改动对最优超参数（学习率、batch size）的影响，与训练稳定性。

这条方法论成立的理由在于：loss 与下游基准并不总同向移动，且报告给出了双向案例。

- **loss 降了、基准不涨**：n-gram 词表从 20V 放大到 200V（V 为 250K 基础词表）时 loss 单调下降（1.585 降至 1.526），但下游基准部分饱和或波动，仅中文基准（C-Eval 66.91 升至 74.94、CMMLU 68.10 升至 73.24）持续上行。
- **更尖锐的背离**：固定总参数预算下，loss 在 10 倍词表（占 25% 参数）处取得最低值 1.197 且随规模非单调，而下游基准相对纯 MoE 基线无明确改善——loss 最优点与精度最优点直接分叉。
- **loss 几乎不动、基准大涨**：残差读写从静态系数改为数据依赖（mHC static 到 dynamic）仅降 0.002 loss，基准均值却提升 1.98 分；作为对照，pre-norm 基线到 static 降 0.021 loss 也只换来 1.58 分。只看 loss 会完全低估这 0.002 背后的机制价值。
- **晚期才暴露的不一致**：限制每块只读 gate 最高的 2 个残差分支，预训练 loss 与基准几乎无损，后训练后质量明显退化，故弃用；去掉全局注意力层的 RoPE（NoPE 变体）在预训练与 RoPE 无差别，后训练后 endless generation 比率显著更高。两例说明预训练单轴会系统性误导架构决策。

成本与超参轴同样否决过「看似无害」的方案：batch size warmup 的两种变体最终 loss 分别差 2.5e-4 与 3.5e-4（落在运行间方差内），却多花 18.8% 的优化器步数，纯属浪费。

报告的结论是三条轴缺一不可——去掉任何一条，都会放进一条捷径。

### 2.3 相关工作脉络

Qwen3.8-Flash-Next 的四个组件各有一条清晰的前置技术线，本文在每条线上都做出了差异化选择，而非追随某个单点方案。

**线性注意力与 GDN 混合架构。** 线性注意力可解释为 fast-weight 记忆：Schlag 等（2021）指出其矩阵状态即键值关联的快速权重存储。

Gated DeltaNet（Yang 等，arXiv:2412.06464）在此之上引入门控 delta 规则：衰减门 α 控制既有状态寿命，delta 项先读出当前键已关联的值、只写残差误差，使重复键更新既有关联而非无界累加。

纯线性注意力无法精确复现直接的 token 级检索，于是混合架构保留每四层一层的全局注意力（1/4 全局注意力）。架构消融（28 层 25B-A3B、400B+80B token）支持该选择：GDN 混合九基准均值 53.81，高于 SWA 混合的 51.15 与全注意力的 49.87。

本文的差异化：以有界 sigmoid 替换原 GDN 的 SiLU 输出门（全模型一致观察到改进）、沿用 Qwen3-Next 的 zero-centered RMSNorm，以及 FlashQLA 融合 kernel（TileLang 实现，前向 2–3 倍、反向约 2 倍于 FLA Triton 基线）。

**稀疏注意力：从 DSA 到 QSA。** DSA（DeepSeek-V3.2，Liu 等，2025a）用轻量索引器生成 token 级稀疏掩码，已取得可观推理加速，但其索引器本身是 O(n²) 的，随序列变长开销不可忽视——这就是 QSA 要解决的索引开销问题。

QSA 的差异化是块级压缩索引：键按 r=4 平均池化压缩后再做部分 RoPE（64/128 维，避免平均掉不同旋转相位），块因果 ReLU 相似度打分，把索引复杂度降到 O(n²/r)；MQA 索引器仅 4 个 query 头加 1 个共享 key 头，token 预算 K=2048 对应 512 个块。

与跨层共享索引的 IndexShare（Bai 等，2026）对比：QSA 在相对索引延迟 0.25 处即追平全注意力基线，IndexShare 到 0.5 仍未追平——层间相似度低是混合架构的固有约束，层内压缩因此更适配。

**残差拓宽家族。** 该家族两支：让读写更表达（highway networks 一脉）与直接加宽残差流。

- AltUp（Baykal 等，2023）以 n_r 个并行分支加 round-robin 写入加宽流；宽度本身在 25B-A3B、400B token 下就值约 0.01 loss。
- Hyper-Connections（Zhu 等，arXiv:2409.19606）将其推广为 mix/combine/res 三个可学习算子。
- mHC（Xie 等，arXiv:2512.24880）改用 sigmoid 门并把 res 算子约束到双随机矩阵流形。
- VWN（Seed，2025）保持每分支标量、转而把 token 嵌入拆成多个窄段；xHC（Zhang 等，2026）加大 n_r 以便稀疏分支更新；AttnRes（Kimi Team，2026）用对前层输出的 softmax 注意力决定读取。

本文的演进链（25B-A3B、560B token）：pre-norm 1.617/50.91 分 → mHC static 1.596/52.49 → mHC dynamic 1.594/54.47 → GR 1.590/54.66。

GR 的差异化是把额外表达能力全部花在读取上：每分支独立 RMSNorm 后经低秩瓶颈（r=d/8）预测 elementwise 门；写降为每分支一个数据依赖标量；整体删除 res 混合算子（每块省一次全状态读，是加宽流推理成本的大头）。

与 AttnRes 对照（28 层 56 子层）：Full AttnRes 加 GatedNorm 达 1.758，与 GR 的 1.762 基本持平，块汇总变体各有损失。

**嵌入记忆。** 查找表式嵌入记忆为容量扩展提供正交维度：从 unigram 查表（Huang 等，2021）与 N Grammer（Roy 等，2022），到 overtokenized Transformer（Huang 等，2025）与嵌入层扩展（Yu 等，2025），再到 Gemma 3n（Google DeepMind，2025）、大查找层 L3（Tseng 与 De Sa，2026）与 LISA 系可扩展查找条件记忆（Cheng 等，2026）；Liu 等（2026）甚至报告扩展嵌入优于扩展专家。n-gram 化的关键一步是以局部上下文而非 token 身份为检索条件。

本文的差异化：multi-head hashing 查表加 contextual gating 注入残差流，TPP 口径固定 300 token/激活参数，51B 表放主机内存并在 Layer 2 与首层计算重叠预取；消融还表明固定预算下 n-gram 参数与 MoE 专家角色不可互换、单层放置对注意力机制不敏感。

**Muon 与矩阵优化器。** Muon（Jordan 等，2024）以 Newton–Schulz 迭代正交化动量，其可扩展性由 Moonshot 系验证（Liu 等，arXiv:2502.16982）与 Kimi K2（arXiv:2507.20534）的生产级训练确立。

本文的差异化是给出 Muon 的参数级适用边界与工程化规则：仅用于真正充当线性映射的二维权重（注意力 q/k/v 与输出投影、GDN 输入/输出投影、专家 fc1/fc2、n-gram K/V 投影）；router（各维近似独立的专家分数、无共享线性结构）、嵌入与输出头、GR 的细长低秩投影均留 AdamW。

融合参数（qkv、fc1、GDN 输入投影）按 head/gate-up 粒度拆分后再正交化；NS 取 8 步并采用 Polar Express（Amsel 等，2025）的 per-step 系数；缩放 γ(A,B)=0.2·√max(A,B) 使更新 RMS 与形状无关；大规模实现依赖 Canzona（Wang 等，2026a）的 α-均衡静态分区与异步 Micro-Group 管线。

### 2.4 设计哲学：耦合系统

报告反复强调的顶层信念是：架构、效率与优化不是三个可独立调优的模块，而是一个耦合系统。

最清晰的例证是一条因果链：GR 的门控读取提供了 outlier 驱动的 rescaling，带来可测量的稳定裕度——压力测试中 4 倍学习率下 Muon+GR 零 spike、零越阈，而 Qwen3.5+AdamW 达 183 spikes/万步。

这份裕度允许重拟合的 scaling law 把最优 batch size（12.6M 提到 25.2M）与学习率整体上移、学习率随规模衰减更慢；更大的 batch 改善大规模并行吞吐，更高的学习率改善收敛——稳定性投资直接兑换成效率与质量。

第二条哲学是逐阶段成本核算引导设计：训练成本的答案是把 GDN kernel 融合进 FlashQLA；prefill 由全上下文注意力主导，于是 QSA 把力气花在压缩索引器上（1M 上下文 kernel 级 7.6 倍）；decode 由显存流量主导，于是 GDN 保持定长状态、GR 删掉 res 算子、残差态改存 FP8。

成本核算甚至决定超参策略——batch warmup 被弃用不是因为它不稳定，而是它用 18.8% 的额外步数买不到任何收益。

第三条是评估纪律：每个主张都在全评估预算仍可负担的规模上检验，并把测试场景设计成能暴露生产失稳形态——压力测试把学习率钉在最优值的倍数上、跳过衰减，以在中等预算内复现生产运行长时间处于峰值学习率的工况；scaling law 的两条预测分别在其最敏感的规模区间单独验证。

凡预训练指标一致而后期评估背离之处，联合协议在进入生产之前抓住分歧。也正是这套纪律让训练全程零 loss spike、无需 qk-clip 或 SwiGLU-clip 之类的显式激活控制成为可验证的结论而非运气。

这套方法学也有它自己的代价与边界——评估吞吐成为设计空间搜索的最大瓶颈、多数结论取自中规模消融等，将在第 9 章的局限性一节集中讨论。

## 第 3 章 架构 I：GDN + QSA 混合注意力

### 3.1 设计动机与注意力混合比

全注意力的 token 混合代价随序列长度平方增长、KV cache 随解码线性增长；滑动窗口注意力（SWA）把感受野限制在局部，代价是窗口外信息只能靠深度间接传播。Qwen3.8-Flash-Next 的解法是层间混合：**每四层一组，三层 GDN + 一层全局注意力**。GDN 把前缀压缩进固定尺寸的循环状态（线性成本），全局注意力层保留有限状态记忆无法精确复现的 token 级直接检索——周期性全注意力对长上下文性能尤其重要。

模型级还有一个后训练才暴露的细节：全注意力层保留 RoPE。RoPE 与 NoPE 变体在预训练期几乎无差，但 NoPE 在后训练后 endless generation（无法终止）率显著更高。

### 3.2 Gated DeltaNet：公式与参数化

线性注意力可解释为快权记忆——把 key-value 关联存进矩阵状态。对每个头，设 $q_t, k_t \in \mathbb{R}^{d_k}$、$v_t \in \mathbb{R}^{d_v}$，GDN 维护状态 $S_t \in \mathbb{R}^{d_k \times d_v}$（实现约定下取转置），应用门控 delta 规则：

$$
\widetilde{S}_{t-1} = \alpha_t S_{t-1},
$$

$$
e_t = v_t - \widetilde{S}_{t-1}^{\top} k_t,
$$

$$
S_t = \widetilde{S}_{t-1} + \beta_t k_t e_t^{\top},
$$

$$
y_t = S_t^{\top} q_t.
$$

其中 $\alpha_t \in (0,1)$ 是数据依赖衰减，$\beta_t \in (0,1)$ 控制 delta 更新。等价形式：

$$
S_t = \alpha_t \left( I - \beta_t k_t k_t^{\top} \right) S_{t-1} + \beta_t k_t v_t^{\top}.
$$

两个门角色互补：衰减 $\alpha_t$ 全局控制既有状态的寿命；delta 项先估计 $k_t$ 已关联的值、只写入残差误差——重复或相似的键会更新已有关联而非累积无界外积。这种「定向擦除-写入」是 GDN 区别于纯加性线性注意力的本质。

![Figure 2: The Gated DeltaNet token mixer](Figures/2026-12-15-qwen4-architecture-fig2.png)

*图2：论文 Figure 2——GDN token mixer。q/k/v 投影经短因果卷积；q/k 先 L2 归一化再进门控 delta 递推；衰减门 α_t 与写入门 β_t 控制状态更新，sigmoid 输出门调制零中心 RMSNorm 后的输出。*

给定归一化残差流输入 $x_t \in \mathbb{R}^d$，内容特征经学习投影 + 短深度因果卷积产生：

$$
q_t = \mathrm{L2Norm} \left( \mathrm{SiLU} \left( \mathrm{ShortConv} (W_q x_t) \right) \right),
$$

$$
k_t = \mathrm{L2Norm} \left( \mathrm{SiLU} \left( \mathrm{ShortConv} (W_k x_t) \right) \right),
$$

$$
v_t = \mathrm{SiLU} \left( \mathrm{ShortConv} (W_v x_t) \right).
$$

短卷积在信息压入循环状态前提供显式局部归纳偏置；L2 归一化约束 $q/k$ 幅值、稳定秩一 delta 转移。写入强度与衰减参数化为：

$$
\beta_t = \sigma (W_\beta x_t),
$$

$$
\alpha_t = \exp \left[ - \exp(A) \, \mathrm{softplus} (W_\alpha x_t + b_\alpha) \right].
$$

各头独立递推后，头输出归一化并经输入依赖输出门调制：

$$
o_t = W_o \left[ \sigma (W_z x_t) \odot \mathrm{RMSNorm}(y_t) \right].
$$

两处与原始 GDN 的差异：输出门用**有界 sigmoid**（原版 SiLU），在全部实验中一致更优；沿用 Qwen3-Next 的**零中心 RMSNorm** 约束权重增长，并统一应用于全模型所有 RMSNorm 层。

### 3.3 架构消融（Tab. 1）

| 架构 | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full attention | 62.65 | 37.59 | 21.76 | 49.40 | 75.13 | 63.78 | 47.74 | 51.01 | 39.73 | 49.87 |
| SWA hybrid | 66.30 | 40.67 | 22.45 | 45.48 | 74.22 | 65.88 | 51.33 | 52.12 | 41.93 | 51.15 |
| GDN hybrid | 66.26 | 42.82 | 23.45 | 53.98 | 77.07 | 68.72 | 54.83 | 49.71 | 47.48 | **53.81** |

对照设置：28 层 25B-A3B MoE（Qwen3.5 架构），先 400B token / 4K 上下文、再 80B token / 32K 上下文；两种 hybrid 均 1/4 全局注意力，SWA 窗口 128。GDN hybrid 对全注意力 Transformer 9 基准 8 胜、对 SWA hybrid 9 中 7 胜（SWA 仅 MMLU 高 0.04 分、EvalPlus 高 2.41 分）；MATH 从 49.40 跳到 53.98（+4.58 分）是最大单项差距。

内核效率上，GDN 用 **FlashQLA**（TileLang 融合线性注意力 kernel 库）优化：NVIDIA GPU 上对 FLA Triton 基线前向 **2–3×**、反向约 **2×** 加速，代码与基准测试全部开源。

### 3.4 Qwen Sparse Attention：压缩轻量索引器

动机直指 DSA 的痛点：token 级轻量索引器在序列增长时其自身 $O(n^2)$ 开销不可忽略。QSA 的解法是**把索引对象从 token 换成微块**——序列压缩成微块表示后再估计重要性，使索引成本随序列长度相对下降；层内压缩不依赖跨层相似性，天然适配混合架构（与 IndexCache 类跨层共享索引的方法形成对照）。

![Figure 3: Overview of QSA](Figures/2026-12-15-qwen4-architecture-fig3.png)

*图3：论文 Figure 3——QSA 总览。左侧索引器用压缩因果注意力掩码给 key 块打分并选出 top-k 块索引；右侧索引展开为微块稀疏注意力掩码，供稀疏核心注意力计算。*

**索引器结构与打分**。给定输入隐状态 $x_i$，索引器采用 MQA 结构（H 个 query 头 + 1 个共享 key 头），先做轻量投影：

$$
\hat{q}_i^h = \mathrm{RMSNorm} (W_Q^h x_i), \qquad k_i = W_K x_i.
$$

key 序列按 r 个 token 一块不重叠划分、平均池化压缩（记块 b 起点为 $p_b = b \cdot r$）：

$$
\hat{k}_b = \mathrm{RMSNorm} \left( \mathrm{AvgPool} (k_{p_b : p_b + r - 1}) \right), \qquad 0 \leq b < \lfloor n/r \rfloor.
$$

位置编码用 **partial RoPE**：每头 128 维中只对 64 维施加（与核心注意力模块的旋转维度一致）。关键设计是**先压缩后编码**——先把块摘要成内容表示、再赋单一块级位置，避免对具有不同旋转相位的 token 表示取平均。query 保留 token 位置 $i$，压缩 key 取块起点 $p_b$：

$$
q_i^h = \mathrm{PRoPE}(\hat{q}_i^h, i), \qquad \bar{k}_b = \mathrm{PRoPE}(\hat{k}_b, p_b).
$$

块级重要性分数经块因果打分——对 query token i 与压缩块 b，ReLU 激活的 query-key 相似度对所有索引器头求和：

$$
I_{ib} = \begin{cases} \sum_{h=1}^{H} \mathrm{ReLU} \left( \langle q_i^h, \bar{k}_b \rangle \right), & p_b + r - 1 \leq i, \\ -\infty, & \text{otherwise}. \end{cases}
$$

块因果条件保证每个 query 只给已完整观测的块打分。给定 token 预算 K，块预算 $K_B = \lceil K / r \rceil$：

$$
\mathcal{B}_i = \mathrm{TopK}_{K_B} (\{ I_{ib} \}_b), \qquad K_B = \left\lceil \frac{K}{r} \right\rceil.
$$

选中的块展开回 token 索引并截断到预算 K；末尾不完整块的 token 恒包含在内，构成核心注意力的最终集合。

**两阶段训练**。QSA 在继续预训练（CPT，256K 序列长度）阶段引入：

- **Stage 1 稠密蒸馏**：把主干全序列注意力分布蒸馏进索引器。token 级教师分布由全部教师头的 softmax 注意力分布求和 + $L_1$ 归一化得到；再用 max pooling 对齐到块粒度（保留 token 级显著信号、避免聚合稀释）：

$$
\bar{a}_{ib} = \mathrm{MaxPool} (a_{i, p_b : p_b + r - 1}), \qquad \hat{a}_i = \frac{\bar{a}_i}{\| \bar{a}_i \|_1}.
$$

教师分数经 Softmax 后最小化 KL 损失：

$$
\mathcal{L}_{\mathrm{KL}} = \frac{1}{N} \sum_i D_{\mathrm{KL}} \left( \hat{a}_{i,:} \parallel \mathrm{Softmax}(I_{i,:}) \right).
$$

warm-up 阶段只训索引器 1,000 步（lr 1×10⁻³），每步 8 条 256K 序列、全程合计约 2B token。

- **Stage 2 稀疏训练**：整个主干在索引器指导下适配稀疏注意力模式。选中 top-$K_B$ 块展开为 token 索引、并入末块尾 token：

$$
\mathcal{S}_i = \mathrm{Expand}(\mathcal{B}_i) \cup \left\{ r \lfloor (i+1)/r \rfloor, \dots, i \right\}.
$$

KL 损失只在 $\mathcal{B}_i$ 的块上计算，教师概率先重归一化：

$$
\mathcal{L}_{\mathrm{KL}} = \frac{1}{N} \sum_i D_{\mathrm{KL}} \left( \hat{a}_{i, \mathcal{B}_i} \parallel \mathrm{Softmax}(I_{i, \mathcal{B}_i}) \right).
$$

CPT 末段主干与索引器联合训练 8,000 步（lr 2.5×10⁻⁵），每步 96 条 256K 序列、全程合计约 200B token。

**实现与效率**。主干与 MTP 模块的全注意力层全部替换为 QSA；索引器 MQA 4 query 头 + 1 共享 key 头；token 预算 K=2048、压缩比 r=4 → 每 query 至多选 512 个完整块。融合 QSA kernel 联合计算稀疏注意力输出与 KL 损失、不物化中间结果；MTP 多步间复用 top-k 索引（沿 GLM 路线）进一步降低 draft 模型推理成本。Stage 2 稀疏训练的 loss 轨迹与全注意力高度一致（整体差在 $10^{-4}$ 量级，Fig. 4）。

索引复杂度从 $O(n^2)$ 降到 $O(n^2/r)$：序列压缩直接削减 MQA logits 计算与 top-k 选择，加速比接近压缩比。

### 3.5 QSA 评测：短上下文、长上下文与 MTP

**短上下文**（Tab. 2）：8 基准 7 项持平或更优，均值 75.9→76.8——稀疏化不伤通用能力。

| 方法 | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full Attn | 72.9 | 51.7 | 69.8 | 91.0 | 90.4 | 81.8 | 70.8 | 78.4 | 75.9 |
| w/ QSA | 73.7 | 52.1 | 71.6 | 92.2 | 91.6 | 81.1 | 72.3 | 79.8 | **76.8** |

**长上下文**（Tab. 3）：越长的上下文 QSA 优势越大。

| 方法 | RULER ≤128K | 128–256K | 256–512K | 512K–1M | MRCR 128K | 256K | 512K | 1M | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full Attn | 99.84 | 99.81 | 97.65 | 90.08 | 97.14 | 94.20 | 30.66 | 20.71 | 78.76 |
| w/ QSA | 99.89 | 99.62 | 98.95 | **93.00** | 95.98 | 93.00 | **40.53** | **26.44** | **80.93** |

**MTP 兼容性**（Tab. 4）：四步投机解码中复用 QSA 索引后，平均接受长度几乎不变（4.06→4.07）。

**架构消融**（35B-A3B 规模，RULER 至 1M）：压缩比方面，QSA 在相对索引器延迟 0.25 时即追平全注意力基线，而 IndexShare（相邻全注意力层共享索引）在 0.5 仍低于基线——层内压缩优于跨层共享（混合架构中相邻注意力层相隔三层 GDN，层间相似度有限）。索引器头数方面，稠密初始化后直接稀疏化有明显掉点，短暂联合训练即可恢复；最终取 4 个 query 头。

**内核级速度**（Fig. 6，基线 FlashInfer paged GQA；chunked prefill 16K 块 / BS=1，decode BS=4 + 3 个 MTP 步）：64K 上下文起 QSA 开始加速、随长度递增；**1M 时 prefill 7.6×、decode 4.9×**。

## 第 4 章 架构 II：Gated Residual 残差流

### 4.1 动机与家族谱系

残差连接给每个块直达网络输出的通路，Pre-norm 保证规模下的稳定——但每个块读的都是同一条流：早期写入的特征要与之后所有写入竞争（信号被稀释）。直接改造残差通路的工作分两族：一族让每层的读写更表达（highway networks 系）；另一族**把流本身拓宽**（AltUp、Hyper-Connections 用多条并行分支替换单向量）。两族互补：拓宽加容量，更精细的读写机制决定容量怎么花。

### 4.2 从宽度到 GR：五步消融

**第一步：宽度本身值多少？** 简化 AltUp 变体：块 ℓ 前的残差状态是 $n_r$ 条分支 $R^{(\ell)} \in \mathbb{R}^{n_r \times d}$，每块持有 $n_r$ 个可学习标量 h，读入为分支加权和：

$$
x^{(\ell)} = \sum_{i=1}^{n_r} h_i R_i^{(\ell)}.
$$

块输出按深度轮转写回单条分支：

$$
R_i^{(\ell+1)} = R_i^{(\ell)} + \mathbf{1}[i = \ell \bmod n_r] \, y^{(\ell)}.
$$

每块只加 $n_r$ 个参数、无矩阵乘法，代价仅是携带 $n_r$ 条分支的内存流量——却把 25B-A3B / 400B token 的训练 loss 降约 **0.01**。宽度本身就是大头收益。

**Hyper-Connections 的一般化**：HC 把上式推广为三个可学习算子——读 $H_{\mathrm{mix}}$、写 $H_{\mathrm{combine}}$、分支混合 $H_{\mathrm{res}}$：

$$
x^{(\ell)} = H_{\mathrm{mix}}^{\top} R^{(\ell)}, \qquad y^{(\ell)} = \mathcal{F}^{(\ell)}(\mathrm{Norm}(x^{(\ell)})), \qquad R^{(\ell+1)} = H_{\mathrm{res}} R^{(\ell)} + H_{\mathrm{combine}} y^{(\ell)\top}.
$$

三个算子都从残差状态预测（静态项 + 数据依赖项之和，HC 用 tanh / mHC 用 sigmoid 且约束 $H_{\mathrm{res}}$ 为双随机矩阵）。取静态项 $H_{\mathrm{mix}}^{\mathrm{s}} = e_{\ell \bmod n_r}$、$H_{\mathrm{combine}}^{\mathrm{s}} = 1$、$H_{\mathrm{res}}^{\mathrm{s}} = I$ 且数据依赖权重 $W_\star = 0$ 时，初始化精确落在 pre-norm 基线；数据依赖项 $\lambda_\star = 0$ 全程（算子保持静态、无额外计算）则退化回简化 AltUp。

**消融终点（Tab. 5，25B-A3B / 560B token，$n_r = 4$）**：

| 残差设计 | Loss | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Pre-norm | 1.617 | 64.29 | 38.40 | 21.78 | 53.92 | 77.41 | 64.73 | 51.26 | 49.25 | 37.15 | 50.91 |
| mHC (static) | 1.596 | 64.62 | 43.69 | 22.20 | 55.08 | 78.05 | 65.42 | 52.78 | 49.59 | 40.94 | 52.49 |
| mHC (dynamic) | 1.594 | 66.11 | 45.84 | 24.20 | 59.54 | 78.51 | 66.01 | 56.61 | 52.16 | 41.30 | 54.47 |
| GR | **1.590** | 66.69 | 46.02 | 23.80 | 61.18 | 78.20 | 66.54 | 56.19 | 51.36 | 42.00 | **54.66** |

五个塑造最终设计的观察：①**有界正门**：sigmoid 在 loss 和稳定性上都优于 tanh（与 GDN、注意力组件中 sigmoid 胜 SiLU/tanh 一致）；②**数据依赖**：static→dynamic 仅降 loss 0.002 却带来 1.98 分基准提升（baseline→static 降 0.021 loss 只换 1.58 分）——loss 与基准背离的典型；③**读粒度比写粒度重要**：读从每分支一标量细到每分支每通道一权重有效，写做同样细化几乎无收益；④**读全部分支**、每分支独立归一化（group RMSNorm）再加分；⑤**$H_{\mathrm{res}}$ 加不了多少**：读写足够表达后，$n_r \times n_r$ 混合算子无显著收益。

### 4.3 Gated Residual 的具体设计

GR 与先前发现的 **GatedNorm** 合并——RMSNorm 后接轻量 elementwise 自门（低秩瓶颈）能显著改善训练稳定性：

$$
\mathrm{GatedNorm}(u) = \mathrm{RMSNorm}(u) \odot \sigma \left( W_2 \, \mathrm{SiLU}(W_1 \, \mathrm{RMSNorm}(u)) \right).
$$

消融到达的「读」恰好是 GatedNorm 作用于拓宽后的流，两者合并即 GR。

**读**：先每分支独立 RMSNorm（各带增益 $\gamma_i$）：

$$
\hat{R}_i = \mathrm{RMSNorm}(R_i; \gamma_i), \qquad i = 1, \dots, n_r.
$$

再从全部分支预测每分支每通道的 elementwise 门，把门控后的分支平均为块输入：

$$
G = \mathrm{unvec} \, \sigma \left( W_u \, \mathrm{SiLU} \left( \frac{1}{n_r} W_d \, \mathrm{vec}(\hat{R}) \right) \right) \in \mathbb{R}^{n_r \times d},
$$

$$
x = \frac{1}{n_r} \sum_{i=1}^{n_r} G_i \odot \hat{R}_i.
$$

其中 vec 把分支堆成长 $n_r d$ 的向量、unvec 为其逆，$W_d \in \mathbb{R}^{r \times n_r d}$、$W_u \in \mathbb{R}^{n_r d \times r}$ 构成**瓶颈秩 $r = d/8$**。

**写**：块输出 $y = \mathcal{F}(x)$ 经每分支一个数据依赖标量写入全部分支：

$$
s = 2 \sigma \left( \frac{1}{n_r} W_w \, \mathrm{vec}(\hat{R}) \right) \in \mathbb{R}^{n_r},
$$

$$
R_i' = R_i + s_i \, y.
$$

Eq. (31)/(33) 即 HC 读/写算子取 $\phi = \sigma$、elementwise $H_{\mathrm{mix}}$、每分支标量 $H_{\mathrm{combine}}$、group-RMSNorm 的特例。**静态项对 GR 无增益**，标准随机初始化即可。每层的注意力块与 MLP 块各挂一个独立 GR 模块，$n_r = 4$。

**GR 与 HC/mHC/VWN 的本质区别在表达能力的花法**：HC/mHC 读写保持每分支标量、把容量放进 $H_{\mathrm{res}}$（mHC 再约束双随机）；VWN 拓宽 token 嵌入、切成多个窄段；**GR 把表达力全花在读上**——elementwise 门，$H_{\mathrm{res}}$ 彻底删除。删 $H_{\mathrm{res}}$ 的三重收益：①消除每块一次全残差状态读（拓宽流推理成本的大头）；② GatedNorm 本身稳训练；③去掉需要单独约束的潜在不稳源。

因为读已含归一化+门控，**GR 直接取代块的 pre-norm**（Eq. 24 的 Norm 消失）；无混合算子则分支天然隔离——一条分支只被块写、只经门读，信息流可精确追踪。

### 4.4 与 Attention Residual 对比（Tab. 6）

AttnRes 用对先前各子层输出的 softmax 注意力决定每子层的读。28 层模型（56 子层）对照：

| 残差设计 | Loss | Loss + GN |
|:---|:---:|:---:|
| Pre-norm residual | 1.789 | 1.787 (−0.002) |
| Block AttnRes, S=4 | 1.773 | 1.768 (−0.005) |
| Block AttnRes, S=2 | 1.770 | 1.766 (−0.004) |
| Full AttnRes | 1.762 | 1.758 (−0.004) |
| GR ($n_r$=4) | — | 1.762 |

Full AttnRes（该族最强）+GN 达 1.758 与 GR 1.762 持平；分块摘要化要付 0.008（S=2）/0.011（S=4）。48 层时 Block AttnRes S=4 为 1.711 vs GR 1.707——序保持。GN 在每档都降 loss（AttnRes 上 0.004–0.005、pre-norm 上 0.002）：读入越复杂，门帮助越大——这正是 GR 内嵌于读的门。

### 4.5 分支到底用来做什么：精确分解（Fig. 7）

GR 无分支混合 ⇒ 每条分支是过去输出的**纯累加器**，块读到的内容可精确分解到每个先前块的贡献。分支 c 在块 v 前：

$$
R_c^{(v)} = R_c^{(0)} + \sum_{u < v} s_c^{(u)} y^{(u)}.
$$

块 v 经门控读该分支：归一化、按通道增益 $\gamma_c$ 缩放、elementwise 门 $G_c^{(v)}$、跨分支平均。归一化除以 $\mathrm{rms}(R_c^{(v)})$，故块 u 对块 v 输入的贡献：

$$
a_{u \to v} = \frac{1}{n_r} \sum_{c=1}^{n_r} G_c^{(v)} \odot \gamma_c \odot \frac{s_c^{(u)} y^{(u)}}{\mathrm{rms}(R_c^{(v)})},
$$

归一化份额（块 v 输入中来自块 u 的比例）：

$$
\pi_{uv} = \frac{\| a_{u \to v} \|}{\sum_{u' < v} \| a_{u' \to v} \|}.
$$

分解是**精确的**（每个读者的份额求和为 1，误差 $3 \times 10^{-8}$）。比较 20 层 GR 模型与无 GR 参考模型（同配方/数据/优化器/步数、同 token 探针），报告差值 $\Delta_{uv} = \pi_{uv}^{\mathrm{GR}} - \pi_{uv}^{\mathrm{ref}}$。

![Figure 7: Cross-layer paths added by GR](Figures/2026-12-15-qwen4-architecture-fig4.png)

*图4：论文 Figure 7——GR 增强的跨层通路。每行一条残差分支；连线从写入分支的子层指向之后读回它的子层；纵轴为跨层数，线宽/透明度编码 Δuv。深色区是每四层一层的 softmax 注意力层——长程通路的落点。一条分支承载长程通路（全部连接起自 layer 0、落在 layer 10 之后），其余三条保持局部（中位跨层 1.2–3.5 层）。*

**结论一：一条长程分支 + 三条局部分支。** 780 个有序对中 21 条路径 $\Delta_{uv} \geq 0.05$；五个 GR checkpoint 每个都恰有一条这样的分支（典型跨层 10.9 层 vs 其余 3.4–3.9）。校准感：layer 15 有 30 个写者、均分约 0.03，份额 0.13 即四倍于均分。

**三个代表性通路**：

- Layer 0 GDN → layer 15 attention：份额 0.020→**0.138**（约七倍）；且从 layer 10 到 19 的每个注意力读者上都保持在 0.072–0.138、无衰减——第一层保存信息跨深度的角色（与既有观察一致）。
- Layer 10 GDN → layer 11 attention：$\Delta_{uv} = 0.117$——增益与上例同样大，但只跨一层：GR 同样加强短程连接。
- Layer 0 MLP 同时写两条分支：到 layer 15 的长程分支份额 0.008→0.058；到 layer 2 的局部分支 0.139→0.192。同一输出以不同强度同时到达近处与远处的读者——**单条残差流只有一个衰减率、无法表达这种模式**。

**结论二：重分配而非增量。** 按跨层数分组求和 $\Delta_{uv}$：相邻层（skip 1）合计 +0.96；长程（skip > 12）合计 +0.91；中程（skip 2–12）合计 **−3.21**。加权平均跨层几乎不变（3.97 vs 3.91）——跨层信息总量相似，变的是分布：GR 挑选少数通路放大、以中程为代价。

**结论三：注意力层是长程历史的整合枢纽。** 读 GR 分支最重的子层几乎全是 softmax 注意力层——GDN 压缩掉的长程显式历史，由全局注意力层回收整合。layer 0 写入最重、此后几乎不再更新，所以 layer 0 信息对后续所有层可达。

### 4.6 推理效率：三个决定

拓宽残差流的推理成本由**内存流量**主导，为此做了三次尝试：

1. **稀疏读（弃）**：训练好的模型每层 GR 写入通常由两条分支主导，于是试过每块只读门值最高的两条分支（从头训或中途引入）。预训练 loss 和基准几乎不受影响，**但后训练后质量明显退化**——又一个预训练指标会引向错误决策的案例（xHC 用更大 $n_r$ 让稀疏分支更新更容易，因内存开销未跟进）。
2. **FP8 残差态（采用）**：GR、门控注意力、GDN 的门都约束写入幅值，残差值域窄、天然适配低精度。分支存 FP8 相对 BF16 **字节流量减半**、质量几乎无损。
3. **读写融合（采用）**：Eq. (30)–(32) 的读与 Eq. (33)–(34) 的写各自融合为单个 kernel、group RMSNorm 折入读——拓宽流每块每方向只遍历一次。

## 第 5 章 N-gram 嵌入：加速器外的容量

### 5.1 机制与动机

嵌入记忆为容量扩展提供与计算正交的维度：以**当前 token 结尾的短 n-gram** 作为 key 查嵌入表，检索向量增补该 token 的表示。n-gram 记忆以近零额外每 token FLOPs 扩容，确定性寻址使其可卸载到主机内存并异步预取。实现采用多头哈希查表 + 上下文门控注入残差流，实验全程按 **TPP=300 token/激活参数** 配数据。

### 5.2 放在哪一层（Tab. 7，固定参数预算）

| 层位 | Loss | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| w/o N-gram | 1.585 | 62.78 | 33.43 | 20.97 | 32.52 | 59.21 | 53.40 | 54.06 | 52.13 | 45.42 | 45.44 |
| 1st | 1.541 | 64.19 | 35.25 | 21.30 | 36.20 | 65.73 | 56.00 | 56.16 | 50.95 | 47.45 | 47.30 |
| 2nd | 1.541 | 64.71 | 35.80 | 21.49 | 37.32 | 64.00 | 57.56 | 56.64 | 53.09 | 45.56 | **47.94** |
| 3rd | 1.543 | 63.20 | 34.93 | 20.67 | 35.74 | 63.15 | 56.71 | 55.02 | 50.15 | 44.90 | 46.76 |
| 10th | 1.544 | 64.22 | 34.99 | 20.81 | 33.80 | 62.17 | 55.54 | 54.81 | 52.69 | 43.61 | 46.62 |
| 15th | 1.543 | 65.07 | 34.95 | 21.35 | 36.12 | 63.50 | 57.15 | 55.98 | 52.21 | 44.42 | 47.37 |
| 25th | 1.541 | 64.70 | 35.15 | 22.13 | 36.26 | 63.31 | 55.73 | 55.99 | 52.66 | 44.33 | 47.40 |
| 2nd + 15th | 1.541 | 63.82 | 35.63 | 21.25 | 37.48 | 63.23 | 56.52 | 55.68 | 50.44 | 43.85 | 47.01 |
| 2nd + 25th | 1.540 | 64.94 | 35.40 | 21.80 | 37.40 | 64.33 | 57.79 | 56.45 | 51.69 | 44.73 | 47.75 |

（表含 4th=46.89、完整 10 行；摘要见原文 Table 7。）没有单一深度区间稳赢：前两层强、中层与深层有竞争力；同一预算摊到多层无一致收益；Layers 2+25 的边际 loss 下降不转化为下游提升。**单层足够**；不同放置在全注意力与 GDN 下的相对表现相似（放置选择对注意力机制不敏感）。最终放 **Layer 2**——主机内存预取与第一层计算重叠。

### 5.3 词表多大：两个正交实验

**固定总参数预算**（Tab. 8，词表以 base tokenizer 250K=V 计，按比例削 MoE 专家数补偿）：

| 词表倍数（参数占比） | Loss | Uncheatable PPL | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | C-Eval | CMMLU | MMMLU |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| None (0%) | 1.202 | 5.55 | 68.25 | 44.38 | 25.22 | 46.02 | 74.79 | 65.71 | 70.78 | 73.01 | 58.32 |
| 5× (10%) | 1.200 | 5.54 | 68.15 | 44.49 | 24.25 | 45.64 | 72.86 | 65.39 | 70.93 | 73.44 | 57.49 |
| 10× (25%) | 1.197 | 5.55 | 67.71 | 44.66 | 25.64 | 46.56 | 73.65 | 65.54 | 70.71 | 73.31 | 56.22 |
| 30× (50%) | 1.201 | 5.59 | 67.75 | 42.61 | 24.18 | 44.62 | 74.45 | 65.55 | 72.49 | 73.28 | 56.66 |

loss 非单调、10×（25% 参数）最低（与既有分配甜点一致）；域外 uncheatable PPL 各预算几乎不动，下游对 MoE-only 基线也无明确改善——**n-gram 嵌入与 MoE 专家在扩容上角色互补、不能互相替换**。

**固定 MoE 预算追加参数**（Tab. 9，20V→200V）：

| 词表倍数 | Loss | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | C-Eval | CMMLU | MMMLU |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| None | 1.585 | 62.78 | 33.43 | 20.97 | 32.52 | 59.21 | 53.40 | 66.91 | 68.10 | 54.06 |
| 20× | 1.553 | 64.14 | 34.46 | 21.83 | 37.38 | 65.09 | 57.13 | 71.75 | 72.29 | 55.94 |
| 50× | 1.541 | 64.71 | 35.80 | 21.49 | 37.32 | 64.00 | 57.56 | 72.12 | 72.48 | 56.64 |
| 100× | 1.534 | 64.70 | 35.87 | 21.93 | 36.98 | 63.08 | 56.03 | 73.75 | 72.73 | 56.65 |
| 200× | 1.526 | 64.85 | 35.21 | 21.11 | 35.34 | 62.96 | 56.23 | 74.94 | 73.24 | 55.82 |

loss 随词表**单调下降**（1.585→1.526）但下游并不跟随：部分基准饱和或波动（MATH 从 37.38 回落到 35.34、BBH 57.56→56.23）；**中文基准持续单调改善**（C-Eval 66.91→74.94、CMMLU 68.10→73.24）——n-gram 记忆对高重复模式语言（中文词组合）收益最稳。这是论文「loss 与下游精度不一致」最系统的展示。

此外还试过 token 归一化压缩词表、n-gram 阶数间非均匀分配、按频率分区——在本训练配方下均无一致收益。

## 第 6 章 优化：Muon 与超参缩放

### 6.1 Muon 的四个工程决策

Muon 对矩阵参数用 Newton–Schulz（NS）迭代正交化动量求更新方向，已被大规模训练验证。Qwen 在此之上做了四个决策：

**① 正交化配置**。NS 迭代作用于 Nesterov 加速动量（$\mu = 0.95$），正交化结果按 $\gamma(A, B) = 0.2 \sqrt{\max(A, B)}$ 缩放——使更新 RMS 与矩阵形状无关。NS 迭代采用 **Polar Express 的逐步系数调度**（给定步数预算下 minimax 最优），迭代步数取 **8**（比更少步更准，且压力测试中梯度范数 spike 的幅度与频率都更低）；Frobenius 归一化的数值稳定常数取 $10^{-14}$。

**② 参数分派**。Muon 用于「真正作为线性映射的二维权重」：注意力 q/k/v 与输出投影、GDN 输入/输出投影、路由与共享专家的 fc1/fc2、n-gram 层的 K/V 投影。**留在 AdamW** 的：输入嵌入与输出头；MoE router（Muon 恶化早期路由波动——router 每个输出维度对应一个专家分数、维度基本独立，没有正交化可利用的共享线性结构；中后期施加虽不会造成不稳定、但也无显著增益）；GR 的两个低秩投影（形状过于细长）；n-gram 嵌入表用**无 weight decay 的 Adam**。

**③ 融合参数拆分**。Megatron-LM 把注意力 qkv、SwiGLU fc1、GDN 输入投影各存为一个融合矩阵，但语义上是独立线性算子沿输出维的拼接。对融合矩阵整体正交化错在两处：迭代会**混跨无关子块的奇异方向**、$\gamma(A,B)$ 按拼接形状而非真实算子形状计算。解法：拆分→逐子矩阵独立 NS→拼回。qkv 与 GDN 输入投影按 **per-head 粒度**拆（loss 与基准均改善）；fc1 拆 gate/up 两半（loss 不变、基准略升）。拆分还提供了排除粒度：GDN 的 decay/β 投影每头产一个标量、是向量（正交化无意义）；注意力输出门与 GDN z 投影上 AdamW 与 Muon 相当或略优。

**④ 分布式与 kernel 工程**。NS 迭代需要整矩阵的全量更新（K 步约 $4K \max(A,B) \min(A,B)^2$ FLOPs），与 Megatron 分片冲突：TP 下无 rank 持整矩阵；DP 下成本对短边三次方、等元素分区造成严重 straggler。自研 **Canzona**：α-均衡静态分区器把整参数（张量内不切割）按估计 NS FLOPs 均衡指派到 DP rank + 异步 Micro-Group 管线经融合 All-to-All 跨 TP rank 重建 Muon 矩阵；每个 owner 跑与单机数学等价的步、ZeRO-1 bucket 几何保留（Megatron 的 Reduce-Scatter/反传重叠不破）。拆分后每层约上百个子矩阵、优化器步变成大量小 kernel（受 launch 开销而非算术限制）→ **整个步捕获进 CUDA graph**。

### 6.2 Scaling law 重拟合

架构+优化器都变了，旧超参配方（Qwen3.5 系列）必然次优。重拟合 Kaplan 式 scaling law 后的预测：**更大 batch + 更高学习率**，且 lr 随模型规模的衰减更慢。两条预测各自在最敏感的 regime 独立验证。

**Batch size：小模型长训练**（20 层 10.8B-A0.89B MoE，4T token，各配置按 scaling law 配 lr）：

| 配置 | Batch | 末 20B token 平均 loss |
|:---|:---:|:---:|
| 旧配方 | 12.6M | 1.5774 |
| 新预测 | 25.2M | **1.5702** |
| 1.5× 预测 | 37.7M | 1.5707 |

新拟合比旧配方改善 $7.2 \times 10^{-3}$；再涨到 37.7M 罚 $4.3 \times 10^{-4}$（不显著）。loss 在预测值以下陡升、以上平坦——预测接近最优且足够大而不浪费。

**Batch warmup 不再需要**。从 6.3M 按 6.3M 步进爬到 25.2M（524B token 处达标）的两种变体（保峰值 lr / 降峰值 lr）都不优于常量 batch：分别差 $2.5 \times 10^{-4}$ 和 $3.5 \times 10^{-4}$，还多花 **18.8% 优化器步**。机理：warmup 期小 batch 在同 lr 下梯度噪声更高、loss 更高；爬坡刚达标时的短暂优势（累计步数多）随 lr 衰减与收敛被中和。稳定性不受影响：全程无一步 loss 超局部中位 0.1，p99.9 pre-clip 梯度范数 0.088–0.190（clip 阈值 0.5）。动机层面：Muon 在 AdamW 性能退化的大 batch 区间保持数据效率，且稀疏 MoE 的大 batch 保证每步每个专家收到足够多样的 token（利于专家特化）。

**学习率：大模型短训练**（48 层 156B-A7B MoE，419B token）：

| 配置 | B | η | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 新拟合，预测最优 | 8.4M | 1.76×10⁻³ | 73.84 | 48.35 | 29.31 | 49.98 | 80.89 | 73.25 | 68.23 | **60.55** |
| 新拟合，η÷√2 | 8.4M | 1.24×10⁻³ | 73.59 | 47.00 | 28.10 | 48.92 | 77.48 | 72.00 | 66.88 | 59.14 |
| 新拟合，η×√2 | 8.4M | 2.49×10⁻³ | 73.84 | 46.92 | 28.04 | 49.58 | 80.06 | 73.82 | 68.46 | 60.10 |
| 新拟合，B×1.25 | 10.5M | 2.01×10⁻³ | 73.73 | 48.51 | 28.52 | 49.32 | 80.06 | 72.58 | 67.72 | 60.06 |
| Qwen3.5 配方 | 4.2M | 6.8×10⁻⁴ | 71.23 | 45.35 | 25.67 | 45.54 | 74.32 | 69.54 | 63.19 | 56.41 |

旧配方终点比预测最优高 $7.8 \times 10^{-3}$；预测点附近四组互差 $< 7 \times 10^{-4}$（噪声水平）——最优点坐落在一个 lr 双向 √2、batch +25% 都平坦的碗底（大 batch 名义最佳 +3×10⁻⁴）。下游同样：预测最优均值 60.55 vs 旧配方 56.41。稳定性上：五组 run 预热后 **clip 从不触发**；预测点最大 pre-clip 梯度范数仅阈值的 28%（旧配方 51%）；把 lr 再乘上去也完全稳定——新 scaling law 没有危险外推。对新 fit 内部的名次差异（单次评测、边际极窄），作者明确定性为观测性而非结论性。

## 第 7 章 稳定性：压力测试与生产验证

### 7.1 压力测试协议

万亿参数、数十万亿 token 的训练会出现中小规模实验完全没有的失稳。为在中等预算内浮现生产级失稳，设计：**恒定 lr 于最优值的 2×/4×**（跳过衰减，模拟生产 run 长期处于峰值 lr），对象为 28 层 25B-A3B MoE。判据：新配方必须**至少与已成功规模化的 Qwen3.5 结构 + AdamW 同等压力下一样稳**。统一 batch 与 clip 阈值 0.5，度量三个量：loss spike（超 201 步滚动中位 0.1 的步数）、pre-clip 梯度范数的 p99.9 与越阈次数、逐块最大激活。

### 7.2 结果：稳定性是「分类差距」

- **2× lr**：AdamW 基线开始 spike（4.3 次/万步）；两个 Muon 配置高度稳定（0.2 次/万步）。
- **4× lr**：差距变成分类性的——AdamW **183 次/万步 spike**、19,932 步中 **213 次越阈**（clipper 连续触发）；两个 Muon run **从不越阈**，Muon+GR 配置 **零 loss spike**。

机制分析（2×）：Muon run 的中位梯度范数更高、最大激活更大，却远少 spike——中位高≠不稳。加 GR 同时降 spike 的频率/幅度与激活离群幅度。

### 7.3 机制定位：门即重缩放

单变量对照（28 层，3× lr，固定 AdamW/结构/数据序，仅开关 GatedNorm）：

- 开门后 spike 率 **32.0→3.2 次/万步**（十倍降幅）、越阈 **256→20** 次。
- lr 阶梯（无门基线 1×/2×）：激活离群几乎随 lr 线性增长，spike 率涨得更快；**最高 lr + 门**的离群水平低于**最低 lr 无门**。

解读：高 lr 训练需要一种重缩放机制——没有显式门时，网络靠长激活离群来实现它，状态脆弱；乘性门直接提供重缩放，训练保持稳定。

### 7.4 生产验证（Fig. 13）

压力测试偏离了出货配置，故再用真实生产配置验证：三组 run 共享数据序/lr 调度/优化器，比较**前 276B token**——Qwen3.5 结构+Muon、同结构+GR、完整 Flash-Next 配方（精化 GR + n-gram 层）。

![Figure 13: Production verification](Figures/2026-12-15-qwen4-architecture-fig5.png)

*图5：论文 Figure 13(a)——生产运行前 276B token 三组对照的训练 loss：GR 降 0.026、完整配方再降 0.032（(b) 梯度范数与 (c) 残差最大值见原文）。*

- **Loss**：加 GR 在 276B token 处降 **0.026**；完整配方再降 **0.032**——合计 **0.058**。正是这一 loss 改善转化为基准收益（第 8 章），使 Flash-Next 以约 1/9 训练成本达到 Qwen3.7-Plus 水平。
- **梯度范数**：Muon-only 的中位范数约两倍、p99.9 为 gated 组的 **4.2×**（0.097/0.298 vs 0.053/0.071 与 0.043/0.066），且是唯一越阈的 run。gated 组 1000 步窗内 std 低 **4.3–4.7×**。把残差读与 LM 头前的最终归一化融合成单个 gated 读操作进一步降梯度范数——这大概是 Flash-Next 与 Muon+GR 之间差距的主要来源。
- **激活**：加 GR 后网络全程的残差最大值显著下降、在每个探测深度一致——**因此全程无需 qk-clip、SwiGLU-clip 等显式激活控制**。全规模训练零 loss spike、梯度范数无异常波动。

## 第 8 章 评测：14 基准主结果

评测对象为基座模型（Qwen3.8-Flash-Next-Base），14 个基准：通用（MMLU 5-shot、MMLU-Pro 5-shot CoT、MMLU-Redux 5-shot、BBH 3-shot CoT、SuperGPQA 5-shot CoT）、数理（GPQA 5-shot CoT、GSM8K 4-shot CoT、MATH 4-shot CoT）、代码（EvalPlus 0-shot 即 HumanEval/MBPP/+/++ 均值、MultiPL-E 0-shot 八语言、SWEBench-Pretrain 即给基座问题描述+相关代码生成 diff patch、以与金标 patch 的序列相似度计分）、多语（MGSM 8-shot CoT、MMMLU 5-shot、INCLUDE 5-shot）。

| 基准 | Flash-Next-Base (125B/A6B) | Qwen3.8-27B-Base | Qwen3.7-Plus-Base (397B/A17B) |
|:---|:---:|:---:|:---:|
| # Params | 125B（+51B n-gram） | 27B | 397B |
| # Activated | 6B | 27B | 17B |
| MMLU | 90.36 | 87.51 | **90.43** |
| MMLU-Redux | 90.68 | 87.26 | **91.47** |
| MMLU-Pro | **73.23** | 68.60 | 70.90 |
| SuperGPQA | **51.36** | 44.86 | 48.42 |
| BBH | **90.87** | 89.56 | 89.41 |
| GPQA | 51.42 | 45.01 | **51.52** |
| GSM8K | **93.29** | 93.18 | 92.95 |
| MATH | 72.78 | 60.54 | **74.38** |
| EvalPlus | **78.76** | 76.05 | 78.06 |
| MultiPL-E | 79.09 | 74.50 | **81.68** |
| SWEBench-Pretrain | **50.99** | 41.66 | 49.24 |
| MGSM | **89.33** | 86.37 | 85.42 |
| MMMLU | **84.86** | 79.74 | 84.53 |
| INCLUDE | 78.40 | 74.37 | **78.90** |

三个结论：①对同代 27B 稠密基座 **14/14 全胜**；②对 397B/A17B 旗舰 **8/14 胜**、落后项最多差 2.6 分（MATH −1.60、MultiPL-E −2.59、MMLU-Redux −0.79、INCLUDE −0.50、GPQA −0.10、MMLU −0.07）——考虑激活参数 1/3、训练 token 1/3、FLOPs 约 1/9，这是效率-质量联合优化的直接证据；③架构改进 + 激活参数大幅缩减同时显著降低推理成本。

从 Qwen4 视角看（repo 补充）：该架构已被 Qwen4 家族继承——开源的 Qwen4-35B-A3B（2026-12-04，35B/A3.8B 级、256 专家 8 路由 + 1 共享 + 2B MTP 头、原生 1M token、多模态）与闭源旗舰 Qwen4-Max（2.4T/A71B，激活比 Qwen3.8-Max 减 25%）共享本文的四组件设计与训练技术。

## 第 9 章 局限性与延伸阅读

### 9.1 局限性

以下前两条为论文自认的局限，其余为从报告口径读出的边界。

**评估吞吐是最大瓶颈（论文自认）。** 结论部分明确指出：设计空间进一步搜索的最大制约是评估吞吐——需要一个更便宜、且能可靠预测后训练排序的中规模探针。

三轴方法学的每一轴都依赖成规模的评测运行：loss 曲线每步免费获得，下游基准与后训练验证则不能，这直接限制了能探索的候选数量。

**单变量压力测试的近似性（论文自认）。** 压力测试用 28 层 25B-A3B 的中规模模型，把学习率钉在最优值的 2 倍与 4 倍并跳过衰减，来模拟生产运行长时间处于峰值学习率的工况。

这一「放大学习率复现大规模失稳」的策略（Wortsman 等，2023）本质上是近似；判据也只是「至少与 Qwen3.5+AdamW 同稳」的相对标准，而非绝对稳定保证。

生产配置下的直接验证窗口仅有前 276B token，更长的外推仍然依赖压力测试的类比论证。

**多数消融取自中规模（读出）。** 架构消融（Tab.1）基于 Qwen3.5 架构骨架的 28 层 25B-A3B（400B+80B token），即结论是在被替换的旧骨架上取得的。

残差消融（Tab.5）为 25B-A3B、560B token；AttnRes 对照为 28 层；QSA 结构消融在 35B-A3B；GR 分支机制解读仅在 20 层 MoE 上完成。

规模最大的验证是学习率预测（48 层 156B-A7B、419B token）与 batch 预测（20 层 10.8B-A0.89B、4T token），相对生产运行仍是小预算。

全部上述结论向 125B-A6B 生产规模外推时，都带有规模与配方两重近似。

**不含后训练与 agent 评测（读出）。** Tab.11 的 14 个基准全部针对 Base 模型。

后训练质量只以定性观察出现：NoPE 变体 endless generation 率更高、稀疏分支读在后训练后退化——正是这些案例说明了为什么缺后训练轴是缺陷。

代码项中的 SWEBench-Pretrain 以模型生成 diff patch 与金标 patch 的序列相似度评分，不等于真实 issue 解决率。

**QSA 的长上下文绝对分数仍低（读出）。** QSA 相对全注意力在 RULER 512K–1M 从 90.08 升至 93.00，MRCR 512K 从 30.66 升至 40.53、1M 从 20.71 升至 26.44。

但 MRCR 极端多针检索的绝对分数仍然很低——512K 以上的长上下文检索并未被架构解决。

同时「QSA 无损」的结论建立在 8 个短上下文基准与 1e-4 量级的 loss 差之上，覆盖面有限。

**n-gram 嵌入表的部署约束（读出）。** 51B 参数表放主机内存、依赖 prefetch 与 Layer 2 计算重叠，意味着部署侧需要大容量主机内存与相应链路。

固定参数预算下 n-gram 与 MoE 专家角色不可互换（Tab.8），使容量分配成为非平凡决策。

token 归一化、非均匀分配、频率分区等参数效率策略均无一致收益，报告未对这组负结果给出机制解释。

**闭源旗舰未披露细节（读出）。** 本报告只覆盖 Qwen3.8-Flash-Next（125B/A6B）。

2026-11-11 预览的 Qwen4-Max（2.4T 总参数、A71B 激活）闭源且未披露架构与训练细节，报告结论向旗舰规模的迁移只能通过「Qwen4 开源系列继承其架构与训练技术」间接推断。

**评测噪声与单次运行（读出）。** 学习率五组对比（Tab.10）的具体排名被作者自己标注为 observational——组间差距落在评测噪声内，且为单基准单次评测。

batch warmup 弃用的结论仅在 Muon 加稀疏 MoE 的配方下验证，未必外推到其他优化器组合。

### 9.2 延伸阅读

下表按方向整理与本文关系最密切的代表性工作，供延伸阅读：

| 方向 | 代表工作 | 与本文关系 |
| --- | --- | --- |
| 线性注意力 / GDN | Gated DeltaNet（Yang 等，arXiv:2412.06464）；fast-weight 记忆（Schlag 等，2021） | 本文 3/4 层 token mixer 的来源；sigmoid 输出门与 zero-centered RMSNorm 为本文改动 |
| 残差拓宽（经典） | AltUp（Baykal 等，arXiv:2301.13310）；Hyper-Connections（Zhu 等，arXiv:2409.19606） | GR 演进链的宽度与三算子基线；Tab.5 对比档位 |
| 残差拓宽（流形与近期） | mHC（Xie 等，arXiv:2512.24880）；VWN（Seed，arXiv:2511.11238）；xHC（Zhang 等，arXiv:2607.14530） | 同族不同侧重：双随机约束、拆分嵌入、加大 n_r；本文因内存开销未跟进 xHC |
| 注意力残差 | Attention Residual（Kimi Team，arXiv:2603.15031） | Tab.6 对照：Full AttnRes 加 GatedNorm 达 1.758，与 GR 1.762 基本持平 |
| 稀疏注意力 | DSA / DeepSeek-V3.2（Liu 等，arXiv:2512.02556） | QSA 的直接前置；块级压缩索引针对其 token 级 O(n²) 索引开销 |
| 跨层索引复用 | IndexCache / IndexShare（Bai 等，arXiv:2603.12201） | QSA 消融对比基线；混合架构下层间相似度低限制其收益 |
| 嵌入记忆 / 大查找层（LISA 系） | Gemma 3n（Google DeepMind，2025）；L³ 大查找层（Tseng 与 De Sa，2026）；可扩展查找条件记忆（Cheng 等，2026） | n-gram 嵌入层的直接依据；本文加上主机内存卸载与 TPP=300 口径 |
| Muon 及其规模化 | Muon（Jordan 等，2024）；Muon is scalable（Liu 等，arXiv:2502.16982） | 本文主优化器及其可扩展性验证；本文补充参数级适用边界与融合拆分规则 |
| Newton–Schulz 系数 | Polar Express（Amsel 等，arXiv:2505.16932） | per-step 系数来源；本文取 8 步 NS 以换取压力下的稳定 |
| 生产级 Muon 先例 | Kimi K2（Kimi Team，arXiv:2507.20534） | 大规模 Muon+MoE 训练先例；其 qk-clip 是本文「无需显式裁剪」的对照 |
| 分布式矩阵优化器 | Canzona（Wang 等，arXiv:2602.06079） | 本文大规模 Muon 的系统实现：α-均衡静态分区加异步 Micro-Group 管线（作者自研） |
| 评估与稳定性方法学 | 小规模失稳代理（Wortsman 等，arXiv:2309.14322）；Agentless（Xia 等，2024） | 前者支撑压力测试设计（中规模放大 lr 复现生产失稳）；后者是 SWEBench-Pretrain diff patch 评分的灵感来源 |
