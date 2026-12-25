# Loopback Transformer: Towards a Unified View of Residual Looped Transformers 深度精读

> **论文**：Loopback Transformer: Towards a Unified View of Residual Looped Transformers
> **作者**：Xuan Ouyang\*、Zefan Cai\*、Chenlong Zhang、Cheng Luo、Ke Wan、Junjie Hu†（\*共同一作，†通讯作者）；University of Wisconsin–Madison / UC Santa Barbara / Caltech / Microsoft
> **arXiv ID**：2611.07226（v1）
> **发表时间**：2026-11-04
> **许可协议**：代码与 Triton kernel 开源（github.com/yancyou/Loopback）
> **代码仓库**：https://github.com/yancyou/Loopback；项目页 yancyou.github.io/Loopback_page

## 第 1 章 概述

### 1.1 一句话定位

Loopback Transformer 把残差连接视为**沿深度的记忆**：用 write–transport–read 三算子统一描述普通加法、Attention Residuals、Hyper-Connections 与线性注意力/循环记忆，指出既有设计把「输入强度 / 总更新权重 / 跨更新分配」三个可独立控制的量捆绑在一起；Loopback 逐 block 存**更新**而非完整输出、原始输入走系数 1 的独立通路、几何衰减定总权重与 recency 先验、softmax 注意力按内容重分配——在 ClimbMix 上以标准 Transformer **40–75% 的 Transformer 参数**（191M–3B 五尺度、匹配训练 token 与执行深度）取得更低验证损失和更高 13 任务均值。

### 论文图表总览

| 编号 | 内容 | 章节 |
|------|------|------|
| **Figure 2** | 同一组共享块、三条残差通路（加法 / 记忆聚合 / 多流） | 第 3 章 |
| **Figure 3** | Loopback 三控制量拆分：输入独立、衰减定先验、注意力重分配 | 第 4 章 |
| **Figure 1** | 191M–3B 五尺度 loss / 参数效率 / 13 任务对照 | 第 5 章 |
| **Figure 6** | 不重训增加访问次数的鲁棒性 | 第 6 章 |
| **Figure 7** | 固定参数下 16–64 层深度扫描 | 第 6 章 |
| **Table 1** | 残差与注意力记忆的 write/transport/read 对照（18 行） | 第 3 章 |
| **Table 2** | 九种残差设计 × 三尺度主对照 | 第 5 章 |
| **Table 9** | 1.4B / 3B 全部 13 任务逐项 | 第 5 章 |
| **Table 3** | 数学与代码参考解损失 + 词题准确率 | 第 5 章 |
| **Table 4** | 衰减 / 注意力 / 初始化消融 | 第 6 章 |
| **Table 11** | 11 种循环记忆读法 × update/state 接口 | 第 6 章 |
| **Table 15/16** | 计算与效率、持久推理内存 | 第 6 章 |

### 1.2 核心贡献

1. **统一框架**：把线性注意力与循环记忆的更新规则从 token 轴搬到深度轴，用「每个 block 写什么、其贡献如何被传输与读取」刻画残差设计（式 6–12），Table 1 一张表对齐 18 种设计（含 RWKV-7/Mesa/LaCT 读法行）的传输/写/读三算子。
2. **三控制量拆分**：证明存储完整输出会让读权重连带重加权其输入携带的历史（非负归一化读对连续更新施加非递增系数，§A.1）；存储更新 + 输入独立通路 + 「衰减定总量、注意力定分配」才把 a、B、π 解耦。
3. **Loopback 架构**：几何衰减保证固定堆栈下总更新权重随访问数有界（≤Kλ/(1−λ)），注意力以衰减权重为先验按内容重分配且不改变总和；无 Q/K/V 投影，零初始化 query 即退化为纯衰减轨迹、λ=1 再退化为普通加法。
4. **系统性实证**：五个尺度（191M/374M/778M/1.4B/3B）上匹配 token 与执行深度对照 Standard；三尺度九种残差规则、两尺度（374M/778M）16–64 层深度扫描、两尺度 11 种记忆读法、三种初始化方案。1.4B 以 68%、3B 以 75% 参数胜标准 Transformer（11/13 任务），额外访问不重训下退化远小于 Plain Loop。

### 1.3 关键结果速览

- **参数效率**（Tab. 2/9）：191M 存储 Standard 40.0% Transformer 参数、loss 2.6234→**2.6187**；374M（32 层）56.3%、−0.039；778M 56.3%、−0.024；1.4B 68.0%、2.1283→**2.1073**；3B 75.0%、2.0005→**1.9849**。
- **下游**：3B 13 任务均值 48.56→**49.45%**（11/13 领先，MMLU 26.26→28.86、BoolQ 62.23→64.95）；WikiText PPL 17.28→16.74。
- **数学与代码**（Tab. 3）：3B 四集参考解损失均值 1.110→1.073（−0.037 nats）；词题 5-shot 准确率 2.6→**6.4%**。
- **鲁棒性**（Fig. 6）：8 次访问 191M loss 仅升 0.060（Plain Loop 升 0.454）；3B 一次额外迭代 13 任务均值 49.45→50.17%。
- **代价**：额外前向 FLOPs 仅 0.04–0.08%；3B 训练吞吐 −6%（24.7k→23.3k tok/s/GPU）；持久内存 3B 8 序列 14.43→13.16 GiB，但 374M 实测 prefill 峰值 2.1→3.0 GiB（深度历史只存在于前向内）。

## 第 2 章 研究背景与相关工作

Loopback Transformer 站在两条技术脉络的交汇处：循环 Transformer 的参数共享与潜推理，以及把残差连接视为深度记忆的设计谱系。
本章先分别梳理这两条脉络，再把现有残差设计归入四族、用统一的三控制量框架审视其隐式约束，
最后说明与同期工业架构的呼应及本文贡献。

### 2.1 参数共享与循环 Transformer

用共享块沿深度反复应用来节省参数，其源头是两类权重绑定工作。
Universal Transformer（Dehghani et al., 2018, arXiv:1807.03819）在自适应计算时间的框架下跨深度复用同一组块参数；
ALBERT（Lan et al., 2019, arXiv:1909.11942）以跨层参数共享大幅削减语言表示模型的参数量。
这类共享把「计算深度」与「不同块的数量」解耦——执行深度可以远大于存储的块数。

共享结构随后成为潜推理与测试时扩展的载体。
Saunshi et al.（2025, ICLR）指出循环 Transformer 的中间隐状态可充当「潜思想」（latent thoughts），使推理能力随执行深度增长；
Huginn（Geiping et al., 2026, NeurIPS）把循环深度做成可扩展的测试时算力，
其 prefix–middle–coda 布局用 P 个前缀块、K 个共享中段块循环 R 次、C 个尾码块：
存 P+K+C 个块、执行 P+RK+C 次应用。
本文沿用该拓扑，并采用 Hyperloop（Zeitoun et al., 2026, arXiv:2604.21254）的 [P L K L(×R) C L] 记号，每个块应用计为一层执行深度。

然而参数共享只固定了「哪个变换被复用」：
每次访问把同一变换作用到不同的隐状态上，产生不同的块更新，而共享本身并不决定这些更新「如何被存储、携带与使用」。
这是循环模型留下的开放问题，也是本文的切入点。

论文的一组对照实验说明了这个问题的分量。
在同为 56.64M Transformer 参数的设置下，
存储 8 个互不共享块的 Standard 取得 2.7376 nats 验证损失，
而同样存储 8 个块、但共享执行 20 次应用的 Plain Loop 取得 2.6802 nats——
共享多次应用明显优于同参数不共享。
换言之，瓶颈不在「是否共享」，而在「重复计算的产物如何被复用」。

### 2.2 残差连接作为深度记忆

残差流本身就是一种深度上的记忆：每层把新计算写入被携带到后续层的残差流。
普通加法残差（He et al., 2016）以固定系数 1 累积每个块更新：h_{s+1}=h_s+δ_s=h_0+Σδ_i。
输入系数恒为 1，每个更新的系数也恒为 1，
于是总更新权重 B 随块应用数 s 线性增长，无界且不受控。

这种无衰减累积在共享深度下有直接后果。
Pre-Norm Transformer 跨深度、循环 Transformer 跨迭代都观察到高表示相似性（Zhu et al., 2025a; Zeitoun et al., 2026）：
相邻块更新往往含有共同分量，普通加法在每次迭代都强化这一分量。
Loopback 的消融印证了累积失控的代价：
去掉衰减（λ=1）使 191M 损失增加 0.0434 nats、374M 增加 0.0337 nats，是各消融分量中影响最大的一项。

depth-memory 视角由 AttnRes（Kimi Team, 2026, arXiv:2603.15031）明确提出：
残差设计与线性注意力、循环记忆可以用同一套记忆操作来描述。
线性注意力把 token 历史概括为对循环记忆的写入与读出（Katharopoulos et al., 2020）；
RetNet 用固定衰减控制记忆保持（Sun et al., 2023）；
GLA 与 Mamba-2 把门控做成输入依赖（Yang et al., 2023; Dao & Gu, 2024）；
DeltaNet 一系用 delta 规则修正记忆对值的预测（Yang et al., 2024; Yang et al., 2025; Kimi Team, 2025, arXiv:2510.26692）；
RWKV-7（Peng et al., 2025, arXiv:2503.14456）以移除方向实现动态状态演化；
Mesa（Von Oswald et al., 2023）把层间传递解读为 mesa-优化。

本文把这条线推进为 write–transport–read 统一接口。
对每个 token，记忆 M_{s+1}=M_s W_s+v_s b_sᵀ、读出 h_{s+1}=M_{s+1} r_s：
W_s 传输既有表示，b_s 决定写入值 v_s 在各记忆分量中的权重，r_s 读出更新后的记忆。
沿深度展开后，每个写入值经过后续传输与读出，得到其在最终表示中的系数 c_{s,i}=b_iᵀA_{i+1}…A_s r_s
（沿实际非线性轨迹的值分解，非 Jacobian）。
用这一接口，普通加法、显式历史（AttnRes/MHAR）、多流混合（HC/mHC/Hyperloop/iHC）
与十一种循环核（Linear/RetNet/GLA/Mamba-2/HGRN-2/DeltaNet/Gated DeltaNet/KDA/RWKV-7/Mesa/LaCT）
可以在同一张表上逐项对照写入、传输与读操作（论文 Tab.1）。

该视角还揭示了一个关键区分：
存完整块输出会把输入一并写回记忆（有效传输 A_s=W_s+(1−χ)p_s b_sᵀ），读系数因此间接作用于历史；
存块更新（δ_s=f_k(x_s)−x_s）则让每个读系数直接对应单个更新。

### 2.3 残差设计家族脉络：四族与三控制量

统一接口展开后，任意残差设计的读出都可写成 h=a h_0+B Σπ_i δ_i 的形式：
a 是输入强度，B 是总更新权重，π_i 是更新间的分配（Σπ_i=1）。
据此可把现有设计归入四族，并看清各族在三控制量上的隐式约束。

**加法与缩放族。**
He et al.（2016）的普通加法固定 a=1、每个更新系数为 1，分配退化为均匀 π_i=1/(s+1)，B=s+1 随深度无界增长。
Highway（Srivastava et al., 2015）与 DenseNet（Huang et al., 2018, arXiv:1608.06993）以门控或密集拼接放宽了「只能加」的限制；
ReZero（Bachlechner et al., 2021）用零初始化的可学习标度缩放残差分支；
DeepNet（Wang et al., 2024）靠残差缩放支撑千层训练；
透明注意力（Bapna et al., 2018）混合不同深度的表示。
这一族调整的是写入强度，但输入强度与分配仍被结构固定。

**多流混合族。**
Hyper-Connections（Zhu et al., 2025a, arXiv:2409.19606）为每个 token 维护 n 条并行残差流：
用学习矩阵 W_s 全混合流间传输、b_s 分发块更新、p_s 混合出块输入；
mHC（Xie et al., 2025, arXiv:2512.24880）以 Sinkhorn 归一化把传输约束在双随机流形附近；
Hyperloop（Zeitoun et al., 2026）把传输限制为对角 Diag(g_s)；
iHC 则固定恒等传输、只学非负的写与读门。
多流族的输入经 M_0=h_0 1ᵀ 进入记忆，输入强度与总更新权重由同一组读/写权重耦合决定，无法独立控制；
约束则藏在传输结构（自由/Sinkhorn/对角/恒等）中。

**注意力聚合族。**
AttnRes（Kimi Team, 2026）对输入与更新做联合 softmax 读，强制 a+B=1：
提升更新的总权重必然压低输入权重，二者在归一化下竞争。
MHAR（Luo et al., 2026b, arXiv:2607.27230）把读多头化；
Delta Attention Residuals（Luo et al., 2026a, arXiv:2605.18855）以 delta 规则修正残差聚合。
此外，对加法累积态做非负归一化读会给先后更新强加单调不增的系数序（论文 §A.1），
按内容重加权可打破该序，而存独立更新则完全解除这一累计和限制。

**循环状态读法族。**
把深度上的记忆当作固定尺寸循环状态来更新：
RWKV-7（Peng et al., 2025）在对角传输上减去秩一移除项；
Mesa（Von Oswald et al., 2023）以回归增益 ℓ_s 写入并维护额外的逆协方差状态；
LaCT（Zhang et al., 2026, ICLR）在测试时沿深度做梯度式更新。
该族以压缩状态替代显式历史，输入强度与总更新权重由衰减、门控等参数隐式控制，且写入不需重读历史。

本文的定位是把三个控制量显式拆开：
存储 block update 而非完整输出，使读系数直接作用于单个更新；
原始输入走系数 1 的独立通路，使 a 与 B 解耦（更新全零时返回 h_0，保持恒等捷径）；
几何衰减在迭代边界乘以固定保持率 λ，把总更新权重压在 Kλ/(1−λ) 以内并与访问数无关，同时给出 recency 先验；
softmax 注意力在该先验之上按更新内容重分配权重并保持总和 B 不变。

### 2.4 与同期工业架构的呼应

到 2026 年，「残差如何复用共享计算」已从学术探索进入工业架构的前线。
GLM-5.4 采用 Loop Transformer 设计，以 28 层共享块循环 2 轮；
Qwen3.8-Next 引入 Gated Residual，做残差拓宽与门控读；
Kimi 的 AttnRes 把残差源的选择交给注意力，也是本文九设计对比中最强的注意力族基线
（191M 落后 Loopback 0.022 nats，374M/24 层落后 0.009 nats）。
三家同期工作从不同角度触碰同一个问题——
共享或复用的计算在残差通路上应当如何被加权与读取——
而本文为这类设计提供了统一的分析框架与控制量拆分。

### 2.5 本文贡献

本文的三条贡献如下。

其一，框架层面：把线性注意力与循环模型的记忆更新规则从 token 序列适配到网络深度，
建立 write–transport–read 统一接口，描述每个块写什么、其贡献如何被传输与读取，
并说明存储完整输出与存储更新在有效传输上的差异。

其二，设计层面：在该框架内提出 Loopback Transformer——
新的隐状态由原始循环输入与块更新的加权和构成；
几何衰减使总更新权重随访问数增长保持有界，注意力按内容调整各更新权重且不改变总和。
共享块本身与 token 轴注意力保持不变，只替换残差聚合。

其三，实验层面：在 ClimbMix 上以 191M、374M、778M、1.4B、3B 五个尺度、
匹配训练 token 与执行深度的对照中，
Loopback 以 Standard 40–75% 的 Transformer 参数（不含嵌入与词表头）取得更低验证损失，
并在 1.4B 与 3B 上取得更高的 13 任务零样本均值；
在 191M、374M、778M 三尺度的九设计对比中验证损失最低、任务均值最高。

## 第 3 章 统一框架：残差连接作为深度记忆

### 3.1 Looped Transformer 的记号

Looped Transformer 把同一组块沿深度反复施加。论文采用 Huginn 的 prefix–middle–coda 布局：P 个前缀块、K 个共享中间块重复 R 轮、C 个后缀块，记作 $[P\,\mathrm{L}\,K\,\mathrm{L}(\times R)\,C\,\mathrm{L}]$，后缀 L 表示「层」——每次块应用都算一层执行深度。模型存储 $P+K+C$ 个不同块、执行 $P+RK+C$ 次块应用。设 $h_0$ 为进入共享栈的前缀输出，轮次 $r\in\{0,\dots,R-1\}$、块位 $k\in\{0,\dots,K-1\}$，全局应用索引 $s=rK+k$，第 $s$ 次应用执行块 $f_k$（$k=s\bmod K$）。

区分两个量：应用 $s$ 前的聚合隐表示 $h_s$、送入块的实际输入 $x_s$（单流模型 $x_s=h_s$；多流模型由若干并行隐状态混合而成）。**完整块输出**是 $f_k(x_s)$，**块更新**是二者之差：

$$
\delta_s = f_k(x_s) - x_s.
\tag{1}
$$

$\delta_s\in\mathbb{R}^d$ 度量块本身产生的变化、先于残差聚合。

### 3.2 三种既有残差聚合

**普通加法**取 $x_s=h_s$、以固定系数 1 累加每次更新：

$$
h_{s+1} = h_s + \delta_s = h_0 + \sum_{i=0}^{s}\delta_i.
\tag{2}
$$

**Attention Residuals（AttnRes）**对输入与已存计算学习内容依赖权重。应用 $s$ 前读源 $y_0=h_0$、$y_{i+1}=\delta_i$（$0\le i<s$）：

$$
h_s = \sum_{i=0}^{s}\pi_{s,i}\,y_i,\qquad \pi_{s,i} = \mathrm{softmax}_i\!\left(q_s^{\top}\,\mathrm{RMSNorm}(y_i)\right).
\tag{3}
$$

学习到的 query $q_s\in\mathbb{R}^d$ 给归一化后的源打分，读出时合并原始值。

**Hyper-Connections（HC）**每 token 携带 $n$ 条并行 $d$ 维隐状态。应用 $s$ 前并列存于 $H_s\in\mathbb{R}^{d\times n}$，块级把状态合成输入、再把更新分发回各流：

$$
x_s = H_s\,p_s,\qquad H_{s+1} = H_s\,W_s + \delta_s\,b_s^{\top}.
\tag{4}
$$

$p_s\in\mathbb{R}^n$ 合成块输入、$W_s\in\mathbb{R}^{n\times n}$ 混合既有状态、$b_s\in\mathbb{R}^n$ 控制各流接收多少更新；均为学习量，可依赖 $H_s$。

### 3.3 线性注意力与循环记忆

线性注意力用循环记忆概括 token 历史。标量衰减版非归一化递推：

$$
S_t = \gamma_t\,S_{t-1} + v_t\,k_t^{\top},\qquad o_t = S_t\,q_t.
\tag{5}
$$

$t$ 索引 token，$v_t\in\mathbb{R}^d$ 为值，$k_t,q_t\in\mathbb{R}^m$ 为键与查询。$S_t\in\mathbb{R}^{d\times m}$ 存累积写入；$\gamma_t$ 缩放旧记忆、$v_tk_t^{\top}$ 写入当前值、$q_t$ 读出非归一化输出。特征映射吸收进 k/q 后，加性线性注意力取 $\gamma_t=1$ 并用正归一化因子 $z_t^{\top}q_t$（$z_t=\sum_{i<t}k_i$）除读出。相关循环模型改的是**传输**：RetNet 固定衰减、GLA 与 Mamba-2 输入依赖。沿深度轴，每个 token 位置可维护「之前各块计算」的记忆——块运行后其结果更新记忆，记忆读出参与形成下一块输入；块内注意力仍沿 token 轴。

### 3.4 通用记忆接口

为追踪块结果如何贡献后续计算，用统一的写–传输–读描述残差聚合。每 token 令 $M_s\in\mathbb{R}^{d\times m_s}$ 保存应用 $s$ 前保留的表示（$m_s$ 为记忆所用 $d$ 维向量数）。块输入 $x_s=M_s p_s$（$p_s\in\mathbb{R}^{m_s}$），其结果提供写入值 $v_s\in\mathbb{R}^d$（完整输出或块更新）：

$$
M_{s+1} = M_s\,W_s + v_s\,b_s^{\top},\qquad h_{s+1} = M_{s+1}\,r_s.
\tag{6}
$$

传输矩阵 $W_s\in\mathbb{R}^{m_s\times m_{s+1}}$ 缩放或混合既有表示；写项 $v_sb_s^{\top}$ 把当前值加入记忆、$b_s\in\mathbb{R}^{m_{s+1}}$ 指定其在各记忆分量的权重；读用 $r_s\in\mathbb{R}^{m_{s+1}}$ 合成更新后的表示得 $h_{s+1}$。$p_s$ 在块运行前形成输入、$r_s$ 在记忆更新后读——这些权重可依赖内容。单流模型把 $h_{s+1}$ 传给下一块；多流模型用 $p_{s+1}$ 从 $M_{s+1}$ 形成下一输入。

记忆可分开存过去值、也可压进定宽状态：显式历史库随新值增长，循环记忆更新定长状态。沿深度，每次应用提供值 $v_i$，$S_i$ 为应用 $i$ 后的累积写入（$S_{-1}=0$），$q_s$ 为应用 $s$ 后读取用的 query。特征映射吸收后，非归一化递推及其展开为

$$
S_i = S_{i-1}\,W_i + v_i\,b_i^{\top},\qquad S_{-1}=0,
\tag{7a}
$$

$$
o_s = S_s\,q_s = \sum_{i=0}^{s}\left(b_i^{\top}W_{i+1}\cdots W_s\,q_s\right)v_i.
\tag{7b}
$$

第二行由第一行反复代入得到：每个值由 $b_i$ 写入、经后续 $W_j$ 传输、由 $q_s$ 读出，空积为单位阵。当 $v_i=\delta_i$ 时这些系数直接给各块更新加权。**完整块输出还含其输入，其系数会连带影响更早的计算**。

![Figure 2: Same shared blocks, three residual pathways](Figures/2026-11-16-loopback-transformer-fig1.png)

*图1：论文 Figure 2——同一组共享块、三条残差通路。重复颜色为共享块发出块更新：(a) 普通加法；(b) $\mathcal{R}_s$ 用显式历史或定长循环记忆聚合输入与已算更新；(c) 多流：输入读、传输、写、最终读出。*

### 3.5 输出 vs 更新：为什么存储单位决定控制力

完整块输出 $f_k(x_s)=x_s+\delta_s$ 同时包含当前更新与输入携带的早期计算，对其施加读权重会同时作用于两者；分开存 $\delta_s$ 则让读直接给该更新分配系数。

两个连续输出在普通加法下：$h_1=h_0+\delta_0$、$h_2=h_0+\delta_0+\delta_1$。设对 $h_1$ 的读权重为 $\rho\in[0,1]$、余量给 $h_2$：

$$
\rho\,h_1 + (1-\rho)\,h_2 = h_0 + \delta_0 + (1-\rho)\,\delta_1.
$$

$\delta_0$ 出现在两个存储输出中、系数恒为 1；$\delta_1$ 只在 $h_2$ 中、系数为 $1-\rho$。更一般地，**对普通加法状态的非负归一化读给连续更新分配非递增系数**（§A.1）；重加权后的轨迹不保序。分开读更新即解除累加和限制。

用二值指示 $\chi$ 显式表达：$\chi=0$ 选完整输出、$\chi=1$ 选块更新，式 (1) 给出

$$
v_s^{(\chi)} = f_k(x_s) - \chi\,x_s = \delta_s + (1-\chi)\,x_s,\qquad \chi\in\{0,1\}.
\tag{8}
$$

代入 $x_s=M_sp_s$ 到式 (6)：

$$
M_{s+1} = M_s\underbrace{\left[W_s + (1-\chi)\,p_s\,b_s^{\top}\right]}_{A_s} + \delta_s\,b_s^{\top}.
\tag{9}
$$

$A_s$ 是以块更新表达递推时的**有效传输**。存完整输出时附加项把输入带回记忆（$M_sp_sb_s^{\top}=x_sb_s^{\top}$）；存更新时该项消失、$A_s=W_s$。对 $W_s$ 的约束因此不必对 $A_s$ 成立。块更新 $\delta_s$ 仍依赖输入；无约束传输算子可吸收附加项——这一区分关乎参数化与控制，不是一般表达力优势。

### 3.6 输入权重与更新权重

展开式 (9) 把原始输入与全部后续更新分离。取 $M_0=h_0a_0^{\top}$（$a_0\in\mathbb{R}^{m_0}$ 指定输入在记忆中的放置，如全 1 复制进每条流），读出为

$$
h_{s+1} = a_{s+1}\,h_0 + \sum_{i=0}^{s}c_{s,i}\,\delta_i,
\tag{10}
$$

$$
c_{s,i} = b_i^{\top}A_{i+1}\cdots A_s\,r_s,\qquad a_{s+1} = a_0^{\top}A_0\cdots A_s\,r_s.
\tag{11}
$$

每个 $c_{s,i}$ 合并写入、后续传输与最终读；$a_{s+1}$ 含存储值内部携带的输入。全部沿实际非线性轨迹求值——这是值分解，不是线性模型或 Jacobian；按头应用，值投影需算子值系数（§A）。

非负系数可拆出总量与分布。省略目的索引、令 $B=\sum_i c_i>0$：

$$
h = a\,h_0 + B\sum_i\pi_i\,\delta_i,\qquad \pi_i = c_i/B,\qquad \sum_i\pi_i=1.
\tag{12}
$$

$a$ 为输入系数、$B$ 为总更新权重、$\pi_i$ 为分给更新 $i$ 的比例。$B$ 是系数之和、不是表示范数。**普通加法固定 $a=1$ 且每个更新系数为 1，所以 $B=s+1$ 随块应用数增长；输入与更新的联合 softmax 则强制 $a+B=1$——增加更新总权重必然削减输入权重。** 三个量里有两个被捆绑，这正是本文要解开的结。

### 3.7 Table 1：一张表看清 18 种设计

| 方法 | 传输 $W_s$ | 写 $b_s$ | 读 $r_s$ |
|:---|:---:|:---:|:---:|
| **普通加法**（Standard、Plain Loop） | $1$ | $1$ | $1$ |
| *显式历史注意力（$M_0=h_0$，新值存入 $e_{\mathrm{new}}$ 位置）* | | | |
| AttnRes（Kimi Team, 2026） | $[I,0]$ | $e_{\mathrm{new}}$ | $\pi_{s+1}$ |
| MHAR（Luo et al., 2026b） | $[I,0]$ | $e_{\mathrm{new}}$ | headwise $\pi_{s+1}^{(h)}$ |
| *线性注意力族与循环模型（$M_0=0$，k/q 含各自特征映射）* | | | |
| Linear（归一化） | $I$ | $k_s$ | $q_s/(z_{s+1}^{\top}q_s)$ |
| RetNet | $\gamma I$ | $k_s$ | $q_s$ |
| GLA | $\mathrm{Diag}(g_s)$ | $k_s$ | $q_s$ |
| Mamba-2 | $\gamma_s I$ | $\tau_s k_s$ | $q_s$ |
| HGRN-2 | $\mathrm{Diag}(g_s)$ | $1-g_s$ | $q_s$ |
| DeltaNet | $I-\eta_s k_sk_s^{\top}$ | $\eta_s k_s$ | $q_s$ |
| Gated DeltaNet | $\gamma_s(I-\eta_s k_sk_s^{\top})$ | $\eta_s k_s$ | $q_s$ |
| KDA（Kimi, 2025） | $\mathrm{Diag}(g_s)(I-\eta_s k_sk_s^{\top})$ | $\eta_s k_s$ | $q_s$ |

补充口径：mHC 对学习矩阵 $U_s$ 做 Sinkhorn 归一化约束传输；Hyperloop 传输为对角；iHC 恒等传输。循环侧 $\gamma_s$ 缩放整个旧状态、$\mathrm{Diag}(g_s)$ 分量级缩放；Mamba-2 以 $\gamma_s=\exp(-\alpha\tau_s)$ 耦合标量衰减与写尺度；delta 规则族用 $\eta_s$ 控制「记忆对新值预测的校正」，这与块更新 $\delta_s$ 是不同对象；RWKV-7 用移除方向 $\kappa_s$ 配逐元素强度；Mesa 额外追踪逆协方差；LaCT 式读法从存前缀更新。表描述的是记忆操作、不是完整发表架构（特征构造、输出门、归一化、前馈通路、外残差混合未列）。

## 第 4 章 Loopback Transformer 设计

### 4.1 设计目标：三个独立控制量

分开存储块更新后，每个读权重直接作用于一个更新。Loopback 以此从原始循环输入 $h_0$ 与过去更新的加权和构成每个新隐状态：**几何衰减**在循环轮次增加时限制总权重，**注意力**用更新内容调整相对权重。输入以系数 1 留在分配之外、保住通常的残差恒等通路——若全部更新为零，共享栈返回 $h_0$。只有残差聚合改变，共享块不变。

![Figure 3: Loopback separates input, decay, and allocation](Figures/2026-11-16-loopback-transformer-fig2.png)

*图2：论文 Figure 3(a)——共享块与每次应用后的学习读。块更新被追加进历史，读按内容重分配衰减先验给出的总权重。*

### 4.2 几何衰减：先验与总权重

Pre-Norm Transformer 跨深度、Looped Transformer 跨迭代都观察到高表示相似性。若连续更新共享共同分量，普通加法每轮都强化它；衰减通过缩小早期更新的权重限制累积。**仅衰减参考**：每轮内累加更新、轮末施加固定保留率 $0<\lambda\le1$。每个新更新以系数 1 进入；轮边界处所有更新系数乘 $\lambda$、输入系数保持 1。$K=2$ 时按应用顺序的系数演化：

$$
[1]\;\longrightarrow\;[\lambda,\lambda]\;\longrightarrow\;[\lambda,\lambda,1]\;\longrightarrow\;[\lambda^2,\lambda^2,\lambda,\lambda].
$$

两轮后第一轮更新跨过两个边界、第二轮只跨一个，反复缩放即得几何权重。该参考下一轮映射为

$$
h \leftarrow h_0 + \lambda\,(F(h)-h_0),\qquad F=f_{K-1}\circ\cdots\circ f_0,\qquad 0<\lambda\le1.
\tag{13}
$$

衰减跟在每轮之后、含 coda 前最后一轮。参考定义了 Loopback 的先验与初始化轨迹，学习读随后重加权；无单独参考前向。

它是式 (7a) 循环记忆的标量实例。写 $h_s=h_0+u_s$、$u_0=0$，累积更新与更新 $i$ 的先验系数满足

$$
u_{s+1} = \gamma_s\,u_s + \alpha_s\,\delta_s,\qquad c^0_{s,i} = \alpha_i\prod_{j=i+1}^{s}\gamma_j.
\tag{14}
$$

$\alpha_s$ 缩放新写入、$\gamma_s$ 保留旧累积；$(s+1)\bmod K=0$ 时均为 $\lambda$、否则为 1。从写 $i$ 到读 $s$ 计数边界：

$$
c^0_{s,i} = \lambda^{\lfloor(s+1)/K\rfloor-\lfloor i/K\rfloor},\qquad B_s = \sum_{i=0}^{s}c^0_{s,i}.
\tag{15}
$$

上标 0 标先验，$B_s$ 为读 $s$ 处的先验总权重。$\lambda<1$ 时先验偏向后面的轮次；$R$ 轮完整后 $B_{KR-1}=K\sum_{j=1}^{R}\lambda^j$——无衰减等于 $KR$，固定 $0<\lambda<1$ 时以 $K\lambda/(1-\lambda)$ 为上界。**固定保留率让累积随轮数增长时有界**。

### 4.3 Softmax 注意力：重分配而不改总量

几何先验按轮次分配权重，但早期更新可能仍对形成下一隐状态有用、同一轮的更新也可能角色不同。注意力用每个 token 的更新内容调整权重、同时保持衰减设定的总量。Loopback 单流，$x_s=h_s$；应用 $s$ 后追加 $\delta_s=f_k(h_s)-h_s$（$k=s\bmod K$）到历史。读时学习向量 $q_s\in\mathbb{R}^d$ 给归一化更新 $k_i$（$0\le i\le s$）打分，$\varepsilon>0$ 保数值稳定：

$$
k_i = \frac{\delta_i}{\sqrt{d^{-1}\|\delta_i\|^2+\varepsilon}},\qquad z_{s,i} = q_s^{\top}k_i/\sqrt{d},
\tag{16a}
$$

$$
c_{s,i} = B_s\,\mathrm{softmax}_i(z_{s,i}+\log c^0_{s,i}) = B_s\,\frac{c^0_{s,i}\,e^{z_{s,i}}}{\sum_{j=0}^{s}c^0_{s,j}\,e^{z_{s,j}}},\qquad h_{s+1} = h_0 + \sum_{i=0}^{s}c_{s,i}\,\delta_i.
\tag{16b}
$$

每个基线权重 $c^0_{s,i}$ 乘以内容因子 $e^{z_{s,i}}$、归一化恢复总量 $B_s$——注意力可偏爱更旧的更新而不改 $\sum_ic_{s,i}=B_s$。总量随深度变化、但在每次读处不被注意力改动。query 按应用 $s$ 专属、跨 token 共享；内容只经 key 进入；**没有 query/key/value 投影**。语言模型损失训练 query 重分配权重（§C.2）。读出替换当前更新混合、保留输入系数 1，喂给下一块或 coda；加权不修改已存更新。query 零初始化给出 $c_{s,i}=c^0_{s,i}$、恢复纯衰减轨迹；零 query 且 $\lambda=1$ 进一步恢复普通加法。首次读只有一个更新、无需学习 query。

![Figure 3: Decay prior and attention allocation](Figures/2026-11-16-loopback-transformer-fig3.png)

*图3：论文 Figure 3(b)(c)——轮末衰减设定先验与总权重 (b)；注意力在更新间重分配该总量、输入系数保持为 1 (c)。*

Loopback 就是把线性注意力/循环记忆的 write–transport–read 沿深度应用：块提供值、保留率定义先验权重、注意力读取它们形成后续块输入。显式历史允许单个更新被重加权。历史库需 $O(KRd)$ 存储，每 token 总读工作量除块计算外为 $O((KR)^2d)$。

## 第 5 章 实验 I：参数效率与下游评测

### 5.1 评测设置

全部在 ClimbMix 上预训练，主对照在每个尺度内匹配训练 token 与执行深度。尺度名与 20-TPP（token per Standard 总参）预算按 Standard 总参计；Transformer 参数排除嵌入与词表头。九种规则：Standard（独立块）、Plain Loop（共享块 + 普通加法）、HC（全流混合）、mHC（Sinkhorn 归一化传输）、Hyperloop（对角传输）、iHC（恒等传输 + 学习读写门）、AttnRes/MHAR（作者对注意力残差与多头注意力残差的循环级改编）、Loopback。适配器只作用于循环内部；循环臂共享拓扑与学习率。

| 尺度 | 宽度/块/头/SwiGLU | Loopback 拓扑 | seq/步 | 步数 | token | LR（Standard/循环） |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| 191M | 768 / 20 / 12 / 2,048 | [2L→4L(×4)→2L] | 128 | 7,280 | 3.82B | 1 / 3 (×10⁻³) |
| 374M | 1,024 / 24 / 16 / 2,816 | [2L→10L(×2)→2L] | 256 | 7,120 | 7.47B | 2 / 2 |
| 778M | 1,536 / 24 / 24 / 4,096 | [2L→8L(×2)→6L] | 512 | 7,440 | 15.60B | 1 / 1.5 |
| 1.4B | 2,048 / 25 / 32 / 5,632 | [3L→8L(×2)→6L] | 960 | 7,200 | 28.31B | 1 / 1.5 |
| 3B | 3,072 / 24 / 48 / 8,192 | [6L→6L(×2)→6L] | 1,920 | 7,600 | 59.77B | 1 / 1 |

训练配方：AdamW（0.9, 0.95）、ε 10⁻¹⁵、无 weight decay、全局范数裁剪 1.0、线性 warmup 128 步、末 1/10 平方根衰减；BF16 计算 + FP32 梯度归约、FSDP、无激活检查点或编译。架构：全序列因果注意力（无 GQA、无 QK 归一化、无 logit softcap、残差输出投影非零初始化）、Pre-RMSNorm（ε 10⁻⁶）、RoPE θ 10⁶、上下文 4,096、词表 32K Llama token、嵌入与输出头不共享。验证集为不相交的 ClimbMix shard 3583 前 1,024 条序列（BF16、末 checkpoint、nats）。下游用 lm-eval-harness 0.4.12 零样本、全量评测集、1,000 次 bootstrap，每个 prompt 以 BOS 开头（与训练一致）；HellaSwag/OpenBookQA/ARC 用长度归一化准确率；MMLU 57 科目计 1 个任务；WikiText 词级 PPL 单列。

### 5.2 九规则 × 三尺度（Tab. 2）

![Figure 1: Loopback versus the standard Transformer](Figures/2026-11-16-loopback-transformer-fig4.png)

*图4：论文 Figure 1(a)——191M–3B 五尺度验证损失对 Standard 估计训练 FLOPs；每对匹配 token 预算与执行深度（20 TPP）。*

191M/20 层、374M/32 层、778M/48 层三设定下，Loopback 分别存储 Standard 的 **40.0%、56.3%、56.3%** Transformer 参数并取得三处最低验证损失——比 Standard 低 **0.005、0.039、0.024 nats**。mHC 三处都是最接近的循环基线，落后 Loopback 0.006/0.011/0.005 nats。374M/24 层（Tab. 12）Loopback 存 58.3%、同样九规则最低。AttnRes 在 191M 落后 0.022、374M/24 层落后 0.009 nats。

191M 全表（Transformer 参数量 / ClimbMix loss / 13 任务均值）：

| | Standard | Plain Loop | mHC | HC | iHC | Hyperloop | MHAR | AttnRes | **Loopback** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 参数 (M) | 141.59 | 56.64 | 56.93 | 56.65 | 57.04 | 56.79 | 56.64 | 56.66 | 56.65 |
| loss ↓ | 2.6234 | 2.6802 | 2.6250 | 2.6449 | 2.6564 | 2.6489 | 2.6564 | 2.6404 | **2.6187** |
| 13 任务均值 (%) ↑ | 38.28 | 36.64 | 38.30 | 38.15 | 38.40 | 38.31 | 38.30 | 38.19 | **38.64** |
| WikiText PPL ↓ | 46.30 | 50.30 | 45.86 | 47.52 | 48.72 | 47.87 | 48.30 | 47.01 | **45.74** |

三设定中 Loopback 均获最高 13 任务均值与最低 WikiText PPL，单任务互有胜负（如 191M PIQA 65.78 仅次于 mHC 65.89、WinoGrande 51.14 低于 Standard 51.70 与 AttnRes 52.72）。一个有价值的对照：**8 块 Standard（与 Plain Loop 同存 56.64M 参数）在同协议下 loss 2.7376，远差于 Plain Loop 的 20 次共享应用 2.6802**——参数量相同时，共享多次应用优于不共享的浅模型。

### 5.3 大尺度：1.4B 与 3B（Tab. 9）

1.4B 用 [3L→8L(×2)→6L] 匹配 Standard 25 层、Transformer 参数 1,284.61→873.57M（存 **68.0%**）；3B 用 [6L→6L(×2)→6L] 匹配 24 层、存 **75.0%**。两个尺度 Loopback 均改善总量指标与 WikiText PPL（1.4B 21.09→20.29；3B 17.28→16.74）；单任务 1.4B 领先 9/13、3B 领先 11/13。

| 3B（24 层，59.77B token） | Standard | Loopback | Δ |
|:---|:---:|:---:|:---:|
| Transformer 参数 (M) | 2,718.06 | 2,038.58 | 75.0% |
| ClimbMix loss ↓ | 2.0005 | **1.9849** | −0.0156 |
| PIQA | 77.04 | 75.90 | −1.14 |
| HellaSwag | 62.84 | 63.72 | +0.88 |
| WinoGrande | 57.22 | 58.48 | +1.26 |
| OpenBookQA | 40.40 | 41.80 | +1.40 |
| CommonsenseQA | 19.90 | 21.87 | +1.97 |
| BoolQ | 62.23 | 64.95 | +2.72 |
| RACE | 35.12 | 36.17 | +1.05 |
| ARC-Easy | 69.19 | 71.13 | +1.94 |
| ARC-Challenge | 40.53 | 40.96 | +0.43 |
| MMLU（57 科目） | 26.26 | 28.86 | +2.60 |
| ANLI-R1 | 31.00 | 32.90 | +1.90 |
| RTE | 61.01 | 56.68 | −4.33 |
| LAMBADA | 48.50 | 49.45 | +0.95 |
| **13 任务均值 (%)** | 48.56 | **49.45** | +0.89 |
| WikiText PPL ↓ | 17.28 | **16.74** | −0.54 |

1.4B 对应：loss 2.1283→2.1073、13 任务均值 46.33→46.50%、MMLU 24.70→26.81、CommonsenseQA 23.34→18.67（最大退步）、RTE 57.40→55.23。3B 的 bootstrap 标准误为每模型 13 任务均值 0.40 个百分点。

### 5.4 数学与代码：参考解损失与词题（Tab. 3）

匹配 token 与深度下，teacher-forced 参考解 NLL（非生成/执行准确率）衡量模型对「给定问题预测完整解答」的建模：

| | 1.4B Standard | 1.4B Loopback | Δ | 3B Standard | 3B Loopback | Δ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| GSM8K | 1.275 | 1.227 | −0.048 | 1.143 | 1.086 | −0.057 |
| MATH-500 | 1.421 | 1.391 | −0.030 | 1.289 | 1.259 | −0.030 |
| HumanEval | 1.065 | 1.035 | −0.030 | 0.906 | 0.868 | −0.038 |
| MBPP | 1.282 | 1.235 | −0.047 | 1.104 | 1.078 | −0.026 |
| 四集均值 | 1.261 | 1.222 | −0.039 | 1.110 | 1.073 | −0.037 |
| 词题 5-shot (%) ↑ | 2.0 | 2.6 | +0.6 | 2.6 | **6.4** | +3.8 |

两尺度四集全胜。3B 六个词题集逐集领先：SingleOp 11.9 vs 4.3、SingleEq 8.5 vs 3.3、AddSub 5.6 vs 2.0、MultiArith 1.3 vs 0.8、ASDiv 7.0 vs 3.4、SVAMP 4.1 vs 1.9——作者明言绝对值低，不足以证明可靠解题。九设计的 191M/374M 对照（Tab. 13）中 Loopback 四集均值也最低（1.900/1.582 vs Standard 1.909/1.641）。

### 5.5 种子与稳健性

191M 两种子（Tab. 10）：Loopback 两种子均为循环模型最低（2.6187/2.6155）；但 Loopback−Standard 为 −0.0047/+0.0011，第三种子 −0.0064，均值 −0.0033——**该对照跨种子不一致**，191M 对 Standard 的优势应在噪声背景下理解；Loopback−mHC 两种子均负（−0.0063/−0.0137）。374M 两种子 Loopback 均为四模型最低、对 Standard −0.0227/−0.0261 稳定。

## 第 6 章 实验 II：消融、深度扫描、记忆读法与效率

### 6.1 衰减、注意力与初始化（Tab. 4）

完整设计两尺度均最低。191M：去注意力 +0.0033、去衰减 +0.0434；374M：+0.0028 / +0.0337——**内容分配优于衰减的固定权重，控制累积也让学习读受益**；衰减是更大的那个因素。

| 191M（Standard 2.6234） | 固定分配 | 学习分配 | | 374M（Standard 2.4198） | 固定分配 | 学习分配 |
|:---|:---:|:---:|---|:---|:---:|:---:|
| Off（λ=1） | 2.6802 | 2.6621 | | Off（λ=1） | 2.4415 | 2.4308 |
| On（λ=1/4） | 2.6220 | **2.6187** | | On（λ=1/4） | 2.3999 | **2.3971** |

初始化敏感性（学习率固定）：Hyperloop 曾报告其优势在 GPT-2 式初始化 + 重调 lr 后消失，作者据此检验。三方案：Gaussian $\mathcal{N}(0,0.02^2)$；GPT-2（额外把注意力输出与 MLP 下投影 std 乘 $1/\sqrt{2D}$，$D$ 为执行深度）；PyTorch 默认（Kaiming-uniform $a=\sqrt{5}$ + $\mathcal{N}(0,1)$ 嵌入）。

| | 参数 (M) | Gaussian | GPT-2 | PyTorch |
|:---|:---:|:---:|:---:|:---:|
| 191M Standard | 141.59 | 2.6234 | 2.6419 | 2.7145 |
| 191M Loopback | 56.65 | **2.6187** | **2.6178** | **2.6138** |
| 374M Standard | 308.33 | 2.4198 | 2.4252 | 2.4296 |
| 374M mHC | 180.06 | 2.4062 | **2.4091** | 2.4093 |
| 374M Loopback | 179.88 | **2.3971** | **2.4117** | **2.3938** |

六个尺度–初始化组合中 Loopback 始终优于 Standard 与 Plain Loop、五组最低（374M/GPT-2 下以 0.0026 之差次于 mHC）。**Loopback 的优势对初始化方案不敏感**——与 Hyperloop 形成对照。

### 6.2 不重训增加访问次数（Fig. 6）

共享权重允许推理时额外访问，但过度循环会退化（overthinking）。Ouro 与 STARS 研究报告了超出训练循环数的敏感性。额外目的地复用最后训练轮的 query：191M/374M/1.4B 在至多两倍训练访问数下 Loopback 的 loss 上升全部小于 Plain Loop——**8 次访问时 191M +0.060 vs +0.454；4 次访问时 374M +0.074 vs +0.270、1.4B +0.028 vs +0.248**。3B 一次额外迭代把 13 任务均值从 49.45% 推到 **50.17%**（Tab. 14：8/13 任务升，RTE +7.22 贡献 0.56 点；LAMBADA −1.36、ARC-C −0.94、PIQA −0.60、RACE −0.57 降）；但论文自认额外访问**未改善验证损失**。

![Figure 6: Robustness to additional visits](Figures/2026-11-16-loopback-transformer-fig5.png)

*图5：论文 Figure 6——不重训增加访问次数。(a–c) 191M/374M/1.4B 验证损失随访问倍数（训练 20/32/25 层）；(d) 3B 13 任务均值。星号标训练访问数。Loopback 退化幅度远小于 Plain Loop。*

### 6.3 固定参数下的深度扫描（Fig. 7 / Tab. 12）

374M 与 778M 上，每配置从头训练、token 固定、总参近似固定（Standard 总参在 24 层参考 ±5% 内），宽度随深度 16→64 层换、循环固定两次访问。

![Figure 7: Depth at fixed parameters](Figures/2026-11-16-loopback-transformer-fig6.png)

*图6：论文 Figure 7——固定参数与 token 下以宽度换深度的验证损失。循环规则以 56–58% 参数两次访问共享栈。Standard 越深越窄越差；Loopback 十点中九点最低，最佳深度从 374M 的 24 层移到 778M 的 48 层。*

加深的效应因残差规则而异。**Standard 越深越窄越失分**：24 层最佳，64 层时 374M 差 0.076、778M 差 0.035。循环规则中 Loopback 十点里九点最低，最佳测试深度从 374M 24 层移到 778M 48 层。端点处对 Standard 的领先：374M 从 16 层 0.003 扩大到 64 层 **0.073**（2.4224 vs 2.4958）；778M 从 0.002 到 0.028（2.2512 vs 2.2788，此处 mHC 2.2495 最低）。

### 6.4 循环记忆读法：update 接口全胜 state（Fig. 8 / Tab. 11）

把 Table 1 的九个循环核加 Mesa、LaCT 式读法共 11 种搬到访问边界（191M/374M），token 注意力不变；每种读法用「累积访问状态」或「整轮更新」两种接口，均初始化为 Plain Loop。**update 接口在全部 22 个族–尺度比较中 loss 更低**；全部 update 接口读法都优于 Plain Loop（state 接口下 RetNet/Linear attention/GLA 部分设定反而略差于 Plain Loop），但最佳仍落后 Loopback 0.0302（191M）/0.0285（374M）nats。

| 读法 | 191M Updates | 191M States | 374M Updates | 374M States |
|:---|:---:|:---:|:---:|:---:|
| Gated DeltaNet | 2.6489 | 2.6685 | 2.4308 | 2.4333 |
| HGRN-2 | 2.6522 | 2.6619 | **2.4256** | 2.4333 |
| RWKV-7 | 2.6532 | 2.6791 | 2.4371 | 2.4398 |
| Mesa | 2.6539 | 2.6603 | 2.4277 | 2.4342 |
| DeltaNet | 2.6542 | 2.6664 | 2.4310 | 2.4329 |
| KDA | 2.6543 | 2.6612 | 2.4290 | 2.4295 |
| Mamba-2 | 2.6544 | 2.6759 | 2.4308 | 2.4319 |
| LaCT-inspired | 2.6558 | 2.6774 | 2.4308 | 2.4336 |
| GLA | 2.6640 | 2.6773 | 2.4352 | 2.4419 |
| RetNet | 2.6650 | 2.6827 | 2.4338 | 2.4396 |
| Linear attention | 2.6697 | 2.6846 | 2.4346 | 2.4417 |
| *Plain Loop* | | 2.6802 | | 2.4415 |
| *Standard* | | 2.6234 | | 2.4198 |
| *Loopback* | | 2.6187 | | 2.3971 |

结果支持「更新优于状态」作为记忆值。固定状态循环核保留一个实用优势：新写入被吸收时无需重读历史、状态不随访问数增长——但作者未测优化 kernel 能否在深循环模型中转化为更低内存流量或更高吞吐。

### 6.5 效率：FLOPs、吞吐与内存（Tab. 15/16）

Loopback 的残差聚合在三个测量配置中只比 Standard 多 **0.04–0.08%** 前向 FLOPs——额外操作是归一化与给已存更新打分、加权求和、施加衰减与混合替换；无 Q/K/V 投影、无额外块评估。每次读在目的 $s$ 对 $s+1$ 个已存更新的打分与加权和 matmul 每 token 贡献 $4(s+1)d$ FLOPs；锚定衰减每个轮末 3d；AttnRes 每循环块读两次（token attn 前、MLP 前）+ 出口一次，最多 8 个循环状态；流规则每连接 $O(n^2d)$（$n=4$）。

| 374M（8×H100） | 额外 FLOPs | 训练 tok/s/GPU | 峰值 GiB/GPU | prefill tok/s |
|:---|:---:|:---:|:---:|:---:|
| Standard | – | 128k | 26 | 492k |
| Plain Loop | +0.00% | 130k | 26 | 491k |
| mHC | +0.05% | 115k | 29 | 422k |
| iHC | +0.15% | 68k | 52 | 220k |
| MHAR | +0.01% | 126k | 27 | 480k |
| **Loopback** | +0.08% | 98k | 32 | 352k |

融合读 kernel 下 3B 训练吞吐比 Standard 低 **6%**（24.7k→23.3k tok/s/GPU，8×H100、每 GPU 4 条 4,096 序列、60 步累积）。191M：Standard 222k/38 GiB/885k prefill vs Loopback 167k/42 GiB/601k；iHC 最差（116k/67 GiB/370k）。Loopback 的 prefill 相对吞吐 0.68/0.72/0.81（191M/374M/778M）。

**持久内存 vs 实测峰值**（Table 16，bf16 权重 + 4,096 token KV cache，解析计算）：3B 8 序列 14.43→**13.16 GiB**、374M 3.70→3.46、1.4B 8.89→8.12——参数节省在持久内存上成立（KV 容量在匹配深度下相等）。但 prefill 实测峰值 374M 为 3.0 GiB（Loopback）vs 2.1 GiB（Standard）：深度历史只存在于单次前向内、不跨解码步缓存，却是瞬时激活的一部分。**参数节省不等于延迟或峰值内存降低**——激活在分片模型状态中占主导。

融合读 kernel：每次读一个 Triton kernel、按 token tile 流式过一遍更新、同时累积打分与先验两个 softmax；反向每 token 每更新只存一个分数（非归一化 key），再重载各更新、写一次梯度。FP32 下输出、安装系数与全部梯度（query、更新经值路与 key 路、proposal、输入、先前系数）与直接 PyTorch 实现的相对误差 $<10^{-6}$（宽度 768–3,072、2–20 个更新、不规则 token 数、边界与轮内读）；bf16 下融合误差不大于参考的 FP64 舍入误差；零 query 时与纯衰减参考一致；端到端小模型初始化时逐位相同。剩余步时开销主要在反向——每个更新接收来自后续读的梯度。

## 第 7 章 局限性与延伸阅读

### 7.1 局限

论文在 §8 自认了四条边界并给出四个后续方向；结合正文数据，还可读出四条论文未展开的隐忧。

**论文自认的四条边界。**

其一，证据范围有限：全部实验仅用 ClimbMix 一种预训练语料，
且大尺度（1.4B、3B）对照为单次运行，无种子重复。

其二，输入系数固定为 1：本文未尝试学习式或层级式的输入注入，
a 与 B 解耦之后，a 这一个控制量实际上没有被探索。

其三，显式历史增加内存流量与激活：参数节省不必然转化为延迟或峰值内存的降低。
理论上 374M 的持久内存（bf16 权重加 4096 上下文 KV）从 3.70 降至 3.46 GiB，
但实测 prefill 峰值内存反而为 3.0 对 2.1 GiB——
历史只存在于前向之内、不跨解码步缓存。

其四，额外访问未改善验证损失：
不重训增加循环轮数只提升了 3B 的 13 任务均值（49.45%→50.17%），并没有降低验证损失。

论文据此列出的后续方向是：其他预训练语料、读接口的受控对照、紧凑记忆表示、以及以可变访问数训练。

**读出的四条隐忧。**

第一，191M 尺度对 Standard 的优势跨种子方向不一致：
两种子差为 −0.0047 与 +0.0011 nats（第三种子 −0.0064，三种子均值 −0.0033），
单看 191M 只能视为方向性证据；
相比之下对 mHC 的差在两个种子上均为负，374M 上对 Standard 为 −0.0227/−0.0261 nats，方向一致。

第二，吞吐有实打实的代价：
3B 训练吞吐从 24.7k 降至 23.3k tok/s/GPU（−6%，8×H100）；
191M 训练从 222k 降至 167k tok/s/GPU、激活内存从 38 升至 42 GiB；
三个尺度 prefill 相对吞吐为 0.68/0.72/0.81。

第三，数学证据不足以支撑「会解题」：
数学与代码评测使用的是 teacher-forced 参考解 NLL（如 3B 四集均值 1.110→1.073 nats）
与 5-shot 数值答案准确率（3B 词题从 2.6% 升至 6.4%，六集全胜），
但绝对值仍然很低（最好的 SingleOp 也只有 11.9%、SVAMP 仅 4.1%），不能证明可靠的解题能力。

第四，读开销随深度二次增长：
历史库需要 O(KRd) 存储、每 token 读开销为 O((KR)²d)，限制了深循环（大 R）下的扩展；
固定尺寸循环状态核的写入不需重读历史、状态也不随访问数增长，
但论文未测试优化 kernel 能否把这一优势转化为更低的内存流量或更高吞吐。

### 7.2 延伸阅读

下表按方向整理与本文关系最密切的十二项工作。

| 方向 | 代表工作 | 与本文关系 |
| --- | --- | --- |
| 潜推理与测试时算力 | Huginn（Geiping et al., 2026, NeurIPS） | 提供 prefix–middle–coda 拓扑与循环深度设计，本文沿用的执行框架 |
| 多流残差 | Hyper-Connections（Zhu et al., 2025a, arXiv:2409.19606, ICLR） | n 流学习传输的先驱；本文框架中传输 W_s 全自由，Tab.1 对照行 |
| 多流残差 | mHC（Xie et al., 2025, arXiv:2512.24880） | Sinkhorn 约束传输；九设计对比中三尺度均最近的 looped 基线 |
| 循环残差 | Hyperloop（Zeitoun et al., 2026, arXiv:2604.21254） | 对角传输跨访问连接；其「GPT-2 初始化下优势消失」的报告促成本文的初始化消融 |
| 注意力残差 | AttnRes（Kimi Team, 2026, arXiv:2603.15031） | depth-memory 视角的提出者；联合 softmax 使输入与更新竞争（a+B=1），本文将其解耦 |
| 注意力残差 | MHAR（Luo et al., 2026b, arXiv:2607.27230） | 多头化注意力读历史，九设计对比之一 |
| 注意力残差 | Delta Attention Residuals（Luo et al., 2026a, arXiv:2605.18855） | 以 delta 规则做残差聚合的同组工作 |
| 参数共享 | Relaxed Recursive Transformers（Bae et al., 2025, ICLR） | 松弛权重绑定加低秩适配，扩展共享深度的另一路径 |
| 参数共享 | Mixture-of-Recursions（Bae et al., 2026, NeurIPS） | token 级自适应递归深度，把「访问数」变成可学习分配 |
| 残差缩放 | ReZero（Bachlechner et al., 2021, UAI） | 零初始化可学习标度残差，加法/缩放族的代表 |
| 循环记忆 | Gated DeltaNet（Yang et al., 2025, ICLR） | 衰减加 delta 规则的循环核，本文 5.5 节十一种读法中 191M 最佳 |
| 预训练数据 | ClimbMix / Nemotron-Climb（Diao et al., 2026, NeurIPS） | 本文全部实验的预训练语料 |
