# PPO vs GRPO：信用分配的颗粒度之争——从 GLM-5/5.2 演进看大模型 RL 的路线抉择

> **TL;DR**：PPO 挂载 Critic 能对每个 Token 做精细信用分配，但吞噬近半显存；GRPO 砍掉 Critic 用组内排名，省显存但在长程任务中粗粒度反馈极易导致奖励欺骗。2026 年智谱 AI 通过 GLM-5（GRPO + IcePop 异步修正）到 GLM-5.2（重返 Critic-based PPO + 上下文压缩）的两代演进，完整验证了工业界的最佳实践：短程数学/代码类任务用 GRPO 榨取红利，长程 Agent 任务必须回归 PPO 做逐 Token 信用分配。

随着大语言模型（LLM）全面从被动的知识库（Vibe Coding 时代）走向能够自主规划、编写代码并执行复杂工具的自主智能体（Agentic Engineering 时代），强化学习（RL）已成为决定模型上限的关键底座。在后训练（Post-Training）阶段，围绕 PPO（近端策略优化）与 GRPO（群体相对策略优化）两种算法路线的讨论与技术迭代从未停止 [1]。

本文将结合 2026 年智谱 AI 发布的旗舰级开源模型 GLM-5 与 GLM-5.2 论文及技术报告，深度剖析 Critic 网络的本质作用、GLM 团队的 RL 算法演进逻辑，以及工业界在面对高昂算力与模型天花板时的架构决策路径 [2, 3]。

---

## 一、Critic 的宿命：PPO 的逐 Token 精细分配与 GRPO 的粗粒度反馈

大模型强化学习的核心任务是解决信用分配（Credit Assignment）问题——即模型生成的一万字长文里，究竟是哪一个 Token 导致了最终的成功或失败？

### 1. 传统 PPO：高显存、精细化的信用分配

传统的 PPO 属于典型的 Actor-Critic 架构 [4]：

- Actor（策略网络）：负责探索和生成回答。
- Critic（价值网络）：大小通常与 Actor 对等，负责预测当前状态下未来累积回报的期望值（Value Baseline）。

在 PPO 中，优势函数（Advantage）通过广义优势估计（GAE）计算。GAE 先把相邻时间的 TD 误差加权累加起来：

$$\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$$

$$\hat{A}_t^{GAE} = \delta_t + (\gamma\lambda)\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} + \cdots$$

Critic 的作用：它像一个随时紧跟的严厉导师，对每一个生成的 Token 进行动态对齐。通过减去 Critic 提供的 Baseline 预测值，PPO 能够大幅平抑由于 Rollout 随机性带来的高方差，将训练演进变为一条极其平滑、单调收敛的回归路径 [4]。核心痛点在于：Critic 网络不仅带来巨大的额外计算量，更吞噬了与 Actor 几乎对等的显存开销——在超大参数模型训练中，显存常常是首要瓶颈。

### 2. 经典 GRPO：省钱、粗暴的"排名学习"

为了摆脱 Critic 网络对海量显存的压榨，DeepSeek 提出了 GRPO。它直接砍掉了 Critic 网络，改用组内相对评估（Group Relative Approach）[4, 5]：

- 对于同一个 Prompt，Actor 并发采样生成 $G$ 个不同的输出（$G$ 为超参数，DeepSeekMath 原论文中常用 $G=64$，工程实践中也可见 $G=4$ 到 $G=32$ 的较小配置）。
- 奖励模型（RM）或基于规则的校验器（Verifier）对这 $G$ 个完整回答分别打出一个全轨迹级别（Trajectory-level）的整体绝对奖励值 $r_1, r_2, \dots, r_G$。
- 优势值直接通过组内绝对打分的均值（$\mu$）和标准差（$\sigma$）归一化得出：

$$\hat{A}_{i} = \frac{r_i - \mu}{\sigma}$$

GRPO 的致命伤在于信用分配颗粒度太粗。当任务边界变长（如 Agent 在多轮交互中生成数万 Token），GRPO 的弊端彻底暴露。由于缺乏 Critic，一个长达 1M 的复杂 Agent 链条最终只能从 RM 那里拿到 1 个 bit 的二元结果（Pass/Fail）。GRPO 只能选择将这个宏观优势值统一赋给轨迹里的每一个 Token。这种"满盘皆输"或"全盘皆赢"的粗颗粒度反馈，极其容易导致模型在长文本或长程推理中迷失，引发奖励欺骗（Reward Hacking）与模式崩塌（Mode Collapse）[4, 5, 6]。

### 3. 共同底色：两者都是 On-policy 算法

一个容易被忽视的基本事实是：PPO 和 GRPO 在数学本质上都属于 On-policy 算法。

PPO 使用重要性采样权重 $r_t(\theta) = \frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}$ 来修正新旧策略之间的分布偏差，但这里的 $\pi_{\theta_{\text{old}}}$ 并非历史久远的某个旧策略，而是紧邻当前策略的前一个极小步长（通常在同一个 Mini-batch 内）。PPO 的裁剪机制（$\epsilon=0.2$）强行限制新旧策略不能偏离太远——一旦新策略稍微走远，梯度就被截断——这正是为了死守 On-policy 的信赖域（Trust Region）。

GRPO 同样是 On-policy：虽然它去掉了 Critic，但用来计算组内基线（Baseline）的所有样本，全部由当前策略模型并行产出，没有使用任何历史策略的旧轨迹。组内归一化的数学前提正是"这组样本来自同一个策略分布"。

理解这个底色至关重要，因为它解释了为什么异步训练会引入"离策略偏差"——当训练引擎和推理引擎解耦后，Rollout 采样的策略已经滞后于梯度更新的策略，这条"被迫 Off-policy"的轨迹如果不做修正，PPO 的裁剪和 GRPO 的组内基线都将失效。这正是下一节 GLM-5 的 IcePop 机制要解决的核心问题。

---

## 二、智谱 GLM 团队的硬核答卷：从 GLM-5 到 GLM-5.2 的 RL 路线演进

针对上述痛点，智谱 AI 团队在 2026 年连续发布了两代划时代的开源模型，其后训练阶段的 RL 算法设计是一场将工程效率与算法上限压榨到极致的教科书式演进 [1, 2, 3, 7]。

### 1. GLM-5 阶段：基于 GRPO 变体（IcePop）的异步分布式强化学习

在 GLM-5 技术报告中，智谱团队出于整体算力吞吐与显存利用率的考量，在 Reasoning RL 阶段依然采用了以 GRPO 为基础的骨干网络（Algorithm Backbone）。但他们敏锐地意识到了原生 GRPO 的不足，引入了两大核心改进：一是基于双边重要性采样的异步策略偏差修正（社区称"IcePop"，其双边裁剪思想可追溯至腾讯 AI Lab 的 Dual-clip PPO [15]），二是 TITO 设计原则 [8]。

#### 1.1 引入 IcePop 机制修正异步策略偏差

原生的同步强化学习在长程 Agent 任务中由于 Rollout 严重不均衡，会导致巨大的 GPU 气泡（Idle Time）。为了提升吞吐，GLM-5 采用完全异步的训练范式，将训练引擎和推理引擎物理分离在各自独立的 GPU 设备上。但这会引入严重的"离策略偏差（Off-Policy Bias）"：Rollout 采样时使用的推理策略已经滞后于正在更新的训练策略，导致梯度更新方向偏离了当前策略的真实梯度。

GLM-5 的 IcePop 机制明确区分了用于梯度更新的训练策略 $\pi^{\text{train}}$ 和用于轨迹采样的推理策略 $\pi^{\text{infer}}$。在损失函数中去除了 KL 正则项，改用一种双边重要性采样（Direct Double-sided Importance Sampling）与 Token 级别裁剪掩码：

$$L(\theta) = \mathbb{E}_{t} \left[ f(r_t(\theta), \epsilon_l, \epsilon_h) \, \hat{A}_t \, \log \pi_\theta(a_t \mid s_t) \right]$$

$$f(x; \epsilon_{\ell}, \epsilon_{h}) = \begin{cases} x, & 1-\epsilon_{\ell} < x < 1+\epsilon_{h} \\ 0, & \text{otherwise} \end{cases}$$

其中重要性采样比率为 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{rollout}}(a_t \mid s_t)}$。当策略发散使得该比值超出信任边界 $[1-\epsilon_\ell, 1+\epsilon_h]$ 时，校准函数 $f(x)$ 直接将其梯度归零实施全掩码拦截，完美修正了异步探索带来的长尾退化和噪声 [1, 8]。

#### 1.2 Token-in-Token-out (TITO) 设计原则

在 Agent 多轮交互中，如果采用传统的"Message-In-Token-Out"（MITO）模式，训练器需要将 Rollout 引擎产出的文本重新分词（Re-tokenization）。由于 BPE 分词器的编码是一对一、解码是多对一的，重新编码往往无法还原原始 Token 序列，导致 Token 边界错位。这会将环境产生的 Reward 错误地对齐到不相关的 Action 块上——即"奖励漂移"问题，使梯度信号不可靠甚至静默失效。

TITO（Token-In-Token-Out）是 2026 年由 LMSYS Miles 团队和 HuggingFace 分别独立阐述的业界通用设计原则 [13, 14]。其核心准则是：训练器评估的 Token 序列必须与推理引擎在 Rollout 期间消费和产生的 Token 序列完全一致——模型采样的 Token 直接进入 Append-only Buffer，永不重新编码。GLM-5 遵循了这一原则，在 Rollout 流式生成时直接截获原始 Token ID 流和元数据，绕过重分词环节，确保了动作与奖励的精确对齐 [7, 13]。

### 2. GLM-5.2 阶段：重拾 Critic 的 PPO 架构，配合上下文压缩

到了专注于长程、高难度软件工程（SWE-bench Pro）的 GLM-5.2，由于任务涉及巨量代码仓库文件（1M 超长上下文）、反复的 Tool Calling 和环境编译报错，单纯的异步 GRPO 已经逼近了数学天花板——多轮长程交互中"全组皆错"时，组内相对优势全部归零，产生巨大的梯度消失与算力空转 [2, 3, 6]。

为此，GLM-5.2 明确宣告重返重度 Critic-based 的 PPO 训练路线 [5]：

- **Token 级精细打分回归**：GLM-5.2 搭载了基于 SLIME 框架优化的独立价值网络（Critic，与策略模型规模相当），从而重新获得了 per-token 级优势估计的能力。这使得模型能够在大长程代码调试中，精确识别出"究竟是第几步的关键文件过滤或第几个 Token 的补丁修改导致了最终单元测试通过（Pass）"，打破了 GRPO 的宏观均摊限制 [5, 9]。

- **上下文压缩强化学习（Context Compaction RL）**：由于 PPO 搭配长文本采样需要海量的注意力计算，GLM-5.2 创造性地引入了环境观察状态压缩机制。通过在策略内部联合训练摘要生成（Summary Generation），将单次运行的采样和梯度评估时间从原本不可接受的 16 小时压缩到 2 小时，彻底对冲了重新挂载 Critic 带来的计算开销 [5, 9]。

---

## 三、工业界后训练的架构决策矩阵

结合前沿闭源实验室与智谱 AI、DeepSeek 等头部机构的实践，2026 年的工业界在进行大模型 RL 技术选型时，不再盲从单一算法，而是遵循一套严密的决策矩阵 [3, 4]。

### 1. 核心决策矩阵：何时选 GRPO？何时选 PPO？

| 抉择维度 | 倾向选择 GRPO（如 DeepSeek 路线） | 倾向选择 PPO（如 GLM-5.2、OpenAI 路线） |
|:---|:---|:---|
| 任务反馈颗粒度 | 结果级/规则级反馈（Outcome Verification），如数学题的最终答案、代码的编译器测试用例（Pass/Fail） | 过程级/多轮交互反馈（Multi-turn / Step-level），如多轮 Tool Calling 的 Agent 任务（SWE-bench）、长文本角色扮演 |
| 显存与算力瓶颈 | 算力/显存极度受限（Compute-Bounded），没有多余的显存去塞一个等同于 Actor 体量的 Critic 模型，追求极高的硬件并行效率 | 算力充裕或效率框架成熟（Infrastructure-Ready），拥有类似 slime、verl 等能够将 Rollout 和 Training 完全异步解耦的底层分布式框架 |
| 奖励模型噪声 | 低噪声/确定性环境，奖励通过静态规则（Regex 匹配、LeetCode 测试桩）给出，完全没有打分模型崩塌的风险 | 高噪声/主观偏好环境，依赖人类偏好或大模型打分（如 Helpfulness/Safety RM），需要 Critic 的价值网络来对冲打分波动 |
| 思考轨迹长度 | 短到中等长程推理（Short-to-Medium Horizon），CoT 在几千字以内，组内全轨迹平均分摊 Advantage 尚可接受 | 超长程/海量 Token 推理（Long-Horizon），1M 级别长文本、复杂的长程规划，必须依赖 GAE 进行 Token 级的精细信用分配 |

这张矩阵的核心洞见是：GRPO 的组内归一化在"答案确定、校验器可靠"的数学/代码场景中是最具性价比的打法，而一旦任务纵深进入"过程不可靠、噪声不可控"的领域，PPO 的 Critic 就不只是锦上添花，而是训练不崩溃的刚需。

### 2. 业界标准的三阶段落地演进路径（Hybrid Phase）

目前头部的 AI 团队普遍在生产线中将两种算法混合编排，组成"三阶段"能力熔炼 [4, 5, 7, 12]：

**第一阶段（冷启动）：DPO / SimPO**

使用离线偏好数据快速注入基础对齐，使模型迅速掌握人类的基础聊天语气、安全红线和格式规范 [4]。

**第二阶段（推理爆发）：无 Critic 的 GRPO 及其变体**

由于数学、逻辑竞赛题答案非黑即白，利用 GRPO 的超高组内并发采样（如 $G=16$ 或 $G=32$），在无需为 Critic 消耗显存的情况下，大规模低成本地进行在线探索，彻底催化出模型的长链自我纠错与长思维链（CoT）能力 [4, 11]。

**第三阶段（终局能力蒸馏与收敛）：强 Critic-based PPO + SLIME 框架**

全面切回 Actor-Critic 架构。利用 SLIME 框架将 Rollout 引擎（低精度推理采样）与 Training 引擎（高精度梯度更新）彻底物理异步解耦，挂载与策略模型规模相当的独立价值网络作为 Critic [5, 7, 9]。在训练的最后阶段，通过同策略跨阶段蒸馏（On-Policy Cross-Stage Distillation）将前两阶段积累的数学、代码和 Agent 能力快速熔铸回单一主干网络，并在模型交付用户前将 Critic 网络完全剥离丢弃 [4, 5, 7, 12]。最终交付的模型体积纯粹（零多余参数包袱），却具备了极其强悍的过程级信用分配和长程智能体工程能力。

### 3. On-Policy 与 Off-policy 的边界消融：Agentic RL 的新局面

在前述三阶段框架之上，还有一个更高维度的观察值得展开：On-policy 与 Off-policy 的边界正在 Agentic RL 的工程实践中日益模糊。理解这一趋势，有助于把握 IcePop、TITO 等技术为何在三阶段中扮演结构性角色——它们不是某个模型的特异功能，而是业界应对 On/Off-policy 边界问题的通用解法。

**"大脑"与"手脚"的分工**。目前行业最前沿的共识呈现清晰的分层：在基础 LLM 的"大脑"训练（推理能力、价值观对齐）上，坚守 GRPO/PPO 这类 On-policy 机制——因为 LLM 的离散高维动作空间（数十万词表）使得 Off-policy 算法的价值估计极易崩溃 [4, 5]；而在"手脚"训练（Agent 工具交互、多轮环境协作）上，离线数据复用和 Off-policy 修正机制正在加速渗透。

**On-policy 在 Agentic 场景中的致命瓶颈**。在 Agent 多轮交互中，单次 Rollout 可能涉及数十分钟的代码编译、API 调用和环境反馈，采样成本极其高昂。如果严格遵循 On-policy（用完即丢），样本利用率极低。因此，行业正在大量转向混合方案：利用高价值的专家轨迹和历史成功/失败经验（Replay Buffer）来提升样本复用率。

**Off-policy 与混合流派的代表路线**：

- DPO（Direct Preference Optimization）及其后继者（IPO、KTO）：虽然通常被视为离线对齐算法，但在工程上利用历史静态偏好数据集直接训练策略，是目前 LLM 领域最高效的非 On-policy 手段。
- 隐式语言 Q 学习（ILQL, Implicit Language Q-Learning）：将 Agent 的 Tool-use 轨迹存入 Replay Buffer，在不与环境实时交互的情况下，从历史离线行为中学习最优策略。
- 异步 Dual-clip 变种（如 IcePop）：位于 On/Off 交界线上。它在架构上是异步分布式（Actor 采样、Learner 训练），数学上通过双边重要性采样，把网络延迟导致的"被迫 Off-policy 轨迹"强行拉回 On-policy 的数学信任域内 [15]。

**TITO 是边界消融的工程基石**。无论走 On-policy 还是 Off-policy 路线，只要涉及多轮 Agent 交互，TITO 原则都是共同的底线——如果连"训练器评估的 Token 序列与推理引擎产生的 Token 序列一致"都保证不了，On/Off-policy 的数学区分就失去了前提 [13, 14]。

以下表格汇总了 On-policy 与 Off-policy 两个流派在 LLM/Agentic RL 中的核心差异：

| 维度 | On-policy（PPO / GRPO） | Off-policy / 混合流派 |
|:---|:---|:---|
| 样本效率 | 极低（用完即丢，不可复用） | 高（可反复利用历史/专家轨迹） |
| 训练稳定性 | 极高（数学收敛边界清晰） | 较低（在 LLM 巨大离散空间中易崩溃） |
| 适用场景 | LLM 基础对齐、思维链（CoT）推理训练 | Agent 多轮环境交互、复杂工具链调用、成本敏感型方案 |

综合来看，GLM-5/5.2 的演进恰好映射了这条边界的动态变化：GLM-5 的 IcePop 解决的是"被迫 Off-policy"的修正问题（异步训练引入的策略滞后），TITO 解决的是"空间错位"的消除问题（重分词引入的奖励漂移）。到 GLM-5.2 回归 PPO 时，Context Compaction 让 On-policy 的训练代价大幅降低，同时 SLIME 框架通过 On-Policy Distillation 从多阶段吸收经验——本质上是在 On-policy 的训练范式内，最大化地复用了 Off-policy 的经验红利。

---

## 结语

大模型后训练没有万能的银弹。从 GRPO 的组内排名到 PPO 的逐 Token 精细分配，智谱 GLM-5/5.2 的技术路线向我们证明：算法的创新最终是在工程基础设施的边界内跳舞。深刻理解任务的长短程属性与信用分配颗粒度——而非简单地追捧某一算法的名字——才是工业界在这个 AGI 破晓时代做对架构决策的唯一解 [1, 7]。

展望未来，随着 10M 乃至无限长上下文时代的逼近，Critic 网络的训练稳定性和压缩效率将成为新一轮的工程焦点。GRPO 与 PPO 不会是终点，但理解它们背后的信用分配本质，永远是设计下一代 RL 算法的基础。

---

## 参考文献

1. [GLM-5 Technical Report](https://arxiv.org/html/2602.15763v1)
2. [智谱 AI - GLM-5.2 官方博客](https://z.ai/blog/glm-5.2)
3. [GLM-5.2 Benchmark Analysis](https://emergent.sh/learn/glm-5-2-benchmark)
4. [PPO vs GRPO: A Comprehensive Comparison](https://wilsonwu.me/en/blog/2026/ppo-vs-grpo/)
5. [The 4 Secrets That Make GLM-5.2 Special](https://www.artificialintelligencemadesimple.com/p/the-4-secrets-that-make-glm-52-special)
6. [Why Is GLM-5.2 So Good? The GRPO to PPO Switch](https://medium.com/coding-nexus/why-is-glm-5-2-so-gooood-the-grpo-to-ppo-switch-5b3b7d613ace)
7. [知乎 - GLM-5/5.2 RL 技术深度解读](https://zhuanlan.zhihu.com/p/2053919124632478809)
8. [知乎 - GLM-5 IcePop 机制解析](https://zhuanlan.zhihu.com/p/2012945179468900092)
9. [GLM-5.2: Context Compaction & Long-Horizon RL](https://arxiv.org/html/2607.05378)
10. [LinkedIn - What Makes GLM-5.2 So Good](https://www.linkedin.com/posts/devansh-devansh-516004168_while-looking-into-what-makes-glm-52-so-activity-7476361725810921472-BsNE)
11. [GRPO: Group Relative Policy Optimization](https://arxiv.org/abs/2512.07611)
12. [LinkedIn - The RL Framework Behind GLM-5.2 Open Source](https://www.linkedin.com/posts/akshay-pachaar_the-rl-framework-behind-glm-52-open-source-activity-7476353902704029696-YFnV)
13. [LMSYS - No Token Left Behind: Demystifying Token-In-Token-Out in Miles](https://www.lmsys.org/blog/2026-05-13-no-token-left-behind/)
14. [Hugging Face - Agentic RL: Token-In, Token-Out Done Right](https://huggingface.co/blog/huggingface/tito)
15. [Ye, D., et al. (2020). Mastering Complex Virtual World with Large-Scale Multi-Agent Reinforcement Learning (Dual-clip PPO)](https://arxiv.org/abs/2012.09655)
