# 价值函数与 Critic 训练：RL 中的"裁判"是如何炼成的

> 本文是「强化学习核心概念」系列的第四篇。
>
> - [第一篇：策略梯度定理与 REINFORCE](/policy-gradient)
> - [第二篇：PPO 的 Clipped Surrogate Objective 与 GAE](/PPO-Clip-Surrogate-obj-GAE)
> - [第三篇：λ-return 与偏差-方差权衡](/gae-lambda)

在之前的三篇文章中，我们反复提到一个神秘角色：**V-function（价值函数）**。它是 GAE 的核心配件，是 λ-return 的"脑补工具"，也是 PPO 中用来计算优势的基线。但它自己并不是凭空存在的，而是由一个称为 **Critic（评论家）** 的神经网络费力学习出来的。

本文专门把这个角色拉上舞台，讲清楚**什么是 V-function，Critic 是如何训练的，以及 PPO 中的 Value Clipping 技巧**。

> **TL;DR**：V-function 是"从状态 $s$ 出发，按策略 $\pi$ 行动的预期总回报"。Critic 是专门拟合它的神经网络，训练本质是回归问题——让预测逼近目标值。目标值可以用 MC、TD(0) 或 λ-return，PPO 中通常用 GAE 算出的 λ-return 目标。Value Clipping 防止 Critic 在多次迭代中剧烈跳变。

---

## 1. V-function 到底是什么？

在强化学习中，状态价值函数 $V(s)$ 回答了一个朴素的问题：

> **"从状态 $s$ 开始，按照当前策略 $\pi$ 继续玩下去，平均能拿到多少总回报？"**

它是一个**期望值**，不是某一次的真实结果，而是长远的平均预期。我们之前总说"以 $V(s)$ 为基线"或者"用 $V(s)$ 来修正奖励"，就是这个意思。

如果策略是一个足球教练，$V(s)$ 就是他看到场上某个局面（比如球在对方半场、前锋拿球）时，在心里默默估分："这种局面，我们平均能进 0.8 个球。" 这个估分不是看一次射门是否得分，而是经过无数次比赛后总结出来的稳定判断。

---

## 2. 为什么需要专门的网络来学它？

在 REINFORCE 中，我们没有显式的 $V(s)$，回报 $G_t$ 自己就是一切。但我们已经知道，$G_t$ 像一场比赛的最终比分，用它来评价一个传球噪声很大。GAE 和优势函数提供了解决方案：用 $G_t - V(s)$ 来降低方差。

但这里面有个"鸡生蛋"问题：**$V(s)$ 本身也需要是准确的**。如果 $V(s)$ 乱猜一通，那么优势估计 $A = G_t - V(s)$ 也变得毫无意义。

于是，我们需要一个 **Critic（价值网络）**，它的全部工作就是：**输入状态 $s$，输出对该状态下预期总回报的预测 $\hat{V}(s;\phi)$**。这里的 $\phi$ 是它的参数（在神经网络中就是权重）。然后我们通过大量数据来训练这个网络，使得它的预测越来越准。

> **比喻**：Critic 是球队里的**录像分析师**，他不直接下场踢球（不做动作），而是专门研究每个局面到底有多大潜力。他不断看历史比赛，校准自己的判断，让"这个站位通常能赢"之类的估计越来越靠谱。

---

## 3. Critic 怎么训练？——回归到更准的目标

训练 Critic 本质上是一个**回归问题**。我们有采样到的状态 $s_t$，也有对"该状态真实价值"的一个目标值 $V^{\text{target}}_t$，然后最小化预测与目标的平方误差：

$$\text{Loss}(\phi) = \frac{1}{N}\sum_{t} \left| \hat{V}(s_t;\phi) - V^{\text{target}}_t \right|^2$$

关键就是这个**目标值 $V^{\text{target}}_t$ 怎么选**？这里可以把之前学的所有回报估计手段都用上：

| 目标类型 | 公式 | 偏差 | 方差 | 自举 |
|:---|:---|:---:|:---:|:---:|
| 蒙特卡洛 | $G_t$ | 无 | 高 | 否 |
| TD(0) | $r_{t+1} + \gamma \hat{V}(s_{t+1};\phi)$ | 高 | 低 | 是 |
| n-步回报 | $\sum_{k=0}^{n-1}\gamma^k r_{t+1+k} + \gamma^n \hat{V}(s_{t+n})$ | 中 | 中 | 部分 |
| λ-return | $G_t^\lambda$ | 可调 | 可调 | 部分 |

在现代实现（例如 PPO）中，我们通常直接利用 GAE 计算中已经产生的结果：**价值目标 = 优势估计 + 旧价值预测**，即：

$$V^{\text{target}}_t = \hat{A}_t^{GAE} + \hat{V}(s_t;\phi_{\text{old}})$$

由于 $\hat{A}_t^{GAE} = G_t^\lambda - \hat{V}(s_t;\phi_{\text{old}})$，所以这相当于让 Critic 去拟合 λ-return $G_t^\lambda$。

### 训练流程

1.  用当前策略采样一批轨迹。

2.  根据这些轨迹，用 GAE 计算出每个时间步的**优势估计**和**价值目标**。

3.  对 Critic 做几次梯度下降，让它的预测 $\hat{V}(s_t)$ 尽量靠近计算出的价值目标。

4.  Critic 变准后，下一轮优势估计会更好，Actor 能收到更稳定的指导信号。

### 代码示例

PPO 中 Critic 的基础损失函数实现非常简洁：

```python
# 价值目标 = GAE 优势 + 旧价值预测
value_target = advantages + old_values

# Critic 损失（均方误差）
value_pred = critic(states)
critic_loss = 0.5 * (value_pred - value_target).pow(2).mean()
```

---

## 4. Critic 训练如何影响偏差-方差旋钮

还记得我们之前说过的偏差-方差权衡吗？Critic 的训练目标选择（TD、MC、λ-return）直接决定了这个权衡落地的位置。

-   **纯 MC 目标**：Critic 本身没有自举偏差，但它要去拟合一个方差很大的 $G_t$，所以 Critic 自己也会学得很慢，预测值波动大。

-   **TD(0) 目标**：Critic 学得快且稳定，但它学的是一个自洽但可能有系统性偏差的值，这种偏差会通过基线 $V$ 传导到优势估计里。

GAE/λ-return 所做的，就是让 Critic 在一部分真实奖励和一部分自举之间学习。当 $\lambda$ 取适中值时，Critic 的训练目标既有真实数据的支撑（降低偏差），又通过价值函数平滑了远端噪声（降低方差），这正是我们想要的**平稳又准确**的基线。

---

## 5. PPO 中的 Critic trick：Value Clipping

为了让训练更加稳定，PPO 算法不仅对 Actor（策略）的目标函数进行了裁剪，在很多高效实现中，对 Critic 的损失函数也引入了截断机制（Value Clipping）。

### 截断损失公式

$$L^{VF}(\phi) = \frac{1}{2} \hat{\mathbb{E}}_t \left[ \max \left( (V_\phi(s_t) - V^{\text{target}}_t)^2, \, (V_{\phi_{\text{old}}}(s_t) + \text{clip}(V_\phi(s_t) - V_{\phi_{\text{old}}}(s_t), -\epsilon, \epsilon) - V^{\text{target}}_t)^2 \right) \right]$$

### 为什么要这样做？

在单次数据收集后，我们会对神经网络进行多次迭代（Multiple Epochs）更新。如果 Critic 的参数 $\phi$ 改变得太快，导致新的 $V_\phi(s_t)$ 与刚收集数据时的 $V_{\phi_{\text{old}}}(s_t)$ 偏差过大，就会破坏 GAE 优势估计的准确性，进而拖垮 Actor。

Value Clipping 限制了单个训练批次中 V 值的剧烈跳变，原理与 Actor 的 Clipped Surrogate Objective 类似——取 $\max$ 构造一个**悲观上界**：当值函数移动过远时，不再给优化器"奖励"（允许更小的 loss），从而保证更新保守。

### 代码示例

```python
# Value Clipping 实现
value_pred    = critic(states)
value_clipped = old_values + torch.clamp(value_pred - old_values, -eps, eps)

value_loss_unclipped = (value_pred    - value_target).pow(2)
value_loss_clipped   = (value_clipped - value_target).pow(2)

critic_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
```

---

## 6. Actor 与 Critic 的互促循环

在代码层面，Actor 和 Critic 通常是同时更新的。它们形成了一个精妙的互促循环：

1.  **Actor 负责探索**：产生动作，收集数据，发现哪些状态能拿到高分。

2.  **Critic 负责总结**：观察 Actor 收集的数据，把那些经常能拿到高分的状态打上高 V 值，更新自己对世界的认知。

3.  **Critic 反哺 Actor**：Critic 越来越聪明，计算出更精准、方差更低的优势 $A$。

4.  **Actor 跨步进化**：拿着精准的 $A$，通过 Clipped 目标函数放心地优化策略，产生更好的动作。

---

## 7. 局限性与实践建议

-   **Critic 欠拟合**：如果 Critic 容量太小或训练步数不够，$V(s)$ 会严重不准，导致 GAE 优势估计退化。实践中通常给 Critic 更大的学习率和更多的更新步数。

-   **Critic 过拟合**：在状态空间较小或数据量不足时，Critic 可能过拟合训练数据，导致在新状态上预测偏差大。可以适当减小 Critic 网络容量或加正则化。

-   **Value Clipping 的 $\epsilon$ 选择**：与 Actor 的裁剪 $\epsilon$ 可以不同。有些实现中 Critic 的 $\epsilon$ 设得更大，因为价值函数需要更大的更新自由度。

-   **共享参数 vs 独立网络**：Actor 和 Critic 可以共享底层特征提取器（节省参数，适合视觉输入），也可以完全独立（互不干扰，训练更稳定）。各有权衡。

---

## 8. 总结性比喻：把故事串起来

想象你要组建一个篮球队：

-   **Actor（策略网络）** 是场上球员，负责在每个局面下决定投篮、传球还是突破。

-   **Critic（价值网络）** 是场边的数据分析师，他给每个回合的"局面"打分（比如"这个进攻位置平均赚 1.2 分"）。

-   **GAE + λ-return** 是分析师和实际得分的合作：分析师先给个预判分，然后结合比赛的实际得分一步步修正，得到一个既不太天真也不太狂野的最终评价（优势）。

-   **Critic 训练** 就是分析师不断复盘，把每一局的实际修正后的分数作为教科书，学习校准自己的预判能力，让自己下一场的预判更准。

-   **Value Clipping** 是分析师给自己定的规矩：每次复盘不能改太多，以免一次误判就把之前的经验全推翻。

这样一来，球员（Actor）靠着分析师给出的"相对分数"（优势）来调整概率，既不会因为一场意外大胜就得意忘形，也不会因为一场惨败就一蹶不振。而分析师自己也越来越懂得球队在各种状态下的真实强度。

这个循环不断进行，就是现代 Actor-Critic 方法的精髓。

---

## 参考文献

1.  Schulman, J. et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017. — PPO 论文，包含 Value Clipping 的讨论。

2.  Sutton, R. S. & Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.), Chapter 6 & 12. MIT Press, 2018. — TD 学习和价值函数的系统讲解。

3.  Mnih, V. et al. "Asynchronous Methods for Deep Reinforcement Learning." ICML 2016. — A3C，Actor-Critic 架构的经典实现。

4.  Ilyas, A. et al. "What Are the Implicit Regularization Effects of Deep Reinforcement Learning?" NeurIPS 2018. — Critic 训练中的过拟合分析。
