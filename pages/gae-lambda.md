# 深入 GAE：λ-return 如何在偏差与方差之间找到平衡

> 本文是「强化学习核心概念」系列的第三篇。
>
> - [第一篇：策略梯度定理与 REINFORCE](/policy-gradient)
> - [第二篇：PPO 的 Clipped Surrogate Objective 与 GAE](/PPO-Clip-Surrogate-obj-GAE)

在上一篇中，我们介绍了 PPO 的两大核心技术：Clipped Surrogate Objective 限制策略更新幅度，GAE 提供稳定的优势估计。当时对 GAE 的讨论停留在"把不同时间尺度的优势估计做加权平均"这一直觉层面。本文深入其背后的数学构造——**λ-return**，解释它为什么能在偏差与方差之间提供一个平滑可调的旋钮。

> **TL;DR**：λ-return 把 1 步 TD、2 步 TD、…、蒙特卡洛回报按几何权重 $(1-\lambda)\lambda^{n-1}$ 加权混合。$\lambda$ 越大越偏向真实回报（低偏差高方差），越小越偏向价值估计（高偏差低方差）。GAE 就是 λ-return 减去基线后的优势估计。

---

## 1. λ-return：从"只看一步"到"看完整场"的光谱

想象你要评价时刻 $t$ 的某个动作，未来产生的奖励序列是：$r_{t+1}, r_{t+2}, r_{t+3}, \ldots$。

**蒙特卡洛回报**（discounted return）把未来所有真实奖励累加起来：

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots + \gamma^{T-t-1} r_T$$

这个值无偏，但方差极大——它收集了后面所有步骤的随机波动。

另一个极端是 **TD(0) 目标**（一步自举），只用一步真实奖励，剩下交给价值函数：

$$G_{t:1} = r_{t+1} + \gamma V(s_{t+1})$$

因为 $V(s_{t+1})$ 是近似值，这个目标偏差较大，但方差小——它只依赖下一步的真实奖励，后面全用平均值代替。

### n-步回报：两个极端之间的中间站

我们不一定要走极端。定义 **n-步回报**，用前 $n$ 步真实奖励，第 $n$ 步之后交给价值函数：

$$G_{t:n} = r_{t+1} + \gamma r_{t+2} + \cdots + \gamma^{n-1} r_{t+n} + \gamma^n V(s_{t+n})$$

- $n=1$：就是 TD(0) 目标
- $n \to \infty$（回合结束时价值项消失）：就是蒙特卡洛回报 $G_t$
- 中间的 $n$：在偏差和方差之间各有取舍

### λ-return：把所有 n-步回报加权融合

**λ-return** 的核心想法是：不选某一个特定的 $n$，而是把所有 n-步回报做加权平均，权重由参数 $\lambda \in [0,1]$ 控制：

$$G_t^\lambda = (1-\lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_{t:n}$$

系数 $(1-\lambda)\lambda^{n-1}$ 是一个几何分布的权重，确保所有权重之和为 1。直觉上，$\lambda$ 控制了权重衰减的速度：$\lambda$ 越大，高 $n$（长程）的权重衰减越慢，估计越偏向蒙特卡洛；$\lambda$ 越小，权重快速集中到 $n=1$（短程），估计越偏向 TD(0)。

把它展开（并在回合结束时让价值项消失），可以得到等效的**递推形式**（也是 GAE 中优势估计的数学来源）：

$$G_t^\lambda = r_{t+1} + \gamma \left[ (1-\lambda) V(s_{t+1}) + \lambda G_{t+1}^\lambda \right]$$

这个式子很优美：$\lambda$ 直接决定了在多大程度上依赖真实样本（$G_{t+1}^\lambda$）还是依赖价值估计（$V(s_{t+1})$）。

### 直觉比喻：给电影情节打分

你回忆一场电影，想给某个情节打分：

-   **λ=0**：你只看紧接的下一帧画面，然后让影评人（价值函数）替你脑补后面的感受——偏差大，但不受后续具体情节影响（低方差）。

-   **λ=1**：你非得把电影看完，完全根据随后的全部真实剧情来评价——感觉很准（无偏），但容易被后面的离奇剧情带跑，导致对开头的评价飘忽不定（高方差）。

-   **中间 λ**：你融合当下和未来的一段，既相信一部分真实经历，也谨慎地引用专家的平均意见。

---

## 2. 偏差-方差权衡：为什么 λ 能调节？

在统计估计中，任何对未知量的估计都面临两个错误来源：

-   **偏差（Bias）**：估计值的期望偏离真实值的程度。用一个简陋的模型（比如不准确的价值函数），就会产生系统性偏差。

-   **方差（Variance）**：估计值随不同样本随机波动的程度。用太多真实样本会让估计七上八下。

在我们的回报估计中，三者各居一隅：

| 估计方法 | 公式 | 偏差 | 方差 | 依赖 $V(s)$ |
|:---|:---|:---:|:---:|:---:|
| 蒙特卡洛 | $G_t = \sum \gamma^k r_{t+1+k}$ | 无 | 高 | 不依赖 |
| TD(0) | $r_{t+1} + \gamma V(s_{t+1})$ | 高 | 低 | 完全依赖 |
| λ-return | $(1-\lambda)\sum \lambda^{n-1} G_{t:n}$ | 可调 | 可调 | 部分依赖 |

参数 $\lambda$ 直接控制权重：$\lambda$ 越大，权重越向真实多步奖励倾斜，偏差越小、方差越大；$\lambda$ 越小，越依赖价值估计，偏差越大、方差越小。

这在数学上形成了**偏差-方差权衡的连续谱**。选择 $\lambda$ 并非越大越好或越小越好，而是一个工程调试问题：

-   **价值函数不准确时**（训练初期）：高 $\lambda$ 可以减少偏差，但会注入大量方差。

-   **价值函数训练较好时**（训练后期）：适当降低 $\lambda$ 可以极大压低方差，让学习更稳定快速。

### 实践中的超参数选择

常用的默认值是 $\lambda = 0.95$（配合 $\gamma = 0.99$），此时有效视野约为 $\frac{1}{1-\lambda} = 20$ 步。一些经验法则：

| 场景 | 建议 $\lambda$ | 原因 |
|:---|:---:|:---|
| 训练初期，Critic 不准 | 0.97~0.99 | 偏向真实回报，减少偏差 |
| 训练后期，Critic 收敛 | 0.9~0.95 | 偏向价值估计，压低方差 |
| 稀疏奖励 | 0.95~0.97 | 需要多步信号才能传播 |
| 密集奖励 | 0.9~0.95 | 单步信号已足够 |

---

## 3. 与 GAE 的联系

GAE 本质上是 λ-return 在**优势函数估计**上的应用。

优势函数定义为 $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$，衡量某个动作比平均水平好多少。如果用 λ-return 来估计回报，再减去基线 $V(s_t)$，就得到 GAE 优势估计：

$$\hat{A}_t^{GAE(\lambda)} = G_t^\lambda - V(s_t)$$

经过代数变形，就是我们上一篇中见过的形式：

$$\hat{A}_t^{GAE(\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$$

其中 $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$ 是 TD 误差。

因此，$\lambda$ 在优势估计中扮演了与在 λ-return 中完全相同的权衡角色：

| $\lambda$ | GAE 等效形式 | 特性 |
|:---:|:---|:---|
| 0 | $\delta_t$（1 步 TD 残差） | 高偏差，低方差 |
| 0.95 | 多步加权（常用） | 中偏差，中方差 |
| 1 | $G_t - V(s_t)$（MC 减基线） | 无偏差，高方差 |

### 代码示例

GAE 的计算可以用一个简洁的逆序循环实现：

```python
def compute_gae(rewards, values, gamma=0.99, lam=0.95):
    """计算 GAE 优势估计"""
    adv = torch.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0.0                       # 回合结束，无后续价值
        else:
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        last_gae = delta + gamma * lam * last_gae   # 递推: A_t = δ_t + γλ·A_{t+1}
        adv[t] = last_gae
    return adv
```

核心就是递推公式 $\hat{A}_t = \delta_t + \gamma\lambda \cdot \hat{A}_{t+1}$，从轨迹末尾向前累积。

---

## 4. 局限性与边界

λ-return 和 GAE 虽然优雅，但并非万能：

-   **依赖 Critic 质量**：如果价值网络严重欠拟合，即使 $\lambda=1$（退化为 MC）也可能因为基线 $V(s_t)$ 不准而效果不佳；反之 $\lambda$ 太小又会被差的 $V$ 带偏。

-   **最优 $\lambda$ 任务相关**：没有 universally optimal 的取值，需要根据奖励密度、环境随机性等因素调试。

-   **Off-policy 场景需要修正**：λ-return 的标准形式假设 on-policy。在 off-policy 设置下（如经验回放），需要配合重要性采样或 Retrace($\lambda$) 等修正方法，否则会引入额外偏差。

-   **截断近似**：实际实现中无法计算无限步求和，通常在固定窗口或回合结束时截断，引入微小近似误差。

---

## 5. 如何形象地记住这套关系？

总结成一个故事：你是一个评论家，需要为一部连续剧的每一集打分。

-   你可以每集看完后立刻凭感觉打分（1 步 TD），快速稳定，但可能因为不了解后续伏笔而判断失误（偏差）。

-   你也可以等全剧终了再回过头，根据所有集数的完整印象重新打分（蒙特卡洛），完美无偏，但等得太久、评价波动也大。

-   更好的方法是：你允许自己往前看一段（比如看 $\frac{1}{1-\lambda}$ 集），部分根据后续真实发展，部分根据长期追剧的经验（价值函数）来平衡，这就是 **λ-return**。

-   如果你想评价"这一集相较于平均水准有多好"（优势），就减去你对整部剧的平均评价，这就是 **GAE**。

-   $\lambda$ 这个小滑块，让你在"快速稳定但可能偏颇"与"绝对公允但大起大落"之间平滑移动。

在强化学习里，这种可调节性至关重要，因为它让我们能根据任务特性和训练阶段动态调整估计策略，最终让训练既准确又稳定。[下一篇](/value-function-critic)我们将深入**价值函数与 Critic 训练**，看看那个"替你脑补后面感受的影评人"本身是如何被训练出来的。

---

## 参考文献

1.  Sutton, R. S. & Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.), Chapter 12. MIT Press, 2018. — λ-return 的系统讲解。

2.  Schulman, J. et al. "High-Dimensional Continuous Control Using Generalized Advantage Estimation." ICLR 2016. — GAE 的原始论文。

3.  Kearns, M. & Singh, S. "Bias-Variance Error Bounds for Temporal Difference Estimates." ICML 2000. — TD 估计中偏差-方差权衡的理论分析。

4.  Munos, R. et al. "Safe and Efficient Off-policy Reinforcement Learning." NeurIPS 2016. — Retrace($\lambda$)，off-policy 场景下的 λ-return 修正。
