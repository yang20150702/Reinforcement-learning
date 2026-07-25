# 策略梯度定理与 REINFORCE：一切策略方法的基石

> 本文是「强化学习核心概念」系列的第一篇。
>
> - [第二篇：PPO 的 Clipped Surrogate Objective 与 GAE](/PPO-Clip-Surrogate-obj-GAE)
> - [第三篇：λ-return 与偏差-方差权衡](/gae-lambda)
> - [第四篇：价值函数与 Critic 训练](/value-function-critic)

我们将用"费曼学习法"的风格，像教给一个完全不懂的朋友那样，把**策略梯度定理**和 **REINFORCE 算法**讲清楚。讲解会包含直觉类比、核心推导和具体做法——先建立图像，再写公式。

> **TL;DR**：策略梯度定理通过对数导数技巧，让梯度表达式中的环境动力学和状态分布导数自然消去，最终只需"策略的分值函数 × 回报"。REINFORCE 是该定理的最直接实现：跑一条完整轨迹，用实际回报加权每个动作的梯度，然后更新参数。后续的 Actor-Critic、PPO 都在此基础上改进方差和稳定性。

---

## 1. 把问题画出来：什么是策略优化？

想象你在玩一个游戏，你是一个**智能体**（Agent）。游戏里有**状态**（比如屏幕上的画面），你会做出**动作**（上、下、左、右）。做完动作后，游戏给你一个**奖励**，然后跳到下一个状态。你的目标是：**找到一套行为准则，让总奖励最大**。

这套行为准则叫做**策略**（Policy），记作 $\pi$。它告诉你：在状态 $s$ 下，应该以多大的概率选择动作 $a$，写成 $\pi(a|s)$。我们一般用随机策略（输出概率分布），因为探索很重要。

深度强化学习中，用一个神经网络表示策略，参数记作 $\theta$，所以策略写成 $\pi_\theta(a|s)$。我们要调整 $\theta$，让策略越来越好。

---

## 2. 优化目标：最大化期望总回报

我们需要一个"好"的标准。这个标准就是**期望总回报**：

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \right]$$

先理解公式里的三个要素。

**轨迹 $\tau$**：智能体从开始到结束玩一局，产生一条时间序列：

$$\tau = (s_0, a_0, r_1, s_1, a_1, r_2, \dots, s_T)$$

其中 $s_t$ 是状态，$a_t$ 是动作，$r_{t+1}$ 是执行 $a_t$ 后环境反馈的即时奖励。

**回报 $R(\tau)$**：一条轨迹的总回报是沿途所有奖励的折扣累加：

$$R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_{t+1}$$

其中 $\gamma \in [0, 1]$ 是**折扣因子**，决定了我们多在乎长远利益。$\gamma$ 越小越短视，越接近 1 越重视未来。

**轨迹的概率 $P(\tau|\theta)$**：既然策略 $\pi_\theta(a|s)$ 是随机的，环境转移 $P(s_{t+1}|s_t, a_t)$ 也是随机的，最终生成那条轨迹也是随机的。产生特定轨迹 $\tau$ 的概率为：

$$P(\tau|\theta) = \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t|s_t) \, P(s_{t+1}|s_t, a_t)$$

其中 $\rho_0(s_0)$ 是初始状态分布，$P(s_{t+1}|s_t, a_t)$ 是环境状态转移概率——我们不掌握它，但暂时没关系。

将期望展开为积分形式：

$$J(\theta) = \int P(\tau|\theta) \, R(\tau) \, d\tau$$

我们想通过梯度上升来最大化 $J(\theta)$：$\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)$。**问题变成了：怎么算这个梯度 $\nabla_\theta J(\theta)$？**

这就是策略梯度定理要解决的事。

---

## 3. 策略梯度定理：从困境到破局

> 策略梯度定理解决了"在不知道环境状态转移概率的情况下，如何计算目标函数关于策略参数的梯度"这一难题。

### 3.1 核心困境：两道拦路虎

乍一看，$\nabla_\theta J(\theta) = \nabla_\theta \int P(\tau|\theta) R(\tau) d\tau$ 似乎可以直接把梯度挪到积分号里面。但仔细一想，这里有两道难以逾越的障碍：

**障碍一：轨迹概率包含未知的环境动力学。**

$P(\tau|\theta)$ 中乘有环境转移概率 $P(s_{t+1}|s_t, a_t)$，而我们在 model-free 设定下根本不知道这个函数的解析形式，更谈不上对它求导。这就像你想计算改变摸奖箱里奖券比例对平均奖金的影响，但奖箱的内部机械结构对你是个黑盒。

**障碍二：状态分布本身也依赖于 $\theta$。**

即使换个角度，把期望写成按状态-动作对展开的形式 $J(\theta) = \mathbb{E}_{s \sim d^\pi, a \sim \pi_\theta}[Q^\pi(s,a)]$，状态分布 $d^\pi(s)$（即策略 $\pi_\theta$ 下访问各状态的频率）本身也受 $\theta$ 影响。对 $J(\theta)$ 求导似乎需要对 $d^\pi(s)$ 求导，而 $d^\pi(s)$ 是通过环境动力学从 $\pi_\theta$ 间接决定的，求导路径极其复杂甚至不可行。

**策略梯度定理要解决的核心问题就是：在 model-free 设定下，能否找到一个 $\nabla_\theta J(\theta)$ 的表达式，既不需要环境动力学，也不需要对状态分布 $d^\pi(s)$ 求导？**

答案是肯定的，而且推导出奇地简洁。关键工具是一个看似平凡的数学恒等式。

### 3.2 关键工具：对数导数技巧

**对数导数技巧**（Log-Derivative Trick），也叫似然比技巧或 REINFORCE 技巧 [1, 2]。核心观察是：对任何正函数 $f(\theta)$，有

$$\nabla_\theta f(\theta) = f(\theta) \cdot \nabla_\theta \log f(\theta)$$

因为 $\nabla \log f = \frac{\nabla f}{f}$。这个变换的妙处在于：把"对概率求导"转化成"概率 × 对对数概率求导"，从而可以把梯度挪进期望符号内部——因为多出的那个 $f(\theta)$ 正好是期望里的概率权重。

应用到轨迹概率上：

$$\nabla_\theta P(\tau|\theta) = P(\tau|\theta) \cdot \nabla_\theta \log P(\tau|\theta)$$

### 3.3 推导：环境动力学如何消失

对轨迹概率取对数：

$$\log P(\tau|\theta) = \log \rho_0(s_0) + \sum_{t=0}^{T-1} \left[ \log \pi_\theta(a_t|s_t) + \log P(s_{t+1}|s_t, a_t) \right]$$

对 $\theta$ 求导：$\log \rho_0(s_0)$ 和 $\log P(s_{t+1}|s_t, a_t)$ 都不含 $\theta$，求导为零——**未知的转移概率在取对数后变成了加法项，求导时直接消失了。** 剩下的只有策略本身：

$$\nabla_\theta \log P(\tau|\theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t|s_t)$$

### 3.4 定理成形

现在把对数导数技巧代回期望梯度：

$$\begin{aligned}
\nabla_\theta J(\theta) &= \nabla_\theta \int P(\tau|\theta) \, R(\tau) \, d\tau \\
&= \int \nabla_\theta P(\tau|\theta) \, R(\tau) \, d\tau \\
&= \int P(\tau|\theta) \, \nabla_\theta \log P(\tau|\theta) \, R(\tau) \, d\tau \\
&= \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t|s_t) \right]
\end{aligned}$$

这就是**策略梯度定理**（轨迹形式）[1]：

$$\boxed{\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t|s_t) \, R(\tau) \right]}$$

### 3.5 定理解决了什么？

回顾 3.1 节的两道障碍，定理给出的回答是：

-   **障碍一（环境未知）**：对 $\log P(\tau|\theta)$ 求导时，转移概率项消失，梯度只依赖策略 $\pi_\theta$ 和回报 $R(\tau)$——**完全不需要环境模型**。

-   **障碍二（状态分布不可导）**：梯度的最终形式是一个关于轨迹的期望，可以直接用采样估计——**完全不需要对 $d^\pi(s)$ 求导**。

定理的深刻之处在于：状态分布 $d^\pi(s)$ 确实依赖于 $\theta$，但这个依赖通过对数导数技巧被"吸收"进了期望符号里，不需要显式计算。这正是策略梯度定理被誉为策略方法的"基石"的原因 [1, 3]。

### 3.6 因果性改进：用 $G_t$ 替代 $R(\tau)$

上面的公式中，每个动作 $a_t$ 都乘以整条轨迹的回报 $R(\tau)$。但直觉上，时刻 $t$ 的动作只影响 $t$ 之后的奖励，不应为 $t$ 之前的奖励负责。

可以严格证明 [1]：由于 $a_t$ 不影响 $t$ 时刻之前的奖励，将 $R(\tau)$ 替换为从时刻 $t$ 开始的**回报** $G_t$ 不改变期望梯度：

$$G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_{k+1}$$

改进后的公式（这也是实践中最常用的形式）：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t|s_t) \, G_t \right]$$

这个替换既符合因果性，又显著降低了方差（去掉了无关的噪声项）。**直觉**：如果某个动作带来了高回报 $G_t$，就增大它的对数概率；如果回报低，就减小它的概率。

### 3.7 等价的 $Q^\pi$ 形式

策略梯度定理还有一种更紧凑的形式，用动作价值函数 $Q^\pi(s,a)$ 和状态分布 $d^\pi(s)$ 表示 [1, 3]：

$$\nabla_\theta J(\theta) = \mathbb{E}_{s \sim d^\pi, \, a \sim \pi_\theta} \left[ \nabla_\theta \log \pi_\theta(a|s) \, Q^\pi(s,a) \right]$$

-   $d^\pi(s)$：策略 $\pi_\theta$ 下的状态访问分布（注意：出现在期望的下标里，**不需要对它求导**）

-   $Q^\pi(s,a)$：在状态 $s$ 下采取动作 $a$ 后的期望累积回报

-   $\nabla_\theta \log \pi_\theta(a|s)$：**分值函数**（Score Function），指明如何调整 $\theta$ 以增加选择 $a$ 的概率

轨迹形式和 $Q^\pi$ 形式是等价的，只是表达粒度不同——前者按整条轨迹展开，后者按状态-动作对展开。两种形式的共同点是：**梯度只需要策略的分值函数和某种回报度量，环境和状态分布的导数完全不出现在公式中。**

---

## 4. REINFORCE 算法：用实际样本替代期望

REINFORCE 算法是策略梯度定理的最直接实现。上面的公式里还有期望 $\mathbb{E}_{\tau}$，实际中我们不知道所有轨迹的分布。**蒙特卡洛方法**说：跑一条完整的轨迹，用这条样本的梯度来近似真实梯度 [1, 2]。具体来说，智能体与环境交互完整地玩完一个回合，用该回合实际得到的折扣累积回报 $G_t$ 来近似替代 $Q^\pi(s, a)$。

### 算法步骤

1.  **初始化**：随机初始化策略参数 $\theta$（比如一个神经网络）。

2.  **重复**：
    -   用当前策略 $\pi_\theta$ 与环境交互，产生一条完整轨迹 $\tau = (s_0, a_0, r_1, \dots, s_T)$。
    -   对轨迹中每个时间步 $t = 0, 1, \dots, T-1$：
        -   计算回报 $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_{k+1}$
        -   计算梯度估计 $\nabla_\theta \log \pi_\theta(a_t|s_t) \, G_t$
    -   梯度上升更新参数：

$$\theta \leftarrow \theta + \alpha \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t|s_t) \, G_t$$

3.  不断循环，策略会逐渐倾向于选择带来更高回报的动作。

### 损失函数视角

实现时，通常最小化负的"加权对数似然"，然后做反向传播：

$$\text{Loss} = -\sum_{t=0}^{T-1} \log \pi_\theta(a_t|s_t) \, G_t$$

### 代码示例

以下是 REINFORCE 的最小化 PyTorch 实现：

```python
import torch
import torch.nn as nn

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, s):
        return self.net(s)

def reinforce(env, policy, optimizer, gamma=0.99, episodes=1000):
    for ep in range(episodes):
        # 1. 采样一条完整轨迹
        state = env.reset()
        log_probs, rewards = [], []
        done = False
        while not done:
            probs = policy(torch.FloatTensor(state))
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            state, reward, done, _ = env.step(action.item())
            rewards.append(reward)

        # 2. 计算每步的回报 G_t（逆序递推）
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)  # 归一化降方差

        # 3. 计算损失并更新（Loss = -Σ log π(a|s) · G_t）
        loss = -(torch.stack(log_probs) * returns).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

> **注意**：代码中的 `returns` 归一化是一种工程技巧，等价于使用一个简易的 baseline，能显著降低方差。严格的理论推导在后续系列中展开。

---

## 5. 用比喻锁定理解

**比喻：教练训练球员**

-   球员就是**策略** $\pi_\theta$，他的"大脑参数"是 $\theta$。

-   一场比赛是一条**轨迹** $\tau$，最终比分差就是总回报 $R(\tau)$。

-   每个时刻的回报 $G_t$ 是"从这次触球到比赛结束的表现"。

-   教练在赛后看录像：每次球员做了一个动作（传球、射门），如果从那之后到比赛结束表现很好（$G_t$ 高），教练就说"这个动作以后多做！"——增大该动作的概率。如果之后表现差，就减小概率。

-   REINFORCE 是等**整场比赛结束**后才回头评价每个动作，所以是**蒙特卡洛**式：无偏，但方差大。

---

## 6. 优缺点及改进方向

### REINFORCE 的优点

-   **直接优化目标**：直接对策略进行参数化，无需间接通过价值函数推导动作，收敛性更有保障。

-   **支持连续动作空间**：策略网络可以输出高斯分布的均值和方差，轻松处理连续控制任务，而基于价值的方法（如 DQN）在连续空间中难以枚举所有动作。

-   **能学习随机策略**：在某些博弈（如剪刀石头布）或部分可观测（POMDP）环境中，最优策略本身是随机的，策略梯度天然支持，而基于价值的方法难以处理。

-   **不需要环境模型**（model-free）：梯度只需策略的分值函数和回报，完全不依赖环境动力学。

### REINFORCE 的缺点

-   **高方差**（High Variance）：$G_t$ 依赖于整条轨迹的随机采样，不同轨迹之间回报可能差异巨大，导致梯度估计方差极高，训练不稳定，收敛缓慢。

-   **需要完整轨迹**：必须等回合结束（episodic）才能计算 $G_t$，不适合无限连续任务。

-   **样本利用率低**：属于 on-policy 方法，采样的轨迹用完一次就必须丢弃，无法重复利用。

### 如何改进

- **引入基准线（Baseline）**：把 $G_t$ 换成 $G_t - b(s_t)$，比如用价值函数 $V(s_t)$ 做基线。这不改变期望梯度（因为 $\mathbb{E}[\nabla \log \pi \cdot b(s)] = 0$），但显著降低方差。这就引向了 **Actor-Critic** 方法 [1]。
- **使用优势函数** $A(s,a) = Q(s,a) - V(s)$ 替代回报，进一步降低方差。
- **限制更新幅度**：TRPO [4]、PPO [5] 等算法通过信任域或裁剪机制限制策略更新步长，解决训练不稳定和策略崩塌问题。

---

## 7. 公式速查表

| 名称 | 公式 | 用途 |
|:---|:---|:---|
| 目标函数 | $J(\theta) = \mathbb{E}_\tau[R(\tau)]$ | 定义"好"的标准 |
| 轨迹概率 | $P(\tau\|\theta) = \rho_0 \prod \pi_\theta \, P$ | 期望展开的基础 |
| 对数导数技巧 | $\nabla f = f \cdot \nabla \log f$ | 把梯度移进期望 |
| 策略梯度定理 | $\nabla J = \mathbb{E}[\sum \nabla \log \pi \cdot R(\tau)]$ | 核心公式 |
| 因果形式 | $\nabla J = \mathbb{E}[\sum \nabla \log \pi \cdot G_t]$ | 降低方差 |
| $Q^\pi$ 形式 | $\nabla J = \mathbb{E}_{s,a}[\nabla \log \pi \cdot Q^\pi(s,a)]$ | 紧凑表达 |
| REINFORCE 更新 | $\theta \leftarrow \theta + \alpha \sum \nabla \log \pi \cdot G_t$ | 实践算法 |
| REINFORCE 损失 | $L = -\sum \log \pi \cdot G_t$ | 代码实现 |

---

## 总结

策略梯度定理解决了一个看似无解的问题：**在不知道环境模型、也无法对状态分布求导的情况下，如何计算期望回报对策略参数的梯度？** 它的回答是——通过对数导数技巧，让环境和状态分布的导数自然消去，梯度只需策略的分值函数 $\nabla_\theta \log \pi_\theta(a|s)$ 和某种回报度量。

策略梯度定理告诉我们梯度应该沿着“高回报动作的对数概率升高”的方向。

REINFORCE 就是这个定理最朴素的实现：跑一条真实轨迹，用回报加权每个动作的梯度，然后更新参数——就像赛后回看录像，根据最终表现来奖励或惩罚每一次决策。它简单、无偏，但方差大、样本效率低。

后续的改进沿着两条主线展开：**降低方差**（基线 → 优势函数 → GAE）和**稳定更新**（TRPO → PPO）。[下一篇](/PPO-Clip-Surrogate-obj-GAE)我们将深入 PPO 的两大核心技术——Clipped Surrogate Objective 与 GAE，看看现代强化学习如何在 REINFORCE 的基础上实现稳定又高效的训练。

---

## 参考文献

1.  Sutton, R. S., & Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press, 2018. Chapter 13: Policy Gradient Methods. http://incompleteideas.net/book/RLbook2020.pdf

2.  Williams, R. J. *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. Machine Learning, 8(3-4), 229–256, 1992. https://link.springer.com/article/10.1007/BF00992696

3.  Silver, D., Lever, G., Heess, N., Degris, T., Wierstra, D., & Riedmiller, M. *Deterministic Policy Gradient Algorithms*. ICML, 2014. http://proceedings.mlr.press/v32/silver14.html

4.  Schulman, J., Levine, S., Moritz, P., Jordan, M., & Abbeel, P. *Trust Region Policy Optimization*. ICML, 2015. http://proceedings.mlr.press/v37/schulman15.html

5.  Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347
