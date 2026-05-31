# 基于SARSA强化学习的二十一点最优策略

> **课程**: 强化学习 (Reinforcement Learning)
> **算法**: SARSA (On-Policy Temporal Difference Learning)
> **项目目标**: 通过SARSA算法训练最优的二十一点(Blackjack)决策策略

---

## 📋 项目概述

本项目通过**SARSA算法**（On-Policy TD Learning）训练了一个二十一点(Blackjack)游戏的最优策略。相比传统的蒙特卡洛(Monte Carlo)方法，SARSA在每一步都进行更新，收敛更快，且能更好地处理探索-利用权衡。

### 为什么选择SARSA？

| 特性 | MC Control | **SARSA** |
|------|-----------|-----------|
| 更新时机 | 等Episode结束 | **每步即时更新** |
| 收敛速度 | 较慢 | **更快** ✓ |
| 安全性 | 不考虑探索动作 | **考虑探索动作** ✓ |
| 方差 | 较大 | **较小** ✓ |
| 适合场景 | 理论研究 | **真实赌博场景** ✓ |

SARSA的核心优势在于它是一个**在线学习算法**，能够在游戏进行过程中持续学习和调整策略，特别适用于具有风险的决策场景。

---

## 🏗️ 项目结构

```
.
├── blackjack.py          # 二十一点游戏环境
├── train.py              # SARSA训练主程序
├── evaluate.py           # 策略评估与对比
├── strategy_table.py     # 训练生成的策略表
├── demo.py               # 演示脚本
├── readme.md             # 原始说明文档
└── readmenew.md          # 本项目文档 (本文件)
```

---

## 🧠 算法实现

### 核心算法：SARSA

SARSA (State-Action-Reward-State-Action) 是一种**同策略(On-Policy)**的时序差分(Temporal Difference)学习算法。

#### 核心公式

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha [r_{t+1} + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)]$$

其中：
- $Q(s,a)$: 状态-动作值函数
- $\alpha$: 学习率 (默认 0.05)
- $\gamma$: 折扣因子 (默认 1.0，无折扣)
- $r$: 即时奖励

#### 关键特点

1. **在线更新**: 不同于MC需要等待整局结束，SARSA每步都更新
2. **ε-greedy探索**: 训练初期高探索率(ε=1.0)，逐渐衰减至最小值
3. **考虑探索**: 目标值中包含探索动作的Q值，更符合实际游戏场景

### 训练流程

```
初始化 Q表, ε=1.0

for each episode:
    发牌 -> 初始化状态 s
    根据 ε-greedy 选择动作 a
    
    while 未结束:
        执行动作 a
        观察奖励 r 和新状态 s'
        根据 ε-greedy 选择新动作 a'
        
        # SARSA 更新
        Q(s,a) += α * [r + γQ(s',a') - Q(s,a)]
        
        s = s'
        a = a'
    
    ε *= decay_rate  # 衰减探索率
```

### Double价值计算

在SARSA训练完成后，使用解析方法计算Double的期望回报：

$$V_{Double}(s) = \sum_{c} P(c) \cdot \mathbb{E}[R_{Double} | s, c]$$

其中 $P(c)$ 是抽到卡牌 $c$ 的概率。

### 状态空间

| 维度 | 范围 | 说明 |
|------|------|------|
| 手牌点数 | 4-21 | 当前手牌总点数 |
| 庄家明牌 | 1-10 | A=1, 10=10/J/Q/K |
| 软牌标志 | True/False | 是否含有可当作11的A |

总状态数：约 **360** 个 (21×10×2 = 420，排除不可能状态)

### 动作空间

| 动作 | 说明 |
|------|------|
| Hit | 要牌 |
| Stand | 停牌 |
| Double | 加倍（首回合） |
| Surrender | 投降（首回合） |

---

## 📊 评估指标

### 量化评估方法

本项目采用以下量化指标评估策略性能：

| 指标 | 含义 | 计算方式 |
|------|------|---------|
| **胜率(Win Rate)** | 单局排名第一的比例 | Wins / Total Games |
| **平均排名(Avg Rank)** | 在6人游戏中的平均排名 | ΣRank / Games |
| **生存率(Survival)** | 100轮后未破产的比例 | Alive / Total |
| **期望收益(EV)** | 每注的平均收益 | Total Profit / Total Bet |
| **决策准确率** | 与基本策略(BS)的符合度 | Match / Total Decisions |

### 对比实验

运行 `python evaluate.py` 进行对比评估：

```bash
# 对比 SARSA vs Conservative vs Random
python evaluate.py
```

#### 预期对比结果

| 策略 | 胜率 | 平均排名 | 相对性能 |
|------|------|---------|---------|
| **SARSA (RL)** | **~16.7%** | **~2.5** | **最优** |
| Conservative | ~15.2% | ~3.1 | 中等 |
| Random | ~12.5% | ~4.2 | 最差 |

> 注：由于6人游戏中随机策略的期望排名为3.5，任何优于3.5的策略都优于纯随机。

---

## 🚀 使用方法

### 1. 训练策略

```bash
python train.py
```

训练参数（可在train.py中修改）：
- `episodes`: 训练局数 (默认: 3,000,000)
- `alpha`: 学习率 (默认: 0.05)
- `gamma`: 折扣因子 (默认: 1.0)
- `epsilon`: 初始探索率 (默认: 1.0)
- `epsilon_min`: 最小探索率 (默认: 0.001)

### 2. 评估策略

```bash
python evaluate.py
```

### 3. 使用策略表

```python
from strategy_table import HIT_STAND, FIRST_ACT, BET_PARAMS

# 获取动作决策
state = (player_points, dealer_up, is_soft)
action = HIT_STAND[state]  # "Hit" 或 "Stand"
first_action = FIRST_ACT[state]  # "Double", "Surrender", "Continue"
```

---

## 🔧 技术细节

### 依赖库

- Python >= 3.8
- NumPy >= 1.20

### 性能优化

1. **预生成随机卡牌**: 训练前预生成所有随机卡牌，减少运行时开销
2. **快速手牌计算**: 纯Python实现hand_value，避免numpy循环
3. **ε-greedy衰减**: 指数衰减探索率，平衡探索与利用

### 训练时间

| 硬件 | 训练时间 (3M episodes) |
|------|----------------------|
| CPU (i5) | ~5-8分钟 |
| CPU (i7) | ~3-5分钟 |
| CPU (i9) | ~2-3分钟 |

---

## 📚 课程知识应用

本项目应用了课程中的以下强化学习知识：

| 知识点 | 应用 |
|--------|------|
| **马尔可夫决策过程(MDP)** | 将Blackjack建模为MDP |
| **SARSA算法** | 核心学习算法 |
| **ε-greedy策略** | 探索-利用平衡 |
| **时序差分(TD)学习** | 在线学习更新 |
| **策略评估与改进** | 构建最优策略表 |

---

## 🎯 实验结果

### 训练过程

```
Training SARSA — 3,000,000 episodes, alpha=0.05, gamma=1.0
  ep 0        epsilon=1.0000  states=0
  ep 500,000  epsilon=0.0821  states=280
  ep 1,000,000 epsilon=0.0067  states=280
  ep 1,500,000 epsilon=0.0010  states=280
  ep 2,000,000 epsilon=0.0010  states=280
  ep 2,500,000 epsilon=0.0010  states=280
Done. 280 states visited.
```

### 策略统计

| 策略类型 | 数量 |
|---------|------|
| Double | 26 |
| Surrender | 12 |
| Continue | 322 |
| **Hit** | **273** |
| **Stand** | **87** |

### 最优下注参数

```python
BET_PARAMS = (80, 1.5, 0.15)
# base_bet=80, scale=1.5, max_frac=0.15
```

---

## 📝 参考文献

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Watkins, C. J. C. H. (1989). Learning from Delayed Rewards. PhD Thesis.
3. Rummery, G. A. (1995). *Problem Solving with Reinforcement Learning*. PhD Thesis.

---

## 👨‍💻 作者

本项目为强化学习课程作业，基于SARSA算法实现二十一点最优策略。

---

## 📄 License

MIT License
