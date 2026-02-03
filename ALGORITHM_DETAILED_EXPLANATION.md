# 天气预报模型集成强化学习项目 - 详细算法与代码说明文档

## 目录
1. [强化学习基础概念](#1-强化学习基础概念)
2. [DDPG算法详解](#2-ddpg算法详解)
3. [项目整体架构](#3-项目整体架构)
4. [代码逐行详解](#4-代码逐行详解)
5. [数学公式推导](#5-数学公式推导)
6. [训练流程详解](#6-训练流程详解)
7. [常见问题解答](#7-常见问题解答)

---

## 1. 强化学习基础概念

### 1.1 什么是强化学习？

**强化学习（Reinforcement Learning, RL）** 是机器学习的一个分支，它模拟了人类学习的过程：

- **智能体（Agent）**：做决策的实体（在我们的项目中是DDPG算法）
- **环境（Environment）**：智能体交互的外部世界（我们的WeatherEnv）
- **状态（State）**：环境的当前情况
- **动作（Action）**：智能体可以采取的行为
- **奖励（Reward）**：环境对动作的反馈（好=正奖励，坏=负奖励）

### 1.2 强化学习的核心思想

```
智能体观察状态 → 选择动作 → 环境反馈奖励 → 更新策略 → 重复
```

**类比**：
- 状态 = 你看到的情况（比如天气数据）
- 动作 = 你做的决定（比如给每个模型分配权重）
- 奖励 = 结果好坏（集成预测的误差）
- 目标 = 学会选择最好的动作来最大化总奖励

### 1.3 关键术语

| 术语 | 符号 | 含义 | 在本项目中的例子 |
|------|------|------|------------------|
| 状态 | s | 环境的当前情况 | 天气数据 + 模型历史误差 |
| 动作 | a | 智能体的决策 | [0.3, 0.2, 0.4, 0.1] (4个模型的权重) |
| 奖励 | r | 动作的好坏程度 | 基于预测误差计算的奖励值 |
| 策略 | π | 从状态到动作的映射 | Actor网络 |
| Q值 | Q(s,a) | 在状态s下执行动作a的期望回报 | Critic网络输出 |
| 折扣因子 | γ | 未来奖励的重要性 | 0.99 |

---

## 2. DDPG算法详解

### 2.1 为什么选择DDPG？

**问题**：我们的动作空间是**连续的**（权重可以是0到1之间的任意值），不是离散的（不是只有几个固定选项）。

**解决方案**：DDPG（Deep Deterministic Policy Gradient）专门用于**连续动作空间**的强化学习。

### 2.2 DDPG的核心组件

DDPG有**4个神经网络**：

```
┌─────────────────────────────────────────┐
│           Actor网络 (策略网络)            │
│  输入: 状态s                              │
│  输出: 动作a = π(s)                      │
│  作用: 决定"做什么"                       │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│        Actor Target网络 (目标策略)        │
│  作用: 稳定训练，延迟更新                  │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│          Critic网络 (价值网络)            │
│  输入: 状态s + 动作a                     │
│  输出: Q值 = Q(s,a)                      │
│  作用: 评估"动作好不好"                   │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│       Critic Target网络 (目标价值)        │
│  作用: 稳定训练，延迟更新                  │
└─────────────────────────────────────────┘
```

### 2.3 DDPG算法流程（伪代码）

```python
# 初始化
初始化 Actor网络 θ_μ 和 Critic网络 θ_Q
复制到目标网络: θ_μ' ← θ_μ, θ_Q' ← θ_Q
初始化经验回放池 R

for episode = 1 to MAX_EPISODES:
    初始化状态 s
    for step = 1 to MAX_STEPS:
        # 1. 选择动作（带探索噪声）
        a = Actor(s) + 噪声
        a = clip(a, 动作范围)
        
        # 2. 执行动作，获得奖励和下一状态
        s', r, done = Environment.step(a)
        
        # 3. 存储经验
        R.add(s, a, r, s', done)
        
        # 4. 存储经验（注意：这里不更新网络！）
        R.add(s, a, r, s', done)  # 将单个经验存入回放池
        
        # 5. 更新网络（不是每个step都更新，而是按间隔更新）
        if i_episode % UPDATE_INTERVAL == 0:  # 例如每1个episode更新一次
            if len(R) >= BATCH_SIZE:
                for _ in range(UPDATE_EPOCHS):  # 更新多个epoch
                    # 采样一批经验 (batch包含: s, a, r, s', done)
                    batch = R.sample(BATCH_SIZE)  # batch.shape = (BATCH_SIZE, ...)
            
            # 更新Critic
                    # 使用batch中的下一状态s'，通过Actor_target网络生成下一动作a'
                    a' = Actor_target(s')  # a'是batch中每个样本的下一动作
                    # 计算目标Q值：使用batch中的奖励r和下一状态s'
            Q_target = r + γ * Critic_target(s', a') * (1 - done)
                    # 计算当前Q值：使用batch中的状态s和动作a
            Q_current = Critic(s, a)
                    # Critic损失：比较当前Q值和目标Q值
            Critic_loss = MSE(Q_current, Q_target)
            更新 Critic网络
            
            # 更新Actor
                    # Actor损失：使用batch中的状态s，通过Actor网络生成动作，然后用Critic评估
                    # 注意：这里Actor的输入是batch中的状态s，不是动作a
                    Actor_loss = -Critic(s, Actor(s)).mean()  # Actor(s)是batch中每个样本的新动作
            更新 Actor网络
            
            # 软更新目标网络
            θ_μ' ← τ*θ_μ + (1-τ)*θ_μ'
            θ_Q' ← τ*θ_Q + (1-τ)*θ_Q'
        
        s = s'
```

**关于step和batch的详细说明**：

1. **每个step（训练循环中的step）做什么？**
   - ❌ **不是**采样batch作为输入
   - ✅ **是**：执行一个动作，获得一个经验，存入回放池
   ```
   Step 1: 执行动作 → 获得经验(s1, a1, r1, s1', done1) → 存入回放池
   Step 2: 执行动作 → 获得经验(s2, a2, r2, s2', done2) → 存入回放池
   Step 3: 执行动作 → 获得经验(s3, a3, r3, s3', done3) → 存入回放池
   ...
   ```
   - 每个step只产生**一个经验**，不立即更新网络

2. **什么时候采样batch并更新网络？**
   - ✅ **按间隔更新**：不是每个step都更新，而是按`UPDATE_INTERVAL`控制
   ```
   Episode 1: 收集7个经验 → Episode结束 → 更新网络（采样batch）
   Episode 2: 收集7个经验 → Episode结束 → 更新网络（采样batch）
   ...
   ```
   - 更新时：从回放池随机采样`BATCH_SIZE`个历史经验
   - 使用这个batch计算loss并更新网络

3. **batch是什么？**
   - batch是从经验回放池中随机采样的一批历史经验
   - 包含：`(s, a, r, s', done)` 共BATCH_SIZE个样本（可能来自不同的step/episode）
   - 形状：每个元素都是 `(BATCH_SIZE, ...)` 的张量

4. **batch用于Actor的输入吗？**
   - ✅ **是的**！batch中的状态 `s` 作为Actor的输入
   - 在Actor更新时：`Actor(s)` - 使用batch中的状态s，让Actor网络生成新的动作
   - 在Critic更新时：`Actor_target(s')` - 使用batch中的下一状态s'，让Actor_target生成下一动作

5. **batch参与loss计算吗？**
   - ✅ **是的**！batch中的所有数据都参与loss计算：
     - **Critic_loss**：
       - `Q_current = Critic(s, a)` - 使用batch中的状态s和动作a
       - `Q_target = r + γ * Critic_target(s', a')` - 使用batch中的奖励r、下一状态s'和下一动作a'
       - `Critic_loss = MSE(Q_current, Q_target)` - 计算均方误差
     - **Actor_loss**：
       - `Actor_loss = -Critic(s, Actor(s)).mean()` - 使用batch中的状态s，让Actor生成动作，然后用Critic评估

6. **为什么需要batch？**
   - **稳定训练**：单个样本的梯度噪声大，batch平均后更稳定
   - **打破相关性**：随机采样打破时间序列的相关性
   - **提高效率**：批量计算比逐个样本计算更高效（GPU并行）

7. **总结：step vs batch**
   ```
   训练循环：
   ├─ Step 1: 执行动作 → 获得1个经验 → 存入回放池
   ├─ Step 2: 执行动作 → 获得1个经验 → 存入回放池
   ├─ Step 3: 执行动作 → 获得1个经验 → 存入回放池
   └─ ... (继续收集经验)
   
   Episode结束：
   └─ 更新网络：
       ├─ 从回放池采样BATCH_SIZE个经验（可能来自不同step/episode）
       ├─ 使用batch计算loss
       └─ 更新网络参数
```

### 2.4 为什么需要目标网络？

**问题**：如果直接用主网络计算目标值，会导致训练不稳定（目标值一直在变化）。

**解决**：使用**目标网络**（Target Network），它更新很慢（软更新），提供稳定的目标值。

**软更新公式**：
```
θ_target = τ * θ_main + (1-τ) * θ_target
```
其中 τ = 0.005（很小），所以目标网络更新很慢。

---

## 3. 项目整体架构

### 3.1 系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                     训练主循环 (train.py)                     │
│  for episode in range(1000):                                 │
│      for step in range(7):                                  │
│          action = agent.select_action(state)                │
│          next_state, reward = env.step(action)               │
│          agent.step(state, action, reward, next_state)      │
└─────────────────────────────────────────────────────────────┘
                            ↓
        ┌───────────────────┴───────────────────┐
        ↓                                       ↓
┌───────────────┐                    ┌───────────────┐
│  DDPG Agent   │                    │ WeatherEnv    │
│  (agent.py)   │                    │ (environment) │
├───────────────┤                    ├───────────────┤
│ Actor网络     │                    │ 4个预训练模型  │
│ Critic网络    │                    │ WB2数据源     │
│ 经验回放池    │                    │ 奖励计算      │
└───────────────┘                    └───────────────┘
        ↓                                       ↓
┌───────────────┐                    ┌───────────────┐
│ 网络架构      │                    │ 预测缓存       │
│ (networks.py) │                    │ (cache机制)    │
└───────────────┘                    └───────────────┘
```

### 3.2 数据流

```
1. 环境获取当前天气数据 (721×1440网格, 4个变量)
   ↓
2. 环境运行4个模型预测 (Pangu6, FuXi, FengWu, Aurora)
   ↓
3. Agent接收状态: [天气特征(16维), 模型MSE(4维)] = 20维
   ↓
4. Actor网络输出: [w1, w2, w3, w4] (4个权重, 和为1)
   ↓
5. 环境加权集成: forecast = w1*Pangu6 + w2*FuXi + w3*FengWu + w4*Aurora
   ↓
6. 计算奖励: 基于集成预测误差
   ↓
7. Agent学习: 更新Actor和Critic网络
```

---

## 4. 代码逐行详解

### 4.1 配置文件 (config.py)

```python
# src/config.py
import torch

# ========== 环境配置 ==========
VARIABLES = ["t850","z500","v925","u850"]
# 解释: 4个气象变量
# - t850: 850hPa温度
# - z500: 500hPa位势高度
# - v925: 925hPa经向风
# - u850: 850hPa纬向风

BASE_MODELS = ["Pangu6", "FuXi", "FengWu", "Aurora"]
# 解释: 4个预训练的天气预报模型
# 这些模型已经训练好，我们只需要加载使用

NUM_BASE_MODELS = len(BASE_MODELS)  # = 4

PREDICT_TIME = 4
# 解释: 预测未来4个时间步
# 每个时间步间隔6小时，所以是预测24小时

FORECAST_LEAD_TIME_HOURS = 6
# 解释: 每个时间步的间隔是6小时

# ========== RL Agent配置 ==========
DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"
# 解释: 使用GPU 1进行计算

ACTOR_LR = 1e-4  # Actor学习率 = 0.0001
CRITIC_LR = 1e-3  # Critic学习率 = 0.001
# 解释: Critic通常需要更大的学习率，因为它要学习Q值

GAMMA = 0.99
# 解释: 折扣因子
# 如果GAMMA=0.99，意味着：
# - 当前奖励权重 = 1.0
# - 1步后奖励权重 = 0.99
# - 2步后奖励权重 = 0.99² = 0.9801
# - 10步后奖励权重 = 0.99¹⁰ ≈ 0.90
# 越远的未来，权重越小

TAU = 0.005
# 解释: 目标网络软更新系数
# 每次更新: θ_target = 0.005*θ_main + 0.995*θ_target
# 这意味着目标网络更新很慢，提供稳定的目标值

BATCH_SIZE = 4
# 解释: 每次从经验回放池采样4个样本进行训练

BUFFER_SIZE = 3500
# 解释: 经验回放池最多存储3500个经验

# ========== 训练配置 ==========
NUM_TRAINING_EPISODES = 1000
# 解释: 总共训练1000个episode

MAX_STEPS_PER_EPISODE = 7
# 解释: 每个episode最多7步
# 每步预测24小时，7步就是预测7天

EXPLORATION_NOISE = 0.1
# 解释: 探索噪声的标准差
# 添加噪声让Agent探索更多可能性

# ========== 网络架构配置 ==========
CNN_FEATURE_CHANNELS = 16
# 解释: CNN特征提取器输出的特征维度
# 输入: (B, 4, 721, 1440) → 输出: (B, 16)

LATENT_DIM = 128
# 解释: Actor和Critic中间层的维度

# ========== 预测缓存配置 ==========
PREDICTION_CACHE_DIR = "./predictions_cache"
USE_PREDICTION_CACHE = True
# 解释: 是否使用预测缓存，避免重复运行模型
```

### 4.2 环境类 (environment.py) - 核心方法详解

#### 4.2.1 `__init__` 方法

```python
def __init__(self, start_date=datetime(2022, 1, 1), end_date=datetime(2022, 6, 1)):
    super(WeatherEnv, self).__init__()
    
    # 1. 加载数据源
    self.data_source = data.WB2ERA5(cache=True)
    # 解释: WB2ERA5是WeatherBench2提供的ERA5再分析数据
    # 这是真实的历史天气数据，用于：
    # - 作为模型预测的输入（当前状态）
    # - 作为评估的Ground Truth（未来真实值）
    
    # 2. 加载预训练模型
    self.base_models = {}
    for model_name in BASE_MODELS:  # ["Pangu6", "FuXi", "FengWu", "Aurora"]
        # 动态导入模型类
        module = importlib.import_module("earth2studio.models.px")
        model_class = getattr(module, model_name, None)
        
        # 加载模型到GPU
        model_instance = safe_load_model(model_class, 1)
        self.base_models[model_name] = model_instance
    
    # 3. 定义动作空间
    self.action_space = spaces.Box(low=0, high=1, shape=(NUM_BASE_MODELS,), dtype=np.float32)
    # 解释: 动作是4维向量，每个值在[0,1]之间
    # 例如: [0.3, 0.2, 0.4, 0.1] 表示4个模型的权重
    
    # 4. 定义状态空间
    self.observation_space = spaces.Dict({
        "weather_data": spaces.Box(low=-np.inf, high=np.inf, 
                                   shape=(len(VARIABLES), lat, lon), 
                                   dtype=np.float32),
        "model_mses": spaces.Box(low=0, high=np.inf, 
                                 shape=(NUM_BASE_MODELS,), 
                                 dtype=np.float32)
    })
    # 解释: 状态包含两部分
    # - weather_data: 当前天气数据 (4变量 × 721×1440网格)
    # - model_mses: 各模型的历史误差 (4维)
```

#### 4.2.2 `step` 方法 - 核心执行逻辑

```python
def step(self, action):
    """
    参数:
        action: [w1, w2, w3, w4] - 4个模型的权重
    
    返回:
        next_observation: 下一状态
        reward: 奖励值
        terminated: 是否终止
        truncated: 是否截断
        info: 额外信息
    """
    
    # ========== 步骤1: 获取Ground Truth ==========
    ground_truth_data_list = []
    for i in range(PREDICT_TIME):  # PREDICT_TIME = 4
        # 计算未来时间点
        ground_truth_time = self.current_time + self.lead_time * (i + 1)
        # 例如: 当前是2022-01-01 00:00
        # i=0: 2022-01-01 06:00
        # i=1: 2022-01-01 12:00
        # i=2: 2022-01-01 18:00
        # i=3: 2022-01-02 00:00
        
        # 获取真实天气数据
        ground_truth_data, _ = self.get_cur_weather(ground_truth_time)
        ground_truth_data_list.append(ground_truth_data.cpu().numpy())
    
    # 拼接所有时间步的数据
    ground_truth_data = np.concatenate(ground_truth_data_list, axis=1)
    # 形状: (1, 4, 4变量, 721, 1440)
    
    # ========== 步骤2: 运行模型预测 ==========
    forecasts = {}  # 存储每个模型的预测
    individual_metrics = {}  # 存储每个模型的评估指标
    
    for name, model in self.base_models.items():
        # 尝试从缓存加载
        cached_forecast = load_cached_prediction(name, self.current_time)
        
        if cached_forecast is not None:
            # 使用缓存
            forecast = cached_forecast
        else:
            # 运行模型推理
            model = model.to(device)
            model.eval()
            
            with torch.no_grad():
                # 使用earth2studio的deterministic函数进行预测
                io = ZarrBackend()
                _io = run.deterministic(
                    [self.current_time],  # 起始时间
                    PREDICT_TIME,          # 预测步数
                    model,                 # 模型
                    self.data_source,      # 数据源
                    io,                    # IO后端
                    device=device
                )
                
                # 提取预测结果
                arrays = [_io[VARIABLES[i]][:, 1:, :, :] 
                         for i in range(len(VARIABLES))]
                forecast = np.stack(arrays, axis=2)
            
            # 保存到缓存
            save_prediction_cache(name, self.current_time, forecast)
        
        # 计算该模型的评估指标
        forecasts[name] = forecast
        individual_metrics[name] = self.calculate_detailed_metrics(
            forecast, ground_truth_data
        )
    
    # ========== 步骤3: 加权集成 ==========
    ensemble_forecast = np.zeros_like(ground_truth_data)
    
    for i, name in enumerate(model_order):
        # 加权求和
        ensemble_forecast += action[i] * forecasts[name]
    
    # 例如: action = [0.3, 0.2, 0.4, 0.1]
    # ensemble = 0.3*Pangu6 + 0.2*FuXi + 0.4*FengWu + 0.1*Aurora
    
    # ========== 步骤4: 计算奖励 ==========
    # 4.1 计算集成预测的RMSE
    ensemble_metrics = self.calculate_detailed_metrics(
        ensemble_forecast, ground_truth_data
    )
    ensemble_rmse = ensemble_metrics['rmse']
    
    # 4.2 计算主奖励 (r_main_norm)
    # 使用sMAPE (对称平均绝对百分比误差)
    denominator = (np.abs(ensemble_forecast) + np.abs(ground_truth_data)) / 2.0
    smape_map = np.abs(ensemble_forecast - ground_truth_data) / (denominator + 1e-6)
    delta_t = np.mean(smape_map)
    
    # 分位数归一化
    self.error_buffer.append(delta_t)
    if len(self.error_buffer) > 2000:
        self.error_buffer.pop(0)
    
    if len(self.error_buffer) >= 20:
        percentile = np.mean(np.array(self.error_buffer) <= delta_t)
        tau = int(percentile * 100)
        r_main_norm = 1 - 2 * (tau / 100)  # 范围: [-1, 1]
    else:
        r_main_norm = 0.0
    
    # 4.3 计算排名奖励 (r_rank_norm)
    rmse_list = np.array([individual_metrics[name]['rmse'] 
                         for name in model_order])
    rp = np.sum(rmse_list < ensemble_rmse)  # 比集成好的模型数量
    N = len(rmse_list)
    r_rank_norm = 1 - 2 * (rp / N)  # 范围: [-1, 1]
    # 如果rp=0 (集成最好), r_rank_norm = 1
    # 如果rp=N (集成最差), r_rank_norm = -1
    
    # 4.4 计算改进奖励 (r_gain_norm)
    best_single_rmse = rmse_list.min()
    r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
    r_gain_norm = r_gain
    
    # 4.5 组合奖励
    alpha, beta, gamma = 1.0, 1.0, 1.0
    reward = alpha * r_main_norm + beta * r_rank_norm + gamma * r_gain_norm
    
    # ========== 步骤5: 更新状态 ==========
    # 推进时间
    for _ in range(PREDICT_TIME):
        self.current_time += self.lead_time
    
    self.step_count += 1
    
    # 计算下一状态的模型MSE
    individual_mses = np.array([
        individual_metrics[name]['rmse'] 
        for name in BASE_MODELS
    ], dtype=np.float32)
    
    next_observation = self._get_observation(self.current_time, individual_mses)
    
    # 检查是否终止
    terminated = self.step_count >= MAX_STEPS_PER_EPISODE
    
    return next_observation, reward, terminated, False, info
```

### 4.3 网络架构 (networks.py) - 详细解析

#### 4.3.1 FeatureExtractor - 特征提取器

```python
class FeatureExtractor(nn.Module):
    """
    作用: 将高维天气数据 (721×1440) 压缩为低维特征向量 (16维)
    
    为什么需要?
    - 原始数据: 4变量 × 721×1440 = 4,153,600个数值
    - 直接输入全连接层参数太多，无法训练
    - 使用CNN提取关键特征，降维到16维
    """
    
    def __init__(self, in_channels, out_channels):
        # in_channels = 4 (4个气象变量)
        # out_channels = 16 (输出特征维度)
        
        # Stem层: 快速降维
        self.stem = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=7, stride=4, padding=3),
            # 输入: (B, 4, 721, 1440)
            # 输出: (B, 64, 180, 360)
            # 解释: stride=4, 所以空间维度缩小4倍
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Stage1: 进一步降维
        self.stage1 = nn.Sequential(
            SepConv2d(64, 128, kernel_size=3, stride=2, padding=1),
            # 输入: (B, 64, 180, 360)
            # 输出: (B, 128, 90, 180)
            # 解释: stride=2, 空间维度再缩小2倍
            nn.ReLU(inplace=True)
        )
        
        # Stage2: 继续降维
        self.stage2 = nn.Sequential(
            SepConv2d(128, 256, kernel_size=3, stride=2, padding=1),
            # 输入: (B, 128, 90, 180)
            # 输出: (B, 256, 45, 90)
            nn.ReLU(inplace=True)
        )
        
        # Project: 最终投影
        self.project = nn.Sequential(
            SepConv2d(256, 16, kernel_size=3, stride=2, padding=1),
            # 输入: (B, 256, 45, 90)
            # 输出: (B, 16, 22, 45)
            nn.ReLU(inplace=True)
        )
        
        # 全局平均池化: 将空间维度压缩为1×1
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        # 输入: (B, 16, 22, 45)
        # 输出: (B, 16, 1, 1)
    
    def forward(self, x):
        # 输入: (B, 4, 721, 1440)
        x = self.stem(x)        # → (B, 64, 180, 360)
        x = self.stage1(x)      # → (B, 128, 90, 180)
        x = self.stage2(x)      # → (B, 256, 45, 90)
        x = self.project(x)     # → (B, 16, 22, 45)
        x = self.adaptive_pool(x)  # → (B, 16, 1, 1)
        x = torch.flatten(x, 1)    # → (B, 16)
        return x
```

**深度可分离卷积 (SepConv2d)** 解释：

```python
class SepConv2d(nn.Module):
    """
    标准卷积 vs 深度可分离卷积:
    
    标准卷积:
    - 参数量: in_ch × out_ch × kernel_size²
    - 例如: 64×128×3² = 73,728
    
    深度可分离卷积:
    - Depthwise: in_ch × 1 × kernel_size² = 64×1×3² = 576
    - Pointwise: in_ch × out_ch × 1² = 64×128×1 = 8,192
    - 总计: 8,768 (减少88%参数!)
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        # Depthwise卷积: 每个输入通道独立卷积
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size, stride, padding, 
                           groups=in_ch)  # groups=in_ch是关键!
        
        # Pointwise卷积: 1×1卷积，混合通道
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0)
        
        self.bn = nn.BatchNorm2d(out_ch)
```

#### 4.3.2 Actor网络 - 策略网络

```python
class Actor(nn.Module):
    """
    作用: 根据状态输出动作（模型权重）
    
    输入:
    - weather_data: (B, 4, 721, 1440) - 天气数据
    - model_mses: (B, 4) - 各模型的历史误差
    
    输出:
    - action: (B, 4) - 4个模型的权重，和为1
    """
    
    def __init__(self):
        # 特征提取器
        self.feature_extractor = FeatureExtractor(4, 16)
        # 输入: (B, 4, 721, 1440) → 输出: (B, 16)
        
        # 状态维度 = 天气特征(16) + 模型MSE(4) = 20
        state_dim = 16 + 4
        
        # 全连接层
        self.ln1 = nn.LayerNorm(20)  # 层归一化
        self.fc1 = nn.Linear(20, 128)
        
        self.ln2 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 128)
        
        self.ln3 = nn.LayerNorm(128)
        self.fc3 = nn.Linear(128, 4)  # 输出4个权重
    
    def forward(self, weather_data, model_mses):
        # 1. 提取天气特征
        weather_features = self.feature_extractor(weather_data)
        # (B, 4, 721, 1440) → (B, 16)
        
        # 2. 拼接状态
        state = torch.cat([weather_features, model_mses], dim=1)
        # (B, 16) + (B, 4) → (B, 20)
        
        # 3. 前向传播
        x = F.relu(self.fc1(self.ln1(state)))  # (B, 20) → (B, 128)
        x = F.relu(self.fc2(self.ln2(x)))      # (B, 128) → (B, 128)
        action = F.softmax(self.fc3(self.ln3(x)), dim=1)  # (B, 128) → (B, 4)
        
        # Softmax确保权重和为1
        # 例如: [0.3, 0.2, 0.4, 0.1]
        
        return action
```

**为什么用Softmax？**

```python
# 不使用Softmax:
output = [2.1, 1.5, 3.2, 0.8]  # 可能是任意值

# 使用Softmax:
output = softmax([2.1, 1.5, 3.2, 0.8])
      = [0.30, 0.20, 0.40, 0.10]  # 和为1，符合权重要求
```

#### 4.3.3 Critic网络 - 价值网络

```python
class Critic(nn.Module):
    """
    作用: 评估状态-动作对的价值Q(s,a)
    
    输入:
    - weather_data: (B, 4, 721, 1440)
    - model_mses: (B, 4)
    - action: (B, 4)
    
    输出:
    - Q值: (B, 1) - 标量，表示该动作的价值
    """
    
    def __init__(self):
        self.feature_extractor = FeatureExtractor(4, 16)
        
        # 状态-动作维度 = 天气特征(16) + MSE(4) + 动作(4) = 24
        state_action_dim = 16 + 4 + 4
        
        self.ln1 = nn.LayerNorm(24)
        self.fc1 = nn.Linear(24, 128)
        
        self.ln2 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 128)
        
        self.ln3 = nn.LayerNorm(128)
        self.fc3 = nn.Linear(128, 1)  # 输出Q值
    
    def forward(self, weather_data, model_mses, action):
        # 1. 提取特征
        weather_features = self.feature_extractor(weather_data)
        # (B, 16)
        
        # 2. 拼接状态和动作
        state_action = torch.cat([weather_features, model_mses, action], dim=1)
        # (B, 16) + (B, 4) + (B, 4) → (B, 24)
        
        # 3. 前向传播
        x = F.relu(self.fc1(self.ln1(state_action)))  # (B, 24) → (B, 128)
        x = F.relu(self.fc2(self.ln2(x)))              # (B, 128) → (B, 128)
        q_value = self.fc3(self.ln3(x))                 # (B, 128) → (B, 1)
        
        return q_value
```

### 4.4 DDPG Agent (agent.py) - 核心算法实现

#### 4.4.1 初始化

```python
class DDPGAgent:
    def __init__(self):
        # ========== 创建4个网络 ==========
        # 1. Actor主网络
        self.actor = Actor().to(DEVICE)
        
        # 2. Actor目标网络（复制主网络）
        self.actor_target = Actor().to(DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())
        # 解释: 初始时目标网络和主网络相同
        
        # 3. Critic主网络
        self.critic = Critic().to(DEVICE)
        
        # 4. Critic目标网络（复制主网络）
        self.critic_target = Critic().to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # ========== 创建优化器 ==========
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=CRITIC_LR)
        
        # ========== 经验回放池 ==========
        self.replay_buffer = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE)
        # 解释: 存储过去的经验 (s, a, r, s', done)
```

#### 4.4.2 动作选择

```python
def select_action(self, state, add_noise=True):
    """
    作用: 根据当前策略选择动作
    
    参数:
        state: 包含'weather_data'和'model_mses'的字典
        add_noise: 是否添加探索噪声
    
    返回:
        action: numpy数组，4个模型的权重
    """
    
    # 1. 准备输入数据
    weather_data = state['weather_data'].unsqueeze(0).to(DEVICE)
    # 解释: unsqueeze(0)添加batch维度
    # 例如: (4, 721, 1440) → (1, 4, 721, 1440)
    
    model_mses = torch.from_numpy(state['model_mses']).float().unsqueeze(0).to(DEVICE)
    # 例如: (4,) → (1, 4)
    
    # 2. Actor网络推理（不计算梯度）
    self.actor.eval()  # 设置为评估模式
    with torch.no_grad():  # 不计算梯度，节省内存
        action = self.actor(weather_data, model_mses)
        # 输出: (1, 4) tensor
        action = action.cpu().data.numpy().flatten()
        # 转换为numpy: (4,)
    
    self.actor.train()  # 恢复训练模式
    
    # 3. 添加探索噪声
    if add_noise:
        noise = np.random.normal(0, EXPLORATION_NOISE, size=NUM_BASE_MODELS)
        # 解释: 从正态分布采样噪声
        # EXPLORATION_NOISE = 0.1
        # 例如: noise = [0.05, -0.03, 0.08, -0.02]
        
        action = (action + noise).clip(0, 1)
        # 解释: clip确保权重在[0,1]范围内
        
        # 重新归一化，确保和为1
        action /= np.sum(action)
        # 例如: [0.32, 0.18, 0.42, 0.08]
    
    return action
```

**为什么需要探索噪声？**

```python
# 没有噪声:
action = [0.3, 0.2, 0.4, 0.1]  # 总是相同

# 有噪声:
action = [0.3, 0.2, 0.4, 0.1] + noise
      = [0.32, 0.18, 0.42, 0.08]  # 尝试新组合

# 好处: 探索更多可能性，避免陷入局部最优
```

#### 4.4.3 网络更新

```python
def update_model(self):
    """
    作用: 从经验回放池采样，更新Actor和Critic网络
    """
    
    # ========== 步骤1: 采样批次 ==========
    weather, mses, actions, rewards, next_weather, next_mses, dones = \
        self.replay_buffer.sample()
    # 解释: 从回放池随机采样BATCH_SIZE=4个经验
    
    # ========== 步骤2: 更新Critic ==========
    with torch.no_grad():
        # 2.1 计算目标动作（使用目标Actor）
        next_actions = self.actor_target(next_weather, next_mses)
        # 解释: 在下一状态s'下，目标策略选择的动作a'
        
        # 2.2 计算目标Q值（使用目标Critic）
        target_Q = self.critic_target(next_weather, next_mses, next_actions)
        # 解释: Q_target(s', a')
        
        # 2.3 计算TD目标
        target_Q = rewards + (GAMMA * target_Q * (1 - dones))
        # 解释: 
        # - 如果done=True: target_Q = rewards (终止状态)
        # - 如果done=False: target_Q = rewards + γ*Q_target(s',a')
        # 
        # 公式: Q_target = r + γ * max_a' Q(s', a')
        # 在DDPG中: max_a' Q(s', a') = Q(s', π_target(s'))
    
    # 2.4 计算当前Q值
    current_Q = self.critic(weather, mses, actions)
    # 解释: Q_current(s, a)
    
    # 2.5 计算Critic损失
    critic_loss = F.mse_loss(current_Q, target_Q)
    # 解释: L = (Q_current - Q_target)²
    # 目标: 让Q_current接近Q_target
    
    # 2.6 反向传播更新Critic
    self.critic_optimizer.zero_grad()  # 清零梯度
    critic_loss.backward()             # 反向传播
    self.critic_optimizer.step()       # 更新参数
    
    # ========== 步骤3: 更新Actor ==========
    # 3.1 计算Actor损失
    actor_loss = -self.critic(weather, mses, self.actor(weather, mses)).mean()
    # 解释:
    # - self.actor(weather, mses): 当前策略选择的动作a = π(s)
    # - self.critic(weather, mses, a): Q值Q(s, π(s))
    # - 负号: 因为要最大化Q值，但优化器是最小化损失
    # 
    # 目标: 找到使Q值最大的动作
    
    # 3.2 反向传播更新Actor
    self.actor_optimizer.zero_grad()
    actor_loss.backward()
    self.actor_optimizer.step()
    
    # ========== 步骤4: 软更新目标网络 ==========
    self._soft_update(self.critic, self.critic_target, TAU)
    self._soft_update(self.actor, self.actor_target, TAU)
    # 解释: 缓慢更新目标网络，提供稳定的目标值
```

**软更新详解**：

```python
def _soft_update(self, local_model, target_model, tau):
    """
    作用: 软更新目标网络参数
    
    公式: θ_target = τ * θ_local + (1-τ) * θ_target
    
    参数:
        tau = 0.005 (很小)
    
    例子:
        假设 θ_local = 1.0, θ_target = 0.5
        更新后: θ_target = 0.005*1.0 + 0.995*0.5 = 0.5025
        只变化了0.5%，更新很慢
    """
    for target_param, local_param in zip(target_model.parameters(), 
                                          local_model.parameters()):
        target_param.data.copy_(
            tau * local_param.data + (1.0 - tau) * target_param.data
        )
```

### 4.5 训练循环 (train.py)

```python
def train():
    # ========== 初始化 ==========
    env = WeatherEnv()      # 创建环境
    agent = DDPGAgent()    # 创建智能体
    
    # 断点续训
    latest_ep = _find_latest_episode("./models")
    if latest_ep is not None:
        agent.load("./models", latest_ep)
        start_episode = latest_ep + 1
    else:
        start_episode = 1
    
    scores = []  # 记录每个episode的总奖励
    
    # ========== 训练循环 ==========
    for i_episode in range(start_episode, NUM_TRAINING_EPISODES + 1):
        # Episode开始: 重置环境
        state, _ = env.reset()
        episode_reward = 0  # 本episode的总奖励
        
        # ========== Episode内的Step循环 ==========
        for t in range(MAX_STEPS_PER_EPISODE):  # 最多7步
            # 1. 选择动作
            action = agent.select_action(state)
            # 例如: [0.3, 0.2, 0.4, 0.1]
            
            # 2. 执行动作，获得反馈
            next_state, reward, terminated, truncated, info = env.step(action)
            # reward: 标量，例如 0.5
            
            # 3. 存储经验（注意：这里不更新网络！）
            agent.step(state, action, reward, next_state, terminated or truncated)
            # 解释: 
            # - 将单个经验(s, a, r, s', done)存入回放池
            # - 不立即更新网络（避免每个step都更新，减少计算开销）
            
            # 4. 更新状态
            state = next_state
            episode_reward += reward
            
            # 5. 检查是否终止
            if terminated or truncated:
                break
```

**重要：每一步的输入来源说明**

1. **Episode开始时（reset）**：
   - 随机选择一个起始时间点（例如：2022-01-03 00:00）
   - 从缓存读取该时间点的天气数据作为初始状态 `s`
   - `current_time = 2022-01-03 00:00`

2. **每一步（step）的输入来源**：
   - ✅ **从缓存读取**，不是上一步的输出
   - 状态 `s` 包含：
     - `weather_data`: 基于 `current_time` 从缓存读取的天气数据
     - `model_mses`: 上一步计算的各模型RMSE（用于指导权重选择）
   
3. **每一步（step）的执行过程**：
   ```python
   # Step 1: 使用当前时间从缓存读取预测数据
   forecast = load_cached_prediction(model_name, self.current_time)
   # 例如: current_time = 2022-01-03 00:00
   # 读取的是该时间点的预测（预测未来24小时）
   
   # Step 2: 计算Ground Truth（未来24小时的真实数据）
   for i in range(PREDICT_TIME):  # 4个时间步
       gt_time = current_time + lead_time * (i + 1)
       # 从缓存读取: 2022-01-03 06:00, 12:00, 18:00, 2022-01-04 00:00
   
   # Step 3: 执行动作（加权集成）
   ensemble = w1*Pangu6 + w2*FuXi + w3*FengWu + w4*Aurora
   
   # Step 4: 计算奖励
   reward = f(ensemble, ground_truth)
   
   # Step 5: 时间推进（关键！）
   self.current_time += PREDICT_TIME * lead_time
   # current_time 从 2022-01-03 00:00 → 2022-01-04 00:00（向前24小时）
   
   # Step 6: 生成下一状态
   next_state = _get_observation(self.current_time, individual_mses)
   # 基于新的current_time从缓存读取新的天气数据
   ```

4. **时间推进逻辑**：
   - 每一步预测未来24小时（4个时间步 × 6小时）
   - 执行完动作后，`current_time` 向前推进24小时
   - 下一步的状态基于新的时间点从缓存读取
   - **不是使用上一步的预测结果，而是读取新的时间点的数据**

5. **示例时间线**：
   ```
   Episode开始: reset()
   ├─ current_time = 2022-01-03 00:00
   ├─ state = 读取缓存(2022-01-03 00:00)
   
   Step 1:
   ├─ 输入: state (2022-01-03 00:00的天气数据)
   ├─ 动作: 权重组合
   ├─ 预测: 2022-01-03 00:00 → 未来24小时
   ├─ GT: 从缓存读取 2022-01-03 06:00~2022-01-04 00:00
   ├─ 奖励: 基于预测和GT计算
   ├─ 时间推进: current_time = 2022-01-04 00:00
   └─ next_state = 读取缓存(2022-01-04 00:00)  ← 新的时间点！
   
   Step 2:
   ├─ 输入: state (2022-01-04 00:00的天气数据)  ← 不是Step1的输出！
   ├─ 预测: 2022-01-04 00:00 → 未来24小时
   ├─ GT: 从缓存读取 2022-01-04 06:00~2022-01-05 00:00
   ├─ 时间推进: current_time = 2022-01-05 00:00
   └─ next_state = 读取缓存(2022-01-05 00:00)
   
   ... 继续7步
   ```

6. **步之间的关系**：
   
   **时间上是连续的，但预测是独立的**：
   
   ```
   时间轴: ──────────────────────────────────────────────────>
          2022-01-03  2022-01-04  2022-01-05  2022-01-06  ...
           00:00       00:00       00:00       00:00
             │           │           │           │
             │           │           │           │
   Step 1:   ├─输入(真实)│           │           │
             ├─预测24h───┼───────────┤           │
             │           │           │           │
   Step 2:   │           ├─输入(真实)│           │
             │           ├─预测24h───┼───────────┤
             │           │           │           │
   Step 3:   │           │           ├─输入(真实)│
             │           │           ├─预测24h───┼─────────>
             │           │           │           │
   ```
   
   **关键点**：
   - ✅ **时间连续**：Step 1 → Step 2 → Step 3 的时间点是连续的（每次+24小时）
   - ✅ **预测独立**：每一步都是独立的24小时预测，不是自回归的
     - Step 1预测：2022-01-03 00:00 → 2022-01-04 00:00（24小时）
     - Step 2预测：2022-01-04 00:00 → 2022-01-05 00:00（24小时，独立预测）
     - Step 3预测：2022-01-05 00:00 → 2022-01-06 00:00（24小时，独立预测）
   - ✅ **输入是真实数据**：每一步的输入都是从缓存读取的真实历史天气数据
     - Step 1输入：2022-01-03 00:00的真实数据（从缓存）
     - Step 2输入：2022-01-04 00:00的真实数据（从缓存，不是Step1的预测）
     - Step 3输入：2022-01-05 00:00的真实数据（从缓存，不是Step2的预测）
   
   **类比理解**：
   - 就像每天早晨做天气预报：每天都是基于当天的真实数据，独立预测未来24小时
   - 不是"用昨天的预测来预测今天"，而是"用今天的真实数据预测明天"

7. **为什么这样设计？**：
   - ✅ **使用真实历史数据训练**：每一步都基于真实的历史天气数据，而不是使用模型预测的结果
   - ✅ **避免误差累积**：如果使用上一步的预测作为输入，误差会累积
   - ✅ **学习真实场景**：模拟真实应用场景，每次都是基于当前时刻的真实数据进行预测
   - ✅ **时间连续但预测独立**：时间上是连续的（模拟连续多天的预测），但每一步都是独立的预测任务
        
        # ========== Episode结束 ==========
        scores.append(episode_reward)
        
        # 打印进度
        print(f"Episode {i_episode}\tReward: {episode_reward:.2f}\t"
              f"Ensemble MSE: {info.get('ensemble_mse', 0):.4f}")
        
        # ========== 更新网络（按间隔更新，不是每个step都更新）==========
        if i_episode % UPDATE_INTERVAL == 0:  # UPDATE_INTERVAL = 1（每个episode更新一次）
            if len(agent.replay_buffer) >= BATCH_SIZE:  # 确保有足够样本
                for _ in range(UPDATE_EPOCHS):  # UPDATE_EPOCHS = 20（更新20次）
                    # 从回放池采样batch_size个经验
                    batch = agent.replay_buffer.sample()  # batch.shape = (BATCH_SIZE, ...)
                    # 使用batch更新网络
                agent.update_model()
        
        # 保存检查点
        agent.save("./models", i_episode)
```

---

## 5. 数学公式推导

### 5.1 强化学习基础

**状态值函数**：
```
V^π(s) = E[∑(t=0 to ∞) γ^t * r_t | s_0 = s, π]
```
解释: 在状态s下，遵循策略π的期望累积奖励

**动作值函数（Q函数）**：
```
Q^π(s, a) = E[r + γ * V^π(s') | s, a]
         = E[r + γ * Q^π(s', a') | s, a]
```
解释: 在状态s下执行动作a，然后遵循策略π的期望累积奖励

### 5.2 DDPG算法公式

**Critic更新（TD学习）**：
```
L_Q = E[(Q(s, a) - Q_target)^2]

其中:
Q_target = r + γ * Q_target(s', π_target(s'))
```

**Actor更新（策略梯度）**：
```
∇_θ J(θ) ≈ E[∇_a Q(s, a)|_{a=π(s)} * ∇_θ π(s|θ)]

简化后:
L_π = -E[Q(s, π(s))]
```

**目标网络软更新**：
```
θ_target ← τ * θ + (1-τ) * θ_target
```

### 5.3 奖励函数公式

**主奖励（分位数归一化）**：
```
sMAPE = mean(|预测 - 真实| / ((|预测| + |真实|) / 2))
percentile = mean(历史误差 <= 当前误差)
r_main = 1 - 2 * percentile  # 范围: [-1, 1]
```

**排名奖励**：
```
rp = sum(单模型RMSE < 集成RMSE)
r_rank = 1 - 2 * (rp / N)  # 范围: [-1, 1]
```

**改进奖励**：
```
r_gain = (最佳单模型RMSE - 集成RMSE) / 最佳单模型RMSE
```

**总奖励**：
```
reward = α * r_main + β * r_rank + γ * r_gain
```

---

## 6. 训练流程详解

### 6.1 完整训练流程图

```
开始
 ↓
初始化环境、Agent
 ↓
┌─────────────────────────────────────┐
│ Episode循环 (1000次)                │
│   ↓                                 │
│   重置环境 → 获取初始状态s_0         │
│   ↓                                 │
│   ┌─────────────────────────────┐   │
│   │ Step循环 (最多7步)           │   │
│   │   ↓                         │   │
│   │   1. Agent选择动作a         │   │
│   │      a = π(s) + noise       │   │
│   │   ↓                         │   │
│   │   2. 环境执行动作            │   │
│   │      - 运行4个模型预测       │   │
│   │      - 加权集成             │   │
│   │      - 计算奖励r            │   │
│   │   ↓                         │   │
│   │   3. 存储经验               │   │
│   │      (s, a, r, s', done)    │   │
│   │   ↓                         │   │
│   │   4. 更新网络               │   │
│   │      - 更新Critic           │   │
│   │      - 更新Actor            │   │
│   │      - 软更新目标网络       │   │
│   │   ↓                         │   │
│   │   s = s'                    │   │
│   └─────────────────────────────┘   │
│   ↓                                 │
│   保存检查点                         │
└─────────────────────────────────────┘
 ↓
结束
```

### 6.2 一个Step的详细流程

```
Step开始
 ↓
状态s: {weather_data: (4,721,1440), model_mses: (4,)}
 ↓
Agent.select_action(s)
  ├─ Actor网络: s → a = [0.3, 0.2, 0.4, 0.1]
  └─ 添加噪声: a = [0.32, 0.18, 0.42, 0.08]
 ↓
Env.step(a)
  ├─ 获取Ground Truth (未来4个时间步)
  ├─ 运行4个模型预测
  │   ├─ Pangu6预测
  │   ├─ FuXi预测
  │   ├─ FengWu预测
  │   └─ Aurora预测
  ├─ 加权集成: forecast = 0.32*Pangu6 + 0.18*FuXi + 0.42*FengWu + 0.08*Aurora
  ├─ 计算奖励r = 0.5
  └─ 返回: (s', r, done, info)
 ↓
Agent.step(s, a, r, s', done)
  ├─ 存储经验到回放池
  └─ 如果回放池足够大:
      ├─ 采样批次
      ├─ 更新Critic: L = (Q - Q_target)²
      ├─ 更新Actor: L = -Q(s, π(s))
      └─ 软更新目标网络
 ↓
Step结束
```

---

## 7. 常见问题解答

### Q1: 为什么需要经验回放池？

**A**: 
- **打破相关性**: 连续的经验是相关的，随机采样打破相关性
- **样本效率**: 每个经验可以被多次使用
- **稳定训练**: 使用历史经验，而不是只使用最新经验

### Q2: 为什么需要目标网络？

**A**:
- **稳定训练**: 如果目标值一直在变化，训练会不稳定
- **延迟更新**: 目标网络更新很慢（τ=0.005），提供稳定的目标值
- **类比**: 就像射箭时，靶子不能一直移动

### Q3: 为什么Actor损失是负的Q值？

**A**:
- **目标**: 最大化Q值
- **优化器**: 默认是最小化损失
- **解决**: 损失 = -Q值，最小化损失 = 最大化Q值

### Q4: 为什么需要探索噪声？

**A**:
- **探索vs利用**: 需要平衡探索新动作和利用已知好动作
- **避免局部最优**: 只利用已知动作可能陷入局部最优
- **发现更好策略**: 探索可能发现更好的权重组合

### Q5: Softmax的作用是什么？

**A**:
- **约束**: 确保权重和为1
- **概率解释**: 可以理解为每个模型被选中的概率
- **归一化**: 将任意值映射到[0,1]且和为1

### Q6: 为什么奖励函数这么复杂？

**A**:
- **多目标**: 
  - r_main: 降低预测误差
  - r_rank: 比单模型好
  - r_gain: 超越最佳单模型
- **归一化**: 不同指标范围不同，需要归一化
- **历史参考**: r_main使用历史分位数，适应不同难度

### Q7: 预测缓存的作用？

**A**:
- **加速训练**: 避免重复运行模型（很耗时）
- **节省资源**: 减少GPU计算
- **一致性**: 相同输入得到相同预测

### Q8: 为什么使用DDPG而不是其他RL算法？

**A**:
- **连续动作**: 权重是连续值，不是离散选择
- **确定性策略**: 给定状态，输出确定动作（不是概率分布）
- **适合问题**: DDPG专门为连续动作空间设计

---

## 8. 总结

### 8.1 核心思想

**用强化学习学习如何动态组合多个天气预报模型，根据当前天气情况和模型历史表现，自动分配最优权重。**

### 8.2 关键创新点

1. **动态权重**: 不是固定权重，而是根据状态动态调整
2. **多目标奖励**: 综合考虑误差、排名、改进
3. **预测缓存**: 加速训练过程
4. **高效特征提取**: CNN将高维数据压缩为低维特征

### 8.3 学习路径建议

1. **理解基础**: 先理解RL基本概念（状态、动作、奖励）
2. **理解DDPG**: 理解Actor-Critic架构和目标网络
3. **理解代码**: 逐行阅读代码，理解每个函数的作用
4. **实验调试**: 修改参数，观察效果
5. **深入优化**: 尝试改进奖励函数、网络架构等

---

## 附录：关键代码片段速查

### A. 动作选择
```python
action = agent.select_action(state)  # 输出: [w1, w2, w3, w4]
```

### B. 环境执行
```python
next_state, reward, done, info = env.step(action)
```

### C. 网络更新
```python
agent.update_model()  # 更新Actor和Critic
```

### D. 保存/加载
```python
agent.save("./models", episode)
agent.load("./models", episode)
```

---

## 9. 训练与测试时model_mses的处理差异

### 9.1 训练时的处理

**reset时**：
```python
# environment.py line 285
initial_mses = np.zeros(NUM_BASE_MODELS, dtype=np.float32)
```
- 每个episode开始时，model_mses初始化为全0
- 这表示"还没有历史误差信息"

**每个step后**：
```python
# environment.py line 441-442
individual_mses = np.array([individual_metrics[name]['rmse'] 
                           for name in order_for_mses],
                          dtype=np.float32)
```
- 计算当前step各模型的RMSE（与ground truth比较）
- 作为下一状态的model_mses
- 这样Agent可以学习"根据历史误差调整权重"

### 9.2 测试时的处理

**当前实现（test_model.py）**：
```python
# test_model.py line 185-187
for name in BASE_MODELS:
    f = run_base_model_inference(name, model_inst, data_source, start_time)
    avg_rmse = np.sqrt(np.mean((f - gt)**2))  # 需要ground truth!
    individual_rmses.append(avg_rmse)

state = {
    'weather_data': obs_weather, 
    'model_mses': np.array(individual_rmses, dtype=np.float32)
}
```

**问题**：
- 需要ground truth才能计算MSE
- 实际预测场景没有ground truth！

### 9.3 解决方案

**方案1：使用零向量（推荐，最简单）**
```python
from src.test_utils import initialize_model_mses

model_mses = initialize_model_mses(strategy="zeros")
# 返回: [0.0, 0.0, 0.0, 0.0]
```
- **优点**：与训练时reset一致，Agent已经见过这种情况
- **缺点**：没有利用历史信息

**方案2：使用历史平均MSE（推荐，更准确）**
```python
# 从训练日志或之前的测试结果中收集历史MSE
historical_mses = np.array([
    [0.5, 0.6, 0.4, 0.7],  # 第1次测试
    [0.52, 0.58, 0.42, 0.68],  # 第2次测试
    # ... 更多历史数据
])

model_mses = initialize_model_mses(
    strategy="historical_mean",
    historical_mses=historical_mses
)
# 返回: [0.51, 0.59, 0.41, 0.69] (平均值)
```
- **优点**：利用历史信息，更准确
- **缺点**：需要收集历史数据

**方案3：使用默认值**
```python
model_mses = initialize_model_mses(
    strategy="default",
    default_value=0.5  # 假设所有模型平均误差为0.5
)
```
- **优点**：简单
- **缺点**：可能不准确

### 9.4 改进的测试脚本

已创建 `test_model_no_gt.py`，支持三种策略：

```bash
# 使用零向量（默认）
python test_model_no_gt.py --start_time 2022-01-18 --mse_strategy zeros

# 使用历史平均MSE
python test_model_no_gt.py --start_time 2022-01-18 --mse_strategy historical_mean

# 如果有ground truth，从预测计算MSE
python test_model_no_gt.py --start_time 2022-01-18 --has_gt --mse_strategy from_predictions
```

### 9.5 实际应用建议

**对于实际预测（无ground truth）**：
1. **首选**：使用历史平均MSE（如果可用）
2. **备选**：使用零向量（简单且与训练一致）
3. **未来改进**：可以训练一个模型来预测model_mses

**对于评估测试（有ground truth）**：
- 使用 `from_predictions` 策略，从当前预测计算MSE
- 这样可以评估"如果Agent知道当前误差，会如何分配权重"

---

**文档结束**

如有疑问，请参考代码注释或查阅相关论文。

