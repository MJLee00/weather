# 天气预报模型集成强化学习项目介绍

---

## 📋 项目概述

### 项目目标
利用**深度强化学习（DDPG算法）** 动态学习多个天气预报模型的最优集成权重，实现比单一模型更准确的天气预测。

### 核心思想
```
传统方法：固定权重集成 → 无法适应不同天气情况
本项目：RL动态权重 → 根据当前天气状态自适应调整模型权重
```

### 基础模型
| 模型名称 |
|---------|
| Pangu6 | 
| FuXi | 
| FengWu | 
| Aurora | 

### 预测变量
| 变量代码 | 含义 | 单位 |
|---------|------|------|
| t850 | 850hPa温度 | K |
| z500 | 500hPa位势高度 | m²/s² |
| v925 | 925hPa经向风 | m/s |
| u850 | 850hPa纬向风 | m/s |

---

## 🏗️ 项目结构

```
weather-main/
├── 📜 主入口文件
│   ├── main_cached.py              # 方法一：统一权重训练
│   ├── main_cached_single_var.py   # 方法二：单变量训练
│   └── main_cached_multi_var.py    # 方法三：多变量统一权重训练
│
├── 📦 源代码 (src/)
│   ├── config.py                   # 配置文件
│   ├── agent.py                    # DDPG智能体（方法一）
│   ├── agent_single_var.py         # 单变量智能体（方法二）
│   ├── agent_multi_var.py          # 多变量智能体（方法三）
│   ├── environment_cached.py       # 环境（方法一）
│   ├── environment_cached_single_var.py  # 单变量环境（方法二）
│   ├── environment_cached_multi_var.py   # 多变量环境（方法三）
│   ├── networks.py                 # 网络架构（方法一）
│   ├── networks_single_var.py      # 单变量网络（方法二）
│   ├── networks_multi_var.py       # 多变量网络（方法三）
│   ├── replay_buffer.py            # 经验回放池
│   └── training/                   # 训练脚本
│       ├── train_cached.py
│       ├── train_cached_single_var.py
│       └── train_cached_multi_var.py
│
├── 📊 预测缓存
│   ├── predictions_cache/          # 4变量预测缓存
│   ├── predictions_cache_full/     # 完整变量预测缓存
│   └── weather_cache/              # 天气数据缓存（Ground Truth）
│
├── 💾 模型保存
│   ├── models_cached/              # 方法一训练模型
│   ├── models_single_var/          # 方法二训练模型（按变量分目录）
│   ├── models_multi_var/           # 方法三训练模型
│   ├── best_model_cached/          # 方法一最佳模型
│   ├── best_model_single_var/      # 方法二最佳模型（按变量分目录）
│   └── best_model_multi_var/       # 方法三最佳模型
│
├── 📈 评估结果
│   ├── eval_results_cached/        # 方法一评估结果
│   ├── eval_results_single_var/    # 方法二评估结果
│   └── eval_results_multi_var/     # 方法三评估结果
│
└── 🔧 辅助工具
    ├── generate_cache.py           # 缓存生成脚本
    └── run_all_variables.sh        # 批量运行所有变量脚本
```

---

## 🧠 DDPG算法核心原理

### 算法架构

DDPG（Deep Deterministic Policy Gradient）是一种 Actor-Critic 架构的强化学习算法，专门用于连续动作空间。

```
┌─────────────────────────────────────────────────────────────┐
│                        DDPG 架构                              │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌───────────────┐          ┌───────────────┐               │
│  │ Actor 主网络  │          │ Actor Target  │               │
│  │   π(s|θ_μ)   │ ──复制──→ │  π(s|θ_μ')    │               │
│  │ 输出：动作a   │          │  软更新τ=0.005│               │
│  └───────────────┘          └───────────────┘               │
│         ↓                                                    │
│  ┌───────────────┐          ┌───────────────┐               │
│  │ Critic 主网络 │          │ Critic Target │               │
│  │  Q(s,a|θ_Q)  │ ──复制──→ │ Q(s,a|θ_Q')   │               │
│  │ 输出：Q值     │          │  软更新τ=0.005│               │
│  └───────────────┘          └───────────────┘               │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 核心代码：DDPG Agent

```python
class DDPGAgent:
    """DDPG智能体，与环境交互并从经验中学习"""

    def __init__(self):
        # 初始化Actor和Critic网络及其目标网络
        self.actor = Actor().to(DEVICE)
        self.actor_target = Actor().to(DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=ACTOR_LR)

        self.critic = Critic().to(DEVICE)
        self.critic_target = Critic().to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=CRITIC_LR)

        self.replay_buffer = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE)

    def select_action(self, state, add_noise=True):
        """根据当前策略选择动作"""
        weather_data, model_mses = state['weather_data'], state['model_mses']
        weather_data = weather_data.unsqueeze(0).to(DEVICE)
        model_mses = torch.from_numpy(model_mses).float().unsqueeze(0).to(DEVICE)

        self.actor.eval()
        with torch.no_grad():
            action = self.actor(weather_data, model_mses).cpu().data.numpy().flatten()
        self.actor.train()

        if add_noise:
            noise = np.random.normal(0, EXPLORATION_NOISE, size=NUM_BASE_MODELS)
            action = (action + noise).clip(0, 1)
            action /= np.sum(action)  # 重新归一化以确保和为1

        return action
```

### 核心代码：网络更新

```python
def update_model(self):
    """从回放池中采样数据并更新网络"""
    weather, mses, actions, rewards, next_weather, next_mses, dones = self.replay_buffer.sample()

    # --- 更新Critic ---
    with torch.no_grad():
        next_actions = self.actor_target(next_weather, next_mses)
        target_Q = self.critic_target(next_weather, next_mses, next_actions)
        target_Q = rewards + (GAMMA * target_Q * (1 - dones))  # TD目标

    current_Q = self.critic(weather, mses, actions)
    critic_loss = F.mse_loss(current_Q, target_Q)  # TD误差

    self.critic_optimizer.zero_grad()
    critic_loss.backward()
    self.critic_optimizer.step()

    # --- 更新Actor ---
    actor_loss = -self.critic(weather, mses, self.actor(weather, mses)).mean()  # 策略梯度

    self.actor_optimizer.zero_grad()
    actor_loss.backward()
    self.actor_optimizer.step()

    # --- 软更新目标网络 ---
    self._soft_update(self.critic, self.critic_target, TAU)
    self._soft_update(self.actor, self.actor_target, TAU)

def _soft_update(self, local_model, target_model, tau):
    """软更新模型参数: θ_target = τ*θ_local + (1.0-τ)*θ_target"""
    for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
        target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)
```

---

## 🔬 方法一：统一权重方法 (main_cached)

### 方法概述
为所有4个变量学习**统一的4个模型权重**。所有变量共享同一组权重进行集成。

### 网络结构详解

```
┌─────────────────────────────────────────────────────────────┐
│                      Actor 网络结构                           │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  输入层:                                                      │
│  ├── 天气数据: (4变量, 721, 1440) ─→ CNN特征提取 ─→ 16维特征   │
│  └── 模型MSE: (4,) ─────────────────────────────→ 4维向量     │
│                        ↓                                      │
│  状态拼接: [16维天气特征, 4维MSE] ─────────────→ 20维状态      │
│                        ↓                                      │
│  全连接层:                                                    │
│  ├── LayerNorm(20) → Linear(20→128) → ReLU                  │
│  ├── LayerNorm(128) → Linear(128→128) → ReLU                │
│  └── LayerNorm(128) → Linear(128→4) → Softmax               │
│                        ↓                                      │
│  输出: [w_Pangu6, w_FuXi, w_FengWu, w_Aurora] (和为1)         │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 核心代码：特征提取器（CNN）

```python
class FeatureExtractor(nn.Module):
    """
    高效特征提取器：将大尺寸气象数据压缩为固定维度特征向量
    输入: (B, 4, 721, 1440) → 输出: (B, 16)
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # 1) Patchify stem: 大卷积核+大步长快速降维
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )  # 721×1440 → 180×360

        # 2) 深度可分离卷积进一步降维
        self.stage1 = nn.Sequential(
            SepConv2d(64, 128, kernel_size=3, stride=2, padding=1),   # 180×360 → 90×180
            nn.ReLU(inplace=True)
        )
        self.stage2 = nn.Sequential(
            SepConv2d(128, 256, kernel_size=3, stride=2, padding=1),  # 90×180 → 45×90
            nn.ReLU(inplace=True)
        )
        self.project = nn.Sequential(
            SepConv2d(256, out_channels, kernel_size=3, stride=2, padding=1),  # 45×90 → 22×45
            nn.ReLU(inplace=True)
        )

        # 全局平均池化：固定输出维度
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.stem(x)        # (B, 64, 180, 360)
        x = self.stage1(x)      # (B, 128, 90, 180)
        x = self.stage2(x)      # (B, 256, 45, 90)
        x = self.project(x)     # (B, 16, 22, 45)
        x = self.adaptive_pool(x)  # (B, 16, 1, 1)
        x = torch.flatten(x, 1)    # (B, 16)
        return x
```

### 核心代码：Actor网络

```python
class Actor(nn.Module):
    """Actor网络：输出4个模型的权重（使用Softmax确保和为1）"""
    def __init__(self, in_channels=len(VARIABLES)):
        super(Actor, self).__init__()
        self.feature_extractor = FeatureExtractor(in_channels, CNN_FEATURE_CHANNELS)  # 输出16维

        state_dim = CNN_FEATURE_CHANNELS + NUM_BASE_MODELS  # 16 + 4 = 20

        self.ln1 = nn.LayerNorm(state_dim)
        self.fc1 = nn.Linear(state_dim, LATENT_DIM)      # 20 → 128
        self.ln2 = nn.LayerNorm(LATENT_DIM)
        self.fc2 = nn.Linear(LATENT_DIM, LATENT_DIM)     # 128 → 128
        self.ln3 = nn.LayerNorm(LATENT_DIM)
        self.fc3 = nn.Linear(LATENT_DIM, NUM_BASE_MODELS) # 128 → 4

    def forward(self, weather_data, model_mses):
        weather_features = self.feature_extractor(weather_data)  # (B, 16)
        state = torch.cat([weather_features, model_mses], dim=1)  # (B, 20)

        x = F.relu(self.fc1(self.ln1(state)))
        x = F.relu(self.fc2(self.ln2(x)))
        action = F.softmax(self.fc3(self.ln3(x)), dim=1)  # Softmax确保权重和为1
        return action
```

### 核心代码：环境step函数

```python
def step(self, action):
    """执行一个时间步（使用缓存的预测结果）"""
    # ===== 1) 获取 Ground Truth =====
    ground_truth_data_list = []
    for i in range(PREDICT_TIME):  # 预测4个时间步（24小时）
        ground_truth_time = self.current_time + self.lead_time * (i + 1)
        ground_truth_data, _ = self.get_cur_weather(ground_truth_time)
        ground_truth_data_list.append(ground_truth_data.cpu().numpy())
    ground_truth_data = np.concatenate(ground_truth_data_list, axis=1)

    # ===== 2) 从缓存加载所有模型的预测结果 =====
    forecasts = {}
    for name in self.base_model_names:
        forecast = load_cached_prediction(name, self.current_time)
        forecasts[name] = forecast

    # ===== 3) 加权集成 =====
    ensemble_forecast = np.zeros_like(ground_truth_data)
    for i, name in enumerate(model_order):
        ensemble_forecast += action[i] * forecasts[name]
    # ensemble = w1*Pangu6 + w2*FuXi + w3*FengWu + w4*Aurora

    # ===== 4) 计算奖励 =====
    reward = alpha * r_main_norm + beta * r_rank_norm + gamma * r_gain_norm

    return next_observation, reward, terminated, truncated, info
```

### 集成方式

```python
# 所有变量使用相同的权重组合
ensemble = w1 * Pangu6 + w2 * FuXi + w3 * FengWu + w4 * Aurora

# 例如：action = [0.3, 0.2, 0.4, 0.1]
# t850集成 = 0.3*Pangu6_t850 + 0.2*FuXi_t850 + 0.4*FengWu_t850 + 0.1*Aurora_t850
# z500集成 = 0.3*Pangu6_z500 + 0.2*FuXi_z500 + 0.4*FengWu_z500 + 0.1*Aurora_z500
# v925集成 = 0.3*Pangu6_v925 + 0.2*FuXi_v925 + 0.4*FengWu_v925 + 0.1*Aurora_v925
# u850集成 = 0.3*Pangu6_u850 + 0.2*FuXi_u850 + 0.4*FengWu_u850 + 0.1*Aurora_u850
```

### 训练配置

| 配置项 | 值 | 说明 |
|-------|-----|------|
| 训练数据 | 2022年1月1日-1月7日 | 使用缓存数据 |
| 测试数据 | 2022年1月8日 | 验证集 |
| Episode数 | 1000 | 总训练轮次 |
| 每Episode步数 | 7步 | 每步预测24小时，共7天 |
| Batch Size | 4 | 经验回放采样量 |
| Actor学习率 | 1e-4 | Adam优化器 |
| Critic学习率 | 1e-3 | Adam优化器 |
| 折扣因子γ | 0.99 | 未来奖励折扣 |
| 软更新τ | 0.005 | 目标网络更新系数 |

### 运行命令
```bash
python main_cached.py
```

### 结果保存路径
| 类型 | 路径 |
|-----|------|
| 训练模型 | `./models_cached/actor_{epoch}.pth` |
| 最佳模型 | `./best_model_cached/actor_best.pth` |
| 评估图表 | `./eval_results_cached/ep{epoch}_{time}.png` |
| 评估数据 | `./eval_results_cached/ep{epoch}_{time}.csv` |
| 最佳记录 | `./best_model_cached/best_record.txt` |

---

## 🔬 方法二：单变量方法 (main_cached_single_var)

### 方法概述
为每个变量**独立训练**一个权重组合模型。4个变量对应4个独立的DDPG Agent。

### 网络结构

```
┌─────────────────────────────────────────────────────────────┐
│              单变量 Actor 网络结构 (每个变量一个)              │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  输入层:                                                      │
│  ├── 单变量天气数据: (1变量, 721, 1440) → CNN → 16维特征      │
│  └── 模型MSE: (4,) → 该变量各模型的历史误差                   │
│                        ↓                                      │
│  状态拼接: [16维天气特征, 4维MSE] → 20维状态                  │
│                        ↓                                      │
│  全连接层: 与方法一相同                                       │
│                        ↓                                      │
│  输出: [w_Pangu6, w_FuXi, w_FengWu, w_Aurora] (该变量专用)    │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 核心代码：单变量环境

```python
def step(self, action):
    """执行一个时间步（单变量版本）"""
    var_idx = self.var_idx  # 当前处理的变量索引

    # ===== 1) 获取单变量 Ground Truth =====
    for i in range(PREDICT_TIME):
        ground_truth_time = self.current_time + self.lead_time * (i + 1)
        ground_truth_data, _ = self.get_cur_weather(ground_truth_time)
        # 只提取目标变量
        ground_truth_data = ground_truth_data[:, :, var_idx:var_idx+1, :, :]
        ground_truth_data_list.append(ground_truth_data.cpu().numpy())

    # ===== 2) 从缓存加载并提取单变量预测 =====
    for name in self.base_model_names:
        full_forecast = load_cached_prediction(name, self.current_time)
        # 只提取目标变量的预测
        var_forecast = full_forecast[:, :, var_idx:var_idx+1, :, :]
        forecasts[name] = var_forecast

    # ===== 3) 单变量加权集成 =====
    ensemble_forecast = np.zeros_like(ground_truth_data)
    for i, name in enumerate(model_order):
        ensemble_forecast += action[i] * forecasts[name]

    return next_observation, reward, terminated, truncated, info
```

### 核心代码：单变量训练入口

```python
def train_single_variable(target_variable: str):
    """
    单变量训练函数
    
    参数:
        target_variable: 目标变量名称，例如 't850', 'z500', 'v925', 'u850'
    """
    print(f"Target Variable: {target_variable}")
    
    # 获取变量索引
    var_idx = VARIABLES.index(target_variable)
    
    # 创建单变量环境和智能体
    env = WeatherEnvCachedSingleVar(target_variable=target_variable)
    agent = DDPGAgentSingleVar(variable_name=target_variable)

    # 模型保存路径（按变量分开）
    models_dir = f"./models_single_var/{target_variable}"
    best_model_dir = f"./best_model_single_var/{target_variable}"

    # 训练循环...
    for i_episode in range(1, NUM_TRAINING_EPISODES + 1):
        state, _ = env.reset()
        for t in range(MAX_STEPS_PER_EPISODE):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.step(state, action, reward, next_state, terminated or truncated)
            state = next_state
            if terminated or truncated:
                break
```

### 特点

- **四个独立模型**: t850、z500、v925、u850 各一个
- **针对性优化**: 每个变量使用最适合该变量的权重组合
- **可并行训练**: 四个变量可以在不同GPU上同时训练
- **灵活性高**: 可以单独调优某个变量的模型

### 运行命令
```bash
# 训练单个变量
python main_cached_single_var.py --variable t850
python main_cached_single_var.py --variable z500
python main_cached_single_var.py --variable v925
python main_cached_single_var.py --variable u850

# 或使用批量脚本
bash run_all_variables.sh
```

### 结果保存路径
| 类型 | 路径 |
|-----|------|
| 训练模型 | `./models_single_var/{var}/actor_{var}_{epoch}.pth` |
| 最佳模型 | `./best_model_single_var/{var}/actor_{var}_best.pth` |
| 评估图表 | `./eval_results_single_var/{var}/ep{epoch}_{time}.png` |
| 评估数据 | `./eval_results_single_var/{var}/ep{epoch}_{time}.csv` |
| 最佳记录 | `./best_model_single_var/{var}/best_record.txt` |

---

## 🔬 方法三：多变量统一权重方法 (main_cached_multi_var)

### 方法概述
用**一个模型**同时学习**所有变量的权重组合**，输出16个权重（4变量 × 4模型），每个变量使用独立的权重进行集成。

### 网络结构详解

```
┌─────────────────────────────────────────────────────────────────┐
│                 增强版多变量 Actor 网络结构                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  输入层:                                                          │
│  ├── 天气数据: (4变量, 721, 1440)                                 │
│  │       ↓                                                        │
│  │   ┌───────────────────────────────────────┐                   │
│  │   │  每个变量独立特征提取（残差CNN）          │                   │
│  │   │  var[i]: (1, 721, 1440) → 残差块×4 → 64维 │                   │
│  │   └───────────────────────────────────────┘                   │
│  │       ↓                                                        │
│  │   ┌───────────────────────────────────────┐                   │
│  │   │     跨变量注意力 (Cross-Variable Attention)                 │
│  │   │     学习变量间的关系和相互影响              │                   │
│  │   └───────────────────────────────────────┘                   │
│  │       ↓                                                        │
│  │   全局气象特征: 64维                                           │
│  │   变量级特征: (4变量, 64维)                                     │
│  │                                                                │
│  └── 模型MSE: (16,) → 嵌入层 → 256维                             │
│                                                                   │
│  双路径架构:                                                       │
│  ├── 全局路径: 气象特征+MSE嵌入 → 全连接层 → 全局权重(16)          │
│  └── 专家路径: 每个变量独立专家网络 → 变量级权重(4×4)              │
│                        ↓                                          │
│  门控融合: gate * 专家输出 + (1-gate) * 全局输出                   │
│                        ↓                                          │
│  分组Softmax: 每组4个权重独立归一化                                │
│                        ↓                                          │
│  输出: 16个权重 (4变量 × 4模型)                                   │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 核心代码：跨变量注意力机制

```python
class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制：学习变量间的关系"""
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, x):
        """x: (batch, num_vars, embed_dim)"""
        batch_size, seq_len, _ = x.shape
        
        # 投影并分头
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 注意力计算
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # 加权求和
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        
        return self.out_proj(attn_output)


class CrossVariableAttention(nn.Module):
    """跨变量注意力模块：Transformer风格"""
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        """x: (batch, num_vars, embed_dim)"""
        x = x + self.self_attn(self.norm1(x))  # 残差连接
        x = x + self.ffn(self.norm2(x))         # FFN + 残差连接
        return x
```

### 核心代码：多变量Actor网络

```python
class ActorMultiVar(nn.Module):
    """增强版多变量统一Actor网络"""
    def __init__(self):
        super(ActorMultiVar, self).__init__()
        
        # 增强版特征提取器（含跨变量注意力）
        self.feature_extractor = EnhancedFeatureExtractor(ENHANCED_FEATURE_DIM)
        
        # MSE嵌入层
        self.mse_embed = nn.Sequential(
            nn.Linear(TOTAL_WEIGHTS, ENHANCED_LATENT_DIM),  # 16 → 256
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU()
        )
        
        # 变量级专家网络（每个变量一个专家）
        self.var_experts = nn.ModuleList([
            VariableExpert(expert_input_dim, ENHANCED_LATENT_DIM, NUM_BASE_MODELS)
            for _ in range(NUM_VARIABLES)
        ])
        
        # 门控网络
        self.gate = nn.Sequential(
            nn.Linear(global_input_dim, NUM_VARIABLES),
            nn.Sigmoid()
        )

    def forward(self, weather_data, model_mses):
        """
        weather_data: (B, 4, H, W)
        model_mses: (B, 16)
        返回: (B, 16) 权重
        """
        # 提取气象特征
        global_weather_feat, var_features = self.feature_extractor(weather_data)
        
        # MSE嵌入
        mse_embed = self.mse_embed(model_mses)
        
        # 变量级专家输出
        expert_outputs = []
        for var_idx in range(NUM_VARIABLES):
            var_feat = var_features[:, var_idx, :]
            var_mse = model_mses[:, var_idx * NUM_BASE_MODELS:(var_idx + 1) * NUM_BASE_MODELS]
            expert_input = torch.cat([var_feat, var_mse, global_context], dim=1)
            expert_out = self.var_experts[var_idx](expert_input)
            expert_outputs.append(expert_out)
        
        expert_outputs = torch.stack(expert_outputs, dim=1)  # (B, 4, 4)
        
        # 门控融合
        fused_weights = gate_weights * expert_outputs + (1 - gate_weights) * global_weights
        
        # 分组Softmax：每个变量独立归一化
        normalized_weights = F.softmax(fused_weights, dim=2)  # (B, 4, 4)
        
        return normalized_weights.view(batch_size, TOTAL_WEIGHTS)  # (B, 16)
```

### 核心代码：多变量环境step函数

```python
def step(self, action):
    """
    执行一个时间步（多变量版本）
    
    action: (16,) 权重数组，按变量分组
    """
    # ===== 1) 获取所有变量的 Ground Truth =====
    ground_truth_data_full = self._get_full_ground_truth()  # (1, T, 4, H, W)

    # ===== 2) 从缓存加载所有模型的完整预测 =====
    for name in self.base_model_names:
        forecast_full = load_cached_prediction(name, self.current_time)
        forecasts[name] = forecast_full  # (1, T, 4, H, W)

    # ===== 3) 按变量分别加权集成 =====
    action_matrix = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)  # (4, 4)
    ensemble_forecast = np.zeros_like(ground_truth_data_full)
    
    for var_idx in range(NUM_VARIABLES):
        var_weights = action_matrix[var_idx]  # 该变量的4个模型权重
        
        # 对该变量进行加权融合
        for model_idx, name in enumerate(model_order):
            var_forecast = forecasts[name][:, :, var_idx:var_idx+1, :, :]
            ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += var_weights[model_idx] * var_forecast
    
    # t850集成 = w11*Pangu6_t850 + w12*FuXi_t850 + w13*FengWu_t850 + w14*Aurora_t850
    # z500集成 = w21*Pangu6_z500 + w22*FuXi_z500 + w23*FengWu_z500 + w24*Aurora_z500
    # ...每个变量使用不同的权重组合

    # ===== 4) 计算奖励（平均所有变量） =====
    reward = alpha * r_main_norm + beta * r_rank_avg + gamma * r_gain_avg

    return next_observation, reward, terminated, truncated, info
```

### 权重结构

```
权重矩阵 (4变量 × 4模型):
              Pangu6   FuXi   FengWu   Aurora
    t850      w1,1    w1,2    w1,3     w1,4     → 分组Softmax，sum = 1
    z500      w2,1    w2,2    w2,3     w2,4     → 分组Softmax，sum = 1
    v925      w3,1    w3,2    w3,3     w3,4     → 分组Softmax，sum = 1
    u850      w4,1    w4,2    w4,3     w4,4     → 分组Softmax，sum = 1

# 每个变量使用独立的权重组合，但由同一个网络学习
# 网络通过跨变量注意力机制学习变量间的关系
```

### 网络增强特性

| 特性 | 说明 |
|-----|------|
| 残差CNN | 每个变量独立的残差块特征提取 |
| 跨变量注意力 | 学习变量间的相互关系和影响 |
| 多头注意力 | 4个注意力头，增强表达能力 |
| 专家网络 | 每个变量一个专家，专业化处理 |
| 门控融合 | 动态平衡全局和局部信息 |
| 分组Softmax | 保证每个变量权重独立归一化 |

### 运行命令
```bash
python main_cached_multi_var.py
```

### 结果保存路径
| 类型 | 路径 |
|-----|------|
| 训练模型 | `./models_multi_var/actor_multi_var_{epoch}.pth` |
| 最佳模型 | `./best_model_multi_var/actor_multi_var_best.pth` |
| 评估图表 | `./eval_results_multi_var/ep{epoch}_{time}.png` |
| 评估数据 | `./eval_results_multi_var/ep{epoch}_{time}.csv` |
| 最佳记录 | `./best_model_multi_var/best_record.txt` |

---

## 📊 三种方法对比

| 特性 | 方法一 (统一权重) | 方法二 (单变量) | 方法三 (多变量) |
|-----|-----------------|----------------|----------------|
| 模型数量 | 1个 | 4个 | 1个 |
| 输出权重数 | 4个 | 4个/变量 | 16个 |
| 状态维度 | 20维 | 20维 | 32维 |
| 变量独立性 | 低（共用权重） | 高（完全独立） | 中（分组Softmax） |
| 变量关联性 | 无 | 无 | 有（跨变量注意力） |
| 网络复杂度 | 低 | 中 | 高（注意力+专家） |
| 训练效率 | 高 | 中（可并行） | 中 |
| 适用场景 | 模型整体差异大 | 变量特性差异大 | 需要综合考虑 |

---

## 🔄 奖励函数设计

### 奖励组成

```python
reward = α × r_main_norm + β × r_rank_norm + γ × r_gain_norm
```

| 奖励项 | 公式 | 含义 | 范围 |
|-------|------|------|------|
| r_main | 分位数归一化后的sMAPE误差 | 集成预测的整体质量 | [-1, 1] |
| r_rank | 1 - 2×(rp/N) | 集成相对单模型的排名 | [-1, 1] |
| r_gain | (best_single - ensemble)/best_single | 相对最佳单模型的改进 | 动态 |

### 核心代码：奖励计算

```python
# ===== 主奖励（sMAPE + 分位数归一化）=====
denominator = (np.abs(ensemble_forecast) + np.abs(ground_truth_data)) / 2.0
smape_map = np.abs(ensemble_forecast - ground_truth_data) / (denominator + 1e-6)
delta_t = np.mean(smape_map)

# 分位数归一化：与历史误差比较
self.error_buffer.append(delta_t)
if len(self.error_buffer) >= 20:
    percentile = np.mean(np.array(self.error_buffer) <= delta_t)
    r_main_norm = 1 - 2 * (percentile)  # 误差越小，奖励越高

# ===== 排名奖励 =====
rmse_list = np.array([individual_metrics[name]['rmse'] for name in model_order])
rp = np.sum(rmse_list < ensemble_rmse)  # 比集成好的模型数量
r_rank_norm = 1 - 2 * (rp / N)  # 集成排名第一时 r_rank_norm = 1

# ===== 改进奖励 =====
best_single_rmse = rmse_list.min()
r_gain_norm = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
# 集成比最佳单模型好时，r_gain_norm > 0

# ===== 总奖励 =====
reward = alpha * r_main_norm + beta * r_rank_norm + gamma * r_gain_norm
```

### 奖励设计目标
1. **降低误差**: 集成预测误差越小越好 (r_main)
2. **超越单模型**: 集成效果应优于任何单一模型 (r_rank)
3. **持续改进**: 鼓励相对最佳单模型有所提升 (r_gain)

---

## 📈 实验结果

### 方法一：统一权重方法结果

**最佳模型信息:**
- 最佳Episode: 210
- 最佳RMSE: 8.1213
- 训练时间: 2026-01-14

**结果文件路径:**
- 最佳模型: `./best_model_cached/actor_best.pth`
- 评估图表: `./eval_results_cached/`
  - 📊 [插入图表路径占位]

---

### 方法二：单变量方法结果

| 变量 | 最佳Episode | 最佳RMSE | 模型路径 |
|-----|------------|---------|---------|
| t850 | 40 | 0.4825 | `./best_model_single_var/t850/` |
| z500 | 20 | 29.7567 | `./best_model_single_var/z500/` |
| v925 | 5 | 0.7828 | `./best_model_single_var/v925/` |
| u850 | 40 | 0.8724 | `./best_model_single_var/u850/` |

**结果文件路径:**
- t850评估图表: `./eval_results_single_var/t850/`
  - 📊 [插入图表路径占位]
- z500评估图表: `./eval_results_single_var/z500/`
  - 📊 [插入图表路径占位]
- v925评估图表: `./eval_results_single_var/v925/`
  - 📊 [插入图表路径占位]
- u850评估图表: `./eval_results_single_var/u850/`
  - 📊 [插入图表路径占位]

---

### 方法三：多变量统一权重方法结果

**最佳模型信息:**
- 最佳Episode: 75
- 最佳RMSE: 14.6641
- 训练时间: 2026-01-14
- 输出权重数: 16 (4变量 × 4模型)

**结果文件路径:**
- 最佳模型: `./best_model_multi_var/actor_multi_var_best.pth`
- 评估图表: `./eval_results_multi_var/`
  - 📊 [插入图表路径占位]

---

## 🛠️ 缓存机制

### 缓存结构
```
缓存目录结构:
├── predictions_cache/           # 4变量预测缓存
│   ├── Pangu6/
│   │   └── {YYYYMMDD_HHMMSS}.npy
│   ├── FuXi/
│   ├── FengWu/
│   └── Aurora/
│
├── predictions_cache_full/      # 完整变量预测缓存
│   └── {model}/{time}/
│       └── {variable}.npy
│
└── weather_cache/               # 天气数据缓存（Ground Truth）
    └── {vars}/
        └── {YYYYMMDD_HHMMSS}.npz
```

### 核心代码：缓存加载

```python
def load_cached_prediction(model_name: str, start_time: datetime):
    """加载缓存的预测结果"""
    cache_path = _get_cache_path(model_name, start_time)
    
    if os.path.exists(cache_path):
        prediction = np.load(cache_path)
        print(f"✅ Loaded cached prediction for {model_name} at {start_time}")
        return prediction
    
    raise FileNotFoundError(f"❌ Cache not found for {model_name}")


def load_cached_weather(time: datetime, variables: list):
    """加载缓存的天气数据（Ground Truth）"""
    cache_path = _get_weather_cache_path(time, variables)
    
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        weather_data = cached['weather_data']
        coords = cached['coords'].item()
        return weather_data, coords
    
    raise FileNotFoundError(f"❌ Weather cache not found for {time}")
```

### 缓存优势
1. **加速训练**: 避免重复运行模型推理（单次推理约30-60秒/模型）
2. **节省资源**: 减少GPU计算开销
3. **支持断点续训**: 缓存不受训练中断影响

### 缓存生成
```bash
python generate_cache.py
```

---

## 📝 总结

### 关键技术贡献
1. **首创RL动态集成**: 使用DDPG算法学习模型集成权重
2. **三种灵活方案**: 满足不同场景
3. **高效缓存机制**: 大幅加速训练过程
4. **多维度奖励设计**: 综合考虑误差、排名和改进
5. **跨变量注意力**: 学习变量间的关系

### 方法选择建议
| 场景 | 推荐方法 |
|-----|---------|
| 快速原型验证 | 方法一（统一权重） |
| 单变量精细优化 | 方法二（单变量） |
| 综合考虑变量关联 | 方法三（多变量） |
| 计算资源有限 | 方法一或方法二 |

### 实际应用价值
- 提升天气预报准确性
- 自适应不同天气状态
- 可扩展到更多模型和变量

---

*文档生成时间: 2026-01-20*
