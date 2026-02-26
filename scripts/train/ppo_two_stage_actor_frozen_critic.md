# PPO 双阶段 Actor + 冻结 Critic 训练说明

本文档结合代码实现，详细介绍以下脚本/模型的设计与训练流程：

- `scripts/train/train_ppo_from_supervised_actor_frozen_critic.py`：PPO 训练（Actor 两路输出 full+coarse + 冻结 Critic）
- `scripts/train/trian_ppo_vfull.py`：PPO 训练（Actor 单路全分辨率 + 冻结 Critic + NaN 稳定性增强）
- `scripts/train/train_supervised_actor_6h_two_stage.py`：两阶段 Actor 的监督训练
- `main_offline_pretrain_critic_only.py`：Critic 离线预训练

同时补充核心网络结构、数据/缓存对齐逻辑与数值稳定性处理，便于复现实验或调整方案。

---

## 1. 总体流程概览

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              完整训练流程（三阶段）                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘

  Phase 1: 监督学习                    Phase 2: Critic 离线预训练              Phase 3: PPO 微调
  ─────────────────                   ────────────────────────                ───────────────

  train_supervised_actor_6h_two_stage  main_offline_pretrain_critic_only        train_ppo_from_supervised_actor_frozen_critic
           │                                        │                                        │
           │  历史 24h MSE map + 当前预报              │  离线经验 (s,a,r)                      │  Actor ← 监督 checkpoint
           │  → 每像素权重 → MSE(ensemble, GT)         │  → MSE(Q(s,a), r)                     │  Critic ← 冻结
           │                                        │                                        │
           ▼                                        ▼                                        ▼
  ┌──────────────────┐                  ┌──────────────────┐                    ┌──────────────────┐
  │  best_actor.pth  │                  │ critic_pretrained │                    │  PPO Actor 微调   │
  │  (TwoStageActor) │                  │   _best.pth      │                    │  + 监督 MSE 正则  │
  └──────────────────┘                  └──────────────────┘                    └──────────────────┘
```

---

## 2. 数据与缓存约定（多脚本共用）

### 2.1 核心配置（`src/config.py`）

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| VARIABLES | t850, z500, v925, u850 | 4 个气象变量 |
| BASE_MODELS | Pangu6, FuXi, FengWu, Aurora | 4 个基模型 |
| FORECAST_LEAD_TIME_HOURS | 6 | 单步预报时效（小时） |
| PREDICT_TIME | 4 | 每次预测的时间步数（6h×4=24h） |
| TOTAL_WEIGHTS | 16 | 4 变量 × 4 模型 |

### 2.2 历史 MSE Map 计算逻辑（对齐监督与 PPO）

统一函数 `compute_historical_mses_24h_map(historical_time)`：

1. 选定当前时刻 `t`，历史起点 `historical_time = t - 24h`
2. 每个基模型从 `historical_time` 预测未来 4 步（6h, 12h, 18h, 24h）
3. 与对应时刻 GT 逐变量、逐像素计算 MSE，再在时间维求平均
4. 输出形状：`(V, M, H, W)`，即每变量、每模型一张 MSE 空间图

```python
# 代码位置：train_ppo_from_supervised_actor_frozen_critic.py / trian_ppo_vfull.py
def compute_historical_mses_24h_map(historical_time):
    historical_gt = get_ground_truth_24h_silent(historical_time)
    # 对每个模型、每个变量：
    #   var_f = forecast_full[:, :, var_idx, :, :]  # 模型预测
    #   var_gt = historical_gt[:, :, var_idx, :, :] # GT
    #   mse_map = np.mean((var_f - var_gt) ** 2, axis=1)
    # 堆叠为 (V, M, H, W)
    return np.stack(stacked, axis=0)
```

### 2.3 缓存路径约定

```
WEATHER_CACHE_DIR/{var_str}/{time}.npz           # 或 .../by_var/{var_str}/{time}.npz
PREDICTION_CACHE_DIR/{model_name}/{time}.npy
```

---

## 3. 监督训练：`train_supervised_actor_6h_two_stage.py`

### 3.1 设计目标

- **Stage1**：当前 GT（weather_now）+ 历史 per-pixel MSE maps → 每变量特征图
- **Stage2**：特征图 + 各模型 6h 预报 → 每像素权重（Dirichlet concentration）
- **Ensemble**：权重 × 预报 → 加权融合预测
- **Loss**：MSE(ensemble_pred, next_step_GT)
- **约束**：输入 MSE 与输出权重均为空间图 (H×W)，非标量

### 3.2 数据集：`Actor6hDataset`

**时间采样**：`_generate_times_in_range(start_date, end_date, step_hours=6)`，仅保留缓存完整的时刻。

**单样本构造**（`__getitem__`）：

| 字段 | 形状 | 说明 |
|------|------|------|
| weather_data | (V, H, W) | 当前时刻 GT |
| model_mses | (V, M, H, W) | 历史 24h MSE map |
| forecasts | (M, V, H, W) | 当前时刻各模型 lead0 预测 |
| ground_truth | (V, H, W) | current_time + 6h 的 GT |

**缓存检查**：`_all_cache_exists(current_time, lead_time)` 确保 weather、prediction、historical 均存在。

### 3.3 网络结构（结合代码）

#### Stage1FeatureNet

```python
# 代码位置：train_supervised_actor_6h_two_stage.py 第 403-436 行
class Stage1FeatureNet(nn.Module):
    def __init__(self, feature_channels=24, hidden_channels=8):
        # in_ch = V*(1+M) = 4*5 = 20
        # out_ch = V*C = 4*24 = 96
        self.shared_net = nn.Sequential(
            nn.Conv2d(20, 8, 3, padding=1),   # 20 → 8
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1),    # 8 → 8
            nn.ReLU(),
            nn.Conv2d(8, 96, 1),              # 8 → 96
        )

    def forward(self, weather_data, model_mses):
        # weather_data: (B, V, H, W), model_mses: (B, V, M, H, W)
        x = torch.cat([weather_data.unsqueeze(2), model_mses], dim=2)  # (B, V, 1+M, H, W)
        x = x.view(B, V*(1+M), H, W)  # (B, 20, H, W)
        out = self.shared_net(x)      # (B, 96, H, W)
        return out.view(B, V, C, H, W)  # (B, 4, 24, H, W)
```

**数据流**：每个变量 = [1 通道天气 + M 通道 MSE map]，共 V 组并接 → 一次前向得到 `(B, V, 24, H, W)` 的特征图。

#### Stage2WeightNet

```python
# 代码位置：train_supervised_actor_6h_two_stage.py 第 439-476 行
class Stage2WeightNet(nn.Module):
    def __init__(self, stage1_channels=24, hidden_channels=32, min_concentration=0.01):
        # in_ch = V*(M+C) = 4*(4+24) = 112
        # out_ch = V*M = 16
        self.shared_net = nn.Sequential(
            nn.Conv2d(112, 32, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 1),
        )

    def forward(self, var_features, forecasts):
        # var_features: (B, V, C, H, W), forecasts: (B, M, V, H, W)
        forecasts_v = forecasts.permute(0, 2, 1, 3, 4)  # (B, V, M, H, W)
        x = torch.cat([forecasts_v, var_features], dim=2)  # (B, V, M+C, H, W)
        x = x.view(B, V*(M+C), H, W)
        logits = self.shared_net(x)
        concentration = F.softplus(logits) + 0.01
        return concentration.view(B, V, M, H, W)
```

**数据流**：每个变量 = [M 通道预报 + C 通道特征]，并接后一次前向 → `(B, 4, 4, H, W)` 的 concentration，softplus+ε 保证为正。

#### TwoStageActor（监督版）

```python
# 代码位置：train_supervised_actor_6h_two_stage.py 第 479-495 行
class TwoStageActor(nn.Module):
    def forward(self, weather_data, model_mses, forecasts):
        var_features = self.stage1(weather_data, model_mses)
        return self.stage2(var_features, forecasts)  # (B, V, M, H, W)
```

#### Ensemble 与损失

```python
# 代码位置：train_supervised_actor_6h_two_stage.py 第 498-524 行
def compute_ensemble(weights, forecasts):
    # weights: (B, V, M, H, W), forecasts: (B, M, V, H, W)
    forecasts_perm = forecasts.permute(0, 2, 1, 3, 4)  # (B, V, M, H, W)
    return (weights * forecasts_perm).sum(dim=2)  # (B, V, H, W)

# train_epoch 内：
# concentration = model(weather_data, model_mses, forecasts)
# weights = concentration / concentration.sum(dim=2, keepdim=True)
# ensemble_pred = compute_ensemble(weights, forecasts)
# loss = MSE(ensemble_pred, ground_truth)
```

### 3.4 训练与评估

- **梯度累积**：`accum_steps=8`，每 8 个 micro-batch 反向后更新一次，等效 batch = 8 × batch_size
- **梯度裁剪**：`clip_grad_norm_(model.parameters(), 0.5)`
- **评估**：`evaluate(model, EVAL_TIMES, device)` 在 2015 年每月 1/10/20 共 36 个时间点计算 overall RMSE 与各变量 RMSE
- **日志**：`eval_metrics.csv`、`best_eval_metrics.csv`、`training_log.csv`

---

## 4. Critic 离线预训练：`main_offline_pretrain_critic_only.py`

### 4.1 离线数据来源与结构

离线经验由 `main_offline_pretrain_2022.py` 的 `collect_data_for_time` 生成，保存为 `offline_experiences.pkl`。

**单条经验结构**：

```python
experience = {
    'current_time': datetime,   # 时刻
    'model_mses': np.array,     # shape (16,)，每变量每模型的 RMSE 标量
    'action': np.array,         # shape (16,)，Dirichlet 采样的权重
    'reward': float             # 该 (s,a) 的 reward
}
```

**model_mses 计算**（16 维）：

```python
# main_offline_pretrain_2022.py 第 377-385 行
for var_idx in range(NUM_VARIABLES):
    for model_idx, name in enumerate(model_order):
        rmse = np.sqrt(np.mean((forecasts[name][:,:,var_idx,:,:] - ground_truth_data[:,:,var_idx,:,:])**2))
        idx = var_idx * NUM_BASE_MODELS + model_idx
        model_mses[idx] = rmse
```

**action 生成**：Dirichlet(α) 采样 + MSE 倒数附近均匀采样，保证 (s,a) 多样性。

**reward 计算**：SMAPE 分位数归一化 + rank + gain，与 PPO 环境中的 reward 公式一致。

**训练时**：按 `current_time` 从 weather cache 动态加载 `weather_data`，与 `model_mses`、`action`、`reward` 组成 batch。

### 4.2 训练目标与数据流

```python
# main_offline_pretrain_critic_only.py 第 228-234 行
weather, mses, actions, rewards = load_batch(experiences, batch_idx, device)
q = self.critic(weather, mses, actions)
loss = F.mse_loss(q, rewards) / grad_accum_steps
loss.backward()
```

即：**最小化 MSE(critic(weather, model_mses, action), reward)**，等价于用 reward 作为 Q(state,action) 的监督信号（Monte Carlo 风格）。

### 4.3 CriticMultiVar 网络结构（`src/networks_multi_var.py`）

#### 输入

| 输入 | 形状 | 说明 |
|------|------|------|
| weather_data | (B, ..., V, H, W) | 多变量气象场 |
| model_mses | (B, 16) | 16 维 MSE 向量 |
| action | (B, 16) | 16 维权重向量 |

#### EnhancedFeatureExtractor

```python
# src/networks_multi_var.py 第 162-244 行
# 对每个变量独立提取特征（共享参数）：
var_stem:   Conv2d(1,32,7,stride=4) → BN → ReLU
var_stage1: ResidualBlock(32→64, stride=2)
var_stage2: ResidualBlock(64→128, stride=2)
var_stage3: ResidualBlock(128→256, stride=2)
var_pool:   AdaptiveAvgPool2d((1,1))
var_proj:   Linear(256 → 64)

# 跨变量注意力
cross_var_attn: CrossVariableAttention × 2

# 融合
fusion: Linear(64*4 → 128) → LN → ReLU → Linear(128 → 64) → LN
# 输出: (B, 64)
```

#### MSE 与 Action 嵌入

```python
# src/networks_multi_var.py 第 399-416 行
mse_embed:  Linear(16 → 256) → LN → ReLU → Linear(256 → 128) → LN → ReLU
action_embed: Linear(16 → 256) → LN → ReLU → Linear(256 → 128) → LN → ReLU
```

#### Q 网络

```python
# src/networks_multi_var.py 第 419-435 行
q_input = concat(global_weather_feat, mse_embed, action_embed)  # 64 + 128 + 128 = 320
q_net: Linear(320 → 256) → LN → ReLU → Dropout
       → Linear(256 → 256) → LN → ReLU → Dropout
       → Linear(256 → 128) → LN → ReLU
       → Linear(128 → 1)
```

### 4.4 训练配置（默认）

| 参数 | 值 | 说明 |
|------|------|------|
| CRITIC_LR_INIT | 1e-3 | 学习率 |
| CRITIC_MICRO_BATCH | 64 | micro batch |
| CRITIC_GRAD_ACCUM_STEPS | 8 | 有效 batch = 512 |
| CRITIC_EPOCHS | 100 | 最大 epoch |
| CRITIC_VAL_RATIO | 0.05 | 5% 验证集 |
| CRITIC_EARLY_STOP_PATIENCE | 15 | early stopping |
| CRITIC_LR_SCHEDULER | cosine | 学习率调度 |
| CRITIC_GRAD_CLIP | 1.0 | 梯度裁剪 |

**保存路径**：`output_202602/critic_only_pretrain_16w/models/critic_pretrained_best.pth`

---

## 5. PPO + 冻结 Critic：`train_ppo_from_supervised_actor_frozen_critic.py`

### 5.1 观测与动作定义

#### 观测 (obs)

| 字段 | 形状 | 说明 |
|------|------|------|
| weather_data | (V, H, W) | 上一步 ensemble 预测；首步为当前 GT |
| model_mses | (V, M, H, W) | 历史 24h per-pixel MSE map |
| forecasts | (M, V, H, W) | 当前时刻各模型 lead0 预测 |

#### 动作 (action)

- **Coarse weight map**：`(V, M, ceil(H/50), ceil(W/25))`
- 由 `AvgPool2d(kernel=(50,25), stride=(50,25), ceil_mode=True)` 对全分辨率 concentration 池化得到
- 用于 PPO 策略分布采样；reward 计算前通过 patch 重复填充扩展为全分辨率

### 5.2 PPO 脚本变体：train_ppo（coarse） vs trian_ppo_vfull（全分辨率）

| 特性 | train_ppo_from_supervised_actor_frozen_critic | trian_ppo_vfull |
|------|----------------------------------------------|----------------|
| Actor 输出 | full_conc + coarse_map 双路 | 单路 concentration |
| 策略采样 | coarse 池化后 Dirichlet | 全分辨率 Dirichlet |
| 监督 MSE | full_conc 加权 | 同 concentration 加权 |
| 动作空间 | (V, M, ceil(H/50), ceil(W/25)) | (V, M, H, W) |
| NaN 防护 | 无 | 有（见 5.7 节） |

### 5.2a Actor 两路输出（train_ppo：全图 + coarse）

```python
# 代码位置：train_ppo_from_supervised_actor_frozen_critic.py 第 261-307 行
class TwoStageActor(nn.Module):
    def __init__(self, ..., coarse_pool_hw=(50, 25)):
        self.stage1 = Stage1FeatureNet(...)
        self.stage2 = Stage2WeightNet(...)
        self.coarse_pool = nn.AvgPool2d(
            kernel_size=(50, 25),
            stride=(50, 25),
            ceil_mode=True,
            count_include_pad=False,
        )

    def forward(self, weather_data, model_mses, forecasts):
        var_features = self.stage1(weather_data, model_mses)
        concentration_map = self.stage2(var_features, forecasts)  # (B,V,M,H,W)
        pooled = concentration_map.view(B, V*M, H, W)
        pooled = self.coarse_pool(pooled)  # (B, V*M, ceil(H/50), ceil(W/25))
        coarse_map = pooled.view(B, V, M, coarse_h, coarse_w)
        return concentration_map, coarse_map  # 全分辨率 + coarse
```

- **全分辨率 map**：用于监督 MSE（ensemble vs GT）
- **Coarse map**：用于 Dirichlet 采样、PPO 策略与 reward

### 5.2b Actor 单路全分辨率（trian_ppo_vfull）

```python
# 代码位置：trian_ppo_vfull.py
class TwoStageActor(nn.Module):
    def forward(self, weather_data, model_mses, forecasts):
        var_features = self.stage1(weather_data, model_mses)
        concentration_map = self.stage2(var_features, forecasts)  # (B,V,M,H,W)
        return concentration_map  # 单路，策略与监督均用全分辨率
```

- 无 coarse 池化，策略分布与监督 MSE 均基于全分辨率 concentration
- Stage2 输出含 NaN 防护（见 5.7）

### 5.3 策略分布与动作采样

```python
# 将 coarse concentration 视为 Dirichlet 参数
# 每个 (var, h, w) 位置对应一个 Dirichlet(alpha) 分布
concentration = coarse_conc.permute(0,1,3,4,2).reshape(-1, M)  # (B*V*H'*W', M)
dist = Dirichlet(concentration)
action_flat = dist.sample()  # 或 deterministic: concentration / sum
# reshape 回 (B, V, H', W', M) → (B, V, M, H', W')
# 扩展为全分辨率后参与 reward 计算
```

### 5.4 Reward 设计（短期 + 长期）

**短期 reward**（每步）：

1. 用扩展后的权重对各模型预测做加权 ensemble
2. SMAPE：`|pred-gt| / ((|pred|+|gt|)/2 + 1e-6)`
3. `r_main_norm`：SMAPE 分位数归一化
4. `r_rank_avg`：ensemble 相对单模型 RMSE 的排名
5. `r_gain_avg`：相对最佳单模型 RMSE 的提升比例
6. `reward_short = r_main_norm + r_rank_avg + r_gain_avg`

**长期 reward**（episode 结束时）：

- 累计 SSE/SMAPE，同样计算 rank/gain
- `reward = reward_short + long_term_weight * reward_long`

### 5.5 PPO 更新细节

#### 记忆 (PPOMemory)

```python
# 存储：weather_data, model_mses, forecasts, action_map, gt_next, log_prob, value, reward, done
# gt_next 用于监督 MSE 损失
```

#### 损失组成

```python
# PPO policy loss + entropy
actor_loss = -(min(surr1, surr2) + entropy_coef * entropy).mean()

# 监督 MSE（全分辨率权重）
full_weights = full_conc / full_conc.sum(dim=2, keepdim=True)
ensemble_full = (full_weights * forecasts_v).sum(dim=2)
sup_loss = F.mse_loss(ensemble_full, gt_target)

total_loss = actor_loss + sup_loss_weight * sup_loss
```

#### Critic 输入适配

- Critic 固定接收 16 维 `model_mses` 与 16 维 `action`
- PPO 中的 `model_mses` 与 `action` 为空间图，需在 H/W 上取均值得到 16 维：

```python
model_mses_flat = mses_map.mean(dim=(-1,-2)).view(B, -1)   # (B,16)
action_flat = action_map.mean(dim=(-1,-2)).view(B, -1)     # (B,16)
value = critic(weather_data, model_mses_flat, action_flat)
```

#### 梯度累积与 OOM 回退

- 默认 `minibatch_size=64`，`grad_accum_steps=1`
- 若 OOM，自动尝试 `grad_accum_steps` 2、4、8 倍，将 minibatch 拆成 micro-batch 累积梯度后再更新

### 5.6 训练期评估

- 每 5 个 episode 在 2015 年每月 1/10/20 的 `TEST_TIMES` 上评估
- 输出整体 RMSE + 各变量 RMSE
- 写入 `logs/eval_rmse_2015.csv`，`failed_times` 记录缓存缺失导致的跳过样本数

### 5.7 数值稳定性与 NaN 防护（trian_ppo_vfull）

PPO 训练中 Dirichlet concentration 若出现 NaN，会触发 `ValueError`。常见原因：

1. **缓存输入含 NaN/Inf**：forecast 或 GT 异常，导致 MSE map / 观测异常
2. **`exp(log_probs - old_log_probs)` 溢出**：差值过大时 `exp` 产生 Inf，梯度传播导致参数 NaN

`trian_ppo_vfull.py` 已实现以下防护：

| 位置 | 措施 |
|------|------|
| `compute_historical_mses_24h_map` | `var_f-var_gt` 与 `mse_map` 做 `nan_to_num`，MSE 上限 1e6 |
| `_load_forecasts_for_time` / `_get_observation` | weather、mses_map、forecasts 做 `nan_to_num` 与范围裁剪 |
| `Stage2WeightNet.forward` | logits clamp(-20,20)，concentration `nan_to_num` + clamp(min_conc, 1e3) |
| `_get_dist` | 检测非有限值并替换，`clamp_min(1e-6)` 后再构造 Dirichlet |
| PPO 更新 `ratio` | `log_ratio = (log_probs - old_log_probs).clamp(-20, 20)` 再 `exp` |

详见 `actor_6h_two_stage_architecture.md` 中「数值稳定性」一节。

---

## 6. 关键超参与可调参数

### PPO 脚本

| 参数 | train_ppo | trian_ppo_vfull | 说明 |
|------|-----------|-----------------|------|
| --minibatch-size | 64 | 64 | PPO minibatch |
| --grad-accum-steps | 1 | 1 | 梯度累积步数，OOM 时自动升高 |
| --sup-loss-weight | 1.0 | 1.0 | 监督 MSE 损失权重 |
| --eval-interval | 5 | 5 | 每 N 个 episode 评估一次 |
| --max-steps | 4 | 4 | 每 episode 步数 |
| --actor-lr | 1e-4 | 1e-4 | Actor 学习率 |
| --min-concentration | 0.01 | 0.01 | Dirichlet 最小浓度 |

注：`trian_ppo_vfull` 使用全分辨率策略，且内置 NaN 防护。

### 监督训练脚本 (`train_supervised_actor_6h_two_stage.py`)

| 参数 | 默认 | 说明 |
|------|------|------|
| --batch-size | 8 | 训练 batch |
| --accum-steps | 8 | 梯度累积 |
| --eval-interval | 1 | 每 N epoch 评估 |
| --epochs | 90 | 训练轮数 |

### Critic 预训练 (`main_offline_pretrain_critic_only.py`)

| 参数 | 默认 | 说明 |
|------|------|------|
| --micro_batch | 64 | micro batch |
| --accum_steps | 8 | 梯度累积 |
| --epochs | 100 | 最大 epoch |
| --scheduler | cosine | 学习率调度 |

---

## 7. 产物与日志

| 脚本 | 输出 |
|------|------|
| PPO (train_ppo / trian_ppo_vfull) | `logs/train_rewards.csv`、`logs/eval_rmse_2015.csv`、`models/ppo_actor_multi_var_*.pth` |
| 监督 (train_supervised_actor_6h_two_stage) | `logs/eval_metrics.csv`、`logs/best_eval_metrics.csv`、`models/best_actor.pth` |
| Critic (main_offline_pretrain_critic_only) | `models/critic_pretrained_best.pth` |

---

## 8. 实践建议

- 若 `BASE_MODELS` 仅 2 个，需使用对应的 2 模型 Critic checkpoint，或重新预训练 Critic
- OOM 时优先加大 `--grad-accum-steps`
- 缓存缺失会导致评估样本跳过，可通过 `eval_rmse_2015.csv` 的 `failed_times` 观察
- 监督与 PPO 的 `compute_historical_mses_24h_map` 逻辑一致，确保数据对齐
- 若出现 Dirichlet concentration NaN，优先使用 `trian_ppo_vfull.py`（含 NaN 防护），或检查缓存数据是否含 NaN/Inf
