# TwoStageActor 模型结构图

## 数据流概览

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    TwoStageActor 完整流程                                     │
└─────────────────────────────────────────────────────────────────────────────────────────────┘

  ┌──────────────────┐   ┌────────────────────────────┐   ┌──────────────────────────┐
  │  weather_data    │   │      model_mses            │   │      forecasts           │
  │  (B,V,H,W)       │   │ (B,V,M,H,W) 历史MSE空间图   │   │   (B,M,V,H,W) 基模型预报   │
  │  当前天气状态     │   │ V=4变 M=4模型              │   │   M=4模型 V=4变量        │
  └────────┬─────────┘   └──────────────┬─────────────┘   └─────────────┬────────────┘
           │                             │                               │
           ▼                             ▼                               │
  ┌────────────────────────────────────────────────────────┐              │
  │              preprocess_input_multi_var                 │              │
  │              (标准化/挤压维度 → B,V,H,W)                 │              │
  └────────────────────────────┬───────────────────────────┘              │
                                │                                          │
           ┌────────────────────┴────────────────────┐                     │
           ▼                                         │                     │
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│  Stage1FeatureNet: 通道合并后一次前向                                                          │
│  ─────────────────────────────────────────────────────────────────────────────────────────  │
│  所有变量在通道维合并: 每个变量 [var_weather(1ch) | var_mse_map(Mch)]，共 V 组并接 → (B, V*(1+M), H,W)  │
│                                                                                              │
│  shared_net:  Conv2d(V*(1+M), 8, 3×3) → ReLU → Conv2d(8,8,3×3) → ReLU → Conv2d(8, V*C, 1×1) │
│              in_ch=4×5=20, out_ch=V*C，reshape → (B, V, C, H, W)                              │
│                                                                                              │
│  输出: var_features (B, V, C, H, W)  一次前向，无逐变量循环                                    │
└────────────────────────────────────────────────┬────────────────────────────────────────────┘
                                                 │
                                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│  Stage2WeightNet: 所有变量通道合并后一次前向                                                    │
│  ─────────────────────────────────────────────────────────────────────────────────────────  │
│  所有变量在通道维合并: 每个变量 [forecasts_var(Mch) | feat_map(Cch)]，共 V 组并接 → (B, V*(M+C), H,W) │
│                                                                                              │
│  shared_net: Conv2d(V*(M+C), 32, 1×1) → ReLU → Conv2d(32,32,3×3) → ReLU → Conv2d(32, V*M, 1×1)  │
│             in_ch=4×28=112, out_ch=V*M=16，reshape → (B, V, M, H, W)                           │
│                                                                                              │
│  concentration = softplus(logits) + min_concentration (0.01)                                 │
│  输出: concentration (B, V, M, H, W)  一次前向，无逐变量循环                                    │
└────────────────────────────────────────────────┬────────────────────────────────────────────┘
                                                 │
                                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│  Ensemble 加权融合                                                                            │
│  ─────────────────────────────────────────────────────────────────────────────────────────  │
│  weights = concentration / concentration.sum(dim=2)   # 归一化为概率 (B,V,M,H,W)              │
│  ensemble_pred = Σ_m (weights * forecasts)            # (B,V,H,W)                             │
└────────────────────────────────────────────────┬────────────────────────────────────────────┘
                                                 │
                                                 ▼
                                          Loss = MSE(ensemble_pred, ground_truth)
```

## 模块层级结构

```
TwoStageActor
├── stage1: Stage1FeatureNet
│   └── shared_net: Sequential
│       ├── Conv2d(V*(1+M)=20, 8, 3×3, padding=1)
│       ├── ReLU()
│       ├── Conv2d(8, 8, 3×3, padding=1)
│       ├── ReLU()
│       └── Conv2d(8, V*C, 1×1)
│
└── stage2: Stage2WeightNet
    └── shared_net: Sequential       # 单一共享网络，无 ModuleList
        ├── Conv2d(V*(M+C)=112, 32, 1×1)
        ├── ReLU()
        ├── Conv2d(32, 32, 3×3, padding=1)
        ├── ReLU()
        └── Conv2d(32, V*M=16, 1×1)
```

## 张量维度流

| 阶段 | 名称 | 形状 |
|------|------|------|
| 输入 | weather_data | (B, V, H, W) 或 (B,1,1,V,H,W) |
| 预处理 | weather_data | (B, V, H, W) |
| Stage1 输入 | x = concat_all_vars [var_weather; var_mse_map] | (B, V*(1+M), H, W) |
| Stage1 输出 | var_features | (B, V, C, H, W) |
| Stage2 输入 | x = concat_all_vars [forecasts_var; feat_map] | (B, V*(M+C), H, W) |
| Stage2 输出 | concentration | (B, V, M, H, W) |
| 归一化 | weights | (B, V, M, H, W) Σ=1 |
| 融合 | ensemble_pred | (B, V, H, W) |
| 监督 | ground_truth | (B, V, H, W) |

**符号说明**: B=batch, V=NUM_VARIABLES=4, M=NUM_BASE_MODELS=4, C=stage1_channels=24, H×W=空间尺寸

## 设计要点

1. **两阶段分离**: Stage1 用"当前天气 + 历史MSE图"生成特征；Stage2 用"特征 + 当前预报"生成每像素权重。
2. **通道合并**: Stage1/Stage2 均在通道维合并所有变量（V*(1+M) 与 V*(M+C)），一次前向，无逐变量循环。
3. **Dirichlet 浓度**: 输出 softplus+ε 保证浓度为正，归一化后作为权重用于加权融合。
4. **空间感知**: 全程保持 H×W 空间分辨率，权重是逐像素的而非全局标量。

---

## 实现变体与脚本对照

| 脚本 | TwoStageActor 输出 | 说明 |
|------|-------------------|------|
| `train_supervised_actor_6h_two_stage.py` | 单路 concentration (B,V,M,H,W) | 监督学习，直接 MSE 损失 |
| `train_ppo_from_supervised_actor_frozen_critic.py` | 双路 full_conc + coarse_map | PPO：coarse 用于策略采样，full 用于监督 MSE |
| `trian_ppo_vfull.py` | 单路 concentration (B,V,M,H,W) | PPO：全分辨率用于策略+监督，无 coarse 池化 |

---

## 数值稳定性（NaN 防护）

PPO 训练中若缓存数据含 NaN/Inf 或 `exp(log_prob-old_log_prob)` 溢出，会导致 Dirichlet concentration 变为 NaN。`trian_ppo_vfull.py` 与部分监督脚本中已增加防护：

### Stage2WeightNet 输出防护

```python
# 代码位置：trian_ppo_vfull.py Stage2WeightNet.forward
logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
concentration = F.softplus(logits) + self.min_concentration
concentration = torch.nan_to_num(concentration, nan=min_conc, posinf=1e3, neginf=min_conc).clamp(min=min_conc, max=1e3)
```

### 缓存输入清洗

- `compute_historical_mses_24h_map`: 对 `var_f - var_gt` 与 `mse_map` 做 `nan_to_num`，MSE 上限 1e6
- `_load_forecasts_for_time` / `_get_observation`: 对 weather、mses_map、forecasts 做 `nan_to_num` 与范围裁剪

### PPO 更新中的 ratio 防溢出

```python
# 避免 exp(log_probs - old_log_probs) 在差值过大时溢出
log_ratio = (log_probs - old_log_probs[batch_idx]).clamp(-20.0, 20.0)
ratio = torch.exp(log_ratio)
```

### Dirichlet 构造前兜底

```python
# _get_dist: 若 concentration 含非有限值，替换并 clamp_min(1e-6) 后再构造 Dirichlet
if not torch.isfinite(flat_concentration).all():
    flat_concentration = torch.nan_to_num(flat_concentration, ...)
flat_concentration = flat_concentration.clamp_min(1e-6)
dist = Dirichlet(flat_concentration)
```

---

## 超参与可调项

| 参数 | 默认 | 说明 |
|------|------|------|
| stage1_channels | 24 | Stage1 每变量特征通道数 C |
| stage1_hidden | 8 | Stage1 中间卷积通道 |
| stage2_hidden | 32 | Stage2 中间卷积通道 |
| min_concentration | 0.01 | Dirichlet 最小浓度，保证数值稳定 |
