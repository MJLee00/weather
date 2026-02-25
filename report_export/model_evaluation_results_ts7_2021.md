# 气象模型评估报告：RMSE 与 ACC 综合对比

**评估时间**: 2026-02-07 20:06:35

**测试数据**: 2015年1月1日 - 2015年12月20日 (共36天)

**变量**: t850, z500, v925, u850

**基础模型**: Pangu6, FuXi, FengWu, Aurora

---

## 📐 评估指标公式说明

### 1. 整体 RMSE (Overall RMSE)

直接对所有数据点（所有变量、所有时间步、所有空间点）统一计算：

$$\text{Overall RMSE} = \sqrt{\frac{1}{N_{total}} \sum_{v=1}^{V} \sum_{t=1}^{T} \sum_{lat} \sum_{lon} (f_{v,t,lat,lon} - g_{v,t,lat,lon})^2}$$

其中：
- $f$ = 预测值 (forecast)
- $g$ = 真实值 (ground truth)
- $V$ = 变量数量, $T$ = 时间步数
- $N_{total}$ = 所有数据点的总数

**特点**：数值范围大的变量（如 z500 ~数万 gpm）会**主导**这个指标。

### 2. 变量平均 RMSE (Var Avg RMSE)

先对每个变量**单独**计算 RMSE，再取**算术平均**：

$$\text{RMSE}_v = \sqrt{\frac{1}{N_v} \sum_{t} \sum_{lat} \sum_{lon} (f_{v,t,lat,lon} - g_{v,t,lat,lon})^2}$$

$$\text{Var Avg RMSE} = \frac{1}{V} \sum_{v=1}^{V} \text{RMSE}_v$$

**特点**：每个变量权重相等，不会被大数值变量主导。

### 3. ACC (Anomaly Correlation Coefficient)

ACC 是气象领域标准的评估指标，用于衡量预测场与真实场的**空间模式相似度**：

$$\text{ACC} = \frac{\sum_{i} w_i (f'_i - \bar{f'}) (g'_i - \bar{g'})}{\sqrt{\sum_{i} w_i (f'_i - \bar{f'})^2} \cdot \sqrt{\sum_{i} w_i (g'_i - \bar{g'})^2}}$$

其中：
- $f' = f - C$ (预测异常场，$C$ 为气候态)
- $g' = g - C$ (观测异常场)
- $\bar{f'}, \bar{g'}$ = 加权空间均值
- $w_i = \cos(lat_i)$ (纬度权重，补偿不同纬度格点面积差异)
- 求和范围为空间维度 (lat, lon)

**取值范围**：$[-1, 1]$，越接近 **1** 表示预测越准确。

---

## 📊 模型性能评估综合表

| Model | Overall RMSE ↓ | Var Avg RMSE ↓ | RMSE (t850) | RMSE (z500) | RMSE (v925) | RMSE (u850) | Overall ACC ↑ | ACC (t850) | ACC (z500) | ACC (v925) | ACC (u850) |
|-------|----------------|----------------|-------------|-------------|-------------|-------------|---------------|------------|------------|------------|------------|
| Pangu6 | 20.9053 | 11.1714 | 0.6531 | 41.7747 | 1.0894 | 1.1685 | 0.9946 | 1.0000 | 1.0000 | 0.9862 | 0.9920 |
| FuXi | 19.5911 | 10.4547 | 0.6704 | 39.1508 | 0.9674 | 1.0303 | 0.9955 | 1.0000 | 1.0000 | 0.9887 | 0.9935 |
| FengWu | 20.3630 | 10.8197 | 0.5551 | 40.6946 | 0.9937 | 1.0355 | 0.9945 | 1.0000 | 1.0000 | 0.9854 | 0.9925 |
| Aurora | 17.0459 | 9.0753 | 0.4950 | 34.0658 | 0.8447 | 0.8958 | 0.9962 | 1.0000 | 1.0000 | 0.9904 | 0.9946 |
| **DDPG_bs64 (Ours)** | **15.1973** | **8.1487** | 0.4992 | 30.3656 | 0.8361 | 0.8939 | **0.9964** | 1.0000 | 1.0000 | 0.9908 | 0.9947 |
| **SingleVar_DDPG_vts7 (Ours)** | **16.7242** | **8.9044** | 0.4861 | 33.4228 | 0.8244 | 0.8845 | **0.9964** | 1.0000 | 1.0000 | 0.9909 | 0.9947 |
| **MultiVar_DDPG_vts7 (Ours)** | **15.5687** | **8.3494** | 0.5119 | 31.1074 | 0.8509 | 0.9272 | **0.9962** | 1.0000 | 1.0000 | 0.9905 | 0.9943 |

### LaTeX 格式

```latex
\begin{table*}[htbp]
\centering
\caption{Model Performance Comparison on Weather Forecasting}
\label{tab:model_comparison}
\resizebox{\textwidth}{!}{
\begin{tabular}{lccccccccccc}
\toprule
\textbf{Model} & \textbf{RMSE$\downarrow$} & \textbf{Var Avg RMSE$\downarrow$} & \textbf{RMSE$_{t850}$} & \textbf{RMSE$_{z500}$} & \textbf{RMSE$_{v925}$} & \textbf{RMSE$_{u850}$} & \textbf{ACC$\uparrow$} & \textbf{ACC$_{t850}$} & \textbf{ACC$_{z500}$} & \textbf{ACC$_{v925}$} & \textbf{ACC$_{u850}$} \\
\midrule
Pangu6 & 20.9053 & 11.1714 & 0.6531 & 41.7747 & 1.0894 & 1.1685 & 0.9946 & 1.0000 & 1.0000 & 0.9862 & 0.9920 \\
FuXi & 19.5911 & 10.4547 & 0.6704 & 39.1508 & 0.9674 & 1.0303 & 0.9955 & 1.0000 & 1.0000 & 0.9887 & 0.9935 \\
FengWu & 20.3630 & 10.8197 & 0.5551 & 40.6946 & 0.9937 & 1.0355 & 0.9945 & 1.0000 & 1.0000 & 0.9854 & 0.9925 \\
Aurora & 17.0459 & 9.0753 & 0.4950 & 34.0658 & 0.8447 & 0.8958 & 0.9962 & 1.0000 & 1.0000 & 0.9904 & 0.9946 \\
\midrule
\textbf{DDPG\_bs64 (Ours)} & \textbf{15.1973} & \textbf{8.1487} & 0.4992 & 30.3656 & 0.8361 & 0.8939 & \textbf{0.9964} & 1.0000 & 1.0000 & 0.9908 & 0.9947 \\
\textbf{SingleVar\_DDPG\_vts7 (Ours)} & \textbf{16.7242} & \textbf{8.9044} & 0.4861 & 33.4228 & 0.8244 & 0.8845 & \textbf{0.9964} & 1.0000 & 1.0000 & 0.9909 & 0.9947 \\
\textbf{MultiVar\_DDPG\_vts7 (Ours)} & \textbf{15.5687} & \textbf{8.3494} & 0.5119 & 31.1074 & 0.8509 & 0.9272 & \textbf{0.9962} & 1.0000 & 1.0000 & 0.9905 & 0.9943 \\
\bottomrule
\end{tabular}
}
\end{table*}
```

---

## 📋 集成模型详细结果

### DDPG_bs64

**描述**: DDPG模型 (batch_size=64, 2022年训练)

**测试样本数**: 36

#### 汇总指标

| 指标 | 值 |
|------|----|
| 整体 RMSE (Overall) | 15.197277 |
| 变量平均 RMSE (Var Avg) | 8.148705 |
| 整体 ACC | 0.996381 |

#### 各变量 RMSE & ACC

| 变量 | RMSE | ACC |
|------|------|-----|
| t850 | 0.499206 | 1.000000 |
| z500 | 30.365648 | 1.000000 |
| v925 | 0.836056 | 0.990800 |
| u850 | 0.893909 | 0.994723 |

#### 各基础模型指标 (未集成)

| 模型 | RMSE | ACC |
|------|------|-----|
| Pangu6 | 20.905291 | 0.994556 |
| FuXi | 19.591093 | 0.995534 |
| FengWu | 20.363024 | 0.994489 |
| Aurora | 17.045904 | 0.996234 |

#### 平均权重

| 模型 | 权重 |
|------|------|
| Pangu6 | 0.144647 |
| FuXi | 0.292995 |
| FengWu | 0.125238 |
| Aurora | 0.437120 |

#### 训练过程可视化

**Reward组件演化**:
![Reward Components](orig_vts7/plots/reward_components.png)

**Reward曲线**:
![Reward Curves](orig_vts7/plots/reward_curves.png)

**权重演化**:
![Weight Evolution](orig_vts7/plots/weight_evolution.png)

---

### SingleVar_DDPG_vts7

**描述**: 单变量DDPG组合 (4个独立模型, 每变量4权重, vts7)

**测试样本数**: 36

#### 汇总指标

| 指标 | 值 |
|------|----|
| 整体 RMSE (Overall) | 16.724171 |
| 变量平均 RMSE (Var Avg) | 8.904443 |
| 整体 ACC | 0.996404 |

#### 各变量 RMSE & ACC

| 变量 | RMSE | ACC |
|------|------|-----|
| t850 | 0.486139 | 1.000000 |
| z500 | 33.422791 | 1.000000 |
| v925 | 0.824375 | 0.990894 |
| u850 | 0.884475 | 0.994722 |

#### 各基础模型指标 (未集成)

| 模型 | RMSE | ACC |
|------|------|-----|
| Pangu6 | 20.905291 | 0.994556 |
| FuXi | 19.591093 | 0.995534 |
| FengWu | 20.363024 | 0.994489 |
| Aurora | 17.045904 | 0.996234 |

#### 平均权重

| 变量 | Pangu6 | FuXi | FengWu | Aurora |
|------|------|------|------|------|
| t850 | 0.0186 | 0.0028 | 0.1956 | 0.7830 |
| z500 | 0.0116 | 0.0206 | 0.0190 | 0.9488 |
| v925 | 0.0017 | 0.2359 | 0.0701 | 0.6923 |
| u850 | 0.0208 | 0.0776 | 0.0445 | 0.8571 |

#### 训练过程可视化

##### t850变量

**Reward组件演化**:
![t850 Reward Components](single_vts7/plots/t850/final_reward_components.png)

**Reward曲线**:
![t850 Reward Curves](single_vts7/plots/t850/final_reward_curves.png)

**权重演化**:
![t850 Weight Evolution](single_vts7/plots/t850/final_weight_evolution.png)

##### z500变量

**Reward组件演化**:
![z500 Reward Components](single_vts7/plots/z500/final_reward_components.png)

**Reward曲线**:
![z500 Reward Curves](single_vts7/plots/z500/final_reward_curves.png)

**权重演化**:
![z500 Weight Evolution](single_vts7/plots/z500/final_weight_evolution.png)

##### v925变量

**Reward组件演化**:
![v925 Reward Components](single_vts7/plots/v925/reward_components.png)

**Reward曲线**:
![v925 Reward Curves](single_vts7/plots/v925/reward_curves.png)

**权重演化**:
![v925 Weight Evolution](single_vts7/plots/v925/weight_evolution.png)

##### u850变量

**Reward组件演化**:
![u850 Reward Components](single_vts7/plots/u850/final_reward_components.png)

**Reward曲线**:
![u850 Reward Curves](single_vts7/plots/u850/final_reward_curves.png)

**权重演化**:
![u850 Weight Evolution](single_vts7/plots/u850/final_weight_evolution.png)

---

### MultiVar_DDPG_vts7

**描述**: 多变量统一DDPG (1个模型, 16权重, vts7)

**测试样本数**: 36

#### 汇总指标

| 指标 | 值 |
|------|----|
| 整体 RMSE (Overall) | 15.568658 |
| 变量平均 RMSE (Var Avg) | 8.349372 |
| 整体 ACC | 0.996209 |

#### 各变量 RMSE & ACC

| 变量 | RMSE | ACC |
|------|------|-----|
| t850 | 0.511909 | 1.000000 |
| z500 | 31.107449 | 1.000000 |
| v925 | 0.850917 | 0.990499 |
| u850 | 0.927209 | 0.994336 |

#### 各基础模型指标 (未集成)

| 模型 | RMSE | ACC |
|------|------|-----|
| Pangu6 | 20.905291 | 0.994556 |
| FuXi | 19.591093 | 0.995534 |
| FengWu | 20.363024 | 0.994489 |
| Aurora | 17.045904 | 0.996234 |

#### 平均权重

| 变量 | Pangu6 | FuXi | FengWu | Aurora |
|------|------|------|------|------|
| t850 | 0.2377 | 0.2741 | 0.2504 | 0.2378 |
| z500 | 0.2316 | 0.3087 | 0.2249 | 0.2348 |
| v925 | 0.2202 | 0.2268 | 0.2315 | 0.3216 |
| u850 | 0.2189 | 0.2041 | 0.3628 | 0.2142 |

#### 训练过程可视化

**Reward组件演化**:
![Reward Components](singleinone_vts7/plots/reward_components.png)

**Reward曲线**:
![Reward Curves](singleinone_vts7/plots/reward_curves.png)

**权重演化**:
![Weight Evolution](singleinone_vts7/plots/weight_evolution.png)

---

## 📌 总结与说明

### 指标解读

- **RMSE (均方根误差)**：值越**小**越好，反映预测值与真实值的绝对误差大小
- **ACC (异常相关系数)**：值越**大**（接近1）越好，反映预测场与真实场的空间模式相似度

### 两种 RMSE 的区别

| 指标 | 计算方式 | 优点 | 缺点 |
|------|----------|------|------|
| 整体 RMSE | 所有数据点一起计算 | 反映总体预测误差 | 被大数值变量主导 |
| 变量平均 RMSE | 先按变量计算再平均 | 公平对待每个变量 | 可能忽略重要变量的误差 |

### 变量说明

| 变量 | 含义 | 典型数值范围 |
|------|------|-------------|
| t850 | 850hPa温度 | ~250-310 K |
| z500 | 500hPa位势高度 | ~4800-5900 gpm |
| v925 | 925hPa经向风 | ~-30-30 m/s |
| u850 | 850hPa纬向风 | ~-30-30 m/s |
