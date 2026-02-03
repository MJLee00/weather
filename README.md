# 🌤️ Weather Model Ensemble - 多模型天气预报集成学习项目

基于强化学习和监督学习的多天气预报模型权重自适应集成框架，使用 DDPG 算法和监督学习方法动态融合 Pangu6、FuXi、FengWu、Aurora 等先进天气模型的预测结果，提升整体预报精度。

---

## 📁 项目结构

```
weather-main/
├── 🚀 main_cached_2022_vis.py           # 主入口：2022年训练 + 可视化
├── 🚀 main_cached_multi_var_vis.py      # 主入口：多变量版 + 可视化
├── 🚀 main_cached_multi_var_vis_vphase2.py  # 主入口：多变量 Phase2
├── 🚀 main_cached_single_var_vis.py     # 主入口：单变量版 + 可视化
│
├── 📂 scripts/                     # 脚本目录
│   ├── main.py                     # 基础入口
│   ├── main_cached.py              # 缓存版入口
│   ├── main_cached_2022.py         # 2022年训练版本
│   ├── main_cached_multi_var.py    # 多变量版本
│   ├── main_cached_single_var.py   # 单变量版本
│   ├── train/                      # 训练脚本
│   │   ├── train_supervised_direct_loss.py      # 监督学习（直接Loss）
│   │   ├── train_supervised_direct_loss_normalized.py  # 归一化版本
│   │   └── train_supervised_multi_var.py        # 监督学习（mse倒数）
│   ├── generate/                   # 缓存生成脚本
│   │   ├── generate_cache.py       # 主缓存生成器
│   │   ├── generate_cache_2015_test.py  # 2015年测试数据
│   │   └── generate_cache_2020_test.py  # 2020年测试数据
│   ├── eval/                       # 评估脚本
│   │   ├── eval_single_var_models.py    # 单变量模型评估
│   │   ├── evaluate_models_rmse.py      # 多模型对比评估
│   │   ├── plot_eval_results.py         # 绘制评估结果
│   │   └── compare_cached_single_var.py # 对比单变量模型
│   ├── test/                       # 测试脚本
│   │   ├── test_model.py           # 基础模型测试
│   │   ├── test_model_no_gt.py     # 无真值测试
│   │   ├── test_model_historical.py # 历史数据测试
│   │   └── ...
│   └── utils/                      # 工具脚本
│       ├── load.py                 # 数据加载工具
│       └── run_all_variables.sh    # 批量运行脚本
│
├── 📂 src/                         # 核心源代码
│   ├── config.py                   # 全局配置
│   ├── agent*.py                   # DDPG Agent 实现
│   ├── networks*.py                # 神经网络定义
│   ├── environment*.py             # 环境实现
│   ├── replay_buffer*.py           # 经验回放
│   └── training/                   # 训练模块
│
├── 📂 earth2studio/                # NVIDIA Earth2Studio 扩展
├── 📂 weather_cache/               # 天气数据缓存（gitignore）
├── 📂 predictions_cache/           # 模型预测缓存（gitignore）
└── 📂 output_all/                  # 输出结果（gitignore）
```

---

## 🎯 核心概念

### 天气变量
项目关注以下 4 个关键气象变量：
- **t850**: 850 hPa 气温
- **z500**: 500 hPa 位势高度
- **v925**: 925 hPa 经向风速
- **u850**: 850 hPa 纬向风速

### 基础模型
集成以下 4 个预训练天气预报模型：
- **Pangu6**: 华为盘古气象模型
- **FuXi**: 复旦复熙模型
- **FengWu**: 风无模型
- **Aurora**: 微软极光模型

### 训练策略
- **强化学习 (DDPG)**: 根据历史预测误差动态调整模型权重
- **监督学习**: 直接学习最优权重组合

---

## 📜 文件详解

### 🚀 主入口文件 (main_*.py)

| 文件 | 功能描述 |
|------|----------|
| `main.py` | 基础入口，调用在线训练（需实时加载模型推理） |
| `main_cached.py` | **缓存版入口**：使用预计算的缓存数据训练，无需加载大模型 |
| `main_cached_2022.py` | 2022年全年训练 + 2015年测试的缓存版本 |
| `main_cached_2022_vis.py` | **带可视化**：训练过程中实时绘制 reward 曲线、权重变化图 |
| `main_cached_single_var.py` | **单变量版**：每个气象变量独立训练权重组合 |
| `main_cached_single_var_vis.py` | 单变量版 + 可视化 |
| `main_cached_multi_var.py` | **多变量版**：4变量 × 4模型 = 16权重联合训练 |
| `main_cached_multi_var_vis.py` | 多变量版 + 可视化 |
| `main_cached_multi_var_vis_vphase2.py` | 多变量版 Phase2 优化 |

#### 使用示例

```bash
# 带可视化的训练（推荐，主目录入口）
python main_cached_2022_vis.py --max-steps 7 --output-dir ./output/my_exp

# 单变量可视化训练
python main_cached_single_var_vis.py --variable t850

# 多变量可视化训练
python main_cached_multi_var_vis.py

# 基础版本（在 scripts/ 目录下）
python scripts/main_cached.py
python scripts/main_cached_2022.py
python scripts/main_cached_single_var.py -v z500
python scripts/main_cached_multi_var.py
```

---

### 📚 训练脚本 (train_*.py)

| 文件 | 训练方法 | 损失函数 | 权重数量 |
|------|----------|----------|----------|
| `train_supervised_multi_var.py` | 监督学习 | MSE(预测权重, 最优权重) | 16 |
| `train_supervised_direct_loss.py` | **监督学习（直接Loss）** | MSE(加权预测, 真实值) | 16 |
| `train_supervised_direct_loss_normalized.py` | 监督学习 + 变量归一化 | MSE(归一化加权预测, 归一化真实值) | 16 |

#### 核心区别

**`train_supervised_multi_var.py`**
```
输入: 当前天气数据 + 历史MSE（16个）
输出: 预测权重（16个）
Loss: MSE(predicted_weights, optimal_weights)
目标: 让预测的权重接近最优权重
```

**`train_supervised_direct_loss.py`** ⭐ 推荐
```
输入: 当前天气数据 + 历史MSE（16个）
输出: 预测权重（16个）
Loss: MSE(weighted_ensemble_prediction, ground_truth)
目标: 直接优化最终预测误差，端到端训练
```

**`train_supervised_direct_loss_normalized.py`**
```
相比 direct_loss:
- 训练时对每个变量独立归一化
- 避免数值范围大的变量（如 z500）主导 Loss
```

#### 使用示例

```bash
# 直接预测 Loss 版本（推荐）
python scripts/train/train_supervised_direct_loss.py

# 标准监督学习版本
python scripts/train/train_supervised_multi_var.py

# 归一化版本
python scripts/train/train_supervised_direct_loss_normalized.py
```

---

### 📊 评估脚本 (eval_*.py)

| 文件 | 功能描述 |
|------|----------|
| `eval_single_var_models.py` | 评估单变量模型的所有 checkpoint，输出 RMSE 曲线 |
| `evaluate_models_rmse.py` | 对比评估多个模型（DDPG vs 监督学习），生成 Markdown 报告 |
| `plot_eval_results.py` | 绘制评估结果可视化图表 |

#### 评估指标

- **Overall RMSE**: 对所有数据点（所有变量、所有时间步、所有空间点）计算 RMSE
- **Var Avg RMSE**: 先对每个变量分别计算 RMSE，再取平均

#### 使用示例

```bash
# 评估单变量模型（指定变量）
python scripts/eval/eval_single_var_models.py --variable u850

# 评估多个模型并生成报告
python scripts/eval/evaluate_models_rmse.py
# 输出: model_evaluation_results_v2.md
```

---

### 🔧 缓存生成脚本 (generate_*.py)

| 文件 | 功能描述 | 缓存内容 |
|------|----------|----------|
| `generate_cache.py` | **主缓存生成器**：2015-2022年数据 | 天气数据 + 模型预测 |
| `generate_cache_2015_test.py` | 2015年测试数据缓存 | 每月1号、10号、20号 |
| `generate_cache_2020_test.py` | 2020年测试数据缓存 | 每月1号 |

#### 缓存策略

1. **天气数据缓存** (`weather_cache/`)
   - 4个评估变量的 ERA5 再分析数据（Ground Truth）
   - 路径: `weather_cache/{变量组合}/{时间戳}.npz`

2. **模型预测缓存** (`predictions_cache/`)
   - 4个模型的预测结果（4变量 × 4时间步）
   - 路径: `predictions_cache/{模型名}/{时间戳}.npy`

3. **完整变量缓存** (`weather_cache/by_var/`)
   - 模型推理所需的所有变量（69+个）
   - 路径: `weather_cache/by_var/{时间戳}/{变量名}.npy`

#### 使用示例

```bash
# 生成主缓存（2015-2022年，耗时较长）
CUDA_VISIBLE_DEVICES=0 python scripts/generate/generate_cache.py

# 只生成2015年测试数据缓存
CUDA_VISIBLE_DEVICES=0 python scripts/generate/generate_cache_2015_test.py

# 生成2020年测试数据缓存
CUDA_VISIBLE_DEVICES=0 python scripts/generate/generate_cache_2020_test.py
```

#### 缓存数据格式

```python
# 天气数据缓存 (.npz)
{
    'weather_data': np.array([1, 1, 4, 720, 1440]),  # [B, T, V, H, W]
    'coords': {'lat': ..., 'lon': ..., 'time': ...}
}

# 预测缓存 (.npy)
np.array([1, 4, 4, 719, 1440])  # [B, T, V, H, W]
# T=4 表示 6h×4=24小时预测
```

---

### 🧪 测试脚本 (test_*.py)

| 文件 | 功能描述 |
|------|----------|
| `test_model.py` | 基础模型测试 |
| `test_model_historical.py` | 历史数据测试 |
| `test_model_no_gt.py` | 无真值测试（纯推理模式） |
| `test_supervised_2015.py` | 2015年监督学习模型测试 |
| `test_compare_single_multi.py` | 对比单变量和多变量模型 |
| `compare_cached_single_var.py` | 对比缓存的单变量模型 |

---

## ⚙️ 配置说明 (`src/config.py`)

### 环境配置

```python
VARIABLES = ["t850", "z500", "v925", "u850"]  # 目标变量
BASE_MODELS = ["Pangu6", "FuXi", "FengWu", "Aurora"]  # 基础模型
PREDICT_TIME = 4  # 预测时间步数（每步6小时，共24小时）
FORECAST_LEAD_TIME_HOURS = 6  # 预测间隔
```

### 强化学习配置

```python
DEVICE = "cuda:0"
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
GAMMA = 0.99
TAU = 0.005
BATCH_SIZE = 64
BUFFER_SIZE = 3500
```

### 训练配置

```python
NUM_TRAINING_EPISODES = 1000  # 总训练回合数
MAX_STEPS_PER_EPISODE = 7     # 每回合最大步数
EXPLORATION_NOISE = 0.1       # 探索噪声
UPDATE_INTERVAL = 1           # 更新间隔
```

### 缓存配置

```python
PREDICTION_CACHE_DIR = "./predictions_cache"
WEATHER_CACHE_DIR = "./weather_cache"
USE_PREDICTION_CACHE = True
USE_WEATHER_CACHE = True
```

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r src/requirements.txt

# 确保 NVIDIA Earth2Studio 已安装
pip install earth2studio
```

### 2. 生成缓存（首次运行必需）

```bash
# 生成训练和测试所需的缓存数据
# 这一步需要较长时间（数小时到数天，取决于数据量）
CUDA_VISIBLE_DEVICES=0 python scripts/generate/generate_cache.py
```

### 3. 开始训练

```bash
# 方式1：强化学习训练（带可视化，推荐）
python main_cached_2022_vis.py --output-dir ./output/rl_exp

# 方式2：监督学习训练
python scripts/train/train_supervised_direct_loss.py

# 方式3：单变量独立训练（带可视化）
python main_cached_single_var_vis.py -v t850
```

### 4. 评估模型

```bash
# 评估并生成报告
python scripts/eval/evaluate_models_rmse.py
```

---

## 📈 模型架构

### DDPG Agent（4权重共享）

```
输入:
├── 天气数据: [B, T, V, H, W] 经 CNN 编码
└── 历史MSE: [4] (每个模型的平均MSE)

Actor 网络:
├── CNN Feature Extractor
├── Flatten + FC Layers
└── Softmax → 4个权重

Critic 网络:
├── State Encoder (同 Actor)
├── Action Encoder
└── FC Layers → Q值
```

### 监督学习模型（16权重独立）

```
输入:
├── 天气数据: [4, H, W] (4变量)
└── 历史MSE: [16] (4变量 × 4模型)

网络:
├── Variable-wise CNN Encoder
├── MSE Embedding
├── Fusion Layer
└── Per-variable Softmax → [4, 4] 权重矩阵
```

---

## 📊 实验结果

训练完成后，结果保存在以下目录：

```
output_*/
├── models/           # 模型 checkpoint
├── best_model/       # 最佳模型
├── eval_results/     # 评估结果 CSV
└── plots/            # 可视化图表
    ├── reward_curve.png      # 奖励曲线
    ├── weights_evolution.png # 权重演变
    └── rmse_comparison.png   # RMSE 对比
```

---

## 📝 常见问题

### Q: 缓存数据占用多少空间？
A: 完整的 2015-2022 年缓存约需 **100-200GB** 存储空间。

### Q: 训练需要多少显存？
A: 
- 缓存版训练：约 **8-16GB**
- 在线推理版：约 **32-40GB**（需同时加载多个大模型）

### Q: 如何在多 GPU 上训练？
A: 修改 `train_supervised_direct_loss.py` 中的 `GPU_IDS` 和 `USE_DATA_PARALLEL` 配置。

---

## 📄 License

MIT License

---

## 🔗 参考

- [NVIDIA Earth2Studio](https://github.com/NVIDIA/earth2studio)
- [Pangu Weather](https://github.com/198808xc/Pangu-Weather)
- [FuXi](https://github.com/tpys/FuXi)
- [FengWu](https://github.com/OpenEarthLab/FengWu)
- [Aurora](https://microsoft.github.io/aurora/)
