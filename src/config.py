# src/config.py
import torch

# -- Environment Configurations --
# 从 earth2studio.data 中选择变量
VARIABLES = ["t850","z500","v925","u850"]
# 基础天气模型列表 (从 earth2studio.models 加载)
BASE_MODELS = ["Pangu6", "FuXi", "FengWu", "Aurora"] # 您可以添加更多模型，例如 "Aurora"
NUM_BASE_MODELS = len(BASE_MODELS)
UPDATE_EPOCHS = 20
PREDICT_TIME = 4  # 固定为4个时间步（6小时×4=24小时），每个时间点只预测后24小时。如需更长预测请拆分到多个连续时间点            
# 使用的数据源

FORECAST_LEAD_TIME_HOURS = 6 # 预报的未来时间

# -- RL Agent Configurations --
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
ACTOR_LR = 1e-4 # Actor学习率
CRITIC_LR = 1e-3 # Critic学习率
GAMMA = 0.99  # 折扣因子
TAU = 0.005 # 目标网络软更新系数
BATCH_SIZE = 64  # 训练批次大小（从 replay buffer 采样的批次数）
BUFFER_SIZE = 3500 # 经验回放池大小
BIAS = 30
IS_COLLECT_OFFLINE_DATA = True 

# -- Training Configurations --
NUM_TRAINING_EPISODES = 1000 # 总训练回合数
MAX_STEPS_PER_EPISODE = 7# 每个回合的最大步数 (例如，预测一周)
EXPLORATION_NOISE = 0.1 # 探索噪声的标准差
UPDATE_INTERVAL = 1

# -- Network Architecture Configurations --
# 用于处理天气数据的CNN特征提取器的参数
CNN_FEATURE_CHANNELS = 16 # CNN输出的特征通道数
LATENT_DIM = 128 # 隐藏层维度

# -- Prediction Cache Configurations --
# 预测缓存目录，用于保存各个模型的预测结果，避免重复推理
PREDICTION_CACHE_DIR = "./predictions_cache"
USE_PREDICTION_CACHE = True  # 是否启用预测缓存

# 完整预测缓存目录（保存所有69个变量）
# 路径结构: {FULL_PREDICTION_CACHE_DIR}/{model_name}/{time_str}/{variable}.npy
FULL_PREDICTION_CACHE_DIR = "./weather_cache"
SAVE_FULL_PREDICTION = True  # 是否保存完整预测（所有变量）

# -- Weather Data Cache Configurations --
# 天气数据（Ground Truth）缓存目录，用于保存从 WB2 获取的数据，避免重复下载
# 路径结构: {WEATHER_CACHE_DIR}/{变量组合}/{time_str}.npz
WEATHER_CACHE_DIR = "./weather_cache"
USE_WEATHER_CACHE = True  # 是否启用天气数据缓存

# -- 统一的测试和可视化配置 --
# 这些配置用于对齐三个版本的可视化脚本：
#   - main_cached_2022_vis.py
#   - main_cached_multi_var_vis.py
#   - main_cached_single_var_vis.py

# 测试间隔和绘图间隔
TEST_INTERVAL = 5       # 每隔多少个 episode 进行一次评估
PLOT_INTERVAL = 5       # 每隔多少个 episode 更新一次图表

# 训练时间范围
from datetime import datetime
TRAIN_START_DATE = datetime(2022, 1, 1)
TRAIN_END_DATE = datetime(2022, 12, 31)

# 测试时间点
TEST_TIMES = [datetime(2015, d, 1) for d in range(1, 13)] + [datetime(2015, d, 10) for d in range(1, 13)] + [datetime(2015, d, 20) for d in range(1, 13)]  # 2015-01-01 to 2015-12-20

# 是否在缓存都存在时跳过 prefetch
SKIP_PREFETCH_IF_CACHE_EXISTS = True

# GPU 调试信息
DEBUG_GPU_MEMORY = True