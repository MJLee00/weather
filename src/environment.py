# src/environment.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import earth2studio.data as data
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import importlib
import earth2studio.run as run
from earth2studio.io import ZarrBackend

# 假设 src.config 是一个配置文件，其中定义了所有大写常量
import os

try:
    from src.config import (
        DEVICE, VARIABLES, BASE_MODELS, NUM_BASE_MODELS, BIAS,
        FORECAST_LEAD_TIME_HOURS, PREDICT_TIME, MAX_STEPS_PER_EPISODE,
        PREDICTION_CACHE_DIR, USE_PREDICTION_CACHE
    )
except ImportError:
    # 临时占位符，以便代码可以在没有外部 config 文件时运行，但生产环境必须定义这些常量
    print("WARNING: Using placeholder configuration. Please ensure src/config.py exists.")
    DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    VARIABLES = ['t2m', 'z500'] 
    BASE_MODELS = ['FCN', 'Pangu'] # 示例模型
    NUM_BASE_MODELS = len(BASE_MODELS)
    FORECAST_LEAD_TIME_HOURS = 6
    PREDICT_TIME = 8 # 48小时
    MAX_STEPS_PER_EPISODE = 100
    PREDICTION_CACHE_DIR = "./predictions_cache"
    USE_PREDICTION_CACHE = True 
    
# =========================================================================
# 辅助函数: 预测缓存管理
# =========================================================================

def _get_cache_path(model_name: str, start_time: datetime, cache_dir: str = None) -> str:
    """
    生成预测缓存文件的路径。
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        cache_dir: 缓存目录
    
    返回:
        缓存文件的完整路径
    """
    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR
    
    # 将时间格式化为文件名安全的字符串
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    
    # 创建模型专属子目录
    model_cache_dir = os.path.join(cache_dir, model_name)
    
    return os.path.join(model_cache_dir, f"{time_str}.npy")


def load_cached_prediction(model_name: str, start_time: datetime, cache_dir: str = None):
    """
    尝试加载缓存的预测结果。
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        cache_dir: 缓存目录
    
    返回:
        numpy数组 (如果缓存存在) 或 None (如果不存在)
    """
    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    
    if os.path.exists(cache_path):
        try:
            prediction = np.load(cache_path)
            print(f"✅ Loaded cached prediction for {model_name} at {start_time}")
            return prediction
        except Exception as e:
            print(f"⚠️ Failed to load cache for {model_name}: {e}")
            return None
    
    return None


def save_prediction_cache(model_name: str, start_time: datetime, prediction: np.ndarray, cache_dir: str = None):
    """
    保存预测结果到缓存。
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        prediction: 要保存的预测结果 (numpy数组)
        cache_dir: 缓存目录
    """
    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR
    
    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    
    # 确保目录存在
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    
    try:
        np.save(cache_path, prediction)
        print(f"💾 Saved prediction cache for {model_name} at {start_time}")
    except Exception as e:
        print(f"⚠️ Failed to save cache for {model_name}: {e}")


# =========================================================================
# 辅助函数: 安全加载模型到指定设备
# =========================================================================

def safe_load_model(model_class, target_gpu_index):
    """
    尝试将模型加载到指定的 GPU 索引上。

    参数:
        model_class: 要加载的模型类。
        target_gpu_index (int): 目标 GPU 的编号 (例如 0, 1, 2, ...)。

    返回:
        model_instance: 成功加载的模型实例。
    
    抛出:
        RuntimeError: 如果加载失败。
    """
    num_gpus = torch.cuda.device_count()
    
    if torch.cuda.is_available() and target_gpu_index < num_gpus:
        # 目标是 GPU
        device = torch.device(f'cuda:{target_gpu_index}')
    else:
        # 目标 GPU 不可用或 CUDA 不可用，回退到 CPU
        device = torch.device('cpu')
        
        if torch.cuda.is_available() and target_gpu_index >= num_gpus:
            print(f"⚠️ Target GPU index {target_gpu_index} out of range (max {num_gpus-1}). Loading model to CPU.")
        elif not torch.cuda.is_available():
            print("⚠️ CUDA not available. Loading model to CPU.")
    
    print(f"Attempting to load model to {device}...")
    try:
        # 使用 earth2studio 的默认包加载模型，并将其移动到目标设备
        model_package = model_class.load_default_package()
        model_instance = model_class.load_model(model_package).to(device)
        print(f"✅ Successfully loaded model to {device}")
        return model_instance
    except Exception as e:
        error_msg = f"❌ Failed to load model on {device}: {str(e)}"
        print(error_msg)
        raise RuntimeError(error_msg) from e

# =========================================================================
# 强化学习环境
# =========================================================================

class WeatherEnv(gym.Env):
    """一个为RL智能体设计的自定义天气预报环境"""
    
    # 元数据，与 gymnasium.Env 兼容
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(self, start_date=datetime(2022, 1, 1), end_date=datetime(2022, 6, 1)):
        super(WeatherEnv, self).__init__()
        
        # 加载数据源和基础模型
        self.data_source = data.WB2ERA5(cache=True)
        self.base_models = {}
        
        # 获取可用 GPU 数量
        num_gpus = torch.cuda.device_count()
        
        # 迭代加载模型，固定使用 GPU 1
        for model_name in BASE_MODELS:
            try:
                module = importlib.import_module("earth2studio.models.px")
                model_class = getattr(module, model_name, None)
                if model_class is None:
                    print(f"Model {model_name} not found in earth2studio.models.px")
                    continue
                
                # --- 设备分配逻辑 ---
                if num_gpus > 1:
                    # 固定使用 GPU 1
                    model_instance = safe_load_model(model_class, 1)
                elif num_gpus > 0:
                    # 只有一个 GPU，使用 GPU 0
                    model_instance = safe_load_model(model_class, 0)
                else:
                    # 如果没有 GPU，加载到 CPU
                    model_instance = safe_load_model(model_class, 0) 
                
                self.base_models[model_name] = model_instance
                
            except Exception as e:
                print(f"Error loading model {model_name}: {str(e)}. Skipping.")
        
        print(f"Loaded base models: {list(self.base_models.keys())}")
        
        self.lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        self.start_date = start_date
        self.end_date = end_date
        self.current_time = self.start_date
        self.step_count = 0 
        
        self.error_buffer = []
        # 确定 observation space 的形状
        self.action_space = spaces.Box(low=0, high=1, shape=(NUM_BASE_MODELS,), dtype=np.float32)
        data_x, data_coords = self.get_cur_weather(start_date)
        
        lat, lon = int(data_coords['lat'][0]), int(data_coords['lon'][0])
        
        self.observation_space = spaces.Dict({
            "weather_data": spaces.Box(low=-np.inf, high=np.inf, shape=(len(VARIABLES), lat, lon), dtype=np.float32),
            "model_mses": spaces.Box(low=0, high=np.inf, shape=(NUM_BASE_MODELS,), dtype=np.float32)
        })

    def get_cur_weather(self, time):
        import time as _time
        MAX_RETRY = 100

        for k in range(MAX_RETRY):
            try:
                weather, coords = data.fetch_data(
                    self.data_source,
                    np.array([time], dtype="datetime64[ns]"),
                    VARIABLES,
                    device=DEVICE,
                )
                return weather, coords
            except Exception as e:
                print(f"⚠️ WB2 fetch failed (retry {k+1}/{MAX_RETRY}): {e}")
                _time.sleep(5)

        raise RuntimeError("WB2 fetch failed after max retries.")
    
    def calculate_detailed_metrics(self, predicted, actual):
        """计算详细的评估指标"""
        predicted_flat = predicted.flatten()
        actual_flat = actual.flatten()
        
        # 基本指标
        mse = mean_squared_error(actual_flat, predicted_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual_flat, predicted_flat)
        
        # 相关系数
        correlation, _ = pearsonr(actual_flat, predicted_flat)
        
        # 平均绝对百分比误差 (MAPE)
        mape = np.mean(np.abs((actual_flat - predicted_flat) / (actual_flat + 1e-8))) * 100
        
        # 标准化RMSE (NRMSE)
        nrmse = rmse / (np.max(actual_flat) - np.min(actual_flat))
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'correlation': correlation,
            'nrmse': nrmse
        }


    def _get_observation(self, time, mses):

        weather_data, _ = self.get_cur_weather(time)
        return {"weather_data": weather_data, "model_mses": mses}

    def reset(self, seed=None, options=None):
        """重置环境到起始点"""
        super().reset(seed=seed)
        
        self.current_time = self.start_date 
        self.step_count = 0
        
        # 初始MSEs为0
        initial_mses = np.zeros(NUM_BASE_MODELS, dtype=np.float32)
        
        observation = self._get_observation(self.current_time, initial_mses)
        info = {}
        
        return observation, info
        
    def step(self, action):
        """执行一个时间步（单线程、单GPU串行推理版）"""
        import numpy as np
        import torch

        forecasts = {}
        individual_metrics = {}
        ground_truth_data_list = []

        # ===== 1) 获取 Ground Truth =====
        for i in range(PREDICT_TIME):
            ground_truth_time = self.current_time + self.lead_time * (i + 1)
            ground_truth_data, _ = self.get_cur_weather(ground_truth_time)
            ground_truth_data = ground_truth_data.cpu().numpy()
            ground_truth_data_list.append(ground_truth_data)

        ground_truth_data = np.concatenate(ground_truth_data_list, axis=1)
        ground_truth_data = ground_truth_data[:, :, :, :-1, :]

        # ===== 2) 单线程顺序推理 (支持缓存) =====
        device = torch.device(DEVICE)
        print(f"Using device: {device}")

        model_order = []

        for index, (name, model) in enumerate(self.base_models.items()):
            print(f'current time is {self.current_time}, model index is {index}, inference model name is {name}')

            # 尝试从缓存加载预测结果
            cached_forecast = None
            if USE_PREDICTION_CACHE:
                cached_forecast = load_cached_prediction(name, self.current_time)
            
            if cached_forecast is not None:
                # 使用缓存的预测结果
                forecast = cached_forecast
                print(f"📦 Using cached prediction for {name}")
            else:
                # 运行模型推理
                model = model.to(device)
                model.eval()

                with torch.no_grad():
                    io = ZarrBackend()
                    _io = run.deterministic([self.current_time],
                                            PREDICT_TIME,
                                            model,
                                            self.data_source,
                                            io,
                                            device=device)

                    arrays = [_io[VARIABLES[i]][:, 1:, :, :] for i in range(len(VARIABLES))]
                    forecast = np.stack(arrays, axis=2)

                    if name != 'Aurora':
                        forecast = forecast[:, :, :, :-1, :]

                # 保存预测结果到缓存
                if USE_PREDICTION_CACHE:
                    save_prediction_cache(name, self.current_time, forecast)

                # 显式释放 GPU 显存
                model = model.to("cpu")
                torch.cuda.empty_cache()

            forecasts[name] = forecast
            individual_metrics[name] = self.calculate_detailed_metrics(forecast, ground_truth_data)
            model_order.append(name)

        # ===== 3) 加权集成 =====
        ensemble_forecast = np.zeros_like(ground_truth_data)

        for i, name in enumerate(model_order):
            ensemble_forecast += action[i] * forecasts[name]
        # bias_weight = action[-1]
        # ensemble_forecast += bias_weight * BIAS
        ensemble_metrics = self.calculate_detailed_metrics(ensemble_forecast, ground_truth_data)

        # ===== 原始 reward =====
        ensemble_rmse = ensemble_metrics['rmse']
        #r_main = -ensemble_rmse
        # 1. 计算 sMAPE (公式 8)
        denominator = (np.abs(ensemble_forecast) + np.abs(ground_truth_data)) / 2.0
        # 防止除零
        smape_map = np.abs(ensemble_forecast - ground_truth_data) / (denominator + 1e-6)
        delta_t = np.mean(smape_map) 
        
        # 2. 分位数归一化 (公式 9)
        # 将当前的 delta_t 放入历史缓冲区以维持分布参考
        self.error_buffer.append(delta_t)
        if len(self.error_buffer) > 2000: # 保持最近2000条记录
            self.error_buffer.pop(0)
        
        # 计算分位数索引 tau (0 是最好, K 是最差)
        K = 100
        if len(self.error_buffer) < 20: # 初始阶段数据不足时
            r_main_norm = 0.0
        else:
            # 计算当前 delta_t 在历史中的百分位
            percentile = np.mean(np.array(self.error_buffer) <= delta_t)
            tau = int(percentile * K) # 映射到 {0, 1, ..., K}
            r_main_norm = 1 - 2 * (tau / K)




        # ===== 排序损失 =====
        rmse_list = np.array([individual_metrics[name]['rmse'] for name in model_order])
        # w = np.array(action)

        # rank_loss = 0.0
        # for i in range(len(rmse_list)):
        #     for j in range(len(rmse_list)):
        #         rank_loss += max(0, (rmse_list[i] - rmse_list[j]) * (w[i] - w[j]))

        # rank_loss = rank_loss / (len(rmse_list) ** 2)
        # r_rank = -rank_loss

        # 2. r_rank: 严格按公式 (10) 实现排名
        # 计算 ensemble_rmse 在所有专家中的排位 (0最强, N最弱)
        all_rmses = np.append(rmse_list, ensemble_rmse)
        rp = np.sum(rmse_list < ensemble_rmse)
        N = len(rmse_list)
        r_rank_norm = 1 - 2 * (rp / N)


        # ===== 集成改进奖励 =====
        best_single_rmse = rmse_list.min()
        r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)

        # ===== 权重 =====
        alpha = 1.0
        beta = 1
        gamma = 1

        # ===== Normalization =====
        # r_rank_norm 已在上面计算: r_rank_norm = 1 - 2 * (rp / N)
        r_gain_norm = r_gain
        
        reward = alpha * r_main_norm + beta * r_rank_norm + gamma * r_gain_norm

        # ===== 5) 时间推进 =====
        for _ in range(PREDICT_TIME):
            self.current_time += self.lead_time

        self.step_count += 1

        # ===== 6) individual_mses 保持与 BASE_MODELS 顺序一致 =====
        order_for_mses = BASE_MODELS if 'BASE_MODELS' in globals() else model_order
        individual_mses = np.array([individual_metrics[name]['rmse'] for name in order_for_mses],
                                dtype=np.float32)

        next_observation = self._get_observation(self.current_time, individual_mses)

        terminated = self.step_count >= MAX_STEPS_PER_EPISODE
        truncated = False

        info = {
            "ensemble_metrics": ensemble_metrics,
            "individual_metrics": individual_metrics,
            "ensemble_mse": ensemble_metrics['mse'],
            "individual_mses": individual_mses,
            "forecasts": forecasts,
            "ground_truth": ground_truth_data
        }

        return next_observation, reward, terminated, truncated, info

        # 假设 history_errors 是一个维护好的列表或 numpy 数组
    def get_r_main_norm(current_rmse, history_errors):
        if len(history_errors) < 10: # 样本不足时
            return 0.0
        # 计算当前值在历史中的百分位 (0表示最小, 1表示最大)
        quantile = np.mean(np.array(history_errors) <= current_rmse)
        # 映射到 [1, -1]: 误差越小(quantile近0), 奖励越高(近1)
        return 1 - 2 * quantile

    def get_r_rank_norm(ensemble_rmse, rmse_list):
        N = len(rmse_list)
        # 计算比集成误差小的专家有多少个
        rp = np.sum(rmse_list < ensemble_rmse) 
        # 映射到 [-1, 1]: rp=0(第一名) -> 1.0; rp=N(最后一名) -> -1.0
        return 1 - 2 * (rp / N)

    def get_r_gain_norm(ensemble_rmse, best_single_rmse, threshold=0.05):
        # 计算改进百分比
        gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
        # 将 gain 缩放到 [-1, 1], 假设改进 threshold(5%) 就能拿到 1.0 的奖励
        return np.clip(gain / threshold, -1, 1)
            
    def close(self):
        print("Closing WeatherEnv.")