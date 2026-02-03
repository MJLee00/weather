# src/environment_cached.py
"""
缓存版本的 WeatherEnv 环境
此版本不加载预训练模型，直接使用已缓存的预测结果进行训练。
适用于已经完成模型推理并缓存了所有预测结果的场景。
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import os

try:
    from src.config import (
        DEVICE, VARIABLES, BASE_MODELS, NUM_BASE_MODELS, BIAS,
        FORECAST_LEAD_TIME_HOURS, PREDICT_TIME, MAX_STEPS_PER_EPISODE,
        PREDICTION_CACHE_DIR, USE_PREDICTION_CACHE,
        WEATHER_CACHE_DIR, USE_WEATHER_CACHE
    )
except ImportError:
    print("WARNING: Using placeholder configuration. Please ensure src/config.py exists.")
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    VARIABLES = ['t2m', 'z500'] 
    BASE_MODELS = ['FCN', 'Pangu']
    NUM_BASE_MODELS = len(BASE_MODELS)
    FORECAST_LEAD_TIME_HOURS = 6
    PREDICT_TIME = 8
    MAX_STEPS_PER_EPISODE = 100
    PREDICTION_CACHE_DIR = "./predictions_cache"
    USE_PREDICTION_CACHE = True
    WEATHER_CACHE_DIR = "./weather_cache"
    USE_WEATHER_CACHE = True 

# =========================================================================
# 辅助函数: 预测缓存管理
# =========================================================================

def _get_cache_path(model_name: str, start_time: datetime, cache_dir: str = None) -> str:
    """
    生成预测缓存文件的路径。
    """
    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR
    
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    model_cache_dir = os.path.join(cache_dir, model_name)
    
    return os.path.join(model_cache_dir, f"{time_str}.npy")


def load_cached_prediction(model_name: str, start_time: datetime, cache_dir: str = None):
    """
    加载缓存的预测结果（此版本必须存在缓存）。
    """
    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    
    if os.path.exists(cache_path):
        try:
            prediction = np.load(cache_path)
            print(f"✅ Loaded cached prediction for {model_name} at {start_time}")
            return prediction
        except Exception as e:
            raise RuntimeError(f"Failed to load cache for {model_name}: {e}")
    
    raise FileNotFoundError(f"❌ Cache not found for {model_name} at {start_time}. Path: {cache_path}")


# =========================================================================
# 辅助函数: 天气数据（Ground Truth）缓存管理
# =========================================================================

def _get_weather_cache_path(time: datetime, variables: list, cache_dir: str = None) -> str:
    """
    生成天气数据缓存文件的路径。
    """
    if cache_dir is None:
        cache_dir = WEATHER_CACHE_DIR
    
    time_str = time.strftime("%Y%m%d_%H%M%S")
    var_str = "_".join(sorted(variables))
    var_cache_dir = os.path.join(cache_dir, var_str)
    
    return os.path.join(var_cache_dir, f"{time_str}.npz")


def load_cached_weather(time: datetime, variables: list, cache_dir: str = None):
    """
    加载缓存的天气数据（此版本必须存在缓存）。
    """
    cache_path = _get_weather_cache_path(time, variables, cache_dir)
    
    if os.path.exists(cache_path):
        try:
            cached = np.load(cache_path, allow_pickle=True)
            weather_data = cached['weather_data']
            coords = cached['coords'].item()
            print(f"✅ Loaded cached weather data for {time}")
            return weather_data, coords
        except Exception as e:
            raise RuntimeError(f"Failed to load weather cache: {e}")
    
    raise FileNotFoundError(f"❌ Weather cache not found for {time}. Path: {cache_path}")


# =========================================================================
# 强化学习环境（缓存版本 - 不加载模型）
# =========================================================================

class WeatherEnvCached(gym.Env):
    """
    一个为RL智能体设计的自定义天气预报环境（缓存版本）
    
    此版本不加载任何预训练模型，直接使用已缓存的预测结果。
    适用于已经完成所有模型推理并将结果缓存到文件的场景。
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(self, start_date=datetime(2022, 1, 1), end_date=datetime(2022, 6, 1)):
        super(WeatherEnvCached, self).__init__()
        
        # 不加载模型，只记录模型名称列表
        self.base_model_names = BASE_MODELS
        print(f"🚀 WeatherEnvCached initialized (NO models loaded)")
        print(f"   Using cached predictions from: {PREDICTION_CACHE_DIR}")
        print(f"   Models: {self.base_model_names}")
        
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
        """
        获取当前天气数据（仅从缓存加载）
        返回 CPU 张量以避免显存累积
        """
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        weather_tensor = torch.from_numpy(cached_weather)  # 保持在 CPU
        return weather_tensor, cached_coords
    
    def calculate_detailed_metrics(self, predicted, actual):
        """计算详细的评估指标"""
        predicted_flat = predicted.flatten()
        actual_flat = actual.flatten()
        
        mse = mean_squared_error(actual_flat, predicted_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual_flat, predicted_flat)
        
        correlation, _ = pearsonr(actual_flat, predicted_flat)
        mape = np.mean(np.abs((actual_flat - predicted_flat) / (actual_flat + 1e-8))) * 100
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
        """重置环境到起始点，随机选择一个起始时间"""
        super().reset(seed=seed)
        
        # 计算日期范围内的总天数
        total_days = (self.end_date - self.start_date).days
        # 随机选择一个起始日期（确保有足够的时间进行预测）
        max_start_day = max(0, total_days - MAX_STEPS_PER_EPISODE)
        if max_start_day > 0:
            random_day = int(self.np_random.integers(0, max_start_day + 1))
        else:
            random_day = 0
        
        self.current_time = self.start_date + timedelta(days=random_day)
        self.step_count = 0
        
        initial_mses = np.zeros(NUM_BASE_MODELS, dtype=np.float32)
        observation = self._get_observation(self.current_time, initial_mses)
        info = {
            "start_time": self.current_time,
            "current_time": self.current_time  # 索引 buffer 用
        }
        
        return observation, info
        
    def step(self, action):
        """执行一个时间步（使用缓存的预测结果）"""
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
        print(f"[DEBUG] ground_truth_data shape: {ground_truth_data.shape}")

        # ===== 2) 从缓存加载所有模型的预测结果 =====
        model_order = []

        for index, name in enumerate(self.base_model_names):
            print(f'current time is {self.current_time}, model index is {index}, loading cached prediction for {name}')
            
            # 直接从缓存加载（不进行模型推理）
            forecast = load_cached_prediction(name, self.current_time)
            
            # 处理缓存与当前配置时间步数不一致的情况
            # forecast 形状: (batch, time, vars, lat, lon)
            if forecast.shape[1] != PREDICT_TIME:
                print(f"[WARNING] {name} cache has {forecast.shape[1]} time steps, expected {PREDICT_TIME}. Truncating...")
                forecast = forecast[:, :PREDICT_TIME, :, :, :]
            
            print(f"[DEBUG] {name} forecast shape: {forecast.shape}")
            
            forecasts[name] = forecast
            individual_metrics[name] = self.calculate_detailed_metrics(forecast, ground_truth_data)
            model_order.append(name)

        # ===== 3) 加权集成 =====
        ensemble_forecast = np.zeros_like(ground_truth_data)

        for i, name in enumerate(model_order):
            ensemble_forecast += action[i] * forecasts[name]
        
        ensemble_metrics = self.calculate_detailed_metrics(ensemble_forecast, ground_truth_data)

        # ===== 计算奖励 =====
        ensemble_rmse = ensemble_metrics['rmse']
        
        # 计算 sMAPE
        denominator = (np.abs(ensemble_forecast) + np.abs(ground_truth_data)) / 2.0
        smape_map = np.abs(ensemble_forecast - ground_truth_data) / (denominator + 1e-6)
        delta_t = np.mean(smape_map) 
        
        # 分位数归一化
        self.error_buffer.append(delta_t)
        if len(self.error_buffer) > 2000:
            self.error_buffer.pop(0)
        
        K = 100
        if len(self.error_buffer) < 20:
            r_main_norm = 0.0
        else:
            percentile = np.mean(np.array(self.error_buffer) <= delta_t)
            tau = int(percentile * K)
            r_main_norm = 1 - 2 * (tau / K)

        # 排序损失
        rmse_list = np.array([individual_metrics[name]['rmse'] for name in model_order])
        
        all_rmses = np.append(rmse_list, ensemble_rmse)
        rp = np.sum(rmse_list < ensemble_rmse)
        N = len(rmse_list)
        r_rank_norm = 1 - 2 * (rp / N)

        # 集成改进奖励
        best_single_rmse = rmse_list.min()
        r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)

        # 权重
        alpha = 1.0
        beta = 1
        gamma = 1

        r_gain_norm = r_gain
        reward = alpha * r_main_norm + beta * r_rank_norm + gamma * r_gain_norm

        # ===== 时间推进 =====
        prev_time = self.current_time  # 保存当前时间（用于索引 buffer）
        for _ in range(PREDICT_TIME):
            self.current_time += self.lead_time

        self.step_count += 1

        # ===== individual_mses 保持与 BASE_MODELS 顺序一致 =====
        order_for_mses = BASE_MODELS if 'BASE_MODELS' in globals() else model_order
        individual_mses = np.array([individual_metrics[name]['rmse'] for name in order_for_mses],
                                dtype=np.float32)

        next_observation = self._get_observation(self.current_time, individual_mses)

        terminated = self.step_count >= MAX_STEPS_PER_EPISODE
        truncated = False

        # 不返回大数据（forecasts, ground_truth），避免 OOM
        info = {
            "ensemble_mse": ensemble_metrics['mse'],
            "ensemble_rmse": ensemble_metrics['rmse'],
            "individual_mses": individual_mses,
            "prev_time": prev_time,          # 索引 buffer 用
            "current_time": self.current_time  # 索引 buffer 用
        }
        
        # 显式释放大数据
        del forecasts, ground_truth_data, ground_truth_data_list
        del ensemble_forecast, ensemble_metrics, individual_metrics
        
        import gc
        gc.collect()

        return next_observation, reward, terminated, truncated, info

    def get_r_main_norm(self, current_rmse, history_errors):
        if len(history_errors) < 10:
            return 0.0
        quantile = np.mean(np.array(history_errors) <= current_rmse)
        return 1 - 2 * quantile

    def get_r_rank_norm(self, ensemble_rmse, rmse_list):
        N = len(rmse_list)
        rp = np.sum(rmse_list < ensemble_rmse) 
        return 1 - 2 * (rp / N)

    def get_r_gain_norm(self, ensemble_rmse, best_single_rmse, threshold=0.05):
        gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
        return np.clip(gain / threshold, -1, 1)
            
    def close(self):
        print("Closing WeatherEnvCached.")
