# src/environment_cached_multi_var.py
"""
多变量统一权重版本的 WeatherEnv 环境
一个模型学习所有变量的组合权重，处理所有4个气象变量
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
    print("WARNING: Using placeholder configuration.")
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    VARIABLES = ['t850', 'z500', 'v925', 'u850'] 
    BASE_MODELS = ['Pangu6', 'FuXi', 'FengWu', 'Aurora']
    NUM_BASE_MODELS = len(BASE_MODELS)
    FORECAST_LEAD_TIME_HOURS = 6
    PREDICT_TIME = 4
    MAX_STEPS_PER_EPISODE = 7
    PREDICTION_CACHE_DIR = "./predictions_cache"
    USE_PREDICTION_CACHE = True
    WEATHER_CACHE_DIR = "./weather_cache"
    USE_WEATHER_CACHE = True 

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS  # 16个权重


# =========================================================================
# 辅助函数: 缓存管理
# =========================================================================

def _get_cache_path(model_name: str, start_time: datetime, cache_dir: str = None) -> str:
    """生成预测缓存文件的路径"""
    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    model_cache_dir = os.path.join(cache_dir, model_name)
    return os.path.join(model_cache_dir, f"{time_str}.npy")


def load_cached_prediction(model_name: str, start_time: datetime, cache_dir: str = None):
    """加载缓存的预测结果"""
    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    
    if os.path.exists(cache_path):
        try:
            prediction = np.load(cache_path)
            print(f"✅ Loaded cached prediction for {model_name} at {start_time}")
            return prediction
        except Exception as e:
            raise RuntimeError(f"Failed to load cache for {model_name}: {e}")
    
    raise FileNotFoundError(f"❌ Cache not found for {model_name} at {start_time}. Path: {cache_path}")


def _get_weather_cache_path(time: datetime, variables: list, cache_dir: str = None) -> str:
    """生成天气数据缓存文件的路径"""
    if cache_dir is None:
        cache_dir = WEATHER_CACHE_DIR
    time_str = time.strftime("%Y%m%d_%H%M%S")
    var_str = "_".join(sorted(variables))
    var_cache_dir = os.path.join(cache_dir, var_str)
    return os.path.join(var_cache_dir, f"{time_str}.npz")


def load_cached_weather(time: datetime, variables: list, cache_dir: str = None):
    """加载缓存的天气数据"""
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
# 强化学习环境（多变量统一权重版本）
# =========================================================================

class WeatherEnvCachedMultiVar(gym.Env):
    """
    多变量统一权重版本的天气预报环境
    
    此版本:
    - 不加载任何预训练模型
    - 同时处理所有4个气象变量
    - 使用16个权重（4变量 × 4模型）
    - 直接使用已缓存的预测结果
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(self, 
                 start_date=datetime(2022, 1, 1), 
                 end_date=datetime(2022, 1, 7)):
        """
        参数:
            start_date: 训练开始日期
            end_date: 训练结束日期
        """
        super(WeatherEnvCachedMultiVar, self).__init__()
        
        self.variables = VARIABLES
        self.num_variables = NUM_VARIABLES
        
        # 不加载模型，只记录模型名称列表
        self.base_model_names = BASE_MODELS
        print(f"🚀 WeatherEnvCachedMultiVar initialized")
        print(f"   Variables: {self.variables}")
        print(f"   Using cached predictions from: {PREDICTION_CACHE_DIR}")
        print(f"   Models: {self.base_model_names}")
        print(f"   Total weights: {TOTAL_WEIGHTS} ({NUM_VARIABLES} vars × {NUM_BASE_MODELS} models)")
        
        self.lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        self.start_date = start_date
        self.end_date = end_date
        self.current_time = self.start_date
        self.step_count = 0 
        
        self.error_buffer = []
        
        # Action space: 16个权重 (4变量 × 4模型)
        self.action_space = spaces.Box(low=0, high=1, shape=(TOTAL_WEIGHTS,), dtype=np.float32)
        
        # 获取空间维度
        data_x, data_coords = self.get_cur_weather(start_date)
        lat, lon = int(data_coords['lat'][0]), int(data_coords['lon'][0])
        
        # Observation space: 多变量气象数据 + 每个变量每个模型的MSE
        self.observation_space = spaces.Dict({
            "weather_data": spaces.Box(low=-np.inf, high=np.inf, shape=(NUM_VARIABLES, lat, lon), dtype=np.float32),
            "model_mses": spaces.Box(low=0, high=np.inf, shape=(TOTAL_WEIGHTS,), dtype=np.float32)
        })

    def get_cur_weather(self, time):
        """获取当前天气数据（所有变量）- 返回 CPU 张量避免显存累积"""
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        weather_tensor = torch.from_numpy(cached_weather)  # 保持在 CPU
        return weather_tensor, cached_coords
    
    def calculate_detailed_metrics(self, predicted, actual):
        """计算详细的评估指标"""
        predicted_flat = predicted.flatten()
        actual_flat = actual.flatten()
        
        # 检查 NaN 值
        if np.isnan(predicted_flat).any() or np.isnan(actual_flat).any():
            nan_count_pred = np.isnan(predicted_flat).sum()
            nan_count_actual = np.isnan(actual_flat).sum()
            print(f"⚠️ Warning: NaN detected! predicted: {nan_count_pred}, actual: {nan_count_actual}")
            predicted_flat = np.nan_to_num(predicted_flat, nan=0.0)
            actual_flat = np.nan_to_num(actual_flat, nan=0.0)
        
        mse = mean_squared_error(actual_flat, predicted_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual_flat, predicted_flat)
        
        correlation, _ = pearsonr(actual_flat, predicted_flat)
        mape = np.mean(np.abs((actual_flat - predicted_flat) / (actual_flat + 1e-8))) * 100
        nrmse = rmse / (np.max(actual_flat) - np.min(actual_flat) + 1e-8)
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'correlation': correlation,
            'nrmse': nrmse
        }

    def _get_observation(self, time, mses):
        """获取观测数据（所有变量）"""
        weather_data, _ = self.get_cur_weather(time)
        # weather_data 形状: (1, 1, NUM_VARIABLES, H, W) -> 需要处理成 (NUM_VARIABLES, H, W)
        if weather_data.dim() > 4:
            weather_data = weather_data.squeeze(0).squeeze(0)
        elif weather_data.dim() == 4:
            weather_data = weather_data.squeeze(0)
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
        
        initial_mses = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
        observation = self._get_observation(self.current_time, initial_mses)
        info = {
            "start_time": self.current_time,
            "current_time": self.current_time
        }
        
        return observation, info
        
    def step(self, action):
        """
        执行一个时间步（使用缓存的预测结果，处理所有变量）
        
        action: (16,) 权重数组，按变量分组：
            [var0_model0, var0_model1, var0_model2, var0_model3,
             var1_model0, var1_model1, var1_model2, var1_model3,
             ...]
        """
        forecasts = {}
        individual_metrics = {}  # {model_name: {var_idx: metrics}}
        ground_truth_data_list = []

        # ===== 1) 获取 Ground Truth（所有变量） =====
        for i in range(PREDICT_TIME):
            ground_truth_time = self.current_time + self.lead_time * (i + 1)
            ground_truth_data, _ = self.get_cur_weather(ground_truth_time)
            ground_truth_data = ground_truth_data.cpu().numpy()
            ground_truth_data_list.append(ground_truth_data)

        ground_truth_data_full = np.concatenate(ground_truth_data_list, axis=1)
        ground_truth_data_full = ground_truth_data_full[:, :, :, :-1, :]
        # ground_truth_data_full shape: (1, PREDICT_TIME, NUM_VARIABLES, H, W)

        # ===== 2) 从缓存加载所有模型的预测结果 =====
        model_order = []

        for index, name in enumerate(self.base_model_names):
            print(f'[MultiVar] current time is {self.current_time}, loading cached prediction for {name}')
            
            # 加载完整预测
            forecast_full = load_cached_prediction(name, self.current_time)
            # forecast_full shape: (1, PREDICT_TIME, NUM_VARIABLES, H, W)
            # 处理缓存与当前配置时间步数不一致的情况
            if forecast_full.shape[1] != PREDICT_TIME:
                print(f"[WARNING] {name} cache has {forecast_full.shape[1]} time steps, expected {PREDICT_TIME}. Truncating...")
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            
            # 处理不同模型的空间尺寸差异（对齐到 ground truth 尺寸）
            gt_h, gt_w = ground_truth_data_full.shape[3], ground_truth_data_full.shape[4]
            if forecast_full.shape[3] != gt_h or forecast_full.shape[4] != gt_w:
                print(f"[WARNING] {name} forecast spatial shape {forecast_full.shape[3:5]} != GT {(gt_h, gt_w)}. Cropping...")
                forecast_full = forecast_full[:, :, :, :gt_h, :gt_w]
            
            forecasts[name] = forecast_full
            
            # 计算每个变量的metrics
            individual_metrics[name] = {}
            for var_idx in range(NUM_VARIABLES):
                var_forecast = forecast_full[:, :, var_idx:var_idx+1, :, :]
                var_gt = ground_truth_data_full[:, :, var_idx:var_idx+1, :, :]
                individual_metrics[name][var_idx] = self.calculate_detailed_metrics(var_forecast, var_gt)
            
            model_order.append(name)

        # ===== 3) 按变量分别加权集成 =====
        # action shape: (16,) -> reshape to (4, 4) for (var, model)
        action_matrix = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        
        ensemble_forecast = np.zeros_like(ground_truth_data_full)
        
        for var_idx in range(NUM_VARIABLES):
            # 获取该变量的权重
            var_weights = action_matrix[var_idx]  # (4,)
            
            # 对该变量进行加权融合
            var_ensemble = np.zeros_like(ground_truth_data_full[:, :, var_idx:var_idx+1, :, :])
            for model_idx, name in enumerate(model_order):
                var_forecast = forecasts[name][:, :, var_idx:var_idx+1, :, :]
                var_ensemble += var_weights[model_idx] * var_forecast
            
            ensemble_forecast[:, :, var_idx:var_idx+1, :, :] = var_ensemble
        
        # ===== 计算整体和各变量的metrics =====
        ensemble_metrics_total = self.calculate_detailed_metrics(ensemble_forecast, ground_truth_data_full)
        
        ensemble_metrics_per_var = {}
        for var_idx, var_name in enumerate(VARIABLES):
            var_ensemble = ensemble_forecast[:, :, var_idx:var_idx+1, :, :]
            var_gt = ground_truth_data_full[:, :, var_idx:var_idx+1, :, :]
            ensemble_metrics_per_var[var_name] = self.calculate_detailed_metrics(var_ensemble, var_gt)

        # ===== 计算奖励 =====
        # 使用所有变量的平均RMSE
        avg_ensemble_rmse = np.mean([ensemble_metrics_per_var[var]['rmse'] for var in VARIABLES])
        
        # 计算 sMAPE
        denominator = (np.abs(ensemble_forecast) + np.abs(ground_truth_data_full)) / 2.0
        smape_map = np.abs(ensemble_forecast - ground_truth_data_full) / (denominator + 1e-6)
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

        # 计算各变量的排序奖励和增益奖励
        r_rank_sum = 0
        r_gain_sum = 0
        
        for var_idx, var_name in enumerate(VARIABLES):
            # 排序奖励
            rmse_list = np.array([individual_metrics[name][var_idx]['rmse'] for name in model_order])
            ensemble_rmse = ensemble_metrics_per_var[var_name]['rmse']
            rp = np.sum(rmse_list < ensemble_rmse)
            N = len(rmse_list)
            r_rank_norm = 1 - 2 * (rp / N)
            r_rank_sum += r_rank_norm
            
            # 集成改进奖励
            best_single_rmse = rmse_list.min()
            r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
            r_gain_sum += r_gain
        
        r_rank_avg = r_rank_sum / NUM_VARIABLES
        r_gain_avg = r_gain_sum / NUM_VARIABLES

        # 权重
        alpha = 1.0
        beta = 1
        gamma = 1

        reward = alpha * r_main_norm + beta * r_rank_avg + gamma * r_gain_avg

        # ===== 时间推进 =====
        for _ in range(PREDICT_TIME):
            self.current_time += self.lead_time

        self.step_count += 1

        # ===== 构建 individual_mses (16个值) =====
        # 按变量排列: [var0_model0, var0_model1, ..., var3_model3]
        individual_mses = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
        for var_idx in range(NUM_VARIABLES):
            for model_idx, name in enumerate(BASE_MODELS):
                idx = var_idx * NUM_BASE_MODELS + model_idx
                individual_mses[idx] = individual_metrics[name][var_idx]['rmse']

        next_observation = self._get_observation(self.current_time, individual_mses)

        terminated = self.step_count >= MAX_STEPS_PER_EPISODE
        truncated = False

        # 注意：不返回大数据（forecasts, ensemble_forecast, ground_truth）以避免内存泄漏
        info = {
            "variables": VARIABLES,
            "ensemble_metrics_total": ensemble_metrics_total,
            "ensemble_metrics_per_var": ensemble_metrics_per_var,
            "individual_metrics": individual_metrics,
            "ensemble_mse": ensemble_metrics_total['mse'],
            "individual_mses": individual_mses,
            # "forecasts": forecasts,  # 移除：约 250MB
            # "ensemble_forecast": ensemble_forecast,  # 移除：约 60MB
            # "ground_truth": ground_truth_data_full,  # 移除：约 60MB
            "action_matrix": action_matrix.copy(),
            # 添加 reward 详情用于可视化
            "reward_details": {
                "r_main_norm": r_main_norm,
                "r_rank_avg": r_rank_avg,
                "r_gain_avg": r_gain_avg,
                "reward_total": reward,
            },
            "prev_time": self.current_time - self.lead_time * PREDICT_TIME,
            "current_time": self.current_time,
        }
        
        # 显式释放大数据
        del forecasts, ensemble_forecast, ground_truth_data_full, ground_truth_data_list
        import gc
        gc.collect()

        return next_observation, reward, terminated, truncated, info
            
    def close(self):
        print(f"Closing WeatherEnvCachedMultiVar.")
