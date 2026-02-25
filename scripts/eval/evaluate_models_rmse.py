#!/usr/bin/env python
# evaluate_models_rmse.py
"""
评估多个模型的多种指标：
1. 整体 RMSE（Overall RMSE）：直接对所有数据点计算
2. 变量平均 RMSE（Var Avg RMSE）：先对每个变量算 RMSE，再取平均
3. ACC（Anomaly Correlation Coefficient）：异常相关系数，大气预报标准指标

模型：
1. best_model_2022_bs64/actor_best.pth (DDPG Actor, 4权重)
2. output_vis_2022/best_model/actor_best.pth (DDPG Actor, 4权重)
3. output_supervised_multi_var/models/best_model.pth (Supervised ActorMultiVar, 16权重)

测试数据：2015年1月1日-10日
"""
import os
# Add project root to path
import sys
# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import numpy as np
import torch
from datetime import datetime, timedelta
from collections import defaultdict

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.networks import Actor
from src.networks_multi_var import ActorMultiVar, NUM_VARIABLES, TOTAL_WEIGHTS
from src.networks_single_var import ActorSingleVar
from src.config import (
    VARIABLES, BASE_MODELS, NUM_BASE_MODELS, FORECAST_LEAD_TIME_HOURS,
    PREDICT_TIME, DEVICE
)


# =========================================================================
# ACC 计算函数
# =========================================================================
def compute_latitude_weights(lat_size, device='cpu'):
    """
    计算纬度权重（cos(lat)）用于ACC计算
    假设纬度从 -90 到 90 均匀分布
    """
    lats = np.linspace(-90, 90, lat_size)
    weights = np.cos(np.deg2rad(lats))
    weights = weights / weights.sum()  # 归一化
    return torch.from_numpy(weights).float().to(device)


def compute_acc(forecast, ground_truth, lat_weights=None):
    """
    计算 ACC（Anomaly Correlation Coefficient）
    
    公式：
    ACC = sum(w * (f' - f̄') * (g' - ḡ')) / sqrt(sum(w * (f' - f̄')²) * sum(w * (g' - ḡ')²))
    
    其中:
    - f' = forecast - climatology (异常场，这里简化为 forecast)
    - g' = ground_truth - climatology (异常场，这里简化为 ground_truth)
    - f̄', ḡ' = 加权空间均值
    - w = 纬度权重 cos(lat)
    
    参数:
        forecast: 预测数据 (batch, time, var, lat, lon)
        ground_truth: 真实数据 (batch, time, var, lat, lon)
        lat_weights: 纬度权重 (lat,)
        
    返回:
        overall_acc: 整体 ACC (所有变量平均)
        var_accs: 各变量 ACC dict
    """
    # 转换为 numpy
    if isinstance(forecast, torch.Tensor):
        forecast = forecast.cpu().numpy()
    if isinstance(ground_truth, torch.Tensor):
        ground_truth = ground_truth.cpu().numpy()
    
    lat_size = forecast.shape[3]
    lon_size = forecast.shape[4]
    
    # 创建纬度权重
    if lat_weights is None:
        lats = np.linspace(-90, 90, lat_size)
        lat_weights = np.cos(np.deg2rad(lats))
    else:
        if isinstance(lat_weights, torch.Tensor):
            lat_weights = lat_weights.cpu().numpy()
    
    # 扩展权重维度以匹配数据 (lat, lon) -> (1, 1, 1, lat, lon)
    weights_2d = lat_weights[:, np.newaxis] * np.ones((1, lon_size))
    weights_2d = weights_2d / weights_2d.sum()  # 归一化
    weights_5d = weights_2d[np.newaxis, np.newaxis, np.newaxis, :, :]
    
    num_vars = forecast.shape[2]
    var_accs = {}
    
    for var_idx in range(num_vars):
        f = forecast[:, :, var_idx:var_idx+1, :, :]
        g = ground_truth[:, :, var_idx:var_idx+1, :, :]
        
        # 计算加权均值（在空间维度上）
        f_mean = np.sum(weights_5d * f) / np.sum(weights_5d)
        g_mean = np.sum(weights_5d * g) / np.sum(weights_5d)
        
        # 计算异常（偏差）
        f_diff = f - f_mean
        g_diff = g - g_mean
        
        # 计算 ACC
        numerator = np.sum(weights_5d * f_diff * g_diff)
        denominator = np.sqrt(np.sum(weights_5d * f_diff**2) * np.sum(weights_5d * g_diff**2))
        
        if denominator > 1e-10:
            acc = numerator / denominator
        else:
            acc = 0.0
        
        var_name = VARIABLES[var_idx] if var_idx < len(VARIABLES) else f"var_{var_idx}"
        var_accs[var_name] = float(acc)
    
    # 整体 ACC（所有变量平均）
    overall_acc = np.mean(list(var_accs.values()))
    
    return overall_acc, var_accs


def compute_model_metrics(forecast, ground_truth):
    """
    计算单个模型的所有指标：RMSE 和 ACC
    
    返回:
        dict: {
            'overall_rmse': float,
            'var_avg_rmse': float, 
            'var_rmses': {var: rmse},
            'overall_acc': float,
            'var_accs': {var: acc}
        }
    """
    # 计算 RMSE
    overall_rmse = np.sqrt(np.mean((forecast - ground_truth)**2))
    
    var_rmses = {}
    for var_idx, var in enumerate(VARIABLES):
        var_f = forecast[:, :, var_idx:var_idx+1, :, :]
        var_g = ground_truth[:, :, var_idx:var_idx+1, :, :]
        var_rmses[var] = np.sqrt(np.mean((var_f - var_g)**2))
    
    var_avg_rmse = np.mean(list(var_rmses.values()))
    
    # 计算 ACC
    overall_acc, var_accs = compute_acc(forecast, ground_truth)
    
    return {
        'overall_rmse': overall_rmse,
        'var_avg_rmse': var_avg_rmse,
        'var_rmses': var_rmses,
        'overall_acc': overall_acc,
        'var_accs': var_accs
    }

# =========================================================================
# 配置  
# =========================================================================
TEST_TIMES = [datetime(2015, d, 1) for d in range(1, 13)] + [
    datetime(2021, d, 10) for d in range(1, 13)] + [
    datetime(2021, d, 20) for d in range(1, 13)]  # 2015-01-01 to 2015-01-10

MODELS_TO_EVALUATE = [
        {
        "name": "DDPG_bs64",
        "path": "/data/work/wrm/project/weather-main/output_202602/best_model_2022_bs64/actor_best.pth",
         "type": "ddpg",  # 4权重，所有变量共享
        "description": "DDPG模型 (batch_size=64, 2022年训练)"
    },
    # {
    #     "name": "DDPG_bs64",
    #     "path": "./best_model_2022_bs64/actor_best.pth",
    #     "type": "ddpg",  # 4权重，所有变量共享
    #     "description": "DDPG模型 (batch_size=64, 2022年训练)"
    # },
    # {
    #     "name": "DDPG_vis_2022_365",
    #     "path": "/data/work/wrm/project/weather-main/output_vis_2022_365/best_model/actor_best.pth",
    #     "type": "ddpg",  # 4权重，所有变量共享
    #     "description": "DDPG模型 (可视化版, 2022年训练)"
    # },
    # {
    #     "name": "Supervised_MultiVar",
    #     "path": "./output_supervised_multi_var/models/best_model.pth",
    #     "type": "supervised_multivar",  # 16权重，每个变量独立
    #     "description": "监督学习模型 (多变量, 16权重)"
    # },
    # {
    #     "name": "Supervised_MultiVar_Direct",
    #     "path": "/data/work/wrm/project/weather-main/output_202602/supervised_direct_loss/models/best_model.pth",
    #     "type": "supervised_multivar",  # 16权重，每个变量独立
    #     "description": "监督学习模型 (多变量, 16权重, 直接预测Loss)"
    # },
    #     {
    #     "name": "Supervised_MultiVar_Direct Normalized",
    #     "path": "/data/work/wrm/project/weather-main/output_supervised_direct_loss_normalized/models/best_model.pth",
    #     "type": "supervised_multivar",  # 16权重，每个变量独立
    #     "description": "监督学习模型 (多变量, 16权重, 直接预测Loss, 归一化)"
    # },
    {
        "name": "SingleVar_DDPG_vts7",
        "path": "/data/work/wrm/project/weather-main/output_202602/single_vts7/best_models",
        "type": "single_var_combined",  # 4个独立的单变量Actor，每个变量4权重
        "description": "单变量DDPG组合 (4个独立模型, 每变量4权重, vts7)"
    },
    {
        "name": "MultiVar_DDPG_vts7",
        "path": "/data/work/wrm/project/weather-main/output_202602/singleinone_vts7/best_model/actor_multi_var_best.pth",
        "type": "multivar_ddpg",  # 1个模型输出16权重，每变量4权重
        "description": "多变量统一DDPG (1个模型, 16权重, vts7)"
    },
]

OUTPUT_MD = "/data/work/wrm/project/weather-main/output_202602/model_evaluation_results_ts7_2021.md"

# =========================================================================
# 缓存加载函数
# =========================================================================
def load_cached_weather_silent(time, variables):
    """静默加载天气缓存"""
    from src.environment_cached import _get_weather_cache_path
    cache_path = _get_weather_cache_path(time, variables)
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached['weather_data'], cached['coords'].item()
    return None, None


def load_cached_prediction_silent(model_name, start_time):
    """静默加载预测缓存"""
    from src.environment_cached import _get_cache_path
    cache_path = _get_cache_path(model_name, start_time)
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return None


def get_ground_truth_silent(start_time):
    """静默获取地面真值"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        gt_list.append(cached_weather)
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]  # 裁剪到719维


def compute_historical_mses(historical_time, num_weights=4):
    """
    计算历史MSE
    
    参数:
        historical_time: 历史预测的起始时间
        num_weights: 4 表示每个模型一个 MSE，16 表示每个变量每个模型一个 MSE
    """
    historical_gt = get_ground_truth_silent(historical_time)
    
    if num_weights == 4:
        # DDPG 模式：每个模型一个 MSE（所有变量平均）
        mses = np.zeros(NUM_BASE_MODELS, dtype=np.float32)
        for model_idx, name in enumerate(BASE_MODELS):
            forecast_full = load_cached_prediction_silent(name, historical_time)
            if forecast_full is None:
                raise RuntimeError(f"Cache not found for {name} at {historical_time}")
            
            # 确保时间步数匹配
            if forecast_full.shape[1] > PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            
            # 处理空间维度对齐
            if forecast_full.shape[3] == 720 and historical_gt.shape[3] == 719:
                forecast_full = forecast_full[:, :, :, :-1, :]
            
            mse = np.sqrt(np.mean((forecast_full - historical_gt)**2))
            mses[model_idx] = mse
        return mses
    else:
        # 多变量模式：每个变量每个模型一个 MSE
        mses = np.zeros((NUM_VARIABLES, NUM_BASE_MODELS), dtype=np.float32)
        for var_idx in range(NUM_VARIABLES):
            var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, historical_time)
                if forecast_full is None:
                    raise RuntimeError(f"Cache not found for {name} at {historical_time}")
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
                
                if var_f.shape[3] == 720 and var_gt.shape[3] == 719:
                    var_f = var_f[:, :, :, :-1, :]
                
                mse = np.sqrt(np.mean((var_f - var_gt)**2))
                mses[var_idx, model_idx] = mse
        return mses.flatten()


# =========================================================================
# 模型加载
# =========================================================================
def load_ddpg_actor(model_path, device):
    """加载 DDPG Actor 模型"""
    actor = Actor().to(device)
    actor.load_state_dict(torch.load(model_path, map_location=device))
    actor.eval()
    return actor


def load_supervised_multivar(model_path, device):
    """加载 Supervised MultiVar 模型"""
    model = ActorMultiVar().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def load_single_var_actors(model_dir, device):
    """加载4个单变量 ActorSingleVar 模型（每个变量一个）"""
    actors = {}
    for var in VARIABLES:
        model_path = os.path.join(model_dir, var, f"actor_{var}_best.pth")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Single-var model not found: {model_path}")
        actor = ActorSingleVar().to(device)
        actor.load_state_dict(torch.load(model_path, map_location=device))
        actor.eval()
        actors[var] = actor
    return actors


def load_multivar_ddpg(model_path, device):
    """加载多变量 DDPG ActorMultiVar 模型"""
    model = ActorMultiVar().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# =========================================================================
# 评估函数
# =========================================================================
def evaluate_ddpg_model(actor, test_times, device):
    """
    评估 DDPG 模型（4权重，所有变量共享）
    返回 RMSE 和 ACC 指标
    """
    results = defaultdict(list)
    all_weights = []
    base_model_forecasts = {name: [] for name in BASE_MODELS}
    all_gts = []
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    with torch.no_grad():
        for test_time in test_times:
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取历史天气数据
            historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
            if historical_weather is None:
                print(f"  ⚠️ Skipping {test_time}: no weather cache")
                continue
            
            # 计算历史 MSE
            historical_mses = compute_historical_mses(historical_time, num_weights=4)
            
            # 预测权重
            weather_tensor = torch.from_numpy(historical_weather).float()
            while weather_tensor.dim() < 6:
                weather_tensor = weather_tensor.unsqueeze(0)
            weather_tensor = weather_tensor.to(device)
            mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
            
            predicted_weights = actor(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]  # (4,)
            
            # 归一化
            predicted_weights = predicted_weights / (predicted_weights.sum() + 1e-8)
            all_weights.append(predicted_weights)
            
            # 获取当前时间的预测和 GT
            current_gt = get_ground_truth_silent(test_time)
            all_gts.append(current_gt)
            
            ensemble_forecast = None
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
                    forecast_full = forecast_full[:, :, :, :-1, :]
                
                # 保存基础模型预测用于后续 ACC 计算
                base_model_forecasts[name].append(forecast_full)
                
                # 计算单个模型的 RMSE
                model_rmse = np.sqrt(np.mean((forecast_full - current_gt)**2))
                results[f'model_{name}_rmse'].append(model_rmse)
                
                # 计算单个模型的各变量 RMSE
                model_var_rmses = []
                for var_idx, var in enumerate(VARIABLES):
                    var_rmse = np.sqrt(np.mean((forecast_full[:, :, var_idx:var_idx+1, :, :] - 
                                               current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                    results[f'model_{name}_rmse_{var}'].append(var_rmse)
                    model_var_rmses.append(var_rmse)
                
                # 计算单个模型的 Var Avg RMSE
                model_var_avg_rmse = np.mean(model_var_rmses)
                results[f'model_{name}_var_avg_rmse'].append(model_var_avg_rmse)
                
                # 计算单个模型的 ACC
                _, var_accs = compute_acc(forecast_full, current_gt)
                model_acc = np.mean(list(var_accs.values()))
                results[f'model_{name}_acc'].append(model_acc)
                for var, acc in var_accs.items():
                    results[f'model_{name}_acc_{var}'].append(acc)
                
                # 加权集成
                if ensemble_forecast is None:
                    ensemble_forecast = predicted_weights[model_idx] * forecast_full.copy()
                else:
                    ensemble_forecast += predicted_weights[model_idx] * forecast_full
            
            # 计算集成模型的 RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            results['overall_rmse'].append(overall_rmse)
            
            var_rmses = []
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results[f'var_{var}_rmse'].append(var_rmse)
                var_rmses.append(var_rmse)
            
            var_avg_rmse = np.mean(var_rmses)
            results['var_avg_rmse'].append(var_avg_rmse)
            
            # 计算集成模型的 ACC
            overall_acc, var_accs = compute_acc(ensemble_forecast, current_gt)
            results['overall_acc'].append(overall_acc)
            for var, acc in var_accs.items():
                results[f'var_{var}_acc'].append(acc)
    
    return results, all_weights


def evaluate_supervised_multivar_model(model, test_times, device):
    """
    评估 Supervised MultiVar 模型（16权重，每个变量独立）
    返回 RMSE 和 ACC 指标
    """
    results = defaultdict(list)
    all_weights = []
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    with torch.no_grad():
        for test_time in test_times:
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取当前天气数据
            current_weather, _ = load_cached_weather_silent(test_time, VARIABLES)
            if current_weather is None:
                print(f"  ⚠️ Skipping {test_time}: no weather cache")
                continue
            
            # 处理天气数据维度
            if current_weather.ndim == 5:
                current_weather = current_weather[0:1, 0:1, :, :, :]
                current_weather = current_weather.squeeze(0).squeeze(0)  # (4, H, W)
            elif current_weather.ndim == 4:
                current_weather = current_weather[0, :, :, :]  # (4, H, W)
            
            # 裁剪到 719
            TARGET_LAT = 719
            if current_weather.shape[1] > TARGET_LAT:
                diff = current_weather.shape[1] - TARGET_LAT
                start = diff // 2
                current_weather = current_weather[:, start:start+TARGET_LAT, :]
            
            # 计算历史 MSE（16个值）
            historical_mses = compute_historical_mses(historical_time, num_weights=16)
            
            # 预测权重
            weather_tensor = torch.from_numpy(current_weather).float().unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
            
            predicted_weights = model(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]  # (16,)
            predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            
            # 归一化（每行）
            for var_idx in range(NUM_VARIABLES):
                predicted_weights[var_idx] = predicted_weights[var_idx] / (predicted_weights[var_idx].sum() + 1e-8)
            
            all_weights.append(predicted_weights.flatten())
            
            # 获取当前时间的预测和 GT
            current_gt = get_ground_truth_silent(test_time)
            
            ensemble_forecast = np.zeros_like(current_gt)
            
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
                    forecast_full = forecast_full[:, :, :, :-1, :]
                
                # 计算单个模型的 RMSE
                model_rmse = np.sqrt(np.mean((forecast_full - current_gt)**2))
                results[f'model_{name}_rmse'].append(model_rmse)
                
                # 计算单个模型的各变量 RMSE
                model_var_rmses = []
                for var_idx, var in enumerate(VARIABLES):
                    var_rmse = np.sqrt(np.mean((forecast_full[:, :, var_idx:var_idx+1, :, :] - 
                                               current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                    results[f'model_{name}_rmse_{var}'].append(var_rmse)
                    model_var_rmses.append(var_rmse)
                
                # 计算单个模型的 Var Avg RMSE
                model_var_avg_rmse = np.mean(model_var_rmses)
                results[f'model_{name}_var_avg_rmse'].append(model_var_avg_rmse)
                
                # 计算单个模型的 ACC
                _, var_accs = compute_acc(forecast_full, current_gt)
                model_acc = np.mean(list(var_accs.values()))
                results[f'model_{name}_acc'].append(model_acc)
                for var, acc in var_accs.items():
                    results[f'model_{name}_acc_{var}'].append(acc)
                
                # 按变量加权集成
                for var_idx in range(NUM_VARIABLES):
                    var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
                    ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += predicted_weights[var_idx, model_idx] * var_f
            
            # 计算集成模型的 RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            results['overall_rmse'].append(overall_rmse)
            
            var_rmses = []
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results[f'var_{var}_rmse'].append(var_rmse)
                var_rmses.append(var_rmse)
            
            var_avg_rmse = np.mean(var_rmses)
            results['var_avg_rmse'].append(var_avg_rmse)
            
            # 计算集成模型的 ACC
            overall_acc, var_accs = compute_acc(ensemble_forecast, current_gt)
            results['overall_acc'].append(overall_acc)
            for var, acc in var_accs.items():
                results[f'var_{var}_acc'].append(acc)
    
    return results, all_weights


def evaluate_single_var_combined_model(actors, test_times, device):
    """
    评估单变量组合模型（4个独立的单变量 ActorSingleVar）
    每个变量有自己的 Actor，预测该变量的4个基础模型权重
    然后组合4个变量的预测结果
    """
    results = defaultdict(list)
    all_weights = []
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    with torch.no_grad():
        for test_time in test_times:
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取历史天气数据
            historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
            if historical_weather is None:
                print(f"  ⚠️ Skipping {test_time}: no weather cache for historical")
                continue
            
            # 获取历史 GT
            historical_gt = get_ground_truth_silent(historical_time)
            
            # 计算每个变量每个模型的历史 RMSE（用于 Actor 输入）
            var_historical_mses = {}
            for var_idx, var in enumerate(VARIABLES):
                var_mses = []
                var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]
                for name in BASE_MODELS:
                    forecast = load_cached_prediction_silent(name, historical_time)
                    if forecast is None:
                        raise RuntimeError(f"Cache not found for {name} at {historical_time}")
                    f_var = forecast[:, :PREDICT_TIME, var_idx:var_idx+1, :, :]
                    if f_var.shape[3] == 720 and var_gt.shape[3] == 719:
                        f_var = f_var[:, :, :, :-1, :]
                    mse = np.sqrt(np.mean((f_var - var_gt)**2))
                    var_mses.append(mse)
                var_historical_mses[var] = np.array(var_mses, dtype=np.float32)
            
            # 获取当前 GT
            current_gt = get_ground_truth_silent(test_time)
            ensemble_forecast = np.zeros_like(current_gt)
            
            # 预加载所有基础模型的当前预测
            current_forecasts = {}
            for name in BASE_MODELS:
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
                    forecast_full = forecast_full[:, :, :, :-1, :]
                current_forecasts[name] = forecast_full
            
            # 为每个变量预测权重并集成
            time_weights = []
            for var_idx, var in enumerate(VARIABLES):
                actor = actors[var]
                
                # 提取单变量历史天气
                if historical_weather.ndim == 5:
                    var_weather = historical_weather[:, :, var_idx:var_idx+1, :, :]
                elif historical_weather.ndim == 4:
                    var_weather = historical_weather[:, var_idx:var_idx+1, :, :]
                else:
                    var_weather = historical_weather[..., var_idx:var_idx+1, :, :]
                
                weather_tensor = torch.from_numpy(var_weather).float().to(device)
                mses_tensor = torch.from_numpy(var_historical_mses[var]).float().unsqueeze(0).to(device)
                
                predicted_weights = actor(weather_tensor, mses_tensor)
                predicted_weights = predicted_weights.cpu().numpy()[0]  # (4,)
                
                # 归一化
                predicted_weights = predicted_weights / (predicted_weights.sum() + 1e-8)
                time_weights.extend(predicted_weights)
                
                # 对该变量进行加权集成
                for model_idx, name in enumerate(BASE_MODELS):
                    if name not in current_forecasts:
                        continue
                    var_f = current_forecasts[name][:, :, var_idx:var_idx+1, :, :]
                    ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += predicted_weights[model_idx] * var_f
            
            all_weights.append(np.array(time_weights))
            
            # 计算各基础模型的 RMSE 和 ACC
            for model_idx, name in enumerate(BASE_MODELS):
                if name not in current_forecasts:
                    continue
                forecast_full = current_forecasts[name]
                
                model_rmse = np.sqrt(np.mean((forecast_full - current_gt)**2))
                results[f'model_{name}_rmse'].append(model_rmse)
                
                model_var_rmses = []
                for vi, v in enumerate(VARIABLES):
                    var_rmse = np.sqrt(np.mean((forecast_full[:, :, vi:vi+1, :, :] - 
                                               current_gt[:, :, vi:vi+1, :, :])**2))
                    results[f'model_{name}_rmse_{v}'].append(var_rmse)
                    model_var_rmses.append(var_rmse)
                
                model_var_avg_rmse = np.mean(model_var_rmses)
                results[f'model_{name}_var_avg_rmse'].append(model_var_avg_rmse)
                
                _, var_accs = compute_acc(forecast_full, current_gt)
                model_acc = np.mean(list(var_accs.values()))
                results[f'model_{name}_acc'].append(model_acc)
                for v, acc in var_accs.items():
                    results[f'model_{name}_acc_{v}'].append(acc)
            
            # 计算集成模型的 RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            results['overall_rmse'].append(overall_rmse)
            
            var_rmses = []
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results[f'var_{var}_rmse'].append(var_rmse)
                var_rmses.append(var_rmse)
            
            var_avg_rmse = np.mean(var_rmses)
            results['var_avg_rmse'].append(var_avg_rmse)
            
            # 计算集成模型的 ACC
            overall_acc, var_accs = compute_acc(ensemble_forecast, current_gt)
            results['overall_acc'].append(overall_acc)
            for var, acc in var_accs.items():
                results[f'var_{var}_acc'].append(acc)
    
    return results, all_weights


def evaluate_multivar_ddpg_model(model, test_times, device):
    """
    评估多变量 DDPG 模型（1个模型输出16权重，每个变量4个权重）
    使用历史天气数据作为输入（与 DDPG 训练时一致）
    """
    results = defaultdict(list)
    all_weights = []
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    with torch.no_grad():
        for test_time in test_times:
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取历史天气数据
            historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
            if historical_weather is None:
                print(f"  ⚠️ Skipping {test_time}: no weather cache")
                continue
            
            # 处理天气数据维度到 (4, H, W)
            if historical_weather.ndim == 5:
                weather_4d = historical_weather[0, 0, :, :, :]  # (4, H, W)
            elif historical_weather.ndim == 4:
                weather_4d = historical_weather[0, :, :, :]  # (4, H, W)
            else:
                weather_4d = historical_weather
            
            # 裁剪到 719
            TARGET_LAT = 719
            if weather_4d.shape[1] > TARGET_LAT:
                diff = weather_4d.shape[1] - TARGET_LAT
                start = diff // 2
                weather_4d = weather_4d[:, start:start+TARGET_LAT, :]
            
            # 计算历史 MSE（16个值）
            historical_mses = compute_historical_mses(historical_time, num_weights=16)
            
            # 预测权重
            weather_tensor = torch.from_numpy(weather_4d).float().unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
            
            predicted_weights = model(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]  # (16,)
            predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            
            # 归一化（每行/每个变量独立归一化）
            for var_idx in range(NUM_VARIABLES):
                predicted_weights[var_idx] = predicted_weights[var_idx] / (predicted_weights[var_idx].sum() + 1e-8)
            
            all_weights.append(predicted_weights.flatten())
            
            # 获取当前 GT
            current_gt = get_ground_truth_silent(test_time)
            ensemble_forecast = np.zeros_like(current_gt)
            
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
                    forecast_full = forecast_full[:, :, :, :-1, :]
                
                # 计算基础模型指标
                model_rmse = np.sqrt(np.mean((forecast_full - current_gt)**2))
                results[f'model_{name}_rmse'].append(model_rmse)
                
                model_var_rmses = []
                for var_idx, var in enumerate(VARIABLES):
                    var_rmse = np.sqrt(np.mean((forecast_full[:, :, var_idx:var_idx+1, :, :] - 
                                               current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                    results[f'model_{name}_rmse_{var}'].append(var_rmse)
                    model_var_rmses.append(var_rmse)
                
                model_var_avg_rmse = np.mean(model_var_rmses)
                results[f'model_{name}_var_avg_rmse'].append(model_var_avg_rmse)
                
                _, var_accs = compute_acc(forecast_full, current_gt)
                model_acc = np.mean(list(var_accs.values()))
                results[f'model_{name}_acc'].append(model_acc)
                for var, acc in var_accs.items():
                    results[f'model_{name}_acc_{var}'].append(acc)
                
                # 按变量加权集成
                for var_idx in range(NUM_VARIABLES):
                    var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
                    ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += predicted_weights[var_idx, model_idx] * var_f
            
            # 计算集成模型的 RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            results['overall_rmse'].append(overall_rmse)
            
            var_rmses = []
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results[f'var_{var}_rmse'].append(var_rmse)
                var_rmses.append(var_rmse)
            
            var_avg_rmse = np.mean(var_rmses)
            results['var_avg_rmse'].append(var_avg_rmse)
            
            # 计算集成模型的 ACC
            overall_acc, var_accs = compute_acc(ensemble_forecast, current_gt)
            results['overall_acc'].append(overall_acc)
            for var, acc in var_accs.items():
                results[f'var_{var}_acc'].append(acc)
    
    return results, all_weights


# =========================================================================
# 主函数
# =========================================================================
def main():
    print("="*70)
    print("🚀 模型 RMSE & ACC 评估脚本")
    print("="*70)
    print(f"测试时间: {TEST_TIMES[0].date()} 到 {TEST_TIMES[-1].date()}")
    print(f"变量: {VARIABLES}")
    print(f"基础模型: {BASE_MODELS}")
    print("="*70)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    all_results = {}
    base_model_metrics = {}  # 存储基础模型的指标
    
    for model_info in MODELS_TO_EVALUATE:
        name = model_info["name"]
        path = model_info["path"]
        model_type = model_info["type"]
        desc = model_info["description"]
        
        print(f"\n{'='*60}")
        print(f"📊 评估模型: {name}")
        print(f"   路径: {path}")
        print(f"   描述: {desc}")
        print(f"{'='*60}")
        
        if not os.path.exists(path):
            print(f"   ❌ 模型文件不存在，跳过")
            all_results[name] = {"error": "模型文件不存在"}
            continue
        
        try:
            if model_type == "ddpg":
                model = load_ddpg_actor(path, device)
                results, weights = evaluate_ddpg_model(model, TEST_TIMES, device)
            elif model_type == "supervised_multivar":
                model = load_supervised_multivar(path, device)
                results, weights = evaluate_supervised_multivar_model(model, TEST_TIMES, device)
            elif model_type == "single_var_combined":
                model = load_single_var_actors(path, device)  # 返回 dict {var: actor}
                results, weights = evaluate_single_var_combined_model(model, TEST_TIMES, device)
            elif model_type == "multivar_ddpg":
                model = load_multivar_ddpg(path, device)
                results, weights = evaluate_multivar_ddpg_model(model, TEST_TIMES, device)
            else:
                print(f"   ❌ 未知模型类型: {model_type}")
                all_results[name] = {"error": f"未知模型类型: {model_type}"}
                continue
            
            # 计算集成模型平均值
            avg_overall_rmse = np.mean(results['overall_rmse']) if results['overall_rmse'] else 0
            avg_var_avg_rmse = np.mean(results['var_avg_rmse']) if results['var_avg_rmse'] else 0
            avg_overall_acc = np.mean(results['overall_acc']) if results['overall_acc'] else 0
            avg_weights = np.mean(weights, axis=0) if weights else None
            
            # 计算各变量的 RMSE 和 ACC
            var_rmses = {}
            var_accs = {}
            for var in VARIABLES:
                var_rmses[var] = np.mean(results[f'var_{var}_rmse']) if results[f'var_{var}_rmse'] else 0
                var_accs[var] = np.mean(results[f'var_{var}_acc']) if results[f'var_{var}_acc'] else 0
            
            # 提取基础模型指标
            for model_name in BASE_MODELS:
                if model_name not in base_model_metrics:
                    base_model_metrics[model_name] = {
                        'rmse_list': [],
                        'acc_list': [],
                        'var_avg_rmse_list': [],
                        'var_rmse': {var: [] for var in VARIABLES},
                        'var_acc': {var: [] for var in VARIABLES}
                    }
                
                if results[f'model_{model_name}_rmse']:
                    base_model_metrics[model_name]['rmse_list'].extend(results[f'model_{model_name}_rmse'])
                if results[f'model_{model_name}_acc']:
                    base_model_metrics[model_name]['acc_list'].extend(results[f'model_{model_name}_acc'])
                if results[f'model_{model_name}_var_avg_rmse']:
                    base_model_metrics[model_name]['var_avg_rmse_list'].extend(results[f'model_{model_name}_var_avg_rmse'])
                for var in VARIABLES:
                    if results[f'model_{model_name}_rmse_{var}']:
                        base_model_metrics[model_name]['var_rmse'][var].extend(results[f'model_{model_name}_rmse_{var}'])
                    if results[f'model_{model_name}_acc_{var}']:
                        base_model_metrics[model_name]['var_acc'][var].extend(results[f'model_{model_name}_acc_{var}'])
            
            print(f"\n   📈 结果:")
            print(f"      整体 RMSE (Overall): {avg_overall_rmse:.6f}")
            print(f"      变量平均 RMSE (Var Avg): {avg_var_avg_rmse:.6f}")
            print(f"      整体 ACC: {avg_overall_acc:.6f}")
            print(f"      各变量 RMSE / ACC:")
            for var in VARIABLES:
                print(f"         {var}: RMSE={var_rmses[var]:.6f}, ACC={var_accs[var]:.6f}")
            
            print(f"      各基础模型 RMSE / ACC:")
            for model_name in BASE_MODELS:
                m_rmse = np.mean(results[f'model_{model_name}_rmse']) if results[f'model_{model_name}_rmse'] else 0
                m_acc = np.mean(results[f'model_{model_name}_acc']) if results[f'model_{model_name}_acc'] else 0
                print(f"         {model_name}: RMSE={m_rmse:.6f}, ACC={m_acc:.6f}")
            
            if avg_weights is not None:
                print(f"      平均权重: {avg_weights}")
            
            all_results[name] = {
                "description": desc,
                "overall_rmse": avg_overall_rmse,
                "var_avg_rmse": avg_var_avg_rmse,
                "overall_acc": avg_overall_acc,
                "var_rmses": var_rmses,
                "var_accs": var_accs,
                "model_rmses": {m: np.mean(results[f'model_{m}_rmse']) for m in BASE_MODELS},
                "model_accs": {m: np.mean(results[f'model_{m}_acc']) for m in BASE_MODELS},
                "avg_weights": avg_weights.tolist() if avg_weights is not None else None,
                "num_test_times": len(results['overall_rmse']),
            }
            
            # 释放模型
            if isinstance(model, dict):
                for m in model.values():
                    del m
            else:
                del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            import traceback
            print(f"   ❌ 评估失败: {e}")
            traceback.print_exc()
            all_results[name] = {"error": str(e)}
    
    # 计算基础模型的平均指标
    base_model_summary = {}
    for model_name, metrics in base_model_metrics.items():
        base_model_summary[model_name] = {
            'overall_rmse': np.mean(metrics['rmse_list']) if metrics['rmse_list'] else 0,
            'overall_acc': np.mean(metrics['acc_list']) if metrics['acc_list'] else 0,
            'var_avg_rmse': np.mean(metrics['var_avg_rmse_list']) if metrics['var_avg_rmse_list'] else 0,
            'var_rmses': {var: np.mean(rmses) if rmses else 0 for var, rmses in metrics['var_rmse'].items()},
            'var_accs': {var: np.mean(accs) if accs else 0 for var, accs in metrics['var_acc'].items()}
        }
    
    # 写入 Markdown 文件
    print(f"\n{'='*60}")
    print(f"📝 生成 Markdown 报告: {OUTPUT_MD}")
    print(f"{'='*60}")
    
    write_markdown_report(OUTPUT_MD, all_results, base_model_summary)
    
    print(f"✅ 报告已保存到: {OUTPUT_MD}")
    print("\n" + "="*70)
    print("评估完成！")
    print("="*70)


def write_markdown_report(output_path, all_results, base_model_summary):
    """生成详细的 Markdown 评估报告"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# 气象模型评估报告：RMSE 与 ACC 综合对比\n\n")
        f.write(f"**评估时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**测试数据**: 2015年1月1日 - 2015年12月20日 (共36天)\n\n")
        f.write(f"**变量**: {', '.join(VARIABLES)}\n\n")
        f.write(f"**基础模型**: {', '.join(BASE_MODELS)}\n\n")
        f.write("---\n\n")
        
        # =====================================================================
        # 公式说明部分
        # =====================================================================
        f.write("## 📐 评估指标公式说明\n\n")
        
        f.write("### 1. 整体 RMSE (Overall RMSE)\n\n")
        f.write("直接对所有数据点（所有变量、所有时间步、所有空间点）统一计算：\n\n")
        f.write("$$\\text{Overall RMSE} = \\sqrt{\\frac{1}{N_{total}} \\sum_{v=1}^{V} \\sum_{t=1}^{T} \\sum_{lat} \\sum_{lon} (f_{v,t,lat,lon} - g_{v,t,lat,lon})^2}$$\n\n")
        f.write("其中：\n")
        f.write("- $f$ = 预测值 (forecast)\n")
        f.write("- $g$ = 真实值 (ground truth)\n")
        f.write("- $V$ = 变量数量, $T$ = 时间步数\n")
        f.write("- $N_{total}$ = 所有数据点的总数\n\n")
        f.write("**特点**：数值范围大的变量（如 z500 ~数万 gpm）会**主导**这个指标。\n\n")
        
        f.write("### 2. 变量平均 RMSE (Var Avg RMSE)\n\n")
        f.write("先对每个变量**单独**计算 RMSE，再取**算术平均**：\n\n")
        f.write("$$\\text{RMSE}_v = \\sqrt{\\frac{1}{N_v} \\sum_{t} \\sum_{lat} \\sum_{lon} (f_{v,t,lat,lon} - g_{v,t,lat,lon})^2}$$\n\n")
        f.write("$$\\text{Var Avg RMSE} = \\frac{1}{V} \\sum_{v=1}^{V} \\text{RMSE}_v$$\n\n")
        f.write("**特点**：每个变量权重相等，不会被大数值变量主导。\n\n")
        
        f.write("### 3. ACC (Anomaly Correlation Coefficient)\n\n")
        f.write("ACC 是气象领域标准的评估指标，用于衡量预测场与真实场的**空间模式相似度**：\n\n")
        f.write("$$\\text{ACC} = \\frac{\\sum_{i} w_i (f'_i - \\bar{f'}) (g'_i - \\bar{g'})}{\\sqrt{\\sum_{i} w_i (f'_i - \\bar{f'})^2} \\cdot \\sqrt{\\sum_{i} w_i (g'_i - \\bar{g'})^2}}$$\n\n")
        f.write("其中：\n")
        f.write("- $f' = f - C$ (预测异常场，$C$ 为气候态)\n")
        f.write("- $g' = g - C$ (观测异常场)\n")
        f.write("- $\\bar{f'}, \\bar{g'}$ = 加权空间均值\n")
        f.write("- $w_i = \\cos(lat_i)$ (纬度权重，补偿不同纬度格点面积差异)\n")
        f.write("- 求和范围为空间维度 (lat, lon)\n\n")
        f.write("**取值范围**：$[-1, 1]$，越接近 **1** 表示预测越准确。\n\n")
        f.write("---\n\n")
        
        # =====================================================================
        # 学术论文风格综合对比表（所有模型统一）
        # =====================================================================
        f.write("## 📊 模型性能评估综合表\n\n")
        
        # 表头：Model | Overall RMSE | Var Avg RMSE | RMSE(var1) | ... | Overall ACC | ACC(var1) | ...
        header = "| Model | Overall RMSE ↓ | Var Avg RMSE ↓ |"
        for var in VARIABLES:
            header += f" RMSE ({var}) |"
        header += " Overall ACC ↑ |"
        for var in VARIABLES:
            header += f" ACC ({var}) |"
        f.write(header + "\n")
        
        separator = "|-------|----------------|----------------|"
        for var in VARIABLES:
            separator += "-------------|"
        separator += "---------------|"
        for var in VARIABLES:
            separator += "------------|"
        f.write(separator + "\n")
        
        # 先写基础模型
        for model_name in BASE_MODELS:
            if model_name in base_model_summary:
                metrics = base_model_summary[model_name]
                row = f"| {model_name} | {metrics['overall_rmse']:.4f} | {metrics['var_avg_rmse']:.4f} |"
                for var in VARIABLES:
                    var_rmse = metrics['var_rmses'].get(var, 0)
                    row += f" {var_rmse:.4f} |"
                row += f" {metrics['overall_acc']:.4f} |"
                for var in VARIABLES:
                    acc = metrics['var_accs'].get(var, 0)
                    row += f" {acc:.4f} |"
                f.write(row + "\n")
        
        # 再写集成模型（加粗标记为 Ours）
        for name, result in all_results.items():
            if "error" in result:
                row = f"| {name} | ❌ | ❌ |"
                for var in VARIABLES:
                    row += " ❌ |"
                row += " ❌ |"
                for var in VARIABLES:
                    row += " ❌ |"
                f.write(row + "\n")
            else:
                row = f"| **{name} (Ours)** | **{result['overall_rmse']:.4f}** | **{result['var_avg_rmse']:.4f}** |"
                for var in VARIABLES:
                    row += f" {result['var_rmses'][var]:.4f} |"
                row += f" **{result['overall_acc']:.4f}** |"
                for var in VARIABLES:
                    row += f" {result['var_accs'][var]:.4f} |"
                f.write(row + "\n")
        
        f.write("\n")
        
        # =====================================================================
        # LaTeX 格式输出
        # =====================================================================
        f.write("### LaTeX 格式\n\n")
        f.write("```latex\n")
        f.write("\\begin{table*}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Model Performance Comparison on Weather Forecasting}\n")
        f.write("\\label{tab:model_comparison}\n")
        f.write("\\resizebox{\\textwidth}{!}{\n")
        
        # 构建列格式: Model + Overall RMSE + Var Avg RMSE + 4 var RMSE + Overall ACC + 4 var ACC = 11列
        col_format = "l" + "c" * (2 + len(VARIABLES) + 1 + len(VARIABLES))
        f.write(f"\\begin{{tabular}}{{{col_format}}}\n")
        f.write("\\toprule\n")
        
        # LaTeX 表头
        latex_header = "\\textbf{Model} & \\textbf{RMSE$\\downarrow$} & \\textbf{Var Avg RMSE$\\downarrow$}"
        for var in VARIABLES:
            latex_header += f" & \\textbf{{RMSE$_{{{var}}}$}}"
        latex_header += " & \\textbf{ACC$\\uparrow$}"
        for var in VARIABLES:
            latex_header += f" & \\textbf{{ACC$_{{{var}}}$}}"
        latex_header += " \\\\\n"
        f.write(latex_header)
        f.write("\\midrule\n")
        
        # 基础模型
        for model_name in BASE_MODELS:
            if model_name in base_model_summary:
                metrics = base_model_summary[model_name]
                latex_row = f"{model_name} & {metrics['overall_rmse']:.4f} & {metrics['var_avg_rmse']:.4f}"
                for var in VARIABLES:
                    var_rmse = metrics['var_rmses'].get(var, 0)
                    latex_row += f" & {var_rmse:.4f}"
                latex_row += f" & {metrics['overall_acc']:.4f}"
                for var in VARIABLES:
                    acc = metrics['var_accs'].get(var, 0)
                    latex_row += f" & {acc:.4f}"
                latex_row += " \\\\\n"
                f.write(latex_row)
        
        f.write("\\midrule\n")
        
        # 集成模型
        for name, result in all_results.items():
            if "error" not in result:
                # 转义下划线
                latex_name = name.replace("_", "\\_")
                latex_row = f"\\textbf{{{latex_name} (Ours)}} & \\textbf{{{result['overall_rmse']:.4f}}} & \\textbf{{{result['var_avg_rmse']:.4f}}}"
                for var in VARIABLES:
                    latex_row += f" & {result['var_rmses'][var]:.4f}"
                latex_row += f" & \\textbf{{{result['overall_acc']:.4f}}}"
                for var in VARIABLES:
                    latex_row += f" & {result['var_accs'][var]:.4f}"
                latex_row += " \\\\\n"
                f.write(latex_row)
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("}\n")
        f.write("\\end{table*}\n")
        f.write("```\n")
        
        f.write("\n---\n\n")
        
        # =====================================================================
        # 详细结果
        # =====================================================================
        f.write("## 📋 集成模型详细结果\n\n")
        
        for name, result in all_results.items():
            f.write(f"### {name}\n\n")
            
            if "error" in result:
                f.write(f"**错误**: {result['error']}\n\n")
                continue
            
            f.write(f"**描述**: {result['description']}\n\n")
            f.write(f"**测试样本数**: {result['num_test_times']}\n\n")
            
            f.write("#### 汇总指标\n\n")
            f.write("| 指标 | 值 |\n")
            f.write("|------|----|\n")
            f.write(f"| 整体 RMSE (Overall) | {result['overall_rmse']:.6f} |\n")
            f.write(f"| 变量平均 RMSE (Var Avg) | {result['var_avg_rmse']:.6f} |\n")
            f.write(f"| 整体 ACC | {result['overall_acc']:.6f} |\n")
            
            f.write("\n#### 各变量 RMSE & ACC\n\n")
            f.write("| 变量 | RMSE | ACC |\n")
            f.write("|------|------|-----|\n")
            for var in VARIABLES:
                f.write(f"| {var} | {result['var_rmses'][var]:.6f} | {result['var_accs'][var]:.6f} |\n")
            
            f.write("\n#### 各基础模型指标 (未集成)\n\n")
            f.write("| 模型 | RMSE | ACC |\n")
            f.write("|------|------|-----|\n")
            for model_name in BASE_MODELS:
                rmse = result['model_rmses'].get(model_name, 0)
                acc = result['model_accs'].get(model_name, 0)
                f.write(f"| {model_name} | {rmse:.6f} | {acc:.6f} |\n")
            
            if result['avg_weights'] is not None:
                f.write("\n#### 平均权重\n\n")
                weights = result['avg_weights']
                if len(weights) == 4:
                    f.write("| 模型 | 权重 |\n")
                    f.write("|------|------|\n")
                    for i, model_name in enumerate(BASE_MODELS):
                        f.write(f"| {model_name} | {weights[i]:.6f} |\n")
                else:
                    # 16 权重
                    f.write("| 变量 | " + " | ".join(BASE_MODELS) + " |\n")
                    f.write("|------" + "|------" * len(BASE_MODELS) + "|\n")
                    for var_idx, var in enumerate(VARIABLES):
                        row = f"| {var} |"
                        for model_idx in range(NUM_BASE_MODELS):
                            idx = var_idx * NUM_BASE_MODELS + model_idx
                            row += f" {weights[idx]:.4f} |"
                        f.write(row + "\n")
            
            f.write("\n---\n\n")
        
        # =====================================================================
        # 结论与说明
        # =====================================================================
        f.write("## 📌 总结与说明\n\n")
        f.write("### 指标解读\n\n")
        f.write("- **RMSE (均方根误差)**：值越**小**越好，反映预测值与真实值的绝对误差大小\n")
        f.write("- **ACC (异常相关系数)**：值越**大**（接近1）越好，反映预测场与真实场的空间模式相似度\n\n")
        
        f.write("### 两种 RMSE 的区别\n\n")
        f.write("| 指标 | 计算方式 | 优点 | 缺点 |\n")
        f.write("|------|----------|------|------|\n")
        f.write("| 整体 RMSE | 所有数据点一起计算 | 反映总体预测误差 | 被大数值变量主导 |\n")
        f.write("| 变量平均 RMSE | 先按变量计算再平均 | 公平对待每个变量 | 可能忽略重要变量的误差 |\n\n")
        
        f.write("### 变量说明\n\n")
        f.write("| 变量 | 含义 | 典型数值范围 |\n")
        f.write("|------|------|-------------|\n")
        f.write("| t850 | 850hPa温度 | ~250-310 K |\n")
        f.write("| z500 | 500hPa位势高度 | ~4800-5900 gpm |\n")
        f.write("| v925 | 925hPa经向风 | ~-30-30 m/s |\n")
        f.write("| u850 | 850hPa纬向风 | ~-30-30 m/s |\n")


if __name__ == '__main__':
    main()
