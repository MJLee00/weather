#!/usr/bin/env python
# evaluate_models_rmse_with_plots.py
"""
评估多个模型的多种指标，并生成 per-lead-time RMSE 折线图：
1. 整体 RMSE（Overall RMSE）：直接对所有数据点计算
2. 变量平均 RMSE（Var Avg RMSE）：先对每个变量算 RMSE，再取平均
3. ACC（Anomaly Correlation Coefficient）：异常相关系数
4. 针对选定的一天，生成各模型 6h/12h/18h/24h RMSE 折线图（每个模型一张图）

模型：
1. DDPG_bs64: best_model_2022_bs64/actor_best.pth (DDPG Actor, 4权重)
2. SingleVar_DDPG_vts7: single_vts7/best_models (4个独立单变量Actor)
3. MultiVar_DDPG_vts7: singleinone_vts7/best_model/actor_multi_var_best.pth (多变量DDPG, 16权重)

测试数据：2015年 + 2021年的多个月份
"""
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from collections import defaultdict

from src.networks import Actor
from src.networks_multi_var import ActorMultiVar, NUM_VARIABLES, TOTAL_WEIGHTS
from src.networks_single_var import ActorSingleVar
from src.config import (
    VARIABLES, BASE_MODELS, NUM_BASE_MODELS, FORECAST_LEAD_TIME_HOURS,
    PREDICT_TIME, DEVICE
)

# =========================================================================
# 配置
# =========================================================================
# 所有测试时间
TEST_TIMES = [datetime(2015, d, 1) for d in range(1, 13)] + [
    datetime(2021, d, 10) for d in range(1, 13)] + [
    datetime(2021, d, 20) for d in range(1, 13)]

# 用于绘制 per-lead-time RMSE 折线图的那一天
PLOT_TIME = datetime(2015, 1, 1)

# Lead time hours（6h, 12h, 18h, 24h）
LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]

MODELS_TO_EVALUATE = [
    {
        "name": "DDPG_bs64",
        "display_name": "FATE-Unify",
        "path": "/data/work/wrm/project/weather-main/output_202602/best_model_2022_bs64/actor_best.pth",
        "type": "ddpg",
        "description": "DDPG模型 (batch_size=64, 2022年训练)"
    },
    {
        "name": "SingleVar_DDPG_vts7",
        "display_name": "FATE-MultiAgents",
        "path": "/data/work/wrm/project/weather-main/output_202602/single_vts7/best_models",
        "type": "single_var_combined",
        "description": "单变量DDPG组合 (4个独立模型, 每变量4权重, vts7)"
    },
    {
        "name": "MultiVar_DDPG_vts7",
        "display_name": "FATE-SingleAgent",
        "path": "/data/work/wrm/project/weather-main/output_202602/singleinone_vts7/best_model/actor_multi_var_best.pth",
        "type": "multivar_ddpg",
        "description": "多变量统一DDPG (1个模型, 16权重, vts7)"
    },
]

# 内部名 -> 显示名映射
DISPLAY_NAMES = {m["name"]: m["display_name"] for m in MODELS_TO_EVALUATE}

OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/eval_comparison"
OUTPUT_MD = os.path.join(OUTPUT_DIR, "model_evaluation_results.md")

# RMSE vs Epoch 训练曲线相关配置
OUTPUT_202602 = "/data/work/wrm/project/weather-main/output_202602"
DDPG_BS64_EVAL_DIR = os.path.join(OUTPUT_202602, "eval_results_2022_bs64")
SINGLE_VTS7_MODELS_DIR = os.path.join(OUTPUT_202602, "single_vts7", "models")
SINGLEINONE_MODELS_DIR = os.path.join(OUTPUT_202602, "singleinone_vts7", "models")

# 绘图列顺序（与参考图一致）
PLOT_VAR_ORDER = ['t850', 'u850', 'v925', 'z500']

# =========================================================================
# ACC 计算函数
# =========================================================================
def compute_acc(forecast, ground_truth, lat_weights=None):
    """
    计算 ACC（Anomaly Correlation Coefficient）
    
    参数:
        forecast: 预测数据 (batch, time, var, lat, lon)
        ground_truth: 真实数据 (batch, time, var, lat, lon)
        lat_weights: 纬度权重 (lat,)
        
    返回:
        overall_acc: 整体 ACC (所有变量平均)
        var_accs: 各变量 ACC dict
    """
    if isinstance(forecast, torch.Tensor):
        forecast = forecast.cpu().numpy()
    if isinstance(ground_truth, torch.Tensor):
        ground_truth = ground_truth.cpu().numpy()
    
    lat_size = forecast.shape[3]
    lon_size = forecast.shape[4]
    
    if lat_weights is None:
        lats = np.linspace(-90, 90, lat_size)
        lat_weights = np.cos(np.deg2rad(lats))
    else:
        if isinstance(lat_weights, torch.Tensor):
            lat_weights = lat_weights.cpu().numpy()
    
    weights_2d = lat_weights[:, np.newaxis] * np.ones((1, lon_size))
    weights_2d = weights_2d / weights_2d.sum()
    weights_5d = weights_2d[np.newaxis, np.newaxis, np.newaxis, :, :]
    
    num_vars = forecast.shape[2]
    var_accs = {}
    
    for var_idx in range(num_vars):
        f = forecast[:, :, var_idx:var_idx+1, :, :]
        g = ground_truth[:, :, var_idx:var_idx+1, :, :]
        
        f_mean = np.sum(weights_5d * f) / np.sum(weights_5d)
        g_mean = np.sum(weights_5d * g) / np.sum(weights_5d)
        
        f_diff = f - f_mean
        g_diff = g - g_mean
        
        numerator = np.sum(weights_5d * f_diff * g_diff)
        denominator = np.sqrt(np.sum(weights_5d * f_diff**2) * np.sum(weights_5d * g_diff**2))
        
        if denominator > 1e-10:
            acc = numerator / denominator
        else:
            acc = 0.0
        
        var_name = VARIABLES[var_idx] if var_idx < len(VARIABLES) else f"var_{var_idx}"
        var_accs[var_name] = float(acc)
    
    overall_acc = np.mean(list(var_accs.values()))
    return overall_acc, var_accs


def compute_model_metrics(forecast, ground_truth):
    """计算单个模型的所有指标：RMSE 和 ACC"""
    overall_rmse = np.sqrt(np.mean((forecast - ground_truth)**2))
    
    var_rmses = {}
    for var_idx, var in enumerate(VARIABLES):
        var_f = forecast[:, :, var_idx:var_idx+1, :, :]
        var_g = ground_truth[:, :, var_idx:var_idx+1, :, :]
        var_rmses[var] = np.sqrt(np.mean((var_f - var_g)**2))
    
    var_avg_rmse = np.mean(list(var_rmses.values()))
    overall_acc, var_accs = compute_acc(forecast, ground_truth)
    
    return {
        'overall_rmse': overall_rmse,
        'var_avg_rmse': var_avg_rmse,
        'var_rmses': var_rmses,
        'overall_acc': overall_acc,
        'var_accs': var_accs
    }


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
    """计算历史MSE"""
    historical_gt = get_ground_truth_silent(historical_time)
    
    if num_weights == 4:
        mses = np.zeros(NUM_BASE_MODELS, dtype=np.float32)
        for model_idx, name in enumerate(BASE_MODELS):
            forecast_full = load_cached_prediction_silent(name, historical_time)
            if forecast_full is None:
                raise RuntimeError(f"Cache not found for {name} at {historical_time}")
            if forecast_full.shape[1] > PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            if forecast_full.shape[3] == 720 and historical_gt.shape[3] == 719:
                forecast_full = forecast_full[:, :, :, :-1, :]
            mse = np.sqrt(np.mean((forecast_full - historical_gt)**2))
            mses[model_idx] = mse
        return mses
    else:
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


def load_single_var_actors(model_dir, device):
    """加载4个单变量 ActorSingleVar 模型"""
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
# 预测函数（返回集成预测和各基础模型预测）
# =========================================================================
def predict_ddpg(actor, test_time, device):
    """
    DDPG 模型预测，返回 ensemble_forecast 和 base_model_forecasts
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        return None, None, None
    
    historical_mses = compute_historical_mses(historical_time, num_weights=4)
    
    weather_tensor = torch.from_numpy(historical_weather).float()
    while weather_tensor.dim() < 6:
        weather_tensor = weather_tensor.unsqueeze(0)
    weather_tensor = weather_tensor.to(device)
    mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
    
    with torch.no_grad():
        predicted_weights = actor(weather_tensor, mses_tensor)
        predicted_weights = predicted_weights.cpu().numpy()[0]
    
    predicted_weights = predicted_weights / (predicted_weights.sum() + 1e-8)
    
    current_gt = get_ground_truth_silent(test_time)
    base_forecasts = {}
    ensemble_forecast = None
    
    for model_idx, name in enumerate(BASE_MODELS):
        forecast_full = load_cached_prediction_silent(name, test_time)
        if forecast_full is None:
            continue
        if forecast_full.shape[1] > PREDICT_TIME:
            forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
        if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
            forecast_full = forecast_full[:, :, :, :-1, :]
        
        base_forecasts[name] = forecast_full
        
        if ensemble_forecast is None:
            ensemble_forecast = predicted_weights[model_idx] * forecast_full.copy()
        else:
            ensemble_forecast += predicted_weights[model_idx] * forecast_full
    
    return ensemble_forecast, base_forecasts, current_gt


def predict_single_var_combined(actors, test_time, device):
    """
    单变量组合模型预测
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        return None, None, None
    
    historical_gt = get_ground_truth_silent(historical_time)
    
    # 计算每个变量每个模型的历史 RMSE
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
    
    current_gt = get_ground_truth_silent(test_time)
    ensemble_forecast = np.zeros_like(current_gt)
    
    # 预加载所有基础模型的当前预测
    base_forecasts = {}
    for name in BASE_MODELS:
        forecast_full = load_cached_prediction_silent(name, test_time)
        if forecast_full is None:
            continue
        if forecast_full.shape[1] > PREDICT_TIME:
            forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
        if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
            forecast_full = forecast_full[:, :, :, :-1, :]
        base_forecasts[name] = forecast_full
    
    with torch.no_grad():
        for var_idx, var in enumerate(VARIABLES):
            actor = actors[var]
            
            if historical_weather.ndim == 5:
                var_weather = historical_weather[:, :, var_idx:var_idx+1, :, :]
            elif historical_weather.ndim == 4:
                var_weather = historical_weather[:, var_idx:var_idx+1, :, :]
            else:
                var_weather = historical_weather[..., var_idx:var_idx+1, :, :]
            
            weather_tensor = torch.from_numpy(var_weather).float().to(device)
            mses_tensor = torch.from_numpy(var_historical_mses[var]).float().unsqueeze(0).to(device)
            
            predicted_weights = actor(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]
            predicted_weights = predicted_weights / (predicted_weights.sum() + 1e-8)
            
            for model_idx, name in enumerate(BASE_MODELS):
                if name not in base_forecasts:
                    continue
                var_f = base_forecasts[name][:, :, var_idx:var_idx+1, :, :]
                ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += predicted_weights[model_idx] * var_f
    
    return ensemble_forecast, base_forecasts, current_gt


def predict_multivar_ddpg(model, test_time, device):
    """
    多变量 DDPG 模型预测
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        return None, None, None
    
    # 处理天气数据维度到 (4, H, W)
    if historical_weather.ndim == 5:
        weather_4d = historical_weather[0, 0, :, :, :]
    elif historical_weather.ndim == 4:
        weather_4d = historical_weather[0, :, :, :]
    else:
        weather_4d = historical_weather
    
    TARGET_LAT = 719
    if weather_4d.shape[1] > TARGET_LAT:
        diff = weather_4d.shape[1] - TARGET_LAT
        start = diff // 2
        weather_4d = weather_4d[:, start:start+TARGET_LAT, :]
    
    historical_mses = compute_historical_mses(historical_time, num_weights=16)
    
    weather_tensor = torch.from_numpy(weather_4d).float().unsqueeze(0).to(device)
    mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
    
    with torch.no_grad():
        predicted_weights = model(weather_tensor, mses_tensor)
        predicted_weights = predicted_weights.cpu().numpy()[0]
    
    predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
    for var_idx in range(NUM_VARIABLES):
        predicted_weights[var_idx] = predicted_weights[var_idx] / (predicted_weights[var_idx].sum() + 1e-8)
    
    current_gt = get_ground_truth_silent(test_time)
    ensemble_forecast = np.zeros_like(current_gt)
    base_forecasts = {}
    
    for model_idx, name in enumerate(BASE_MODELS):
        forecast_full = load_cached_prediction_silent(name, test_time)
        if forecast_full is None:
            continue
        if forecast_full.shape[1] > PREDICT_TIME:
            forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
        if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
            forecast_full = forecast_full[:, :, :, :-1, :]
        
        base_forecasts[name] = forecast_full
        
        for var_idx in range(NUM_VARIABLES):
            var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
            ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += predicted_weights[var_idx, model_idx] * var_f
    
    return ensemble_forecast, base_forecasts, current_gt


# =========================================================================
# 评估函数（复用 evaluate_models_rmse.py 的逻辑）
# =========================================================================
def evaluate_model_overall(model_info, test_times, device):
    """
    评估一个模型在所有测试时间上的整体 RMSE / ACC
    返回 results dict 和 weights list
    """
    name = model_info["name"]
    path = model_info["path"]
    model_type = model_info["type"]
    
    # 加载模型
    if model_type == "ddpg":
        model = load_ddpg_actor(path, device)
    elif model_type == "single_var_combined":
        model = load_single_var_actors(path, device)
    elif model_type == "multivar_ddpg":
        model = load_multivar_ddpg(path, device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    results = defaultdict(list)
    all_weights = []
    
    for test_time in test_times:
        try:
            if model_type == "ddpg":
                ensemble_forecast, base_forecasts, current_gt = predict_ddpg(model, test_time, device)
            elif model_type == "single_var_combined":
                ensemble_forecast, base_forecasts, current_gt = predict_single_var_combined(model, test_time, device)
            elif model_type == "multivar_ddpg":
                ensemble_forecast, base_forecasts, current_gt = predict_multivar_ddpg(model, test_time, device)
            
            if ensemble_forecast is None:
                print(f"  ⚠️ Skipping {test_time}: no data")
                continue
            
            # 基础模型各变量指标
            for m_name, forecast in base_forecasts.items():
                for var_idx, var in enumerate(VARIABLES):
                    var_rmse = np.sqrt(np.mean((forecast[:, :, var_idx:var_idx+1, :, :] - 
                                               current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                    results[f'model_{m_name}_rmse_{var}'].append(var_rmse)
                
                _, var_accs = compute_acc(forecast, current_gt)
                for var, acc in var_accs.items():
                    results[f'model_{m_name}_acc_{var}'].append(acc)
            
            # 集成模型各变量指标
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results[f'var_{var}_rmse'].append(var_rmse)
            
            _, var_accs = compute_acc(ensemble_forecast, current_gt)
            for var, acc in var_accs.items():
                results[f'var_{var}_acc'].append(acc)
                
        except Exception as e:
            print(f"  ⚠️ Error at {test_time}: {e}")
            continue
    
    # 释放模型
    if isinstance(model, dict):
        for m in model.values():
            del m
    else:
        del model
    torch.cuda.empty_cache()
    
    return results


# =========================================================================
# Per-lead-time RMSE 计算
# =========================================================================
def compute_per_leadtime_rmse(ensemble_forecast, base_forecasts, current_gt):
    """
    计算每个 lead time 步的每个变量的 RMSE
    
    参数:
        ensemble_forecast: (B, T, V, H, W)
        base_forecasts: dict {model_name: (B, T, V, H, W)}
        current_gt: (B, T, V, H, W)
    
    返回:
        dict: {model_name: {var: [rmse_6h, rmse_12h, rmse_18h, rmse_24h]}}
    """
    all_rmses = {}
    
    # 基础模型
    for m_name, forecast in base_forecasts.items():
        var_rmses = {}
        for var_idx, var in enumerate(VARIABLES):
            rmses_by_lead = []
            for t_idx in range(PREDICT_TIME):
                rmse = np.sqrt(np.mean(
                    (forecast[0, t_idx, var_idx] - current_gt[0, t_idx, var_idx])**2
                ))
                rmses_by_lead.append(rmse)
            var_rmses[var] = rmses_by_lead
        all_rmses[m_name] = var_rmses
    
    # 集成模型
    var_rmses = {}
    for var_idx, var in enumerate(VARIABLES):
        rmses_by_lead = []
        for t_idx in range(PREDICT_TIME):
            rmse = np.sqrt(np.mean(
                (ensemble_forecast[0, t_idx, var_idx] - current_gt[0, t_idx, var_idx])**2
            ))
            rmses_by_lead.append(rmse)
        var_rmses[var] = rmses_by_lead
    all_rmses['RL_Ensemble'] = var_rmses
    
    return all_rmses


# =========================================================================
# 绘图函数
# =========================================================================
def save_rmse_leadtime_plot(all_rmses, model_name, plot_time, output_path):
    """
    绘制 per-lead-time RMSE 折线图（2x2 子图，每个变量一张）
    
    风格与 orig_vts7/eval_results/ep50_2015010100.png 保持一致：
    - 基础模型使用虚线 + 圆点标记
    - RL_Ensemble 使用实线 + 方块标记 + 黑色加粗
    """
    num_vars = len(VARIABLES)
    cols = 2
    rows = (num_vars + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    
    if num_vars == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for v_idx, var in enumerate(VARIABLES):
        ax = axes[v_idx]
        
        for name in BASE_MODELS:
            if name in all_rmses:
                rmses = all_rmses[name][var]
                ax.plot(LEAD_HOURS[:len(rmses)], rmses, 
                        label=name, marker='o', alpha=0.7, linestyle='--')
        
        if 'RL_Ensemble' in all_rmses:
            rmses = all_rmses['RL_Ensemble'][var]
            # 使用显示名称作为图例标签
            display = DISPLAY_NAMES.get(model_name, model_name)
            ax.plot(LEAD_HOURS[:len(rmses)], rmses,
                    label=display, marker='s', linewidth=3, 
                    color='black', zorder=10)
        
        ax.set_title(f"Variable: {var} (RMSE Comparison)", fontsize=14)
        ax.set_xlabel("Lead Time (Hours)")
        ax.set_ylabel("RMSE")
        ax.set_xticks(LEAD_HOURS)
        ax.set_xlim(min(LEAD_HOURS) - 2, max(LEAD_HOURS) + 2)
        ax.legend()
        ax.grid(True, which='both', linestyle=':', alpha=0.5)
    
    # 隐藏多余的子图
    for i in range(num_vars, len(axes)):
        fig.delaxes(axes[i])
    
    time_str = plot_time.strftime('%Y%m%d%H')
    display = DISPLAY_NAMES.get(model_name, model_name)
    fig.suptitle(f"{display} — RMSE by Lead Time ({time_str})", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   📊 Plot saved: {output_path}")


def save_rmse_csv(all_rmses, model_name, plot_time, output_path):
    """保存 per-lead-time RMSE 到 CSV"""
    with open(output_path, 'w') as f:
        f.write("Model_Name,Lead_Hour,Variable,RMSE\n")
        for m_name in list(BASE_MODELS) + ['RL_Ensemble']:
            if m_name not in all_rmses:
                continue
            for var in VARIABLES:
                for t_idx, lead_h in enumerate(LEAD_HOURS):
                    rmse = all_rmses[m_name][var][t_idx]
                    f.write(f"{m_name},{lead_h},{var},{rmse:.6f}\n")
    print(f"   📄 CSV saved: {output_path}")


# =========================================================================
# Markdown 报告
# =========================================================================
# =========================================================================
# RMSE vs Epoch 训练曲线图
# =========================================================================
def compute_base_model_per_leadtime_rmse(test_time):
    """
    计算各基础模型在指定测试时间的 per-lead-time, per-variable RMSE（只需算一次）
    返回: {model_name: {var: [rmse_6h, rmse_12h, rmse_18h, rmse_24h]}}
    """
    current_gt = get_ground_truth_silent(test_time)
    base_rmses = {}
    
    for name in BASE_MODELS:
        forecast = load_cached_prediction_silent(name, test_time)
        if forecast is None:
            continue
        if forecast.shape[1] > PREDICT_TIME:
            forecast = forecast[:, :PREDICT_TIME, :, :, :]
        if forecast.shape[3] == 720 and current_gt.shape[3] == 719:
            forecast = forecast[:, :, :, :-1, :]
        
        var_rmses = {}
        for var_idx, var in enumerate(VARIABLES):
            rmses_by_lead = []
            for t_idx in range(PREDICT_TIME):
                rmse = np.sqrt(np.mean(
                    (forecast[0, t_idx, var_idx] - current_gt[0, t_idx, var_idx])**2
                ))
                rmses_by_lead.append(rmse)
            var_rmses[var] = rmses_by_lead
        base_rmses[name] = var_rmses
    
    return base_rmses, current_gt


def generate_rmse_curves_ddpg_bs64(test_time, output_path):
    """
    DDPG_bs64 的 RMSE vs Epoch 曲线图
    数据来源: eval_results_2022_bs64/ep{N}_{time_str}.csv
    """
    import csv
    
    time_str = test_time.strftime('%Y%m%d%H')
    print(f"\n   📈 生成 DDPG_bs64 RMSE vs Epoch 曲线图 (test={time_str}) ...")
    
    # 1) 扫描所有 epoch CSV 文件
    epoch_data = {}  # {epoch: {model: {var: {lead_hour: rmse}}}}
    
    if not os.path.exists(DDPG_BS64_EVAL_DIR):
        print(f"   ⚠️ 目录不存在: {DDPG_BS64_EVAL_DIR}")
        return
    
    for fname in os.listdir(DDPG_BS64_EVAL_DIR):
        if fname.endswith(f'_{time_str}.csv') and fname.startswith('ep'):
            epoch_str = fname.split('_')[0][2:]  # "ep10_..." -> "10"
            try:
                epoch = int(epoch_str)
            except ValueError:
                continue
            
            csv_path = os.path.join(DDPG_BS64_EVAL_DIR, fname)
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                data = {}
                for row in reader:
                    m = row['Model_Name']
                    lh = int(row['Lead_Hour'])
                    var = row['Variable']
                    rmse = float(row['RMSE'])
                    if m not in data:
                        data[m] = {}
                    if var not in data[m]:
                        data[m][var] = {}
                    data[m][var][lh] = rmse
                epoch_data[epoch] = data
    
    if not epoch_data:
        print("   ⚠️ 未找到任何 epoch CSV 数据")
        return
    
    epochs_sorted = sorted(epoch_data.keys())
    print(f"   找到 {len(epochs_sorted)} 个 epoch: {epochs_sorted[0]} ~ {epochs_sorted[-1]}")
    
    # 2) 提取基础模型 RMSE（来自第一个 epoch，因为是常数）
    first_data = epoch_data[epochs_sorted[0]]
    base_rmses = {}  # {model: {var: {lh: rmse}}}
    for m in BASE_MODELS:
        if m in first_data:
            base_rmses[m] = first_data[m]
    
    # 3) 提取 RL_Ensemble 随 epoch 变化的 RMSE
    ensemble_rmses = {}  # {epoch: {var: {lh: rmse}}}
    for ep in epochs_sorted:
        if 'RL_Ensemble' in epoch_data[ep]:
            ensemble_rmses[ep] = epoch_data[ep]['RL_Ensemble']
    
    # 4) 绘图
    _plot_rmse_vs_epoch(
        epochs_sorted, ensemble_rmses, base_rmses,
        title=f"FATE-Unify: RMSE vs Epoch  (Test Date: {time_str})",
        output_path=output_path,
        ensemble_label='FATE-Unify'
    )


def generate_rmse_curves_single_var(test_time, device, output_path):
    """
    SingleVar_DDPG_vts7 的 RMSE vs Epoch 曲线图
    遍历各 epoch 检查点，加载4个单变量 Actor，计算 per-lead-time RMSE
    """
    time_str = test_time.strftime('%Y%m%d%H')
    print(f"\n   📈 生成 SingleVar_DDPG_vts7 RMSE vs Epoch 曲线图 (test={time_str}) ...")
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 预加载不变的数据
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        print(f"   ⚠️ 无法加载历史天气数据")
        return
    
    historical_gt = get_ground_truth_silent(historical_time)
    base_rmses_data, current_gt = compute_base_model_per_leadtime_rmse(test_time)
    
    # 预加载基础模型预测
    base_forecasts = {}
    for name in BASE_MODELS:
        forecast = load_cached_prediction_silent(name, test_time)
        if forecast is None:
            continue
        if forecast.shape[1] > PREDICT_TIME:
            forecast = forecast[:, :PREDICT_TIME, :, :, :]
        if forecast.shape[3] == 720 and current_gt.shape[3] == 719:
            forecast = forecast[:, :, :, :-1, :]
        base_forecasts[name] = forecast
    
    # 计算每个变量的历史 MSE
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
    
    # 找到所有变量共有的 epoch
    all_var_epochs = {}
    for var in VARIABLES:
        var_dir = os.path.join(SINGLE_VTS7_MODELS_DIR, var)
        if not os.path.exists(var_dir):
            continue
        eps = set()
        for f in os.listdir(var_dir):
            if f.startswith(f'actor_{var}_') and f.endswith('.pth'):
                try:
                    ep = int(f.replace(f'actor_{var}_', '').replace('.pth', ''))
                    eps.add(ep)
                except ValueError:
                    pass
        all_var_epochs[var] = eps
    
    # 取所有变量的交集
    common_epochs = set.intersection(*all_var_epochs.values()) if all_var_epochs else set()
    epochs_sorted = sorted(common_epochs)
    
    if not epochs_sorted:
        print("   ⚠️ 未找到公共 epoch 检查点")
        return
    
    print(f"   找到 {len(epochs_sorted)} 个公共 epoch: {epochs_sorted[0]} ~ {epochs_sorted[-1]}")
    
    # 遍历每个 epoch，计算 RL_Ensemble per-lead-time RMSE
    ensemble_rmses = {}
    
    for ep_idx, ep in enumerate(epochs_sorted):
        if ep_idx % 10 == 0:
            print(f"   处理 epoch {ep} ({ep_idx+1}/{len(epochs_sorted)}) ...")
        
        try:
            # 加载 4 个单变量 Actor
            actors = {}
            for var in VARIABLES:
                model_path = os.path.join(SINGLE_VTS7_MODELS_DIR, var, f"actor_{var}_{ep}.pth")
                actor = ActorSingleVar().to(device)
                actor.load_state_dict(torch.load(model_path, map_location=device))
                actor.eval()
                actors[var] = actor
            
            # 预测集成
            ensemble_forecast = np.zeros_like(current_gt)
            
            with torch.no_grad():
                for var_idx, var in enumerate(VARIABLES):
                    actor = actors[var]
                    
                    if historical_weather.ndim == 5:
                        var_weather = historical_weather[:, :, var_idx:var_idx+1, :, :]
                    elif historical_weather.ndim == 4:
                        var_weather = historical_weather[:, var_idx:var_idx+1, :, :]
                    else:
                        var_weather = historical_weather[..., var_idx:var_idx+1, :, :]
                    
                    weather_tensor = torch.from_numpy(var_weather).float().to(device)
                    mses_tensor = torch.from_numpy(var_historical_mses[var]).float().unsqueeze(0).to(device)
                    
                    predicted_weights = actor(weather_tensor, mses_tensor)
                    predicted_weights = predicted_weights.cpu().numpy()[0]
                    predicted_weights = predicted_weights / (predicted_weights.sum() + 1e-8)
                    
                    for model_idx, name in enumerate(BASE_MODELS):
                        if name not in base_forecasts:
                            continue
                        var_f = base_forecasts[name][:, :, var_idx:var_idx+1, :, :]
                        ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += predicted_weights[model_idx] * var_f
            
            # 计算 per-lead-time RMSE
            var_rmses = {}
            for var_idx, var in enumerate(VARIABLES):
                rmses_by_lead = {}
                for t_idx in range(PREDICT_TIME):
                    lh = LEAD_HOURS[t_idx]
                    rmse = np.sqrt(np.mean(
                        (ensemble_forecast[0, t_idx, var_idx] - current_gt[0, t_idx, var_idx])**2
                    ))
                    rmses_by_lead[lh] = rmse
                var_rmses[var] = rmses_by_lead
            ensemble_rmses[ep] = var_rmses
            
            # 释放
            for a in actors.values():
                del a
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"   ⚠️ Epoch {ep} 失败: {e}")
            continue
    
    # 转换 base_rmses 格式: {model: {var: {lh: rmse}}}
    base_rmses_fmt = {}
    for m, var_dict in base_rmses_data.items():
        base_rmses_fmt[m] = {}
        for var, rmse_list in var_dict.items():
            base_rmses_fmt[m][var] = {LEAD_HOURS[i]: rmse_list[i] for i in range(len(rmse_list))}
    
    _plot_rmse_vs_epoch(
        sorted(ensemble_rmses.keys()), ensemble_rmses, base_rmses_fmt,
        title=f"FATE-MultiAgents: RMSE vs Epoch  (Test Date: {time_str})",
        output_path=output_path,
        ensemble_label='FATE-MultiAgents'
    )


def generate_rmse_curves_multivar(test_time, device, output_path):
    """
    MultiVar_DDPG_vts7 的 RMSE vs Epoch 曲线图
    遍历各 epoch 检查点，加载 ActorMultiVar，计算 per-lead-time RMSE
    """
    time_str = test_time.strftime('%Y%m%d%H')
    print(f"\n   📈 生成 MultiVar_DDPG_vts7 RMSE vs Epoch 曲线图 (test={time_str}) ...")
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 预加载不变数据
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        print(f"   ⚠️ 无法加载历史天气数据")
        return
    
    # 处理天气数据维度到 (4, H, W)
    if historical_weather.ndim == 5:
        weather_4d = historical_weather[0, 0, :, :, :]
    elif historical_weather.ndim == 4:
        weather_4d = historical_weather[0, :, :, :]
    else:
        weather_4d = historical_weather
    
    TARGET_LAT = 719
    if weather_4d.shape[1] > TARGET_LAT:
        diff = weather_4d.shape[1] - TARGET_LAT
        start = diff // 2
        weather_4d = weather_4d[:, start:start+TARGET_LAT, :]
    
    historical_mses = compute_historical_mses(historical_time, num_weights=16)
    base_rmses_data, current_gt = compute_base_model_per_leadtime_rmse(test_time)
    
    # 预加载基础模型预测
    base_forecasts = {}
    for name in BASE_MODELS:
        forecast = load_cached_prediction_silent(name, test_time)
        if forecast is None:
            continue
        if forecast.shape[1] > PREDICT_TIME:
            forecast = forecast[:, :PREDICT_TIME, :, :, :]
        if forecast.shape[3] == 720 and current_gt.shape[3] == 719:
            forecast = forecast[:, :, :, :-1, :]
        base_forecasts[name] = forecast
    
    # 扫描 epoch 检查点
    epochs = []
    if os.path.exists(SINGLEINONE_MODELS_DIR):
        for f in os.listdir(SINGLEINONE_MODELS_DIR):
            if f.startswith('actor_multi_var_') and f.endswith('.pth'):
                try:
                    ep = int(f.replace('actor_multi_var_', '').replace('.pth', ''))
                    epochs.append(ep)
                except ValueError:
                    pass
    
    epochs_sorted = sorted(epochs)
    if not epochs_sorted:
        print("   ⚠️ 未找到 epoch 检查点")
        return
    
    print(f"   找到 {len(epochs_sorted)} 个 epoch: {epochs_sorted[0]} ~ {epochs_sorted[-1]}")
    
    weather_tensor = torch.from_numpy(weather_4d).float().unsqueeze(0).to(device)
    mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
    
    ensemble_rmses = {}
    
    for ep_idx, ep in enumerate(epochs_sorted):
        if ep_idx % 10 == 0:
            print(f"   处理 epoch {ep} ({ep_idx+1}/{len(epochs_sorted)}) ...")
        
        try:
            model_path = os.path.join(SINGLEINONE_MODELS_DIR, f"actor_multi_var_{ep}.pth")
            model = ActorMultiVar().to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            
            with torch.no_grad():
                predicted_weights = model(weather_tensor, mses_tensor)
                predicted_weights = predicted_weights.cpu().numpy()[0]
            
            predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            for vi in range(NUM_VARIABLES):
                predicted_weights[vi] = predicted_weights[vi] / (predicted_weights[vi].sum() + 1e-8)
            
            # 集成预测
            ensemble_forecast = np.zeros_like(current_gt)
            for model_idx, name in enumerate(BASE_MODELS):
                if name not in base_forecasts:
                    continue
                for vi in range(NUM_VARIABLES):
                    var_f = base_forecasts[name][:, :, vi:vi+1, :, :]
                    ensemble_forecast[:, :, vi:vi+1, :, :] += predicted_weights[vi, model_idx] * var_f
            
            # per-lead-time RMSE
            var_rmses = {}
            for var_idx, var in enumerate(VARIABLES):
                rmses_by_lead = {}
                for t_idx in range(PREDICT_TIME):
                    lh = LEAD_HOURS[t_idx]
                    rmse = np.sqrt(np.mean(
                        (ensemble_forecast[0, t_idx, var_idx] - current_gt[0, t_idx, var_idx])**2
                    ))
                    rmses_by_lead[lh] = rmse
                var_rmses[var] = rmses_by_lead
            ensemble_rmses[ep] = var_rmses
            
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"   ⚠️ Epoch {ep} 失败: {e}")
            continue
    
    # 转换 base_rmses 格式
    base_rmses_fmt = {}
    for m, var_dict in base_rmses_data.items():
        base_rmses_fmt[m] = {}
        for var, rmse_list in var_dict.items():
            base_rmses_fmt[m][var] = {LEAD_HOURS[i]: rmse_list[i] for i in range(len(rmse_list))}
    
    _plot_rmse_vs_epoch(
        sorted(ensemble_rmses.keys()), ensemble_rmses, base_rmses_fmt,
        title=f"FATE-SingleAgent: RMSE vs Epoch  (Test Date: {time_str})",
        output_path=output_path,
        ensemble_label='FATE-SingleAgent'
    )


def _plot_rmse_vs_epoch(epochs_sorted, ensemble_rmses, base_rmses, title, output_path,
                        ensemble_label='RL_Ensemble'):
    """
    绘制 RMSE vs Epoch 训练曲线图（4行×4列，行=lead time，列=变量）
    
    风格参考: orig_vts7/eval_results/rmse_curves_2015010100.png
    - 基础模型: 彩色水平虚线
    - RL_Ensemble: 红色实线
    
    参数:
        epochs_sorted: 排序后的 epoch 列表
        ensemble_rmses: {epoch: {var: {lead_hour: rmse}}}
        base_rmses: {model_name: {var: {lead_hour: rmse}}}
        title: 总标题
        output_path: 输出路径
        ensemble_label: RL_Ensemble 曲线的图例标签（显示名称）
    """
    # 颜色和样式
    base_colors = {
        'Pangu6': '#9B59B6',
        'FuXi': '#F39C12', 
        'FengWu': '#2ECC71',
        'Aurora': '#3498DB'
    }
    
    fig, axes = plt.subplots(len(LEAD_HOURS), len(PLOT_VAR_ORDER),
                             figsize=(5 * len(PLOT_VAR_ORDER), 3.5 * len(LEAD_HOURS)))
    
    for row_idx, lh in enumerate(LEAD_HOURS):
        for col_idx, var in enumerate(PLOT_VAR_ORDER):
            ax = axes[row_idx, col_idx]
            
            # RL_Ensemble 曲线
            rl_rmses = []
            valid_epochs = []
            for ep in epochs_sorted:
                if ep in ensemble_rmses and var in ensemble_rmses[ep] and lh in ensemble_rmses[ep][var]:
                    rl_rmses.append(ensemble_rmses[ep][var][lh])
                    valid_epochs.append(ep)
            
            if valid_epochs:
                ax.plot(valid_epochs, rl_rmses, color='red', linewidth=1.5,
                        label=ensemble_label, zorder=10)
            
            # 基础模型水平参考线
            for m_name in BASE_MODELS:
                if m_name in base_rmses and var in base_rmses[m_name] and lh in base_rmses[m_name][var]:
                    val = base_rmses[m_name][var][lh]
                    color = base_colors.get(m_name, 'gray')
                    ax.axhline(y=val, color=color, linewidth=1.2, linestyle='--',
                               alpha=0.7, label=m_name)
            
            ax.set_title(f'{var} (Lead {lh}h)', fontsize=11)
            ax.set_xlabel('Epoch', fontsize=9)
            ax.set_ylabel('RMSE', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc='best')
            ax.tick_params(labelsize=8)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   📊 RMSE vs Epoch 图已保存: {output_path}")


def write_markdown_report(output_path, all_results, base_model_summary):
    """生成 Markdown 评估报告"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# 气象模型评估报告：RMSE & ACC 综合对比（含 Lead-Time 折线图）\n\n")
        f.write(f"**评估时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**测试数据**: 共 {len(TEST_TIMES)} 天\n\n")
        f.write(f"**折线图选定日期**: {PLOT_TIME.strftime('%Y-%m-%d')}\n\n")
        f.write(f"**变量**: {', '.join(VARIABLES)}\n\n")
        f.write(f"**基础模型**: {', '.join(BASE_MODELS)}\n\n")
        f.write("---\n\n")
        
        # 综合对比表（各变量 RMSE & ACC）
        f.write("## 模型性能评估综合表（各变量）\n\n")
        
        header = "| Model |"
        for var in VARIABLES:
            header += f" RMSE ({var}) ↓ |"
        for var in VARIABLES:
            header += f" ACC ({var}) ↑ |"
        f.write(header + "\n")
        
        separator = "|-------|"
        for _ in VARIABLES:
            separator += "-------------|"
        for _ in VARIABLES:
            separator += "------------|"
        f.write(separator + "\n")
        
        # 基础模型
        for model_name in BASE_MODELS:
            if model_name in base_model_summary:
                metrics = base_model_summary[model_name]
                row = f"| {model_name} |"
                for var in VARIABLES:
                    row += f" {metrics['var_rmses'].get(var, 0):.4f} |"
                for var in VARIABLES:
                    row += f" {metrics['var_accs'].get(var, 0):.4f} |"
                f.write(row + "\n")
        
        # 集成模型
        for name, result in all_results.items():
            if "error" in result:
                continue
            display = DISPLAY_NAMES.get(name, name)
            row = f"| **{display} (Ours)** |"
            for var in VARIABLES:
                row += f" **{result['var_rmses'][var]:.4f}** |"
            for var in VARIABLES:
                row += f" **{result['var_accs'][var]:.4f}** |"
            f.write(row + "\n")
        
        f.write("\n---\n\n")
        
        # 折线图说明
        f.write("## Per-Lead-Time RMSE 折线图\n\n")
        for model_info in MODELS_TO_EVALUATE:
            name = model_info["name"]
            display = model_info["display_name"]
            time_str = PLOT_TIME.strftime('%Y%m%d%H')
            png_name = f"{name}_{time_str}.png"
            f.write(f"### {display}\n\n")
            f.write(f"![{display} RMSE](./{png_name})\n\n")
        
        f.write("---\n\n")
        
        # RMSE vs Epoch 曲线图
        f.write("## RMSE vs Epoch 训练曲线图\n\n")
        time_str_md = PLOT_TIME.strftime('%Y%m%d%H')
        for model_info in MODELS_TO_EVALUATE:
            name = model_info["name"]
            display = model_info["display_name"]
            curves_name = f"rmse_curves_{name}_{time_str_md}.png"
            f.write(f"### {display}\n\n")
            f.write(f"![{display} RMSE vs Epoch](./{curves_name})\n\n")
        
        f.write("---\n\n")
        f.write("## 指标说明\n\n")
        f.write("- **RMSE**: 均方根误差，越小越好\n")
        f.write("- **ACC**: 异常相关系数，越大越好（接近1最佳）\n")
        f.write("- **Lead Time**: 预报时效（6h/12h/18h/24h）\n")


# =========================================================================
# 主函数
# =========================================================================
def main():
    print("=" * 70)
    print("🚀 模型 RMSE & ACC 评估 + Per-Lead-Time 折线图")
    print("=" * 70)
    print(f"测试时间数: {len(TEST_TIMES)}")
    print(f"折线图日期: {PLOT_TIME}")
    print(f"变量: {VARIABLES}")
    print(f"基础模型: {BASE_MODELS}")
    print(f"Lead hours: {LEAD_HOURS}")
    print("=" * 70)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_results = {}
    base_model_metrics = {}
    
    for model_info in MODELS_TO_EVALUATE:
        name = model_info["name"]
        path = model_info["path"]
        model_type = model_info["type"]
        desc = model_info["description"]
        
        display = model_info["display_name"]
        
        print(f"\n{'='*60}")
        print(f"📊 评估模型: {display} ({name})")
        print(f"   路径: {path}")
        print(f"   描述: {desc}")
        print(f"{'='*60}")
        
        if not os.path.exists(path):
            print(f"   ❌ 模型文件不存在，跳过")
            all_results[name] = {"error": "模型文件不存在"}
            continue
        
        try:
            # =====================================================
            # 第一步：各变量 RMSE & ACC 评估
            # =====================================================
            print(f"\n   📈 计算各变量 RMSE & ACC ...")
            results = evaluate_model_overall(model_info, TEST_TIMES, device)
            
            var_rmses = {}
            var_accs = {}
            for var in VARIABLES:
                var_rmses[var] = np.mean(results[f'var_{var}_rmse']) if results[f'var_{var}_rmse'] else 0
                var_accs[var] = np.mean(results[f'var_{var}_acc']) if results[f'var_{var}_acc'] else 0
            
            # 收集基础模型各变量指标
            for m_name in BASE_MODELS:
                if m_name not in base_model_metrics:
                    base_model_metrics[m_name] = {
                        'var_rmse': {v: [] for v in VARIABLES},
                        'var_acc': {v: [] for v in VARIABLES}
                    }
                for var in VARIABLES:
                    if results[f'model_{m_name}_rmse_{var}']:
                        base_model_metrics[m_name]['var_rmse'][var].extend(results[f'model_{m_name}_rmse_{var}'])
                    if results[f'model_{m_name}_acc_{var}']:
                        base_model_metrics[m_name]['var_acc'][var].extend(results[f'model_{m_name}_acc_{var}'])
            
            print(f"      各变量 RMSE / ACC:")
            for var in VARIABLES:
                print(f"         {var}: RMSE={var_rmses[var]:.6f}, ACC={var_accs[var]:.6f}")
            
            num_test = len(results[f'var_{VARIABLES[0]}_rmse']) if results[f'var_{VARIABLES[0]}_rmse'] else 0
            all_results[name] = {
                "description": desc,
                "var_rmses": var_rmses,
                "var_accs": var_accs,
                "num_test_times": num_test,
            }
            
            # =====================================================
            # 第二步：选定日期的 per-lead-time RMSE 折线图
            # =====================================================
            print(f"\n   📉 生成 {PLOT_TIME.strftime('%Y-%m-%d')} 的 per-lead-time RMSE 折线图 ...")
            
            # 重新加载模型，进行选定日期的预测
            if model_type == "ddpg":
                model_obj = load_ddpg_actor(path, device)
                ensemble_forecast, base_forecasts, current_gt = predict_ddpg(model_obj, PLOT_TIME, device)
            elif model_type == "single_var_combined":
                model_obj = load_single_var_actors(path, device)
                ensemble_forecast, base_forecasts, current_gt = predict_single_var_combined(model_obj, PLOT_TIME, device)
            elif model_type == "multivar_ddpg":
                model_obj = load_multivar_ddpg(path, device)
                ensemble_forecast, base_forecasts, current_gt = predict_multivar_ddpg(model_obj, PLOT_TIME, device)
            
            if ensemble_forecast is not None:
                # 计算 per-lead-time RMSE
                per_lead_rmses = compute_per_leadtime_rmse(ensemble_forecast, base_forecasts, current_gt)
                
                # 保存图片
                time_str = PLOT_TIME.strftime('%Y%m%d%H')
                png_path = os.path.join(OUTPUT_DIR, f"{name}_{time_str}.png")
                csv_path = os.path.join(OUTPUT_DIR, f"{name}_{time_str}.csv")
                
                save_rmse_leadtime_plot(per_lead_rmses, name, PLOT_TIME, png_path)
                save_rmse_csv(per_lead_rmses, name, PLOT_TIME, csv_path)
            else:
                print(f"   ⚠️ 无法获取 {PLOT_TIME} 的预测数据")
            
            # 释放模型
            if isinstance(model_obj, dict):
                for m in model_obj.values():
                    del m
            else:
                del model_obj
            torch.cuda.empty_cache()
            
        except Exception as e:
            import traceback
            print(f"   ❌ 评估失败: {e}")
            traceback.print_exc()
            all_results[name] = {"error": str(e)}
    
    # =====================================================
    # 第三步：RMSE vs Epoch 训练曲线图（3张大图）
    # =====================================================
    print(f"\n{'='*60}")
    print(f"📈 生成 RMSE vs Epoch 训练曲线图 ...")
    print(f"{'='*60}")
    
    time_str = PLOT_TIME.strftime('%Y%m%d%H')
    
    try:
        generate_rmse_curves_ddpg_bs64(
            PLOT_TIME,
            os.path.join(OUTPUT_DIR, f"rmse_curves_DDPG_bs64_{time_str}.png")
        )
    except Exception as e:
        print(f"   ❌ DDPG_bs64 曲线图失败: {e}")
    
    try:
        generate_rmse_curves_single_var(
            PLOT_TIME, device,
            os.path.join(OUTPUT_DIR, f"rmse_curves_SingleVar_DDPG_vts7_{time_str}.png")
        )
    except Exception as e:
        print(f"   ❌ SingleVar 曲线图失败: {e}")
    
    try:
        generate_rmse_curves_multivar(
            PLOT_TIME, device,
            os.path.join(OUTPUT_DIR, f"rmse_curves_MultiVar_DDPG_vts7_{time_str}.png")
        )
    except Exception as e:
        print(f"   ❌ MultiVar 曲线图失败: {e}")
    
    # 基础模型汇总
    base_model_summary = {}
    for model_name, metrics in base_model_metrics.items():
        base_model_summary[model_name] = {
            'var_rmses': {v: np.mean(rmses) if rmses else 0 for v, rmses in metrics['var_rmse'].items()},
            'var_accs': {v: np.mean(accs) if accs else 0 for v, accs in metrics['var_acc'].items()}
        }
    
    # 写入 Markdown 报告
    print(f"\n{'='*60}")
    print(f"📝 生成 Markdown 报告: {OUTPUT_MD}")
    write_markdown_report(OUTPUT_MD, all_results, base_model_summary)
    print(f"✅ 报告已保存")
    
    # 打印最终汇总（各变量）
    print(f"\n{'='*70}")
    print("📊 最终汇总（各变量 RMSE / ACC）")
    print(f"{'='*70}")
    
    for var in VARIABLES:
        print(f"\n  --- {var} ---")
        print(f"  {'模型':<30} {'RMSE':>12} {'ACC':>12}")
        print(f"  {'-'*54}")
        for model_name in BASE_MODELS:
            if model_name in base_model_summary:
                m = base_model_summary[model_name]
                print(f"  {model_name:<30} {m['var_rmses'].get(var, 0):>12.6f} {m['var_accs'].get(var, 0):>12.6f}")
        for name, result in all_results.items():
            if "error" not in result:
                display = DISPLAY_NAMES.get(name, name)
                print(f"  {display + ' (Ours)':<30} {result['var_rmses'][var]:>12.6f} {result['var_accs'][var]:>12.6f}")
    
    print(f"\n✅ 所有结果已保存到: {OUTPUT_DIR}")
    print(f"   - Markdown 报告: {OUTPUT_MD}")
    time_str = PLOT_TIME.strftime('%Y%m%d%H')
    for model_info in MODELS_TO_EVALUATE:
        display = model_info['display_name']
        print(f"   - [{display}] Lead-Time 折线图: {model_info['name']}_{time_str}.png")
        print(f"   - [{display}] Lead-Time CSV:    {model_info['name']}_{time_str}.csv")
        print(f"   - [{display}] Epoch 曲线图:     rmse_curves_{model_info['name']}_{time_str}.png")
    
    print("\n" + "=" * 70)
    print("评估完成！")
    print("=" * 70)


if __name__ == '__main__':
    main()
