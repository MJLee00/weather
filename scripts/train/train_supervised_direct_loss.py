#!/usr/bin/env python
# train_supervised_direct_loss.py
"""
监督学习版本 - 直接预测Loss + 按变量归一化版本

特点：
- 训练输入：归一化（天气数据按变量归一化，历史MSE使用原始值）
- 训练数据：预测和GT按变量归一化（用于Loss计算）
- 模型预测：16个权重
- 加权集成：训练时使用归一化数据，评估时使用原始数据
- Loss：在归一化尺度计算（各变量权重均衡）
- RMSE评估：在原尺度计算

模型架构：
- 输入：归一化的天气数据 + 原始历史MSE
- 输出：组合权重（16个权重：4变量×4模型）
- Loss：MSE loss（归一化加权预测 vs 归一化真实值）

训练数据：2022年全年
测试数据：2015年全年36天
"""
import os
# Add project root to path
import sys
# Add project root to path (scripts/train -> scripts -> project_root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import gc

from src.networks_multi_var import ActorMultiVar, NUM_VARIABLES, TOTAL_WEIGHTS
from src.config import (
    VARIABLES, BASE_MODELS, NUM_BASE_MODELS, FORECAST_LEAD_TIME_HOURS,
    PREDICT_TIME, DEVICE
)

# =========================================================================
# 配置
# =========================================================================
TRAIN_START_DATE = datetime(2022, 1, 1)
TRAIN_END_DATE = datetime(2022, 12, 31)
TEST_TIMES = [datetime(2015, d, 1) for d in range(1, 13)] + [datetime(2015, d, 10) for d in range(1, 13)] + [datetime(2015, d, 20) for d in range(1, 13)]  # 2015-01-01 to 2015-12-20

BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 60
TRAIN_BATCH_SIZE = 32
VAL_BATCH_SIZE = 18
USE_SUBSET = False  # 如果True，只使用前100个样本进行快速测试
SHUFFLE_DATA = True  # 是否shuffle数据

# 梯度累积配置
TOTAL_BATCH_SIZE = 64  # 一次更新的总batch size
GRADIENT_ACCUMULATION_STEPS = TOTAL_BATCH_SIZE // TRAIN_BATCH_SIZE  # = 2

# 不同的输出目录
OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/supervised_direct_loss"
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
EVAL_DIR = os.path.join(OUTPUT_DIR, "eval_results")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# =========================================================================
# 归一化函数
# =========================================================================
def normalize_by_variable(data, var_axis, eps=1e-8):
    """
    按变量归一化数据
    
    参数:
        data: numpy array，形状可以是 (V, H, W) 或 (T, V, H, W) 或 (num_models, T, V, H, W)
        var_axis: 变量维度的位置
        eps: 防止除零的小数
    
    返回:
        normalized_data: 归一化后的数据
        stats: dict，包含每个变量的mean和std
    """
    stats = {'mean': [], 'std': []}
    normalized_data = np.zeros_like(data, dtype=np.float32)
    
    num_vars = data.shape[var_axis]
    
    for var_idx in range(num_vars):
        # 根据不同的维度提取变量数据
        if var_axis == 0:
            var_data = data[var_idx]
        elif var_axis == 1:
            var_data = data[:, var_idx]
        elif var_axis == 2:
            var_data = data[:, :, var_idx]
        else:
            raise ValueError(f"Unsupported var_axis: {var_axis}")
        
        mean = np.mean(var_data)
        std = np.std(var_data) + eps
        
        stats['mean'].append(mean)
        stats['std'].append(std)
        
        # 归一化
        if var_axis == 0:
            normalized_data[var_idx] = (data[var_idx] - mean) / std
        elif var_axis == 1:
            normalized_data[:, var_idx] = (data[:, var_idx] - mean) / std
        elif var_axis == 2:
            normalized_data[:, :, var_idx] = (data[:, :, var_idx] - mean) / std
    
    return normalized_data, stats


def normalize_by_variable_torch(data, var_axis, eps=1e-8):
    """
    按变量归一化数据 (PyTorch版本)
    
    参数:
        data: torch tensor
        var_axis: 变量维度的位置
        eps: 防止除零的小数
    
    返回:
        normalized_data: 归一化后的数据
    """
    normalized_data = torch.zeros_like(data)
    num_vars = data.shape[var_axis]
    
    for var_idx in range(num_vars):
        if var_axis == 1:
            # (B, V, H, W)
            var_data = data[:, var_idx]
            mean = var_data.mean()
            std = var_data.std() + eps
            normalized_data[:, var_idx] = (data[:, var_idx] - mean) / std
        elif var_axis == 2:
            # (B, T, V, H, W) 或 (B, num_models, T, V, H, W) 需要特殊处理
            var_data = data[:, :, var_idx]
            mean = var_data.mean()
            std = var_data.std() + eps
            normalized_data[:, :, var_idx] = (data[:, :, var_idx] - mean) / std
        elif var_axis == 3:
            # (B, num_models, T, V, H, W)
            var_data = data[:, :, :, var_idx]
            mean = var_data.mean()
            std = var_data.std() + eps
            normalized_data[:, :, :, var_idx] = (data[:, :, :, var_idx] - mean) / std
        else:
            raise ValueError(f"Unsupported var_axis: {var_axis}")
    
    return normalized_data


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


def compute_historical_mses(historical_time):
    """
    计算历史MSE（16个值：4变量×4模型）
    """
    historical_gt = get_ground_truth_silent(historical_time)
    
    mses = np.zeros((NUM_VARIABLES, NUM_BASE_MODELS))
    
    for var_idx in range(NUM_VARIABLES):
        var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]
        
        for model_idx, name in enumerate(BASE_MODELS):
            forecast_full = load_cached_prediction_silent(name, historical_time)
            if forecast_full is None:
                raise RuntimeError(f"Cache not found for {name} at {historical_time}")
            
            if forecast_full.shape[1] > PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            
            var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
            var_gt_aligned = var_gt.copy()
            
            if var_f.shape[1] != var_gt_aligned.shape[1]:
                min_time_steps = min(var_f.shape[1], var_gt_aligned.shape[1])
                var_f = var_f[:, :min_time_steps, :, :, :]
                var_gt_aligned = var_gt_aligned[:, :min_time_steps, :, :, :]
            
            if var_f.shape[3] == 720 and var_gt_aligned.shape[3] == 719:
                var_f = var_f[:, :, :, :-1, :]
            elif var_f.shape[3] != var_gt_aligned.shape[3]:
                min_dim = min(var_f.shape[3], var_gt_aligned.shape[3])
                var_f = var_f[:, :, :, :min_dim, :]
                var_gt_aligned = var_gt_aligned[:, :, :, :min_dim, :]
            
            mse = np.mean((var_f - var_gt_aligned)**2)
            mses[var_idx, model_idx] = mse
    
    return mses


def load_forecasts_and_gt(current_time):
    """加载当前时间点的所有模型预测和GT"""
    gt = get_ground_truth_silent(current_time)
    
    forecasts = {}
    for name in BASE_MODELS:
        forecast = load_cached_prediction_silent(name, current_time)
        if forecast is None:
            raise RuntimeError(f"Cache not found for {name} at {current_time}")
        
        if forecast.shape[1] > PREDICT_TIME:
            forecast = forecast[:, :PREDICT_TIME, :, :, :]
        
        if forecast.shape[3] == 720 and gt.shape[3] == 719:
            forecast = forecast[:, :, :, :-1, :]
        
        forecasts[name] = forecast
    
    return forecasts, gt


# =========================================================================
# 数据集类
# =========================================================================
class WeatherNormalizedDataset(Dataset):
    """天气权重数据集 - 归一化版本"""
    
    def __init__(self, start_date, end_date, mode='train'):
        self.start_date = start_date
        self.end_date = end_date
        self.mode = mode
        
        self.time_points = []
        current = start_date
        TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
        
        while current <= end_date:
            historical_time = current - timedelta(hours=TOTAL_LEAD_HOURS)
            if historical_time >= start_date:
                self.time_points.append(current)
            current += timedelta(days=1)
        
        print(f"📦 [{mode}] Generated {len(self.time_points)} time points")
        self._last_progress_idx = -1
        
        if mode == 'train' and USE_SUBSET:
            self.time_points = self.time_points[:100]
            print(f"  ⚠️ Using subset: {len(self.time_points)} samples")
    
    def __len__(self):
        return len(self.time_points)
    
    def __getitem__(self, idx):
        current_time = self.time_points[idx]
        TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
        historical_time = current_time - timedelta(hours=TOTAL_LEAD_HOURS)
        
        if idx != self._last_progress_idx:
            progress = (idx + 1) / len(self.time_points) * 100
            if idx % max(1, len(self.time_points) // 10) == 0 or idx == len(self.time_points) - 1:
                print(f"  Loading sample {idx+1}/{len(self.time_points)} ({progress:.1f}%) - {current_time}...", end="\r", flush=True)
            self._last_progress_idx = idx
        
        try:
            # 1. 获取当前天气数据（4变量）
            current_weather, _ = load_cached_weather_silent(current_time, VARIABLES)
            if current_weather is None:
                raise RuntimeError(f"Weather cache not found for {current_time}")
            
            if current_weather.ndim == 5:
                current_weather = current_weather[0:1, 0:1, :, :, :]
                current_weather = current_weather.squeeze(0).squeeze(0)
            elif current_weather.ndim == 4:
                current_weather = current_weather[0, :, :, :]
            
            TARGET_LAT = 719
            if current_weather.shape[1] > TARGET_LAT:
                diff = current_weather.shape[1] - TARGET_LAT
                start = diff // 2
                current_weather = current_weather[:, start:start+TARGET_LAT, :]
            
            # ⭐ 对天气数据按变量归一化（用于模型输入）
            weather_normalized, _ = normalize_by_variable(current_weather, var_axis=0)
            
            # 2. 计算历史MSE（16个值）- 使用原始值
            historical_mses = compute_historical_mses(historical_time)
            historical_mses_flat = historical_mses.flatten()
            
            # 3. 加载当前时间的所有模型预测和GT
            forecasts, gt = load_forecasts_and_gt(current_time)
            
            # 将预测堆叠成tensor: (num_models, T, V, H, W)
            forecasts_list = [forecasts[name] for name in BASE_MODELS]
            forecasts_stacked = np.stack(forecasts_list, axis=0)
            forecasts_stacked = forecasts_stacked.squeeze(1)  # (4, T, V, H, W)
            
            # GT: (1, T, V, H, W) -> (T, V, H, W)
            gt = gt.squeeze(0)
            
            # ⭐ 按变量归一化预测和GT（用于训练时的loss计算）
            # 对forecasts归一化：shape (num_models, T, V, H, W)，var_axis=2
            forecasts_normalized = np.zeros_like(forecasts_stacked, dtype=np.float32)
            for var_idx in range(NUM_VARIABLES):
                var_data = forecasts_stacked[:, :, var_idx, :, :]
                mean = np.mean(var_data)
                std = np.std(var_data) + 1e-8
                forecasts_normalized[:, :, var_idx, :, :] = (var_data - mean) / std
            
            # 对GT归一化：shape (T, V, H, W)，var_axis=1
            gt_normalized, _ = normalize_by_variable(gt, var_axis=1)
            
            # 转换为tensor
            weather_normalized_tensor = torch.from_numpy(weather_normalized.astype(np.float32)).float()
            historical_mses_tensor = torch.from_numpy(historical_mses_flat.astype(np.float32)).float()
            forecasts_tensor = torch.from_numpy(forecasts_normalized.astype(np.float32)).float()
            gt_tensor = torch.from_numpy(gt_normalized.astype(np.float32)).float()
            
            return {
                'weather_data': weather_normalized_tensor,  # (4, H, W) - 归一化
                'historical_mses': historical_mses_tensor,  # (16,) - 原始值
                'forecasts': forecasts_tensor,  # (num_models, T, V, H, W) - 归一化
                'ground_truth': gt_tensor  # (T, V, H, W) - 归一化
            }
        except Exception as e:
            print(f"⚠️ Error loading sample {idx} ({current_time}): {e}")
            return {
                'weather_data': torch.zeros(4, 719, 1440).float(),
                'historical_mses': torch.zeros(16).float(),
                'forecasts': torch.zeros(4, PREDICT_TIME, 4, 719, 1440).float(),
                'ground_truth': torch.zeros(PREDICT_TIME, 4, 719, 1440).float()
            }


# =========================================================================
# 训练函数
# =========================================================================
def compute_weighted_ensemble(forecasts, weights):
    """计算加权集成预测"""
    B, num_models, T, V, H, W = forecasts.shape
    ensemble = torch.zeros(B, T, V, H, W, device=forecasts.device, dtype=forecasts.dtype)
    
    for var_idx in range(V):
        for model_idx in range(num_models):
            w = weights[:, var_idx, model_idx].view(B, 1, 1, 1)
            ensemble[:, :, var_idx, :, :] += w * forecasts[:, model_idx, :, var_idx, :, :]
    
    return ensemble


def train_epoch(model, dataloader, optimizer, device):
    """训练一个epoch - 输入归一化，Loss使用归一化数据（支持梯度累积）"""
    import time
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    epoch_start_time = time.time()
    mse_criterion = nn.MSELoss()
    
    # 梯度累积：在开始时清零梯度
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(dataloader):
        batch_start_time = time.time()
        
        if batch_idx == 0:
            print(f"    Loading first batch...", end="", flush=True)
        
        # ⭐ 输入数据归一化（天气按变量归一化，MSE原始值）
        weather_data = batch['weather_data'].to(device)  # (B, 4, H, W) - 归一化
        historical_mses = batch['historical_mses'].to(device)  # (B, 16) - 原始值
        # ⭐ 预测和GT使用归一化值（用于加权融合和计算Loss）
        forecasts = batch['forecasts'].to(device)  # (B, num_models, T, V, H, W) - 归一化
        ground_truth = batch['ground_truth'].to(device)  # (B, T, V, H, W) - 归一化
        
        if batch_idx == 0:
            load_time = time.time() - batch_start_time
            print(f" Done! (took {load_time:.2f}s)")
            print(f"    Forecasts shape: {forecasts.shape}, GT shape: {ground_truth.shape}")
            print(f"    Input: normalized | Ensemble & Loss: normalized scale")
            print(f"    Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS} steps (effective batch size: {TOTAL_BATCH_SIZE})")
            print(f"    Starting training...", end="", flush=True)
        
        # 前向传播：使用归一化输入获取预测的权重
        predicted_weights = model(weather_data, historical_mses)  # (B, 16)
        
        B = predicted_weights.shape[0]
        weights = predicted_weights.view(B, NUM_VARIABLES, NUM_BASE_MODELS)
        
        # ⭐ 使用归一化数据计算加权集成预测
        ensemble_pred = compute_weighted_ensemble(forecasts, weights)  # (B, T, V, H, W)
        
        # ⭐ 使用归一化数据计算Loss，除以累积步数进行平均
        loss = mse_criterion(ensemble_pred, ground_truth) / GRADIENT_ACCUMULATION_STEPS
        
        # 反向传播（累积梯度）
        loss.backward()
        
        # 梯度累积：每 GRADIENT_ACCUMULATION_STEPS 步更新一次参数
        if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        # 记录未缩放的loss用于日志
        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
        num_batches += 1
        
        if (batch_idx + 1) % 10 == 0:
            elapsed = time.time() - epoch_start_time
            avg_time_per_batch = elapsed / (batch_idx + 1)
            remaining_batches = len(dataloader) - (batch_idx + 1)
            eta = avg_time_per_batch * remaining_batches
            # 显示实际的更新次数
            updates = (batch_idx + 1) // GRADIENT_ACCUMULATION_STEPS
            print(f"\n    Batch {batch_idx + 1}/{len(dataloader)}, Updates: {updates}, Loss: {loss.item() * GRADIENT_ACCUMULATION_STEPS:.6f}, ETA: {eta/60:.1f}min", flush=True)
    
    # 处理最后一个不完整的累积周期（如果有剩余的梯度）
    if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS != 0:
        optimizer.step()
        optimizer.zero_grad()
    
    if batch_idx == 0:
        print(" Done!")
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def evaluate(model, test_times, device, return_forecasts=False):
    """
    评估模型
    ⭐ 输入归一化，加权集成和metrics使用原始数据（原尺度）
    """
    model.eval()
    results = {}
    
    all_rmses = []
    all_weights = []
    all_forecasts = {} if return_forecasts else None
    all_gts = [] if return_forecasts else None
    
    for name in BASE_MODELS:
        results[name] = []  # 存储整体 RMSE
        results[f'{name}_var_avg'] = []  # 存储变量平均 RMSE
    results['Ensemble'] = []  # 集成整体 RMSE
    results['Ensemble_var_avg'] = []  # 集成变量平均 RMSE
    results['var_rmses'] = {var: [] for var in VARIABLES}
    results['lead_time_rmses'] = {f'lead_{FORECAST_LEAD_TIME_HOURS * (i+1)}h': [] for i in range(PREDICT_TIME)}
    
    with torch.no_grad():
        for test_time in test_times:
            TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取当前天气数据
            current_weather, _ = load_cached_weather_silent(test_time, VARIABLES)
            if current_weather is None:
                continue
            
            current_weather = current_weather[0:1, 0:1, :, :, :]
            current_weather = current_weather.squeeze(0).squeeze(0)
            if current_weather.shape[1] == 720:
                current_weather = current_weather[:, :-1, :]
            
            # ⭐ 对天气数据按变量归一化（用于模型输入）
            weather_normalized, _ = normalize_by_variable(current_weather, var_axis=0)
            
            # 计算历史MSE - 使用原始值
            historical_mses = compute_historical_mses(historical_time)
            historical_mses_flat = historical_mses.flatten()
            
            # ⭐ 使用归一化天气数据和原始MSE进行预测
            weather_tensor = torch.from_numpy(weather_normalized.astype(np.float32)).float().unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(historical_mses_flat.astype(np.float32)).float().unsqueeze(0).to(device)
            
            predicted_weights = model(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]
            predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            
            # 归一化权重
            for var_idx in range(NUM_VARIABLES):
                predicted_weights[var_idx] = predicted_weights[var_idx] / (predicted_weights[var_idx].sum() + 1e-8)
            
            # ⭐ 加权集成使用原始数据（不归一化）
            current_gt = get_ground_truth_silent(test_time)
            ensemble_forecast = None
            model_forecasts = {}
            
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                forecast_aligned = forecast_full.copy()
                gt_aligned = current_gt.copy()
                
                if forecast_aligned.shape[1] != gt_aligned.shape[1]:
                    min_time_steps = min(forecast_aligned.shape[1], gt_aligned.shape[1])
                    forecast_aligned = forecast_aligned[:, :min_time_steps, :, :, :]
                    gt_aligned = gt_aligned[:, :min_time_steps, :, :, :]
                
                if forecast_aligned.shape[3] == 720 and gt_aligned.shape[3] == 719:
                    forecast_aligned = forecast_aligned[:, :, :, :-1, :]
                elif forecast_aligned.shape[3] != gt_aligned.shape[3]:
                    min_dim = min(forecast_aligned.shape[3], gt_aligned.shape[3])
                    forecast_aligned = forecast_aligned[:, :, :, :min_dim, :]
                    gt_aligned = gt_aligned[:, :, :, :min_dim, :]
                
                current_gt = gt_aligned
                
                if return_forecasts:
                    model_forecasts[name] = forecast_aligned.copy()
                
                if ensemble_forecast is None:
                    ensemble_forecast = np.zeros_like(gt_aligned)
                
                # ⭐ 使用原始数据（不归一化）进行加权集成
                for var_idx in range(NUM_VARIABLES):
                    var_f = forecast_aligned[:, :, var_idx:var_idx+1, :, :]
                    ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += \
                        predicted_weights[var_idx, model_idx] * var_f
                
                # 计算整体 RMSE
                model_rmse = np.sqrt(np.mean((forecast_aligned - gt_aligned)**2))
                results[name].append(model_rmse)
                
                # 计算变量平均 RMSE（与集成模型一致）
                model_var_rmses = []
                for var_idx in range(NUM_VARIABLES):
                    var_rmse = np.sqrt(np.mean((forecast_aligned[:, :, var_idx:var_idx+1, :, :] - 
                                               gt_aligned[:, :, var_idx:var_idx+1, :, :])**2))
                    model_var_rmses.append(var_rmse)
                results[f'{name}_var_avg'].append(np.mean(model_var_rmses))
            
            if ensemble_forecast.shape != current_gt.shape:
                min_time = min(ensemble_forecast.shape[1], current_gt.shape[1])
                min_dim = min(ensemble_forecast.shape[3], current_gt.shape[3])
                ensemble_forecast = ensemble_forecast[:, :min_time, :, :min_dim, :]
                current_gt = current_gt[:, :min_time, :, :min_dim, :]
            
            if return_forecasts:
                aligned_model_forecasts = {}
                for name, forecast in model_forecasts.items():
                    aligned_forecast = forecast.copy()
                    if aligned_forecast.shape != current_gt.shape:
                        min_time = min(aligned_forecast.shape[1], current_gt.shape[1])
                        min_dim = min(aligned_forecast.shape[3], current_gt.shape[3])
                        aligned_forecast = aligned_forecast[:, :min_time, :, :min_dim, :]
                    aligned_model_forecasts[name] = aligned_forecast
                
                aligned_model_forecasts["Supervised_Normalized_Ensemble"] = ensemble_forecast.copy()
                all_forecasts[test_time] = aligned_model_forecasts
                all_gts.append(current_gt.copy())
            
            # ⭐ RMSE使用原始数据计算
            # 计算整体 RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            
            # 计算变量平均 RMSE
            var_rmses_list = []
            for var_idx in range(NUM_VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                var_rmses_list.append(var_rmse)
            var_avg_rmse = np.mean(var_rmses_list)
            
            # 统一使用整体 RMSE 作为主要指标
            all_rmses.append(overall_rmse)
            results['Ensemble'].append(overall_rmse)  # 整体 RMSE（与其他模型一致）
            results['Ensemble_var_avg'].append(var_avg_rmse)  # 变量平均 RMSE
            all_weights.append(predicted_weights.copy())
            
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results['var_rmses'][var].append(var_rmse)
            
            for t_idx in range(min(ensemble_forecast.shape[1], PREDICT_TIME)):
                lead_hours = FORECAST_LEAD_TIME_HOURS * (t_idx + 1)
                lead_key = f'lead_{lead_hours}h'
                lead_rmse = np.sqrt(np.mean((ensemble_forecast[:, t_idx:t_idx+1, :, :, :] - 
                                            current_gt[:, t_idx:t_idx+1, :, :, :])**2))
                results['lead_time_rmses'][lead_key].append(lead_rmse)
    
    avg_rmse = np.mean(all_rmses) if all_rmses else float('inf')
    
    if return_forecasts:
        return results, avg_rmse, all_weights, all_forecasts, all_gts
    else:
        return results, avg_rmse, all_weights, None, None


def save_evaluation_plot_per_time(all_forecasts, gt, epoch, test_time, output_dir):
    """保存每个测试时间点的评估可视化图表"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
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
        for name, forecast in all_forecasts.items():
            rmses = []
            for t_idx in range(min(len(LEAD_HOURS), forecast.shape[1])):
                rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                rmses.append(rmse)
            
            if "Normalized" in name or "Ensemble" in name:
                ax.plot(LEAD_HOURS[:len(rmses)], rmses, label=name, marker='s', linewidth=3, color='black', zorder=10)
            else:
                ax.plot(LEAD_HOURS[:len(rmses)], rmses, label=name, marker='o', alpha=0.7, linestyle='--')
        
        ax.set_title(f"Variable: {var} (RMSE Comparison)", fontsize=14)
        ax.set_xlabel("Lead Time (Hours)")
        ax.set_ylabel("RMSE")
        ax.set_xticks(LEAD_HOURS[:len(rmses)])
        if len(rmses) > 0:
            ax.set_xlim(min(LEAD_HOURS[:len(rmses)]) - 2, max(LEAD_HOURS[:len(rmses)]) + 2)
        ax.legend()
        ax.grid(True, which='both', linestyle=':', alpha=0.5)
    
    for i in range(num_vars, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    time_str = test_time.strftime('%Y%m%d%H')
    save_path = os.path.join(output_dir, f"ep{epoch}_{time_str}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"      📊 Plot saved: {save_path}")


def save_evaluation_csv_per_time(all_forecasts, gt, epoch, test_time, output_dir):
    """保存每个测试时间点的评估结果到CSV"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
    time_str = test_time.strftime('%Y%m%d%H')
    csv_path = os.path.join(output_dir, f"ep{epoch}_{time_str}.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model_Name", "Lead_Hour", "Variable", "RMSE"])
        
        for name, forecast in all_forecasts.items():
            for t_idx, lead in enumerate(LEAD_HOURS):
                if t_idx >= forecast.shape[1]:
                    break
                for v_idx, var in enumerate(VARIABLES):
                    rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                    writer.writerow([name, lead, var, f"{rmse:.6f}"])
    print(f"      📄 CSV saved: {csv_path}")


def save_evaluation_summary_plot(results, epoch, save_path):
    """保存评估结果汇总可视化"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Evaluation Results Summary (Normalized Training, Raw Scale Eval) - Epoch {epoch}', fontsize=16, fontweight='bold')
    
    ax1 = axes[0, 0]
    data_to_plot = [results[name] for name in BASE_MODELS] + [results['Ensemble']]
    labels = list(BASE_MODELS) + ['Ensemble']
    bp = ax1.boxplot(data_to_plot, labels=labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    bp['boxes'][-1].set_facecolor('lightgreen')
    ax1.set_ylabel('RMSE', fontsize=12)
    ax1.set_title('RMSE Comparison', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    avg_rmses = [np.mean(results[name]) for name in BASE_MODELS] + [np.mean(results['Ensemble'])]
    colors = ['skyblue'] * len(BASE_MODELS) + ['lightgreen']
    ax2.bar(labels, avg_rmses, color=colors)
    ax2.set_ylabel('Average RMSE', fontsize=12)
    ax2.set_title('Average RMSE by Model', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='y')
    
    ax3 = axes[1, 0]
    for name in BASE_MODELS:
        ax3.plot(results[name], label=name, alpha=0.7, marker='o', markersize=4)
    ax3.plot(results['Ensemble'], label='Ensemble', linewidth=2, marker='s', markersize=6, color='green')
    ax3.set_xlabel('Test Time Index', fontsize=12)
    ax3.set_ylabel('RMSE', fontsize=12)
    ax3.set_title('RMSE Over Test Times', fontsize=14)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    var_labels = list(VARIABLES)
    var_avg_rmses = [np.mean(results['var_rmses'][var]) for var in VARIABLES]
    ax4.bar(var_labels, var_avg_rmses, color='coral')
    ax4.set_ylabel('Average RMSE', fontsize=12)
    ax4.set_title('Average RMSE by Variable', fontsize=14)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print("="*60)
    print("🚀 Supervised Learning - Direct Loss + Normalized Training")
    print("="*60)
    print(f"📌 特点：")
    print(f"   - 训练输入：归一化（天气数据按变量归一化，历史MSE原始值）")
    print(f"   - 训练数据：预测和GT按变量归一化（Loss计算）")
    print(f"   - 模型输出：16个权重（4变量×4模型）")
    print(f"   - Loss：在归一化尺度计算（各变量权重均衡）")
    print(f"   - 评估：使用原始数据计算RMSE")
    print("="*60)
    print(f"Training period: {TRAIN_START_DATE.date()} to {TRAIN_END_DATE.date()}")
    print(f"Test period: {TEST_TIMES[0].date()} to {TEST_TIMES[-1].date()}")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {TRAIN_BATCH_SIZE} x {GRADIENT_ACCUMULATION_STEPS} = {TOTAL_BATCH_SIZE} (effective)")
    print(f"Gradient accumulation steps: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Number of epochs: {NUM_EPOCHS}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*60)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    print("\n📦 Creating datasets...")
    print("  ℹ️ Note: 输入数据归一化，预测/GT也归一化用于训练Loss计算...")
    train_dataset = WeatherNormalizedDataset(TRAIN_START_DATE, TRAIN_END_DATE, mode='train')
    
    print(f"\n  Testing data loading...")
    import time
    start_time = time.time()
    try:
        print(f"    Loading sample 0...", end="", flush=True)
        sample = train_dataset[0]
        load_time = time.time() - start_time
        print(f" Done! (took {load_time:.2f}s)")
        print(f"  ✅ Sample loaded successfully!")
        print(f"     Shapes:")
        print(f"       weather={sample['weather_data'].shape} (normalized)")
        print(f"       mses={sample['historical_mses'].shape} (raw)")
        print(f"       forecasts={sample['forecasts'].shape} (normalized)")
        print(f"       ground_truth={sample['ground_truth'].shape} (normalized)")
        
        # 打印归一化后数据的统计信息（应该接近0均值1标准差）
        print(f"     Weather data stats (normalized):")
        for v in range(4):
            print(f"       Var {v}: mean={sample['weather_data'][v].mean():.4f}, std={sample['weather_data'][v].std():.4f}")
        
        print(f"     Estimated time for full dataset: {load_time * len(train_dataset) / 60:.1f} minutes")
    except Exception as e:
        print(f"  ❌ Error loading sample: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n  Creating DataLoader...")
    train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=SHUFFLE_DATA, num_workers=0, pin_memory=False)
    print(f"  ✅ DataLoader created")
    
    print(f"\n✅ Train dataset: {len(train_dataset)} samples")
    print(f"   Number of batches per epoch: {len(train_loader)}")
    
    print("\n🏗️ Creating model...")
    model = ActorMultiVar().to(device)
    print(f"✅ Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_losses = []
    eval_rmses = []
    best_rmse = float('inf')
    best_epoch = 0
    
    print("\n" + "="*60)
    print("🎯 Starting training...")
    print("="*60)
    
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        print(f"  Training...", end="", flush=True)
        
        train_loss = train_epoch(model, train_loader, optimizer, device)
        train_losses.append(train_loss)
        
        print(f"\n  Train Loss: {train_loss:.6f}")
        
        if epoch % 1 == 0:
            print(f"  Evaluating...")
            results, avg_rmse, weights, all_forecasts, all_gts = evaluate(model, TEST_TIMES, device, return_forecasts=True)
            eval_rmses.append(avg_rmse)
            
            avg_overall_rmse = avg_rmse  # 现在使用整体 RMSE 作为主要指标
            avg_var_rmse = np.mean(results.get('Ensemble_var_avg', [0.0])) if results.get('Ensemble_var_avg') else 0.0
            
            print(f"  Average Overall RMSE: {avg_overall_rmse:.6f} (整体，所有模型统一使用)")
            print(f"  Average Var RMSE: {avg_var_rmse:.6f} (变量平均)")
            print(f"  Model RMSEs (Overall / Var Avg):")
            for name in BASE_MODELS:
                overall = np.mean(results[name])
                var_avg = np.mean(results[f'{name}_var_avg'])
                print(f"    {name}: {overall:.6f} / {var_avg:.6f}")
            print(f"    Ensemble: {avg_overall_rmse:.6f} / {avg_var_rmse:.6f}")
            print(f"  Variable RMSEs:")
            for var in VARIABLES:
                print(f"    {var}: {np.mean(results['var_rmses'][var]):.6f}")
            
            if all_forecasts is not None and all_gts is not None:
                print(f"  Saving detailed evaluation results...")
                for idx, test_time in enumerate(TEST_TIMES):
                    if test_time in all_forecasts and idx < len(all_gts):
                        try:
                            save_evaluation_plot_per_time(
                                all_forecasts[test_time], 
                                all_gts[idx], 
                                epoch, 
                                test_time, 
                                EVAL_DIR
                            )
                            save_evaluation_csv_per_time(
                                all_forecasts[test_time], 
                                all_gts[idx], 
                                epoch, 
                                test_time, 
                                EVAL_DIR
                            )
                        except Exception as e:
                            print(f"      ⚠️ Failed to save plot/csv for {test_time}: {e}")
                        finally:
                            if test_time in all_forecasts:
                                del all_forecasts[test_time]
                            gc.collect()
            
            save_evaluation_summary_plot(results, epoch, os.path.join(PLOTS_DIR, f"eval_summary_epoch_{epoch}.png"))
            
            metrics_csv_path = os.path.join(EVAL_DIR, f"metrics_epoch_{epoch}.csv")
            with open(metrics_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Test_Time_Index', 'Model_Name', 'RMSE', 'Variable', 'Var_RMSE', 'Lead_Time', 'Lead_RMSE'])
                
                for time_idx, test_time in enumerate(TEST_TIMES):
                    for name in BASE_MODELS:
                        if time_idx < len(results[name]):
                            writer.writerow([time_idx, name, f"{results[name][time_idx]:.6f}", '', '', '', ''])
                    
                    if time_idx < len(results['Ensemble']):
                        writer.writerow([time_idx, 'Ensemble', f"{results['Ensemble'][time_idx]:.6f}", '', '', '', ''])
                    
                    for var in VARIABLES:
                        if time_idx < len(results['var_rmses'][var]):
                            writer.writerow([time_idx, '', '', var, f"{results['var_rmses'][var][time_idx]:.6f}", '', ''])
                    
                    for lead_key, lead_rmses in results['lead_time_rmses'].items():
                        if time_idx < len(lead_rmses):
                            lead_hours = lead_key.replace('lead_', '').replace('h', '')
                            writer.writerow([time_idx, '', '', '', '', lead_hours, f"{lead_rmses[time_idx]:.6f}"])
            
            print(f"  📊 Detailed metrics saved to: {metrics_csv_path}")
            
            if all_forecasts is not None:
                del all_forecasts
            if all_gts is not None:
                del all_gts
            gc.collect()
            
            if avg_rmse < best_rmse and avg_rmse != float('inf'):
                best_rmse = avg_rmse
                best_epoch = epoch
                best_model_path = os.path.join(MODELS_DIR, "best_model.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_rmse': best_rmse,
                    'train_loss': train_loss,
                }, best_model_path)
                print(f"  🏆 New best model! Epoch: {best_epoch}, RMSE: {best_rmse:.6f}")
                print(f"     Saved to: {best_model_path}")
                
                # 保存最佳 RMSE 数据记录
                best_rmse_csv_path = os.path.join(EVAL_DIR, "best_rmse_record.csv")
                with open(best_rmse_csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Model', 'Overall_RMSE', 'Var_Avg_RMSE'])
                    for name in BASE_MODELS:
                        overall = np.mean(results[name])
                        var_avg = np.mean(results[f'{name}_var_avg'])
                        writer.writerow([name, f"{overall:.6f}", f"{var_avg:.6f}"])
                    writer.writerow(['Ensemble', f"{avg_overall_rmse:.6f}", f"{avg_var_rmse:.6f}"])
                    writer.writerow([])
                    writer.writerow(['Best_Epoch', epoch, ''])
                    writer.writerow(['Best_Overall_RMSE', f"{best_rmse:.6f}", ''])
                    writer.writerow(['Train_Loss', f"{train_loss:.6f}", ''])
                    writer.writerow([])
                    writer.writerow(['Variable', 'RMSE', ''])
                    for var in VARIABLES:
                        var_rmse = np.mean(results['var_rmses'][var])
                        writer.writerow([var, f"{var_rmse:.6f}", ''])
                print(f"     📊 Best RMSE record saved: {best_rmse_csv_path}")
        
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(MODELS_DIR, f"checkpoint_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_rmse': best_rmse,
                'train_loss': train_loss,
            }, checkpoint_path)
            print(f"  💾 Checkpoint saved: {checkpoint_path}")
    
    # 保存最后一个 epoch 的模型
    last_model_path = os.path.join(MODELS_DIR, "last_model.pth")
    torch.save({
        'epoch': NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_rmse': best_rmse,
        'train_loss': train_losses[-1] if train_losses else 0.0,
    }, last_model_path)
    print(f"\n💾 Last epoch model saved: {last_model_path}")
    
    print("\n" + "="*60)
    print("💾 Saving training history...")
    print("="*60)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Train Loss (Normalized MSE)', fontsize=12)
    plt.title('Training Loss (归一化尺度)', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(eval_rmses, 'r-', linewidth=2, marker='o', markersize=4)
    if best_epoch > 0:
        plt.axvline(x=best_epoch-1, color='g', linestyle='--', linewidth=2, label=f'Best: Epoch {best_epoch}')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Average RMSE', fontsize=12)
    plt.title('Evaluation RMSE', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "training_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    with open(os.path.join(PLOTS_DIR, "training_history.csv"), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train_Loss', 'Eval_RMSE'])
        for i, (loss, rmse) in enumerate(zip(train_losses, eval_rmses)):
            writer.writerow([i+1, f"{loss:.6f}", f"{rmse:.6f}"])
    
    print(f"✅ Training complete!")
    print(f"🏆 Best model: Epoch {best_epoch}, RMSE: {best_rmse:.6f}")
    print(f"   Best model path: {os.path.join(MODELS_DIR, 'best_model.pth')}")
    print(f"   Last model path: {last_model_path}")
    print(f"📊 Results saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()

