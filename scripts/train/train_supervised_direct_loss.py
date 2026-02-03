#!/usr/bin/env python
# train_supervised_direct_loss.py
"""
监督学习版本 - 直接预测Loss版本

与 train_supervised_multi_var.py 的区别：
- 原版本：Loss = MSE(predicted_weights, optimal_weights)
- 本版本：Loss = MSE(weighted_ensemble_prediction, ground_truth)

模型架构：
- 输入：四变量当前天气数据 + 四变量历史MSE（16个值：4变量×4模型）
- 输出：组合权重（16个权重：4变量×4模型）
- Loss：MSE loss（加权预测 vs 真实值）

训练数据：2022年全年
测试数据：2015年1月1日-10日
每个epoch评估并可视化
"""
import os
import sys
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
# DataParallel 配置 - GPU 0 和 1 并行
# =========================================================================
GPU_IDS = [1]  # 使用的GPU列表
USE_DATA_PARALLEL = False # 是否使用DataParallel

# =========================================================================
# 配置
# =========================================================================
TRAIN_START_DATE = datetime(2022, 1, 3)
TRAIN_END_DATE = datetime(2022, 12, 31)
TEST_TIMES = [datetime(2015, d, 1) for d in range(1, 13)] + [datetime(2015, d, 10) for d in range(1, 13)] + [datetime(2015, d, 20) for d in range(1, 13)]  # 2015-01-01 to 2015-12-20
  
BATCH_SIZE = 16  # 减小batch size，因为每个样本的forecasts非常大
LEARNING_RATE = 1e-4
NUM_EPOCHS = 90
TRAIN_BATCH_SIZE = 16  # DataParallel会将batch分到2个GPU，每个GPU处理4个样本
ACCUMULATION_STEPS = 4  # 梯度累积步数，有效batch size = 8 * 8 = 64
VAL_BATCH_SIZE = 10
USE_SUBSET = False  # 如果True，只使用前100个样本进行快速测试
SHUFFLE_DATA = True  # 是否shuffle数据

# 与原版本不同的输出目录
OUTPUT_DIR = "./output_supervised_direct_loss"
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
EVAL_DIR = os.path.join(OUTPUT_DIR, "eval_results")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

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
    
    参数:
        historical_time: 历史预测的起始时间
    
    返回:
        mses: (NUM_VARIABLES, NUM_BASE_MODELS) - MSE矩阵
    """
    historical_gt = get_ground_truth_silent(historical_time)
    
    mses = np.zeros((NUM_VARIABLES, NUM_BASE_MODELS))
    
    for var_idx in range(NUM_VARIABLES):
        var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]
        
        for model_idx, name in enumerate(BASE_MODELS):
            forecast_full = load_cached_prediction_silent(name, historical_time)
            if forecast_full is None:
                raise RuntimeError(f"Cache not found for {name} at {historical_time}")
            
            # 确保时间步数匹配
            if forecast_full.shape[1] > PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            
            var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
            var_gt_aligned = var_gt.copy()
            
            # 时间步维度对齐
            if var_f.shape[1] != var_gt_aligned.shape[1]:
                min_time_steps = min(var_f.shape[1], var_gt_aligned.shape[1])
                var_f = var_f[:, :min_time_steps, :, :, :]
                var_gt_aligned = var_gt_aligned[:, :min_time_steps, :, :, :]
            
            # 空间维度对齐
            if var_f.shape[3] == 720 and var_gt_aligned.shape[3] == 719:
                var_f = var_f[:, :, :, :-1, :]
            elif var_f.shape[3] != var_gt_aligned.shape[3]:
                min_dim = min(var_f.shape[3], var_gt_aligned.shape[3])
                var_f = var_f[:, :, :, :min_dim, :]
                var_gt_aligned = var_gt_aligned[:, :, :, :min_dim, :]
            
            mse = np.mean((var_f - var_gt_aligned)**2)
            mses[var_idx, model_idx] = mse
    
    # 对MSE进行对数变换以压缩范围，避免数值溢出
    # log(mse + 1) 将 [0, 10^9] 压缩到 [0, ~20]
    mses = np.log1p(mses)
    
    return mses


def load_forecasts_and_gt(current_time):
    """
    加载当前时间点的所有模型预测和GT
    
    返回:
        forecasts: dict {model_name: forecast_array} - 预测数据
        gt: ground truth - 真实值
    """
    gt = get_ground_truth_silent(current_time)
    
    forecasts = {}
    for name in BASE_MODELS:
        forecast = load_cached_prediction_silent(name, current_time)
        if forecast is None:
            raise RuntimeError(f"Cache not found for {name} at {current_time}")
        
        # 确保时间步数匹配
        if forecast.shape[1] > PREDICT_TIME:
            forecast = forecast[:, :PREDICT_TIME, :, :, :]
        
        # 空间维度对齐
        if forecast.shape[3] == 720 and gt.shape[3] == 719:
            forecast = forecast[:, :, :, :-1, :]
        
        forecasts[name] = forecast
    
    return forecasts, gt


# =========================================================================
# 数据集类
# =========================================================================
class WeatherDirectLossDataset(Dataset):
    """天气权重数据集 - 直接Loss版本"""
    
    def __init__(self, start_date, end_date, mode='train'):
        self.start_date = start_date
        self.end_date = end_date
        self.mode = mode
        
        # 生成所有时间点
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
            print(f"  ⚠️ Using subset: {len(self.time_points)} samples (for quick testing)")
    
    def __len__(self):
        return len(self.time_points)
    
    def __getitem__(self, idx):
        current_time = self.time_points[idx]
        TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
        historical_time = current_time - timedelta(hours=TOTAL_LEAD_HOURS)
        
        # 显示进度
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
            
            # 2. 计算历史MSE（16个值）
            historical_mses = compute_historical_mses(historical_time)
            historical_mses_flat = historical_mses.flatten()
            
            # 3. 加载当前时间的所有模型预测和GT（用于计算直接Loss）
            forecasts, gt = load_forecasts_and_gt(current_time)
            
            # 将预测堆叠成tensor: (num_models, T, V, H, W)
            forecasts_list = [forecasts[name] for name in BASE_MODELS]
            forecasts_stacked = np.stack(forecasts_list, axis=0)  # (4, 1, T, V, H, W)
            forecasts_stacked = forecasts_stacked.squeeze(1)  # (4, T, V, H, W)
            
            # GT: (1, T, V, H, W) -> (T, V, H, W)
            gt = gt.squeeze(0)
            
            # 转换为tensor
            current_weather_tensor = torch.from_numpy(current_weather).float()
            historical_mses_tensor = torch.from_numpy(historical_mses_flat).float()
            forecasts_tensor = torch.from_numpy(forecasts_stacked).float()
            gt_tensor = torch.from_numpy(gt).float()
            
            return {
                'weather_data': current_weather_tensor,  # (4, H, W)
                'historical_mses': historical_mses_tensor,  # (16,)
                'forecasts': forecasts_tensor,  # (num_models, T, V, H, W)
                'ground_truth': gt_tensor  # (T, V, H, W)
            }
        except Exception as e:
            print(f"⚠️ Error loading sample {idx} ({current_time}): {e}")
            # 返回零值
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
    """
    计算加权集成预测
    
    参数:
        forecasts: (B, num_models, T, V, H, W) - 各模型预测
        weights: (B, num_vars, num_models) - 每个变量的模型权重
    
    返回:
        ensemble: (B, T, V, H, W) - 加权集成预测
    """
    B, num_models, T, V, H, W = forecasts.shape
    
    # 初始化结果
    ensemble = torch.zeros(B, T, V, H, W, device=forecasts.device, dtype=forecasts.dtype)
    
    # 按变量加权组合
    for var_idx in range(V):
        for model_idx in range(num_models):
            # weights[:, var_idx, model_idx] shape: (B,)
            # forecasts[:, model_idx, :, var_idx, :, :] shape: (B, T, H, W)
            w = weights[:, var_idx, model_idx].view(B, 1, 1, 1)  # (B, 1, 1, 1)
            ensemble[:, :, var_idx, :, :] += w * forecasts[:, model_idx, :, var_idx, :, :]
    
    return ensemble


class ActorMultiVarWrapper(nn.Module):
    """
    包装模型 - 用于 DataParallel 并行
    将所有计算（权重预测 + 集成计算 + Loss）都放在 forward 中
    这样 DataParallel 才能正确地将计算分发到多个 GPU
    """
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.mse_criterion = nn.MSELoss(reduction='none')
    
    def forward(self, weather_data, historical_mses, forecasts, ground_truth):
        """
        参数:
            weather_data: (B, 4, H, W)
            historical_mses: (B, 16)
            forecasts: (B, num_models, T, V, H, W)
            ground_truth: (B, T, V, H, W)
        返回:
            loss: 标量 MSE loss
            predicted_weights: (B, 16) 用于监控
        """
        # 1. 预测权重
        predicted_weights = self.base_model(weather_data, historical_mses)  # (B, 16)
        
        # 2. 将权重reshape为 (B, num_vars, num_models)
        B = predicted_weights.shape[0]
        weights = predicted_weights.view(B, NUM_VARIABLES, NUM_BASE_MODELS)
        
        # 3. 计算加权集成预测 (向量化版本，避免循环和in-place操作)
        B, num_models, T, V, H, W = forecasts.shape
        
        # 检查输入数据是否有 NaN/Inf（只在第一个batch检查）
        if not hasattr(self, '_checked_inputs'):
            self._checked_inputs = True
            print(f"    weather_data range: [{weather_data.min().item():.4f}, {weather_data.max().item():.4f}]")
            print(f"    historical_mses range: [{historical_mses.min().item():.4f}, {historical_mses.max().item():.4f}]")
            print(f"    forecasts range: [{forecasts.min().item():.4f}, {forecasts.max().item():.4f}]")
            print(f"    ground_truth range: [{ground_truth.min().item():.4f}, {ground_truth.max().item():.4f}]")
            if torch.isnan(historical_mses).any():
                print(f"WARNING: historical_mses contains NaN!")
            if torch.isnan(predicted_weights).any():
                print(f"WARNING: predicted_weights contains NaN!")
            print(f"    weights range: [{weights.min().item():.4f}, {weights.max().item():.4f}]")
        
        # forecasts: (B, num_models, T, V, H, W) -> (B, V, num_models, T, H, W)
        forecasts_reordered = forecasts.permute(0, 3, 1, 2, 4, 5)
        
        # weights: (B, V, num_models) -> (B, V, num_models, 1, 1, 1)
        weights_expanded = weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # 加权求和: (B, V, num_models, T, H, W) * (B, V, num_models, 1, 1, 1) -> sum over num_models
        weighted = forecasts_reordered * weights_expanded
        ensemble_reordered = weighted.sum(dim=2)  # (B, V, T, H, W)
        
        # 重新排列为 (B, T, V, H, W)
        ensemble = ensemble_reordered.permute(0, 2, 1, 3, 4)
        
        # 4. 计算 MSE Loss
        loss = self.mse_criterion(ensemble, ground_truth).mean()
        
        # 检查loss是否为NaN
        if torch.isnan(loss) and not hasattr(self, '_nan_warned'):
            self._nan_warned = True
            print(f"WARNING: Loss is NaN!")
            print(f"    ensemble range: [{ensemble.min().item():.4f}, {ensemble.max().item():.4f}]")
        
        return loss, predicted_weights


def train_epoch(model, dataloader, optimizer, device):
    """训练一个epoch - 使用直接预测Loss (DataParallel版本) + 梯度累积"""
    import time
    model.train()
    total_loss = 0.0
    num_batches = 0
    num_updates = 0  # 实际优化器更新次数
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    epoch_start_time = time.time()
    
    # 梯度累积：在开始时清零梯度
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(dataloader):
        batch_start_time = time.time()
        
        if batch_idx == 0:
            print(f"    Loading first batch...", end="", flush=True)
            print(f"    梯度累积: {ACCUMULATION_STEPS} 步, 有效batch size = {TRAIN_BATCH_SIZE} x {ACCUMULATION_STEPS} = {TRAIN_BATCH_SIZE * ACCUMULATION_STEPS}")
        
        # 数据移到主GPU，DataParallel会自动scatter到各GPU
        # 使用 non_blocking=True 异步传输
        weather_data = batch['weather_data'].to(device, non_blocking=True)  # (B, 4, H, W)
        historical_mses = batch['historical_mses'].to(device, non_blocking=True)  # (B, 16)
        forecasts = batch['forecasts'].to(device, non_blocking=True)  # (B, num_models, T, V, H, W)
        ground_truth = batch['ground_truth'].to(device, non_blocking=True)  # (B, T, V, H, W)
        torch.cuda.synchronize()  # 确保数据传输完成
        
        if batch_idx == 0:
            load_time = time.time() - batch_start_time
            print(f" Done! (took {load_time:.2f}s)")
            print(f"    Forecasts shape: {forecasts.shape}, GT shape: {ground_truth.shape}")
            print(f"    Data device: {forecasts.device}")
            # 打印各GPU的内存使用
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    mem_allocated = torch.cuda.memory_allocated(i) / 1024**3
                    mem_reserved = torch.cuda.memory_reserved(i) / 1024**3
                    print(f"    GPU {i} memory: {mem_allocated:.2f}GB allocated, {mem_reserved:.2f}GB reserved")
            print(f"    Starting training...", end="", flush=True)
        
        # 前向传播：包装模型会计算权重、集成预测和Loss
        # DataParallel 会自动将数据和计算分发到多个GPU
        if batch_idx == 0:
            print(f"    Model type before forward: {type(model)}")
            if isinstance(model, nn.DataParallel):
                print(f"    DataParallel device_ids: {model.device_ids}")
        
        loss, predicted_weights = model(weather_data, historical_mses, forecasts, ground_truth)
        
        # DataParallel 返回的 loss 是各 GPU loss 的平均
        if loss.dim() > 0:
            loss = loss.mean()
        
        # 梯度累积：loss 除以累积步数，使梯度平均化
        loss_scaled = loss / ACCUMULATION_STEPS
        
        # 反向传播（梯度会累积，不清零）
        loss_scaled.backward()
        
        # 记录原始 loss（未缩放）
        total_loss += loss.item()
        num_batches += 1
        
        # 释放不需要的变量（保留梯度）
        del weather_data, historical_mses, forecasts, ground_truth, loss, loss_scaled, predicted_weights
        
        # 第一个batch后打印GPU内存使用
        if batch_idx == 0:
            print(f" Forward done!")
            if torch.cuda.is_available():
                print(f"    After forward pass GPU memory:")
                for i in range(torch.cuda.device_count()):
                    mem_allocated = torch.cuda.memory_allocated(i) / 1024**3
                    mem_reserved = torch.cuda.memory_reserved(i) / 1024**3
                    print(f"    GPU {i} memory: {mem_allocated:.2f}GB allocated, {mem_reserved:.2f}GB reserved")
        
        # 梯度累积完成，更新参数
        if (batch_idx + 1) % ACCUMULATION_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()
            num_updates += 1
            
            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 打印进度
            elapsed = time.time() - epoch_start_time
            avg_time_per_update = elapsed / num_updates if num_updates > 0 else elapsed
            total_updates = len(dataloader) // ACCUMULATION_STEPS
            remaining_updates = total_updates - num_updates
            eta = avg_time_per_update * remaining_updates
            avg_loss = total_loss / num_batches
            print(f"\n    Update {num_updates}/{total_updates}, Batch {batch_idx + 1}/{len(dataloader)}, "
                  f"Avg Loss: {avg_loss:.6f}, ETA: {eta/60:.1f}min", flush=True)
    
    # 处理最后不完整的累积周期
    remaining_steps = num_batches % ACCUMULATION_STEPS
    if remaining_steps > 0:
        optimizer.step()
        optimizer.zero_grad()
        num_updates += 1
        print(f"\n    Final update (with {remaining_steps}/{ACCUMULATION_STEPS} accumulated steps)")
    
    print(f"    Epoch complete! Total batches: {num_batches}, Total updates: {num_updates}")
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def evaluate(model, test_times, device, return_forecasts=False):
    """
    评估模型
    """
    model.eval()
    
    # 获取基础模型用于推理（处理 DataParallel 和 Wrapper 的情况）
    eval_model = model
    if hasattr(model, 'module'):  # DataParallel
        eval_model = model.module
    if hasattr(eval_model, 'base_model'):  # ActorMultiVarWrapper
        eval_model = eval_model.base_model
    
    results = {}
    
    all_rmses = []
    all_weights = []
    all_forecasts = {} if return_forecasts else None
    all_gts = [] if return_forecasts else None
    
    for name in BASE_MODELS:
        results[name] = []
    results['Ensemble'] = []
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
            
            # 计算历史MSE
            historical_mses = compute_historical_mses(historical_time)
            historical_mses_flat = historical_mses.flatten()
            
            # 预测权重（使用提取的基础模型）
            weather_tensor = torch.from_numpy(current_weather).float().unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(historical_mses_flat).float().unsqueeze(0).to(device)
            
            predicted_weights = eval_model(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]
            predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            
            # 归一化
            for var_idx in range(NUM_VARIABLES):
                predicted_weights[var_idx] = predicted_weights[var_idx] / (predicted_weights[var_idx].sum() + 1e-8)
            
            # 计算集成预测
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
                
                for var_idx in range(NUM_VARIABLES):
                    var_f = forecast_aligned[:, :, var_idx:var_idx+1, :, :]
                    ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += \
                        predicted_weights[var_idx, model_idx] * var_f
                
                model_rmse = np.sqrt(np.mean((forecast_aligned - gt_aligned)**2))
                results[name].append(model_rmse)
            
            # 确保维度匹配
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
                
                aligned_model_forecasts["Supervised_DirectLoss_Ensemble"] = ensemble_forecast.copy()
                all_forecasts[test_time] = aligned_model_forecasts
                all_gts.append(current_gt.copy())
            
            # 计算RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            
            var_rmses_list = []
            for var_idx in range(NUM_VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                var_rmses_list.append(var_rmse)
            var_avg_rmse = np.mean(var_rmses_list)
            
            all_rmses.append(var_avg_rmse)
            results['Ensemble'].append(var_avg_rmse)
            results['Ensemble_Overall'] = results.get('Ensemble_Overall', [])
            results['Ensemble_Overall'].append(overall_rmse)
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
    
    avg_rmse = np.mean(all_rmses) if all_rmses else 0.0
    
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
            
            if "DirectLoss" in name or "Ensemble" in name:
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
    fig.suptitle(f'Evaluation Results Summary (Direct Loss) - Epoch {epoch}', fontsize=16, fontweight='bold')
    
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
    print("🚀 Supervised Learning - Direct Prediction Loss Training")
    print("="*60)
    print(f"📌 Loss: MSE(weighted_ensemble_prediction, ground_truth)")
    print(f"   (Not MSE(predicted_weights, optimal_weights))")
    print("="*60)
    print(f"Training period: {TRAIN_START_DATE.date()} to {TRAIN_END_DATE.date()}")
    print(f"Test period: {TEST_TIMES[0].date()} to {TEST_TIMES[-1].date()}")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Number of epochs: {NUM_EPOCHS}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*60)
    
    # 设置设备 - DataParallel 需要指定主GPU
    print(f"\n🖥️ GPU Information:")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    
    if USE_DATA_PARALLEL and torch.cuda.is_available() and torch.cuda.device_count() >= len(GPU_IDS):
        device = torch.device(f"cuda:{GPU_IDS[0]}")
        torch.cuda.set_device(GPU_IDS[0])  # 设置默认GPU
        print(f"📌 Using DataParallel on GPUs: {GPU_IDS}")
    else:
        device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        print(f"⚠️ DataParallel not enabled. Using device: {device}")
    
    # 创建数据集
    print("\n📦 Creating datasets...")
    print("  ⚠️ Note: This version loads full predictions for each sample (more memory intensive)...")
    train_dataset = WeatherDirectLossDataset(TRAIN_START_DATE, TRAIN_END_DATE, mode='train')
    
    print(f"\n  Testing data loading (this may take a moment)...")
    import time
    start_time = time.time()
    try:
        print(f"    Loading sample 0...", end="", flush=True)
        sample = train_dataset[0]
        load_time = time.time() - start_time
        print(f" Done! (took {load_time:.2f}s)")
        print(f"  ✅ Sample loaded successfully!")
        print(f"     Shapes:")
        print(f"       weather={sample['weather_data'].shape}")
        print(f"       mses={sample['historical_mses'].shape}")
        print(f"       forecasts={sample['forecasts'].shape}")
        print(f"       ground_truth={sample['ground_truth'].shape}")
        print(f"     Estimated time for full dataset: {load_time * len(train_dataset) / 60:.1f} minutes")
    except Exception as e:
        print(f"  ❌ Error loading sample: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n  Creating DataLoader...")
    # DataParallel 推荐设置 pin_memory=True 和 num_workers>0
    use_pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, 
        batch_size=TRAIN_BATCH_SIZE, 
        shuffle=SHUFFLE_DATA, 
        num_workers=4,  # 多进程加载数据
        pin_memory=use_pin_memory,  # 加速GPU数据传输
        drop_last=True  # DataParallel 建议丢弃不完整的batch
    )
    print(f"  ✅ DataLoader created (pin_memory={use_pin_memory}, num_workers=4)")
    
    print(f"\n✅ Train dataset: {len(train_dataset)} samples")
    print(f"   Number of batches per epoch: {len(train_loader)}")
    
    # 创建模型
    print("\n🏗️ Creating model...")
    base_model = ActorMultiVar()
    print(f"✅ Base model created: {sum(p.numel() for p in base_model.parameters()):,} parameters")
    
    # 用包装模型包装基础模型（把所有计算放入forward以支持DataParallel）
    model = ActorMultiVarWrapper(base_model).to(device)
    print(f"✅ Model wrapped with ActorMultiVarWrapper for DataParallel support")
    
    # 使用 DataParallel 包装模型
    if USE_DATA_PARALLEL and torch.cuda.is_available() and torch.cuda.device_count() >= len(GPU_IDS):
        model = nn.DataParallel(model, device_ids=GPU_IDS, output_device=GPU_IDS[0])
        print(f"✅ Model wrapped with DataParallel on GPUs: {GPU_IDS}")
        print(f"   DataParallel device_ids: {model.device_ids}")
        print(f"   DataParallel output_device: {model.output_device}")
        print(f"   Each GPU will process batch_size/{len(GPU_IDS)} = {TRAIN_BATCH_SIZE // len(GPU_IDS)} samples")
        print(f"   Model type: {type(model)}")
        print(f"   Is DataParallel: {isinstance(model, nn.DataParallel)}")
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 训练历史
    train_losses = []
    eval_rmses = []
    best_rmse = float('inf')
    best_epoch = 0
    
    # 训练循环
    print("\n" + "="*60)
    print("🎯 Starting training...")
    print("="*60)
    
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        print(f"  Training...", end="", flush=True)
        
        train_loss = train_epoch(model, train_loader, optimizer, device)
        train_losses.append(train_loss)
        
        print(f"\n  Train Loss: {train_loss:.6f}")
        
        # 评估
        if epoch % 1 == 0:
            print(f"  Evaluating...")
            results, avg_rmse, weights, all_forecasts, all_gts = evaluate(model, TEST_TIMES, device, return_forecasts=True)
            eval_rmses.append(avg_rmse)
            
            avg_var_rmse = avg_rmse
            avg_overall_rmse = np.mean(results.get('Ensemble_Overall', [0.0])) if results.get('Ensemble_Overall') else 0.0
            
            print(f"  Average Var RMSE: {avg_var_rmse:.6f} (变量平均)")
            print(f"  Average Overall RMSE: {avg_overall_rmse:.6f} (整体)")
            print(f"  Model RMSEs:")
            for name in BASE_MODELS:
                print(f"    {name}: {np.mean(results[name]):.6f}")
            print(f"    Ensemble (Var Avg): {avg_var_rmse:.6f}")
            print(f"  Variable RMSEs:")
            for var in VARIABLES:
                print(f"    {var}: {np.mean(results['var_rmses'][var]):.6f}")
            
            # 保存详细评估结果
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
            
            # 保存metrics CSV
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
            
            if avg_rmse < best_rmse:
                best_rmse = avg_rmse
                best_epoch = epoch
                # 保存模型时处理 DataParallel 和 Wrapper 的情况，只保存基础模型
                model_to_save = model.module if hasattr(model, 'module') else model
                if hasattr(model_to_save, 'base_model'):  # ActorMultiVarWrapper
                    model_to_save = model_to_save.base_model
                torch.save(model_to_save.state_dict(), os.path.join(MODELS_DIR, "best_model.pth"))
                print(f"  🏆 New best model! RMSE: {best_rmse:.6f}")
        
        if epoch % 10 == 0:
            model_to_save = model.module if hasattr(model, 'module') else model
            if hasattr(model_to_save, 'base_model'):  # ActorMultiVarWrapper
                model_to_save = model_to_save.base_model
            torch.save(model_to_save.state_dict(), os.path.join(MODELS_DIR, f"checkpoint_epoch_{epoch}.pth"))
    
    # 保存训练历史
    print("\n" + "="*60)
    print("💾 Saving training history...")
    print("="*60)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Train Loss (Direct MSE)', fontsize=12)
    plt.title('Training Loss', fontsize=14)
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
    print(f"📊 Results saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()

