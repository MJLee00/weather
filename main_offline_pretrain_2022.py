# main_offline_pretrain_2022.py
"""
离线预训练版本 - 2022年全年数据

核心思路：
1. Phase 1: 预生成大量 action（随机权重组合），计算对应的 reward
2. Phase 2: 使用这些离线数据预训练 Critic
3. Phase 3: 冻结 Critic，用它来指导 Actor 的训练

配置:
    - 训练数据: 2022年1月1日 - 2022年12月31日
    - 测试数据: 2015年每月1日、10日、20日

使用方法:
    python main_offline_pretrain_2022.py
"""
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob
import csv
import pickle
import torch
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.environment_cached import (
    WeatherEnvCached, 
    load_cached_weather,
    load_cached_prediction
)
from src.networks import Actor, Critic
from src.networks_multi_var import ActorMultiVar, CriticMultiVar, TOTAL_WEIGHTS, NUM_VARIABLES
from src.config import *

# =========================================================================
# 本地配置覆盖
# =========================================================================
# 多变量权重模式：True=16个权重(4变量×4模型)，False=4个权重(每模型1个)
USE_MULTI_VAR_WEIGHTS = True

TRAIN_BATCH_SIZE = 64  # 训练批次大小
OFFLINE_BATCH_SIZE = 128  # 离线数据采样批次大小

# 离线数据收集配置
NUM_ACTIONS_PER_STATE = 100  # 每个状态生成的 action 数量（50个随机 + 50个基于MSE倒数附近均匀采样）
NUM_RANDOM_ACTIONS = 50  # 均匀随机生成的 action 数量
NUM_MSE_BASED_ACTIONS = 50  # 基于 MSE 倒数归一化附近均匀生成的 action 数量

# 根据权重模式选择不同的数据目录
if USE_MULTI_VAR_WEIGHTS:
    OFFLINE_DATA_DIR = "/data/work/wrm/project/weather-main/output_202602/offline_data_2022_16w"
    NUM_WEIGHTS = TOTAL_WEIGHTS  # 16个权重
else:
    OFFLINE_DATA_DIR = "/data/work/wrm/project/weather-main/output_202602/offline_data_2022"
    NUM_WEIGHTS = NUM_BASE_MODELS  # 4个权重

# Critic 预训练配置
CRITIC_PRETRAIN_EPOCHS = 40  # Critic 预训练轮数
CRITIC_PRETRAIN_BATCH_SIZE = 256  # Critic 预训练批次大小
CRITIC_PRETRAIN_LR = 1e-3  # Critic 预训练学习率

# Actor 训练配置（使用预训练的 Critic）
ACTOR_TRAIN_EPOCHS = 500  # Actor 训练轮数
ACTOR_TRAIN_BATCH_SIZE = 128  # Actor 训练批次大小
ACTOR_TRAIN_LR = 1e-4  # Actor 训练学习率
ACTOR_WARMUP_EPOCHS = 30  # Actor 预热轮数
ACTOR_WARMUP_LR = 1e-4  # Actor 预热学习率

# 输出目录（根据权重模式区分）
if USE_MULTI_VAR_WEIGHTS:
    OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/offline_pretrain_2022_16w"
else:
    OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/offline_pretrain_2022"
EVAL_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "eval_results")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
BEST_MODEL_DIR = os.path.join(OUTPUT_DIR, "best_model")
PHASE3_EVAL_DIR = os.path.join(OUTPUT_DIR, "phase3_eval")  # Phase3 评估结果目录

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
os.makedirs(OFFLINE_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(PHASE3_EVAL_DIR, exist_ok=True)

# 2015年评估时间点（每月1、10、20号）
EVAL_TEST_TIMES_2015 = [
    datetime(2015, month, day) 
    for month in range(1, 13) 
    for day in [1, 10, 20]
]


# =========================================================================
# Phase 1: 离线数据收集
# =========================================================================

class OfflineDataCollector:
    """
    离线数据收集器
    遍历 2022 年训练数据，对每个时间点生成多个随机 action，计算 reward
    
    支持两种模式：
    - USE_MULTI_VAR_WEIGHTS=False: 4个权重（每模型1个）
    - USE_MULTI_VAR_WEIGHTS=True: 16个权重（4变量×4模型）
    """
    
    def __init__(self, start_date=datetime(2022, 1, 1), end_date=datetime(2022, 12, 31)):
        self.start_date = start_date
        self.end_date = end_date
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        self.lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        self.error_buffer = []  # 用于计算 r_main_norm
        self.use_multi_var = USE_MULTI_VAR_WEIGHTS
        self.num_weights = NUM_WEIGHTS
        
    def generate_random_action(self):
        """生成随机的权重组合"""
        if self.use_multi_var:
            # 16权重模式：每个变量的4个模型权重独立归一化
            weights = np.zeros(self.num_weights, dtype=np.float32)
            for var_idx in range(NUM_VARIABLES):
                var_weights = np.random.dirichlet(np.ones(NUM_BASE_MODELS))
                weights[var_idx * NUM_BASE_MODELS:(var_idx + 1) * NUM_BASE_MODELS] = var_weights
            return weights
        else:
            # 4权重模式：整体归一化
            weights = np.random.dirichlet(np.ones(NUM_BASE_MODELS))
            return weights.astype(np.float32)
    
    def generate_dirichlet_actions(self, n_actions, alpha=1.0):
        """
        使用 Dirichlet 分布生成多个随机权重组合
        """
        actions = []
        for _ in range(n_actions):
            if self.use_multi_var:
                # 16权重模式：每个变量的权重独立归一化
                weights = np.zeros(self.num_weights, dtype=np.float32)
                for var_idx in range(NUM_VARIABLES):
                    var_weights = np.random.dirichlet(np.ones(NUM_BASE_MODELS) * alpha)
                    weights[var_idx * NUM_BASE_MODELS:(var_idx + 1) * NUM_BASE_MODELS] = var_weights
                actions.append(weights)
            else:
                weights = np.random.dirichlet(np.ones(NUM_BASE_MODELS) * alpha)
                actions.append(weights.astype(np.float32))
        return actions
    
    def generate_mse_based_actions(self, model_mses, n_actions, noise_scale=0.15):
        """
        基于 MSE 倒数归一化生成权重，并在其附近添加扰动（高斯噪声）
        
        参数:
            model_mses: 各模型的 MSE 数组
                - 4权重模式: shape=(4,) 每模型整体MSE
                - 16权重模式: shape=(16,) 每变量每模型MSE
            n_actions: 生成的样本数量
            noise_scale: 噪声尺度，控制扰动范围
        """
        actions = []
        
        if self.use_multi_var:
            # 16权重模式：每个变量独立计算 MSE 倒数归一化
            for _ in range(n_actions):
                weights = np.zeros(self.num_weights, dtype=np.float32)
                for var_idx in range(NUM_VARIABLES):
                    start_idx = var_idx * NUM_BASE_MODELS
                    end_idx = start_idx + NUM_BASE_MODELS
                    var_mses = model_mses[start_idx:end_idx]
                    
                    # MSE 倒数归一化
                    mse_inv = 1.0 / (var_mses + 1e-8)
                    base_weights = mse_inv / np.sum(mse_inv)
                    
                    # 添加扰动
                    noise = np.random.normal(0, noise_scale, size=NUM_BASE_MODELS)
                    perturbed = base_weights + noise
                    perturbed = np.clip(perturbed, 0.01, None)
                    perturbed = perturbed / np.sum(perturbed)
                    
                    weights[start_idx:end_idx] = perturbed
                actions.append(weights)
        else:
            # 4权重模式：整体 MSE 倒数归一化
            mse_inv = 1.0 / (model_mses + 1e-8)
            base_weights = mse_inv / np.sum(mse_inv)
            
            for _ in range(n_actions):
                noise = np.random.normal(0, noise_scale, size=NUM_BASE_MODELS)
                perturbed = base_weights + noise
                perturbed = np.clip(perturbed, 0.01, None)
                perturbed = perturbed / np.sum(perturbed)
                actions.append(perturbed.astype(np.float32))
        
        return actions
    
    def generate_mse_based_uniform_actions(self, model_mses, n_actions, range_scale=0.3):
        """
        在 MSE 倒数归一化权重附近均匀采样
        
        参数:
            model_mses: 各模型的 MSE 数组
            n_actions: 生成的样本数量
            range_scale: 采样范围比例（相对于基准权重的偏移范围）
                例如 0.3 表示在 [base - 0.3*base, base + 0.3*base] 范围内均匀采样
        
        返回:
            在 MSE 倒数归一化值附近均匀分布的权重组合
        """
        actions = []
        
        if self.use_multi_var:
            # 16权重模式：每个变量独立计算
            for _ in range(n_actions):
                weights = np.zeros(self.num_weights, dtype=np.float32)
                for var_idx in range(NUM_VARIABLES):
                    start_idx = var_idx * NUM_BASE_MODELS
                    end_idx = start_idx + NUM_BASE_MODELS
                    var_mses = model_mses[start_idx:end_idx]
                    
                    # MSE 倒数归一化作为基准
                    mse_inv = 1.0 / (var_mses + 1e-8)
                    base_weights = mse_inv / np.sum(mse_inv)
                    
                    # 在基准附近均匀采样
                    # 每个权重在 [base * (1 - range_scale), base * (1 + range_scale)] 范围内
                    low = np.maximum(base_weights * (1 - range_scale), 0.01)
                    high = base_weights * (1 + range_scale)
                    sampled = np.random.uniform(low, high)
                    
                    # 重新归一化
                    sampled = sampled / np.sum(sampled)
                    weights[start_idx:end_idx] = sampled
                
                actions.append(weights)
        else:
            # 4权重模式
            mse_inv = 1.0 / (model_mses + 1e-8)
            base_weights = mse_inv / np.sum(mse_inv)
            
            for _ in range(n_actions):
                # 在基准附近均匀采样
                low = np.maximum(base_weights * (1 - range_scale), 0.01)
                high = base_weights * (1 + range_scale)
                sampled = np.random.uniform(low, high)
                
                # 重新归一化
                sampled = sampled / np.sum(sampled)
                actions.append(sampled.astype(np.float32))
        
        return actions
    
    def calculate_reward(self, action, forecasts, ground_truth_data, model_order):
        """
        计算给定 action 的 reward
        
        支持两种模式：
        - 4权重模式：所有变量使用相同权重加权
        - 16权重模式：每个变量使用独立权重加权
        """
        # 加权集成
        ensemble_forecast = np.zeros_like(ground_truth_data)
        
        if self.use_multi_var:
            # 16权重模式：每个变量独立加权
            # ground_truth_data shape: (1, PREDICT_TIME, NUM_VARIABLES, H, W)
            for var_idx in range(NUM_VARIABLES):
                for model_idx, name in enumerate(model_order):
                    weight_idx = var_idx * NUM_BASE_MODELS + model_idx
                    ensemble_forecast[:, :, var_idx, :, :] += action[weight_idx] * forecasts[name][:, :, var_idx, :, :]
        else:
            # 4权重模式：所有变量使用相同权重
            for i, name in enumerate(model_order):
                ensemble_forecast += action[i] * forecasts[name]
        
        # 计算 RMSE
        ensemble_rmse = np.sqrt(np.mean((ensemble_forecast - ground_truth_data)**2))
        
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
        
        # 排序损失（每个变量的最佳模型 vs 集成）
        if self.use_multi_var:
            # 计算每个变量的集成 RMSE 和最佳单模型 RMSE
            var_ensemble_rmses = []
            var_best_rmses = []
            for var_idx in range(NUM_VARIABLES):
                var_ens_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx, :, :] - ground_truth_data[:, :, var_idx, :, :])**2))
                var_ensemble_rmses.append(var_ens_rmse)
                
                var_model_rmses = []
                for name in model_order:
                    rmse = np.sqrt(np.mean((forecasts[name][:, :, var_idx, :, :] - ground_truth_data[:, :, var_idx, :, :])**2))
                    var_model_rmses.append(rmse)
                var_best_rmses.append(min(var_model_rmses))
            
            # 计算改进比例
            improvements = [(best - ens) / (best + 1e-6) for best, ens in zip(var_best_rmses, var_ensemble_rmses)]
            r_gain = np.mean(improvements)
            
            # 计算有多少变量的集成优于最佳单模型
            better_count = sum(1 for ens, best in zip(var_ensemble_rmses, var_best_rmses) if ens < best)
            r_rank_norm = 2 * (better_count / NUM_VARIABLES) - 1
        else:
            # 4权重模式：整体计算
            individual_rmses = []
            for name in model_order:
                rmse = np.sqrt(np.mean((forecasts[name] - ground_truth_data)**2))
                individual_rmses.append(rmse)
            rmse_list = np.array(individual_rmses)
            
            rp = np.sum(rmse_list < ensemble_rmse)
            N = len(rmse_list)
            r_rank_norm = 1 - 2 * (rp / N)
            
            best_single_rmse = rmse_list.min()
            r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
        
        # 综合奖励
        alpha, beta, gamma = 1.0, 1.0, 1.0
        reward = alpha * r_main_norm + beta * r_rank_norm + gamma * r_gain
        
        return reward, ensemble_rmse, None
    
    def collect_data_for_time(self, current_time, n_actions=NUM_ACTIONS_PER_STATE):
        """
        为单个时间点收集数据
        返回: list of (weather_data, model_mses, action, reward)
        """
        experiences = []
        
        try:
            # 1. 加载当前天气数据
            weather_data, _ = load_cached_weather(current_time, VARIABLES)
            weather_tensor = torch.from_numpy(weather_data)
            
            # 2. 获取 Ground Truth
            ground_truth_data_list = []
            for i in range(PREDICT_TIME):
                gt_time = current_time + self.lead_time * (i + 1)
                gt_data, _ = load_cached_weather(gt_time, VARIABLES)
                ground_truth_data_list.append(gt_data)
            
            ground_truth_data = np.concatenate(ground_truth_data_list, axis=1)
            ground_truth_data = ground_truth_data[:, :, :, :-1, :]
            
            # 3. 加载所有模型的预测结果
            forecasts = {}
            model_order = []
            
            for name in BASE_MODELS:
                forecast = load_cached_prediction(name, current_time)
                if forecast.shape[1] != PREDICT_TIME:
                    forecast = forecast[:, :PREDICT_TIME, :, :, :]
                forecasts[name] = forecast
                model_order.append(name)
            
            # 4. 计算 MSE（根据模式不同）
            if self.use_multi_var:
                # 16权重模式：计算每个变量每个模型的 MSE
                # shape: (NUM_VARIABLES * NUM_BASE_MODELS,) = (16,)
                model_mses = np.zeros(self.num_weights, dtype=np.float32)
                for var_idx in range(NUM_VARIABLES):
                    for model_idx, name in enumerate(model_order):
                        rmse = np.sqrt(np.mean((forecasts[name][:, :, var_idx, :, :] - ground_truth_data[:, :, var_idx, :, :])**2))
                        idx = var_idx * NUM_BASE_MODELS + model_idx
                        model_mses[idx] = rmse
            else:
                # 4权重模式：计算每个模型的整体 MSE
                model_mses = np.array([
                    np.sqrt(np.mean((forecasts[name] - ground_truth_data)**2))
                    for name in model_order
                ], dtype=np.float32)
            
            # 5. 生成多个 action 并计算 reward
            actions = []
            
            # 50 个样本：均匀随机分布（使用不同的 alpha 值增加多样性）
            n_random = NUM_RANDOM_ACTIONS
            # 1/3 稀疏权重（倾向于单一模型）
            actions.extend(self.generate_dirichlet_actions(n_random // 3, alpha=0.5))
            # 1/3 均匀分布
            actions.extend(self.generate_dirichlet_actions(n_random // 3, alpha=1.0))
            # 1/3 集中权重（倾向于均匀分配）
            actions.extend(self.generate_dirichlet_actions(n_random - 2 * (n_random // 3), alpha=2.0))
            
            # 50 个样本：在 MSE 倒数归一化附近均匀采样（不同范围）
            n_mse_based = NUM_MSE_BASED_ACTIONS
            # 1/3 小范围（更接近最优）
            actions.extend(self.generate_mse_based_uniform_actions(model_mses, n_mse_based // 3, range_scale=0.15))
            # 1/3 中等范围
            actions.extend(self.generate_mse_based_uniform_actions(model_mses, n_mse_based // 3, range_scale=0.30))
            # 1/3 大范围（更多探索）
            actions.extend(self.generate_mse_based_uniform_actions(model_mses, n_mse_based - 2 * (n_mse_based // 3), range_scale=0.50))
            
            for action in actions:
                reward, _, _ = self.calculate_reward(action, forecasts, ground_truth_data, model_order)
                
                # 保存经验（不保存大的 weather tensor，只保存时间索引）
                experience = {
                    'current_time': current_time,
                    'model_mses': model_mses,
                    'action': action,
                    'reward': reward
                }
                experiences.append(experience)
            
            return experiences
            
        except Exception as e:
            print(f"⚠️ Failed to collect data for {current_time}: {e}")
            return []
    
    def collect_all_offline_data(self, step_hours=FORECAST_LEAD_TIME_HOURS * PREDICT_TIME):
        """
        收集所有离线数据
        step_hours: 每次前进的小时数（默认等于一个完整预测周期）
        """
        all_experiences = []
        
        current_time = self.start_date
        total_steps = int((self.end_date - self.start_date).total_seconds() / 3600 / step_hours)
        
        print(f"📦 Collecting offline data from {self.start_date} to {self.end_date}")
        print(f"   Step size: {step_hours} hours")
        print(f"   Actions per state: {NUM_ACTIONS_PER_STATE}")
        print(f"   Estimated total steps: {total_steps}")
        
        pbar = tqdm(total=total_steps, desc="Collecting data")
        
        while current_time < self.end_date:
            experiences = self.collect_data_for_time(current_time)
            all_experiences.extend(experiences)
            current_time += timedelta(hours=step_hours)
            pbar.update(1)
        
        pbar.close()
        
        print(f"✅ Collected {len(all_experiences)} experiences")
        return all_experiences
    
    def save_offline_data(self, experiences, save_path=None):
        """保存离线数据到文件"""
        if save_path is None:
            save_path = os.path.join(OFFLINE_DATA_DIR, "offline_experiences.pkl")
        
        with open(save_path, 'wb') as f:
            pickle.dump(experiences, f)
        
        print(f"💾 Saved {len(experiences)} experiences to {save_path}")
    
    def load_offline_data(self, load_path=None):
        """从文件加载离线数据"""
        if load_path is None:
            load_path = os.path.join(OFFLINE_DATA_DIR, "offline_experiences.pkl")
        
        with open(load_path, 'rb') as f:
            experiences = pickle.load(f)
        
        print(f"📂 Loaded {len(experiences)} experiences from {load_path}")
        return experiences


# =========================================================================
# Phase 2: Critic 预训练
# =========================================================================

class OfflineCriticPretrainer:
    """
    离线 Critic 预训练器
    使用收集的 (state, action, reward) 数据训练 Critic
    
    支持两种模式：
    - USE_MULTI_VAR_WEIGHTS=False: 4个权重（每模型1个）
    - USE_MULTI_VAR_WEIGHTS=True: 16个权重（4变量×4模型）
    """
    
    def __init__(self, experiences):
        self.experiences = experiences
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        self.use_multi_var = USE_MULTI_VAR_WEIGHTS
        self.num_weights = NUM_WEIGHTS
        
        # 根据模式选择 Critic 网络
        if self.use_multi_var:
            print(f"📊 Critic using Multi-Var mode: {self.num_weights} weights")
            self.critic = CriticMultiVar().to(self.device)
        else:
            print(f"📊 Critic using Single-Weight mode: {self.num_weights} weights")
            self.critic = Critic().to(self.device)
        
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=CRITIC_PRETRAIN_LR)
        
        # 数据统计
        self._compute_statistics()
    
    def _compute_statistics(self):
        """计算数据统计信息用于归一化"""
        rewards = [exp['reward'] for exp in self.experiences]
        self.reward_mean = np.mean(rewards)
        self.reward_std = np.std(rewards) + 1e-8
        print(f"📊 Reward statistics: mean={self.reward_mean:.4f}, std={self.reward_std:.4f}")
        print(f"   min={min(rewards):.4f}, max={max(rewards):.4f}")
    
    def _load_batch(self, batch_indices):
        """加载一个批次的数据"""
        weather_datas = []
        model_mses_list = []
        actions = []
        rewards = []
        
        for idx in batch_indices:
            exp = self.experiences[idx]
            
            # 加载 weather 数据
            weather, _ = self._load_weather_silent(exp['current_time'])
            # 添加 day 维度: (1, 1, vars, lat, lon) -> (1, 1, 1, vars, lat, lon)
            weather = np.expand_dims(weather, axis=2)
            
            weather_datas.append(weather)
            model_mses_list.append(exp['model_mses'])
            actions.append(exp['action'])
            rewards.append(exp['reward'])
        
        # 转换为张量
        weather_datas = torch.from_numpy(np.vstack(weather_datas)).float().to(self.device)
        model_mses = torch.from_numpy(np.vstack(model_mses_list)).float().to(self.device)
        actions = torch.from_numpy(np.vstack(actions)).float().to(self.device)
        rewards = torch.from_numpy(np.array(rewards).reshape(-1, 1)).float().to(self.device)
        
        return weather_datas, model_mses, actions, rewards
    
    def _load_weather_silent(self, time):
        """静默加载天气缓存"""
        from src.environment_cached import _get_weather_cache_path
        cache_path = _get_weather_cache_path(time, VARIABLES)
        
        if os.path.exists(cache_path):
            cached = np.load(cache_path, allow_pickle=True)
            return cached['weather_data'], cached['coords'].item()
        
        return load_cached_weather(time, VARIABLES)
    
    def pretrain(self, epochs=CRITIC_PRETRAIN_EPOCHS, batch_size=CRITIC_PRETRAIN_BATCH_SIZE):
        """
        预训练 Critic
        
        由于是离线数据，没有 next_state，我们直接用 reward 作为目标
        （相当于 Monte Carlo 估计，假设 episode 长度为 1）
        """
        n_samples = len(self.experiences)
        n_batches = n_samples // batch_size
        
        print(f"\n{'='*60}")
        print(f"🎓 Phase 2: Pretraining Critic")
        print(f"{'='*60}")
        print(f"   Samples: {n_samples}")
        print(f"   Batch size: {batch_size}")
        print(f"   Batches per epoch: {n_batches}")
        print(f"   Epochs: {epochs}")
        
        best_loss = float('inf')
        loss_history = []
        
        for epoch in range(1, epochs + 1):
            # 打乱数据
            indices = np.random.permutation(n_samples)
            epoch_loss = 0.0
            
            for batch_idx in range(n_batches):
                batch_start = batch_idx * batch_size
                batch_end = batch_start + batch_size
                batch_indices = indices[batch_start:batch_end]
                
                # 加载批次数据
                weather, mses, actions, rewards = self._load_batch(batch_indices)
                
                # 计算 Critic 输出
                q_values = self.critic(weather, mses, actions)
                
                # 直接用 reward 作为目标（MC 估计）
                # 或者可以使用 reward 的归一化版本
                target = rewards
                
                # 计算损失
                loss = F.mse_loss(q_values, target)
                
                # 更新
                self.critic_optimizer.zero_grad()
                loss.backward()
                self.critic_optimizer.step()
                
                epoch_loss += loss.item()
                
                # 释放显存
                del weather, mses, actions, rewards, q_values, target, loss
                torch.cuda.empty_cache()
            
            avg_loss = epoch_loss / n_batches
            loss_history.append(avg_loss)
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                # 保存最佳 Critic
                self.save_critic(os.path.join(MODELS_DIR, "critic_pretrained_best.pth"))
            
            if epoch % 10 == 0 or epoch == 1:
                print(f"   Epoch {epoch}/{epochs} - Loss: {avg_loss:.6f} (Best: {best_loss:.6f})")
        
        print(f"\n✅ Critic pretraining complete! Best loss: {best_loss:.6f}")
        
        # 绘制损失曲线
        self._plot_loss_history(loss_history)
        
        return loss_history
    
    def _plot_loss_history(self, loss_history):
        """绘制损失曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(loss_history, 'b-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title('Critic Pretraining Loss')
        plt.grid(True)
        plt.savefig(os.path.join(OUTPUT_DIR, "critic_pretrain_loss.png"), dpi=300)
        plt.close()
        print(f"📊 Loss curve saved to {OUTPUT_DIR}/critic_pretrain_loss.png")
    
    def save_critic(self, path):
        """保存 Critic 模型"""
        torch.save(self.critic.state_dict(), path)
    
    def load_critic(self, path):
        """加载 Critic 模型"""
        self.critic.load_state_dict(torch.load(path))


# =========================================================================
# Phase 3: Actor 训练（使用预训练的 Critic）
# =========================================================================

class ActorTrainerWithPretrainedCritic:
    """
    使用预训练 Critic 训练 Actor
    Critic 参数保持冻结，只更新 Actor
    
    支持两种模式：
    - USE_MULTI_VAR_WEIGHTS=False: 4个权重（每模型1个）
    - USE_MULTI_VAR_WEIGHTS=True: 16个权重（4变量×4模型）
    """
    
    def __init__(self, experiences, critic_path=None):
        self.experiences = experiences
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        self.use_multi_var = USE_MULTI_VAR_WEIGHTS
        self.num_weights = NUM_WEIGHTS
        
        # 根据模式选择网络
        if self.use_multi_var:
            print(f"📊 Using Multi-Var mode: {self.num_weights} weights (4 vars × 4 models)")
            self.actor = ActorMultiVar().to(self.device)
            self.actor_target = ActorMultiVar().to(self.device)
            self.critic = CriticMultiVar().to(self.device)
        else:
            print(f"📊 Using Single-Weight mode: {self.num_weights} weights")
            self.actor = Actor().to(self.device)
            self.actor_target = Actor().to(self.device)
            self.critic = Critic().to(self.device)
        
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=ACTOR_TRAIN_LR)
        
        # 加载预训练的 Critic
        if critic_path is None:
            critic_path = os.path.join(MODELS_DIR, "critic_pretrained_best.pth")
        
        if os.path.exists(critic_path):
            self.critic.load_state_dict(torch.load(critic_path))
            print(f"✅ Loaded pretrained Critic from {critic_path}")
        else:
            raise FileNotFoundError(f"Pretrained Critic not found: {critic_path}")
        
        # 冻结 Critic 参数
        for param in self.critic.parameters():
            param.requires_grad = False
        self.critic.eval()
        print("🔒 Critic parameters frozen")
    
    def _load_forecasts_and_gt(self, current_time):
        """
        加载某个时间点的所有模型预测和 ground truth
        
        返回:
            forecasts: dict, 各模型预测 {model_name: ndarray}
            ground_truth: ndarray
            model_order: list, 模型顺序
        """
        lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        
        # 加载 Ground Truth
        ground_truth_list = []
        for i in range(PREDICT_TIME):
            gt_time = current_time + lead_time * (i + 1)
            gt_data, _ = load_cached_weather(gt_time, VARIABLES)
            ground_truth_list.append(gt_data)
        
        ground_truth = np.concatenate(ground_truth_list, axis=1)
        ground_truth = ground_truth[:, :, :, :-1, :]
        
        # 加载各模型预测
        forecasts = {}
        model_order = []
        for name in BASE_MODELS:
            forecast = load_cached_prediction(name, current_time)
            if forecast.shape[1] != PREDICT_TIME:
                forecast = forecast[:, :PREDICT_TIME, :, :, :]
            forecasts[name] = forecast
            model_order.append(name)
        
        return forecasts, ground_truth, model_order
    
    def warmup_actor_direct_loss(self, warmup_epochs=ACTOR_WARMUP_EPOCHS, batch_size=32, lr=ACTOR_WARMUP_LR):
        """
        预热 Actor：直接用加权预测与 GT 的 MSE 作为监督 loss
        
        这种方式直接优化最终目标（预测误差），而不是通过代理目标
        
        支持两种模式：
        - 4权重模式：所有变量使用相同权重加权
        - 16权重模式：每个变量使用独立权重加权
        """
        print(f"\n{'='*60}")
        print(f"🔥 Actor Warmup: Direct Ensemble MSE Loss")
        print(f"{'='*60}")
        print(f"   Warmup epochs: {warmup_epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Learning rate: {lr}")
        print(f"   Weight mode: {'16 weights (multi-var)' if self.use_multi_var else '4 weights'}")
        
        # 使用单独的优化器进行预热
        warmup_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        
        # 去重时间点
        time_to_exp = {}
        for exp in self.experiences:
            t = exp['current_time']
            if t not in time_to_exp:
                time_to_exp[t] = exp
        
        unique_times = list(time_to_exp.keys())
        unique_exp_indices = [self.experiences.index(time_to_exp[t]) for t in unique_times]
        n_unique = len(unique_exp_indices)
        n_batches = n_unique // batch_size
        
        best_loss = float('inf')
        
        for epoch in range(1, warmup_epochs + 1):
            indices = np.random.permutation(unique_exp_indices)
            epoch_loss = 0.0
            
            for batch_idx in range(n_batches):
                batch_start = batch_idx * batch_size
                batch_end = batch_start + batch_size
                batch_indices = indices[batch_start:batch_end]
                
                # 加载批次数据（状态）
                weather, mses = self._load_batch(batch_indices)
                
                # Actor 预测权重
                predicted_weights = self.actor(weather, mses)  # (batch, num_weights)
                
                # 对每个样本计算加权预测与 GT 的 MSE
                batch_loss = 0.0
                for i, idx in enumerate(batch_indices):
                    exp = self.experiences[idx]
                    current_time = exp['current_time']
                    
                    try:
                        # 加载预测和 GT
                        forecasts, gt, model_order = self._load_forecasts_and_gt(current_time)
                        
                        # 获取该样本的权重
                        weights_i = predicted_weights[i]  # (num_weights,)
                        
                        # Ground truth tensor
                        gt_tensor = torch.from_numpy(gt).float().to(self.device)
                        
                        # 加权集成预测
                        if self.use_multi_var:
                            # 16权重模式：每个变量独立加权
                            # gt shape: (1, PREDICT_TIME, NUM_VARIABLES, H, W)
                            ensemble = torch.zeros_like(gt_tensor)
                            for var_idx in range(NUM_VARIABLES):
                                for model_idx, name in enumerate(model_order):
                                    weight_idx = var_idx * NUM_BASE_MODELS + model_idx
                                    forecast_var = torch.from_numpy(
                                        forecasts[name][:, :, var_idx:var_idx+1, :, :]
                                    ).float().to(self.device)
                                    ensemble[:, :, var_idx:var_idx+1, :, :] += weights_i[weight_idx] * forecast_var
                        else:
                            # 4权重模式：所有变量使用相同权重
                            ensemble = None
                            for j, name in enumerate(model_order):
                                forecast_tensor = torch.from_numpy(forecasts[name]).float().to(self.device)
                                if ensemble is None:
                                    ensemble = weights_i[j] * forecast_tensor
                                else:
                                    ensemble = ensemble + weights_i[j] * forecast_tensor
                        
                        # MSE loss
                        sample_loss = F.mse_loss(ensemble, gt_tensor)
                        batch_loss = batch_loss + sample_loss
                        
                        # 释放中间变量
                        del forecasts, gt, ensemble, gt_tensor
                        
                    except Exception as e:
                        print(f"      ⚠️ Failed for {current_time}: {e}")
                        continue
                
                # 平均 batch loss
                if batch_loss > 0:
                    batch_loss = batch_loss / batch_size
                    
                    # 更新
                    warmup_optimizer.zero_grad()
                    batch_loss.backward()
                    warmup_optimizer.step()
                    
                    epoch_loss += batch_loss.item()
                
                # 释放显存
                del weather, mses, predicted_weights, batch_loss
                torch.cuda.empty_cache()
            
            avg_loss = epoch_loss / max(n_batches, 1)
            
            if avg_loss < best_loss:
                best_loss = avg_loss
            
            if epoch % 5 == 0 or epoch == 1:
                print(f"   Warmup Epoch {epoch}/{warmup_epochs} - MSE Loss: {avg_loss:.6f} (Best: {best_loss:.6f})")
        
        # 更新 actor_target
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        print(f"\n✅ Actor warmup complete! Best MSE loss: {best_loss:.6f}")
        print(f"   Actor is now initialized with direct ensemble supervision")
        
        # 保存预热后的模型
        warmup_path = os.path.join(MODELS_DIR, "actor_warmup_direct.pth")
        torch.save(self.actor.state_dict(), warmup_path)
        print(f"   💾 Warmup model saved to {warmup_path}")
    
    def _load_batch(self, batch_indices):
        """加载一个批次的数据"""
        weather_datas = []
        model_mses_list = []
        
        for idx in batch_indices:
            exp = self.experiences[idx]
            
            # 加载 weather 数据
            weather, _ = self._load_weather_silent(exp['current_time'])
            weather = np.expand_dims(weather, axis=2)
            
            weather_datas.append(weather)
            model_mses_list.append(exp['model_mses'])
        
        weather_datas = torch.from_numpy(np.vstack(weather_datas)).float().to(self.device)
        model_mses = torch.from_numpy(np.vstack(model_mses_list)).float().to(self.device)
        
        return weather_datas, model_mses
    
    def _load_weather_silent(self, time):
        """静默加载天气缓存"""
        from src.environment_cached import _get_weather_cache_path
        cache_path = _get_weather_cache_path(time, VARIABLES)
        
        if os.path.exists(cache_path):
            cached = np.load(cache_path, allow_pickle=True)
            return cached['weather_data'], cached['coords'].item()
        
        return load_cached_weather(time, VARIABLES)
    
    def train(self, epochs=ACTOR_TRAIN_EPOCHS, batch_size=ACTOR_TRAIN_BATCH_SIZE, 
              eval_interval=25, test_times=None, warmup_epochs=ACTOR_WARMUP_EPOCHS, skip_warmup=False):
        """
        训练 Actor
        
        使用冻结的 Critic 来评估 Actor 生成的 action
        目标：最大化 Critic 对 (state, action) 的评分
        
        参数:
            warmup_epochs: Actor 预热轮数，用监督学习让 Actor 先学习 MSE 倒数归一化权重
            skip_warmup: 是否跳过预热阶段
        """
        # 预热阶段：用加权预测与 GT 的 MSE 直接监督 Actor
        if not skip_warmup and warmup_epochs > 0:
            # 预热用较小 batch_size 因为需要加载完整预测数据
            warmup_batch_size = min(batch_size, 32)
            self.warmup_actor_direct_loss(warmup_epochs=warmup_epochs, batch_size=warmup_batch_size)
        
        n_samples = len(self.experiences)
        # 去重时间点
        unique_times = list(set(exp['current_time'] for exp in self.experiences))
        n_unique = len(unique_times)
        n_batches = n_unique // batch_size
        
        print(f"\n{'='*60}")
        print(f"🎓 Phase 3: Training Actor with Pretrained Critic")
        print(f"{'='*60}")
        print(f"   Unique time points: {n_unique}")
        print(f"   Batch size: {batch_size}")
        print(f"   Batches per epoch: {n_batches}")
        print(f"   Epochs: {epochs}")
        
        # 创建按时间索引的字典
        time_to_exp = {}
        for exp in self.experiences:
            t = exp['current_time']
            if t not in time_to_exp:
                time_to_exp[t] = exp
        
        # 创建索引列表（使用唯一时间点）
        unique_exp_indices = [self.experiences.index(time_to_exp[t]) for t in unique_times]
        
        best_avg_q = float('-inf')
        q_history = []
        
        for epoch in range(1, epochs + 1):
            # 打乱数据
            indices = np.random.permutation(unique_exp_indices)
            epoch_q = 0.0
            
            for batch_idx in range(n_batches):
                batch_start = batch_idx * batch_size
                batch_end = batch_start + batch_size
                batch_indices = indices[batch_start:batch_end]
                
                # 加载批次数据
                weather, mses = self._load_batch(batch_indices)
                
                # Actor 生成 action
                actions = self.actor(weather, mses)
                
                # 使用 Critic 评估 action
                q_values = self.critic(weather, mses, actions)
                
                # 目标：最大化 Q 值（所以 loss = -Q）
                actor_loss = -q_values.mean()
                
                # 更新 Actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                
                epoch_q += q_values.mean().item()
                
                # 释放显存
                del weather, mses, actions, q_values, actor_loss
                torch.cuda.empty_cache()
            
            avg_q = epoch_q / n_batches
            q_history.append(avg_q)
            
            if avg_q > best_avg_q:
                best_avg_q = avg_q
                self.save(BEST_MODEL_DIR, "best")
            
            if epoch % 10 == 0 or epoch == 1:
                print(f"   Epoch {epoch}/{epochs} - Avg Q: {avg_q:.6f} (Best: {best_avg_q:.6f})")
            
            # 每5个epoch在2015数据上评估
            if epoch % 5 == 0:
                self._evaluate_2015(epoch)
            
            # 定期保存和评估
            if epoch % eval_interval == 0:
                self.save(MODELS_DIR, epoch)
                if test_times:
                    self._evaluate(epoch, test_times)
        
        print(f"\n✅ Actor training complete! Best Avg Q: {best_avg_q:.6f}")
        
        # 绘制 Q 值曲线
        self._plot_q_history(q_history)
        
        return q_history
    
    def _plot_q_history(self, q_history):
        """绘制 Q 值曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(q_history, 'g-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Average Q Value')
        plt.title('Actor Training - Q Value History')
        plt.grid(True)
        plt.savefig(os.path.join(OUTPUT_DIR, "actor_train_q.png"), dpi=300)
        plt.close()
        print(f"📊 Q curve saved to {OUTPUT_DIR}/actor_train_q.png")
    
    def _evaluate(self, epoch, test_times):
        """评估当前模型"""
        print(f"\n   🧪 Evaluating at epoch {epoch}...")
        
        from main_cached_2022 import evaluate_with_historical_mse_cached, save_evaluation_plot, save_evaluation_csv
        
        # 创建临时 agent 对象用于评估
        from src.agent import DDPGAgent
        temp_agent = DDPGAgent(use_indexed_buffer=False)
        temp_agent.actor.load_state_dict(self.actor.state_dict())
        temp_agent.critic.load_state_dict(self.critic.state_dict())
        
        total_rmse = 0
        count = 0
        
        for test_time in test_times[:3]:  # 只测试前3个时间点
            try:
                results, weights, forecasts, gt = evaluate_with_historical_mse_cached(
                    temp_agent, test_time, self.device
                )
                total_rmse += results['total_var_rmse']
                count += 1
                print(f"      {test_time}: RMSE={results['total_var_rmse']:.6f}, weights={weights}")
            except Exception as e:
                print(f"      {test_time}: Failed - {e}")
        
        if count > 0:
            avg_rmse = total_rmse / count
            print(f"   📊 Avg RMSE: {avg_rmse:.6f}")
    
    def _evaluate_single_time(self, test_time):
        """
        评估单个时间点，支持4权重和16权重模式
        
        返回:
            results: dict, 包含 overall_rmse 和每个变量的 RMSE
            weights: np.array, 预测的权重
        """
        TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        
        # 1. 加载历史天气数据
        historical_weather, _ = load_cached_weather(historical_time, VARIABLES)
        
        # 2. 获取历史 GT
        gt_list = []
        for i in range(PREDICT_TIME):
            gt_time = historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            gt_data, _ = load_cached_weather(gt_time, VARIABLES)
            gt_list.append(gt_data)
        historical_gt = np.concatenate(gt_list, axis=1)[:, :, :, :-1, :]
        
        # 3. 加载历史预测，计算 MSE
        if self.use_multi_var:
            # 16权重模式：计算每个变量每个模型的 MSE
            model_mses = np.zeros(self.num_weights, dtype=np.float32)
            for var_idx in range(NUM_VARIABLES):
                for model_idx, name in enumerate(BASE_MODELS):
                    forecast = load_cached_prediction(name, historical_time)
                    if forecast.shape[1] != PREDICT_TIME:
                        forecast = forecast[:, :PREDICT_TIME, :, :, :]
                    rmse = np.sqrt(np.mean((forecast[:, :, var_idx, :, :] - historical_gt[:, :, var_idx, :, :])**2))
                    idx = var_idx * NUM_BASE_MODELS + model_idx
                    model_mses[idx] = rmse
        else:
            # 4权重模式：计算每个模型的整体 MSE
            model_mses = []
            for name in BASE_MODELS:
                forecast = load_cached_prediction(name, historical_time)
                if forecast.shape[1] != PREDICT_TIME:
                    forecast = forecast[:, :PREDICT_TIME, :, :, :]
                rmse = np.sqrt(np.mean((forecast - historical_gt)**2))
                model_mses.append(rmse)
            model_mses = np.array(model_mses, dtype=np.float32)
        
        # 4. Actor 预测权重
        weather_tensor = torch.from_numpy(historical_weather).unsqueeze(0).float().to(self.device)
        # 添加 day 维度
        weather_tensor = weather_tensor.unsqueeze(2)
        mses_tensor = torch.from_numpy(model_mses).unsqueeze(0).float().to(self.device)
        
        self.actor.eval()
        with torch.no_grad():
            weights = self.actor(weather_tensor, mses_tensor).cpu().numpy().flatten()
        self.actor.train()
        
        # 5. 获取当前 GT
        current_gt_list = []
        for i in range(PREDICT_TIME):
            gt_time = test_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            gt_data, _ = load_cached_weather(gt_time, VARIABLES)
            current_gt_list.append(gt_data)
        current_gt = np.concatenate(current_gt_list, axis=1)[:, :, :, :-1, :]
        
        # 6. 加权集成预测并计算 RMSE
        ensemble = np.zeros_like(current_gt)
        
        if self.use_multi_var:
            # 16权重模式：每个变量独立加权
            for var_idx in range(NUM_VARIABLES):
                for model_idx, name in enumerate(BASE_MODELS):
                    forecast = load_cached_prediction(name, test_time)
                    if forecast.shape[1] != PREDICT_TIME:
                        forecast = forecast[:, :PREDICT_TIME, :, :, :]
                    weight_idx = var_idx * NUM_BASE_MODELS + model_idx
                    ensemble[:, :, var_idx, :, :] += weights[weight_idx] * forecast[:, :, var_idx, :, :]
        else:
            # 4权重模式：所有变量使用相同权重
            for i, name in enumerate(BASE_MODELS):
                forecast = load_cached_prediction(name, test_time)
                if forecast.shape[1] != PREDICT_TIME:
                    forecast = forecast[:, :PREDICT_TIME, :, :, :]
                ensemble += weights[i] * forecast
        
        # 计算结果
        results = {}
        results['overall_rmse'] = np.sqrt(np.mean((ensemble - current_gt)**2))
        
        var_rmses = []
        for var_idx, var in enumerate(VARIABLES):
            var_rmse = np.sqrt(np.mean((ensemble[:, :, var_idx, :, :] - current_gt[:, :, var_idx, :, :])**2))
            results[f'var_{var}'] = var_rmse
            var_rmses.append(var_rmse)
        
        results['total_var_rmse'] = np.mean(var_rmses)
        
        return results, weights
    
    def _evaluate_2015(self, epoch):
        """
        在2015年每月1、10、20号上评估模型，记录每个变量的RMSE
        
        支持两种模式：
        - 4权重模式：所有变量使用相同权重加权
        - 16权重模式：每个变量使用独立权重加权
        """
        print(f"\n   📊 Phase3 Evaluation (2015 data) at epoch {epoch}...")
        print(f"      Weight mode: {'16 weights (multi-var)' if self.use_multi_var else '4 weights'}")
        
        # 2015年评估时间点
        eval_times = EVAL_TEST_TIMES_2015
        
        # 收集所有变量的RMSE
        all_results = []
        var_rmses_list = {var: [] for var in VARIABLES}
        overall_rmses = []
        
        success_count = 0
        for test_time in eval_times:
            try:
                results, weights = self._evaluate_single_time(test_time)
                
                # 记录每个变量的RMSE
                record = {
                    'epoch': epoch,
                    'test_time': test_time.strftime('%Y-%m-%d'),
                    'overall_rmse': results.get('overall_rmse', results.get('total_var_rmse', 0))
                }
                
                for var in VARIABLES:
                    var_key = f'var_{var}'
                    var_rmse = results.get(var_key, 0.0)
                    record[var] = var_rmse
                    var_rmses_list[var].append(var_rmse)
                
                overall_rmses.append(record['overall_rmse'])
                all_results.append(record)
                success_count += 1
                
            except Exception as e:
                print(f"      ⚠️ Failed for {test_time}: {e}")
        
        if success_count == 0:
            print("      ❌ All evaluations failed!")
            return
        
        # 计算平均值
        avg_overall = np.mean(overall_rmses)
        avg_per_var = {var: np.mean(var_rmses_list[var]) for var in VARIABLES if var_rmses_list[var]}
        
        # 打印摘要
        print(f"      ✅ Evaluated {success_count}/{len(eval_times)} time points")
        print(f"      📈 Avg Overall RMSE: {avg_overall:.6f}")
        for var in VARIABLES:
            if var in avg_per_var:
                print(f"         {var}: {avg_per_var[var]:.6f}")
        
        # 保存到CSV
        csv_path = os.path.join(PHASE3_EVAL_DIR, f"epoch_{epoch:04d}_2015_eval.csv")
        with open(csv_path, 'w', newline='') as f:
            fieldnames = ['epoch', 'test_time', 'overall_rmse'] + VARIABLES
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        
        # 追加到汇总文件
        summary_path = os.path.join(PHASE3_EVAL_DIR, "phase3_eval_summary.csv")
        summary_exists = os.path.exists(summary_path)
        
        summary_record = {
            'epoch': epoch,
            'avg_overall_rmse': avg_overall,
            'num_success': success_count
        }
        for var in VARIABLES:
            summary_record[f'avg_{var}'] = avg_per_var.get(var, 0.0)
        
        with open(summary_path, 'a', newline='') as f:
            fieldnames = ['epoch', 'avg_overall_rmse', 'num_success'] + [f'avg_{var}' for var in VARIABLES]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not summary_exists:
                writer.writeheader()
            writer.writerow(summary_record)
        
        print(f"      💾 Results saved to {csv_path}")
    
    def save(self, directory, tag):
        """保存模型"""
        os.makedirs(directory, exist_ok=True)
        torch.save(self.actor.state_dict(), f'{directory}/actor_{tag}.pth')
        torch.save(self.critic.state_dict(), f'{directory}/critic_{tag}.pth')
    
    def load(self, directory, tag):
        """加载模型"""
        self.actor.load_state_dict(torch.load(f'{directory}/actor_{tag}.pth'))
    
    def select_action(self, state, add_noise=False):
        """选择动作（用于评估）"""
        weather_data, model_mses = state['weather_data'], state['model_mses']
        weather_data = weather_data.unsqueeze(0).to(self.device)
        model_mses = torch.from_numpy(model_mses).float().unsqueeze(0).to(self.device)
        
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(weather_data, model_mses).cpu().data.numpy().flatten()
        self.actor.train()
        
        if add_noise:
            noise = np.random.normal(0, EXPLORATION_NOISE, size=NUM_BASE_MODELS)
            action = (action + noise).clip(0, 1)
            action /= np.sum(action)
        
        return action


# =========================================================================
# 辅助函数：用于测试评估
# =========================================================================

def _find_latest_epoch(models_dir, prefix="actor_", suffix=".pth"):
    """扫描 models_dir 下的 actor_{ep}.pth，返回 max_ep 或 None"""
    if not os.path.isdir(models_dir):
        return None
    pattern = os.path.join(models_dir, f"{prefix}*{suffix}")
    files = glob.glob(pattern)
    max_ep = None
    for f in files:
        m = re.search(rf"{re.escape(prefix)}(\d+){re.escape(suffix)}$", os.path.basename(f))
        if m:
            ep = int(m.group(1))
            if max_ep is None or ep > max_ep:
                max_ep = ep
    return max_ep


def prefetch_all_caches_for_offline(start_date, end_date, test_times, device):
    """
    预下载所有需要的缓存数据（训练数据 + 测试数据）
    """
    from src.environment_cached import _get_weather_cache_path, _get_cache_path
    
    print("\n" + "="*60)
    print("📦 Pre-fetching all caches for offline training...")
    print("="*60)
    
    # 收集训练数据的时间点
    step_hours = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    train_times = []
    current = start_date
    while current < end_date:
        train_times.append(current)
        # 还需要 GT 时间点
        for i in range(PREDICT_TIME):
            gt_time = current + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            train_times.append(gt_time)
        current += timedelta(hours=step_hours)
    
    # 收集测试数据的时间点
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        train_times.append(historical_time)
        train_times.append(test_time)
        for i in range(PREDICT_TIME):
            train_times.append(historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1)))
            train_times.append(test_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1)))
    
    train_times = list(set(train_times))
    
    # 检查天气缓存
    missing_weather = []
    for t in train_times:
        cache_path = _get_weather_cache_path(t, VARIABLES)
        if not os.path.exists(cache_path):
            missing_weather.append(t)
    
    if missing_weather:
        print(f"⚠️ Missing {len(missing_weather)} weather caches!")
        print("   Please run the original training script first to generate caches.")
        return False
    else:
        print(f"✅ All {len(train_times)} weather caches exist.")
    
    # 检查预测缓存（只检查训练时间点，不包含 GT 时间点）
    step_hours = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    prediction_times = []
    current = start_date
    while current < end_date:
        prediction_times.append(current)
        current += timedelta(hours=step_hours)
    
    # 添加测试时间点
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        prediction_times.append(historical_time)
        prediction_times.append(test_time)
    
    prediction_times = list(set(prediction_times))
    
    missing_pred = []
    for t in prediction_times:
        for name in BASE_MODELS:
            cache_path = _get_cache_path(name, t)
            if not os.path.exists(cache_path):
                missing_pred.append((name, t))
    
    if missing_pred:
        print(f"⚠️ Missing {len(missing_pred)} prediction caches!")
        for name, t in missing_pred[:5]:
            print(f"   {name} @ {t}")
        if len(missing_pred) > 5:
            print(f"   ... and {len(missing_pred) - 5} more")
        print("   Please run the original training script first to generate caches.")
        return False
    else:
        print(f"✅ All prediction caches exist for {len(prediction_times)} time points.")
    
    print("="*60 + "\n")
    return True


# =========================================================================
# 主函数
# =========================================================================

def main():
    """主训练流程"""
    print("="*60)
    print("🚀 Offline Pretrain Version - 2022 Data")
    print("="*60)
    print("This version:")
    print("  1. Pre-generates random actions and computes rewards")
    print("  2. Pretrains Critic using offline data")
    print("  3. Trains Actor using the pretrained (frozen) Critic")
    print("="*60)
    
    # 显示当前权重模式
    if USE_MULTI_VAR_WEIGHTS:
        print(f"\n📊 Weight Mode: MULTI-VAR ({NUM_WEIGHTS} weights = {NUM_VARIABLES} vars × {NUM_BASE_MODELS} models)")
        print(f"   Each variable has independent model weights")
    else:
        print(f"\n📊 Weight Mode: SINGLE ({NUM_WEIGHTS} weights)")
        print(f"   All variables share the same model weights")
    print("="*60 + "\n")
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # 训练和测试配置
    train_start = datetime(2022, 1, 1)
    train_end = datetime(2022, 12, 31)
    test_times = TEST_TIMES  # 从 config 获取
    
    # 检查缓存
    print("Checking cache availability...")
    cache_ok = prefetch_all_caches_for_offline(train_start, train_end, test_times, device)
    if not cache_ok:
        print("❌ Cache check failed. Please run the original script first to generate caches.")
        return
    
    # ===== Phase 1: 离线数据收集 =====
    offline_data_path = os.path.join(OFFLINE_DATA_DIR, "offline_experiences.pkl")
    
    if os.path.exists(offline_data_path):
        print(f"\n📂 Found existing offline data at {offline_data_path}")
        print("   Loading from cache...")
        collector = OfflineDataCollector(train_start, train_end)
        experiences = collector.load_offline_data(offline_data_path)
    else:
        print(f"\n{'='*60}")
        print("📦 Phase 1: Collecting Offline Data")
        print("="*60)
        
        collector = OfflineDataCollector(train_start, train_end)
        experiences = collector.collect_all_offline_data()
        collector.save_offline_data(experiences, offline_data_path)
    
    print(f"\n📊 Offline data summary:")
    print(f"   Total experiences: {len(experiences)}")
    rewards = [exp['reward'] for exp in experiences]
    print(f"   Reward range: [{min(rewards):.4f}, {max(rewards):.4f}]")
    print(f"   Reward mean: {np.mean(rewards):.4f}")
    print(f"   Reward std: {np.std(rewards):.4f}")
    
    # ===== Phase 2: Critic 预训练 =====
    critic_path = os.path.join(MODELS_DIR, "critic_pretrained_best.pth")
    
    if os.path.exists(critic_path):
        print(f"\n📂 Found pretrained Critic at {critic_path}")
        user_input = input("   Retrain Critic? [y/N]: ").strip().lower()
        retrain_critic = (user_input == 'y')
    else:
        retrain_critic = True
    
    if retrain_critic:
        pretrainer = OfflineCriticPretrainer(experiences)
        pretrainer.pretrain()
    else:
        print("   Skipping Critic pretraining, using existing model.")
    
    # ===== Phase 3: Actor 训练 =====
    print(f"\n{'='*60}")
    print("🎓 Phase 3: Training Actor with Pretrained Critic")
    print("="*60)
    
    trainer = ActorTrainerWithPretrainedCritic(experiences, critic_path)
    trainer.train(epochs=ACTOR_TRAIN_EPOCHS, eval_interval=50, test_times=test_times)
    
    # ===== 最终评估 =====
    print(f"\n{'='*60}")
    print("🧪 Final Evaluation")
    print("="*60)
    
    # 加载最佳模型
    best_actor_path = os.path.join(BEST_MODEL_DIR, "actor_best.pth")
    if os.path.exists(best_actor_path):
        trainer.load(BEST_MODEL_DIR, "best")
        print(f"Loaded best model from {best_actor_path}")
    
    # 在所有测试时间点上评估
    from main_cached_2022 import (
        evaluate_with_historical_mse_cached,
        save_evaluation_plot,
        save_evaluation_csv
    )
    
    # 创建临时 agent 用于评估
    from src.agent import DDPGAgent
    eval_agent = DDPGAgent(use_indexed_buffer=False)
    eval_agent.actor.load_state_dict(trainer.actor.state_dict())
    eval_agent.critic.load_state_dict(trainer.critic.state_dict())
    
    all_results = []
    for test_time in test_times:
        try:
            results, weights, forecasts, gt = evaluate_with_historical_mse_cached(
                eval_agent, test_time, device
            )
            all_results.append(results)
            
            print(f"\n📅 Test Time: {test_time}")
            print(f"   Weights: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in weights]))}")
            print(f"   RL_Ensemble RMSE: {results['RL_Ensemble']:.6f}")
            for name in BASE_MODELS:
                print(f"   {name}: {results[name]:.6f}")
            
            # 保存结果
            try:
                save_evaluation_plot(forecasts, gt, "final", test_time)
                save_evaluation_csv(forecasts, gt, "final", test_time)
            except Exception as e:
                print(f"   ⚠️ Failed to save plot/csv: {e}")
                
        except Exception as e:
            print(f"⚠️ Evaluation failed for {test_time}: {e}")
            import traceback
            traceback.print_exc()
    
    if all_results:
        avg_rmse = np.mean([r['RL_Ensemble'] for r in all_results])
        print(f"\n{'='*60}")
        print(f"📊 Final Results")
        print(f"   Average RL_Ensemble RMSE: {avg_rmse:.6f}")
        print(f"   Tested on {len(all_results)} time points")
        print("="*60)
    
    print("\n✅ Offline pretrain training complete!")


if __name__ == '__main__':
    main()
