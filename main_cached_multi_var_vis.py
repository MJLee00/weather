#!/usr/bin/env python
# main_cached_multi_var_vis.py
"""
多变量缓存版本的主入口文件 - 带可视化

此版本:
1. 不加载预训练模型，直接使用已缓存的预测结果
2. 一个模型同时学习所有变量的组合权重 (16个权重 = 4变量 × 4模型)
3. 实时记录和可视化训练过程

使用方法:
    python main_cached_multi_var_vis.py

配置:
    - 训练数据: 2022年1月1日 - 2022年12月31日
    - 测试数据: 2015年1月1日 - 2015年1月10日 (10天)
    - 变量: t850, z500, v925, u850
"""
import argparse
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob
import csv
import gc
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.environment_cached_multi_var import WeatherEnvCachedMultiVar
from src.agent_multi_var import DDPGAgentMultiVar
from src.config import *

# =========================================================================
# 命令行参数解析
# =========================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Variable Cached Training with Visualization")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EPISODE,
                        help=f"每个 episode 的最大步数 (default: {MAX_STEPS_PER_EPISODE})")
    parser.add_argument("--output-dir", "-o", type=str, default="./output_202602/singleinone_vts7",
                        help="输出目录 (default: ./output_202602/singleinone_vts7)")
    return parser.parse_args()

# =========================================================================
# 配置（从 src/config.py 导入统一配置）
# =========================================================================
# 本地覆盖（如需修改可在此处覆盖 config.py 中的默认值）
TRAIN_BATCH_SIZE = 64  # 训练批次大小

# 输出目录
OUTPUT_BASE_DIR = "./output_202602/singleinone_vts7_v2"
PLOT_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "plots")
EVAL_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "eval_results")
MODELS_DIR = os.path.join(OUTPUT_BASE_DIR, "models")
BEST_MODEL_DIR = os.path.join(OUTPUT_BASE_DIR, "best_model")

for d in [OUTPUT_BASE_DIR, PLOT_OUTPUT_DIR, EVAL_OUTPUT_DIR, MODELS_DIR, BEST_MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS


# =========================================================================
# 训练日志记录器
# =========================================================================
class MultiVarTrainingLogger:
    """多变量训练日志记录器"""
    
    def __init__(self):
        self.episode_rewards = []
        self.episode_r_main_norms = []
        self.episode_r_rank_norms = []
        self.episode_r_gain_norms = []
        
        # 每个变量的权重历史
        self.var_weights_history = {var: [] for var in VARIABLES}  # {var: [(episode, [w0,w1,w2,w3]), ...]}
        
        self.step_rewards = []
        self.step_weights = []  # [(episode, step, weights_matrix), ...] 与 2022_vis 对齐
        self.eval_results = []  # [(episode, {var: rmse}, ensemble_rmse), ...]
        
        self.current_episode = 0
        self.current_step = 0
        self.current_episode_rewards = []
        self.current_episode_r_main = []
        self.current_episode_r_rank = []
        self.current_episode_r_gain = []
    
    def start_episode(self, episode):
        self.current_episode = episode
        self.current_step = 0
        self.current_episode_rewards = []
        self.current_episode_r_main = []
        self.current_episode_r_rank = []
        self.current_episode_r_gain = []
    
    def log_step(self, info, action):
        reward_details = info.get('reward_details', {})
        self.current_episode_rewards.append(reward_details.get('reward_total', 0))
        self.current_episode_r_main.append(reward_details.get('r_main_norm', 0))
        self.current_episode_r_rank.append(reward_details.get('r_rank_avg', 0))
        self.current_episode_r_gain.append(reward_details.get('r_gain_avg', 0))
        
        self.step_rewards.append((self.current_episode, self.current_step, reward_details))
        
        # 记录每个变量的权重
        action_matrix = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        for var_idx, var in enumerate(VARIABLES):
            self.var_weights_history[var].append((self.current_episode, action_matrix[var_idx].copy()))
        
        # 保存完整的权重矩阵（与 2022_vis 对齐）
        self.step_weights.append((self.current_episode, self.current_step, action_matrix.copy()))
        
        self.current_step += 1
    
    def end_episode(self):
        if len(self.current_episode_rewards) > 0:
            self.episode_rewards.append(np.sum(self.current_episode_rewards))
            self.episode_r_main_norms.append(np.mean(self.current_episode_r_main))
            self.episode_r_rank_norms.append(np.mean(self.current_episode_r_rank))
            self.episode_r_gain_norms.append(np.mean(self.current_episode_r_gain))
    
    def log_eval(self, episode, var_rmses, ensemble_rmse):
        self.eval_results.append((episode, var_rmses, ensemble_rmse))
    
    def get_episode_summary(self, episode_idx=-1):
        """获取指定 episode 的汇总"""
        if episode_idx < 0:
            episode_idx = len(self.episode_rewards) + episode_idx
        if episode_idx >= len(self.episode_rewards):
            return None
        
        return {
            'episode': episode_idx + 1,
            'total_reward': self.episode_rewards[episode_idx],
            'avg_r_main_norm': self.episode_r_main_norms[episode_idx],
            'avg_r_rank_norm': self.episode_r_rank_norms[episode_idx],
            'avg_r_gain_norm': self.episode_r_gain_norms[episode_idx],
        }


# =========================================================================
# GPU 显存监控器
# =========================================================================
class GPUMemoryMonitor:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.records = []
    
    def record(self, episode, stage, print_log=True):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            self.records.append({
                'episode': episode, 'stage': stage,
                'allocated_gb': allocated, 'reserved_gb': reserved
            })
            if print_log:
                print(f"[GPU Memory] Ep{episode} {stage}: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB")
            self._save_plot_silent()
    
    def _save_plot_silent(self):
        if len(self.records) < 2:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        episodes = [r['episode'] for r in self.records]
        allocated = [r['allocated_gb'] for r in self.records]
        
        ax.plot(range(len(allocated)), allocated, 'b-', linewidth=1.5, alpha=0.8)
        ax.set_xlabel('Record Index')
        ax.set_ylabel('GPU Memory Allocated (GB)')
        ax.set_title('GPU Memory Usage')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "gpu_memory_usage.png"), dpi=100)
        plt.close()


# =========================================================================
# 可视化函数
# =========================================================================
def plot_reward_curves(logger, save_path):
    """绘制 reward 曲线"""
    if len(logger.episode_rewards) < 1:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    episodes = range(1, len(logger.episode_rewards) + 1)
    
    # 总 Reward
    axes[0, 0].plot(episodes, logger.episode_rewards, 'b-', linewidth=1.5, alpha=0.8)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].grid(True, alpha=0.3)
    
    # r_main_norm
    axes[0, 1].plot(episodes, logger.episode_r_main_norms, 'g-', linewidth=1.5, alpha=0.8)
    axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('r_main_norm')
    axes[0, 1].set_title('Main Reward (sMAPE-based)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # r_rank_norm
    axes[1, 0].plot(episodes, logger.episode_r_rank_norms, 'orange', linewidth=1.5, alpha=0.8)
    axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('r_rank_avg')
    axes[1, 0].set_title('Ranking Reward (avg)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # r_gain_norm
    axes[1, 1].plot(episodes, logger.episode_r_gain_norms, 'purple', linewidth=1.5, alpha=0.8)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('r_gain_avg')
    axes[1, 1].set_title('Improvement Reward (avg)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_weight_evolution_by_var(logger, save_path):
    """绘制每个变量的权重变化"""
    if len(logger.var_weights_history[VARIABLES[0]]) < 1:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for var_idx, var in enumerate(VARIABLES):
        ax = axes[var_idx]
        
        # 取每个 episode 最后一个 step 的权重
        weights_by_ep = {}
        for ep, weights in logger.var_weights_history[var]:
            weights_by_ep[ep] = weights
        
        episodes = sorted(weights_by_ep.keys())
        for model_idx, model_name in enumerate(BASE_MODELS):
            model_weights = [weights_by_ep[ep][model_idx] for ep in episodes]
            ax.plot(episodes, model_weights, color=colors[model_idx], 
                    linewidth=1.5, alpha=0.8, label=model_name)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Weight')
        ax.set_title(f'Variable: {var}')
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Weight Evolution by Variable', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_eval_rmse_by_var(logger, save_path):
    """绘制每个变量的评估 RMSE"""
    if len(logger.eval_results) < 1:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    colors = plt.cm.tab10(np.linspace(0, 1, len(VARIABLES) + 1))
    
    for var_idx, var in enumerate(VARIABLES):
        ax = axes[var_idx]
        
        episodes = [e for e, _, _ in logger.eval_results]
        rmses = [var_rmses.get(var, 0) for _, var_rmses, _ in logger.eval_results]
        ensemble_rmses = [ens_rmse for _, _, ens_rmse in logger.eval_results]
        
        ax.plot(episodes, rmses, 'b-o', markersize=4, linewidth=1.5, alpha=0.8, label=f'{var}')
        ax.plot(episodes, ensemble_rmses, 'k--s', markersize=4, linewidth=1.5, alpha=0.6, label='Ensemble')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('RMSE')
        ax.set_title(f'Variable: {var}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Evaluation RMSE by Variable', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_training_log_csv(logger, save_dir):
    """保存训练日志到 CSV"""
    csv_path = os.path.join(save_dir, "training_log.csv")
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Episode', 'Total_Reward', 'r_main_norm', 'r_rank_avg', 'r_gain_avg']
        writer.writerow(header)
        
        for i in range(len(logger.episode_rewards)):
            writer.writerow([
                i + 1,
                f"{logger.episode_rewards[i]:.6f}",
                f"{logger.episode_r_main_norms[i]:.6f}",
                f"{logger.episode_r_rank_norms[i]:.6f}",
                f"{logger.episode_r_gain_norms[i]:.6f}"
            ])
    print(f"📄 Training log saved to: {csv_path}")


def plot_all_reward_components(logger, save_path):
    """在同一图中绘制所有 reward 组成部分"""
    if len(logger.episode_rewards) < 1:
        print("⚠️ Not enough data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(14, 8))
    episodes = range(1, len(logger.episode_rewards) + 1)
    
    ax.plot(episodes, logger.episode_r_main_norms, 'g-', linewidth=1.5, 
            alpha=0.8, label='r_main_norm (sMAPE)')
    ax.plot(episodes, logger.episode_r_rank_norms, 'orange', linewidth=1.5, 
            alpha=0.8, label='r_rank_avg (Ranking)')
    ax.plot(episodes, logger.episode_r_gain_norms, 'purple', linewidth=1.5, 
            alpha=0.8, label='r_gain_avg (Improvement)')
    
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward Component Value (avg)', fontsize=12)
    ax.set_title('Reward Components During Training', fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Reward components plot saved to: {save_path}")


def plot_episode_steps_multi_var(logger, episode, save_dir):
    """绘制指定 episode 内每个 step 的详细数据（多变量版）"""
    step_data = [(s, r) for (e, s, r) in logger.step_rewards if e == episode]
    weight_data = [(s, w) for (e, s, w) in logger.step_weights if e == episode]
    
    if len(step_data) == 0:
        print(f"⚠️ No step data found for episode {episode}")
        return
    
    steps = [s for s, _ in step_data]
    rewards_total = [r.get('reward_total', 0) for _, r in step_data]
    r_main = [r.get('r_main_norm', 0) for _, r in step_data]
    r_rank = [r.get('r_rank_avg', 0) for _, r in step_data]
    r_gain = [r.get('r_gain_avg', 0) for _, r in step_data]
    
    # 创建 3x2 子图
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle(f'Episode {episode} - Step-by-Step Details (Multi-Variable)', fontsize=16, fontweight='bold')
    
    # 子图1: 总 Reward
    ax1 = axes[0, 0]
    ax1.plot(steps, rewards_total, 'b-o', markersize=4, linewidth=1.5, alpha=0.8)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax1.set_xlabel('Step', fontsize=11)
    ax1.set_ylabel('Total Reward', fontsize=11)
    ax1.set_title('Total Reward per Step', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # 子图2: Reward 组成部分
    ax2 = axes[0, 1]
    ax2.plot(steps, r_main, 'g-', linewidth=1.5, alpha=0.8, label='r_main_norm')
    ax2.plot(steps, r_rank, 'orange', linewidth=1.5, alpha=0.8, label='r_rank_avg')
    ax2.plot(steps, r_gain, 'purple', linewidth=1.5, alpha=0.8, label='r_gain_avg')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax2.set_xlabel('Step', fontsize=11)
    ax2.set_ylabel('Reward Component', fontsize=11)
    ax2.set_title('Reward Components per Step', fontsize=12)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 子图3-6: 每个变量的权重变化
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for var_idx, var in enumerate(VARIABLES[:4]):  # 最多显示 4 个变量
        if var_idx < 2:
            ax = axes[1, var_idx]
        else:
            ax = axes[2, var_idx - 2]
        
        # 提取该变量的权重
        var_weights = {name: [] for name in BASE_MODELS}
        for _, w_matrix in weight_data:
            for model_idx, name in enumerate(BASE_MODELS):
                var_weights[name].append(w_matrix[var_idx, model_idx])
        
        for model_idx, name in enumerate(BASE_MODELS):
            ax.plot(steps[:len(var_weights[name])], var_weights[name], 
                     color=colors[model_idx % len(colors)], linewidth=1.5, alpha=0.8, label=name)
        
        ax.set_xlabel('Step', fontsize=11)
        ax.set_ylabel('Weight', fontsize=11)
        ax.set_title(f'Weights for {var}', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    episode_dir = os.path.join(save_dir, "episode_steps")
    os.makedirs(episode_dir, exist_ok=True)
    save_path = os.path.join(episode_dir, f"episode_{episode}_steps.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Episode {episode} step details saved to: {save_path}")


def plot_recent_episodes_steps_multi_var(logger, save_dir, num_recent=5):
    """绘制最近几个 episode 的 step 级别数据对比（多变量版）"""
    if len(logger.episode_rewards) == 0:
        print("⚠️ No episode data to plot")
        return
    
    total_episodes = len(logger.episode_rewards)
    recent_episodes = list(range(max(1, total_episodes - num_recent + 1), total_episodes + 1))
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Recent {len(recent_episodes)} Episodes - Step Comparison', fontsize=16, fontweight='bold')
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(recent_episodes)))
    
    for idx, ep in enumerate(recent_episodes):
        step_data = [(s, r) for (e, s, r) in logger.step_rewards if e == ep]
        weight_data = [(s, w) for (e, s, w) in logger.step_weights if e == ep]
        
        if len(step_data) == 0:
            continue
        
        steps = [s for s, _ in step_data]
        rewards = [r.get('reward_total', 0) for _, r in step_data]
        cumsum_rewards = np.cumsum(rewards)
        
        # 子图1: 每个 step 的 reward
        axes[0, 0].plot(steps, rewards, color=colors[idx], 
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
        
        # 子图2: 累积 reward
        axes[0, 1].plot(steps, cumsum_rewards, color=colors[idx],
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
        
        # 子图3: 第一个变量的第一个模型权重
        if len(weight_data) > 0:
            first_var_first_model_weights = [w[0, 0] for _, w in weight_data]
            axes[1, 0].plot(steps[:len(first_var_first_model_weights)], first_var_first_model_weights, 
                           color=colors[idx], linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
        
        # 子图4: r_gain_avg
        r_gain = [r.get('r_gain_avg', 0) for _, r in step_data]
        axes[1, 1].plot(steps, r_gain, color=colors[idx],
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
    
    axes[0, 0].set_xlabel('Step', fontsize=11)
    axes[0, 0].set_ylabel('Reward', fontsize=11)
    axes[0, 0].set_title('Step Reward', fontsize=12)
    axes[0, 0].legend(loc='upper right', fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    axes[0, 1].set_xlabel('Step', fontsize=11)
    axes[0, 1].set_ylabel('Cumulative Reward', fontsize=11)
    axes[0, 1].set_title('Cumulative Reward', fontsize=12)
    axes[0, 1].legend(loc='upper left', fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Step', fontsize=11)
    axes[1, 0].set_ylabel(f'{VARIABLES[0]}-{BASE_MODELS[0]} Weight', fontsize=11)
    axes[1, 0].set_title(f'{VARIABLES[0]}-{BASE_MODELS[0]} Weight per Step', fontsize=12)
    axes[1, 0].legend(loc='upper right', fontsize=8)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Step', fontsize=11)
    axes[1, 1].set_ylabel('r_gain_avg', fontsize=11)
    axes[1, 1].set_title('Improvement Reward (r_gain_avg)', fontsize=12)
    axes[1, 1].legend(loc='upper right', fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, "recent_episodes_steps.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Recent episodes step comparison saved to: {save_path}")


def save_step_level_csv_multi_var(logger, save_dir):
    """保存每个 step 的详细数据到 CSV（多变量版）"""
    csv_path = os.path.join(save_dir, "step_level_log.csv")
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        # 生成表头：Episode, Step, Reward_Total, r_main_norm, r_rank_avg, r_gain_avg, Weight_var_model...
        header = ['Episode', 'Step', 'Reward_Total', 'r_main_norm', 'r_rank_avg', 'r_gain_avg']
        for var in VARIABLES:
            for model in BASE_MODELS:
                header.append(f'Weight_{var}_{model}')
        writer.writerow(header)
        
        reward_dict = {(e, s): r for e, s, r in logger.step_rewards}
        weight_dict = {(e, s): w for e, s, w in logger.step_weights}
        
        all_keys = sorted(set(reward_dict.keys()) | set(weight_dict.keys()))
        
        for (ep, step) in all_keys:
            r = reward_dict.get((ep, step), {})
            w = weight_dict.get((ep, step), None)
            
            row = [
                ep, step,
                f"{r.get('reward_total', 0):.6f}",
                f"{r.get('r_main_norm', 0):.6f}",
                f"{r.get('r_rank_avg', 0):.6f}",
                f"{r.get('r_gain_avg', 0):.6f}",
            ]
            
            if w is not None:
                for var_idx in range(NUM_VARIABLES):
                    for model_idx in range(NUM_BASE_MODELS):
                        row.append(f"{w[var_idx, model_idx]:.6f}")
            else:
                for _ in range(NUM_VARIABLES * NUM_BASE_MODELS):
                    row.append("0.000000")
            
            writer.writerow(row)
    
    print(f"📄 Step-level log saved to: {csv_path}")


# =========================================================================
# 静默缓存加载函数
# =========================================================================
def load_cached_weather_silent(time, variables):
    from src.environment_cached import _get_weather_cache_path
    cache_path = _get_weather_cache_path(time, variables)
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached['weather_data'], cached['coords'].item()
    return None, None


def load_cached_prediction_silent(model_name, start_time):
    from src.environment_cached import _get_cache_path
    cache_path = _get_cache_path(model_name, start_time)
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return None


def get_ground_truth_silent(start_time):
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        gt_list.append(cached_weather)
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


# =========================================================================
# 评估函数
# =========================================================================
def evaluate_multi_var(agent, test_time, device):
    """评估多变量模型"""
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 获取历史数据
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        raise RuntimeError(f"Weather cache not found for {historical_time}")
    
    # 获取历史 GT
    historical_gt = get_ground_truth_silent(historical_time)
    
    # 计算历史 RMSE (16个值: 4变量 × 4模型)
    individual_rmses = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
    for model_idx, name in enumerate(BASE_MODELS):
        historical_f = load_cached_prediction_silent(name, historical_time)
        if historical_f is None:
            raise RuntimeError(f"Cache not found for {name} at {historical_time}")
        if historical_f.shape[1] != PREDICT_TIME:
            historical_f = historical_f[:, :PREDICT_TIME, :, :, :]
        
        for var_idx in range(NUM_VARIABLES):
            idx = var_idx * NUM_BASE_MODELS + model_idx
            rmse = np.sqrt(np.mean((historical_f[:, :, var_idx] - historical_gt[:, :, var_idx])**2))
            individual_rmses[idx] = rmse
        del historical_f
    
    del historical_gt
    
    # 生成权重 (16个)
    weather_tensor = torch.from_numpy(historical_weather)
    # 处理形状
    if weather_tensor.dim() > 4:
        weather_tensor = weather_tensor.squeeze(0).squeeze(0)
    elif weather_tensor.dim() == 4:
        weather_tensor = weather_tensor.squeeze(0)
    
    state = {
        'weather_data': weather_tensor,
        'model_mses': individual_rmses
    }
    weights = agent.select_action(state, add_noise=False)  # (16,)
    weights_matrix = weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)  # (4, 4)
    
    del weather_tensor, historical_weather
    
    # 计算当前 RMSE
    current_gt = get_ground_truth_silent(test_time)
    
    var_rmses = {}
    ensemble_forecast = np.zeros_like(current_gt)
    
    for model_idx, name in enumerate(BASE_MODELS):
        current_f = load_cached_prediction_silent(name, test_time)
        if current_f is None:
            raise RuntimeError(f"Cache not found for {name} at {test_time}")
        if current_f.shape[1] != PREDICT_TIME:
            current_f = current_f[:, :PREDICT_TIME, :, :, :]
        
        # 按变量加权
        for var_idx in range(NUM_VARIABLES):
            ensemble_forecast[:, :, var_idx] += weights_matrix[var_idx, model_idx] * current_f[:, :, var_idx]
        
        del current_f
    
    # 计算每个变量的 RMSE
    var_rmses_list = []
    for var_idx, var in enumerate(VARIABLES):
        var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx] - current_gt[:, :, var_idx])**2))
        var_rmses[var] = var_rmse
        var_rmses_list.append(var_rmse)
    
    # 整体 RMSE（直接对所有数据点计算）
    overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
    # 变量平均 RMSE（先对每个变量算 RMSE，再取平均）- 与 2022_vis 对齐
    var_avg_rmse = np.mean(var_rmses_list)
    
    del ensemble_forecast, current_gt
    gc.collect()
    
    # 返回两种 RMSE
    return var_rmses, overall_rmse, var_avg_rmse, weights


def save_eval_results_multi_var(episode, test_time, var_rmses, overall_rmse, var_avg_rmse, weights):
    """保存多变量评估结果到 CSV（逐时间点追加）- 与 2022_vis 格式对齐"""
    csv_path = os.path.join(EVAL_OUTPUT_DIR, "eval_results.csv")
    is_new = not os.path.exists(csv_path)
    
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            header = ["Episode", "TestTime"] + [f"RMSE_{var}" for var in VARIABLES] + \
                     ["RMSE_Overall", "RMSE_VarAvg"] + \
                     [f"Weight_{var}_{model}" for var in VARIABLES for model in BASE_MODELS]
            writer.writerow(header)
        
        row = [episode, test_time.strftime("%Y%m%d%H")]
        for var in VARIABLES:
            row.append(f"{var_rmses.get(var, 0):.6f}")
        row.append(f"{overall_rmse:.6f}")
        row.append(f"{var_avg_rmse:.6f}")
        
        weights_matrix = weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        for var_idx in range(NUM_VARIABLES):
            for model_idx in range(NUM_BASE_MODELS):
                row.append(f"{weights_matrix[var_idx, model_idx]:.6f}")
        
        writer.writerow(row)


def save_eval_summary_multi_var(episode, avg_var_rmses, avg_overall_rmse, avg_var_avg_rmse):
    """保存多变量评估汇总结果 - 与 2022_vis 格式对齐"""
    csv_path = os.path.join(EVAL_OUTPUT_DIR, "eval_summary.csv")
    is_new = not os.path.exists(csv_path)
    
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            header = ["Episode"] + [f"Avg_RMSE_{var}" for var in VARIABLES] + \
                     ["Avg_RMSE_Overall", "Avg_RMSE_VarAvg"]
            writer.writerow(header)
        
        row = [episode]
        for var in VARIABLES:
            row.append(f"{avg_var_rmses.get(var, 0):.6f}")
        row.append(f"{avg_overall_rmse:.6f}")
        row.append(f"{avg_var_avg_rmse:.6f}")
        
        writer.writerow(row)


# =========================================================================
# 主训练函数
# =========================================================================
def train_multi_var_vis(max_steps_per_episode=None, output_dir=None):
    """多变量训练主函数（带可视化）"""
    global PLOT_OUTPUT_DIR, EVAL_OUTPUT_DIR, MODELS_DIR, BEST_MODEL_DIR
    
    # 使用命令行参数或默认值
    if max_steps_per_episode is None:
        max_steps_per_episode = MAX_STEPS_PER_EPISODE
    if output_dir is None:
        output_dir = OUTPUT_BASE_DIR
    
    # 设置输出目录（覆盖全局变量）
    PLOT_OUTPUT_DIR = os.path.join(output_dir, "plots")
    EVAL_OUTPUT_DIR = os.path.join(output_dir, "eval_results")
    MODELS_DIR = os.path.join(output_dir, "models")
    BEST_MODEL_DIR = os.path.join(output_dir, "best_model")
    for d in [output_dir, PLOT_OUTPUT_DIR, EVAL_OUTPUT_DIR, MODELS_DIR, BEST_MODEL_DIR]:
        os.makedirs(d, exist_ok=True)
    
    print(f"{'='*60}")
    print(f"🌤️  Multi-Variable Training (Visualization Mode)")
    print(f"{'='*60}")
    print(f"Variables: {VARIABLES}")
    print(f"Total Weights: {TOTAL_WEIGHTS} ({NUM_VARIABLES} vars × {NUM_BASE_MODELS} models)")
    print(f"Training: {TRAIN_START_DATE.date()} to {TRAIN_END_DATE.date()}")
    print(f"Test: {len(TEST_TIMES)} time points")
    print(f"Max steps per episode: {max_steps_per_episode}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # 创建日志记录器和显存监控器
    logger = MultiVarTrainingLogger()
    gpu_monitor = GPUMemoryMonitor(PLOT_OUTPUT_DIR)
    
    # 创建环境和智能体
    env = WeatherEnvCachedMultiVar(
        start_date=TRAIN_START_DATE,
        end_date=TRAIN_END_DATE
    )
    # replay buffer 保存到实验目录下
    buffer_cache_dir = os.path.join(output_dir, "replay_buffer")
    agent = DDPGAgentMultiVar(use_disk_buffer=True, buffer_cache_dir=buffer_cache_dir)
    agent.replay_buffer.batch_size = TRAIN_BATCH_SIZE
    
    best_rmse = float('inf')
    best_episode = 0
    scores_window = deque(maxlen=100)
    
    # 断点续训
    start_episode = 1
    # ... (类似其他版本的断点续训逻辑)
    
    for i_episode in range(start_episode, NUM_TRAINING_EPISODES + 1):
        gpu_monitor.record(i_episode, 'train_start', print_log=(i_episode % 10 == 1))
        logger.start_episode(i_episode)
        
        state, info = env.reset()
        episode_reward = 0
        
        for t in range(max_steps_per_episode):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            logger.log_step(info, action)
            
            agent.step(state, action, reward, next_state, terminated or truncated)
            state = next_state
            episode_reward += reward

            # 定期释放 CUDA 缓存，防止显存碎片化累积
            if t % 10 == 9:
                torch.cuda.empty_cache()
            
            if terminated or truncated:
                break
        
        logger.end_episode()
        gpu_monitor.record(i_episode, 'train_end', print_log=(i_episode % 10 == 1))
        
        scores_window.append(episode_reward)
        
        # 打印进度
        action_matrix = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        print(f"\rEpisode {i_episode} | Score: {episode_reward:.2f} | Avg100: {np.mean(scores_window):.2f}", end="")
        
        # 更新模型
        if i_episode % UPDATE_INTERVAL == 0:
            if len(agent.replay_buffer) >= TRAIN_BATCH_SIZE:
                for _ in range(UPDATE_EPOCHS):
                    agent.update_model()
                torch.cuda.empty_cache()
                gc.collect()
            print()
        
        # 绘图
        if i_episode % PLOT_INTERVAL == 0:
            print(f"\n{'='*60}")
            print(f"📊 Episode {i_episode}: Generating plots and summary...")
            print(f"{'='*60}")
            
            # 打印最近 PLOT_INTERVAL 个 episode 的汇总
            summary = logger.get_episode_summary(-1)
            if summary:
                print(f"📈 Episode {i_episode} summary:")
                print(f"   Total Reward: {summary['total_reward']:.3f}")
                print(f"   r_main_norm: {summary['avg_r_main_norm']:.3f}")
                print(f"   r_rank_avg: {summary['avg_r_rank_norm']:.3f}")
                print(f"   r_gain_avg: {summary['avg_r_gain_norm']:.3f}")
            
            try:
                plot_reward_curves(logger, os.path.join(PLOT_OUTPUT_DIR, "reward_curves.png"))
                plot_weight_evolution_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "weight_evolution.png"))
                plot_all_reward_components(logger, os.path.join(PLOT_OUTPUT_DIR, "reward_components.png"))
                save_training_log_csv(logger, PLOT_OUTPUT_DIR)
                
                # 绘制 step 级别的详细图表
                plot_episode_steps_multi_var(logger, i_episode, PLOT_OUTPUT_DIR)
                plot_recent_episodes_steps_multi_var(logger, PLOT_OUTPUT_DIR, num_recent=5)
                save_step_level_csv_multi_var(logger, PLOT_OUTPUT_DIR)
                
                print(f"✅ All plots saved to: {PLOT_OUTPUT_DIR}")
            except Exception as e:
                import traceback
                print(f"⚠️ Failed to update plots: {e}")
                traceback.print_exc()
            print(f"{'='*60}\n")
        
        # 评估
        if i_episode % TEST_INTERVAL == 0:
            print(f"\n{'='*40}")
            print(f"🧪 Evaluating at episode {i_episode}...")
            gpu_monitor.record(i_episode, 'eval_start', print_log=True)
            
            all_var_rmses = []
            all_overall_rmses = []
            all_var_avg_rmses = []
            
            for test_time in TEST_TIMES:
                try:
                    var_rmses, overall_rmse, var_avg_rmse, weights = evaluate_multi_var(agent, test_time, device)
                    all_var_rmses.append(var_rmses)
                    all_overall_rmses.append(overall_rmse)
                    all_var_avg_rmses.append(var_avg_rmse)
                    save_eval_results_multi_var(i_episode, test_time, var_rmses, overall_rmse, var_avg_rmse, weights)
                except Exception as e:
                    print(f"⚠️ Eval failed for {test_time}: {e}")
            
            if len(all_overall_rmses) > 0:
                avg_overall_rmse = np.mean(all_overall_rmses)
                avg_var_avg_rmse = np.mean(all_var_avg_rmses)  # 与 2022_vis 一致的主要指标
                avg_var_rmses = {var: np.mean([r[var] for r in all_var_rmses]) for var in VARIABLES}
                
                logger.log_eval(i_episode, avg_var_rmses, avg_var_avg_rmse)
                save_eval_summary_multi_var(i_episode, avg_var_rmses, avg_overall_rmse, avg_var_avg_rmse)
                
                print(f"Avg RMSE (Overall): {avg_overall_rmse:.6f}")
                print(f"Avg RMSE (Var Avg): {avg_var_avg_rmse:.6f} (主要指标)")
                for var in VARIABLES:
                    print(f"   {var}: {avg_var_rmses[var]:.6f}")
                
                # 使用 var_avg_rmse 作为主要指标（与 2022_vis 对齐）
                if avg_var_avg_rmse < best_rmse:
                    best_rmse = avg_var_avg_rmse
                    best_episode = i_episode
                    agent.save(BEST_MODEL_DIR, "best")
                    print(f"🏆 New best! Episode {i_episode}, RMSE (VarAvg) {best_rmse:.6f}")
                
                # 更新评估图
                plot_eval_rmse_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "eval_rmse.png"))
            
            gpu_monitor.record(i_episode, 'eval_end', print_log=True)
            print(f"{'='*40}\n")
        
        # 保存模型
        if i_episode % 10 == 0:
            agent.save(MODELS_DIR, i_episode)
    
    env.close()
    
    # 最终绘图
    print("\n" + "="*60)
    print("📊 Generating final plots...")
    print("="*60)
    try:
        plot_reward_curves(logger, os.path.join(PLOT_OUTPUT_DIR, "final_reward_curves.png"))
        plot_weight_evolution_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "final_weight_evolution.png"))
        plot_eval_rmse_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "final_eval_rmse.png"))
        plot_all_reward_components(logger, os.path.join(PLOT_OUTPUT_DIR, "final_reward_components.png"))
        save_training_log_csv(logger, PLOT_OUTPUT_DIR)
        
        # 保存最终的 step 级别数据
        plot_recent_episodes_steps_multi_var(logger, PLOT_OUTPUT_DIR, num_recent=10)
        save_step_level_csv_multi_var(logger, PLOT_OUTPUT_DIR)
        
        print(f"✅ All final plots saved to: {PLOT_OUTPUT_DIR}")
    except Exception as e:
        print(f"⚠️ Failed to generate final plots: {e}")
    
    print("\n" + "="*60)
    print("✅ Training complete!")
    print(f"🏆 Best model: Episode {best_episode}, RMSE {best_rmse:.6f}")
    print(f"📊 Plots saved to: {PLOT_OUTPUT_DIR}")
    print("="*60)


if __name__ == '__main__':
    args = parse_args()
    train_multi_var_vis(max_steps_per_episode=args.max_steps, output_dir=args.output_dir)

