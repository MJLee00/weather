# main_cached_2022_vis.py
"""
可视化增强版 - 2022年全年训练，带有 reward 和权重可视化

功能:
    - 训练和评估时同时打印 reward（总体和各部分）
    - 打印各模型权重
    - 将 reward 曲线和权重变化画成图保存

配置:
    - 训练数据: 2022年1月1日 - 2022年12月31日
    - 测试数据: 2015年1月1日 - 2015年1月10日

使用方法:
    python main_cached_2022_vis.py
"""
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob
import csv
import importlib
import gc
import time as _time
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端

import argparse

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.environment_cached_vis import WeatherEnvCachedVis
from src.environment_cached import (
    load_cached_weather,
    load_cached_prediction
)
from src.environment import save_weather_cache, save_prediction_cache
from src.agent import DDPGAgent
from src.config import *

# =========================================================================
# 命令行参数解析
# =========================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="2022 Cached Training with Visualization")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EPISODE,
                        help=f"每个 episode 的最大步数 (default: {MAX_STEPS_PER_EPISODE})")
    parser.add_argument("--output-dir", "-o", type=str, default="./output_202602/orig_vts7",
                        help="输出目录 (default: ./output_202602/orig_vts7)")
    return parser.parse_args()

# =========================================================================
# 本地配置覆盖（可在此处覆盖 config.py 中的默认值）
# =========================================================================
TRAIN_BATCH_SIZE = 64  # 训练批次大小

# 输出目录
OUTPUT_BASE_DIR = "./output_202602/orig_vts7"
EVAL_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "eval_results")
PLOT_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "plots")
MODELS_DIR = os.path.join(OUTPUT_BASE_DIR, "models")
BEST_MODEL_DIR = os.path.join(OUTPUT_BASE_DIR, "best_model")

# 如果缓存都已存在，跳过 prefetch（避免加载大模型）
SKIP_PREFETCH_IF_CACHE_EXISTS = True

# 是否打印详细的显存监控信息
DEBUG_GPU_MEMORY = True


class GPUMemoryMonitor:
    """GPU 显存监控器，记录并可视化显存使用情况"""
    
    def __init__(self, output_dir=PLOT_OUTPUT_DIR, auto_plot_interval=1):
        self.output_dir = output_dir
        self.records = []  # [(episode, stage, allocated_gb, reserved_gb), ...]
        self.auto_plot_interval = auto_plot_interval  # 每隔多少次记录自动更新图表
        self.record_count = 0
        
    def record(self, episode, stage, print_log=True, auto_plot=True):
        """记录当前显存状态，并自动更新图表"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            self.records.append({
                'episode': episode,
                'stage': stage,
                'allocated_gb': allocated,
                'reserved_gb': reserved
            })
            self.record_count += 1
            
            if print_log:
                print(f"[GPU Memory] Ep{episode} {stage}: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB")
            
            # 自动更新图表（每隔 auto_plot_interval 次记录）
            if auto_plot and self.record_count % self.auto_plot_interval == 0:
                try:
                    self._plot_memory_usage_silent()
                    self._save_csv_silent()
                except Exception as e:
                    pass  # 静默失败，不影响训练
            
            return allocated, reserved
        return 0, 0
    
    def _plot_memory_usage_silent(self):
        """静默绘制显存使用曲线图（不打印日志）"""
        if not self.records:
            return
        
        import matplotlib
        matplotlib.use('Agg')  # 确保使用非交互式后端
        import matplotlib.pyplot as plt
        
        # 按 stage 分组
        stages = ['train_start', 'train_end', 'eval_start', 'eval_end']
        stage_data = {s: {'episodes': [], 'allocated': [], 'reserved': []} for s in stages}
        
        for r in self.records:
            stage = r['stage']
            if stage in stage_data:
                stage_data[stage]['episodes'].append(r['episode'])
                stage_data[stage]['allocated'].append(r['allocated_gb'])
                stage_data[stage]['reserved'].append(r['reserved_gb'])
        
        # 创建图表
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # 图1：Allocated Memory
        ax1 = axes[0]
        colors = {'train_start': 'blue', 'train_end': 'cyan', 'eval_start': 'red', 'eval_end': 'orange'}
        markers = {'train_start': 'o', 'train_end': 's', 'eval_start': '^', 'eval_end': 'v'}
        
        for stage in stages:
            if stage_data[stage]['episodes']:
                ax1.plot(stage_data[stage]['episodes'], stage_data[stage]['allocated'],
                        marker=markers[stage], color=colors[stage], label=stage, 
                        linewidth=1.5, markersize=4, alpha=0.8)
        
        ax1.set_xlabel('Episode', fontsize=12)
        ax1.set_ylabel('GPU Memory Allocated (GB)', fontsize=12)
        ax1.set_title('GPU Memory Allocated During Training (Live Update)', fontsize=14)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(bottom=0)
        
        # 图2：Reserved Memory
        ax2 = axes[1]
        for stage in stages:
            if stage_data[stage]['episodes']:
                ax2.plot(stage_data[stage]['episodes'], stage_data[stage]['reserved'],
                        marker=markers[stage], color=colors[stage], label=stage,
                        linewidth=1.5, markersize=4, alpha=0.8)
        
        ax2.set_xlabel('Episode', fontsize=12)
        ax2.set_ylabel('GPU Memory Reserved (GB)', fontsize=12)
        ax2.set_title('GPU Memory Reserved During Training (Live Update)', fontsize=14)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(bottom=0)
        
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, "gpu_memory_usage.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')  # 使用较低的 dpi 加快保存速度
        plt.close(fig)
    
    def _save_csv_silent(self):
        """静默保存显存记录到 CSV"""
        if not self.records:
            return
        
        save_path = os.path.join(self.output_dir, "gpu_memory_log.csv")
        import csv
        with open(save_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['episode', 'stage', 'allocated_gb', 'reserved_gb'])
            writer.writeheader()
            writer.writerows(self.records)
    
    def plot_memory_usage(self, save_path=None):
        """绘制显存使用曲线图"""
        if not self.records:
            print("⚠️ No GPU memory records to plot")
            return
        
        import matplotlib.pyplot as plt
        
        # 按 stage 分组
        stages = ['train_start', 'train_end', 'eval_start', 'eval_end']
        stage_data = {s: {'episodes': [], 'allocated': [], 'reserved': []} for s in stages}
        
        for r in self.records:
            stage = r['stage']
            if stage in stage_data:
                stage_data[stage]['episodes'].append(r['episode'])
                stage_data[stage]['allocated'].append(r['allocated_gb'])
                stage_data[stage]['reserved'].append(r['reserved_gb'])
        
        # 创建图表
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # 图1：Allocated Memory
        ax1 = axes[0]
        colors = {'train_start': 'blue', 'train_end': 'cyan', 'eval_start': 'red', 'eval_end': 'orange'}
        markers = {'train_start': 'o', 'train_end': 's', 'eval_start': '^', 'eval_end': 'v'}
        
        for stage in stages:
            if stage_data[stage]['episodes']:
                ax1.plot(stage_data[stage]['episodes'], stage_data[stage]['allocated'],
                        marker=markers[stage], color=colors[stage], label=stage, 
                        linewidth=1.5, markersize=4, alpha=0.8)
        
        ax1.set_xlabel('Episode', fontsize=12)
        ax1.set_ylabel('GPU Memory Allocated (GB)', fontsize=12)
        ax1.set_title('GPU Memory Allocated During Training', fontsize=14)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(bottom=0)
        
        # 图2：Reserved Memory
        ax2 = axes[1]
        for stage in stages:
            if stage_data[stage]['episodes']:
                ax2.plot(stage_data[stage]['episodes'], stage_data[stage]['reserved'],
                        marker=markers[stage], color=colors[stage], label=stage,
                        linewidth=1.5, markersize=4, alpha=0.8)
        
        ax2.set_xlabel('Episode', fontsize=12)
        ax2.set_ylabel('GPU Memory Reserved (GB)', fontsize=12)
        ax2.set_title('GPU Memory Reserved During Training', fontsize=14)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(bottom=0)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, "gpu_memory_usage.png")
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📊 GPU memory plot saved to: {save_path}")
    
    def save_csv(self, save_path=None):
        """保存显存记录到 CSV"""
        if not self.records:
            return
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, "gpu_memory_log.csv")
        
        import csv
        with open(save_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['episode', 'stage', 'allocated_gb', 'reserved_gb'])
            writer.writeheader()
            writer.writerows(self.records)
        print(f"📄 GPU memory log saved to: {save_path}")


# 全局显存监控器
gpu_monitor = None


def print_gpu_memory(tag=""):
    """打印当前 GPU 显存使用情况（兼容旧代码）"""
    if DEBUG_GPU_MEMORY and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"[GPU Memory] {tag}: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB")

os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)


# =========================================================================
# 训练历史记录器
# =========================================================================
class TrainingLogger:
    """记录训练过程中的 reward、权重等信息，用于可视化"""
    
    def __init__(self):
        # 每个 episode 的汇总信息
        self.episode_rewards = []  # 每个 episode 的总 reward
        self.episode_r_main_norms = []
        self.episode_r_rank_norms = []
        self.episode_r_gain_norms = []
        
        # 每个 step 的详细信息
        self.step_weights = []  # [(episode, step, {model: weight}), ...]
        self.step_rewards = []  # [(episode, step, reward_details), ...]
        
        # 当前 episode 的累积
        self.current_episode = 0
        self.current_step = 0
        self.current_episode_rewards = []
        self.current_episode_r_main = []
        self.current_episode_r_rank = []
        self.current_episode_r_gain = []
        self.current_episode_weights = []
        
        # 评估结果
        self.eval_results = []  # [(episode, avg_rmse, weights_dict), ...]
    
    def start_episode(self, episode):
        """开始新的 episode"""
        self.current_episode = episode
        self.current_step = 0
        self.current_episode_rewards = []
        self.current_episode_r_main = []
        self.current_episode_r_rank = []
        self.current_episode_r_gain = []
        self.current_episode_weights = []
    
    def log_step(self, info, action):
        """记录每个 step 的信息"""
        reward_details = info.get('reward_details', {})
        
        self.current_episode_rewards.append(reward_details.get('reward_total', 0))
        self.current_episode_r_main.append(reward_details.get('r_main_norm', 0))
        self.current_episode_r_rank.append(reward_details.get('r_rank_norm', 0))
        self.current_episode_r_gain.append(reward_details.get('r_gain_norm', 0))
        
        # 记录权重
        weights_dict = {name: action[i] for i, name in enumerate(BASE_MODELS)}
        self.current_episode_weights.append(weights_dict)
        
        self.step_weights.append((self.current_episode, self.current_step, weights_dict))
        self.step_rewards.append((self.current_episode, self.current_step, reward_details))
        
        self.current_step += 1
    
    def end_episode(self):
        """结束 episode，汇总统计"""
        if len(self.current_episode_rewards) > 0:
            self.episode_rewards.append(np.sum(self.current_episode_rewards))
            self.episode_r_main_norms.append(np.mean(self.current_episode_r_main))
            self.episode_r_rank_norms.append(np.mean(self.current_episode_r_rank))
            self.episode_r_gain_norms.append(np.mean(self.current_episode_r_gain))
    
    def log_eval(self, episode, avg_rmse, weights_dict):
        """记录评估结果"""
        self.eval_results.append((episode, avg_rmse, weights_dict))
    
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


def plot_reward_curves(logger, save_path):
    """绘制 reward 曲线图"""
    if len(logger.episode_rewards) < 1:
        print("⚠️ Not enough data to plot reward curves")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    episodes = range(1, len(logger.episode_rewards) + 1)
    
    # 1. 总 Reward 曲线
    ax = axes[0, 0]
    ax.plot(episodes, logger.episode_rewards, 'b-', linewidth=1.5, alpha=0.7, label='Episode Reward')
    # 添加滑动平均
    if len(logger.episode_rewards) >= 5:
        window = min(50, max(2, len(logger.episode_rewards) // 5))
        smoothed = np.convolve(logger.episode_rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(logger.episode_rewards) + 1), smoothed, 'r-', linewidth=2, label=f'Moving Avg ({window})')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title('Episode Total Reward')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. r_main_norm 曲线
    ax = axes[0, 1]
    ax.plot(episodes, logger.episode_r_main_norms, 'g-', linewidth=1.5, alpha=0.7, label='r_main_norm')
    ax.set_xlabel('Episode')
    ax.set_ylabel('r_main_norm (avg)')
    ax.set_title('r_main_norm (sMAPE Quantile)')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    # 3. r_rank_norm 曲线
    ax = axes[1, 0]
    ax.plot(episodes, logger.episode_r_rank_norms, 'orange', linewidth=1.5, alpha=0.7, label='r_rank_norm')
    ax.set_xlabel('Episode')
    ax.set_ylabel('r_rank_norm (avg)')
    ax.set_title('r_rank_norm (Ranking Loss)')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    # 4. r_gain_norm 曲线
    ax = axes[1, 1]
    ax.plot(episodes, logger.episode_r_gain_norms, 'purple', linewidth=1.5, alpha=0.7, label='r_gain_norm')
    ax.set_xlabel('Episode')
    ax.set_ylabel('r_gain_norm (avg)')
    ax.set_title('r_gain_norm (Ensemble Improvement)')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Reward curves saved to: {save_path}")


def plot_weight_evolution(logger, save_path):
    """绘制模型权重随 episode 变化的曲线"""
    if len(logger.step_weights) < 1:
        print("⚠️ Not enough data to plot weight evolution")
        return
    
    # 按 episode 汇总平均权重
    episode_weights = {}
    for ep, step, weights_dict in logger.step_weights:
        if ep not in episode_weights:
            episode_weights[ep] = {name: [] for name in BASE_MODELS}
        for name, w in weights_dict.items():
            episode_weights[ep][name].append(w)
    
    # 计算每个 episode 的平均权重
    episodes = sorted(episode_weights.keys())
    model_avg_weights = {name: [] for name in BASE_MODELS}
    
    for ep in episodes:
        for name in BASE_MODELS:
            if episode_weights[ep][name]:
                model_avg_weights[name].append(np.mean(episode_weights[ep][name]))
            else:
                model_avg_weights[name].append(0)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(BASE_MODELS)))
    for i, name in enumerate(BASE_MODELS):
        ax.plot(episodes, model_avg_weights[name], '-', linewidth=2, 
                color=colors[i], label=name, alpha=0.8)
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Average Weight', fontsize=12)
    ax.set_title('Model Weights Evolution During Training', fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Weight evolution plot saved to: {save_path}")


def plot_weight_distribution(logger, save_path, last_n_episodes=50):
    """绘制最近 N 个 episode 的权重分布（箱线图）"""
    if len(logger.step_weights) < 1:
        print("⚠️ Not enough data to plot weight distribution")
        return
    
    # 收集最近 N 个 episode 的权重
    recent_weights = {name: [] for name in BASE_MODELS}
    
    max_ep = max(ep for ep, _, _ in logger.step_weights)
    start_ep = max(1, max_ep - last_n_episodes + 1)
    
    for ep, step, weights_dict in logger.step_weights:
        if ep >= start_ep:
            for name, w in weights_dict.items():
                recent_weights[name].append(w)
    
    # 检查是否有足够的数据
    has_data = any(len(recent_weights[name]) > 0 for name in BASE_MODELS)
    if not has_data:
        print("⚠️ No weight data to plot distribution")
        return
    
    # 确保每个模型至少有一个数据点（用于 boxplot）
    for name in BASE_MODELS:
        if len(recent_weights[name]) == 0:
            recent_weights[name] = [0.0]
    
    # 绘制箱线图
    fig, ax = plt.subplots(figsize=(12, 6))
    
    data_to_plot = [recent_weights[name] for name in BASE_MODELS]
    bp = ax.boxplot(data_to_plot, labels=BASE_MODELS, patch_artist=True)
    
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(BASE_MODELS)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Weight', fontsize=12)
    ax.set_title(f'Weight Distribution (Last {last_n_episodes} Episodes)', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加均值点
    means = [np.mean(recent_weights[name]) if len(recent_weights[name]) > 0 else 0 for name in BASE_MODELS]
    ax.scatter(range(1, len(BASE_MODELS) + 1), means, marker='D', color='red', 
               s=50, zorder=5, label='Mean')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Weight distribution plot saved to: {save_path}")


def plot_all_reward_components(logger, save_path):
    """在同一图中绘制所有 reward 组成部分"""
    if len(logger.episode_rewards) < 1:
        print("⚠️ Not enough data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(14, 8))
    episodes = range(1, len(logger.episode_rewards) + 1)
    
    # 使用不同线型和颜色
    ax.plot(episodes, logger.episode_r_main_norms, 'g-', linewidth=1.5, 
            alpha=0.8, label='r_main_norm (sMAPE)')
    ax.plot(episodes, logger.episode_r_rank_norms, 'orange', linewidth=1.5, 
            alpha=0.8, label='r_rank_norm (Ranking)')
    ax.plot(episodes, logger.episode_r_gain_norms, 'purple', linewidth=1.5, 
            alpha=0.8, label='r_gain_norm (Improvement)')
    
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


def plot_episode_steps(logger, episode, save_dir):
    """
    绘制指定 episode 内每个 step 的详细数据
    
    参数:
        logger: TrainingLogger 实例
        episode: 要绘制的 episode 编号
        save_dir: 保存目录
    """
    # 提取该 episode 的所有 step 数据
    step_data = [(s, r) for (e, s, r) in logger.step_rewards if e == episode]
    weight_data = [(s, w) for (e, s, w) in logger.step_weights if e == episode]
    
    if len(step_data) == 0:
        print(f"⚠️ No step data found for episode {episode}")
        return
    
    steps = [s for s, _ in step_data]
    rewards_total = [r.get('reward_total', 0) for _, r in step_data]
    r_main = [r.get('r_main_norm', 0) for _, r in step_data]
    r_rank = [r.get('r_rank_norm', 0) for _, r in step_data]
    r_gain = [r.get('r_gain_norm', 0) for _, r in step_data]
    
    # 创建 2x2 子图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Episode {episode} - Step-by-Step Details', fontsize=16, fontweight='bold')
    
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
    ax2.plot(steps, r_rank, 'orange', linewidth=1.5, alpha=0.8, label='r_rank_norm')
    ax2.plot(steps, r_gain, 'purple', linewidth=1.5, alpha=0.8, label='r_gain_norm')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax2.set_xlabel('Step', fontsize=11)
    ax2.set_ylabel('Reward Component', fontsize=11)
    ax2.set_title('Reward Components per Step', fontsize=12)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 子图3: 各模型权重变化
    ax3 = axes[1, 0]
    model_weights = {name: [] for name in BASE_MODELS}
    for _, w_dict in weight_data:
        for name in BASE_MODELS:
            model_weights[name].append(w_dict.get(name, 0))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, name in enumerate(BASE_MODELS):
        ax3.plot(steps[:len(model_weights[name])], model_weights[name], 
                 color=colors[i], linewidth=1.5, alpha=0.8, label=name)
    
    ax3.set_xlabel('Step', fontsize=11)
    ax3.set_ylabel('Weight', fontsize=11)
    ax3.set_title('Model Weights per Step', fontsize=12)
    ax3.legend(loc='upper right', fontsize=9)
    ax3.set_ylim(0, 1)
    ax3.grid(True, alpha=0.3)
    
    # 子图4: 权重堆叠面积图
    ax4 = axes[1, 1]
    weights_array = np.array([list(w_dict.values()) for _, w_dict in weight_data])
    if len(weights_array) > 0:
        ax4.stackplot(steps[:len(weights_array)], weights_array.T, 
                      labels=BASE_MODELS, colors=colors, alpha=0.8)
        ax4.set_xlabel('Step', fontsize=11)
        ax4.set_ylabel('Weight (Stacked)', fontsize=11)
        ax4.set_title('Weight Distribution per Step', fontsize=12)
        ax4.legend(loc='upper right', fontsize=9)
        ax4.set_ylim(0, 1.1)
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存到子目录
    episode_dir = os.path.join(save_dir, "episode_steps")
    os.makedirs(episode_dir, exist_ok=True)
    save_path = os.path.join(episode_dir, f"episode_{episode}_steps.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Episode {episode} step details saved to: {save_path}")


def plot_recent_episodes_steps(logger, save_dir, num_recent=5):
    """
    绘制最近几个 episode 的 step 级别数据对比
    
    参数:
        logger: TrainingLogger 实例
        save_dir: 保存目录
        num_recent: 最近多少个 episode
    """
    if len(logger.episode_rewards) == 0:
        print("⚠️ No episode data to plot")
        return
    
    # 获取最近的 episode 编号
    total_episodes = len(logger.episode_rewards)
    recent_episodes = list(range(max(1, total_episodes - num_recent + 1), total_episodes + 1))
    
    # 创建图表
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
        
        # 累积 reward
        cumsum_rewards = np.cumsum(rewards)
        
        # 子图1: 每个 step 的 reward
        axes[0, 0].plot(steps, rewards, color=colors[idx], 
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
        
        # 子图2: 累积 reward
        axes[0, 1].plot(steps, cumsum_rewards, color=colors[idx],
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
        
        # 子图3: 权重变化（只显示第一个模型作为示例）
        if len(weight_data) > 0:
            first_model = BASE_MODELS[0]
            weights = [w.get(first_model, 0) for _, w in weight_data]
            axes[1, 0].plot(steps[:len(weights)], weights, color=colors[idx],
                           linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
        
        # 子图4: r_gain_norm
        r_gain = [r.get('r_gain_norm', 0) for _, r in step_data]
        axes[1, 1].plot(steps, r_gain, color=colors[idx],
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
    
    # 设置标签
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
    axes[1, 0].set_ylabel(f'{BASE_MODELS[0]} Weight', fontsize=11)
    axes[1, 0].set_title(f'{BASE_MODELS[0]} Weight per Step', fontsize=12)
    axes[1, 0].legend(loc='upper right', fontsize=8)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Step', fontsize=11)
    axes[1, 1].set_ylabel('r_gain_norm', fontsize=11)
    axes[1, 1].set_title('Improvement Reward (r_gain_norm)', fontsize=12)
    axes[1, 1].legend(loc='upper right', fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, "recent_episodes_steps.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Recent episodes step comparison saved to: {save_path}")


def save_step_level_csv(logger, save_dir):
    """保存每个 step 的详细数据到 CSV"""
    csv_path = os.path.join(save_dir, "step_level_log.csv")
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Episode', 'Step', 'Reward_Total', 'r_main_norm', 'r_rank_norm', 'r_gain_norm'] + \
                 [f'Weight_{name}' for name in BASE_MODELS]
        writer.writerow(header)
        
        # 合并 step_rewards 和 step_weights
        reward_dict = {(e, s): r for e, s, r in logger.step_rewards}
        weight_dict = {(e, s): w for e, s, w in logger.step_weights}
        
        all_keys = sorted(set(reward_dict.keys()) | set(weight_dict.keys()))
        
        for (ep, step) in all_keys:
            r = reward_dict.get((ep, step), {})
            w = weight_dict.get((ep, step), {})
            
            row = [
                ep, step,
                f"{r.get('reward_total', 0):.6f}",
                f"{r.get('r_main_norm', 0):.6f}",
                f"{r.get('r_rank_norm', 0):.6f}",
                f"{r.get('r_gain_norm', 0):.6f}",
            ]
            for name in BASE_MODELS:
                row.append(f"{w.get(name, 0):.6f}")
            writer.writerow(row)
    
    print(f"📄 Step-level log saved to: {csv_path}")


def save_training_log_csv(logger, save_path):
    """保存训练日志到 CSV"""
    csv_path = os.path.join(save_path, "training_log.csv")
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Episode', 'Total_Reward', 'Avg_r_main_norm', 'Avg_r_rank_norm', 'Avg_r_gain_norm']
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


# =========================================================================
# 辅助函数（继承自 main_cached_2022.py）
# =========================================================================

def _find_latest_episode(models_dir: str, prefix="actor_", suffix=".pth"):
    """扫描 models_dir 下的 actor_{ep}.pth，返回(max_ep 或 None)"""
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


# 全局数据源（延迟初始化）
_data_source = None
_loaded_models = {}


def _get_data_source():
    """获取或初始化数据源"""
    global _data_source
    if _data_source is None:
        _data_source = data.WB2ERA5(cache=True)
    return _data_source


def _load_model_if_needed(model_name, device):
    """按需加载模型（仅在需要时加载）"""
    global _loaded_models
    if model_name not in _loaded_models:
        print(f"⚠️ Loading model {model_name} for inference (cache miss)...")
        module = importlib.import_module("earth2studio.models.px")
        model_class = getattr(module, model_name)
        pkg = model_class.load_default_package()
        model_inst = model_class.load_model(pkg).to(device)
        model_inst.eval()
        _loaded_models[model_name] = model_inst
        print(f"✅ Model {model_name} loaded successfully")
    return _loaded_models[model_name]


def fetch_weather_with_cache(time, device):
    """获取天气数据，优先使用缓存"""
    MAX_RETRY = 100
    
    try:
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        weather_tensor = torch.from_numpy(cached_weather).to(device)
        return weather_tensor, cached_coords
    except FileNotFoundError:
        print(f"📥 Weather cache not found for {time}, downloading...")
    
    data_source = _get_data_source()
    for k in range(MAX_RETRY):
        try:
            weather, coords = data.fetch_data(
                data_source,
                np.array([time], dtype="datetime64[ns]"),
                VARIABLES,
                device=device,
            )
            
            if USE_WEATHER_CACHE:
                save_weather_cache(time, VARIABLES, weather, coords)
            
            return weather, coords
        except Exception as e:
            print(f"⚠️ WB2 fetch failed (retry {k+1}/{MAX_RETRY}): {e}")
            _time.sleep(5)
    
    raise RuntimeError(f"WB2 fetch failed after max retries for time {time}")


def fetch_weather_with_cache_cpu_silent(time):
    """获取天气数据到 CPU（静默版本，不打印日志）"""
    from src.environment_cached import _get_weather_cache_path
    cache_path = _get_weather_cache_path(time, VARIABLES)
    
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached['weather_data'], cached['coords'].item()
    
    raise RuntimeError(f"Weather cache not found for {time}. Please run prefetch first.")


def load_cached_prediction_silent(model_name, start_time):
    """
    静默加载预测缓存（不打印日志，如果不存在返回 None）
    用于 eval 场景，避免大量日志输出
    """
    from src.environment_cached import _get_cache_path
    cache_path = _get_cache_path(model_name, start_time)
    
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return None


def get_ground_truth_cpu_silent(start_time):
    """获取所有提前期的地面真值（静默版本，不打印日志）"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = fetch_weather_with_cache_cpu_silent(t)
        gt_list.append(cached_weather)
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


# 保留原版本用于其他地方
def fetch_weather_with_cache_cpu(time):
    """获取天气数据到 CPU（用于低显存的 eval）"""
    try:
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        return cached_weather, cached_coords
    except FileNotFoundError:
        raise RuntimeError(f"Weather cache not found for {time}. Please run prefetch first.")


def load_cached_prediction_safe(model_name, start_time):
    """安全加载预测缓存（如果不存在返回 None）"""
    try:
        return load_cached_prediction(model_name, start_time)
    except FileNotFoundError:
        return None


def get_ground_truth_cpu(start_time):
    """获取所有提前期的地面真值（CPU/numpy 版本）"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = fetch_weather_with_cache_cpu(t)
        gt_list.append(cached_weather)
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


def get_ground_truth(start_time, device):
    """获取所有提前期的地面真值"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = fetch_weather_with_cache(t, device)
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


def run_base_model_inference_cached(name, start_time, device=None):
    """从缓存加载模型预测结果"""
    global _loaded_models
    
    try:
        cached_forecast = load_cached_prediction(name, start_time)
        return cached_forecast
    except FileNotFoundError:
        print(f"📥 Prediction cache not found for {name} at {start_time}, running inference...")
    
    if device is None:
        device = torch.device(DEVICE)
    
    if isinstance(device, str):
        device = torch.device(device)
    
    model = _load_model_if_needed(name, device)
    data_source = _get_data_source()
    
    with torch.no_grad():
        io = ZarrBackend()
        _io = run.deterministic(
            [start_time],
            PREDICT_TIME,
            model,
            data_source,
            io,
            device=device,
        )
        arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
        forecast = np.stack(arrays, axis=2)
        
        if name != 'Aurora':
            forecast = forecast[:, :, :, :-1, :]
    
    if USE_PREDICTION_CACHE:
        save_prediction_cache(name, start_time, forecast)
    
    if name in _loaded_models:
        del _loaded_models[name]
    torch.cuda.empty_cache()
    
    return forecast


def prefetch_all_weather_caches(test_times, device):
    """批量预下载所有测试时间点需要的天气数据"""
    from src.environment_cached import _get_weather_cache_path
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    all_weather_times = set()
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_weather_times.add(historical_time)
        
        for i in range(PREDICT_TIME):
            future_time = historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            all_weather_times.add(future_time)
        
        all_weather_times.add(test_time)
        
        for i in range(PREDICT_TIME):
            future_time = test_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            all_weather_times.add(future_time)
    
    missing_weather = []
    for t in all_weather_times:
        cache_path = _get_weather_cache_path(t, VARIABLES)
        if not os.path.exists(cache_path):
            missing_weather.append(t)
    
    if not missing_weather:
        print(f"✅ All weather caches exist ({len(all_weather_times)} time points), skipping...")
        return
    
    print(f"📥 Downloading {len(missing_weather)} missing weather caches...")
    
    for i, t in enumerate(sorted(missing_weather)):
        print(f"   [{i+1}/{len(missing_weather)}] Fetching weather data for {t}...")
        try:
            fetch_weather_with_cache(t, device)
        except Exception as e:
            print(f"   ⚠️ Failed to fetch weather for {t}: {e}")
    
    print("✅ All weather caches are ready!")


def prefetch_all_prediction_caches(test_times, device):
    """批量预生成所有测试时间点需要的预测缓存"""
    from src.environment_cached import _get_cache_path
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    all_times = set()
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_times.add(historical_time)
        all_times.add(test_time)
    
    missing_caches = {}
    for name in BASE_MODELS:
        missing_caches[name] = []
        for t in all_times:
            cache_path = _get_cache_path(name, t)
            if not os.path.exists(cache_path):
                missing_caches[name].append(t)
    
    for name in BASE_MODELS:
        if not missing_caches[name]:
            print(f"✅ All prediction caches exist for {name}, skipping...")
            continue
        
        print(f"📥 Generating {len(missing_caches[name])} missing prediction caches for {name}...")
        
        model = _load_model_if_needed(name, device)
        data_source = _get_data_source()
        
        for t in sorted(missing_caches[name]):
            print(f"   Processing {name} at {t}...")
            with torch.no_grad():
                io = ZarrBackend()
                _io = run.deterministic(
                    [t],
                    PREDICT_TIME,
                    model,
                    data_source,
                    io,
                    device=device,
                )
                arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
                forecast = np.stack(arrays, axis=2)
                
                if name != 'Aurora':
                    forecast = forecast[:, :, :, :-1, :]
            
            if USE_PREDICTION_CACHE:
                save_prediction_cache(name, t, forecast)
        
        if name in _loaded_models:
            del _loaded_models[name]
        torch.cuda.empty_cache()
        print(f"✅ Completed all prediction caches for {name}")
    
    print("✅ All prediction caches are ready!")


def clear_gpu_memory():
    """彻底清理 GPU 显存"""
    global _loaded_models
    
    # 清理加载的模型
    if _loaded_models:
        print("🧹 Clearing loaded models...")
        for name in list(_loaded_models.keys()):
            del _loaded_models[name]
        _loaded_models = {}
    
    # 清理 PyTorch 缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        # 打印清理后的显存状态
        mem_allocated = torch.cuda.memory_allocated() / 1024**3
        mem_reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"   [After cleanup] Allocated: {mem_allocated:.2f}GB, Reserved: {mem_reserved:.2f}GB")
    
    import gc
    gc.collect()


def check_all_caches_exist(test_times):
    """检查所有测试时间点需要的缓存是否都存在"""
    from src.environment_cached import _get_cache_path, _get_weather_cache_path
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    # 检查所有需要的时间点
    all_times = set()
    all_weather_times = set()
    
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_times.add(historical_time)
        all_times.add(test_time)
        
        # 天气时间点（包括未来预测时间）
        all_weather_times.add(historical_time)
        all_weather_times.add(test_time)
        for i in range(PREDICT_TIME):
            all_weather_times.add(historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1)))
            all_weather_times.add(test_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1)))
    
    # 检查预测缓存
    for name in BASE_MODELS:
        for t in all_times:
            cache_path = _get_cache_path(name, t)
            if not os.path.exists(cache_path):
                print(f"❌ Missing prediction cache: {name} at {t}")
                return False
    
    # 检查天气缓存
    for t in all_weather_times:
        cache_path = _get_weather_cache_path(t, VARIABLES)
        if not os.path.exists(cache_path):
            print(f"❌ Missing weather cache: {t}")
            return False
    
    return True


def prefetch_all_caches(test_times, device):
    """批量预生成所有缓存"""
    
    # 如果所有缓存都存在，跳过 prefetch（避免加载大模型）
    if SKIP_PREFETCH_IF_CACHE_EXISTS:
        print("\n" + "="*60)
        print("🔍 Checking if all caches exist...")
        print("="*60)
        
        # 打印当前 GPU 显存
        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / 1024**3
            print(f"   [Before check] GPU Memory: {mem:.2f}GB")
        
        if check_all_caches_exist(test_times):
            print("✅ All caches exist! Skipping prefetch (no large models will be loaded)")
            if torch.cuda.is_available():
                mem = torch.cuda.memory_allocated() / 1024**3
                print(f"   [After check] GPU Memory: {mem:.2f}GB")
            return
        else:
            print("⚠️ Some caches missing, will run prefetch (this will load large models!)...")
    
    print("\n" + "="*60)
    print("📦 Step 1: Pre-fetching all WEATHER caches...")
    print("="*60)
    prefetch_all_weather_caches(test_times, device)
    
    print("\n" + "="*60)
    print("📦 Step 2: Pre-fetching all PREDICTION caches...")
    print("="*60)
    prefetch_all_prediction_caches(test_times, device)
    
    # 预生成缓存后彻底清理显存
    print("\n🧹 Cleaning up GPU memory after prefetch...")
    clear_gpu_memory()


def evaluate_with_historical_mse_cached(agent, test_time, device, return_forecasts=False):
    """
    使用历史数据计算MSE来获取RL权重进行测试（低内存版本）
    
    优化：
    - 仅在必要时使用 GPU（agent.select_action）
    - 逐模型加载和计算，避免同时占用大量内存
    - 只有 return_forecasts=True 时才返回完整预测数据（用于绘图）
    
    参数:
        return_forecasts: 是否返回完整预测数据（用于绘图，占用大量内存）
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # ========== 第一步：计算历史 RMSE（用于生成权重） ==========
    # 使用 CPU 获取历史天气数据（静默版本，不打印日志）
    historical_weather, _ = fetch_weather_with_cache_cpu_silent(historical_time)
    historical_gt = get_ground_truth_cpu_silent(historical_time)
    
    # 逐模型计算历史 RMSE，避免同时加载所有模型预测
    individual_rmses = []
    for name in BASE_MODELS:
        historical_f = load_cached_prediction_silent(name, historical_time)
        if historical_f is None:
            raise RuntimeError(f"Cache not found for {name} at {historical_time}. Please run prefetch first.")
        rmse = np.sqrt(np.mean((historical_f - historical_gt)**2))
        individual_rmses.append(rmse)
        del historical_f  # 立即释放
    
    # 释放历史 GT
    del historical_gt
    
    # ========== 第二步：生成权重（需要 GPU） ==========
    weather_tensor = torch.from_numpy(historical_weather).to(device)
    state = {
        'weather_data': weather_tensor,
        'model_mses': np.array(individual_rmses, dtype=np.float32)
    }
    weights = agent.select_action(state, add_noise=False)
    
    # 释放 GPU 和 CPU 数据
    del weather_tensor, historical_weather
    torch.cuda.empty_cache()
    
    # ========== 第三步：计算当前预测的 RMSE ==========
    current_gt = get_ground_truth_cpu_silent(test_time)
    
    results = {}
    ensemble_forecast = None
    current_forecasts_for_plot = {} if return_forecasts else None
    
    # 逐模型加载、计算、释放（静默版本）
    for i, name in enumerate(BASE_MODELS):
        current_f = load_cached_prediction_silent(name, test_time)
        if current_f is None:
            raise RuntimeError(f"Cache not found for {name} at {test_time}. Please run prefetch first.")
        
        # 计算该模型的 RMSE
        results[name] = np.sqrt(np.mean((current_f - current_gt)**2))
        
        # 累加到集成预测
        if ensemble_forecast is None:
            ensemble_forecast = weights[i] * current_f.copy()
        else:
            ensemble_forecast += weights[i] * current_f
        
        # 只在需要绘图时保存预测数据
        if return_forecasts:
            current_forecasts_for_plot[name] = current_f
        else:
            del current_f  # 立即释放
    
    # 计算两种 RMSE：
    # 1. 整体 RMSE（直接对所有数据点计算）
    overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
    results['RL_Ensemble'] = overall_rmse
    results['overall_rmse'] = overall_rmse
    
    # 2. 变量平均 RMSE（先对每个变量算 RMSE，再取平均）
    var_rmses = []
    for v_idx, var in enumerate(VARIABLES):
        var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, v_idx] - current_gt[:, :, v_idx])**2))
        results[f'var_{var}'] = var_rmse
        var_rmses.append(var_rmse)
    
    var_avg_rmse = np.mean(var_rmses)
    results['total_var_rmse'] = var_avg_rmse
    results['var_avg_rmse'] = var_avg_rmse
    
    # 只在需要绘图时返回完整数据
    if return_forecasts:
        current_forecasts_for_plot["RL_Ensemble"] = ensemble_forecast
        return results, weights, current_forecasts_for_plot, current_gt
    else:
        del ensemble_forecast, current_gt
        import gc
        gc.collect()
        return results, weights, None, None


def save_evaluation_plot(all_forecasts, gt, episode, test_time, output_dir):
    """保存评估可视化图表"""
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
            for t_idx in range(len(LEAD_HOURS)):
                rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                rmses.append(rmse)
            
            if name == "RL_Ensemble":
                ax.plot(LEAD_HOURS, rmses, label=name, marker='s', linewidth=3, color='black', zorder=10)
            else:
                ax.plot(LEAD_HOURS, rmses, label=name, marker='o', alpha=0.7, linestyle='--')

        ax.set_title(f"Variable: {var} (RMSE Comparison)", fontsize=14)
        ax.set_xlabel("Lead Time (Hours)")
        ax.set_ylabel("RMSE")
        ax.set_xticks(LEAD_HOURS) 
        ax.set_xlim(min(LEAD_HOURS) - 2, max(LEAD_HOURS) + 2)
        ax.legend()
        ax.grid(True, which='both', linestyle=':', alpha=0.5)

    for i in range(num_vars, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    time_str = test_time.strftime('%Y%m%d%H')
    save_path = os.path.join(output_dir, f"ep{episode}_{time_str}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"      📊 Plot saved: {save_path}")


def save_evaluation_csv(all_forecasts, gt, episode, test_time, output_dir):
    """保存评估结果到CSV"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
    time_str = test_time.strftime('%Y%m%d%H')
    csv_path = os.path.join(output_dir, f"ep{episode}_{time_str}.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model_Name", "Lead_Hour", "Variable", "RMSE"])
        
        for name, forecast in all_forecasts.items():
            for t_idx, lead in enumerate(LEAD_HOURS):
                for v_idx, var in enumerate(VARIABLES):
                    rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                    writer.writerow([name, lead, var, f"{rmse:.6f}"])
    print(f"      📄 CSV saved: {csv_path}")


# =========================================================================
# 主训练函数（带可视化）
# =========================================================================

def train_cached_vis(max_steps_per_episode=None, output_dir=None):
    """主训练函数（可视化增强版）"""
    global gpu_monitor, EVAL_OUTPUT_DIR, PLOT_OUTPUT_DIR, MODELS_DIR, BEST_MODEL_DIR
    
    # 使用命令行参数或默认值
    if max_steps_per_episode is None:
        max_steps_per_episode = MAX_STEPS_PER_EPISODE
    if output_dir is None:
        output_dir = OUTPUT_BASE_DIR
    
    # 设置输出目录（覆盖全局变量）
    EVAL_OUTPUT_DIR = os.path.join(output_dir, "eval_results")
    PLOT_OUTPUT_DIR = os.path.join(output_dir, "plots")
    MODELS_DIR = os.path.join(output_dir, "models")
    BEST_MODEL_DIR = os.path.join(output_dir, "best_model")
    os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(BEST_MODEL_DIR, exist_ok=True)
    
    print(f"Starting cached training with visualization on device: {DEVICE}")
    print(f"📦 Max steps per episode: {max_steps_per_episode}")
    print(f"📂 Output directory: {output_dir}")
    print("🚀 This version uses cached predictions - NO models will be loaded!")
    print("📅 Training period: 2022-01-01 to 2022-12-31")
    print("📅 Test times: 2015-01-01 to 2015-01-10 (10 days)")
    print(f"📊 Output directory: {OUTPUT_BASE_DIR}")

    # 创建训练日志记录器
    logger = TrainingLogger()
    
    # 创建 GPU 显存监控器
    gpu_monitor = GPUMemoryMonitor(output_dir=PLOT_OUTPUT_DIR)

    # 创建缓存版本的环境和智能体 - 使用 config.py 中的统一配置
    env = WeatherEnvCachedVis(
        start_date=TRAIN_START_DATE,
        end_date=TRAIN_END_DATE
    )
    # replay buffer 保存到实验目录下
    buffer_cache_dir = os.path.join(output_dir, "replay_buffer")
    agent = DDPGAgent(buffer_cache_dir=buffer_cache_dir)
    
    agent.replay_buffer.batch_size = TRAIN_BATCH_SIZE
    print(f"📦 Training batch size: {TRAIN_BATCH_SIZE}")

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # 测试配置 - 使用 config.py 中的统一配置
    # TEST_INTERVAL, PLOT_INTERVAL, TEST_TIMES 从 config.py 导入
    
    # 预生成缓存
    print("\n" + "="*60)
    print("📦 Pre-fetching all caches for test times...")
    print("="*60)
    prefetch_all_caches(TEST_TIMES, device)
    print("\n" + "="*60)
    print("✅ All caches ready! Starting training...")
    print("="*60 + "\n")
    
    best_total_rmse = float('inf')
    best_episode = 0

    # 断点续训
    start_episode = 1
    latest_ep = _find_latest_episode(MODELS_DIR, prefix="actor_", suffix=".pth")
    if latest_ep is not None:
        try:
            agent.load(directory=MODELS_DIR, ROUND=latest_ep)
            start_episode = latest_ep + 1
            print(f"[Resume] Loaded from '{MODELS_DIR}' with ROUND={latest_ep}. Resume at episode {start_episode}.")
        except Exception as e:
            print(f"[Resume][Warn] Found checkpoints but failed to load: {e}")

    # 尝试加载最佳模型的记录
    best_record_file = os.path.join(BEST_MODEL_DIR, "best_record.txt")
    if os.path.exists(best_record_file):
        try:
            with open(best_record_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith("best_rmse:"):
                        best_total_rmse = float(line.split(":")[1].strip())
                    elif line.startswith("best_episode:"):
                        best_episode = int(line.split(":")[1].strip())
            print(f"[Resume] Best model: Episode {best_episode}, RMSE {best_total_rmse:.6f}")
        except:
            pass

    scores, scores_window = [], deque(maxlen=100)

    for i_episode in range(start_episode, NUM_TRAINING_EPISODES + 1):
        # 记录训练开始时的显存
        gpu_monitor.record(i_episode, 'train_start', print_log=(i_episode % 10 == 1))
        
        # 开始新 episode 的日志记录
        logger.start_episode(i_episode)
        
        state, info = env.reset()
        current_time = info['current_time']
        episode_reward = 0
        episode_weights_sum = np.zeros(NUM_BASE_MODELS)
        episode_steps = 0

        for t in range(max_steps_per_episode):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            # 记录 step 信息到日志
            logger.log_step(info, action)
            
            prev_time = info['prev_time']
            next_time = info['current_time']
            
            agent.step(state, action, reward, next_state, terminated or truncated,
                       current_time=prev_time, next_time=next_time)
            
            state = next_state
            current_time = next_time
            episode_reward += reward
            episode_weights_sum += action
            episode_steps += 1

            # 定期释放 CUDA 缓存，防止显存碎片化累积
            if t % 10 == 9:
                torch.cuda.empty_cache()
            
            if terminated or truncated:
                break

        # 结束 episode 的日志记录
        logger.end_episode()
        
        # 记录训练结束时的显存
        gpu_monitor.record(i_episode, 'train_end', print_log=(i_episode % 10 == 1))
        
        scores_window.append(episode_reward)
        scores.append(episode_reward)

        # 打印详细的 reward 信息
        summary = logger.get_episode_summary(-1)
        avg_weights = episode_weights_sum / max(episode_steps, 1)
        weights_str = ", ".join([f"{name}:{avg_weights[i]:.3f}" for i, name in enumerate(BASE_MODELS)])
        
        print(f"\rEpisode {i_episode} | "
              f"Score: {episode_reward:.2f} | "
              f"Avg100: {np.mean(scores_window):.2f} | "
              f"r_main: {summary['avg_r_main_norm']:.3f} | "
              f"r_rank: {summary['avg_r_rank_norm']:.3f} | "
              f"r_gain: {summary['avg_r_gain_norm']:.3f} | "
              f"Weights: [{weights_str}]", end="")

        if i_episode % UPDATE_INTERVAL == 0:
            if len(agent.replay_buffer) >= TRAIN_BATCH_SIZE:
                for update_idx in range(UPDATE_EPOCHS):
                    agent.update_model()
                    # 每5次更新清理一次显存，避免累积
                    if update_idx % 5 == 4:
                        torch.cuda.empty_cache()
                # 更新完成后彻底清理
                torch.cuda.empty_cache()
                gc.collect()
            print()  # 换行

        # 定期绘制图表
        if i_episode % PLOT_INTERVAL == 0:
            print(f"\n{'='*60}")
            print(f"📊 Episode {i_episode}: Generating plots and summary...")
            print(f"{'='*60}")
            
            # 打印最近 PLOT_INTERVAL 个 episode 的汇总
            recent_start = max(0, len(logger.episode_rewards) - PLOT_INTERVAL)
            if len(logger.episode_rewards) > 0:
                recent_rewards = logger.episode_rewards[recent_start:]
                recent_r_main = logger.episode_r_main_norms[recent_start:]
                recent_r_rank = logger.episode_r_rank_norms[recent_start:]
                recent_r_gain = logger.episode_r_gain_norms[recent_start:]
                
                print(f"📈 Recent {len(recent_rewards)} episodes summary:")
                print(f"   Total Reward: mean={np.mean(recent_rewards):.3f}, min={np.min(recent_rewards):.3f}, max={np.max(recent_rewards):.3f}")
                print(f"   r_main_norm:  mean={np.mean(recent_r_main):.3f}")
                print(f"   r_rank_norm:  mean={np.mean(recent_r_rank):.3f}")
                print(f"   r_gain_norm:  mean={np.mean(recent_r_gain):.3f}")
            
            # 打印最近的平均权重
            if len(logger.step_weights) > 0:
                recent_ep = max(ep for ep, _, _ in logger.step_weights)
                start_ep = max(1, recent_ep - PLOT_INTERVAL + 1)
                recent_model_weights = {name: [] for name in BASE_MODELS}
                for ep, step, weights_dict in logger.step_weights:
                    if ep >= start_ep:
                        for name, w in weights_dict.items():
                            recent_model_weights[name].append(w)
                
                print(f"   Average Weights:")
                for name in BASE_MODELS:
                    if recent_model_weights[name]:
                        avg_w = np.mean(recent_model_weights[name])
                        print(f"      {name}: {avg_w:.4f}")
            
            try:
                plot_reward_curves(logger, os.path.join(PLOT_OUTPUT_DIR, "reward_curves.png"))
                plot_weight_evolution(logger, os.path.join(PLOT_OUTPUT_DIR, "weight_evolution.png"))
                plot_weight_distribution(logger, os.path.join(PLOT_OUTPUT_DIR, "weight_distribution.png"))
                plot_all_reward_components(logger, os.path.join(PLOT_OUTPUT_DIR, "reward_components.png"))
                save_training_log_csv(logger, PLOT_OUTPUT_DIR)
                
                # 绘制 step 级别的详细图表
                plot_episode_steps(logger, i_episode, PLOT_OUTPUT_DIR)
                plot_recent_episodes_steps(logger, PLOT_OUTPUT_DIR, num_recent=5)
                save_step_level_csv(logger, PLOT_OUTPUT_DIR)
                
                print(f"✅ All plots saved to: {PLOT_OUTPUT_DIR}")
            except Exception as plot_e:
                import traceback
                print(f"⚠️ Failed to update plots: {plot_e}")
                traceback.print_exc()
            
            print(f"{'='*60}\n")

        # ===== 测试阶段 =====
        if i_episode % TEST_INTERVAL == 0:
            print(f"\n{'='*60}")
            print(f"🧪 Episode {i_episode}: Running evaluation (cached mode)...")
            print(f"{'='*60}")
            
            # 记录 eval 开始时的显存状态
            gpu_monitor.record(i_episode, 'eval_start', print_log=True)
            
            all_results = []
            total_rmse_sum = 0  # 变量平均 RMSE 的累加
            overall_rmse_sum = 0  # 整体 RMSE 的累加
            all_weights = []
            
            # 只对第一个和最后一个测试时间点绘图（节省内存）
            plot_indices = {0, len(TEST_TIMES) - 1}
            
            for idx, test_time in enumerate(TEST_TIMES):
                try:
                    # 只在需要绘图的时间点返回完整预测数据
                    need_plot = idx in plot_indices
                    results, weights, forecasts, gt = evaluate_with_historical_mse_cached(
                        agent, test_time, device, return_forecasts=need_plot
                    )
                    all_results.append(results)
                    total_rmse_sum += results['var_avg_rmse']  # 变量平均 RMSE
                    overall_rmse_sum += results['overall_rmse']  # 整体 RMSE
                    all_weights.append(weights)
                    
                    print(f"\n📅 Test Time: {test_time}")
                    print(f"   Weights: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in weights]))}")
                    print(f"   Model RMSEs:")
                    for name in BASE_MODELS:
                        print(f"      {name}: {results[name]:.6f}")
                    print(f"   RL_Ensemble (Overall): {results['overall_rmse']:.6f}")
                    print(f"   RL_Ensemble (Var Avg): {results['var_avg_rmse']:.6f}")
                    print(f"   Variable RMSEs:")
                    for var in VARIABLES:
                        print(f"      {var}: {results[f'var_{var}']:.6f}")
                    
                    # 只在有预测数据时绘图
                    if need_plot and forecasts is not None:
                        try:
                            save_evaluation_plot(forecasts, gt, i_episode, test_time, EVAL_OUTPUT_DIR)
                            save_evaluation_csv(forecasts, gt, i_episode, test_time, EVAL_OUTPUT_DIR)
                        except Exception as plot_e:
                            print(f"      ⚠️ Failed to save plot/csv: {plot_e}")
                        finally:
                            # 绘图后立即释放
                            del forecasts, gt
                            gc.collect()
                    
                except Exception as e:
                    import traceback
                    print(f"⚠️ Evaluation failed for {test_time}: {e}")
                    traceback.print_exc()
                    continue
            
            if len(all_results) > 0:
                avg_var_rmse = total_rmse_sum / len(all_results)  # 变量平均 RMSE
                avg_overall_rmse = overall_rmse_sum / len(all_results)  # 整体 RMSE
                avg_total_rmse = avg_var_rmse  # 保持兼容性，使用变量平均 RMSE 作为主要指标
                avg_weights = np.mean(all_weights, axis=0)
                avg_weights_dict = {name: avg_weights[i] for i, name in enumerate(BASE_MODELS)}
                
                print(f"\n📊 Average RMSE across {len(all_results)} test times:")
                print(f"   Var Avg RMSE: {avg_var_rmse:.6f} (变量平均)")
                print(f"   Overall RMSE: {avg_overall_rmse:.6f} (整体)")
                print(f"📊 Average Weights: {avg_weights_dict}")
                
                # 记录评估结果
                logger.log_eval(i_episode, avg_total_rmse, avg_weights_dict)
                
                if avg_total_rmse < best_total_rmse:
                    best_total_rmse = avg_total_rmse
                    best_episode = i_episode
                    
                    try:
                        agent.save(BEST_MODEL_DIR, "best")
                        print(f"   💾 Best model saved to {BEST_MODEL_DIR}/actor_best.pth")
                    except Exception as save_e:
                        print(f"   ⚠️ Failed to save best model: {save_e}")
                    
                    try:
                        with open(best_record_file, 'w') as f:
                            f.write(f"best_rmse: {best_total_rmse}\n")
                            f.write(f"best_var_avg_rmse: {avg_var_rmse}\n")
                            f.write(f"best_overall_rmse: {avg_overall_rmse}\n")
                            f.write(f"best_episode: {best_episode}\n")
                            f.write(f"timestamp: {datetime.now().isoformat()}\n")
                            f.write(f"avg_weights: {avg_weights_dict}\n")
                    except Exception as rec_e:
                        print(f"   ⚠️ Failed to save record: {rec_e}")
                    
                    print(f"🏆 New best model! Episode {i_episode}, RMSE {best_total_rmse:.6f}")
                else:
                    print(f"📈 Current best: Episode {best_episode}, RMSE {best_total_rmse:.6f}")
            
            # Eval 结束后清理显存
            torch.cuda.empty_cache()
            gc.collect()
            
            # 记录 eval 结束时的显存状态（自动更新图表）
            gpu_monitor.record(i_episode, 'eval_end', print_log=True)
            
            print(f"{'='*60}\n")
        
        # 定期保存模型
        if i_episode % 10 == 0:
            agent.save(MODELS_DIR, i_episode)

    env.close()
    
    # 最终保存所有图表
    print("\n" + "="*60)
    print("📊 Generating final plots...")
    print("="*60)
    try:
        plot_reward_curves(logger, os.path.join(PLOT_OUTPUT_DIR, "final_reward_curves.png"))
        plot_weight_evolution(logger, os.path.join(PLOT_OUTPUT_DIR, "final_weight_evolution.png"))
        plot_weight_distribution(logger, os.path.join(PLOT_OUTPUT_DIR, "final_weight_distribution.png"))
        plot_all_reward_components(logger, os.path.join(PLOT_OUTPUT_DIR, "final_reward_components.png"))
        save_training_log_csv(logger, PLOT_OUTPUT_DIR)
        
        # 保存最终的 step 级别数据
        plot_recent_episodes_steps(logger, PLOT_OUTPUT_DIR, num_recent=10)
        save_step_level_csv(logger, PLOT_OUTPUT_DIR)
    except Exception as e:
        print(f"⚠️ Failed to generate final plots: {e}")
    
    # 保存最终的 GPU 显存监控图
    try:
        gpu_monitor.plot_memory_usage(os.path.join(PLOT_OUTPUT_DIR, "final_gpu_memory_usage.png"))
        gpu_monitor.save_csv(os.path.join(PLOT_OUTPUT_DIR, "final_gpu_memory_log.csv"))
        print(f"📊 Final GPU memory plots saved to: {PLOT_OUTPUT_DIR}")
    except Exception as e:
        print(f"⚠️ Failed to save final GPU memory plots: {e}")
    
    print("\n" + "="*60)
    print("Training complete (cached mode with visualization).")
    print(f"🏆 Best model: Episode {best_episode}, Total Var RMSE: {best_total_rmse:.6f}")
    print(f"   Saved at: {BEST_MODEL_DIR}")
    print(f"📊 Plots saved at: {PLOT_OUTPUT_DIR}")
    print("="*60)
    return scores, logger
    

if __name__ == '__main__':
    args = parse_args()
    train_cached_vis(max_steps_per_episode=args.max_steps, output_dir=args.output_dir)

