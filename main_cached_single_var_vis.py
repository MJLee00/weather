#!/usr/bin/env python
# main_cached_single_var_vis.py
"""
单变量缓存版本的主入口文件 - 带可视化 + 支持多变量并行训练

此版本:
1. 不加载预训练模型，直接使用已缓存的预测结果
2. 支持同时训练多个气象变量的权重组合
3. 将多个变量的训练曲线画在同一张图上对比

使用方法:
    # 训练单个变量
    python main_cached_single_var_vis.py --variables t850
    
    # 同时训练多个变量（并行）
    python main_cached_single_var_vis.py --variables u850 t850 z500 v925
    python main_cached_single_var_vis.py -v u850 t850 z500 v925

配置:
    - 训练数据: 2022年1月1日 - 2022年12月31日
    - 测试数据: 2015年1月1日 - 2015年1月10日 (10天)
"""
import sys
import argparse
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob
import csv
import threading
import time as _time
import gc
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.environment_cached_single_var import WeatherEnvCachedSingleVar
from src.agent_single_var import DDPGAgentSingleVar
from src.config import *

# =========================================================================
# 配置（从 src/config.py 导入统一配置）
# =========================================================================
# 本地覆盖（如需修改可在此处覆盖 config.py 中的默认值）
TRAIN_BATCH_SIZE = 64  # 训练批次大小

# 输出目录
OUTPUT_BASE_DIR = "./output_202602/single_vts7"
PLOT_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "plots")
EVAL_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "eval_results")

os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)


# =========================================================================
# GPU 显存监控器（与 2022_vis 和 multi_var_vis 对齐）
# =========================================================================
class GPUMemoryMonitor:
    """GPU 显存监控器"""
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.records = []
        os.makedirs(output_dir, exist_ok=True)
    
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
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            allocated = [r['allocated_gb'] for r in self.records]
            ax.plot(range(len(allocated)), allocated, 'b-', linewidth=1.5, alpha=0.8)
            ax.set_xlabel('Record Index')
            ax.set_ylabel('GPU Memory Allocated (GB)')
            ax.set_title('GPU Memory Usage')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "gpu_memory_usage.png"), dpi=100)
            plt.close()
        except:
            pass  # 静默失败
    
    def save_csv(self, save_path=None):
        if not self.records:
            return
        if save_path is None:
            save_path = os.path.join(self.output_dir, "gpu_memory_log.csv")
        with open(save_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['episode', 'stage', 'allocated_gb', 'reserved_gb'])
            writer.writeheader()
            writer.writerows(self.records)


# =========================================================================
# 训练日志记录器
# =========================================================================
class SingleVarTrainingLogger:
    """单变量训练日志记录器"""
    
    def __init__(self, variable_name):
        self.variable_name = variable_name
        self.episode_rewards = []
        self.episode_r_main_norms = []
        self.episode_r_rank_norms = []
        self.episode_r_gain_norms = []
        self.step_weights = []
        self.step_rewards = []
        self.eval_rmses = []  # [(episode, rmse), ...]
        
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
        self.current_episode_r_rank.append(reward_details.get('r_rank_norm', 0))
        self.current_episode_r_gain.append(reward_details.get('r_gain_norm', 0))
        
        weights_dict = {name: action[i] for i, name in enumerate(BASE_MODELS)}
        self.step_weights.append((self.current_episode, self.current_step, weights_dict))
        self.step_rewards.append((self.current_episode, self.current_step, reward_details))
        self.current_step += 1
    
    def end_episode(self):
        if len(self.current_episode_rewards) > 0:
            self.episode_rewards.append(np.sum(self.current_episode_rewards))
            self.episode_r_main_norms.append(np.mean(self.current_episode_r_main))
            self.episode_r_rank_norms.append(np.mean(self.current_episode_r_rank))
            self.episode_r_gain_norms.append(np.mean(self.current_episode_r_gain))
    
    def log_eval(self, episode, avg_rmse):
        self.eval_rmses.append((episode, avg_rmse))


# =========================================================================
# 多变量结果管理器
# =========================================================================
class MultiVarResultsManager:
    """管理多个变量的训练结果，用于绘制对比图"""
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.loggers = {}  # {var_name: SingleVarTrainingLogger}
        self.lock = threading.Lock()
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    
    def register_logger(self, var_name, logger):
        with self.lock:
            self.loggers[var_name] = logger
    
    def plot_comparison(self, save_suffix=""):
        """绘制所有变量的对比图"""
        with self.lock:
            if len(self.loggers) == 0:
                return
            
            colors = plt.cm.tab10(np.linspace(0, 1, len(self.loggers)))
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'Multi-Variable Training Comparison {save_suffix}', fontsize=16, fontweight='bold')
            
            # 子图1: Episode Rewards
            ax1 = axes[0, 0]
            for idx, (var_name, logger) in enumerate(self.loggers.items()):
                if len(logger.episode_rewards) > 0:
                    ax1.plot(range(1, len(logger.episode_rewards) + 1), 
                             logger.episode_rewards, color=colors[idx], 
                             linewidth=1.5, alpha=0.8, label=var_name)
            ax1.set_xlabel('Episode', fontsize=11)
            ax1.set_ylabel('Total Reward', fontsize=11)
            ax1.set_title('Episode Rewards', fontsize=12)
            ax1.legend(loc='upper right')
            ax1.grid(True, alpha=0.3)
            
            # 子图2: r_gain_norm (最重要的指标)
            ax2 = axes[0, 1]
            for idx, (var_name, logger) in enumerate(self.loggers.items()):
                if len(logger.episode_r_gain_norms) > 0:
                    ax2.plot(range(1, len(logger.episode_r_gain_norms) + 1),
                             logger.episode_r_gain_norms, color=colors[idx],
                             linewidth=1.5, alpha=0.8, label=var_name)
            ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
            ax2.set_xlabel('Episode', fontsize=11)
            ax2.set_ylabel('r_gain_norm', fontsize=11)
            ax2.set_title('Improvement Reward (r_gain_norm)', fontsize=12)
            ax2.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)
            
            # 子图3: Evaluation RMSE
            ax3 = axes[1, 0]
            for idx, (var_name, logger) in enumerate(self.loggers.items()):
                if len(logger.eval_rmses) > 0:
                    episodes = [e for e, _ in logger.eval_rmses]
                    rmses = [r for _, r in logger.eval_rmses]
                    ax3.plot(episodes, rmses, color=colors[idx], marker='o',
                             linewidth=1.5, markersize=4, alpha=0.8, label=var_name)
            ax3.set_xlabel('Episode', fontsize=11)
            ax3.set_ylabel('RMSE', fontsize=11)
            ax3.set_title('Evaluation RMSE', fontsize=12)
            ax3.legend(loc='upper right')
            ax3.grid(True, alpha=0.3)
            
            # 子图4: 最新一个模型的权重分布
            ax4 = axes[1, 1]
            bar_width = 0.8 / max(len(self.loggers), 1)
            x = np.arange(len(BASE_MODELS))
            
            for idx, (var_name, logger) in enumerate(self.loggers.items()):
                if len(logger.step_weights) > 0:
                    # 取最后 20 个 step 的平均权重
                    recent_weights = logger.step_weights[-20:]
                    avg_weights = {name: 0 for name in BASE_MODELS}
                    for _, _, w_dict in recent_weights:
                        for name, w in w_dict.items():
                            avg_weights[name] += w
                    for name in avg_weights:
                        avg_weights[name] /= len(recent_weights)
                    
                    weights = [avg_weights.get(name, 0) for name in BASE_MODELS]
                    ax4.bar(x + idx * bar_width, weights, bar_width, 
                            color=colors[idx], alpha=0.8, label=var_name)
            
            ax4.set_xlabel('Model', fontsize=11)
            ax4.set_ylabel('Average Weight', fontsize=11)
            ax4.set_title('Recent Average Weights by Variable', fontsize=12)
            ax4.set_xticks(x + bar_width * (len(self.loggers) - 1) / 2)
            ax4.set_xticklabels(BASE_MODELS, rotation=15)
            ax4.legend(loc='upper right')
            ax4.set_ylim(0, 1)
            ax4.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            save_path = os.path.join(self.output_dir, "plots", f"comparison{save_suffix}.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"📊 Comparison plot saved: {save_path}")
    
    def save_comparison_csv(self):
        """保存所有变量的对比数据到 CSV"""
        with self.lock:
            csv_path = os.path.join(self.output_dir, "plots", "comparison_data.csv")
            
            # 找到最大 episode 数
            max_episodes = max((len(l.episode_rewards) for l in self.loggers.values()), default=0)
            if max_episodes == 0:
                return
            
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                
                # 动态生成表头
                header = ['Episode']
                for var_name in self.loggers.keys():
                    header.extend([f'{var_name}_Reward', f'{var_name}_r_gain'])
                writer.writerow(header)
                
                for ep in range(max_episodes):
                    row = [ep + 1]
                    for var_name, logger in self.loggers.items():
                        if ep < len(logger.episode_rewards):
                            row.append(f"{logger.episode_rewards[ep]:.6f}")
                            row.append(f"{logger.episode_r_gain_norms[ep]:.6f}")
                        else:
                            row.extend(['', ''])
                    writer.writerow(row)
            
            print(f"📄 Comparison CSV saved: {csv_path}")


# =========================================================================
# 静默缓存加载函数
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


def get_ground_truth_silent(start_time, var_idx):
    """静默获取单变量地面真值"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        # 提取单变量
        single_var = cached_weather[:, :, var_idx:var_idx+1, :, :]
        gt_list.append(single_var)
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


# =========================================================================
# 评估函数
# =========================================================================
def evaluate_single_var(agent, test_time, device, var_name, var_idx):
    """评估单变量模型"""
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 获取历史数据
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        raise RuntimeError(f"Weather cache not found for {historical_time}")
    
    # 提取单变量
    historical_weather_single = historical_weather[:, :, var_idx:var_idx+1, :, :]
    
    # 获取历史 GT
    historical_gt = get_ground_truth_silent(historical_time, var_idx)
    
    # 计算历史 RMSE
    individual_rmses = []
    for name in BASE_MODELS:
        historical_f = load_cached_prediction_silent(name, historical_time)
        if historical_f is None:
            raise RuntimeError(f"Cache not found for {name} at {historical_time}")
        # 提取单变量（缓存已是 720 行，无需再做 :-1）
        historical_f_single = historical_f[:, :PREDICT_TIME, var_idx:var_idx+1, :, :]
        rmse = np.sqrt(np.mean((historical_f_single - historical_gt)**2))
        individual_rmses.append(rmse)
        del historical_f
    
    del historical_gt
    
    # 生成权重
    weather_tensor = torch.from_numpy(historical_weather_single).squeeze(2)  # (1, 1, H, W)
    state = {
        'weather_data': weather_tensor,
        'model_mses': np.array(individual_rmses, dtype=np.float32)
    }
    weights = agent.select_action(state, add_noise=False)
    
    del weather_tensor, historical_weather
    
    # 计算当前 RMSE
    current_gt = get_ground_truth_silent(test_time, var_idx)
    
    results = {}
    ensemble_forecast = None
    
    for i, name in enumerate(BASE_MODELS):
        current_f = load_cached_prediction_silent(name, test_time)
        if current_f is None:
            raise RuntimeError(f"Cache not found for {name} at {test_time}")
        # 提取单变量（缓存已是 720 行，无需再做 :-1）
        current_f_single = current_f[:, :PREDICT_TIME, var_idx:var_idx+1, :, :]
        
        results[name] = np.sqrt(np.mean((current_f_single - current_gt)**2))
        
        if ensemble_forecast is None:
            ensemble_forecast = weights[i] * current_f_single.copy()
        else:
            ensemble_forecast += weights[i] * current_f_single
        
        del current_f
    
    results['RL_Ensemble'] = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
    
    del ensemble_forecast, current_gt
    gc.collect()
    
    return results, weights


def _get_eval_dir(var_name):
    eval_dir = os.path.join(EVAL_OUTPUT_DIR, var_name)
    os.makedirs(eval_dir, exist_ok=True)
    return eval_dir


def save_eval_results_single_var(var_name, episode, test_time, results, weights):
    """保存单变量评估结果到 CSV（逐时间点追加）"""
    eval_dir = _get_eval_dir(var_name)
    csv_path = os.path.join(eval_dir, "eval_results.csv")
    is_new = not os.path.exists(csv_path)
    
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            header = ["Episode", "TestTime"] + [f"RMSE_{name}" for name in BASE_MODELS] + ["RMSE_RL_Ensemble"] + \
                     [f"Weight_{name}" for name in BASE_MODELS]
            writer.writerow(header)
        
        row = [episode, test_time.strftime("%Y%m%d%H")]
        for name in BASE_MODELS:
            row.append(f"{results.get(name, 0):.6f}")
        row.append(f"{results.get('RL_Ensemble', 0):.6f}")
        for i, name in enumerate(BASE_MODELS):
            row.append(f"{weights[i]:.6f}")
        writer.writerow(row)


def save_eval_summary_single_var(var_name, episode, avg_rmse):
    """保存单变量评估汇总结果"""
    eval_dir = _get_eval_dir(var_name)
    csv_path = os.path.join(eval_dir, "eval_summary.csv")
    is_new = not os.path.exists(csv_path)
    
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["Episode", "Avg_RMSE"])
        writer.writerow([episode, f"{avg_rmse:.6f}"])


# =========================================================================
# 单变量训练函数
# =========================================================================
def train_single_var_with_vis(var_name, var_idx, results_manager, device, max_steps_per_episode=None):
    """训练单个变量（带可视化）"""
    # 使用命令行参数或默认值
    if max_steps_per_episode is None:
        max_steps_per_episode = MAX_STEPS_PER_EPISODE
    
    print(f"\n{'='*60}")
    print(f"🌤️  Starting training for variable: {var_name} (idx={var_idx})")
    print(f"📦 Max steps per episode: {max_steps_per_episode}")
    print(f"{'='*60}")
    
    # 创建日志记录器
    logger = SingleVarTrainingLogger(var_name)
    results_manager.register_logger(var_name, logger)
    
    # 创建 GPU 内存监控器（与其他版本对齐）
    var_plot_dir = os.path.join(PLOT_OUTPUT_DIR, var_name)
    gpu_monitor = GPUMemoryMonitor(var_plot_dir)
    
    # 创建环境和智能体
    env = WeatherEnvCachedSingleVar(
        target_variable=var_name,
        start_date=TRAIN_START_DATE,
        end_date=TRAIN_END_DATE
    )
    # replay buffer 保存到实验目录下
    buffer_dir = os.path.join(OUTPUT_BASE_DIR, "replay_buffer")
    agent = DDPGAgentSingleVar(variable_name=var_name, use_disk_buffer=True, buffer_dir=buffer_dir)
    agent.replay_buffer.batch_size = TRAIN_BATCH_SIZE
    
    # 目录
    models_dir = os.path.join(OUTPUT_BASE_DIR, "models", var_name)
    best_model_dir = os.path.join(OUTPUT_BASE_DIR, "best_models", var_name)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    
    best_rmse = float('inf')
    best_episode = 0
    scores_window = deque(maxlen=100)
    
    # 断点续训
    start_episode = 1
    from src.training.train_cached_single_var import _find_latest_episode
    latest_ep = _find_latest_episode(models_dir, var_name)
    if latest_ep is not None:
        try:
            agent.load(directory=models_dir, ROUND=latest_ep)
            start_episode = latest_ep + 1
            print(f"[{var_name}] Resumed from episode {latest_ep}")
        except Exception as e:
            print(f"[{var_name}] Failed to resume: {e}")
    
    for i_episode in range(start_episode, NUM_TRAINING_EPISODES + 1):
        # 记录训练开始时的显存
        gpu_monitor.record(i_episode, 'train_start', print_log=(i_episode % 10 == 1))
        
        logger.start_episode(i_episode)
        
        state, info = env.reset()
        episode_reward = 0
        episode_weights_sum = np.zeros(NUM_BASE_MODELS)
        
        for t in range(max_steps_per_episode):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            # 记录 step
            logger.log_step(info, action)
            
            agent.step(state, action, reward, next_state, terminated or truncated)
            state = next_state
            episode_reward += reward
            episode_weights_sum += action
            
            if terminated or truncated:
                break
        
        logger.end_episode()
        scores_window.append(episode_reward)
        
        # 记录训练结束时的显存
        gpu_monitor.record(i_episode, 'train_end', print_log=(i_episode % 10 == 1))
        
        # 打印进度
        avg_weights = episode_weights_sum / max(t + 1, 1)
        weights_str = ", ".join([f"{name}:{avg_weights[i]:.3f}" for i, name in enumerate(BASE_MODELS)])
        print(f"\r[{var_name}] Episode {i_episode} | Score: {episode_reward:.2f} | Avg100: {np.mean(scores_window):.2f} | Weights: [{weights_str}]", end="")
        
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
            results_manager.plot_comparison(f"_ep{i_episode}")
            results_manager.save_comparison_csv()
        
        # 评估
        if i_episode % TEST_INTERVAL == 0:
            print(f"\n[{var_name}] Evaluating...")
            gpu_monitor.record(i_episode, 'eval_start', print_log=True)
            
            all_rmses = []
            for test_time in TEST_TIMES:
                try:
                    results, weights = evaluate_single_var(agent, test_time, device, var_name, var_idx)
                    all_rmses.append(results['RL_Ensemble'])
                    save_eval_results_single_var(var_name, i_episode, test_time, results, weights)
                except Exception as e:
                    print(f"[{var_name}] Eval failed for {test_time}: {e}")
            
            if len(all_rmses) > 0:
                avg_rmse = np.mean(all_rmses)
                logger.log_eval(i_episode, avg_rmse)
                save_eval_summary_single_var(var_name, i_episode, avg_rmse)
                print(f"[{var_name}] Avg RMSE: {avg_rmse:.6f}")
                
                if avg_rmse < best_rmse:
                    best_rmse = avg_rmse
                    best_episode = i_episode
                    agent.save(best_model_dir, "best")
                    print(f"[{var_name}] 🏆 New best! Episode {i_episode}, RMSE {best_rmse:.6f}")
            
            # Eval 结束后清理显存
            torch.cuda.empty_cache()
            gc.collect()
            
            gpu_monitor.record(i_episode, 'eval_end', print_log=True)
            
            # 更新对比图
            results_manager.plot_comparison(f"_ep{i_episode}")
        
        # 保存模型
        if i_episode % 10 == 0:
            agent.save(models_dir, i_episode)
    
    env.close()
    
    # 保存 GPU 监控日志
    gpu_monitor.save_csv()
    
    print(f"\n[{var_name}] Training complete. Best: Episode {best_episode}, RMSE {best_rmse:.6f}")
    
    return logger


# =========================================================================
# 主函数
# =========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Single Variable Training with Visualization - Supports Multiple Variables",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train single variable
    python main_cached_single_var_vis.py -v t850
    
    # Train multiple variables simultaneously
    python main_cached_single_var_vis.py -v u850 t850 z500 v925
        """
    )
    parser.add_argument(
        "--variables", "-v",
        type=str,
        nargs='+',
        required=True,
        help=f"Target variables to train. Options: {VARIABLES}"
    )
    parser.add_argument(
        "--sequential", "-s",
        action="store_true",
        help="Train variables sequentially instead of in parallel threads"
    )
    parser.add_argument(
        "--max-steps", type=int, default=MAX_STEPS_PER_EPISODE,
        help=f"每个 episode 的最大步数 (default: {MAX_STEPS_PER_EPISODE})"
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="./output_202602/single_vts7",
        help="输出目录 (default: ./output_202602/single_vts7)"
    )
    
    args = parser.parse_args()
    
    # 验证变量
    for var in args.variables:
        if var not in VARIABLES:
            print(f"❌ Invalid variable: {var}. Options: {VARIABLES}")
            sys.exit(1)
    
    # 设置输出目录（覆盖全局变量）
    global OUTPUT_BASE_DIR, PLOT_OUTPUT_DIR, EVAL_OUTPUT_DIR
    OUTPUT_BASE_DIR = args.output_dir
    PLOT_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "plots")
    EVAL_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "eval_results")
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
    
    print(f"{'='*60}")
    print(f"🌤️  Multi-Variable Single-Var Training (Visualization Mode)")
    print(f"{'='*60}")
    print(f"Variables to train: {args.variables}")
    print(f"Training: {TRAIN_START_DATE.date()} to {TRAIN_END_DATE.date()}")
    print(f"Test: {len(TEST_TIMES)} time points")
    print(f"Max steps per episode: {args.max_steps}")
    print(f"Output: {OUTPUT_BASE_DIR}")
    print(f"{'='*60}")
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # 创建结果管理器
    results_manager = MultiVarResultsManager(OUTPUT_BASE_DIR)
    
    if args.sequential or len(args.variables) == 1:
        # 顺序训练
        for var in args.variables:
            var_idx = VARIABLES.index(var)
            train_single_var_with_vis(var, var_idx, results_manager, device, args.max_steps)
    else:
        # 并行训练（使用线程）
        threads = []
        for var in args.variables:
            var_idx = VARIABLES.index(var)
            t = threading.Thread(
                target=train_single_var_with_vis,
                args=(var, var_idx, results_manager, device, args.max_steps)
            )
            threads.append(t)
            t.start()
        
        # 等待所有线程完成
        for t in threads:
            t.join()
    
    # 最终绘图
    print("\n" + "="*60)
    print("📊 Generating final comparison plots...")
    print("="*60)
    results_manager.plot_comparison("_final")
    results_manager.save_comparison_csv()
    
    print("\n" + "="*60)
    print("✅ All training complete!")
    print(f"📊 Plots saved to: {args.output_dir}/plots/")
    print("="*60)


if __name__ == '__main__':
    main()

