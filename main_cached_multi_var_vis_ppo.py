#!/usr/bin/env python
# main_cached_multi_var_vis_ppo.py
"""
Multi-variable cached PPO training with visualization.

Key changes vs DDPG version:
1) 6-hour step with short-term reward per step
2) Long-term reward at episode end (default 4 steps = 24 hours)
3) PPO actor-critic with Dirichlet policy
"""
import argparse
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os
import csv
import gc
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.environment_cached_multi_var_ppo import WeatherEnvCachedMultiVarPPO
from src.agent_multi_var_ppo import PPOAgentMultiVar
from src.config import *

# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Variable PPO Cached Training with Visualization")
    parser.add_argument("--max-steps", type=int, default=4,
                        help="Max steps per episode (default: 4)")
    parser.add_argument("--output-dir", "-o", type=str, default="./output_202602/singleinone_vts7_ppo_6h",
                        help="Output directory")
    parser.add_argument("--long-term-weight", type=float, default=1.0,
                        help="Long-term reward weight at episode end")
    return parser.parse_args()

# -------------------------------------------------------------------------
# PPO hyperparameters (local to this script)
# -------------------------------------------------------------------------
PPO_ACTOR_LR = 3e-4
PPO_CRITIC_LR = 1e-3
PPO_GAMMA = 0.99
PPO_LAMBDA = 0.95
PPO_CLIP_EPS = 0.2
PPO_ENTROPY_COEF = 0.01
PPO_VALUE_COEF = 0.5
PPO_UPDATE_EPOCHS = 4
PPO_MINIBATCH_SIZE = 64
PPO_MAX_GRAD_NORM = 0.5

# Output directories
OUTPUT_BASE_DIR = "./output_202602/singleinone_vts7_ppo_6h"
PLOT_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "plots")
EVAL_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "eval_results")
MODELS_DIR = os.path.join(OUTPUT_BASE_DIR, "models")
BEST_MODEL_DIR = os.path.join(OUTPUT_BASE_DIR, "best_model")

for d in [OUTPUT_BASE_DIR, PLOT_OUTPUT_DIR, EVAL_OUTPUT_DIR, MODELS_DIR, BEST_MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS


# -------------------------------------------------------------------------
# Logger
# -------------------------------------------------------------------------
class MultiVarTrainingLogger:
    def __init__(self):
        self.episode_rewards = []
        self.episode_r_main_norms = []
        self.episode_r_rank_norms = []
        self.episode_r_gain_norms = []
        self.var_weights_history = {var: [] for var in VARIABLES}
        self.step_rewards = []
        self.step_weights = []
        self.eval_results = []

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

        action_matrix = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        for var_idx, var in enumerate(VARIABLES):
            self.var_weights_history[var].append((self.current_episode, action_matrix[var_idx].copy()))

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


# -------------------------------------------------------------------------
# GPU memory monitor
# -------------------------------------------------------------------------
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
        allocated = [r['allocated_gb'] for r in self.records]

        ax.plot(range(len(allocated)), allocated, 'b-', linewidth=1.5, alpha=0.8)
        ax.set_xlabel('Record Index')
        ax.set_ylabel('GPU Memory Allocated (GB)')
        ax.set_title('GPU Memory Usage')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "gpu_memory_usage.png"), dpi=100)
        plt.close()


# -------------------------------------------------------------------------
# Plot helpers
# -------------------------------------------------------------------------
def plot_reward_curves(logger, save_path):
    if len(logger.episode_rewards) < 1:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    episodes = range(1, len(logger.episode_rewards) + 1)

    axes[0, 0].plot(episodes, logger.episode_rewards, 'b-', linewidth=1.5, alpha=0.8)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(episodes, logger.episode_r_main_norms, 'g-', linewidth=1.5, alpha=0.8)
    axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('r_main_norm')
    axes[0, 1].set_title('Main Reward (sMAPE-based)')
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(episodes, logger.episode_r_rank_norms, 'orange', linewidth=1.5, alpha=0.8)
    axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('r_rank_avg')
    axes[1, 0].set_title('Ranking Reward (avg)')
    axes[1, 0].grid(True, alpha=0.3)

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
    if len(logger.var_weights_history[VARIABLES[0]]) < 1:
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for var_idx, var in enumerate(VARIABLES):
        ax = axes[var_idx]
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
    if len(logger.eval_results) < 1:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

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
    print(f"Training log saved to: {csv_path}")


def plot_all_reward_components(logger, save_path):
    if len(logger.episode_rewards) < 1:
        print("Not enough data to plot")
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
    print(f"Reward components plot saved to: {save_path}")


def plot_episode_steps_multi_var(logger, episode, save_dir):
    step_data = [(s, r) for (e, s, r) in logger.step_rewards if e == episode]
    weight_data = [(s, w) for (e, s, w) in logger.step_weights if e == episode]

    if len(step_data) == 0:
        print(f"No step data found for episode {episode}")
        return

    steps = [s for s, _ in step_data]
    rewards_total = [r.get('reward_total', 0) for _, r in step_data]
    r_main = [r.get('r_main_norm', 0) for _, r in step_data]
    r_rank = [r.get('r_rank_avg', 0) for _, r in step_data]
    r_gain = [r.get('r_gain_avg', 0) for _, r in step_data]

    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle(f'Episode {episode} - Step-by-Step Details (Multi-Variable)', fontsize=16, fontweight='bold')

    ax1 = axes[0, 0]
    ax1.plot(steps, rewards_total, 'b-o', markersize=4, linewidth=1.5, alpha=0.8)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax1.set_xlabel('Step', fontsize=11)
    ax1.set_ylabel('Total Reward', fontsize=11)
    ax1.set_title('Total Reward per Step', fontsize=12)
    ax1.grid(True, alpha=0.3)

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

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for var_idx, var in enumerate(VARIABLES[:4]):
        ax = axes[1, var_idx] if var_idx < 2 else axes[2, var_idx - 2]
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
    print(f"Episode {episode} step details saved to: {save_path}")


def plot_recent_episodes_steps_multi_var(logger, save_dir, num_recent=5):
    if len(logger.episode_rewards) == 0:
        print("No episode data to plot")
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

        axes[0, 0].plot(steps, rewards, color=colors[idx],
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')
        axes[0, 1].plot(steps, cumsum_rewards, color=colors[idx],
                        linewidth=1.2, alpha=0.8, label=f'Ep {ep}')

        if len(weight_data) > 0:
            first_var_first_model_weights = [w[0, 0] for _, w in weight_data]
            axes[1, 0].plot(steps[:len(first_var_first_model_weights)], first_var_first_model_weights,
                            color=colors[idx], linewidth=1.2, alpha=0.8, label=f'Ep {ep}')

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
    print(f"Recent episodes step comparison saved to: {save_path}")


def save_step_level_csv_multi_var(logger, save_dir):
    csv_path = os.path.join(save_dir, "step_level_log.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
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

    print(f"Step-level log saved to: {csv_path}")


# -------------------------------------------------------------------------
# Silent cache load helpers
# -------------------------------------------------------------------------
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


def _load_gt_slice_silent(time):
    gt, _ = load_cached_weather_silent(time, VARIABLES)
    if gt is None:
        raise RuntimeError(f"Weather cache not found for {time}")
    return gt[:, :, :, :-1, :]


# -------------------------------------------------------------------------
# Evaluation for PPO
# -------------------------------------------------------------------------
def evaluate_multi_var_ppo(agent, test_time, device, max_steps_per_episode):
    current_time = test_time
    lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)

    ensemble_slices = []
    gt_slices = []
    weights_history = []

    for _ in range(max_steps_per_episode):
        weather_data, _ = load_cached_weather_silent(current_time, VARIABLES)
        if weather_data is None:
            raise RuntimeError(f"Weather cache not found for {current_time}")

        gt_slice = _load_gt_slice_silent(current_time + lead_time)
        gt_slices.append(gt_slice)

        individual_mses = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
        forecasts = {}
        for model_idx, name in enumerate(BASE_MODELS):
            forecast_full = load_cached_prediction_silent(name, current_time)
            if forecast_full is None:
                raise RuntimeError(f"Cache not found for {name} at {current_time}")
            if forecast_full.shape[1] != PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            forecast = forecast_full[:, 0:1, :, :, :]

            gt_h, gt_w = gt_slice.shape[3], gt_slice.shape[4]
            if forecast.shape[3] != gt_h or forecast.shape[4] != gt_w:
                forecast = forecast[:, :, :, :gt_h, :gt_w]

            forecasts[name] = forecast
            for var_idx in range(NUM_VARIABLES):
                diff = forecast[:, :, var_idx:var_idx+1, :, :] - gt_slice[:, :, var_idx:var_idx+1, :, :]
                rmse = np.sqrt(np.mean(diff ** 2))
                idx = var_idx * NUM_BASE_MODELS + model_idx
                individual_mses[idx] = rmse

        weather_tensor = torch.from_numpy(weather_data)
        if weather_tensor.dim() > 4:
            weather_tensor = weather_tensor.squeeze(0).squeeze(0)
        elif weather_tensor.dim() == 4:
            weather_tensor = weather_tensor.squeeze(0)

        state = {'weather_data': weather_tensor, 'model_mses': individual_mses}
        action, _, _, _ = agent.select_action(state, deterministic=True)
        weights_history.append(action.copy())

        action_matrix = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        ensemble_forecast = np.zeros_like(gt_slice)
        for var_idx in range(NUM_VARIABLES):
            var_weights = action_matrix[var_idx]
            var_ensemble = np.zeros_like(gt_slice[:, :, var_idx:var_idx+1, :, :])
            for model_idx, name in enumerate(BASE_MODELS):
                var_ensemble += var_weights[model_idx] * forecasts[name][:, :, var_idx:var_idx+1, :, :]
            ensemble_forecast[:, :, var_idx:var_idx+1, :, :] = var_ensemble

        ensemble_slices.append(ensemble_forecast)
        current_time += lead_time

    ensemble_full = np.concatenate(ensemble_slices, axis=1)
    gt_full = np.concatenate(gt_slices, axis=1)

    var_rmses = {}
    var_rmses_list = []
    for var_idx, var in enumerate(VARIABLES):
        var_rmse = np.sqrt(np.mean((ensemble_full[:, :, var_idx] - gt_full[:, :, var_idx]) ** 2))
        var_rmses[var] = var_rmse
        var_rmses_list.append(var_rmse)

    overall_rmse = np.sqrt(np.mean((ensemble_full - gt_full) ** 2))
    var_avg_rmse = np.mean(var_rmses_list)

    return var_rmses, overall_rmse, var_avg_rmse, weights_history


def save_eval_results_multi_var_ppo(episode, test_time, var_rmses, overall_rmse, var_avg_rmse, weights_history):
    csv_path = os.path.join(EVAL_OUTPUT_DIR, "eval_results.csv")
    is_new = not os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            header = ["Episode", "TestTime"] + [f"RMSE_{var}" for var in VARIABLES] + \
                     ["RMSE_Overall", "RMSE_VarAvg"]
            for step in range(len(weights_history)):
                for var in VARIABLES:
                    for model in BASE_MODELS:
                        header.append(f"Weight_s{step+1}_{var}_{model}")
            writer.writerow(header)

        row = [episode, test_time.strftime("%Y%m%d%H")]
        for var in VARIABLES:
            row.append(f"{var_rmses.get(var, 0):.6f}")
        row.append(f"{overall_rmse:.6f}")
        row.append(f"{var_avg_rmse:.6f}")

        for step_weights in weights_history:
            weights_matrix = step_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            for var_idx in range(NUM_VARIABLES):
                for model_idx in range(NUM_BASE_MODELS):
                    row.append(f"{weights_matrix[var_idx, model_idx]:.6f}")

        writer.writerow(row)


def save_eval_summary_multi_var(episode, avg_var_rmses, avg_overall_rmse, avg_var_avg_rmse):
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


# -------------------------------------------------------------------------
# Training
# -------------------------------------------------------------------------
def train_multi_var_vis_ppo(max_steps_per_episode=None, output_dir=None, long_term_weight=1.0):
    global PLOT_OUTPUT_DIR, EVAL_OUTPUT_DIR, MODELS_DIR, BEST_MODEL_DIR

    if max_steps_per_episode is None:
        max_steps_per_episode = 4
    if output_dir is None:
        output_dir = OUTPUT_BASE_DIR

    PLOT_OUTPUT_DIR = os.path.join(output_dir, "plots")
    EVAL_OUTPUT_DIR = os.path.join(output_dir, "eval_results")
    MODELS_DIR = os.path.join(output_dir, "models")
    BEST_MODEL_DIR = os.path.join(output_dir, "best_model")
    for d in [output_dir, PLOT_OUTPUT_DIR, EVAL_OUTPUT_DIR, MODELS_DIR, BEST_MODEL_DIR]:
        os.makedirs(d, exist_ok=True)

    print("=" * 60)
    print("Multi-Variable PPO Training (Visualization Mode)")
    print("=" * 60)
    print(f"Variables: {VARIABLES}")
    print(f"Total Weights: {TOTAL_WEIGHTS} ({NUM_VARIABLES} vars x {NUM_BASE_MODELS} models)")
    print(f"Training: {TRAIN_START_DATE.date()} to {TRAIN_END_DATE.date()}")
    print(f"Test: {len(TEST_TIMES)} time points")
    print(f"Max steps per episode: {max_steps_per_episode}")
    print(f"Output: {output_dir}")
    print("=" * 60)

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    logger = MultiVarTrainingLogger()
    gpu_monitor = GPUMemoryMonitor(PLOT_OUTPUT_DIR)

    env = WeatherEnvCachedMultiVarPPO(
        start_date=TRAIN_START_DATE,
        end_date=TRAIN_END_DATE,
        max_steps_per_episode=max_steps_per_episode,
        long_term_reward_weight=long_term_weight,
    )

    agent = PPOAgentMultiVar(
        actor_lr=PPO_ACTOR_LR,
        critic_lr=PPO_CRITIC_LR,
        gamma=PPO_GAMMA,
        gae_lambda=PPO_LAMBDA,
        clip_eps=PPO_CLIP_EPS,
        entropy_coef=PPO_ENTROPY_COEF,
        value_coef=PPO_VALUE_COEF,
        update_epochs=PPO_UPDATE_EPOCHS,
        minibatch_size=PPO_MINIBATCH_SIZE,
        max_grad_norm=PPO_MAX_GRAD_NORM,
    )

    best_rmse = float('inf')
    best_episode = 0
    scores_window = deque(maxlen=100)

    for i_episode in range(1, NUM_TRAINING_EPISODES + 1):
        gpu_monitor.record(i_episode, 'train_start', print_log=(i_episode % 10 == 1))
        logger.start_episode(i_episode)

        state, info = env.reset()
        episode_reward = 0

        for t in range(max_steps_per_episode):
            action, log_prob, value, action_matrix = agent.select_action(state, deterministic=False)
            next_state, reward, terminated, truncated, info = env.step(action)

            logger.log_step(info, action)
            agent.store_transition(state, action_matrix, log_prob, value, reward, terminated or truncated)

            state = next_state
            episode_reward += reward

            if terminated or truncated:
                break

        logger.end_episode()
        agent.update()
        gpu_monitor.record(i_episode, 'train_end', print_log=(i_episode % 10 == 1))

        scores_window.append(episode_reward)
        print(f"\rEpisode {i_episode} | Score: {episode_reward:.2f} | Avg100: {np.mean(scores_window):.2f}", end="")

        if i_episode % PLOT_INTERVAL == 0:
            print(f"\n{'=' * 60}")
            print(f"Episode {i_episode}: generating plots and summary...")
            print(f"{'=' * 60}")
            summary = logger.get_episode_summary(-1)
            if summary:
                print(f"Episode {i_episode} summary:")
                print(f"  Total Reward: {summary['total_reward']:.3f}")
                print(f"  r_main_norm: {summary['avg_r_main_norm']:.3f}")
                print(f"  r_rank_avg: {summary['avg_r_rank_norm']:.3f}")
                print(f"  r_gain_avg: {summary['avg_r_gain_norm']:.3f}")

            try:
                plot_reward_curves(logger, os.path.join(PLOT_OUTPUT_DIR, "reward_curves.png"))
                plot_weight_evolution_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "weight_evolution.png"))
                plot_all_reward_components(logger, os.path.join(PLOT_OUTPUT_DIR, "reward_components.png"))
                save_training_log_csv(logger, PLOT_OUTPUT_DIR)
                plot_episode_steps_multi_var(logger, i_episode, PLOT_OUTPUT_DIR)
                plot_recent_episodes_steps_multi_var(logger, PLOT_OUTPUT_DIR, num_recent=5)
                save_step_level_csv_multi_var(logger, PLOT_OUTPUT_DIR)
                print(f"All plots saved to: {PLOT_OUTPUT_DIR}")
            except Exception as e:
                import traceback
                print(f"Failed to update plots: {e}")
                traceback.print_exc()
            print(f"{'=' * 60}\n")

        if i_episode % TEST_INTERVAL == 0:
            print(f"\n{'=' * 40}")
            print(f"Evaluating at episode {i_episode}...")
            gpu_monitor.record(i_episode, 'eval_start', print_log=True)

            all_var_rmses = []
            all_overall_rmses = []
            all_var_avg_rmses = []

            for test_time in TEST_TIMES:
                try:
                    var_rmses, overall_rmse, var_avg_rmse, weights_history = evaluate_multi_var_ppo(
                        agent, test_time, device, max_steps_per_episode
                    )
                    all_var_rmses.append(var_rmses)
                    all_overall_rmses.append(overall_rmse)
                    all_var_avg_rmses.append(var_avg_rmse)
                    save_eval_results_multi_var_ppo(i_episode, test_time, var_rmses, overall_rmse, var_avg_rmse, weights_history)
                except Exception as e:
                    print(f"Eval failed for {test_time}: {e}")

            if len(all_overall_rmses) > 0:
                avg_overall_rmse = np.mean(all_overall_rmses)
                avg_var_avg_rmse = np.mean(all_var_avg_rmses)
                avg_var_rmses = {var: np.mean([r[var] for r in all_var_rmses]) for var in VARIABLES}

                logger.log_eval(i_episode, avg_var_rmses, avg_var_avg_rmse)
                save_eval_summary_multi_var(i_episode, avg_var_rmses, avg_overall_rmse, avg_var_avg_rmse)

                print(f"Avg RMSE (Overall): {avg_overall_rmse:.6f}")
                print(f"Avg RMSE (Var Avg): {avg_var_avg_rmse:.6f} (main metric)")
                for var in VARIABLES:
                    print(f"  {var}: {avg_var_rmses[var]:.6f}")

                if avg_var_avg_rmse < best_rmse:
                    best_rmse = avg_var_avg_rmse
                    best_episode = i_episode
                    agent.save(BEST_MODEL_DIR, "best")
                    print(f"New best! Episode {i_episode}, RMSE (VarAvg) {best_rmse:.6f}")

                plot_eval_rmse_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "eval_rmse.png"))

            gpu_monitor.record(i_episode, 'eval_end', print_log=True)
            print(f"{'=' * 40}\n")

        if i_episode % 10 == 0:
            agent.save(MODELS_DIR, str(i_episode))

    env.close()

    print("\n" + "=" * 60)
    print("Generating final plots...")
    print("=" * 60)
    try:
        plot_reward_curves(logger, os.path.join(PLOT_OUTPUT_DIR, "final_reward_curves.png"))
        plot_weight_evolution_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "final_weight_evolution.png"))
        plot_eval_rmse_by_var(logger, os.path.join(PLOT_OUTPUT_DIR, "final_eval_rmse.png"))
        plot_all_reward_components(logger, os.path.join(PLOT_OUTPUT_DIR, "final_reward_components.png"))
        save_training_log_csv(logger, PLOT_OUTPUT_DIR)
        plot_recent_episodes_steps_multi_var(logger, PLOT_OUTPUT_DIR, num_recent=10)
        save_step_level_csv_multi_var(logger, PLOT_OUTPUT_DIR)
        print(f"All final plots saved to: {PLOT_OUTPUT_DIR}")
    except Exception as e:
        print(f"Failed to generate final plots: {e}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best model: Episode {best_episode}, RMSE {best_rmse:.6f}")
    print(f"Plots saved to: {PLOT_OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    args = parse_args()
    train_multi_var_vis_ppo(
        max_steps_per_episode=args.max_steps,
        output_dir=args.output_dir,
        long_term_weight=args.long_term_weight,
    )
