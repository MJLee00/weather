#!/usr/bin/env python
# Train PPO with supervised actor init and frozen critic (offline pretrain).
import os
import sys
import argparse
import math
from datetime import datetime, timedelta
from collections import deque
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Dirichlet
from gymnasium import spaces

# Add project root to path (scripts/train -> scripts -> project_root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.environment_cached_multi_var_ppo import WeatherEnvCachedMultiVarPPO, load_cached_prediction
from src.networks_multi_var import CriticMultiVar, preprocess_input_multi_var
from src.networks import FeatureExtractor
from src.config import (
    DEVICE, TRAIN_START_DATE, TRAIN_END_DATE, NUM_TRAINING_EPISODES,
    VARIABLES, NUM_BASE_MODELS, CNN_FEATURE_CHANNELS, LATENT_DIM,
    BASE_MODELS, FORECAST_LEAD_TIME_HOURS, PREDICT_TIME,
    PREDICTION_CACHE_DIR, WEATHER_CACHE_DIR, TEST_TIMES,
)

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS
COARSE_POOL_HW = (50, 25)

# Keep cache paths aligned with supervised training script.
WEATHER_CACHE_DIR_LOCAL = WEATHER_CACHE_DIR
PREDICTION_CACHE_DIR_LOCAL = PREDICTION_CACHE_DIR

# Module-level train log path, set by main() so agent can write logs
_train_log_path = None


def _log(msg):
    """Print to console and append to train_log.txt when initialized."""
    print(msg)
    if _train_log_path:
        try:
            with open(_train_log_path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except OSError:
            pass


def _get_weather_cache_path_local(time, variables):
    var_str = "_".join(sorted(variables))
    time_str = time.strftime("%Y%m%d_%H%M%S")
    if WEATHER_CACHE_DIR_LOCAL.endswith(os.path.sep + "by_var") or WEATHER_CACHE_DIR_LOCAL.endswith("by_var"):
        base_path = os.path.join(WEATHER_CACHE_DIR_LOCAL, var_str, f"{time_str}.npz")
        by_var_path = base_path
    else:
        base_path = os.path.join(WEATHER_CACHE_DIR_LOCAL, var_str, f"{time_str}.npz")
        by_var_path = os.path.join(WEATHER_CACHE_DIR_LOCAL, "by_var", var_str, f"{time_str}.npz")

    if os.path.exists(base_path):
        return base_path
    if os.path.exists(by_var_path):
        return by_var_path
    return base_path


def load_cached_weather_silent(time, variables):
    cache_path = _get_weather_cache_path_local(time, variables)
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached["weather_data"], cached["coords"].item()
    return None, None


def _get_prediction_cache_path_local(model_name, start_time):
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    model_cache_dir = os.path.join(PREDICTION_CACHE_DIR_LOCAL, model_name)
    return os.path.join(model_cache_dir, f"{time_str}.npy")


def load_cached_prediction_silent(model_name, start_time):
    cache_path = _get_prediction_cache_path_local(model_name, start_time)
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return None


def _squeeze_weather(arr):
    if arr is None:
        return None
    if arr.ndim > 4:
        arr = arr.squeeze(0).squeeze(0)
    elif arr.ndim == 4:
        arr = arr.squeeze(0)
    return arr


def _forecast_lead0(forecast_full):
    if forecast_full.shape[1] != PREDICT_TIME:
        forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
    lead0 = forecast_full[:, 0, :, :, :]  # (1, V, H, W)
    return lead0.squeeze(0)


def _crop_to_min_hw(arrays):
    min_h = min(a.shape[-2] for a in arrays)
    min_w = min(a.shape[-1] for a in arrays)
    return [a[..., :min_h, :min_w] for a in arrays]


def get_ground_truth_24h_silent(start_time):
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        gt_list.append(cached_weather)
    gt = np.concatenate(gt_list, axis=1)
    if gt.shape[3] == 720:
        gt = gt[:, :, :, :-1, :]
    return gt


def compute_historical_mses_24h_map(historical_time):
    historical_gt = get_ground_truth_24h_silent(historical_time)
    mses = [[None for _ in range(NUM_BASE_MODELS)] for _ in range(len(VARIABLES))]

    for model_idx, name in enumerate(BASE_MODELS):
        forecast_full = load_cached_prediction_silent(name, historical_time)
        if forecast_full is None:
            raise RuntimeError(f"Cache not found for {name} at {historical_time}")

        if forecast_full.shape[1] > PREDICT_TIME:
            forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]

        for var_idx in range(len(VARIABLES)):
            var_f = forecast_full[:, :, var_idx:var_idx + 1, :, :]
            var_gt = historical_gt[:, :, var_idx:var_idx + 1, :, :]

            if var_f.shape[1] != var_gt.shape[1]:
                min_time = min(var_f.shape[1], var_gt.shape[1])
                var_f = var_f[:, :min_time, :, :, :]
                var_gt = var_gt[:, :min_time, :, :, :]

            if var_f.shape[3] == 720 and var_gt.shape[3] == 719:
                var_f = var_f[:, :, :, :-1, :]
            elif var_f.shape[3] != var_gt.shape[3]:
                min_dim = min(var_f.shape[3], var_gt.shape[3])
                var_f = var_f[:, :, :, :min_dim, :]
                var_gt = var_gt[:, :, :, :min_dim, :]
            if var_f.shape[4] != var_gt.shape[4]:
                min_dim = min(var_f.shape[4], var_gt.shape[4])
                var_f = var_f[:, :, :, :, :min_dim]
                var_gt = var_gt[:, :, :, :, :min_dim]

            mse_map = np.mean((var_f - var_gt) ** 2, axis=1)
            mse_map = mse_map.squeeze(0).squeeze(0)
            mses[var_idx][model_idx] = mse_map.astype(np.float32)

    stacked = []
    for var_idx in range(len(VARIABLES)):
        maps = mses[var_idx]
        min_h = min(m.shape[0] for m in maps)
        min_w = min(m.shape[1] for m in maps)
        maps = [m[:min_h, :min_w] for m in maps]
        stacked.append(np.stack(maps, axis=0))
    return np.stack(stacked, axis=0)


def evaluate_actor_rmse(agent, eval_env, test_times):
    agent.actor.eval()
    rmse_sums = np.zeros(NUM_VARIABLES, dtype=np.float64)
    counts = np.zeros(NUM_VARIABLES, dtype=np.int64)
    failed = 0

    with torch.no_grad():
        for t in test_times:
            try:
                eval_env.prev_ensemble = None
                eval_env._obs_hw = None
                eval_env._action_hw = None

                mses_map = eval_env._compute_mses_map_for_time(t)
                obs = eval_env._get_observation(t, mses_map)
                action_map, _log_prob, _value = agent.select_action(obs, deterministic=True)

                forecasts_stack = eval_env._load_forecasts_for_time(t)
                gt_time = t + eval_env.lead_time
                gt_data, _ = eval_env.get_cur_weather(gt_time)
                gt_data = _squeeze_weather(gt_data.cpu().numpy())

                target_h = min(gt_data.shape[-2], forecasts_stack.shape[-2])
                target_w = min(gt_data.shape[-1], forecasts_stack.shape[-1])
                forecasts_stack = forecasts_stack[..., :target_h, :target_w]
                gt_data = gt_data[..., :target_h, :target_w]

                expanded_action = eval_env._expand_coarse_action(action_map, (target_h, target_w))

                ensemble = np.zeros_like(gt_data, dtype=np.float32)
                for var_idx in range(NUM_VARIABLES):
                    for model_idx in range(NUM_BASE_MODELS):
                        ensemble[var_idx] += expanded_action[var_idx, model_idx] * forecasts_stack[model_idx, var_idx]

                diff = ensemble - gt_data
                rmse = np.sqrt(np.mean(diff ** 2, axis=(1, 2)))
                rmse_sums += rmse
                counts += 1
            except Exception:
                failed += 1
                continue

    agent.actor.train()
    avg_rmses = {}
    for idx, var in enumerate(VARIABLES):
        avg_rmses[var] = float(rmse_sums[idx] / max(1, counts[idx]))
    overall = float(np.mean(list(avg_rmses.values()))) if avg_rmses else float("inf")
    return overall, avg_rmses, failed


class Stage1FeatureNet(nn.Module):
    """Stage1: channel-concat V*(1+M), single forward → var_features (B,V,C,H,W)."""
    def __init__(self, feature_channels=24, hidden_channels=8):
        super().__init__()
        self.feature_channels = feature_channels
        in_ch = NUM_VARIABLES * (1 + NUM_BASE_MODELS)
        out_ch = NUM_VARIABLES * feature_channels
        self.shared_net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, out_ch, kernel_size=1),
        )

    def forward(self, weather_data, model_mses):
        weather_data = preprocess_input_multi_var(weather_data)
        batch_size, num_vars, height, width = weather_data.shape
        x = torch.cat([weather_data.unsqueeze(2), model_mses], dim=2)
        x = x.view(batch_size, NUM_VARIABLES * (1 + NUM_BASE_MODELS), height, width)
        out = self.shared_net(x)
        return out.view(batch_size, NUM_VARIABLES, self.feature_channels, height, width)


class Stage2WeightNet(nn.Module):
    """Stage2: channel-concat V*(M+C), single forward → Dirichlet concentration maps."""
    def __init__(self, stage1_channels=24, hidden_channels=32, min_concentration=0.01):
        super().__init__()
        self.min_concentration = min_concentration
        in_ch = NUM_VARIABLES * (NUM_BASE_MODELS + stage1_channels)
        out_ch = NUM_VARIABLES * NUM_BASE_MODELS
        self.shared_net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, out_ch, kernel_size=1),
        )

    def forward(self, var_features, forecasts):
        if forecasts.dim() != 5:
            raise ValueError(f"Expected forecasts 5D, got {forecasts.shape}")
        batch_size, _, num_vars, height, width = forecasts.shape
        forecasts_v = forecasts.permute(0, 2, 1, 3, 4)
        x = torch.cat([forecasts_v, var_features], dim=2)
        x = x.view(batch_size, NUM_VARIABLES * (NUM_BASE_MODELS + var_features.size(2)), height, width)
        logits = self.shared_net(x)
        concentration = F.softplus(logits) + self.min_concentration
        return concentration.view(batch_size, NUM_VARIABLES, NUM_BASE_MODELS, height, width)


class TwoStageActor(nn.Module):
    def __init__(
        self,
        stage2_hidden=32,
        stage1_channels=24,
        stage1_hidden=8,
        min_concentration=0.01,
        coarse_pool_hw=COARSE_POOL_HW,
    ):
        super().__init__()
        self.stage1 = Stage1FeatureNet(feature_channels=stage1_channels, hidden_channels=stage1_hidden)
        self.stage2 = Stage2WeightNet(
            stage1_channels=stage1_channels,
            hidden_channels=stage2_hidden,
            min_concentration=min_concentration,
        )
        self.coarse_pool = nn.AvgPool2d(
            kernel_size=coarse_pool_hw,
            stride=coarse_pool_hw,
            ceil_mode=True,
            count_include_pad=False,
        )

    def forward(self, weather_data, model_mses, forecasts):
        var_features = self.stage1(weather_data, model_mses)
        concentration_map = self.stage2(var_features, forecasts)
        batch_size, num_vars, num_models, height, width = concentration_map.shape
        pooled = concentration_map.view(batch_size, num_vars * num_models, height, width)
        pooled = self.coarse_pool(pooled)
        coarse_h, coarse_w = pooled.shape[-2], pooled.shape[-1]
        coarse_map = pooled.view(batch_size, num_vars, num_models, coarse_h, coarse_w)
        return concentration_map, coarse_map


def _preprocess_input_legacy(x):
    if x.dim() == 6:
        x = x.squeeze(1).squeeze(1)
    elif x.dim() == 5:
        x = x.squeeze(1)
    while x.dim() < 4:
        x = x.unsqueeze(0)
    return x


class LegacyCritic(nn.Module):
    """Critic compatible with src/networks.py state_dict."""
    def __init__(self, in_channels=len(VARIABLES)):
        super().__init__()
        self.feature_extractor = FeatureExtractor(in_channels, CNN_FEATURE_CHANNELS)
        feature_dim = CNN_FEATURE_CHANNELS
        state_action_dim = feature_dim + NUM_BASE_MODELS + NUM_BASE_MODELS

        self.ln1 = nn.LayerNorm(state_action_dim)
        self.fc1 = nn.Linear(state_action_dim, LATENT_DIM)
        self.ln2 = nn.LayerNorm(LATENT_DIM)
        self.fc2 = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.ln3 = nn.LayerNorm(LATENT_DIM)
        self.fc3 = nn.Linear(LATENT_DIM, 1)

    def forward(self, weather_data, model_mses, action):
        weather_data = _preprocess_input_legacy(weather_data)
        weather_features = self.feature_extractor(weather_data)
        state_action = torch.cat([weather_features, model_mses, action], dim=1)
        x = F.relu(self.fc1(self.ln1(state_action)))
        x = F.relu(self.fc2(self.ln2(x)))
        q_value = self.fc3(self.ln3(x))
        return q_value


class WeatherEnvWithForecasts(WeatherEnvCachedMultiVarPPO):
    """
    PPO environment with per-pixel weight maps.
    Observation includes:
    - weather_data: previous-step ensemble prediction (first step uses current GT)
    - model_mses: 24h historical MSE maps aligned with supervised script
    - forecasts: current-time model forecasts (lead0)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prev_ensemble = None
        self._obs_hw = None
        self.coarse_kernel = COARSE_POOL_HW
        self._action_hw = None

    def _compute_coarse_hw(self, height, width):
        return (
            int(math.ceil(height / self.coarse_kernel[0])),
            int(math.ceil(width / self.coarse_kernel[1])),
        )

    def _update_spaces(self, height, width):
        self._obs_hw = (height, width)
        self._action_hw = self._compute_coarse_hw(height, width)
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(NUM_VARIABLES, NUM_BASE_MODELS, self._action_hw[0], self._action_hw[1]),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict({
            "weather_data": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(NUM_VARIABLES, height, width),
                dtype=np.float32,
            ),
            "model_mses": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(NUM_VARIABLES, NUM_BASE_MODELS, height, width),
                dtype=np.float32,
            ),
            "forecasts": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(NUM_BASE_MODELS, NUM_VARIABLES, height, width),
                dtype=np.float32,
            ),
        })

    def get_cur_weather(self, time):
        cached_weather, cached_coords = load_cached_weather_silent(time, VARIABLES)
        if cached_weather is None:
            raise FileNotFoundError(f"Weather cache not found for {time}")
        weather_tensor = torch.from_numpy(cached_weather)
        return weather_tensor, cached_coords

    def _load_forecasts_for_time(self, time):
        forecasts_list = []
        for name in self.base_model_names:
            forecast_full = load_cached_prediction_silent(name, time)
            if forecast_full is None:
                forecast_full = load_cached_prediction(name, time)
            lead0 = _forecast_lead0(forecast_full)
            forecasts_list.append(lead0)
        forecasts_list = _crop_to_min_hw(forecasts_list)
        return np.stack(forecasts_list, axis=0).astype(np.float32)  # (M, V, H, W)

    def _normalize_action_map(self, action_map):
        action_map = np.clip(action_map, 1e-6, 1.0)
        denom = action_map.sum(axis=1, keepdims=True)
        return action_map / denom

    def _expand_coarse_action(self, action_map, target_hw):
        if action_map.shape[-2:] == target_hw:
            return action_map
        k_h, k_w = self.coarse_kernel
        expanded = np.repeat(action_map, k_h, axis=-2)
        expanded = np.repeat(expanded, k_w, axis=-1)
        return expanded[..., :target_hw[0], :target_hw[1]]

    def _compute_mses_map_for_time(self, time):
        historical_time = time - self.lead_time * PREDICT_TIME
        return compute_historical_mses_24h_map(historical_time)

    def _get_observation(self, time, mses_map):
        if self.prev_ensemble is None:
            weather_now, _ = self.get_cur_weather(time)
            weather_now = _squeeze_weather(weather_now.cpu().numpy())
        else:
            weather_now = self.prev_ensemble

        forecasts = self._load_forecasts_for_time(time)
        weather_now, mses_map, forecasts = _crop_to_min_hw([weather_now, mses_map, forecasts])

        if self.prev_ensemble is not None:
            self.prev_ensemble = weather_now

        if self._obs_hw is None:
            self._update_spaces(weather_now.shape[-2], weather_now.shape[-1])

        return {
            "weather_data": torch.from_numpy(weather_now.astype(np.float32)),
            "model_mses": mses_map.astype(np.float32),
            "forecasts": forecasts.astype(np.float32),
        }

    def reset(self, seed=None, options=None):
        super(WeatherEnvCachedMultiVarPPO, self).reset(seed=seed)

        total_hours = (self.end_date - self.start_date).total_seconds() / 3600.0
        max_start_steps = int(total_hours // FORECAST_LEAD_TIME_HOURS) - self.max_steps_per_episode
        max_start_steps = max(0, max_start_steps)
        min_start_steps = PREDICT_TIME
        if max_start_steps < min_start_steps:
            min_start_steps = 0

        if max_start_steps > min_start_steps:
            random_step = int(self.np_random.integers(min_start_steps, max_start_steps + 1))
        else:
            random_step = min_start_steps

        self.current_time = self.start_date + self.lead_time * random_step
        self.episode_start_time = self.current_time
        self.step_count = 0
        self._reset_long_term_accumulators()

        initial_mses = self._compute_mses_map_for_time(self.current_time)
        weather_now, _ = self.get_cur_weather(self.current_time)
        self.prev_ensemble = _squeeze_weather(weather_now.cpu().numpy())
        observation = self._get_observation(self.current_time, initial_mses)

        info = {
            "start_time": self.current_time,
            "current_time": self.current_time,
        }
        return observation, info

    def step(self, action):
        action_map = action.detach().cpu().numpy() if torch.is_tensor(action) else np.asarray(action)
        if action_map.ndim == 1:
            if self._action_hw is None:
                raise ValueError("Action shape unknown; cannot reshape flat action map.")
            action_map = action_map.reshape(NUM_VARIABLES, NUM_BASE_MODELS, *self._action_hw)
        action_map = self._normalize_action_map(action_map)

        gt_time = self.current_time + self.lead_time
        gt_data, _ = self.get_cur_weather(gt_time)
        gt_data = _squeeze_weather(gt_data.cpu().numpy())

        forecasts_stack = self._load_forecasts_for_time(self.current_time)

        if self._obs_hw is None:
            self._obs_hw = (gt_data.shape[-2], gt_data.shape[-1])
            self._action_hw = self._compute_coarse_hw(self._obs_hw[0], self._obs_hw[1])

        target_h = min(self._obs_hw[0], gt_data.shape[-2], forecasts_stack.shape[-2])
        target_w = min(self._obs_hw[1], gt_data.shape[-1], forecasts_stack.shape[-1])
        gt_data = gt_data[..., :target_h, :target_w]
        forecasts_stack = forecasts_stack[..., :target_h, :target_w]

        expanded_action = self._expand_coarse_action(action_map, (target_h, target_w))

        ensemble_forecast = np.zeros_like(gt_data, dtype=np.float32)
        for var_idx in range(NUM_VARIABLES):
            for model_idx in range(NUM_BASE_MODELS):
                ensemble_forecast[var_idx] += expanded_action[var_idx, model_idx] * forecasts_stack[model_idx, var_idx]

        individual_metrics = {}
        for model_idx, name in enumerate(self.base_model_names):
            individual_metrics[name] = {}
            for var_idx in range(NUM_VARIABLES):
                var_forecast = forecasts_stack[model_idx, var_idx]
                var_gt = gt_data[var_idx]
                individual_metrics[name][var_idx] = self.calculate_detailed_metrics(var_forecast, var_gt)

        denominator = (np.abs(ensemble_forecast) + np.abs(gt_data)) / 2.0
        smape_map = np.abs(ensemble_forecast - gt_data) / (denominator + 1e-6)
        delta_t = np.mean(smape_map)
        r_main_norm = self._calc_r_main_norm(delta_t, self.error_buffer_short)

        r_rank_sum = 0.0
        r_gain_sum = 0.0
        for var_idx in range(NUM_VARIABLES):
            rmse_list = np.array([individual_metrics[name][var_idx]["rmse"] for name in self.base_model_names])
            ensemble_rmse = np.sqrt(np.mean((ensemble_forecast[var_idx] - gt_data[var_idx]) ** 2))
            rp = np.sum(rmse_list < ensemble_rmse)
            r_rank_norm = 1 - 2 * (rp / len(rmse_list))
            r_rank_sum += r_rank_norm

            best_single_rmse = rmse_list.min()
            r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
            r_gain_sum += r_gain

        r_rank_avg = r_rank_sum / NUM_VARIABLES
        r_gain_avg = r_gain_sum / NUM_VARIABLES
        reward_short = r_main_norm + r_rank_avg + r_gain_avg

        self.long_term_smape_sum += smape_map.sum()
        self.long_term_smape_count += smape_map.size

        for var_idx in range(NUM_VARIABLES):
            diff_ens = ensemble_forecast[var_idx] - gt_data[var_idx]
            self.long_term_sse_ensemble[var_idx] += np.sum(diff_ens ** 2)
            self.long_term_count_per_var[var_idx] += diff_ens.size

            for model_idx in range(NUM_BASE_MODELS):
                diff_m = forecasts_stack[model_idx, var_idx] - gt_data[var_idx]
                self.long_term_sse_models[model_idx, var_idx] += np.sum(diff_m ** 2)

        prev_time = self.current_time
        self.current_time += self.lead_time
        self.step_count += 1

        terminated = self.step_count >= self.max_steps_per_episode
        truncated = False

        reward_long = 0.0
        r_main_norm_long = 0.0
        r_rank_avg_long = 0.0
        r_gain_avg_long = 0.0
        if terminated and self.long_term_smape_count > 0:
            delta_t_long = self.long_term_smape_sum / self.long_term_smape_count
            r_main_norm_long = self._calc_r_main_norm(delta_t_long, self.error_buffer_long)

            r_rank_sum_long = 0.0
            r_gain_sum_long = 0.0
            for var_idx in range(NUM_VARIABLES):
                count = max(1, self.long_term_count_per_var[var_idx])
                ensemble_rmse = np.sqrt(self.long_term_sse_ensemble[var_idx] / count)
                rmse_list = []
                for model_idx in range(NUM_BASE_MODELS):
                    rmse = np.sqrt(self.long_term_sse_models[model_idx, var_idx] / count)
                    rmse_list.append(rmse)
                rmse_list = np.array(rmse_list)

                rp = np.sum(rmse_list < ensemble_rmse)
                r_rank_norm = 1 - 2 * (rp / len(rmse_list))
                r_rank_sum_long += r_rank_norm

                best_single_rmse = rmse_list.min()
                r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
                r_gain_sum_long += r_gain

            r_rank_avg_long = r_rank_sum_long / NUM_VARIABLES
            r_gain_avg_long = r_gain_sum_long / NUM_VARIABLES
            reward_long = r_main_norm_long + r_rank_avg_long + r_gain_avg_long

        reward = reward_short + self.long_term_reward_weight * reward_long

        self.prev_ensemble = ensemble_forecast.astype(np.float32)
        next_mses = self._compute_mses_map_for_time(self.current_time)
        next_observation = self._get_observation(self.current_time, next_mses)

        info = {
            "variables": VARIABLES,
            "action_map": action_map.copy(),
            "gt_next": gt_data.astype(np.float32),
            "reward_details": {
                "r_main_norm": r_main_norm,
                "r_rank_avg": r_rank_avg,
                "r_gain_avg": r_gain_avg,
                "reward_short": reward_short,
                "reward_long": reward_long,
                "r_main_norm_long": r_main_norm_long,
                "r_rank_avg_long": r_rank_avg_long,
                "r_gain_avg_long": r_gain_avg_long,
                "reward_total": reward,
            },
            "prev_time": prev_time,
            "current_time": self.current_time,
        }

        return next_observation, reward, terminated, truncated, info


class PPOMemory:
    def __init__(self):
        self.weather_data = []
        self.model_mses = []
        self.forecasts = []
        self.actions = []
        self.gt_next = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

    def store(self, weather_data, model_mses, forecasts, action_map, gt_next, log_prob, value, reward, done):
        self.weather_data.append(weather_data.cpu())
        self.model_mses.append(torch.from_numpy(model_mses).float())
        self.forecasts.append(torch.from_numpy(forecasts).float())
        self.actions.append(torch.from_numpy(action_map).float())
        self.gt_next.append(torch.from_numpy(gt_next).float())
        self.log_probs.append(torch.tensor(log_prob, dtype=torch.float32))
        self.values.append(torch.tensor(value, dtype=torch.float32))
        self.rewards.append(torch.tensor(reward, dtype=torch.float32))
        self.dones.append(torch.tensor(done, dtype=torch.float32))

    def clear(self):
        self.weather_data.clear()
        self.model_mses.clear()
        self.forecasts.clear()
        self.actions.clear()
        self.gt_next.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()

    def __len__(self):
        return len(self.rewards)


class FrozenCriticPPOAgent:
    def __init__(
        self,
        actor_lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.01,
        update_epochs=4,
        minibatch_size=32,
        grad_accum_steps=1,
        max_grad_norm=0.5,
        min_concentration=0.01,
        actor_ckpt=None,
        critic_ckpt=None,
        allow_partial_actor=False,
        sup_loss_weight=1.0,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = max_grad_norm

        self.actor = TwoStageActor(min_concentration=min_concentration).to(DEVICE)
        self.critic_mode = "multi_var"
        self.critic = CriticMultiVar().to(DEVICE)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.sup_loss_weight = sup_loss_weight

        if actor_ckpt:
            self._load_actor(actor_ckpt, allow_partial=allow_partial_actor)
        if critic_ckpt:
            self._load_critic(critic_ckpt)

        for param in self.critic.parameters():
            param.requires_grad = False
        self.critic.eval()

        self.memory = PPOMemory()

    def _load_actor(self, path, allow_partial=False):
        ckpt = torch.load(path, map_location=DEVICE)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt_state = ckpt["state_dict"]
        else:
            ckpt_state = ckpt

        actor_state = self.actor.state_dict()
        matched = {k: v for k, v in ckpt_state.items() if k in actor_state and v.shape == actor_state[k].shape}

        if not matched:
            msg = (
                f"No compatible actor weights found in: {path}\n"
                f"Expected TwoStageActor params; checkpoint keys look incompatible."
            )
            if allow_partial:
                _log(f"[WARN] {msg} Proceeding with random init.")
                return
            raise ValueError(msg)

        actor_state.update(matched)
        self.actor.load_state_dict(actor_state)
        _log(f"✅ Loaded actor weights: {len(matched)}/{len(actor_state)} tensors from {path}")

    def _load_critic(self, path):
        ckpt = torch.load(path, map_location=DEVICE)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt_state = ckpt["state_dict"]
        else:
            ckpt_state = ckpt
        self.critic.load_state_dict(ckpt_state)
        self.critic_mode = "multi_var"
        _log(f"✅ Loaded frozen critic (multi-var) from {path}")

    def _reduce_mses_map(self, mses_map):
        return mses_map.mean(dim=(-1, -2)).view(mses_map.size(0), -1)

    def _reduce_action_map(self, action_map):
        return action_map.mean(dim=(-1, -2)).view(action_map.size(0), -1)

    def _flatten_action_map(self, action_map):
        action_perm = action_map.permute(0, 1, 3, 4, 2)
        return action_perm.reshape(-1, NUM_BASE_MODELS)

    def _reduce_to_single_weights(self, tensor_16):
        reshaped = tensor_16.view(-1, NUM_VARIABLES, NUM_BASE_MODELS)
        return reshaped.mean(dim=1)

    def _critic_value(self, weather_data, model_mses, action_flat):
        if self.critic_mode == "legacy":
            model_mses_4 = self._reduce_to_single_weights(model_mses)
            action_4 = self._reduce_to_single_weights(action_flat)
            return self.critic(weather_data, model_mses_4, action_4).squeeze(-1)
        return self.critic(weather_data, model_mses, action_flat).squeeze(-1)

    def _get_actor_maps(self, weather_data, model_mses_map, forecasts):
        weather_data_4d = preprocess_input_multi_var(weather_data)
        full_conc, coarse_conc = self.actor(weather_data_4d, model_mses_map, forecasts)
        return full_conc, coarse_conc

    def _get_dist(self, coarse_conc):
        concentration = coarse_conc.permute(0, 1, 3, 4, 2)
        flat_concentration = concentration.reshape(-1, NUM_BASE_MODELS)
        dist = Dirichlet(flat_concentration)
        return dist, concentration.shape

    def select_action(self, state, deterministic=False):
        weather_data = state["weather_data"]
        model_mses = state["model_mses"]
        forecasts_np = state["forecasts"]

        weather_data = weather_data.unsqueeze(0).to(DEVICE)
        model_mses = torch.from_numpy(model_mses).float().unsqueeze(0).to(DEVICE)
        forecasts = torch.from_numpy(forecasts_np).float().unsqueeze(0).to(DEVICE)

        self.actor.eval()
        with torch.no_grad():
            full_conc, coarse_conc = self._get_actor_maps(weather_data, model_mses, forecasts)
            dist, shape = self._get_dist(coarse_conc)
            if deterministic:
                action_flat = dist.concentration / dist.concentration.sum(dim=-1, keepdim=True)
            else:
                action_flat = dist.sample()
            bsz, num_vars, height, width, _ = shape
            log_prob = dist.log_prob(action_flat).view(bsz, num_vars, height, width).sum(dim=(1, 2, 3))
            action_map = action_flat.view(bsz, num_vars, height, width, NUM_BASE_MODELS).permute(0, 1, 4, 2, 3)
            model_mses_flat = self._reduce_mses_map(model_mses)
            action_flat_for_critic = self._reduce_action_map(action_map)
            value = self._critic_value(weather_data, model_mses_flat, action_flat_for_critic)
        self.actor.train()

        action_map_np = action_map.squeeze(0).cpu().numpy()
        return action_map_np, log_prob.item(), value.item()

    def store_transition(self, state, action_map, gt_next, log_prob, value, reward, done):
        self.memory.store(
            state["weather_data"],
            state["model_mses"],
            state["forecasts"],
            action_map,
            gt_next,
            log_prob,
            value,
            reward,
            done,
        )

    def update(self):
        if len(self.memory) == 0:
            return

        def _run_update(grad_accum_steps):
            weather_batch = torch.stack(self.memory.weather_data).to(DEVICE)
            model_mses_batch = torch.stack(self.memory.model_mses).to(DEVICE)
            forecasts_batch = torch.stack(self.memory.forecasts).to(DEVICE)
            actions_batch = torch.stack(self.memory.actions).to(DEVICE)
            gt_batch = torch.stack(self.memory.gt_next).to(DEVICE)
            old_log_probs = torch.stack(self.memory.log_probs).to(DEVICE)
            values = torch.stack(self.memory.values).to(DEVICE)
            rewards = torch.stack(self.memory.rewards).to(DEVICE)
            dones = torch.stack(self.memory.dones).to(DEVICE)

            advantages, _returns = self._compute_gae(rewards, values, dones)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            def _compute_total_loss(batch_idx):
                full_conc, coarse_conc = self._get_actor_maps(
                    weather_batch[batch_idx],
                    model_mses_batch[batch_idx],
                    forecasts_batch[batch_idx],
                )
                dist, shape = self._get_dist(coarse_conc)
                action_flat = self._flatten_action_map(actions_batch[batch_idx])
                bsz, num_vars, height, width, _ = shape
                log_probs = dist.log_prob(action_flat).view(bsz, num_vars, height, width).sum(dim=(1, 2, 3))
                entropy = dist.entropy().view(bsz, num_vars, height, width).sum(dim=(1, 2, 3))
                ratio = torch.exp(log_probs - old_log_probs[batch_idx])

                surr1 = ratio * advantages[batch_idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages[batch_idx]
                actor_loss = -(torch.min(surr1, surr2) + self.entropy_coef * entropy).mean()

                full_weights = full_conc / full_conc.sum(dim=2, keepdim=True)
                forecasts_v = forecasts_batch[batch_idx].permute(0, 2, 1, 3, 4)
                ensemble_full = (full_weights * forecasts_v).sum(dim=2)
                gt_target = gt_batch[batch_idx]
                if ensemble_full.shape[-2:] != gt_target.shape[-2:]:
                    min_h = min(ensemble_full.shape[-2], gt_target.shape[-2])
                    min_w = min(ensemble_full.shape[-1], gt_target.shape[-1])
                    ensemble_full = ensemble_full[..., :min_h, :min_w]
                    gt_target = gt_target[..., :min_h, :min_w]
                sup_loss = F.mse_loss(ensemble_full, gt_target)
                return actor_loss + self.sup_loss_weight * sup_loss

            num_samples = len(rewards)
            indices = np.arange(num_samples)

            for _ in range(self.update_epochs):
                np.random.shuffle(indices)
                for start in range(0, num_samples, self.minibatch_size):
                    batch_idx = indices[start:start + self.minibatch_size]
                    splits = np.array_split(batch_idx, grad_accum_steps)
                    splits = [s for s in splits if len(s) > 0]
                    if not splits:
                        continue
                    scale = 1.0 / len(splits)
                    self.actor_optimizer.zero_grad()
                    for micro_idx in splits:
                        loss = _compute_total_loss(micro_idx) * scale
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    self.actor_optimizer.step()

        attempts = [self.grad_accum_steps]
        for factor in (2, 4, 8):
            next_val = self.grad_accum_steps * factor
            if next_val not in attempts:
                attempts.append(next_val)
        for idx, accum in enumerate(attempts):
            try:
                _run_update(accum)
                self.grad_accum_steps = accum
                break
            except RuntimeError as err:
                if "out of memory" not in str(err).lower():
                    raise
                if idx == len(attempts) - 1:
                    raise
                _log(f"[WARN] OOM during PPO update. Retrying with grad_accum_steps={attempts[idx + 1]}...")
                self.actor_optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

        self.memory.clear()

    def _compute_gae(self, rewards, values, dones):
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        next_value = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
            next_value = values[t]
        returns = advantages + values
        return advantages.detach(), returns.detach()

    def save_actor(self, directory, tag=""):
        os.makedirs(directory, exist_ok=True)
        suffix = f"_{tag}" if tag else ""
        torch.save(self.actor.state_dict(), os.path.join(directory, f"ppo_actor_multi_var{suffix}.pth"))


def parse_args():
    parser = argparse.ArgumentParser(description="PPO training with supervised actor init and frozen offline critic")
    parser.add_argument("--actor-checkpoint", type=str,
                        default="/data/work/wrm/project/weather-main/output_202602/supervised_actor_6h_two_stage_cont_20ep/models/best_actor.pth")
    parser.add_argument("--critic-checkpoint", type=str,
                        default="/data/work/wrm/project/weather-main/output_202602/critic_only_pretrain_16w/models/critic_pretrained_best.pth")
    parser.add_argument("--output-dir", type=str,
                        default="/data/work/wrm/project/weather-main/output_202602/ppo_two_stage_actor_frozen_critic")
    parser.add_argument("--episodes", type=int, default=NUM_TRAINING_EPISODES)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--long-term-weight", type=float, default=1.0)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--min-concentration", type=float, default=0.01)
    parser.add_argument("--sup-loss-weight", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--allow-partial-actor", action="store_true",
                        help="Allow partial actor load if checkpoint is incompatible")
    return parser.parse_args()


def main():
    global _train_log_path
    args = parse_args()

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    models_dir = os.path.join(args.output_dir, "models")
    logs_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    train_log_path = os.path.join(logs_dir, "train_log.txt")
    _train_log_path = train_log_path

    with open(train_log_path, "w", encoding="utf-8") as f:
        f.write("PPO Training (TwoStageActor + Frozen Critic)\n")
        f.write(f"Started: {datetime.now().isoformat()}\n")
        f.write(f"Episodes: {args.episodes}, Max steps: {args.max_steps}\n")
        f.write("=" * 60 + "\n")

    _log("=" * 60)
    _log("PPO Training (TwoStageActor Init + Frozen Offline Critic)")
    _log("=" * 60)
    _log(f"Device: {device}")
    _log(f"Actor checkpoint (TwoStageActor): {args.actor_checkpoint}")
    _log(f"Critic checkpoint (frozen): {args.critic_checkpoint}")
    _log(f"Output dir: {args.output_dir}")
    _log(f"Episodes: {args.episodes}")
    _log(f"Max steps/episode: {args.max_steps}")
    _log(f"Sup loss weight: {args.sup_loss_weight}")
    _log("=" * 60)

    config_log_path = os.path.join(logs_dir, "train_config.csv")
    if not os.path.exists(config_log_path):
        with open(config_log_path, "w") as f:
            f.write("key,value\n")
    with open(config_log_path, "a") as f:
        f.write(f"sup_loss_weight,{args.sup_loss_weight}\n")

    env = WeatherEnvWithForecasts(
        start_date=TRAIN_START_DATE,
        end_date=TRAIN_END_DATE,
        max_steps_per_episode=args.max_steps,
        long_term_reward_weight=args.long_term_weight,
    )
    eval_env = WeatherEnvWithForecasts(
        start_date=min(TEST_TIMES),
        end_date=max(TEST_TIMES),
        max_steps_per_episode=args.max_steps,
        long_term_reward_weight=args.long_term_weight,
    )

    agent = FrozenCriticPPOAgent(
        actor_lr=args.actor_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_grad_norm=args.max_grad_norm,
        min_concentration=args.min_concentration,
        actor_ckpt=args.actor_checkpoint,
        critic_ckpt=args.critic_checkpoint,
        allow_partial_actor=args.allow_partial_actor,
        sup_loss_weight=args.sup_loss_weight,
    )

    scores_window = deque(maxlen=100)
    log_path = os.path.join(logs_dir, "train_rewards.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("episode,total_reward,avg_reward\n")

    eval_log_path = os.path.join(logs_dir, "eval_rmse_2015.csv")
    if not os.path.exists(eval_log_path):
        with open(eval_log_path, "w") as f:
            header = ["episode", "eval_overall_rmse"] + [f"eval_rmse_{var}" for var in VARIABLES] + ["failed_times"]
            f.write(",".join(header) + "\n")

    for i_episode in range(1, args.episodes + 1):
        state, _info = env.reset()
        episode_reward = 0.0
        for _t in range(args.max_steps):
            action_map, log_prob, value = agent.select_action(state, deterministic=False)
            next_state, reward, terminated, truncated, info = env.step(action_map)
            done = terminated or truncated
            agent.store_transition(state, action_map, info["gt_next"], log_prob, value, reward, done)
            state = next_state
            episode_reward += reward
            if done:
                break

        agent.update()
        scores_window.append(episode_reward)
        avg_score = float(np.mean(scores_window))
        _log(f"Episode {i_episode} | Reward: {episode_reward:.4f} | Avg100: {avg_score:.4f}")

        with open(log_path, "a") as f:
            f.write(f"{i_episode},{episode_reward:.6f},{avg_score:.6f}\n")

        if args.eval_interval > 0 and i_episode % args.eval_interval == 0:
            eval_rmse, eval_var_rmses, eval_failed = evaluate_actor_rmse(agent, eval_env, TEST_TIMES)
            var_msg = " ".join([f"{var}={eval_var_rmses[var]:.4f}" for var in VARIABLES])
            _log(
                f"[Eval2015] Episode {i_episode} | rmse={eval_rmse:.6f} | {var_msg} | failed={eval_failed}"
            )
            with open(eval_log_path, "a") as f:
                row = [f"{i_episode}", f"{eval_rmse:.6f}"] + [f"{eval_var_rmses[var]:.6f}" for var in VARIABLES] + [str(eval_failed)]
                f.write(",".join(row) + "\n")

        if args.save_interval > 0 and i_episode % args.save_interval == 0:
            agent.save_actor(models_dir, str(i_episode))

    env.close()
    agent.save_actor(models_dir, "final")
    _log("=" * 60)
    _log("Training complete!")
    _log(f"Models saved to: {models_dir}")
    _log("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if _train_log_path:
            try:
                with open(_train_log_path, "a", encoding="utf-8") as f:
                    f.write(f"\n[ERROR] {datetime.now().isoformat()} {type(e).__name__}: {e}\n")
            except OSError:
                pass
        raise
