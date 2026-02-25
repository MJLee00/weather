#!/usr/bin/env python
# src/environment_cached_multi_var_ppo.py
"""
Multi-variable PPO environment:
- 1 step = 6 hours
- short-term reward per step using GT and model forecasts
- long-term reward at episode end (default 4 steps = 24 hours)
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import os
import importlib

try:
    from src.config import (
        DEVICE, VARIABLES, BASE_MODELS, NUM_BASE_MODELS,
        FORECAST_LEAD_TIME_HOURS, PREDICT_TIME,
        PREDICTION_CACHE_DIR, WEATHER_CACHE_DIR,
    )
except ImportError:
    print("WARNING: Using placeholder configuration.")
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    VARIABLES = ['t850', 'z500', 'v925', 'u850']
    BASE_MODELS = ['Pangu6', 'FuXi', 'FengWu', 'Aurora']
    NUM_BASE_MODELS = len(BASE_MODELS)
    FORECAST_LEAD_TIME_HOURS = 6
    PREDICT_TIME = 4
    PREDICTION_CACHE_DIR = "./predictions_cache"
    WEATHER_CACHE_DIR = "./weather_cache"

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS

_LOADED_MODELS = {}
_DATA_SOURCE = None
_CACHE_PREDICT_TIME = 4


def _get_cache_path(model_name: str, start_time: datetime, cache_dir: str = None) -> str:
    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    model_cache_dir = os.path.join(cache_dir, model_name)
    return os.path.join(model_cache_dir, f"{time_str}.npy")


def _get_or_load_model(model_name: str, device=None):
    """懒加载并缓存 earth2studio 模型，避免重复加载。"""
    global _LOADED_MODELS
    if device is None:
        device = torch.device(DEVICE)
    if model_name not in _LOADED_MODELS:
        print(f"[AutoGen] Loading earth2studio model: {model_name} on {device} ...")
        module = importlib.import_module("earth2studio.models.px")
        model_class = getattr(module, model_name)
        pkg = model_class.load_default_package()
        model = model_class.load_model(pkg).to(device)
        model.eval()
        _LOADED_MODELS[model_name] = model
        print(f"[AutoGen] Model {model_name} loaded successfully.")
    return _LOADED_MODELS[model_name]


def _get_data_source():
    """懒加载并缓存 WB2ERA5 数据源。"""
    global _DATA_SOURCE
    if _DATA_SOURCE is None:
        import earth2studio.data as e2s_data
        _DATA_SOURCE = e2s_data.WB2ERA5(cache=True)
    return _DATA_SOURCE


def generate_and_cache_prediction(model_name: str, start_time: datetime, cache_dir: str = None):
    """
    使用 earth2studio 模型生成预测并保存到缓存目录。
    逻辑参考 generate_cache.py 中的 run_model_on_dates。
    """
    import earth2studio.run as e2s_run
    from earth2studio.io import ZarrBackend

    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR

    device = torch.device(DEVICE)
    model = _get_or_load_model(model_name, device)
    data_source = _get_data_source()

    print(f"[AutoGen] Generating prediction for {model_name} at {start_time} ...")
    with torch.no_grad():
        io = ZarrBackend()
        _io = e2s_run.deterministic(
            [start_time],
            _CACHE_PREDICT_TIME,
            model,
            data_source,
            io,
            device=device,
        )

        arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
        forecast = np.stack(arrays, axis=2)

        if model_name != 'Aurora':
            forecast = forecast[:, :, :, :-1, :]

    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, forecast)
    print(f"[AutoGen] Saved prediction cache: {cache_path}")

    torch.cuda.empty_cache()
    return forecast


def load_cached_prediction(model_name: str, start_time: datetime, cache_dir: str = None):
    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    if os.path.exists(cache_path):
        try:
            prediction = np.load(cache_path)
            print(f"Loaded cached prediction for {model_name} at {start_time}")
            return prediction
        except Exception as e:
            raise RuntimeError(f"Failed to load cache for {model_name}: {e}")
    print(f"[AutoGen] Cache not found for {model_name} at {start_time}, generating on-the-fly...")
    return generate_and_cache_prediction(model_name, start_time, cache_dir)


def _get_weather_cache_path(time: datetime, variables: list, cache_dir: str = None) -> str:
    if cache_dir is None:
        cache_dir = WEATHER_CACHE_DIR
    time_str = time.strftime("%Y%m%d_%H%M%S")
    var_str = "_".join(sorted(variables))
    var_cache_dir = os.path.join(cache_dir, var_str)
    return os.path.join(var_cache_dir, f"{time_str}.npz")


def load_cached_weather(time: datetime, variables: list, cache_dir: str = None):
    cache_path = _get_weather_cache_path(time, variables, cache_dir)
    if os.path.exists(cache_path):
        try:
            cached = np.load(cache_path, allow_pickle=True)
            weather_data = cached['weather_data']
            coords = cached['coords'].item()
            print(f"Loaded cached weather data for {time}")
            return weather_data, coords
        except Exception as e:
            raise RuntimeError(f"Failed to load weather cache: {e}")
    raise FileNotFoundError(f"Weather cache not found for {time}. Path: {cache_path}")


class WeatherEnvCachedMultiVarPPO(gym.Env):
    """
    Multi-variable PPO environment (1 step = 6 hours).
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        start_date=datetime(2022, 1, 1),
        end_date=datetime(2022, 1, 7),
        max_steps_per_episode=4,
        long_term_reward_weight=1.0,
    ):
        super().__init__()

        self.variables = VARIABLES
        self.num_variables = NUM_VARIABLES
        self.base_model_names = BASE_MODELS
        self.max_steps_per_episode = max_steps_per_episode
        self.long_term_reward_weight = long_term_reward_weight

        print("WeatherEnvCachedMultiVarPPO initialized")
        print(f"  Variables: {self.variables}")
        print(f"  Using cached predictions from: {PREDICTION_CACHE_DIR}")
        print(f"  Models: {self.base_model_names}")
        print(f"  Step hours: {FORECAST_LEAD_TIME_HOURS}")
        print(f"  Max steps: {self.max_steps_per_episode}")

        self.lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        self.start_date = start_date
        self.end_date = end_date
        self.current_time = self.start_date
        self.episode_start_time = self.start_date
        self.step_count = 0

        self.error_buffer_short = []
        self.error_buffer_long = []

        # Action space: 16 weights (4 vars x 4 models)
        self.action_space = spaces.Box(low=0, high=1, shape=(TOTAL_WEIGHTS,), dtype=np.float32)

        data_x, data_coords = self.get_cur_weather(start_date)
        lat, lon = int(data_coords['lat'][0]), int(data_coords['lon'][0])

        self.observation_space = spaces.Dict({
            "weather_data": spaces.Box(low=-np.inf, high=np.inf, shape=(NUM_VARIABLES, lat, lon), dtype=np.float32),
            "model_mses": spaces.Box(low=0, high=np.inf, shape=(TOTAL_WEIGHTS,), dtype=np.float32)
        })

        self._reset_long_term_accumulators()

    def _reset_long_term_accumulators(self):
        self.long_term_sse_ensemble = np.zeros(NUM_VARIABLES, dtype=np.float64)
        self.long_term_sse_models = np.zeros((NUM_BASE_MODELS, NUM_VARIABLES), dtype=np.float64)
        self.long_term_count_per_var = np.zeros(NUM_VARIABLES, dtype=np.int64)
        self.long_term_smape_sum = 0.0
        self.long_term_smape_count = 0

    def get_cur_weather(self, time):
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        weather_tensor = torch.from_numpy(cached_weather)
        return weather_tensor, cached_coords

    def calculate_detailed_metrics(self, predicted, actual):
        predicted_flat = predicted.flatten()
        actual_flat = actual.flatten()

        if np.isnan(predicted_flat).any() or np.isnan(actual_flat).any():
            predicted_flat = np.nan_to_num(predicted_flat, nan=0.0)
            actual_flat = np.nan_to_num(actual_flat, nan=0.0)

        mse = mean_squared_error(actual_flat, predicted_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual_flat, predicted_flat)
        correlation, _ = pearsonr(actual_flat, predicted_flat)
        mape = np.mean(np.abs((actual_flat - predicted_flat) / (actual_flat + 1e-8))) * 100
        nrmse = rmse / (np.max(actual_flat) - np.min(actual_flat) + 1e-8)

        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'correlation': correlation,
            'nrmse': nrmse
        }

    def _get_observation(self, time, mses):
        weather_data, _ = self.get_cur_weather(time)
        if weather_data.dim() > 4:
            weather_data = weather_data.squeeze(0).squeeze(0)
        elif weather_data.dim() == 4:
            weather_data = weather_data.squeeze(0)
        return {"weather_data": weather_data, "model_mses": mses}

    def _normalize_action(self, action):
        action_matrix = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        action_matrix = np.clip(action_matrix, 1e-6, 1.0)
        for var_idx in range(NUM_VARIABLES):
            action_matrix[var_idx] /= np.sum(action_matrix[var_idx])
        return action_matrix

    def _calc_r_main_norm(self, delta_t, buffer):
        buffer.append(delta_t)
        if len(buffer) > 2000:
            buffer.pop(0)
        if len(buffer) < 20:
            return 0.0
        K = 100
        percentile = np.mean(np.array(buffer) <= delta_t)
        tau = int(percentile * K)
        return 1 - 2 * (tau / K)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        total_hours = (self.end_date - self.start_date).total_seconds() / 3600.0
        max_start_steps = int(total_hours // FORECAST_LEAD_TIME_HOURS) - self.max_steps_per_episode
        max_start_steps = max(0, max_start_steps)
        if max_start_steps > 0:
            random_step = int(self.np_random.integers(0, max_start_steps + 1))
        else:
            random_step = 0

        self.current_time = self.start_date + self.lead_time * random_step
        self.episode_start_time = self.current_time
        self.step_count = 0
        self._reset_long_term_accumulators()

        initial_mses = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
        observation = self._get_observation(self.current_time, initial_mses)
        info = {
            "start_time": self.current_time,
            "current_time": self.current_time
        }
        return observation, info

    def step(self, action):
        forecasts = {}
        individual_metrics = {}
        model_order = []

        # --- Ground Truth for next 6h ---
        gt_time = self.current_time + self.lead_time
        gt_data, _ = self.get_cur_weather(gt_time)
        gt_data = gt_data.cpu().numpy()
        gt_data = gt_data[:, :, :, :-1, :]

        # --- Load model forecasts (take lead index 0) ---
        for name in self.base_model_names:
            print(f"[PPO-MultiVar] time {self.current_time}, loading {name}")
            forecast_full = load_cached_prediction(name, self.current_time)
            if forecast_full.shape[1] != PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            forecast = forecast_full[:, 0:1, :, :, :]

            # align spatial shape
            gt_h, gt_w = gt_data.shape[3], gt_data.shape[4]
            if forecast.shape[3] != gt_h or forecast.shape[4] != gt_w:
                print(f"[WARNING] {name} forecast shape {forecast.shape[3:5]} != GT {(gt_h, gt_w)}. Cropping...")
                forecast = forecast[:, :, :, :gt_h, :gt_w]

            forecasts[name] = forecast
            individual_metrics[name] = {}
            for var_idx in range(NUM_VARIABLES):
                var_forecast = forecast[:, :, var_idx:var_idx+1, :, :]
                var_gt = gt_data[:, :, var_idx:var_idx+1, :, :]
                individual_metrics[name][var_idx] = self.calculate_detailed_metrics(var_forecast, var_gt)
            model_order.append(name)

        # --- Ensemble (per variable) ---
        action_matrix = self._normalize_action(action)
        ensemble_forecast = np.zeros_like(gt_data)

        for var_idx in range(NUM_VARIABLES):
            var_weights = action_matrix[var_idx]
            var_ensemble = np.zeros_like(gt_data[:, :, var_idx:var_idx+1, :, :])
            for model_idx, name in enumerate(model_order):
                var_forecast = forecasts[name][:, :, var_idx:var_idx+1, :, :]
                var_ensemble += var_weights[model_idx] * var_forecast
            ensemble_forecast[:, :, var_idx:var_idx+1, :, :] = var_ensemble

        # --- Short-term reward ---
        denominator = (np.abs(ensemble_forecast) + np.abs(gt_data)) / 2.0
        smape_map = np.abs(ensemble_forecast - gt_data) / (denominator + 1e-6)
        delta_t = np.mean(smape_map)
        r_main_norm = self._calc_r_main_norm(delta_t, self.error_buffer_short)

        r_rank_sum = 0.0
        r_gain_sum = 0.0
        for var_idx in range(NUM_VARIABLES):
            rmse_list = np.array([individual_metrics[name][var_idx]['rmse'] for name in model_order])
            ensemble_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - gt_data[:, :, var_idx:var_idx+1, :, :]) ** 2))
            rp = np.sum(rmse_list < ensemble_rmse)
            r_rank_norm = 1 - 2 * (rp / len(rmse_list))
            r_rank_sum += r_rank_norm

            best_single_rmse = rmse_list.min()
            r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
            r_gain_sum += r_gain

        r_rank_avg = r_rank_sum / NUM_VARIABLES
        r_gain_avg = r_gain_sum / NUM_VARIABLES
        reward_short = r_main_norm + r_rank_avg + r_gain_avg

        # --- Accumulate long-term stats ---
        self.long_term_smape_sum += smape_map.sum()
        self.long_term_smape_count += smape_map.size

        for var_idx in range(NUM_VARIABLES):
            diff_ens = ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - gt_data[:, :, var_idx:var_idx+1, :, :]
            self.long_term_sse_ensemble[var_idx] += np.sum(diff_ens ** 2)
            self.long_term_count_per_var[var_idx] += diff_ens.size

            for model_idx, name in enumerate(model_order):
                diff_m = forecasts[name][:, :, var_idx:var_idx+1, :, :] - gt_data[:, :, var_idx:var_idx+1, :, :]
                self.long_term_sse_models[model_idx, var_idx] += np.sum(diff_m ** 2)

        # --- Time advance ---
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

        # --- Build observation ---
        individual_mses = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
        for var_idx in range(NUM_VARIABLES):
            for model_idx, name in enumerate(BASE_MODELS):
                idx = var_idx * NUM_BASE_MODELS + model_idx
                individual_mses[idx] = individual_metrics[name][var_idx]['rmse']

        next_observation = self._get_observation(self.current_time, individual_mses)

        info = {
            "variables": VARIABLES,
            "individual_mses": individual_mses,
            "action_matrix": action_matrix.copy(),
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

        del forecasts, ensemble_forecast, gt_data
        import gc
        gc.collect()

        return next_observation, reward, terminated, truncated, info

    def close(self):
        print("Closing WeatherEnvCachedMultiVarPPO.")
