#!/usr/bin/env python
# train_supervised_actor_6h_two_stage.py
"""
Supervised two-stage actor training using 6-hour forecasts and 6-hour GT.

Goal:
- Stage1: use current GT (weather_now) + historical per-pixel MSE maps to produce per-variable feature maps
- Stage2: combine per-variable feature maps with per-model forecasts to produce per-pixel weight maps (Dirichlet concentration)
- Ensemble: weighted combination of forecasts using per-pixel weights
- Loss: MSE between ensemble prediction and next-step GT
- Both input MSE and output weights are spatial maps (H×W), not scalars
"""
import os
import sys
from datetime import datetime, timedelta
import argparse
import numpy as np
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Add project root to path (scripts/train -> scripts -> project_root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.networks_multi_var import preprocess_input_multi_var
from src.config import (
    VARIABLES,
    BASE_MODELS,
    NUM_BASE_MODELS,
    FORECAST_LEAD_TIME_HOURS,
    PREDICT_TIME,
    DEVICE,
    TRAIN_START_DATE,
    TRAIN_END_DATE,
    WEATHER_CACHE_DIR,
    PREDICTION_CACHE_DIR,
)

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS

# allow override via CLI
WEATHER_CACHE_DIR_LOCAL = WEATHER_CACHE_DIR
PREDICTION_CACHE_DIR_LOCAL = PREDICTION_CACHE_DIR

# Eval times: 2015-01-01/10/20 to 2015-12-01/10/20
EVAL_TIMES = (
    [datetime(2015, d, 1) for d in range(1, 13)]
    + [datetime(2015, d, 10) for d in range(1, 13)]
    + [datetime(2015, d, 20) for d in range(1, 13)]
)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _crop_to_min_dims(arrays):
    min_h = min(a.shape[1] for a in arrays)
    min_w = min(a.shape[2] for a in arrays)
    cropped = [a[:, :min_h, :min_w] for a in arrays]
    return cropped


def _all_cache_exists(time, lead_time):
    historical_time = time - lead_time * PREDICT_TIME
    next_time = time + lead_time

    required_weather_times = {time, next_time}
    for i in range(PREDICT_TIME):
        required_weather_times.add(historical_time + lead_time * (i + 1))

    for t in required_weather_times:
        if not os.path.exists(_get_weather_cache_path_local(t, VARIABLES)):
            return False

    for name in BASE_MODELS:
        if not os.path.exists(_get_prediction_cache_path_local(name, time)):
            return False
        if not os.path.exists(_get_prediction_cache_path_local(name, historical_time)):
            return False
    return True


def _get_weather_cache_dir_for_vars():
    var_str = "_".join(sorted(VARIABLES))
    if WEATHER_CACHE_DIR_LOCAL.endswith(os.path.sep + "by_var") or WEATHER_CACHE_DIR_LOCAL.endswith("by_var"):
        candidates = [os.path.join(WEATHER_CACHE_DIR_LOCAL, var_str)]
    else:
        candidates = [
            os.path.join(WEATHER_CACHE_DIR_LOCAL, var_str),
            os.path.join(WEATHER_CACHE_DIR_LOCAL, "by_var", var_str),
        ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


def _resolve_weather_cache_root():
    global WEATHER_CACHE_DIR_LOCAL
    var_str = "_".join(sorted(VARIABLES))
    candidate = WEATHER_CACHE_DIR_LOCAL

    def _has_npz(dir_path):
        if not os.path.isdir(dir_path):
            return False
        try:
            return any(name.endswith(".npz") for name in os.listdir(dir_path))
        except OSError:
            return False

    if candidate.endswith(os.path.sep + "by_var") or candidate.endswith("by_var"):
        by_var_dir = os.path.join(candidate, var_str)
        if not _has_npz(by_var_dir):
            parent = os.path.dirname(candidate)
            parent_dir = os.path.join(parent, var_str)
            if _has_npz(parent_dir):
                WEATHER_CACHE_DIR_LOCAL = parent
    else:
        root_dir = os.path.join(candidate, var_str)
        if not _has_npz(root_dir):
            by_var_dir = os.path.join(candidate, "by_var", var_str)
            if _has_npz(by_var_dir):
                WEATHER_CACHE_DIR_LOCAL = os.path.join(candidate, "by_var")


def _count_prediction_files():
    counts = {}
    for name in BASE_MODELS:
        model_dir = os.path.join(PREDICTION_CACHE_DIR_LOCAL, name)
        if not os.path.isdir(model_dir):
            counts[name] = 0
            continue
        try:
            counts[name] = len([f for f in os.listdir(model_dir) if f.endswith(".npy")])
        except OSError:
            counts[name] = 0
    return counts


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
            var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
            var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]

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


def _list_weather_cache_times():
    cache_dir = _get_weather_cache_dir_for_vars()
    if not os.path.isdir(cache_dir):
        return []
    times = []
    for name in os.listdir(cache_dir):
        if not name.endswith(".npz"):
            continue
        stem = name[:-4]
        try:
            t = datetime.strptime(stem, "%Y%m%d_%H%M%S")
            times.append(t)
        except ValueError:
            continue
    return sorted(times)


def _align_to_step(times, step_hours):
    if not times or step_hours <= 0:
        return times
    base = times[0]
    aligned = []
    for t in times:
        delta_hours = int((t - base).total_seconds() // 3600)
        if delta_hours % step_hours == 0:
            aligned.append(t)
    return aligned


def _generate_times_in_range(start_date, end_date, step_hours):
    lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
    step = timedelta(hours=step_hours)
    current = start_date + lead_time
    last_time = end_date - lead_time
    times = []
    while current <= last_time:
        times.append(current)
        current += step
    return times


class Actor6hDataset(Dataset):
    def __init__(self, start_date, end_date, step_hours=6, max_samples=0):
        self.start_date = start_date
        self.end_date = end_date
        self.step_hours = step_hours
        self.time_points = []

        lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        range_times = _generate_times_in_range(start_date, end_date, step_hours)
        for current in range_times:
            if _all_cache_exists(current, lead_time):
                self.time_points.append(current)

        if max_samples and max_samples > 0:
            self.time_points = self.time_points[:max_samples]

        if len(self.time_points) == 0:
            available_times = _list_weather_cache_times()
            available_times = _align_to_step(available_times, step_hours)
            for current in available_times:
                if _all_cache_exists(current, lead_time):
                    self.time_points.append(current)

        if len(self.time_points) == 0:
            weather_dir = _get_weather_cache_dir_for_vars()
            pred_counts = _count_prediction_files()
            raise RuntimeError(
                "No valid time points found. Check cache availability. "
                f"Weather dir: {weather_dir}, Weather files: {len(_list_weather_cache_times())}, "
                f"Prediction dir: {PREDICTION_CACHE_DIR_LOCAL}, "
                f"Prediction files: {pred_counts}"
            )

        self.time_points = sorted(self.time_points)
        self.start_date = self.time_points[0]
        self.end_date = self.time_points[-1]

    def __len__(self):
        return len(self.time_points)

    def __getitem__(self, idx):
        current_time = self.time_points[idx]
        lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        next_time = current_time + lead_time
        historical_time = current_time - lead_time * PREDICT_TIME

        # Current weather (state input)
        weather_now, _ = load_cached_weather_silent(current_time, VARIABLES)
        weather_now = _squeeze_weather(weather_now)

        # GT for next step (supervision target)
        gt_next, _ = load_cached_weather_silent(next_time, VARIABLES)
        gt_next = _squeeze_weather(gt_next)

        if weather_now is None or gt_next is None:
            raise RuntimeError(f"Missing weather cache at {current_time}")

        # Compute per-pixel model MSE maps using historical 24h forecasts vs GT
        model_mses_map = compute_historical_mses_24h_map(historical_time)

        # Load forecasts for current_time (for supervision)
        curr_forecasts = []
        for name in BASE_MODELS:
            f_curr_full = load_cached_prediction_silent(name, current_time)
            if f_curr_full is None:
                raise RuntimeError(f"Missing forecast cache for {name} at {current_time}")
            f_curr = _forecast_lead0(f_curr_full)
            curr_forecasts.append(f_curr)

        # Align current forecasts and gt_next to common min dims
        aligned_curr = _crop_to_min_dims(curr_forecasts + [gt_next])
        curr_forecasts = aligned_curr[:-1]
        gt_next = aligned_curr[-1]

        min_h = min(
            weather_now.shape[1],
            gt_next.shape[1],
            model_mses_map.shape[2],
        )
        min_w = min(
            weather_now.shape[2],
            gt_next.shape[2],
            model_mses_map.shape[3],
        )
        weather_now = weather_now[:, :min_h, :min_w]
        gt_next = gt_next[:, :min_h, :min_w]
        curr_forecasts = [f[:, :min_h, :min_w] for f in curr_forecasts]
        model_mses_map = model_mses_map[:, :, :min_h, :min_w]

        forecasts_stacked = np.stack(curr_forecasts, axis=0)  # (M, V, H, W)

        return {
            "weather_data": torch.from_numpy(weather_now.astype(np.float32)),
            "model_mses": torch.from_numpy(model_mses_map.astype(np.float32)),
            "forecasts": torch.from_numpy(forecasts_stacked.astype(np.float32)),
            "ground_truth": torch.from_numpy(gt_next.astype(np.float32)),
        }


class Stage1FeatureNet(nn.Module):
    """Stage1: 所有变量在通道维合并 V*(1+M)，一次前向得到 var_features (B,V,C,H,W)。"""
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
        """
        weather_data: (B, ..., NUM_VARIABLES, H, W)
        model_mses: (B, NUM_VARIABLES, NUM_BASE_MODELS, H, W)
        通道合并: (B, V*(1+M), H, W)，一次前向
        return: (B, NUM_VARIABLES, C, H, W) per-variable feature maps
        """
        weather_data = preprocess_input_multi_var(weather_data)
        batch_size, num_vars, height, width = weather_data.shape
        if num_vars != NUM_VARIABLES:
            raise ValueError(f"Expected {NUM_VARIABLES} variables, got {num_vars}")

        # 所有变量在通道维合并: [var_weather(1ch) | var_mse_map(Mch)] per var -> (B, V*(1+M), H, W)
        x = torch.cat([weather_data.unsqueeze(2), model_mses], dim=2)
        x = x.view(batch_size, NUM_VARIABLES * (1 + NUM_BASE_MODELS), height, width)
        out = self.shared_net(x)
        # out: (B, V*C, H, W) -> reshape to (B, V, C, H, W)
        out = out.view(batch_size, NUM_VARIABLES, self.feature_channels, height, width)
        return out


class Stage2WeightNet(nn.Module):
    """Stage2: 所有变量在通道维合并 V*(M+C)，一次前向得到 Dirichlet concentration maps。"""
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
        """
        var_features: (B, NUM_VARIABLES, C, H, W)
        forecasts: (B, NUM_BASE_MODELS, NUM_VARIABLES, H, W)
        通道合并: (B, V*(M+C), H, W)，一次前向
        return: concentration (B, NUM_VARIABLES, NUM_BASE_MODELS, H, W)
        """
        if forecasts.dim() != 5:
            raise ValueError(f"Expected forecasts 5D, got {forecasts.shape}")
        batch_size, _, num_vars, height, width = forecasts.shape
        if num_vars != NUM_VARIABLES:
            raise ValueError(f"Expected {NUM_VARIABLES} variables, got {num_vars}")
        if var_features.dim() != 5:
            raise ValueError(f"Expected var_features 5D, got {var_features.shape}")

        # 所有变量在通道维合并: [forecasts(Mch) | feat(Cch)] per var -> (B, V*(M+C), H, W)
        forecasts_v = forecasts.permute(0, 2, 1, 3, 4)
        x = torch.cat([forecasts_v, var_features], dim=2)
        x = x.view(batch_size, NUM_VARIABLES * (NUM_BASE_MODELS + var_features.size(2)), height, width)
        logits = self.shared_net(x)
        concentration = F.softplus(logits) + self.min_concentration
        return concentration.view(batch_size, NUM_VARIABLES, NUM_BASE_MODELS, height, width)


class TwoStageActor(nn.Module):
    def __init__(self, stage2_hidden=32, stage1_channels=24, stage1_hidden=8, min_concentration=0.01):
        super().__init__()
        self.stage1 = Stage1FeatureNet(feature_channels=stage1_channels, hidden_channels=stage1_hidden)
        self.stage2 = Stage2WeightNet(
            stage1_channels=stage1_channels,
            hidden_channels=stage2_hidden,
            min_concentration=min_concentration,
        )

    def forward(self, weather_data, model_mses, forecasts):
        """
        Returns concentration maps (B, NUM_VARIABLES, NUM_BASE_MODELS, H, W).
        """
        var_features = self.stage1(weather_data, model_mses)
        return self.stage2(var_features, forecasts)


def compute_ensemble(weights, forecasts):
    """
    weights: (B, V, M, H, W)
    forecasts: (B, M, V, H, W)
    returns: (B, V, H, W)
    """
    forecasts_perm = forecasts.permute(0, 2, 1, 3, 4)  # (B, V, M, H, W)
    ensemble = (weights * forecasts_perm).sum(dim=2)
    return ensemble


def train_epoch(model, dataloader, optimizer, device, accum_steps=1, max_grad_norm=0.5):
    model.train()
    total_loss = 0.0
    num_batches = 0
    criterion = nn.MSELoss()

    optimizer.zero_grad()
    for batch_idx, batch in enumerate(dataloader):
        weather_data = batch["weather_data"].to(device)
        model_mses = batch["model_mses"].to(device)
        forecasts = batch["forecasts"].to(device)
        ground_truth = batch["ground_truth"].to(device)

        concentration = model(weather_data, model_mses, forecasts)
        weights = concentration / concentration.sum(dim=2, keepdim=True)
        ensemble_pred = compute_ensemble(weights, forecasts)
        loss = criterion(ensemble_pred, ground_truth) / accum_steps
        loss.backward()

        if (batch_idx + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps
        num_batches += 1

    if (batch_idx + 1) % accum_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / max(1, num_batches)


def evaluate(model, test_times, device):
    model.eval()
    overall_rmse_list = []
    var_rmse_lists = {var: [] for var in VARIABLES}

    lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
    with torch.no_grad():
        for test_time in test_times:
            weather_now, _ = load_cached_weather_silent(test_time, VARIABLES)
            weather_now = _squeeze_weather(weather_now)
            gt_next, _ = load_cached_weather_silent(test_time + lead_time, VARIABLES)
            gt_next = _squeeze_weather(gt_next)

            if weather_now is None or gt_next is None:
                continue

            historical_time = test_time - lead_time * PREDICT_TIME
            try:
                model_mses_map = compute_historical_mses_24h_map(historical_time)
            except Exception:
                continue

            curr_forecasts = []
            for name in BASE_MODELS:
                f_curr_full = load_cached_prediction_silent(name, test_time)
                if f_curr_full is None:
                    curr_forecasts = None
                    break
                curr_forecasts.append(_forecast_lead0(f_curr_full))
            if curr_forecasts is None:
                continue

            aligned_curr = _crop_to_min_dims(curr_forecasts + [gt_next])
            curr_forecasts = aligned_curr[:-1]
            gt_next = aligned_curr[-1]

            min_h = min(
                weather_now.shape[1],
                gt_next.shape[1],
                model_mses_map.shape[2],
            )
            min_w = min(
                weather_now.shape[2],
                gt_next.shape[2],
                model_mses_map.shape[3],
            )
            weather_now = weather_now[:, :min_h, :min_w]
            gt_next = gt_next[:, :min_h, :min_w]
            curr_forecasts = [f[:, :min_h, :min_w] for f in curr_forecasts]
            model_mses_map = model_mses_map[:, :, :min_h, :min_w]

            forecasts_stacked = np.stack(curr_forecasts, axis=0)

            weather_tensor = torch.from_numpy(weather_now.astype(np.float32)).unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(model_mses_map.astype(np.float32)).unsqueeze(0).to(device)
            forecasts_tensor = torch.from_numpy(forecasts_stacked.astype(np.float32)).unsqueeze(0).to(device)

            concentration = model(weather_tensor, mses_tensor, forecasts_tensor)
            weights = concentration / concentration.sum(dim=2, keepdim=True)
            ensemble_pred = compute_ensemble(weights, forecasts_tensor)[0].cpu().numpy()

            overall_rmse = np.sqrt(np.mean((ensemble_pred - gt_next) ** 2))
            overall_rmse_list.append(overall_rmse)

            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_pred[var_idx] - gt_next[var_idx]) ** 2))
                var_rmse_lists[var].append(var_rmse)

    avg_overall = float(np.mean(overall_rmse_list)) if overall_rmse_list else float("inf")
    avg_var_rmses = {}
    for var in VARIABLES:
        if var_rmse_lists[var]:
            avg_var_rmses[var] = float(np.mean(var_rmse_lists[var]))
        else:
            avg_var_rmses[var] = float("inf")

    return avg_overall, avg_var_rmses


def parse_args():
    parser = argparse.ArgumentParser(description="Two-stage supervised actor training with 6h forecasts and 6h GT")
    parser.add_argument("--output-dir", type=str, default="./output_202602/supervised_actor_6h_two_stage")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accum-steps", type=int, default=8)
    parser.add_argument("--step-hours", type=int, default=FORECAST_LEAD_TIME_HOURS)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-start", type=str, default="2022010800",
                        help="Train start time: YYYYMMDD or YYYYMMDDHH")
    parser.add_argument("--train-end", type=str, default="2022123118",
                        help="Train end time: YYYYMMDD or YYYYMMDDHH")
    parser.add_argument("--weather-cache-dir", type=str, default="/data/work/wrm/project/weather-main/weather_cache",
                        help="Override weather cache dir (root or .../by_var)")
    parser.add_argument("--prediction-cache-dir", type=str, default=None,
                        help="Override prediction cache dir")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    global WEATHER_CACHE_DIR_LOCAL, PREDICTION_CACHE_DIR_LOCAL
    if args.weather_cache_dir:
        WEATHER_CACHE_DIR_LOCAL = args.weather_cache_dir
    if args.prediction_cache_dir:
        PREDICTION_CACHE_DIR_LOCAL = args.prediction_cache_dir
    prev_weather_dir = WEATHER_CACHE_DIR_LOCAL
    _resolve_weather_cache_root()
    if prev_weather_dir != WEATHER_CACHE_DIR_LOCAL:
        print(f"[INFO] Weather cache dir fallback: {prev_weather_dir} -> {WEATHER_CACHE_DIR_LOCAL}")

    output_dir = args.output_dir
    models_dir = os.path.join(output_dir, "models")
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    def _parse_datetime_arg(value, default_value):
        if value is None:
            return default_value
        for fmt in ("%Y%m%d%H", "%Y%m%d"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
        raise ValueError(f"Invalid datetime format: {value}. Use YYYYMMDD or YYYYMMDDHH.")

    train_start = _parse_datetime_arg(args.train_start, TRAIN_START_DATE)
    train_end = _parse_datetime_arg(args.train_end, TRAIN_END_DATE)

    train_dataset = Actor6hDataset(
        start_date=train_start,
        end_date=train_end,
        step_hours=args.step_hours,
        max_samples=args.max_samples,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    model = TwoStageActor().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_metric = float("inf")
    best_epoch = 0
    best_var_rmses = None
    history = []
    eval_metrics_path = os.path.join(logs_dir, "eval_metrics.csv")
    best_metrics_path = os.path.join(logs_dir, "best_eval_metrics.csv")

    if not os.path.exists(eval_metrics_path):
        with open(eval_metrics_path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["epoch", "eval_overall_rmse"] + [f"eval_rmse_{var}" for var in VARIABLES]
            writer.writerow(header)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            accum_steps=args.accum_steps,
        )

        eval_rmse = None
        eval_var_rmses = None
        if args.eval_interval > 0 and epoch % args.eval_interval == 0:
            eval_rmse, eval_var_rmses = evaluate(model, EVAL_TIMES, device)
            metric = eval_rmse
        else:
            metric = train_loss

        history.append((
            epoch,
            train_loss,
            eval_rmse if eval_rmse is not None else "",
            *(eval_var_rmses[var] if eval_var_rmses else "" for var in VARIABLES),
        ))

        if eval_rmse is not None and eval_var_rmses is not None:
            with open(eval_metrics_path, "a", newline="") as f:
                writer = csv.writer(f)
                row = [epoch, f"{eval_rmse:.6f}"] + [f"{eval_var_rmses[var]:.6f}" for var in VARIABLES]
                writer.writerow(row)

        if metric < best_metric:
            best_metric = metric
            best_epoch = epoch
            best_var_rmses = eval_var_rmses
            torch.save(model.state_dict(), os.path.join(models_dir, "best_actor.pth"))
            if eval_rmse is not None and eval_var_rmses is not None:
                with open(best_metrics_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["best_epoch", "best_overall_rmse"])
                    writer.writerow([best_epoch, f"{best_metric:.6f}"])
                    writer.writerow([])
                    writer.writerow(["variable", "rmse"])
                    for var in VARIABLES:
                        writer.writerow([var, f"{eval_var_rmses[var]:.6f}"])

        if epoch % 5 == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), os.path.join(models_dir, f"actor_epoch_{epoch}.pth"))

        log_msg = f"Epoch {epoch}/{args.epochs} - train_loss={train_loss:.6f}"
        if eval_rmse is not None:
            log_msg += f" - eval_rmse={eval_rmse:.6f}"
            if eval_var_rmses:
                var_metrics = " ".join([f"{var}={eval_var_rmses[var]:.4f}" for var in VARIABLES])
                log_msg += f" - {var_metrics}"
        print(log_msg)

    log_path = os.path.join(logs_dir, "training_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["epoch", "train_loss", "eval_rmse"] + [f"eval_rmse_{var}" for var in VARIABLES]
        writer.writerow(header)
        for row in history:
            writer.writerow(row)

    print(f"Done. Logs saved to: {log_path}")
    print(f"Best actor saved to: {os.path.join(models_dir, 'best_actor.pth')}")
    if best_epoch > 0 and best_var_rmses is not None:
        print(f"Best epoch: {best_epoch}, eval_rmse={best_metric:.6f}")


if __name__ == "__main__":
    main()
