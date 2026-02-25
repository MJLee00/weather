#!/usr/bin/env python
"""
Evaluate trained supervised actor (ensemble) vs Aurora baseline.
Outputs per-variable MAE/RMSE comparison in metrics_per_var.txt format.
"""
import os
import sys
import argparse
from datetime import datetime, timedelta
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.networks_multi_var_ppo import PPOActorMultiVar
from src.config import (
    VARIABLES,
    BASE_MODELS,
    NUM_BASE_MODELS,
    FORECAST_LEAD_TIME_HOURS,
    PREDICT_TIME,
    DEVICE,
    WEATHER_CACHE_DIR,
    PREDICTION_CACHE_DIR,
)

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS

WEATHER_CACHE_DIR_LOCAL = WEATHER_CACHE_DIR
PREDICTION_CACHE_DIR_LOCAL = PREDICTION_CACHE_DIR

EVAL_TIMES = (
    [datetime(2015, d, 1) for d in range(1, 13)]
    + [datetime(2015, d, 10) for d in range(1, 13)]
    + [datetime(2015, d, 20) for d in range(1, 13)]
)

AURORA_IDX = BASE_MODELS.index("Aurora")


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
    lead0 = forecast_full[:, 0, :, :, :]
    return lead0.squeeze(0)


def _crop_to_min_dims(arrays):
    min_h = min(a.shape[1] for a in arrays)
    min_w = min(a.shape[2] for a in arrays)
    return [a[:, :min_h, :min_w] for a in arrays]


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


def compute_historical_mses_24h(historical_time):
    historical_gt = get_ground_truth_24h_silent(historical_time)
    mses = np.zeros((len(VARIABLES), NUM_BASE_MODELS), dtype=np.float32)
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
            mse = np.mean((var_f - var_gt) ** 2)
            mses[var_idx, model_idx] = mse
    return mses


def compute_ensemble(weights, forecasts):
    forecasts_perm = forecasts.permute(0, 2, 1, 3, 4)
    weights = weights.unsqueeze(-1).unsqueeze(-1)
    ensemble = (weights * forecasts_perm).sum(dim=2)
    return ensemble


def evaluate_compare(model, test_times, device):
    """Returns per-variable MAE/RMSE for Aurora baseline and ensemble."""
    model.eval()

    aurora_abs_err = {var: [] for var in VARIABLES}
    aurora_sq_err = {var: [] for var in VARIABLES}
    ensemble_abs_err = {var: [] for var in VARIABLES}
    ensemble_sq_err = {var: [] for var in VARIABLES}
    per_model_abs_err = {name: {var: [] for var in VARIABLES} for name in BASE_MODELS}
    per_model_sq_err = {name: {var: [] for var in VARIABLES} for name in BASE_MODELS}

    lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
    valid_count = 0

    with torch.no_grad():
        for test_time in test_times:
            weather_now, _ = load_cached_weather_silent(test_time, VARIABLES)
            weather_now = _squeeze_weather(weather_now)
            gt_next, _ = load_cached_weather_silent(test_time + lead_time, VARIABLES)
            gt_next = _squeeze_weather(gt_next)

            if weather_now is None or gt_next is None:
                print(f"  [SKIP] Missing weather data at {test_time}")
                continue

            historical_time = test_time - lead_time * PREDICT_TIME
            try:
                historical_mses = compute_historical_mses_24h(historical_time)
            except Exception as e:
                print(f"  [SKIP] Historical MSE failed at {test_time}: {e}")
                continue
            model_mses = historical_mses.flatten()

            curr_forecasts = []
            skip = False
            for name in BASE_MODELS:
                f_curr_full = load_cached_prediction_silent(name, test_time)
                if f_curr_full is None:
                    print(f"  [SKIP] Missing {name} forecast at {test_time}")
                    skip = True
                    break
                curr_forecasts.append(_forecast_lead0(f_curr_full))
            if skip:
                continue

            aligned_curr = _crop_to_min_dims(curr_forecasts + [gt_next])
            curr_forecasts = aligned_curr[:-1]
            gt_next = aligned_curr[-1]

            forecasts_stacked = np.stack(curr_forecasts, axis=0)

            weather_tensor = torch.from_numpy(weather_now.astype(np.float32)).unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(model_mses.astype(np.float32)).unsqueeze(0).to(device)
            forecasts_tensor = torch.from_numpy(forecasts_stacked.astype(np.float32)).unsqueeze(0).to(device)

            concentration = model(weather_tensor, mses_tensor)
            weights = concentration / concentration.sum(dim=2, keepdim=True)
            ensemble_pred = compute_ensemble(weights, forecasts_tensor)[0].cpu().numpy()

            aurora_pred = curr_forecasts[AURORA_IDX]

            for var_idx, var in enumerate(VARIABLES):
                ens_v = ensemble_pred[var_idx]
                aur_v = aurora_pred[var_idx]
                gt_v = gt_next[var_idx]

                aurora_abs_err[var].append(np.abs(aur_v - gt_v))
                aurora_sq_err[var].append((aur_v - gt_v) ** 2)
                ensemble_abs_err[var].append(np.abs(ens_v - gt_v))
                ensemble_sq_err[var].append((ens_v - gt_v) ** 2)

                for m_idx, m_name in enumerate(BASE_MODELS):
                    m_v = curr_forecasts[m_idx][var_idx]
                    per_model_abs_err[m_name][var].append(np.abs(m_v - gt_v))
                    per_model_sq_err[m_name][var].append((m_v - gt_v) ** 2)

            valid_count += 1

    results = {}
    for var in VARIABLES:
        if not aurora_abs_err[var]:
            continue
        aur_mae = float(np.mean(np.concatenate([a.flatten() for a in aurora_abs_err[var]])))
        aur_rmse = float(np.sqrt(np.mean(np.concatenate([s.flatten() for s in aurora_sq_err[var]]))))
        ens_mae = float(np.mean(np.concatenate([a.flatten() for a in ensemble_abs_err[var]])))
        ens_rmse = float(np.sqrt(np.mean(np.concatenate([s.flatten() for s in ensemble_sq_err[var]]))))
        results[var] = {
            "aurora_mae": aur_mae,
            "aurora_rmse": aur_rmse,
            "ensemble_mae": ens_mae,
            "ensemble_rmse": ens_rmse,
        }

    per_model_results = {}
    for m_name in BASE_MODELS:
        per_model_results[m_name] = {}
        for var in VARIABLES:
            if not per_model_abs_err[m_name][var]:
                continue
            m_mae = float(np.mean(np.concatenate([a.flatten() for a in per_model_abs_err[m_name][var]])))
            m_rmse = float(np.sqrt(np.mean(np.concatenate([s.flatten() for s in per_model_sq_err[m_name][var]]))))
            per_model_results[m_name][var] = {"mae": m_mae, "rmse": m_rmse}

    return results, per_model_results, valid_count


def format_diff(val):
    if val >= 0:
        return f"(+{val:.6f})"
    return f"({val:.6f})"


def write_metrics(results, per_model_results, output_path, valid_count):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = []

    lines.append(f"# Evaluation: Supervised Actor Ensemble vs Aurora baseline")
    lines.append(f"# Test times: 2015 (36 dates), valid samples: {valid_count}")
    lines.append(f"# Variables: {VARIABLES}")
    lines.append(f"# Base models: {BASE_MODELS}")
    lines.append("")

    header = "name\taurora_MAE\taurora_RMSE\tensemble_MAE(diff)\tensemble_RMSE(diff)"
    lines.append(header)

    for var in VARIABLES:
        if var not in results:
            continue
        r = results[var]
        mae_diff = r["ensemble_mae"] - r["aurora_mae"]
        rmse_diff = r["ensemble_rmse"] - r["aurora_rmse"]
        line = (
            f"{var}\t"
            f"{r['aurora_mae']:.6f}\t"
            f"{r['aurora_rmse']:.6f}\t"
            f"{r['ensemble_mae']:.6f} {format_diff(mae_diff)}\t"
            f"{r['ensemble_rmse']:.6f} {format_diff(rmse_diff)}"
        )
        lines.append(line)

    lines.append("")
    lines.append("# ---- Per-model baseline metrics ----")
    pm_header = "name\t" + "\t".join(f"{m}_MAE\t{m}_RMSE" for m in BASE_MODELS)
    lines.append(pm_header)

    for var in VARIABLES:
        parts = [var]
        for m_name in BASE_MODELS:
            if var in per_model_results.get(m_name, {}):
                m = per_model_results[m_name][var]
                parts.append(f"{m['mae']:.6f}")
                parts.append(f"{m['rmse']:.6f}")
            else:
                parts.append("N/A")
                parts.append("N/A")
        lines.append("\t".join(parts))

    lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\nMetrics saved to: {output_path}")
    print("=" * 80)
    for line in lines:
        print(line)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ensemble vs Aurora baseline")
    parser.add_argument("--model-path", type=str,
                        default="./output_202602/supervised_actor_6h/models/best_actor.pth")
    parser.add_argument("--output-path", type=str,
                        default="./output_202602/supervised_actor_6h/eval/metrics_per_var.txt")
    parser.add_argument("--weather-cache-dir", type=str,
                        default="/data/work/wrm/project/weather-main/weather_cache")
    parser.add_argument("--prediction-cache-dir", type=str,
                        default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    global WEATHER_CACHE_DIR_LOCAL, PREDICTION_CACHE_DIR_LOCAL
    if args.weather_cache_dir:
        WEATHER_CACHE_DIR_LOCAL = args.weather_cache_dir
    if args.prediction_cache_dir:
        PREDICTION_CACHE_DIR_LOCAL = args.prediction_cache_dir
    prev = WEATHER_CACHE_DIR_LOCAL
    _resolve_weather_cache_root()
    if prev != WEATHER_CACHE_DIR_LOCAL:
        print(f"[INFO] Weather cache dir fallback: {prev} -> {WEATHER_CACHE_DIR_LOCAL}")

    device_str = args.device or DEVICE
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    print(f"[INFO] Loading model from: {args.model_path}")
    model = PPOActorMultiVar().to(device)
    state_dict = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[INFO] Model loaded. Variables={VARIABLES}, BaseModels={BASE_MODELS}")

    print(f"[INFO] Evaluating on {len(EVAL_TIMES)} test times ...")
    results, per_model_results, valid_count = evaluate_compare(model, EVAL_TIMES, device)

    print(f"[INFO] Valid samples: {valid_count}/{len(EVAL_TIMES)}")
    write_metrics(results, per_model_results, args.output_path, valid_count)


if __name__ == "__main__":
    main()
