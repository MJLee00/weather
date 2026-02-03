# src/training/train_cached_single_var.py
"""
单变量缓存版本的训练脚本 - 2022年全年训练，2015年1月测试

此版本:
1. 不加载预训练模型，直接使用已缓存的预测结果
2. 只训练单个气象变量的权重组合
3. 如果缓存不存在，会自动下载数据并保存到缓存

配置:
    - 训练数据: 2022年1月1日 - 2022年12月31日
    - 测试数据: 2015年每月1号和15号 (24个时间点)
"""
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob
import csv
import argparse
import importlib
import time as _time
import torch
import matplotlib.pyplot as plt

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.environment_cached_single_var import (
    WeatherEnvCachedSingleVar, 
    load_cached_weather,
    load_cached_prediction
)
from src.environment import save_weather_cache, save_prediction_cache
from src.agent_single_var import DDPGAgentSingleVar
from src.config import *

# =========================================================================
# 本地配置覆盖
# =========================================================================
TRAIN_BATCH_SIZE = 64  # 训练批次大小

# 训练日期范围
TRAIN_START_DATE = datetime(2022, 1, 1)
TRAIN_END_DATE = datetime(2022, 12, 31)

# 测试时间点 - 2015年每月1号和15号（共24个时间点）
TEST_TIMES = []
for _month in range(1, 13):
    TEST_TIMES.append(datetime(2015, _month, 1))
    TEST_TIMES.append(datetime(2015, _month, 10))
    TEST_TIMES.append(datetime(2015, _month, 20))

# 评估结果保存目录（按变量分开）
def get_eval_output_dir(variable_name):
    dir_path = f"./eval_results_single_var_2022/{variable_name}"
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


def _find_latest_episode(models_dir: str, variable_name: str, prefix="actor_", suffix=".pth"):
    """扫描 models_dir 下的 actor_{var}_{ep}.pth，返回(max_ep 或 None)"""
    if not os.path.isdir(models_dir):
        return None
    pattern = os.path.join(models_dir, f"{prefix}{variable_name}_*{suffix}")
    files = glob.glob(pattern)
    max_ep = None
    for f in files:
        m = re.search(rf"{re.escape(prefix)}{re.escape(variable_name)}_(\d+){re.escape(suffix)}$", os.path.basename(f))
        if m:
            ep = int(m.group(1))
            if max_ep is None or ep > max_ep:
                max_ep = ep
    return max_ep


# =========================================================================
# 测试相关函数（使用缓存数据，单变量）
# 如果缓存不存在，会自动下载数据并保存
# =========================================================================

# 全局数据源（延迟初始化）
_data_source = None
# 全局模型缓存（延迟加载）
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
    """获取天气数据，优先使用缓存，缓存不存在时下载并保存"""
    MAX_RETRY = 100
    
    # 尝试从缓存加载
    try:
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        weather_tensor = torch.from_numpy(cached_weather).to(device)
        return weather_tensor, cached_coords
    except FileNotFoundError:
        print(f"📥 Weather cache not found for {time}, downloading...")
    
    # 缓存未命中，从远程获取
    data_source = _get_data_source()
    for k in range(MAX_RETRY):
        try:
            weather, coords = data.fetch_data(
                data_source,
                np.array([time], dtype="datetime64[ns]"),
                VARIABLES,
                device=device,
            )
            
            # 保存到缓存
            if USE_WEATHER_CACHE:
                save_weather_cache(time, VARIABLES, weather, coords)
            
            return weather, coords
        except Exception as e:
            print(f"⚠️ WB2 fetch failed (retry {k+1}/{MAX_RETRY}): {e}")
            _time.sleep(5)
    
    raise RuntimeError(f"WB2 fetch failed after max retries for time {time}")


def run_base_model_inference_cached(name, start_time, device=None):
    """从缓存加载模型预测结果，缓存不存在时运行推理并保存"""
    global _loaded_models
    
    # 尝试从缓存加载（有缓存就直接返回，不需要加载模型）
    try:
        cached_forecast = load_cached_prediction(name, start_time)
        return cached_forecast
    except FileNotFoundError:
        print(f"📥 Prediction cache not found for {name} at {start_time}, running inference...")
    
    # 缓存未命中，需要运行模型推理
    # 确保使用正确的设备（从 config 获取，强制使用 GPU）
    if device is None:
        device = torch.device(DEVICE)
    
    # 确保 device 是 torch.device 类型
    if isinstance(device, str):
        device = torch.device(device)
    
    print(f"🔧 Using device: {device} for model {name}")
    
    # 加载模型到指定设备
    model = _load_model_if_needed(name, device)
    data_source = _get_data_source()
    
    # 运行推理（使用 no_grad 减少显存开销）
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
    
    # 保存预测结果到缓存
    if USE_PREDICTION_CACHE:
        save_prediction_cache(name, start_time, forecast)
    
    # 推理完成后释放模型显存（避免多个模型同时占用显存导致OOM）
    if name in _loaded_models:
        del _loaded_models[name]
    torch.cuda.empty_cache()
    
    return forecast


def get_ground_truth_single_var(start_time, device, var_idx):
    """获取单变量的地面真值"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = fetch_weather_with_cache(t, device)
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    gt = gt[:, :, :, :-1, :]
    # 提取单变量
    return gt[:, :, var_idx:var_idx+1, :, :]


def run_base_model_inference_cached_single_var(name, start_time, var_idx, device=None):
    """从缓存加载模型预测结果（单变量），缓存不存在时运行推理"""
    # 使用完整预测缓存函数，然后提取单变量
    cached_forecast = run_base_model_inference_cached(name, start_time, device)
    # 提取单变量
    return cached_forecast[:, :, var_idx:var_idx+1, :, :]


def prefetch_all_weather_caches(test_times, device):
    """
    批量预下载所有测试时间点需要的天气数据（ERA5 Ground Truth）。
    """
    from src.environment_cached_single_var import _get_weather_cache_path
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    # 收集所有需要的天气数据时间点
    all_weather_times = set()
    for test_time in test_times:
        # 历史时间点
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_weather_times.add(historical_time)
        
        # 历史预测的未来时间点
        for i in range(PREDICT_TIME):
            future_time = historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            all_weather_times.add(future_time)
        
        # 当前测试时间点
        all_weather_times.add(test_time)
        
        # 当前预测的未来时间点
        for i in range(PREDICT_TIME):
            future_time = test_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            all_weather_times.add(future_time)
    
    # 检查哪些天气缓存缺失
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
    """
    批量预生成所有测试时间点需要的预测缓存。
    """
    from src.environment_cached_single_var import _get_cache_path
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    # 收集所有需要的时间点
    all_times = set()
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_times.add(historical_time)
        all_times.add(test_time)
    
    # 检查哪些缓存缺失
    missing_caches = {}
    for name in BASE_MODELS:
        missing_caches[name] = []
        for t in all_times:
            cache_path = _get_cache_path(name, t)
            if not os.path.exists(cache_path):
                missing_caches[name].append(t)
    
    # 按模型批量生成缺失的缓存（每个模型只加载一次）
    for name in BASE_MODELS:
        if not missing_caches[name]:
            print(f"✅ All prediction caches exist for {name}, skipping...")
            continue
        
        print(f"📥 Generating {len(missing_caches[name])} missing caches for {name}...")
        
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


def prefetch_all_caches(test_times, device):
    """
    批量预生成所有测试时间点需要的缓存（包括天气数据和预测数据）。
    """
    print("\n" + "="*60)
    print("📦 Step 1: Pre-fetching all WEATHER caches for test times...")
    print("="*60)
    prefetch_all_weather_caches(test_times, device)
    
    print("\n" + "="*60)
    print("📦 Step 2: Pre-fetching all PREDICTION caches for test times...")
    print("="*60)
    prefetch_all_prediction_caches(test_times, device)


def load_cached_prediction_silent(model_name, start_time):
    """静默加载预测缓存（不打印日志）"""
    from src.environment_cached_single_var import _get_cache_path
    cache_path = _get_cache_path(model_name, start_time)
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return None


def load_cached_weather_silent(time, variables):
    """静默加载天气缓存（不打印日志）"""
    from src.environment_cached_single_var import _get_weather_cache_path
    cache_path = _get_weather_cache_path(time, variables)
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached['weather_data'], cached['coords'].item()
    return None, None


def get_ground_truth_single_var_silent(start_time, var_idx):
    """静默获取单变量地面真值（不打印日志）"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        gt_list.append(cached_weather)
    
    gt = np.concatenate(gt_list, axis=1)
    gt = gt[:, :, :, :-1, :]
    return gt[:, :, var_idx:var_idx+1, :, :]


def evaluate_with_historical_mse_cached_single_var(agent, test_time, device, target_variable, var_idx, return_forecasts=False):
    """
    使用历史数据计算MSE来获取RL权重进行测试（单变量缓存版本，低内存优化）
    
    参数:
        return_forecasts: 是否返回完整预测数据（用于绘图，占用大量内存）
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 1. 获取历史天气数据（静默）
    historical_weather_full, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather_full is None:
        raise RuntimeError(f"Weather cache not found for {historical_time}")
    historical_weather = historical_weather_full[:, :, var_idx:var_idx+1, :, :]
    
    # 2. 获取历史GT（静默）
    historical_gt = get_ground_truth_single_var_silent(historical_time, var_idx)
    
    # 3. 逐模型计算历史 RMSE
    individual_rmses = []
    for name in BASE_MODELS:
        forecast_full = load_cached_prediction_silent(name, historical_time)
        if forecast_full is None:
            raise RuntimeError(f"Cache not found for {name} at {historical_time}")
        historical_f = forecast_full[:, :PREDICT_TIME, var_idx:var_idx+1, :, :]
        rmse = np.sqrt(np.mean((historical_f - historical_gt)**2))
        individual_rmses.append(rmse)
        del forecast_full, historical_f
    
    del historical_gt
    
    # 4. RL智能体生成权重
    weather_tensor = torch.from_numpy(historical_weather).to(device)
    state = {
        'weather_data': weather_tensor,
        'model_mses': np.array(individual_rmses, dtype=np.float32)
    }
    weights = agent.select_action(state, add_noise=False)
    
    del weather_tensor, historical_weather, historical_weather_full
    torch.cuda.empty_cache()
    
    # 5. 获取当前GT（静默）
    current_gt = get_ground_truth_single_var_silent(test_time, var_idx)
    
    # 6. 逐模型计算当前 RMSE 和集成
    results = {}
    ensemble_forecast = None
    current_forecasts_for_plot = {} if return_forecasts else None
    
    for i, name in enumerate(BASE_MODELS):
        forecast_full = load_cached_prediction_silent(name, test_time)
        if forecast_full is None:
            raise RuntimeError(f"Cache not found for {name} at {test_time}")
        current_f = forecast_full[:, :PREDICT_TIME, var_idx:var_idx+1, :, :]
        
        results[name] = np.sqrt(np.mean((current_f - current_gt)**2))
        
        if ensemble_forecast is None:
            ensemble_forecast = weights[i] * current_f.copy()
        else:
            ensemble_forecast += weights[i] * current_f
        
        if return_forecasts:
            current_forecasts_for_plot[name] = current_f
        else:
            del current_f
        del forecast_full
    
    results['RL_Ensemble'] = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
    results[f'var_{target_variable}'] = results['RL_Ensemble']
    
    if return_forecasts:
        current_forecasts_for_plot["RL_Ensemble"] = ensemble_forecast
        return results, weights, current_forecasts_for_plot, current_gt
    else:
        del ensemble_forecast, current_gt
        import gc
        gc.collect()
        return results, weights, None, None


def save_evaluation_plot_single_var(all_forecasts, gt, episode, test_time, target_variable):
    """保存单变量评估可视化图表"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    for name, forecast in all_forecasts.items():
        rmses = []
        for t_idx in range(len(LEAD_HOURS)):
            rmse = np.sqrt(np.mean((forecast[0][t_idx, 0] - gt[0][t_idx, 0])**2))
            rmses.append(rmse)
        
        if name == "RL_Ensemble":
            ax.plot(LEAD_HOURS, rmses, label=name, marker='s', linewidth=3, color='black', zorder=10)
        else:
            ax.plot(LEAD_HOURS, rmses, label=name, marker='o', alpha=0.7, linestyle='--')

    ax.set_title(f"Variable: {target_variable} (RMSE Comparison)", fontsize=14)
    ax.set_xlabel("Lead Time (Hours)")
    ax.set_ylabel("RMSE")
    ax.set_xticks(LEAD_HOURS) 
    ax.set_xlim(min(LEAD_HOURS) - 2, max(LEAD_HOURS) + 2)
    ax.legend()
    ax.grid(True, which='both', linestyle=':', alpha=0.5)

    plt.tight_layout()
    time_str = test_time.strftime('%Y%m%d%H')
    save_dir = get_eval_output_dir(target_variable)
    save_path = os.path.join(save_dir, f"ep{episode}_{time_str}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"      📊 Plot saved: {save_path}")


def save_evaluation_csv_single_var(all_forecasts, gt, episode, test_time, target_variable):
    """保存单变量评估结果到CSV"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
    time_str = test_time.strftime('%Y%m%d%H')
    save_dir = get_eval_output_dir(target_variable)
    csv_path = os.path.join(save_dir, f"ep{episode}_{time_str}.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model_Name", "Lead_Hour", "Variable", "RMSE"])
        
        for name, forecast in all_forecasts.items():
            for t_idx, lead in enumerate(LEAD_HOURS):
                rmse = np.sqrt(np.mean((forecast[0][t_idx, 0] - gt[0][t_idx, 0])**2))
                writer.writerow([name, lead, target_variable, f"{rmse:.6f}"])
    print(f"      📄 CSV saved: {csv_path}")


def train_single_variable(target_variable: str):
    """
    单变量训练函数 - 2022年全年训练，2015年1月测试
    
    参数:
        target_variable: 目标变量名称，例如 't850', 'z500', 'v925', 'u850'
    """
    print(f"{'='*60}")
    print(f"Starting single-variable cached training")
    print(f"Target Variable: {target_variable}")
    print(f"Device: {DEVICE}")
    print(f"Training period: {TRAIN_START_DATE.date()} to {TRAIN_END_DATE.date()}")
    print(f"Test times: 2015-01-01 to 2015-01-10 (10 days)")
    print(f"Batch size: {TRAIN_BATCH_SIZE}")
    print(f"{'='*60}")
    
    # 获取变量索引
    var_idx = VARIABLES.index(target_variable)
    
    # 创建单变量环境和智能体（使用2022年全年数据进行训练）
    env = WeatherEnvCachedSingleVar(
        target_variable=target_variable,
        start_date=TRAIN_START_DATE,
        end_date=TRAIN_END_DATE
    )
    agent = DDPGAgentSingleVar(variable_name=target_variable)
    
    # 覆盖 batch size 配置
    agent.replay_buffer.batch_size = TRAIN_BATCH_SIZE
    print(f"📦 Training batch size: {TRAIN_BATCH_SIZE}")

    # 配置（按变量分开保存）
    models_dir = f"./models_single_var_2022/{target_variable}"
    best_model_dir = f"./best_model_single_var_2022/{target_variable}"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # 测试配置
    TEST_INTERVAL = 5
    
    # 预生成所有测试时间点需要的缓存（避免重复加载/释放模型）
    print("\n" + "="*60)
    print(f"📦 [{target_variable}] Pre-fetching all prediction caches...")
    print("="*60)
    prefetch_all_caches(TEST_TIMES, device)
    print("="*60 + "\n")
    
    best_rmse = float('inf')
    best_episode = 0

    # 断点续训
    start_episode = 1
    latest_ep = _find_latest_episode(models_dir, target_variable, prefix="actor_", suffix=".pth")
    if latest_ep is not None:
        try:
            agent.load(directory=models_dir, ROUND=latest_ep)
            start_episode = latest_ep + 1
            print(f"[Resume] Loaded from '{models_dir}' with ROUND={latest_ep}. Resume at episode {start_episode}.")
        except Exception as e:
            print(f"[Resume][Warn] Found checkpoints but failed to load: {e}")

    # 尝试加载最佳模型的记录
    best_record_file = os.path.join(best_model_dir, "best_record.txt")
    if os.path.exists(best_record_file):
        try:
            with open(best_record_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith("best_rmse:"):
                        best_rmse = float(line.split(":")[1].strip())
                    elif line.startswith("best_episode:"):
                        best_episode = int(line.split(":")[1].strip())
            print(f"[Resume] Best model: Episode {best_episode}, RMSE {best_rmse:.6f}")
        except:
            pass

    scores, scores_window = [], deque(maxlen=100)

    for i_episode in range(start_episode, NUM_TRAINING_EPISODES + 1):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(MAX_STEPS_PER_EPISODE):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.step(state, action, reward, next_state, terminated or truncated)
            state = next_state
            episode_reward += reward
            if terminated or truncated:
                break

        scores_window.append(episode_reward)
        scores.append(episode_reward)

        print(f"\r[{target_variable}] Episode {i_episode}\tAvg Score: {np.mean(scores_window):.2f}\t"
              f"Ensemble MSE: {info.get('ensemble_mse', 0):.4f}", end="")

        if i_episode % UPDATE_INTERVAL == 0:
            # 确保 buffer 中有足够的样本才进行更新
            if len(agent.replay_buffer) >= TRAIN_BATCH_SIZE:
                for _ in range(UPDATE_EPOCHS):
                    agent.update_model()
            print(f"\r[{target_variable}] Episode {i_episode}\tAvg Score: {np.mean(scores_window):.2f}")

        # ===== 测试阶段 =====
        if i_episode % TEST_INTERVAL == 0:
            print(f"\n{'='*60}")
            print(f"🧪 [{target_variable}] Episode {i_episode}: Running evaluation...")
            print(f"{'='*60}")
            
            all_results = []
            total_rmse_sum = 0
            
            # 只对第一个和最后一个测试时间点绘图
            plot_indices = {0, len(TEST_TIMES) - 1}
            
            for idx, test_time in enumerate(TEST_TIMES):
                try:
                    need_plot = idx in plot_indices
                    results, weights, forecasts, gt = evaluate_with_historical_mse_cached_single_var(
                        agent, test_time, device, target_variable, var_idx, return_forecasts=need_plot
                    )
                    all_results.append(results)
                    total_rmse_sum += results['RL_Ensemble']
                    
                    print(f"\n📅 Test Time: {test_time}")
                    print(f"   Weights: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in weights]))}")
                    print(f"   Model RMSEs:")
                    for name in BASE_MODELS:
                        print(f"      {name}: {results[name]:.6f}")
                    print(f"   RL_Ensemble: {results['RL_Ensemble']:.6f}")
                    
                    if need_plot and forecasts is not None:
                        try:
                            save_evaluation_plot_single_var(forecasts, gt, i_episode, test_time, target_variable)
                            save_evaluation_csv_single_var(forecasts, gt, i_episode, test_time, target_variable)
                        except Exception as plot_e:
                            print(f"      ⚠️ Failed to save plot/csv: {plot_e}")
                        finally:
                            del forecasts, gt
                            import gc
                            gc.collect()
                    
                except Exception as e:
                    import traceback
                    print(f"⚠️ Evaluation failed for {test_time}: {e}")
                    traceback.print_exc()
                    continue
            
            if len(all_results) > 0:
                avg_rmse = total_rmse_sum / len(all_results)
                print(f"\n📊 [{target_variable}] Average RMSE: {avg_rmse:.6f}")
                
                if avg_rmse < best_rmse:
                    best_rmse = avg_rmse
                    best_episode = i_episode
                    
                    try:
                        agent.save(best_model_dir, "best")
                        print(f"   💾 Best model saved to {best_model_dir}")
                    except Exception as save_e:
                        print(f"   ⚠️ Failed to save best model: {save_e}")
                    
                    try:
                        with open(best_record_file, 'w') as f:
                            f.write(f"best_rmse: {best_rmse}\n")
                            f.write(f"best_episode: {best_episode}\n")
                            f.write(f"variable: {target_variable}\n")
                            f.write(f"timestamp: {datetime.now().isoformat()}\n")
                    except Exception as rec_e:
                        print(f"   ⚠️ Failed to save record: {rec_e}")
                    
                    print(f"🏆 [{target_variable}] New best model! Episode {i_episode}, RMSE {best_rmse:.6f}")
                else:
                    print(f"📈 [{target_variable}] Current best: Episode {best_episode}, RMSE {best_rmse:.6f}")
            
            print(f"{'='*60}\n")
        
        # 定期保存模型
        if i_episode % 10 == 0:
            agent.save(models_dir, i_episode)

    env.close()
    print("\n" + "="*60)
    print(f"[{target_variable}] Training complete.")
    print(f"🏆 Best model: Episode {best_episode}, RMSE: {best_rmse:.6f}")
    print(f"   Saved at: {best_model_dir}")
    print("="*60)
    return scores


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description="Single Variable Weather Model Training (Cached)")
    parser.add_argument(
        "--variable", "-v",
        type=str,
        required=True,
        choices=VARIABLES,
        help=f"Target variable to train. Options: {VARIABLES}"
    )
    
    args = parser.parse_args()
    train_single_variable(args.variable)


if __name__ == '__main__':
    main()
