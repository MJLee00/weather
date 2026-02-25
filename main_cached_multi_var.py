# main_cached_multi_var.py
"""
多变量缓存版本的主入口文件 - 2022年全年训练，2015年1月10天测试
此版本不加载预训练模型，直接使用已缓存的预测结果进行训练。

配置:
    - 训练数据: 2022年1月1日 - 2022年12月31日
    - 测试数据: 2015年1月1日 - 2015年1月10日 (10天)
    - 变量: 多变量 (t850, z500, v925, u850)

使用方法:
    python main_cached_multi_var.py
"""
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob
import csv
import importlib
import time as _time
import torch
import matplotlib.pyplot as plt

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.environment_cached import (
    WeatherEnvCached, 
    load_cached_weather,
    load_cached_prediction
)
from src.environment import save_weather_cache, save_prediction_cache
from src.agent import DDPGAgent
from src.config import *

# =========================================================================
# 本地配置覆盖（可在此处覆盖 config.py 中的默认值）
# =========================================================================
TRAIN_BATCH_SIZE = 64  # 训练批次大小，覆盖 config.py 中的 BATCH_SIZE

# 评估结果保存目录
EVAL_OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/eval_results_multi_var"
os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)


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


# =========================================================================
# 测试相关函数（使用缓存数据，缓存不存在时下载并保存）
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


def get_ground_truth(start_time, device):
    """获取所有提前期的地面真值 [B, T, V, H, W]"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = fetch_weather_with_cache(t, device)
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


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


def prefetch_all_weather_caches(test_times, device):
    """
    批量预下载所有测试时间点需要的天气数据（ERA5 Ground Truth）。
    包括：历史时间点、测试时间点、以及预测未来时间点的天气数据。
    """
    from src.environment_cached import _get_weather_cache_path
    import os
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    # 收集所有需要的天气数据时间点
    all_weather_times = set()
    for test_time in test_times:
        # 历史时间点（用于计算 RL 权重）
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_weather_times.add(historical_time)
        
        # 历史预测的未来时间点（用于计算历史 RMSE）
        for i in range(PREDICT_TIME):
            future_time = historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            all_weather_times.add(future_time)
        
        # 当前测试时间点
        all_weather_times.add(test_time)
        
        # 当前预测的未来时间点（用于计算测试 RMSE）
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
    
    # 批量下载缺失的天气数据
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
    一次性处理所有缺失的缓存，避免模型反复加载/释放。
    """
    from src.environment_cached import _get_cache_path
    import os
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    # 收集所有需要的时间点
    all_times = set()
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_times.add(historical_time)
        all_times.add(test_time)
    
    # 检查哪些缓存缺失
    missing_caches = {}  # {model_name: [time1, time2, ...]}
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
        
        print(f"📥 Generating {len(missing_caches[name])} missing prediction caches for {name}...")
        
        # 加载模型一次
        model = _load_model_if_needed(name, device)
        data_source = _get_data_source()
        
        # 批量处理所有缺失的时间点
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
            
            # 保存到缓存
            if USE_PREDICTION_CACHE:
                save_prediction_cache(name, t, forecast)
        
        # 处理完这个模型后释放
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
    from src.environment_cached import _get_cache_path
    cache_path = _get_cache_path(model_name, start_time)
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return None


def load_cached_weather_silent(time, variables):
    """静默加载天气缓存（不打印日志）"""
    from src.environment_cached import _get_weather_cache_path
    cache_path = _get_weather_cache_path(time, variables)
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached['weather_data'], cached['coords'].item()
    return None, None


def get_ground_truth_silent(start_time):
    """静默获取地面真值（不打印日志）"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        gt_list.append(cached_weather)
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


def evaluate_with_historical_mse_cached(agent, test_time, device, return_forecasts=False):
    """
    使用历史数据计算MSE来获取RL权重进行测试（低内存优化版本）
    
    参数:
        return_forecasts: 是否返回完整预测数据（用于绘图，占用大量内存）
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 1. 获取历史天气数据（静默）
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        raise RuntimeError(f"Weather cache not found for {historical_time}")
    
    # 2. 获取历史GT（静默）
    historical_gt = get_ground_truth_silent(historical_time)
    
    # 3. 逐模型计算历史 RMSE
    individual_rmses = []
    for name in BASE_MODELS:
        historical_f = load_cached_prediction_silent(name, historical_time)
        if historical_f is None:
            raise RuntimeError(f"Cache not found for {name} at {historical_time}")
        if historical_f.shape[1] != PREDICT_TIME:
            historical_f = historical_f[:, :PREDICT_TIME, :, :, :]
        rmse = np.sqrt(np.mean((historical_f - historical_gt)**2))
        individual_rmses.append(rmse)
        del historical_f
    
    del historical_gt
    
    # 4. RL智能体生成权重
    weather_tensor = torch.from_numpy(historical_weather).to(device)
    state = {
        'weather_data': weather_tensor,
        'model_mses': np.array(individual_rmses, dtype=np.float32)
    }
    weights = agent.select_action(state, add_noise=False)
    
    del weather_tensor, historical_weather
    torch.cuda.empty_cache()
    
    # 5. 获取当前GT（静默）
    current_gt = get_ground_truth_silent(test_time)
    
    # 6. 逐模型计算当前 RMSE 和集成
    results = {}
    ensemble_forecast = None
    current_forecasts_for_plot = {} if return_forecasts else None
    
    for i, name in enumerate(BASE_MODELS):
        current_f = load_cached_prediction_silent(name, test_time)
        if current_f is None:
            raise RuntimeError(f"Cache not found for {name} at {test_time}")
        if current_f.shape[1] != PREDICT_TIME:
            current_f = current_f[:, :PREDICT_TIME, :, :, :]
        
        results[name] = np.sqrt(np.mean((current_f - current_gt)**2))
        
        if ensemble_forecast is None:
            ensemble_forecast = weights[i] * current_f.copy()
        else:
            ensemble_forecast += weights[i] * current_f
        
        if return_forecasts:
            current_forecasts_for_plot[name] = current_f
        else:
            del current_f
    
    results['RL_Ensemble'] = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
    
    var_rmses = []
    for v_idx, var in enumerate(VARIABLES):
        var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, v_idx] - current_gt[:, :, v_idx])**2))
        results[f'var_{var}'] = var_rmse
        var_rmses.append(var_rmse)
    
    results['total_var_rmse'] = np.mean(var_rmses)
    
    if return_forecasts:
        current_forecasts_for_plot["RL_Ensemble"] = ensemble_forecast
        return results, weights, current_forecasts_for_plot, current_gt
    else:
        del ensemble_forecast, current_gt
        import gc
        gc.collect()
        return results, weights, None, None


def save_evaluation_plot(all_forecasts, gt, episode, test_time):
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
    save_path = os.path.join(EVAL_OUTPUT_DIR, f"ep{episode}_{time_str}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"      📊 Plot saved: {save_path}")


def save_evaluation_csv(all_forecasts, gt, episode, test_time):
    """保存评估结果到CSV"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
    time_str = test_time.strftime('%Y%m%d%H')
    csv_path = os.path.join(EVAL_OUTPUT_DIR, f"ep{episode}_{time_str}.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model_Name", "Lead_Hour", "Variable", "RMSE"])
        
        for name, forecast in all_forecasts.items():
            for t_idx, lead in enumerate(LEAD_HOURS):
                for v_idx, var in enumerate(VARIABLES):
                    rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                    writer.writerow([name, lead, var, f"{rmse:.6f}"])
    print(f"      📄 CSV saved: {csv_path}")


def train_multi_var():
    """主训练函数（多变量缓存版本 - 2022年全年训练，2015年1月10天测试）"""
    print(f"{'='*60}")
    print(f"Starting MULTI-VARIABLE cached training")
    print(f"Device: {DEVICE}")
    print(f"Variables: {VARIABLES}")
    print(f"{'='*60}")
    print("🚀 This version uses cached predictions - NO models will be loaded!")
    print("📅 Training period: 2022-01-01 to 2022-12-31")
    print("📅 Test times: 2015-01-01 to 2015-01-10 (10 days)")

    # 创建缓存版本的环境和智能体（使用2022年全年数据进行训练）
    env = WeatherEnvCached(
        start_date=datetime(2022, 1, 1),
        end_date=datetime(2022, 12, 31)
    )
    agent = DDPGAgent()
    
    # 覆盖 batch size 配置
    agent.replay_buffer.batch_size = TRAIN_BATCH_SIZE
    print(f"📦 Training batch size: {TRAIN_BATCH_SIZE}")

    # 配置
    models_dir = "/data/work/wrm/project/weather-main/output_202602/models_multi_var"
    best_model_dir = "/data/work/wrm/project/weather-main/output_202602/best_model_multi_var"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # 测试配置 - 2015年1月1日到1月10日（10天）
    TEST_INTERVAL = 5
    TEST_TIMES = [
        datetime(2015, 1, 1),
        datetime(2015, 1, 2),
        datetime(2015, 1, 3),
        datetime(2015, 1, 4),
        datetime(2015, 1, 5),
        datetime(2015, 1, 6),
        datetime(2015, 1, 7),
        datetime(2015, 1, 8),
        datetime(2015, 1, 9),
        datetime(2015, 1, 10),
    ]
    
    # 预生成所有测试时间点需要的缓存（天气数据 + 预测数据）
    print("\n" + "="*60)
    print("📦 Pre-fetching all caches for test times...")
    print("   This includes: ERA5 weather data + Model prediction caches")
    print("="*60)
    prefetch_all_caches(TEST_TIMES, device)
    print("\n" + "="*60)
    print("✅ All caches ready! Starting training...")
    print("="*60 + "\n")
    
    best_total_rmse = float('inf')
    best_episode = 0

    # 断点续训
    start_episode = 1
    latest_ep = _find_latest_episode(models_dir, prefix="actor_", suffix=".pth")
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
                        best_total_rmse = float(line.split(":")[1].strip())
                    elif line.startswith("best_episode:"):
                        best_episode = int(line.split(":")[1].strip())
            print(f"[Resume] Best model: Episode {best_episode}, RMSE {best_total_rmse:.6f}")
        except:
            pass

    scores, scores_window = [], deque(maxlen=100)

    for i_episode in range(start_episode, NUM_TRAINING_EPISODES + 1):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(MAX_STEPS_PER_EPISODE):
            action = agent.select_action(state)
            current_time = env.current_time  # 记录step前的时间
            next_state, reward, terminated, truncated, info = env.step(action)
            next_time = env.current_time     # 记录step后的时间
            agent.step(state, action, reward, next_state, terminated or truncated,
                       current_time=current_time, next_time=next_time)
            state = next_state
            episode_reward += reward
            if terminated or truncated:
                break

        scores_window.append(episode_reward)
        scores.append(episode_reward)

        print(f"\r[MultiVar] Episode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}\t"
              f"Ensemble MSE: {info.get('ensemble_mse', 0):.4f}", end="")

        if i_episode % UPDATE_INTERVAL == 0:
            # 确保 buffer 中有足够的样本才进行更新
            if len(agent.replay_buffer) >= TRAIN_BATCH_SIZE:
                for _ in range(UPDATE_EPOCHS):
                    agent.update_model()
            print(f"\r[MultiVar] Episode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}")

        # ===== 测试阶段 =====
        if i_episode % TEST_INTERVAL == 0:
            print(f"\n{'='*60}")
            print(f"🧪 [MultiVar] Episode {i_episode}: Running evaluation (cached mode)...")
            print(f"{'='*60}")
            
            all_results = []
            total_rmse_sum = 0
            
            # 只对第一个和最后一个测试时间点绘图
            plot_indices = {0, len(TEST_TIMES) - 1}
            
            for idx, test_time in enumerate(TEST_TIMES):
                try:
                    need_plot = idx in plot_indices
                    results, weights, forecasts, gt = evaluate_with_historical_mse_cached(
                        agent, test_time, device, return_forecasts=need_plot
                    )
                    all_results.append(results)
                    total_rmse_sum += results['total_var_rmse']
                    
                    print(f"\n📅 Test Time: {test_time}")
                    print(f"   Weights: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in weights]))}")
                    print(f"   Model RMSEs:")
                    for name in BASE_MODELS:
                        print(f"      {name}: {results[name]:.6f}")
                    print(f"   RL_Ensemble: {results['RL_Ensemble']:.6f}")
                    print(f"   Variable RMSEs:")
                    for var in VARIABLES:
                        print(f"      {var}: {results[f'var_{var}']:.6f}")
                    print(f"   Total Var RMSE: {results['total_var_rmse']:.6f}")
                    
                    if need_plot and forecasts is not None:
                        try:
                            save_evaluation_plot(forecasts, gt, i_episode, test_time)
                            save_evaluation_csv(forecasts, gt, i_episode, test_time)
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
                avg_total_rmse = total_rmse_sum / len(all_results)
                print(f"\n📊 [MultiVar] Average Total RMSE across {len(all_results)} test times: {avg_total_rmse:.6f}")
                
                if avg_total_rmse < best_total_rmse:
                    best_total_rmse = avg_total_rmse
                    best_episode = i_episode
                    
                    try:
                        agent.save(best_model_dir, "best")
                        print(f"   💾 Best model saved to {best_model_dir}/actor_best.pth")
                    except Exception as save_e:
                        print(f"   ⚠️ Failed to save best model: {save_e}")
                    
                    try:
                        with open(best_record_file, 'w') as f:
                            f.write(f"best_rmse: {best_total_rmse}\n")
                            f.write(f"best_episode: {best_episode}\n")
                            f.write(f"variables: {','.join(VARIABLES)}\n")
                            f.write(f"timestamp: {datetime.now().isoformat()}\n")
                    except Exception as rec_e:
                        print(f"   ⚠️ Failed to save record: {rec_e}")
                    
                    print(f"🏆 [MultiVar] New best model! Episode {i_episode}, RMSE {best_total_rmse:.6f}")
                else:
                    print(f"📈 [MultiVar] Current best: Episode {best_episode}, RMSE {best_total_rmse:.6f}")
            
            print(f"{'='*60}\n")
        
        # 定期保存模型
        if i_episode % 10 == 0:
            agent.save(models_dir, i_episode)

    env.close()
    print("\n" + "="*60)
    print("[MultiVar] Training complete (cached mode).")
    print(f"🏆 Best model: Episode {best_episode}, Total Var RMSE: {best_total_rmse:.6f}")
    print(f"   Saved at: {best_model_dir}")
    print(f"   Variables: {VARIABLES}")
    print("="*60)
    return scores
    

if __name__ == '__main__':
    train_multi_var()
