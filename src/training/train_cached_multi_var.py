# src/training/train_cached_multi_var.py
"""
多变量统一权重版本的训练脚本
一个模型学习所有变量的组合权重，输出16个权重（4变量 × 4模型）
"""
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob
import csv
import time as _time
import torch
import matplotlib.pyplot as plt

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.environment_cached_multi_var import (
    WeatherEnvCachedMultiVar, 
    load_cached_weather,
    load_cached_prediction,
    NUM_VARIABLES,
    TOTAL_WEIGHTS
)
from src.environment import save_weather_cache, save_prediction_cache
from src.agent_multi_var import DDPGAgentMultiVar
from src.config import *

# 评估结果保存目录
EVAL_OUTPUT_DIR = "./eval_results_multi_var"
os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)


def _find_latest_episode(models_dir: str, prefix="actor_multi_var_", suffix=".pth"):
    """扫描 models_dir 下的 actor_multi_var_{ep}.pth，返回(max_ep 或 None)"""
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
# 测试相关函数（使用缓存数据，多变量）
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
        import importlib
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
    
    # 尝试从缓存加载
    try:
        cached_forecast = load_cached_prediction(name, start_time)
        return cached_forecast
    except FileNotFoundError:
        print(f"📥 Prediction cache not found for {name} at {start_time}, running inference...")
    
    # 缓存未命中，需要运行模型推理
    if device is None:
        device = torch.device(DEVICE)
    
    if isinstance(device, str):
        device = torch.device(device)
    
    print(f"🔧 Using device: {device} for model {name}")
    
    # 加载模型到指定设备
    model = _load_model_if_needed(name, device)
    data_source = _get_data_source()
    
    # 运行推理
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
    
    # 推理完成后释放模型显存
    if name in _loaded_models:
        del _loaded_models[name]
    torch.cuda.empty_cache()
    
    return forecast


def get_ground_truth(start_time, device):
    """获取所有变量的地面真值"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = fetch_weather_with_cache(t, device)
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    gt = gt[:, :, :, :-1, :]
    return gt


def prefetch_all_caches(test_times, device):
    """批量预生成所有测试时间点需要的缓存"""
    from src.environment_cached_multi_var import _get_cache_path
    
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
    
    # 按模型批量生成缺失的缓存
    for name in BASE_MODELS:
        if not missing_caches[name]:
            print(f"✅ All caches exist for {name}, skipping...")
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
        print(f"✅ Completed all caches for {name}")
    
    print("✅ All prediction caches are ready!")


def evaluate_with_historical_mse_cached_multi_var(agent, test_time, device):
    """
    使用历史数据计算MSE来获取RL权重进行测试（多变量版本）
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 1. 获取历史天气数据（所有变量）
    historical_weather_full, _ = fetch_weather_with_cache(historical_time, device)
    # 处理维度: (1, 1, NUM_VARIABLES, H, W) -> (NUM_VARIABLES, H, W)
    if historical_weather_full.dim() > 4:
        historical_weather = historical_weather_full.squeeze(0).squeeze(0)
    elif historical_weather_full.dim() == 4:
        historical_weather = historical_weather_full.squeeze(0)
    else:
        historical_weather = historical_weather_full
    
    # 2. 从缓存加载基础模型预测结果
    historical_forecasts = {}
    current_forecasts = {}
    
    for name in BASE_MODELS:
        historical_f = run_base_model_inference_cached(name, historical_time, device)
        historical_forecasts[name] = historical_f
        
        current_f = run_base_model_inference_cached(name, test_time, device)
        current_forecasts[name] = current_f
    
    # 3. 获取历史GT和当前GT
    historical_gt = get_ground_truth(historical_time, device)
    current_gt = get_ground_truth(test_time, device)
    
    # 4. 计算各模型在历史数据上的RMSE（每个变量每个模型）
    # individual_rmses shape: (16,) 按变量排列
    individual_rmses = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
    for var_idx in range(NUM_VARIABLES):
        for model_idx, name in enumerate(BASE_MODELS):
            var_forecast = historical_forecasts[name][:, :, var_idx:var_idx+1, :, :]
            var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]
            rmse = np.sqrt(np.mean((var_forecast - var_gt)**2))
            idx = var_idx * NUM_BASE_MODELS + model_idx
            individual_rmses[idx] = rmse
    
    # 5. RL智能体生成权重（16个）
    state = {
        'weather_data': historical_weather,
        'model_mses': individual_rmses
    }
    weights = agent.select_action(state, add_noise=False)  # (16,)
    weights_matrix = weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)  # (4, 4)
    
    # 6. 使用权重融合当前预测（每个变量独立加权）
    ensemble_forecast = np.zeros_like(current_forecasts[BASE_MODELS[0]])
    for var_idx in range(NUM_VARIABLES):
        var_weights = weights_matrix[var_idx]
        for model_idx, name in enumerate(BASE_MODELS):
            var_forecast = current_forecasts[name][:, :, var_idx:var_idx+1, :, :]
            ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += var_weights[model_idx] * var_forecast
    
    current_forecasts["RL_Ensemble"] = ensemble_forecast
    
    # 7. 计算结果
    results = {}
    results_per_var = {}
    
    # 各模型的总体RMSE和各变量RMSE
    for name in BASE_MODELS:
        results[name] = np.sqrt(np.mean((current_forecasts[name] - current_gt)**2))
        results_per_var[name] = {}
        for var_idx, var_name in enumerate(VARIABLES):
            var_forecast = current_forecasts[name][:, :, var_idx:var_idx+1, :, :]
            var_gt = current_gt[:, :, var_idx:var_idx+1, :, :]
            results_per_var[name][var_name] = np.sqrt(np.mean((var_forecast - var_gt)**2))
    
    # RL Ensemble的总体RMSE和各变量RMSE
    results['RL_Ensemble'] = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
    results_per_var['RL_Ensemble'] = {}
    for var_idx, var_name in enumerate(VARIABLES):
        var_forecast = ensemble_forecast[:, :, var_idx:var_idx+1, :, :]
        var_gt = current_gt[:, :, var_idx:var_idx+1, :, :]
        results_per_var['RL_Ensemble'][var_name] = np.sqrt(np.mean((var_forecast - var_gt)**2))
    
    return results, results_per_var, weights_matrix, current_forecasts, current_gt


def save_evaluation_plot_multi_var(all_forecasts, gt, episode, test_time):
    """保存多变量评估可视化图表"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for var_idx, var_name in enumerate(VARIABLES):
        ax = axes[var_idx]
        
        for name, forecast in all_forecasts.items():
            rmses = []
            for t_idx in range(len(LEAD_HOURS)):
                var_forecast = forecast[0][t_idx, var_idx]
                var_gt = gt[0][t_idx, var_idx]
                rmse = np.sqrt(np.mean((var_forecast - var_gt)**2))
                rmses.append(rmse)
            
            if name == "RL_Ensemble":
                ax.plot(LEAD_HOURS, rmses, label=name, marker='s', linewidth=3, color='black', zorder=10)
            else:
                ax.plot(LEAD_HOURS, rmses, label=name, marker='o', alpha=0.7, linestyle='--')

        ax.set_title(f"Variable: {var_name} (RMSE Comparison)", fontsize=14)
        ax.set_xlabel("Lead Time (Hours)")
        ax.set_ylabel("RMSE")
        ax.set_xticks(LEAD_HOURS)
        ax.set_xlim(min(LEAD_HOURS) - 2, max(LEAD_HOURS) + 2)
        ax.legend()
        ax.grid(True, which='both', linestyle=':', alpha=0.5)

    plt.tight_layout()
    time_str = test_time.strftime('%Y%m%d%H')
    save_path = os.path.join(EVAL_OUTPUT_DIR, f"ep{episode}_{time_str}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"      📊 Plot saved: {save_path}")


def save_evaluation_csv_multi_var(all_forecasts, gt, episode, test_time):
    """保存多变量评估结果到CSV"""
    LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
    time_str = test_time.strftime('%Y%m%d%H')
    csv_path = os.path.join(EVAL_OUTPUT_DIR, f"ep{episode}_{time_str}.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model_Name", "Lead_Hour", "Variable", "RMSE"])
        
        for name, forecast in all_forecasts.items():
            for var_idx, var_name in enumerate(VARIABLES):
                for t_idx, lead in enumerate(LEAD_HOURS):
                    var_forecast = forecast[0][t_idx, var_idx]
                    var_gt = gt[0][t_idx, var_idx]
                    rmse = np.sqrt(np.mean((var_forecast - var_gt)**2))
                    writer.writerow([name, lead, var_name, f"{rmse:.6f}"])
    print(f"      📄 CSV saved: {csv_path}")


def train_multi_variable():
    """
    多变量统一权重训练函数
    一个模型同时学习所有变量的权重组合
    """
    print(f"{'='*60}")
    print(f"Starting multi-variable unified weight training")
    print(f"Variables: {VARIABLES}")
    print(f"Total weights: {TOTAL_WEIGHTS} ({NUM_VARIABLES} vars × {NUM_BASE_MODELS} models)")
    print(f"Device: {DEVICE}")
    print(f"{'='*60}")
    
    # 创建多变量环境和智能体
    env = WeatherEnvCachedMultiVar()
    agent = DDPGAgentMultiVar()

    # 配置
    models_dir = "./models_multi_var"
    best_model_dir = "./best_model_multi_var"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # 测试配置
    TEST_INTERVAL = 5
    TEST_TIMES = [
        datetime(2022, 1, 8),
    ]
    
    # 预生成所有测试时间点需要的缓存
    print("\n" + "="*60)
    print(f"📦 [MultiVar] Pre-fetching all prediction caches...")
    print("="*60)
    prefetch_all_caches(TEST_TIMES, device)
    print("="*60 + "\n")
    
    best_rmse = float('inf')
    best_episode = 0

    # 断点续训
    start_episode = 1
    latest_ep = _find_latest_episode(models_dir, prefix="actor_multi_var_", suffix=".pth")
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

        print(f"\r[MultiVar] Episode {i_episode}\tAvg Score: {np.mean(scores_window):.2f}\t"
              f"Ensemble MSE: {info.get('ensemble_mse', 0):.4f}", end="")

        if i_episode % UPDATE_INTERVAL == 0:
            for _ in range(UPDATE_EPOCHS):
                agent.update_model()
            print(f"\r[MultiVar] Episode {i_episode}\tAvg Score: {np.mean(scores_window):.2f}")

        # ===== 测试阶段 =====
        if i_episode % TEST_INTERVAL == 0:
            print(f"\n{'='*60}")
            print(f"🧪 [MultiVar] Episode {i_episode}: Running evaluation...")
            print(f"{'='*60}")
            
            all_results = []
            total_rmse_sum = 0
            
            for test_time in TEST_TIMES:
                try:
                    results, results_per_var, weights_matrix, forecasts, gt = \
                        evaluate_with_historical_mse_cached_multi_var(agent, test_time, device)
                    all_results.append(results)
                    total_rmse_sum += results['RL_Ensemble']
                    
                    print(f"\n📅 Test Time: {test_time}")
                    print(f"\n   Weights Matrix (4 vars × 4 models):")
                    for var_idx, var_name in enumerate(VARIABLES):
                        weights_str = ", ".join([f"{w:.4f}" for w in weights_matrix[var_idx]])
                        print(f"      {var_name}: [{weights_str}]")
                    
                    print(f"\n   Model RMSEs (Total):")
                    for name in BASE_MODELS:
                        print(f"      {name}: {results[name]:.6f}")
                    print(f"   RL_Ensemble: {results['RL_Ensemble']:.6f}")
                    
                    print(f"\n   Per-Variable RMSEs:")
                    for var_name in VARIABLES:
                        var_results = [f"{name}: {results_per_var[name][var_name]:.4f}" 
                                      for name in BASE_MODELS + ['RL_Ensemble']]
                        print(f"      {var_name}: {' | '.join(var_results)}")
                    
                    try:
                        save_evaluation_plot_multi_var(forecasts, gt, i_episode, test_time)
                        save_evaluation_csv_multi_var(forecasts, gt, i_episode, test_time)
                    except Exception as plot_e:
                        print(f"      ⚠️ Failed to save plot/csv: {plot_e}")
                    
                except Exception as e:
                    import traceback
                    print(f"⚠️ Evaluation failed for {test_time}: {e}")
                    traceback.print_exc()
                    continue
            
            if len(all_results) > 0:
                avg_rmse = total_rmse_sum / len(all_results)
                print(f"\n📊 [MultiVar] Average RMSE: {avg_rmse:.6f}")
                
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
                            f.write(f"variables: {VARIABLES}\n")
                            f.write(f"total_weights: {TOTAL_WEIGHTS}\n")
                            f.write(f"timestamp: {datetime.now().isoformat()}\n")
                    except Exception as rec_e:
                        print(f"   ⚠️ Failed to save record: {rec_e}")
                    
                    print(f"🏆 [MultiVar] New best model! Episode {i_episode}, RMSE {best_rmse:.6f}")
                else:
                    print(f"📈 [MultiVar] Current best: Episode {best_episode}, RMSE {best_rmse:.6f}")
            
            print(f"{'='*60}\n")
        
        # 定期保存模型
        if i_episode % 10 == 0:
            agent.save(models_dir, i_episode)

    env.close()
    print("\n" + "="*60)
    print(f"[MultiVar] Training complete.")
    print(f"🏆 Best model: Episode {best_episode}, RMSE: {best_rmse:.6f}")
    print(f"   Saved at: {best_model_dir}")
    print("="*60)
    return scores


def main():
    """命令行入口"""
    train_multi_variable()


if __name__ == '__main__':
    main()
