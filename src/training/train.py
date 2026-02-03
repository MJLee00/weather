# src/training/train.py
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import os, re, glob, importlib
import csv
import torch
import matplotlib.pyplot as plt

from src.environment import (
    WeatherEnv, 
    load_cached_weather, save_weather_cache,
    load_cached_prediction, save_prediction_cache,
    save_full_prediction_cache
)
from src.agent import DDPGAgent
from src.config import *

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

# 评估结果保存目录
EVAL_OUTPUT_DIR = "./eval_results"
os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)


def _find_latest_episode(models_dir: str, prefix="actor_", suffix=".pth"):
    """扫描 models_dir 下的 actor_{ep}.pth，返回(max_ep 或 None)"""
    if not os.path.isdir(models_dir):
        return None
    pattern = os.path.join(models_dir, f"{prefix}*{suffix}")
    files = glob.glob(pattern)
    max_ep = None
    for f in files: 
        # 匹配 actor_数字.pth
        m = re.search(rf"{re.escape(prefix)}(\d+){re.escape(suffix)}$", os.path.basename(f))
        if m:
            ep = int(m.group(1))
            if max_ep is None or ep > max_ep:
                max_ep = ep
    return max_ep


# =========================================================================
# 测试相关函数（使用历史数据计算MSE）
# =========================================================================

def fetch_weather_with_cache(data_source, time, device):
    """获取天气数据，优先使用缓存"""
    import time as _time
    MAX_RETRY = 100
    
    # 尝试从缓存加载
    if USE_WEATHER_CACHE:
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        if cached_weather is not None:
            weather_tensor = torch.from_numpy(cached_weather).to(device)
            return weather_tensor, cached_coords
    
    # 缓存未命中，从远程获取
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


def get_ground_truth(data_source, start_time, device):
    """获取所有提前期的地面真值 [B, T, V, H, W]，使用缓存"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = fetch_weather_with_cache(data_source, t, device)
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


def run_base_model_inference(name, model, data_source, start_time, device):
    """运行单个基础模型的推理，使用缓存"""
    # 尝试从缓存加载预测结果
    if USE_PREDICTION_CACHE:
        cached_forecast = load_cached_prediction(name, start_time)
        if cached_forecast is not None:
            print(f"📦 Using cached prediction for {name} at {start_time}")
            return cached_forecast
    
    # 缓存未命中，运行推理
    io = ZarrBackend()
    _io = run.deterministic(
        [start_time],
        PREDICT_TIME,
        model,
        data_source,
        io,
        device=device,
    )
    
    # 提取当前实验所需的 4 个变量
    arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
    forecast = np.stack(arrays, axis=2)
    
    if name != 'Aurora':
        forecast = forecast[:, :, :, :-1, :]
    
    # 保存完整预测（所有变量）到缓存
    if SAVE_FULL_PREDICTION:
        save_full_prediction_cache(name, start_time, _io)
    
    # 保存当前实验所需的 4 变量预测到缓存
    if USE_PREDICTION_CACHE:
        save_prediction_cache(name, start_time, forecast)
    
    return forecast


def evaluate_with_historical_mse(agent, test_time, device):
    """
    使用历史数据计算MSE来获取RL权重进行测试（串行版本）
    
    注意：由于 earth2studio/zarr 使用 asyncio，多线程会导致事件循环冲突，
    因此使用串行执行。预测结果会被缓存，后续执行会很快。
    
    参数:
        agent: DDPGAgent实例
        test_time: 测试时间点（要预测的起始时间）
        device: 计算设备
    
    返回:
        results: 包含各模型和集成的RMSE
        weights: RL分配的权重
        all_forecasts: 所有预测结果（包含RL_Ensemble）
        current_gt: 真实值GT
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    data_source = data.WB2ERA5(cache=True)
    
    # 1. 获取历史天气数据（使用缓存）
    historical_weather, _ = fetch_weather_with_cache(data_source, historical_time, device)
    
    # 2. 串行运行基础模型推理（避免 asyncio 事件循环冲突）
    print(f"\n🚀 Evaluating at {test_time}...")
    
    historical_forecasts = {}
    current_forecasts = {}
    
    module = importlib.import_module("earth2studio.models.px")
    
    for name in BASE_MODELS:
        print(f"   🔄 [{name}] Running inference...")
        model_class = getattr(module, name)
        pkg = model_class.load_default_package()
        model_inst = model_class.load_model(pkg).to(device)
        model_inst.eval()

        # 历史预测（用于计算权重）
        historical_f = run_base_model_inference(name, model_inst, data_source, historical_time, device)
        historical_forecasts[name] = historical_f
        
        # 当前预测（用于最终融合）
        current_f = run_base_model_inference(name, model_inst, data_source, test_time, device)
        current_forecasts[name] = current_f
        
        del model_inst
        torch.cuda.empty_cache()
        print(f"   ✅ [{name}] Completed!")
    
    print(f"✅ All {len(BASE_MODELS)} models completed!")
    
    # 3. 获取历史GT（用于计算各模型MSE）
    historical_gt = get_ground_truth(data_source, historical_time, device)
    
    # 4. 计算各模型在历史数据上的RMSE
    individual_rmses = []
    for name in BASE_MODELS:
        rmse = np.sqrt(np.mean((historical_forecasts[name] - historical_gt)**2))
        individual_rmses.append(rmse)
    
    # 5. RL智能体生成权重
    state = {
        'weather_data': historical_weather,
        'model_mses': np.array(individual_rmses, dtype=np.float32)
    }
    weights = agent.select_action(state, add_noise=False)
    
    # 6. 使用权重融合当前预测
    ensemble_forecast = np.zeros_like(current_forecasts[BASE_MODELS[0]])
    for i, name in enumerate(BASE_MODELS):
        ensemble_forecast += weights[i] * current_forecasts[name]
    
    # 添加集成预测到字典
    current_forecasts["RL_Ensemble"] = ensemble_forecast
    
    # 7. 获取当前GT并计算最终RMSE
    current_gt = get_ground_truth(data_source, test_time, device)
    
    results = {}
    
    # 各模型的RMSE
    for name in BASE_MODELS:
        results[name] = np.sqrt(np.mean((current_forecasts[name] - current_gt)**2))
    
    # 集成的RMSE
    results['RL_Ensemble'] = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
    
    # 各变量的RMSE
    var_rmses = []
    for v_idx, var in enumerate(VARIABLES):
        var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, v_idx] - current_gt[:, :, v_idx])**2))
        results[f'var_{var}'] = var_rmse
        var_rmses.append(var_rmse)
    
    # 四个变量的总误差（平均RMSE）
    results['total_var_rmse'] = np.mean(var_rmses)
    
    return results, weights, current_forecasts, current_gt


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
    print(f"📊 Plot saved: {save_path}")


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
    print(f"📄 CSV saved: {csv_path}")


def train():
    """主训练函数（带测试验证，使用历史数据计算MSE）"""
    print(f"Starting training on device: {DEVICE}")

    # 创建环境和智能体（使用2022年1-3月的数据进行训练）
    env = WeatherEnv(
        start_date=datetime(2022, 1, 1),
        end_date=datetime(2023,1, 1)  # 1-5月，end_date是7月1日（不包含）
    )
    agent = DDPGAgent()

    # 配置
    models_dir = "./models"
    best_model_dir = "./best_model"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # 测试配置
    TEST_INTERVAL = 5  # 每5个episode测试一次
    TEST_TIMES = [
        datetime(2021, 3, 1),   # 使用训练集之外的时间进行测试（6月）
        datetime(2021, 6, 1),
        datetime(2021, 9, 1),
        datetime(2021, 12, 1),
    ]
    
    # 跟踪最佳模型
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
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.step(state, action, reward, next_state, terminated or truncated)
            state = next_state
            episode_reward += reward
            if terminated or truncated:
                break

        scores_window.append(episode_reward)
        scores.append(episode_reward)

        print(f"\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}\t"
              f"Ensemble MSE: {info.get('ensemble_mse', 0):.4f}", end="")

        if i_episode % UPDATE_INTERVAL == 0:
            for _ in range(UPDATE_EPOCHS):
                agent.update_model()
            print(f"\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}")

        # ===== 测试阶段（使用历史数据计算MSE）=====
        if i_episode % TEST_INTERVAL == 0:
            print(f"\n{'='*60}")
            print(f"🧪 Episode {i_episode}: Running evaluation with historical MSE...")
            print(f"{'='*60}")
            
            all_results = []
            total_rmse_sum = 0
            
            for test_time in TEST_TIMES:
                try:
                    results, weights, forecasts, gt = evaluate_with_historical_mse(agent, test_time, device)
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
                    
                    # 保存可视化结果
                    try:
                        save_evaluation_plot(forecasts, gt, i_episode, test_time)
                        save_evaluation_csv(forecasts, gt, i_episode, test_time)
                    except Exception as plot_e:
                        print(f"      ⚠️ Failed to save plot/csv: {plot_e}")
                    
                except Exception as e:
                    import traceback
                    print(f"⚠️ Evaluation failed for {test_time}: {e}")
                    traceback.print_exc()
                    continue
            
            # 计算平均总误差
            if len(all_results) > 0:
                avg_total_rmse = total_rmse_sum / len(all_results)
                print(f"\n📊 Average Total RMSE across {len(all_results)} test times: {avg_total_rmse:.6f}")
                
                # 检查是否是最佳模型
                if avg_total_rmse < best_total_rmse:
                    best_total_rmse = avg_total_rmse
                    best_episode = i_episode
                    
                    # 保存最佳模型
                    try:
                        agent.save(best_model_dir, "best")
                        print(f"   💾 Best model saved to {best_model_dir}/actor_best.pth")
                    except Exception as save_e:
                        print(f"   ⚠️ Failed to save best model: {save_e}")
                    
                    # 保存记录
                    try:
                        with open(best_record_file, 'w') as f:
                            f.write(f"best_rmse: {best_total_rmse}\n")
                            f.write(f"best_episode: {best_episode}\n")
                            f.write(f"timestamp: {datetime.now().isoformat()}\n")
                    except Exception as rec_e:
                        print(f"   ⚠️ Failed to save record: {rec_e}")
                    
                    print(f"🏆 New best model! Episode {i_episode}, RMSE {best_total_rmse:.6f}")
                else:
                    print(f"📈 Current best: Episode {best_episode}, RMSE {best_total_rmse:.6f}")
            
            print(f"{'='*60}\n")
        
        # 定期保存模型（可选，用于断点续训）
        if i_episode % 10 == 0:
            agent.save(models_dir, i_episode)

    env.close()
    print("\n" + "="*60)
    print("Training complete.")
    print(f"🏆 Best model: Episode {best_episode}, Total Var RMSE: {best_total_rmse:.6f}")
    print(f"   Saved at: {best_model_dir}")
    print("="*60)
    return scores
    
if __name__ == '__main__':
    train()
