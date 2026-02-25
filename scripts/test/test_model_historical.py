"""
改进的测试脚本：使用历史数据计算MSE来获取RL权重，不依赖未来ground truth

核心思路：
1. 要预测 start_time 后的天气数据
2. 先将时间往前推一个 leadtime 周期（total_lead_hours = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME）
3. 用历史时间点的数据跑基础模型得到历史预测
4. 历史预测的目标时间正好是当前可获取的真实数据，可以计算各模型的MSE
5. RL根据这个MSE得到权重
6. 用这些权重融合 start_time 的预测
7. 和 start_time 后的真实数据做最终评估MSE

例如：
- 目标：预测 2022-01-03 00:00 后 24 小时的数据
- 历史输入时间：2022-01-02 00:00（往前推24小时）
- 历史预测目标：2022-01-02 06:00, 12:00, 18:00, 24:00（=01-03 00:00）
- 这些历史预测目标时间的真实数据在 01-03 00:00 时刻已经可获取
- 计算历史预测与历史真实数据的MSE → 得到各模型表现
- RL根据这个MSE得到权重
- 用权重融合 start_time=2022-01-03 00:00 的预测
"""
import os
# Add project root to path
import sys
# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import importlib
import time as _time

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.agent import DDPGAgent
from src.config import (
    BASE_MODELS, VARIABLES, FORECAST_LEAD_TIME_HOURS, 
    PREDICT_TIME, DEVICE, NUM_BASE_MODELS,
    USE_WEATHER_CACHE, USE_PREDICTION_CACHE,
    WEATHER_CACHE_DIR, PREDICTION_CACHE_DIR
)
from src.environment import (
    load_cached_weather, save_weather_cache,
    load_cached_prediction, save_prediction_cache
)

# 配置
OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/eval_results"
MODEL_LOAD_DIR = "/data/work/wrm/project/weather-main/output_202602/best_model_cached"  # 与 test_compare_single_multi.py 对齐
ROUND_TO_LOAD = 'best'
LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME  # 总预测时间跨度

# 历史MSE计算的前推时间配置（可以和TOTAL_LEAD_HOURS不同）
MSE_LEAD_HOURS = 48
MSE_PREDICT_TIME = MSE_LEAD_HOURS // FORECAST_LEAD_TIME_HOURS  # 历史MSE计算的时间步数
# 确保所有必要的目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(WEATHER_CACHE_DIR, exist_ok=True)
os.makedirs(PREDICTION_CACHE_DIR, exist_ok=True)

device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

print(f"📁 缓存配置:")
print(f"   天气数据缓存: {WEATHER_CACHE_DIR} (启用: {USE_WEATHER_CACHE})")
print(f"   预测结果缓存: {PREDICTION_CACHE_DIR} (启用: {USE_PREDICTION_CACHE})")


def fetch_weather_with_cache(data_source, time):
    """获取天气数据，优先使用缓存，没有则下载并保存"""
    MAX_RETRY = 100
    
    # 尝试从缓存加载
    if USE_WEATHER_CACHE:
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        if cached_weather is not None:
            print(f"   ✅ 从缓存加载天气数据: {time}")
            weather_tensor = torch.from_numpy(cached_weather).to(device)
            return weather_tensor, cached_coords
    
    # 缓存未命中，从远程获取
    print(f"   ⬇️ 缓存未命中，从WB2下载天气数据: {time}")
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
                print(f"   💾 已保存到缓存: {WEATHER_CACHE_DIR}")
            
            return weather, coords
        except Exception as e:
            print(f"   ⚠️ WB2 fetch failed (retry {k+1}/{MAX_RETRY}): {e}")
            _time.sleep(5)
    
    raise RuntimeError(f"WB2 fetch failed after max retries for time {time}")


def get_ground_truth(data_source, start_time, predict_time=None):
    """获取所有提前期的地面真值 [B, T, V, H, W]，使用缓存
    
    Args:
        data_source: 数据源
        start_time: 起始时间（获取从这个时间之后的真值）
        predict_time: 预测时间步数，默认使用 PREDICT_TIME
    """
    if predict_time is None:
        predict_time = PREDICT_TIME
    
    gt_list = []
    for i in range(predict_time):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = fetch_weather_with_cache(data_source, t)
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]


def _get_step_cache_path(model_name, start_time, step_idx):
    """获取单个时间步的缓存文件路径
    
    Args:
        model_name: 模型名称
        start_time: 输入起始时间
        step_idx: 时间步索引 (0-based, 对应 +6h, +12h, ...)
    
    Returns:
        缓存文件路径
    """
    # 计算预测目标时间
    target_time = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (step_idx + 1))
    # 文件命名: {model}/{input_time}_to_{target_time}.npy
    input_str = start_time.strftime("%Y%m%d_%H%M%S")
    target_str = target_time.strftime("%Y%m%d_%H%M%S")
    model_cache_dir = os.path.join(PREDICTION_CACHE_DIR, model_name)
    os.makedirs(model_cache_dir, exist_ok=True)
    return os.path.join(model_cache_dir, f"{input_str}_to_{target_str}.npy")


def _load_step_cache(model_name, start_time, step_idx):
    """加载单个时间步的缓存"""
    cache_path = _get_step_cache_path(model_name, start_time, step_idx)
    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception as e:
            print(f"      ⚠️ 加载缓存失败 {cache_path}: {e}")
    return None


def _save_step_cache(model_name, start_time, step_idx, data):
    """保存单个时间步的缓存"""
    cache_path = _get_step_cache_path(model_name, start_time, step_idx)
    try:
        np.save(cache_path, data)
        return True
    except Exception as e:
        print(f"      ⚠️ 保存缓存失败 {cache_path}: {e}")
        return False


def run_base_model_inference(name, model, data_source, start_time, predict_time=None):
    """运行单个基础模型的推理，优先使用缓存，没有则推理并保存
    
    缓存策略：
    1. 优先尝试新格式（每个时间步单独保存）
    2. 回退到旧格式（所有时间步保存在一个文件）
    3. 新生成的缓存使用新格式保存
    
    Args:
        name: 模型名称
        model: 模型实例
        data_source: 数据源
        start_time: 起始时间
        predict_time: 预测时间步数，默认使用 PREDICT_TIME
    """
    if predict_time is None:
        predict_time = PREDICT_TIME
    
    # 尝试从按时间步缓存加载（新格式）
    if USE_PREDICTION_CACHE:
        cached_steps = []
        missing_steps = []
        
        for step_idx in range(predict_time):
            step_data = _load_step_cache(name, start_time, step_idx)
            if step_data is not None:
                cached_steps.append((step_idx, step_data))
            else:
                missing_steps.append(step_idx)
        
        # 如果所有步骤都有缓存（新格式），直接拼接返回
        if len(missing_steps) == 0:
            print(f"      ✅ 从缓存加载预测: {name} @ {start_time} (全部 {predict_time} 步, 新格式)")
            # 按步骤索引排序并拼接
            cached_steps.sort(key=lambda x: x[0])
            forecast = np.concatenate([s[1] for s in cached_steps], axis=1)
            return forecast
        
        # 新格式未全部命中，尝试旧格式缓存
        if len(cached_steps) < predict_time:
            old_cached = load_cached_prediction(name, start_time)
            if old_cached is not None:
                old_cached_steps = old_cached.shape[1]
                if old_cached_steps >= predict_time:
                    # 旧缓存足够，截取需要的步数
                    print(f"      ✅ 从缓存加载预测: {name} @ {start_time} (截取 {predict_time}/{old_cached_steps} 步, 旧格式)")
                    return old_cached[:, :predict_time, :, :, :]
                elif old_cached_steps > len(cached_steps):
                    # 旧缓存不够但比新格式命中的多，用旧缓存补充
                    print(f"      ⚠️ 旧格式缓存部分可用: {name} @ {start_time} (有 {old_cached_steps} 步，需要 {predict_time} 步)")
                    # 用旧缓存的数据填充 cached_steps
                    for step_idx in range(old_cached_steps):
                        if step_idx not in [s[0] for s in cached_steps]:
                            cached_steps.append((step_idx, old_cached[:, step_idx:step_idx+1, :, :, :]))
                    # 重新计算缺失的步骤
                    missing_steps = [i for i in range(predict_time) if i not in [s[0] for s in cached_steps]]
        
        # 部分缓存命中的情况
        if len(cached_steps) > 0 and len(missing_steps) > 0:
            print(f"      ⚠️ 部分缓存命中: {name} @ {start_time} (已有 {len(cached_steps)}/{predict_time} 步，缺失步: {missing_steps})")
    else:
        missing_steps = list(range(predict_time))
    
    # 需要运行推理获取缺失的步骤
    # 由于模型是自回归的，必须从头运行到最大需要的步数
    max_needed_step = max(missing_steps) + 1  # 需要推理到的步数
    
    print(f"      🔄 运行模型推理: {name} @ {start_time} (steps={max_needed_step})")
    io = ZarrBackend()
    _io = run.deterministic(
        [start_time],
        max_needed_step,
        model,
        data_source,
        io,
        device=device,
    )
    arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
    forecast_full = np.stack(arrays, axis=2)
    
    if name != 'Aurora':
        forecast_full = forecast_full[:, :, :, :-1, :]
    
    # 保存每个缺失步骤的缓存（单独保存）
    if USE_PREDICTION_CACHE:
        for step_idx in missing_steps:
            if step_idx < forecast_full.shape[1]:
                step_data = forecast_full[:, step_idx:step_idx+1, :, :, :]
                if _save_step_cache(name, start_time, step_idx, step_data):
                    target_time = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (step_idx + 1))
                    print(f"      💾 已保存步骤 {step_idx+1} 缓存: {name} → {target_time.strftime('%Y-%m-%d %H:%M')}")
    
    # 返回需要的步数
    return forecast_full[:, :predict_time, :, :, :]


def plot_combined_results(all_forecasts, gt, suffix=""):
    """将所有模型绘制在同一张图的子图中进行对比"""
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
    save_path = os.path.join(OUTPUT_DIR, f"combined_evaluation_plot{suffix}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 Comparison plot saved to {save_path}")


def save_combined_csv(all_forecasts, gt, suffix=""):
    """将所有模型的结果保存到同一个 CSV 文件"""
    csv_path = os.path.join(OUTPUT_DIR, f"detailed_metrics_comparison{suffix}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model_Name", "Lead_Hour", "Variable", "RMSE"])
        
        for name, forecast in all_forecasts.items():
            for t_idx, lead in enumerate(LEAD_HOURS):
                for v_idx, var in enumerate(VARIABLES):
                    rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                    writer.writerow([name, lead, var, f"{rmse:.6f}"])
    print(f"📄 CSV report saved to {csv_path}")


def main():
    """
    主函数：使用历史数据计算MSE来获取RL权重
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Test RL Agent without using future ground truth")
    parser.add_argument("--start_time", type=str, default="2022-01-08",
                       help="Start time for prediction (YYYY-MM-DD or YYYY-MM-DD-HH)")
    parser.add_argument("--evaluate", action="store_true", default=True,
                       help="Whether to compute evaluation metrics with ground truth")
    parser.add_argument("--model_dir", type=str, default=MODEL_LOAD_DIR,
                       help="Directory to load RL agent models from")
    parser.add_argument("--round", type=str, default=ROUND_TO_LOAD,
                       help="Round number of the model to load")

    
    args = parser.parse_args()
    
    # 解析起始时间
    try:
        if len(args.start_time) == 10:  # YYYY-MM-DD format
            start_time = datetime.strptime(args.start_time, "%Y-%m-%d")
        else:  # YYYY-MM-DD-HH format
            start_time = datetime.strptime(args.start_time, "%Y-%m-%d-%H")
    except ValueError:
        print(f"❌ Invalid date format: {args.start_time}")
        return
    
    # 计算历史时间点（往前推一个完整的预测周期）
    historical_time = start_time - timedelta(hours=MSE_LEAD_HOURS)
    
    print("=" * 70)
    print("RL Agent Weather Forecasting Test (Using Historical Data for Weights)")
    print("=" * 70)
    print(f"目标预测起始时间: {start_time}")
    print(f"历史参考时间（用于计算权重）: {historical_time}")
    print(f"预测时间跨度: {TOTAL_LEAD_HOURS} 小时 ({PREDICT_TIME} 个时间步, 每步 {FORECAST_LEAD_TIME_HOURS} 小时)")
    print(f"历史MSE计算时间跨度: {MSE_LEAD_HOURS} 小时 ({MSE_PREDICT_TIME} 个时间步)")
    print("=" * 70)
    
    data_source = data.WB2ERA5(cache=True)
    
    # 1. 加载 RL 智能体
    agent = DDPGAgent()
    try:
        if args.round == 'best':
            agent.load_best(args.model_dir)
        else:
            agent.load(args.model_dir, ROUND=args.round)
        print(f"✅ Loaded RL Agent from {args.model_dir} (Round {args.round})")
    except Exception as e:
        print(f"❌ Failed to load RL Agent: {e}")
        return
    
    # 2. 获取历史时间点的天气数据（作为RL的输入状态，使用缓存）
    print(f"\n📥 获取历史天气数据 ({historical_time})...")
    historical_weather, _ = fetch_weather_with_cache(data_source, historical_time)
    
    # 3. 运行基础模型在历史时间点的推理
    module = importlib.import_module("earth2studio.models.px")
    historical_forecasts = {}
    current_forecasts = {}
    
    print(f"\n🚀 运行基础模型推理...")
    for name in BASE_MODELS:
        print(f"  - {name}...")
        model_class = getattr(module, name)
        pkg = model_class.load_default_package()
        model_inst = model_class.load_model(pkg).to(device)
        model_inst.eval()

        # 历史时间点的预测（用于计算权重），使用 MSE_PREDICT_TIME 时间步
        historical_f = run_base_model_inference(name, model_inst, data_source, historical_time, predict_time=MSE_PREDICT_TIME)
        historical_forecasts[name] = historical_f
        
        # 当前时间点的预测（用于最终融合），使用默认 PREDICT_TIME 时间步
        current_f = run_base_model_inference(name, model_inst, data_source, start_time)
        current_forecasts[name] = current_f
        
        del model_inst
        torch.cuda.empty_cache()
    
    # 4. 获取历史预测对应的ground truth（这些数据在 start_time 时刻已经是过去的数据）
    # 历史预测从 historical_time 开始，预测目标是 historical_time + 6h, +12h, ..., +MSE_LEAD_HOURS
    # 所以真值要从 historical_time 开始获取 MSE_PREDICT_TIME 个时间步
    print(f"\n📊 获取历史时间段的真实数据（用于计算各模型MSE）...")
    print(f"   时间范围: {historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS)} ~ {historical_time + timedelta(hours=MSE_LEAD_HOURS)}")
    historical_gt = get_ground_truth(data_source, historical_time, predict_time=MSE_PREDICT_TIME)
    
    # 5. 计算各基础模型在历史数据上的MSE
    individual_mses = []
    print(f"\n📈 各模型在历史数据上的表现:")
    for name in BASE_MODELS:

        mse = np.mean((historical_forecasts[name] - historical_gt)**2)
        rmse = np.sqrt(mse)
        individual_mses.append(rmse)
        print(f"   {name}: RMSE = {rmse:.6f}")
    
    # 6. RL 智能体生成权重
    state = {
        'weather_data': historical_weather,  # 使用历史天气数据
        'model_mses': np.array(individual_mses, dtype=np.float32)  # 使用历史MSE
    }
    
    weights = agent.select_action(state, add_noise=False)
    print(f"\n⚖️ RL Agent 分配的权重: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in weights]))}")
    
    # 7. 使用权重融合当前时间点的预测
    ensemble_forecast = np.zeros_like(current_forecasts[BASE_MODELS[0]])
    for i, name in enumerate(BASE_MODELS):
        ensemble_forecast += weights[i] * current_forecasts[name]
    
    current_forecasts["RL_Ensemble"] = ensemble_forecast
    
    print(f"\n✅ 预测完成！预测结果形状: {ensemble_forecast.shape}")
    
    # 8. 如果需要评估，获取当前预测对应的真实数据
    if args.evaluate:
        print(f"\n📊 评估预测性能...")
        print(f"   评估时间范围: {start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS)} ~ {start_time + timedelta(hours=TOTAL_LEAD_HOURS)}")
        
        current_gt = get_ground_truth(data_source, start_time)
        
        print(f"\n📈 各模型在目标时间上的表现:")
        for name, forecast in current_forecasts.items():
            rmse = np.sqrt(np.mean((forecast - current_gt)**2))
            print(f"   {name}: RMSE = {rmse:.6f}")
        
        # 保存评估结果
        suffix = f"_historical_{start_time.strftime('%Y%m%d%H')}"
        plot_combined_results(current_forecasts, current_gt, suffix=suffix)
        save_combined_csv(current_forecasts, current_gt, suffix=suffix)
    
    print("\n" + "=" * 70)
    print("完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()

