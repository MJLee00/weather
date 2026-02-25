"""
统一对比脚本：best_model_cached vs best_model_single_var

功能：
1. 加载 Cached 模型（所有变量共用权重）
2. 加载 4 个 Single-Var 模型（每个变量独立训练）
3. 运行基础模型获取预测
4. 计算并比较 RMSE（按变量分别统计 + 整体统计）
5. 绘制四变量折线图和MSE对比图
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
import argparse

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.agent import DDPGAgent
from src.agent_single_var import DDPGAgentSingleVar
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
OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/eval_results_cached_vs_single"
CACHED_MODEL_DIR = "/data/work/wrm/project/weather-main/output_202602/best_model_cached"
SINGLE_VAR_MODEL_DIR = "/data/work/wrm/project/weather-main/output_202602/best_model_single_var"

# 历史MSE计算的前推时间配置
MSE_LEAD_HOURS = 48
MSE_PREDICT_TIME = MSE_LEAD_HOURS // FORECAST_LEAD_TIME_HOURS

LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]
TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(WEATHER_CACHE_DIR, exist_ok=True)
os.makedirs(PREDICTION_CACHE_DIR, exist_ok=True)

device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")


def fetch_weather_with_cache(data_source, time):
    """获取天气数据，优先使用缓存"""
    MAX_RETRY = 100
    
    if USE_WEATHER_CACHE:
        cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
        if cached_weather is not None:
            print(f"   ✅ 从缓存加载天气数据: {time}")
            weather_tensor = torch.from_numpy(cached_weather).to(device)
            return weather_tensor, cached_coords
    
    print(f"   ⬇️ 缓存未命中，从WB2下载天气数据: {time}")
    for k in range(MAX_RETRY):
        try:
            weather, coords = data.fetch_data(
                data_source,
                np.array([time], dtype="datetime64[ns]"),
                VARIABLES,
                device=device,
            )
            
            if USE_WEATHER_CACHE:
                save_weather_cache(time, VARIABLES, weather, coords)
            
            return weather, coords
        except Exception as e:
            print(f"   ⚠️ WB2 fetch failed (retry {k+1}/{MAX_RETRY}): {e}")
            _time.sleep(5)
    
    raise RuntimeError(f"WB2 fetch failed after max retries for time {time}")


def get_ground_truth(data_source, start_time, predict_time=None):
    """获取所有提前期的地面真值"""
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
    """获取单个时间步的缓存文件路径"""
    target_time = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (step_idx + 1))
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
    """运行单个基础模型的推理，优先使用缓存"""
    if predict_time is None:
        predict_time = PREDICT_TIME
    
    if USE_PREDICTION_CACHE:
        cached_steps = []
        missing_steps = []
        
        for step_idx in range(predict_time):
            step_data = _load_step_cache(name, start_time, step_idx)
            if step_data is not None:
                cached_steps.append((step_idx, step_data))
            else:
                missing_steps.append(step_idx)
        
        if len(missing_steps) == 0:
            print(f"      ✅ 从缓存加载预测: {name} @ {start_time} (全部 {predict_time} 步)")
            cached_steps.sort(key=lambda x: x[0])
            forecast = np.concatenate([s[1] for s in cached_steps], axis=1)
            return forecast
        
        if len(cached_steps) < predict_time:
            old_cached = load_cached_prediction(name, start_time)
            if old_cached is not None:
                old_cached_steps = old_cached.shape[1]
                if old_cached_steps >= predict_time:
                    print(f"      ✅ 从旧缓存加载预测: {name} @ {start_time}")
                    return old_cached[:, :predict_time, :, :, :]
    else:
        missing_steps = list(range(predict_time))
    
    max_needed_step = max(missing_steps) + 1
    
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
    
    if USE_PREDICTION_CACHE:
        for step_idx in missing_steps:
            if step_idx < forecast_full.shape[1]:
                step_data = forecast_full[:, step_idx:step_idx+1, :, :, :]
                _save_step_cache(name, start_time, step_idx, step_data)
    
    return forecast_full[:, :predict_time, :, :, :]


def compute_rmse_by_variable(forecast, gt, variables):
    """计算每个变量的RMSE"""
    rmse_dict = {}
    for v_idx, var in enumerate(variables):
        mse = np.mean((forecast[:, :, v_idx, :, :] - gt[:, :, v_idx, :, :])**2)
        rmse_dict[var] = np.sqrt(mse)
    return rmse_dict


def compute_rmse_by_variable_time(forecast, gt, variables, lead_hours):
    """计算每个变量在每个时间步的RMSE"""
    rmse_dict = {}
    for v_idx, var in enumerate(variables):
        rmse_list = []
        for t_idx in range(len(lead_hours)):
            mse = np.mean((forecast[0, t_idx, v_idx, :, :] - gt[0, t_idx, v_idx, :, :])**2)
            rmse_list.append(np.sqrt(mse))
        rmse_dict[var] = rmse_list
    return rmse_dict


def plot_four_variable_comparison(results, lead_hours, suffix=""):
    """绘制四变量折线图对比"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # 颜色配置
    base_colors = plt.cm.Set2(np.linspace(0, 1, len(BASE_MODELS)))
    
    for v_idx, var in enumerate(VARIABLES):
        ax = axes[v_idx]
        
        # 绘制基础模型
        for i, model_name in enumerate(BASE_MODELS):
            if model_name in results and var in results[model_name]['by_var_time']:
                rmses = results[model_name]['by_var_time'][var]
                ax.plot(lead_hours, rmses, label=model_name, marker='o', 
                       alpha=0.6, linestyle='--', color=base_colors[i])
        
        # 绘制 Cached_RL
        if 'Cached_RL' in results and var in results['Cached_RL']['by_var_time']:
            rmses = results['Cached_RL']['by_var_time'][var]
            ax.plot(lead_hours, rmses, label='Cached_RL', marker='d', 
                   linewidth=3, color='green', zorder=10)
        
        # 绘制 Single_Var_RL
        if 'Single_Var_RL' in results and var in results['Single_Var_RL']['by_var_time']:
            rmses = results['Single_Var_RL']['by_var_time'][var]
            ax.plot(lead_hours, rmses, label='Single_Var_RL', marker='s', 
                   linewidth=3, color='blue', zorder=10)
        
        ax.set_title(f"Variable: {var}", fontsize=14, fontweight='bold')
        ax.set_xlabel("Lead Time (Hours)", fontsize=12)
        ax.set_ylabel("RMSE", fontsize=12)
        ax.set_xticks(lead_hours)
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"four_variable_comparison{suffix}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 四变量折线图已保存: {save_path}")
    return save_path


def plot_mse_bar_comparison(results, suffix=""):
    """绘制MSE对比柱状图"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 左图：按变量分组的RMSE对比
    ax1 = axes[0]
    x = np.arange(len(VARIABLES))
    width = 0.35
    
    cached_rmses = [results.get('Cached_RL', {}).get('by_var', {}).get(var, 0) for var in VARIABLES]
    single_rmses = [results.get('Single_Var_RL', {}).get('by_var', {}).get(var, 0) for var in VARIABLES]
    
    bars1 = ax1.bar(x - width/2, cached_rmses, width, label='Cached_RL', color='green', alpha=0.8)
    bars2 = ax1.bar(x + width/2, single_rmses, width, label='Single_Var_RL', color='blue', alpha=0.8)
    
    ax1.set_xlabel('Variable', fontsize=12)
    ax1.set_ylabel('RMSE', fontsize=12)
    ax1.set_title('RMSE by Variable: Cached vs Single_Var', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(VARIABLES, fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, axis='y', linestyle=':', alpha=0.5)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    
    # 右图：整体RMSE对比（包含所有模型）
    ax2 = axes[1]
    model_names = []
    total_rmses = []
    colors = []
    
    for name in BASE_MODELS:
        if name in results:
            model_names.append(name)
            total_rmses.append(results[name]['total_rmse'])
            colors.append('gray')
    
    if 'Cached_RL' in results:
        model_names.append('Cached_RL')
        total_rmses.append(results['Cached_RL']['total_rmse'])
        colors.append('green')
    
    if 'Single_Var_RL' in results:
        model_names.append('Single_Var_RL')
        total_rmses.append(results['Single_Var_RL']['total_rmse'])
        colors.append('blue')
    
    bars = ax2.bar(model_names, total_rmses, color=colors, edgecolor='black', alpha=0.8)
    
    for bar, rmse in zip(bars, total_rmses):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{rmse:.4f}', ha='center', va='bottom', fontsize=9)
    
    ax2.set_ylabel('Total RMSE', fontsize=12)
    ax2.set_title('Overall RMSE Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticklabels(model_names, rotation=30, ha='right', fontsize=10)
    ax2.grid(True, axis='y', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"mse_bar_comparison{suffix}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 MSE对比图已保存: {save_path}")
    return save_path


def save_results_csv(results, suffix=""):
    """保存详细结果到CSV"""
    csv_path = os.path.join(OUTPUT_DIR, f"cached_vs_single_results{suffix}.csv")
    with open(csv_path, "w", newline="", encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # 整体RMSE
        writer.writerow(["=== Overall RMSE ==="])
        writer.writerow(["Model", "Total_RMSE"])
        for name in list(BASE_MODELS) + ['Cached_RL', 'Single_Var_RL']:
            if name in results:
                writer.writerow([name, f"{results[name]['total_rmse']:.6f}"])
        
        writer.writerow([])
        
        # 按变量RMSE
        writer.writerow(["=== RMSE by Variable ==="])
        header = ["Model"] + list(VARIABLES)
        writer.writerow(header)
        for name in list(BASE_MODELS) + ['Cached_RL', 'Single_Var_RL']:
            if name in results:
                row = [name] + [f"{results[name]['by_var'].get(v, 0):.6f}" for v in VARIABLES]
                writer.writerow(row)
        
        writer.writerow([])
        
        # Cached vs Single 直接对比
        writer.writerow(["=== Cached_RL vs Single_Var_RL Comparison ==="])
        writer.writerow(["Variable", "Cached_RL", "Single_Var_RL", "Difference", "Better"])
        for var in VARIABLES:
            cached_rmse = results.get('Cached_RL', {}).get('by_var', {}).get(var, 0)
            single_rmse = results.get('Single_Var_RL', {}).get('by_var', {}).get(var, 0)
            diff = cached_rmse - single_rmse
            better = "Single_Var" if diff > 0 else "Cached"
            writer.writerow([var, f"{cached_rmse:.6f}", f"{single_rmse:.6f}", f"{diff:.6f}", better])
        
        # 总计
        cached_total = results.get('Cached_RL', {}).get('total_rmse', 0)
        single_total = results.get('Single_Var_RL', {}).get('total_rmse', 0)
        diff_total = cached_total - single_total
        better_total = "Single_Var" if diff_total > 0 else "Cached"
        writer.writerow(["TOTAL", f"{cached_total:.6f}", f"{single_total:.6f}", f"{diff_total:.6f}", better_total])
    
    print(f"📄 详细结果已保存: {csv_path}")
    return csv_path


def main():
    parser = argparse.ArgumentParser(description="Compare Cached and Single-Var RL Models")
    parser.add_argument("--start_time", type=str, default="2022-01-08",
                       help="Start time for prediction (YYYY-MM-DD or YYYY-MM-DD-HH)")
    parser.add_argument("--cached_dir", type=str, default=CACHED_MODEL_DIR,
                       help="Directory for cached model")
    parser.add_argument("--single_var_dir", type=str, default=SINGLE_VAR_MODEL_DIR,
                       help="Directory for single-var models")
    
    args = parser.parse_args()
    
    # 解析起始时间
    try:
        if len(args.start_time) == 10:
            start_time = datetime.strptime(args.start_time, "%Y-%m-%d")
        else:
            start_time = datetime.strptime(args.start_time, "%Y-%m-%d-%H")
    except ValueError:
        print(f"❌ Invalid date format: {args.start_time}")
        return
    
    historical_time = start_time - timedelta(hours=MSE_LEAD_HOURS)
    
    print("=" * 70)
    print("Cached vs Single-Var RL Model Comparison")
    print("=" * 70)
    print(f"目标预测起始时间: {start_time}")
    print(f"历史参考时间: {historical_time}")
    print(f"预测时间跨度: {TOTAL_LEAD_HOURS} 小时 ({PREDICT_TIME} 个时间步)")
    print(f"变量: {VARIABLES}")
    print("=" * 70)
    
    data_source = data.WB2ERA5(cache=True)
    
    # ========== 1. 加载模型 ==========
    print("\n📦 加载模型...")
    
    # Cached Agent
    cached_agent = DDPGAgent()
    try:
        cached_agent.load_best(args.cached_dir)
        print(f"   ✅ Cached Agent 加载成功: {args.cached_dir}")
    except Exception as e:
        print(f"   ❌ Cached Agent 加载失败: {e}")
        cached_agent = None
    
    # Single-Var Agents
    single_var_agents = {}
    for var in VARIABLES:
        agent = DDPGAgentSingleVar(variable_name=var)
        try:
            var_model_dir = os.path.join(args.single_var_dir, var)
            agent.load_best(var_model_dir)
            single_var_agents[var] = agent
            print(f"   ✅ Single-Var Agent ({var}) 加载成功: {var_model_dir}")
        except Exception as e:
            print(f"   ❌ Single-Var Agent ({var}) 加载失败: {e}")
    
    # ========== 2. 获取历史天气数据 ==========
    print(f"\n📥 获取历史天气数据 ({historical_time})...")
    historical_weather, _ = fetch_weather_with_cache(data_source, historical_time)
    
    # ========== 3. 运行基础模型推理 ==========
    module = importlib.import_module("earth2studio.models.px")
    historical_forecasts = {}
    current_forecasts = {}
    
    # 每段读取的步数（缓存是4步一组，24小时）
    STEPS_PER_SEGMENT = 4
    HOURS_PER_SEGMENT = STEPS_PER_SEGMENT * FORECAST_LEAD_TIME_HOURS  # 24小时
    
    # 计算需要几段来覆盖 MSE_PREDICT_TIME
    num_segments = (MSE_PREDICT_TIME + STEPS_PER_SEGMENT - 1) // STEPS_PER_SEGMENT
    
    print(f"\n🚀 运行基础模型推理...")
    print(f"   历史数据分 {num_segments} 段读取，每段 {STEPS_PER_SEGMENT} 步 ({HOURS_PER_SEGMENT}h)")
    
    for name in BASE_MODELS:
        print(f"  - {name}...")
        model_class = getattr(module, name)
        pkg = model_class.load_default_package()
        model_inst = model_class.load_model(pkg).to(device)
        model_inst.eval()

        # 分段读取历史预测并合并
        historical_segments = []
        for seg_idx in range(num_segments):
            seg_start_time = historical_time + timedelta(hours=seg_idx * HOURS_PER_SEGMENT)
            seg_steps = min(STEPS_PER_SEGMENT, MSE_PREDICT_TIME - seg_idx * STEPS_PER_SEGMENT)
            print(f"      段{seg_idx+1}: {seg_start_time} -> {seg_steps}步")
            seg_f = run_base_model_inference(name, model_inst, data_source, seg_start_time, predict_time=seg_steps)
            historical_segments.append(seg_f)
        
        # 合并所有段
        historical_f = np.concatenate(historical_segments, axis=1)
        historical_forecasts[name] = historical_f[:, :MSE_PREDICT_TIME, :, :, :]
        
        current_f = run_base_model_inference(name, model_inst, data_source, start_time)
        current_forecasts[name] = current_f
        
        del model_inst
        torch.cuda.empty_cache()
    
    # ========== 4. 获取 Ground Truth ==========
    # 同样分段获取历史 GT
    print(f"\n📊 获取历史时间段的真实数据（分 {num_segments} 段）...")
    historical_gt_segments = []
    for seg_idx in range(num_segments):
        seg_start_time = historical_time + timedelta(hours=seg_idx * HOURS_PER_SEGMENT)
        seg_steps = min(STEPS_PER_SEGMENT, MSE_PREDICT_TIME - seg_idx * STEPS_PER_SEGMENT)
        seg_gt = get_ground_truth(data_source, seg_start_time, predict_time=seg_steps)
        historical_gt_segments.append(seg_gt)
    historical_gt = np.concatenate(historical_gt_segments, axis=1)[:, :MSE_PREDICT_TIME, :, :, :]
    
    print(f"\n📊 获取目标时间段的真实数据...")
    current_gt = get_ground_truth(data_source, start_time)
    
    # ========== 5. 计算各模型在历史数据上的MSE ==========
    print(f"\n📈 计算各模型在历史数据上的表现...")
    
    # 检查并对齐时间步数
    gt_steps = historical_gt.shape[1]
    for name in BASE_MODELS:
        forecast_steps = historical_forecasts[name].shape[1]
        if forecast_steps != gt_steps:
            print(f"   ⚠️ {name} 时间步数不匹配: forecast={forecast_steps}, gt={gt_steps}")
            # 取最小值进行截断
            min_steps = min(forecast_steps, gt_steps)
            historical_forecasts[name] = historical_forecasts[name][:, :min_steps, :, :, :]
    
    # 重新获取对齐后的时间步数
    min_steps = min(gt_steps, min(hf.shape[1] for hf in historical_forecasts.values()))
    if min_steps != gt_steps:
        print(f"   ⚠️ 统一截断 GT 到 {min_steps} 步 (原 {gt_steps} 步)")
        historical_gt = historical_gt[:, :min_steps, :, :, :]
    
    # 整体MSE（用于 Cached Agent）
    individual_mses = []
    for name in BASE_MODELS:
        mse = np.mean((historical_forecasts[name] - historical_gt)**2)
        individual_mses.append(np.sqrt(mse))
        print(f"   {name}: RMSE = {individual_mses[-1]:.6f}")
    
    # 按变量的MSE（用于 Single-Var Agent）
    individual_mses_by_var = {var: [] for var in VARIABLES}
    for name in BASE_MODELS:
        for v_idx, var in enumerate(VARIABLES):
            mse = np.mean((historical_forecasts[name][:, :, v_idx, :, :] - historical_gt[:, :, v_idx, :, :])**2)
            individual_mses_by_var[var].append(np.sqrt(mse))
    
    # ========== 6. RL权重计算和融合 ==========
    print(f"\n⚖️ 计算RL权重并融合预测...")
    
    results = {}
    
    # 6.1 Cached RL（整体权重）
    if cached_agent is not None:
        state = {
            'weather_data': historical_weather,
            'model_mses': np.array(individual_mses, dtype=np.float32)
        }
        cached_weights = cached_agent.select_action(state, add_noise=False)
        
        print(f"\n   Cached RL 权重:")
        print(f"      {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in cached_weights]))}")
        
        cached_ensemble = np.zeros_like(current_forecasts[BASE_MODELS[0]])
        for i, name in enumerate(BASE_MODELS):
            cached_ensemble += cached_weights[i] * current_forecasts[name]
        
        current_forecasts["Cached_RL"] = cached_ensemble
    
    # 6.2 Single-Var RL（每变量独立权重）
    if len(single_var_agents) == len(VARIABLES):
        single_ensemble = np.zeros_like(current_forecasts[BASE_MODELS[0]])
        
        print(f"\n   Single-Var RL 各变量权重:")
        for v_idx, var in enumerate(VARIABLES):
            # 处理不同维度的天气数据
            if historical_weather.dim() == 4:
                # [B, V, H, W] -> [B, 1, H, W]
                single_var_weather = historical_weather[:, v_idx:v_idx+1, :, :]
            elif historical_weather.dim() == 5:
                # [B, 1, V, H, W] -> [B, 1, 1, H, W]
                single_var_weather = historical_weather[:, :, v_idx:v_idx+1, :, :]
            else:
                raise ValueError(f"Unexpected weather data shape: {historical_weather.shape}")
            
            state = {
                'weather_data': single_var_weather,
                'model_mses': np.array(individual_mses_by_var[var], dtype=np.float32)
            }
            var_weights = single_var_agents[var].select_action(state, add_noise=False)
            print(f"      {var}: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in var_weights]))}")
            
            for i, name in enumerate(BASE_MODELS):
                single_ensemble[:, :, v_idx, :, :] += var_weights[i] * current_forecasts[name][:, :, v_idx, :, :]
        
        current_forecasts["Single_Var_RL"] = single_ensemble
    
    # ========== 7. 计算最终结果 ==========
    print(f"\n📈 计算最终评估结果...")
    
    for name, forecast in current_forecasts.items():
        total_rmse = np.sqrt(np.mean((forecast - current_gt)**2))
        by_var = compute_rmse_by_variable(forecast, current_gt, VARIABLES)
        by_var_time = compute_rmse_by_variable_time(forecast, current_gt, VARIABLES, LEAD_HOURS)
        
        results[name] = {
            'total_rmse': total_rmse,
            'by_var': by_var,
            'by_var_time': by_var_time
        }
        
        print(f"   {name}: Total RMSE = {total_rmse:.6f}")
        for var, rmse in by_var.items():
            print(f"      {var}: {rmse:.6f}")
    
    # ========== 8. 绘图和保存结果 ==========
    suffix = f"_{start_time.strftime('%Y%m%d%H')}"
    
    # 绘制四变量折线图
    plot_four_variable_comparison(results, LEAD_HOURS, suffix)
    
    # 绘制MSE对比图
    plot_mse_bar_comparison(results, suffix)
    
    # 保存CSV结果
    save_results_csv(results, suffix)
    
    # ========== 9. 打印总结 ==========
    print("\n" + "=" * 70)
    print("📋 对比总结")
    print("=" * 70)
    
    cached_total = results.get('Cached_RL', {}).get('total_rmse', float('inf'))
    single_total = results.get('Single_Var_RL', {}).get('total_rmse', float('inf'))
    
    print(f"\n整体 RMSE:")
    print(f"   Cached_RL:     {cached_total:.6f}")
    print(f"   Single_Var_RL: {single_total:.6f}")
    print(f"   差值:          {cached_total - single_total:.6f}")
    
    if cached_total < single_total:
        print(f"   🏆 Cached_RL 整体更优，领先 {((single_total - cached_total) / single_total * 100):.2f}%")
    else:
        print(f"   🏆 Single_Var_RL 整体更优，领先 {((cached_total - single_total) / cached_total * 100):.2f}%")
    
    print(f"\n各变量对比:")
    for var in VARIABLES:
        cached_var = results.get('Cached_RL', {}).get('by_var', {}).get(var, float('inf'))
        single_var = results.get('Single_Var_RL', {}).get('by_var', {}).get(var, float('inf'))
        winner = "Cached" if cached_var < single_var else "Single"
        diff_pct = abs(cached_var - single_var) / max(cached_var, single_var) * 100
        print(f"   {var}: Cached={cached_var:.4f}, Single={single_var:.4f}, 更优={winner} ({diff_pct:.2f}%)")
    
    print("\n" + "=" * 70)
    print("完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()


