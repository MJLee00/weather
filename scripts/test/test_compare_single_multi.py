"""
比较 single_var 和 multi_var 模型的测试脚本

功能：
1. 加载 multi_var 模型（所有变量一起训练）
2. 加载 4 个 single_var 模型（每个变量单独训练）
3. 运行基础模型获取预测
4. 计算并比较 MSE（按变量分别统计 + 整体统计）
5. 绘制比较图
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

from src.agent import DDPGAgent  # 标准版 Agent（所有变量共用权重）
from src.agent_multi_var import DDPGAgentMultiVar  # 多变量版 Agent
from src.agent_single_var import DDPGAgentSingleVar  # 单变量版 Agent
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
OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/eval_results_compare"
CACHED_MODEL_DIR = "/data/work/wrm/project/weather-main/output_202602/best_model_cached"  # 标准版（所有变量共用权重）
MULTI_VAR_MODEL_DIR = "/data/work/wrm/project/weather-main/output_202602/best_model_multi_var"  # 多变量版（每变量不同权重）
SINGLE_VAR_MODEL_DIR = "/data/work/wrm/project/weather-main/output_202602/best_model_single_var"  # 单变量版（每变量独立模型）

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
    """获取单个时间步的缓存文件路径（新格式）
    
    Args:
        model_name: 模型名称
        start_time: 输入起始时间
        step_idx: 时间步索引 (0-based, 对应 +6h, +12h, ...)
    
    Returns:
        缓存文件路径
    """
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
    """运行单个基础模型的推理，优先使用缓存，没有则推理并保存
    
    缓存策略：
    1. 优先尝试新格式（每个时间步单独保存）
    2. 回退到旧格式（所有时间步保存在一个文件）
    3. 新生成的缓存使用新格式保存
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
                    for step_idx in range(old_cached_steps):
                        if step_idx not in [s[0] for s in cached_steps]:
                            cached_steps.append((step_idx, old_cached[:, step_idx:step_idx+1, :, :, :]))
                    missing_steps = [i for i in range(predict_time) if i not in [s[0] for s in cached_steps]]
        
        # 部分缓存命中的情况
        if len(cached_steps) > 0 and len(missing_steps) > 0:
            print(f"      ⚠️ 部分缓存命中: {name} @ {start_time} (已有 {len(cached_steps)}/{predict_time} 步，缺失步: {missing_steps})")
    else:
        missing_steps = list(range(predict_time))
    
    # 需要运行推理获取缺失的步骤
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
    
    # 保存每个缺失步骤的缓存（新格式）
    if USE_PREDICTION_CACHE:
        for step_idx in missing_steps:
            if step_idx < forecast_full.shape[1]:
                step_data = forecast_full[:, step_idx:step_idx+1, :, :, :]
                if _save_step_cache(name, start_time, step_idx, step_data):
                    target_time = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (step_idx + 1))
                    print(f"      💾 已保存步骤 {step_idx+1} 缓存: {name} → {target_time.strftime('%Y-%m-%d %H:%M')}")
    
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


def plot_comparison(results, suffix=""):
    """绘制比较图：所有模型在每个变量上的表现"""
    num_vars = len(VARIABLES)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    colors = {
        'Cached_RL': 'green',
        'Multi_Var_RL': 'red',
        'Single_Var_RL_Combined': 'blue',
    }
    for model_name in BASE_MODELS:
        colors[model_name] = None  # 使用默认颜色
    
    for v_idx, var in enumerate(VARIABLES):
        ax = axes[v_idx]
        
        # 绘制基础模型
        for model_name in BASE_MODELS:
            if model_name in results and var in results[model_name]['by_var_time']:
                rmses = results[model_name]['by_var_time'][var]
                ax.plot(LEAD_HOURS, rmses, label=model_name, marker='o', alpha=0.5, linestyle='--')
        
        # 绘制 Cached_RL (与 test_model_historical.py 结果对齐)
        if 'Cached_RL' in results and var in results['Cached_RL']['by_var_time']:
            rmses = results['Cached_RL']['by_var_time'][var]
            ax.plot(LEAD_HOURS, rmses, label='Cached_RL', marker='d', linewidth=3, 
                   color='green', zorder=10)
        
        # 绘制 Multi_Var_RL
        if 'Multi_Var_RL' in results and var in results['Multi_Var_RL']['by_var_time']:
            rmses = results['Multi_Var_RL']['by_var_time'][var]
            ax.plot(LEAD_HOURS, rmses, label='Multi_Var_RL', marker='s', linewidth=3, 
                   color='red', zorder=10)
        
        # 绘制 Single_Var_RL_Combined
        if 'Single_Var_RL_Combined' in results and var in results['Single_Var_RL_Combined']['by_var_time']:
            rmses = results['Single_Var_RL_Combined']['by_var_time'][var]
            ax.plot(LEAD_HOURS, rmses, label='Single_Var_RL', marker='^', linewidth=3, 
                   color='blue', zorder=10)
        
        ax.set_title(f"Variable: {var}", fontsize=14)
        ax.set_xlabel("Lead Time (Hours)")
        ax.set_ylabel("RMSE")
        ax.set_xticks(LEAD_HOURS)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"comparison_by_variable{suffix}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 变量对比图已保存: {save_path}")


def plot_overall_comparison(results, suffix=""):
    """绘制整体RMSE对比图"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    model_names = []
    total_rmses = []
    colors_list = []
    
    for name in list(BASE_MODELS) + ['Multi_Var_RL', 'Single_Var_RL_Combined']:
        if name in results:
            model_names.append(name)
            total_rmses.append(results[name]['total_rmse'])
            if name == 'Multi_Var_RL':
                colors_list.append('red')
            elif name == 'Single_Var_RL_Combined':
                colors_list.append('blue')
            else:
                colors_list.append('gray')
    
    bars = ax.bar(model_names, total_rmses, color=colors_list, edgecolor='black')
    
    # 添加数值标签
    for bar, rmse in zip(bars, total_rmses):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{rmse:.4f}', ha='center', va='bottom', fontsize=10)
    
    ax.set_ylabel("Total RMSE")
    ax.set_title("Overall RMSE Comparison (All Variables Combined)")
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"comparison_overall{suffix}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 整体对比图已保存: {save_path}")


def plot_variable_breakdown(results, suffix=""):
    """绘制每个变量的RMSE分解对比"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(VARIABLES))
    width = 0.15
    
    model_list = list(BASE_MODELS) + ['Multi_Var_RL', 'Single_Var_RL_Combined']
    
    for i, name in enumerate(model_list):
        if name in results:
            rmses = [results[name]['by_var'].get(var, 0) for var in VARIABLES]
            offset = (i - len(model_list)/2) * width
            
            if name == 'Multi_Var_RL':
                color = 'red'
            elif name == 'Single_Var_RL_Combined':
                color = 'blue'
            else:
                color = None
            
            bars = ax.bar(x + offset, rmses, width, label=name, color=color)
    
    ax.set_ylabel("RMSE")
    ax.set_title("RMSE Breakdown by Variable")
    ax.set_xticks(x)
    ax.set_xticklabels(VARIABLES)
    ax.legend(loc='upper right')
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"comparison_by_var_breakdown{suffix}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 变量分解对比图已保存: {save_path}")


def save_results_csv(results, suffix=""):
    """保存详细结果到CSV"""
    csv_path = os.path.join(OUTPUT_DIR, f"comparison_results{suffix}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        
        # 整体RMSE
        writer.writerow(["=== Overall RMSE ==="])
        writer.writerow(["Model", "Total_RMSE"])
        for name in list(BASE_MODELS) + ['Multi_Var_RL', 'Single_Var_RL_Combined']:
            if name in results:
                writer.writerow([name, f"{results[name]['total_rmse']:.6f}"])
        
        writer.writerow([])
        
        # 按变量RMSE
        writer.writerow(["=== RMSE by Variable ==="])
        header = ["Model"] + VARIABLES
        writer.writerow(header)
        for name in list(BASE_MODELS) + ['Multi_Var_RL', 'Single_Var_RL_Combined']:
            if name in results:
                row = [name] + [f"{results[name]['by_var'].get(v, 0):.6f}" for v in VARIABLES]
                writer.writerow(row)
        
        writer.writerow([])
        
        # 按变量和时间的详细RMSE
        writer.writerow(["=== Detailed RMSE (by Variable and Lead Time) ==="])
        for name in list(BASE_MODELS) + ['Multi_Var_RL', 'Single_Var_RL_Combined']:
            if name in results:
                writer.writerow([f"--- {name} ---"])
                writer.writerow(["Variable", "Lead_Hours"] + [str(h) for h in LEAD_HOURS])
                for var in VARIABLES:
                    if var in results[name]['by_var_time']:
                        rmses = results[name]['by_var_time'][var]
                        writer.writerow([var, "RMSE"] + [f"{r:.6f}" for r in rmses])
                writer.writerow([])
    
    print(f"📄 详细结果已保存: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare Single-Var and Multi-Var RL Models")
    parser.add_argument("--start_time", type=str, default="2022-01-08",
                       help="Start time for prediction (YYYY-MM-DD or YYYY-MM-DD-HH)")
    parser.add_argument("--cached_dir", type=str, default=CACHED_MODEL_DIR,
                       help="Directory for cached/standard model")
    parser.add_argument("--multi_var_dir", type=str, default=MULTI_VAR_MODEL_DIR,
                       help="Directory for multi-var model")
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
    print("Single-Var vs Multi-Var RL Model Comparison")
    print("=" * 70)
    print(f"目标预测起始时间: {start_time}")
    print(f"历史参考时间: {historical_time}")
    print(f"预测时间跨度: {TOTAL_LEAD_HOURS} 小时 ({PREDICT_TIME} 个时间步)")
    print(f"变量: {VARIABLES}")
    print("=" * 70)
    
    data_source = data.WB2ERA5(cache=True)
    
    # ========== 1. 加载模型 ==========
    print("\n📦 加载模型...")
    
    # Cached/Standard Agent (输出4个权重: 所有变量共用)
    cached_agent = DDPGAgent()
    try:
        cached_agent.load_best(args.cached_dir)
        print(f"   ✅ Cached/Standard Agent 加载成功: {args.cached_dir}")
    except Exception as e:
        print(f"   ❌ Cached/Standard Agent 加载失败: {e}")
        cached_agent = None
    
    # Multi-Var Agent (输出16个权重: 4变量 × 4模型)
    multi_var_agent = DDPGAgentMultiVar()
    try:
        multi_var_agent.load_best(args.multi_var_dir)
        print(f"   ✅ Multi-Var Agent 加载成功: {args.multi_var_dir}")
    except Exception as e:
        print(f"   ❌ Multi-Var Agent 加载失败: {e}")
        multi_var_agent = None
    
    # Single-Var Agents (每个变量一个)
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
    
    print(f"\n🚀 运行基础模型推理...")
    for name in BASE_MODELS:
        print(f"  - {name}...")
        model_class = getattr(module, name)
        pkg = model_class.load_default_package()
        model_inst = model_class.load_model(pkg).to(device)
        model_inst.eval()

        historical_f = run_base_model_inference(name, model_inst, data_source, historical_time, predict_time=MSE_PREDICT_TIME)
        historical_forecasts[name] = historical_f
        
        current_f = run_base_model_inference(name, model_inst, data_source, start_time)
        current_forecasts[name] = current_f
        
        del model_inst
        torch.cuda.empty_cache()
    
    # ========== 4. 获取 Ground Truth ==========
    print(f"\n📊 获取历史时间段的真实数据...")
    historical_gt = get_ground_truth(data_source, historical_time, predict_time=MSE_PREDICT_TIME)
    
    print(f"\n📊 获取目标时间段的真实数据...")
    current_gt = get_ground_truth(data_source, start_time)
    
    # ========== 5. 计算各模型在历史数据上的MSE (用于RL权重) ==========
    print(f"\n📈 计算各模型在历史数据上的表现...")
    
    # 整体MSE
    individual_mses = []
    for name in BASE_MODELS:
        mse = np.mean((historical_forecasts[name] - historical_gt)**2)
        individual_mses.append(np.sqrt(mse))
        print(f"   {name}: RMSE = {individual_mses[-1]:.6f}")
    
    # 按变量的MSE
    individual_mses_by_var = {var: [] for var in VARIABLES}
    for name in BASE_MODELS:
        for v_idx, var in enumerate(VARIABLES):
            mse = np.mean((historical_forecasts[name][:, :, v_idx, :, :] - historical_gt[:, :, v_idx, :, :])**2)
            individual_mses_by_var[var].append(np.sqrt(mse))
    
    # ========== 6. RL权重计算和融合 ==========
    print(f"\n⚖️ 计算RL权重并融合预测...")
    
    results = {}
    
    # 6.0 Cached/Standard RL (输出4个权重: 所有变量共用，与 test_model_historical.py 一致)
    if cached_agent is not None:
        # 标准版使用整体MSE（和 test_model_historical.py 相同）
        state = {
            'weather_data': historical_weather,
            'model_mses': np.array(individual_mses, dtype=np.float32)  # 使用整体RMSE
        }
        cached_weights = cached_agent.select_action(state, add_noise=False)
        
        print(f"   Cached/Standard 权重:")
        print(f"      {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in cached_weights]))}")
        
        # 融合预测 (所有变量用相同的权重)
        cached_ensemble = np.zeros_like(current_forecasts[BASE_MODELS[0]])
        for i, name in enumerate(BASE_MODELS):
            cached_ensemble += cached_weights[i] * current_forecasts[name]
        
        current_forecasts["Cached_RL"] = cached_ensemble
    
    # 6.1 Multi-Var RL (输出16个权重: 4变量 × 4模型)
    if multi_var_agent is not None:
        # Multi-Var 需要所有变量的MSE (形状: num_vars * num_models = 16)
        all_mses = []
        for var in VARIABLES:
            all_mses.extend(individual_mses_by_var[var])
        
        state = {
            'weather_data': historical_weather,
            'model_mses': np.array(all_mses, dtype=np.float32)
        }
        multi_weights_flat = multi_var_agent.select_action(state, add_noise=False)
        multi_weights_by_var = multi_weights_flat.reshape(len(VARIABLES), NUM_BASE_MODELS)
        
        print(f"   Multi-Var 各变量权重:")
        for v_idx, var in enumerate(VARIABLES):
            print(f"      {var}: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in multi_weights_by_var[v_idx]]))}")
        
        # 融合预测 (每个变量用各自的权重)
        multi_ensemble = np.zeros_like(current_forecasts[BASE_MODELS[0]])
        for v_idx, var in enumerate(VARIABLES):
            for i, name in enumerate(BASE_MODELS):
                multi_ensemble[:, :, v_idx, :, :] += multi_weights_by_var[v_idx, i] * current_forecasts[name][:, :, v_idx, :, :]
        
        current_forecasts["Multi_Var_RL"] = multi_ensemble
    
    # 6.2 Single-Var RL (每个变量用各自独立训练的模型)
    if len(single_var_agents) == len(VARIABLES):
        single_ensemble = np.zeros_like(current_forecasts[BASE_MODELS[0]])
        
        print(f"\n   Single-Var 各变量权重:")
        for v_idx, var in enumerate(VARIABLES):
            # 构造该变量的状态 - 处理不同维度的情况
            # historical_weather 可能是 [B, V, H, W] (4D) 或 [B, 1, V, H, W] (5D)
            if historical_weather.dim() == 4:
                # [B, V, H, W] -> 选择单变量 [B, 1, H, W]
                single_var_weather = historical_weather[:, v_idx:v_idx+1, :, :]
            elif historical_weather.dim() == 5:
                # [B, 1, V, H, W] -> 选择单变量 [B, 1, 1, H, W]
                single_var_weather = historical_weather[:, :, v_idx:v_idx+1, :, :]
            else:
                raise ValueError(f"Unexpected weather data shape: {historical_weather.shape}")
            
            state = {
                'weather_data': single_var_weather,
                'model_mses': np.array(individual_mses_by_var[var], dtype=np.float32)
            }
            var_weights = single_var_agents[var].select_action(state, add_noise=False)
            print(f"      {var}: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in var_weights]))}")
            
            # 对该变量进行融合
            for i, name in enumerate(BASE_MODELS):
                single_ensemble[:, :, v_idx, :, :] += var_weights[i] * current_forecasts[name][:, :, v_idx, :, :]
        
        current_forecasts["Single_Var_RL_Combined"] = single_ensemble
    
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
    
    plot_comparison(results, suffix)
    plot_overall_comparison(results, suffix)
    plot_variable_breakdown(results, suffix)
    save_results_csv(results, suffix)
    
    print("\n" + "=" * 70)
    print("完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()

