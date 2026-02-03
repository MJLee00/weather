#!/usr/bin/env python
# evaluate_models_rmse.py
"""
评估多个模型的两种 RMSE：
1. 整体 RMSE（Overall RMSE）：直接对所有数据点计算
2. 变量平均 RMSE（Var Avg RMSE）：先对每个变量算 RMSE，再取平均

模型：
1. best_model_2022_bs64/actor_best.pth (DDPG Actor, 4权重)
2. output_vis_2022/best_model/actor_best.pth (DDPG Actor, 4权重)
3. output_supervised_multi_var/models/best_model.pth (Supervised ActorMultiVar, 16权重)

测试数据：2015年1月1日-10日
"""
import os
import sys
import numpy as np
import torch
from datetime import datetime, timedelta
from collections import defaultdict

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.networks import Actor
from src.networks_multi_var import ActorMultiVar, NUM_VARIABLES, TOTAL_WEIGHTS
from src.config import (
    VARIABLES, BASE_MODELS, NUM_BASE_MODELS, FORECAST_LEAD_TIME_HOURS,
    PREDICT_TIME, DEVICE
)

# =========================================================================
# 配置  
# =========================================================================
TEST_TIMES = [datetime(2015, d, 1) for d in range(1, 13)] + [
    datetime(2015, d, 10) for d in range(1, 13)] + [
    datetime(2015, d, 20) for d in range(1, 13)]  # 2015-01-01 to 2015-01-10

MODELS_TO_EVALUATE = [
    # {
    #     "name": "DDPG_bs64",
    #     "path": "./best_model_2022_bs64/actor_best.pth",
    #     "type": "ddpg",  # 4权重，所有变量共享
    #     "description": "DDPG模型 (batch_size=64, 2022年训练)"
    # },
    # {
    #     "name": "DDPG_vis_2022_365",
    #     "path": "/data/work/wrm/project/weather-main/output_vis_2022_365/best_model/actor_best.pth",
    #     "type": "ddpg",  # 4权重，所有变量共享
    #     "description": "DDPG模型 (可视化版, 2022年训练)"
    # },
    # {
    #     "name": "Supervised_MultiVar",
    #     "path": "./output_supervised_multi_var/models/best_model.pth",
    #     "type": "supervised_multivar",  # 16权重，每个变量独立
    #     "description": "监督学习模型 (多变量, 16权重)"
    # },
    {
        "name": "Supervised_MultiVar_Direct",
        "path": "/data/work/wrm/project/weather-main/output_supervised_direct_loss/models/best_model.pth",
        "type": "supervised_multivar",  # 16权重，每个变量独立
        "description": "监督学习模型 (多变量, 16权重, 直接预测Loss)"
    },
    #     {
    #     "name": "Supervised_MultiVar_Direct Normalized",
    #     "path": "/data/work/wrm/project/weather-main/output_supervised_direct_loss_normalized/models/best_model.pth",
    #     "type": "supervised_multivar",  # 16权重，每个变量独立
    #     "description": "监督学习模型 (多变量, 16权重, 直接预测Loss, 归一化)"
    # },
]

OUTPUT_MD = "./model_evaluation_results_v2.md"

# =========================================================================
# 缓存加载函数
# =========================================================================
def load_cached_weather_silent(time, variables):
    """静默加载天气缓存"""
    from src.environment_cached import _get_weather_cache_path
    cache_path = _get_weather_cache_path(time, variables)
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached['weather_data'], cached['coords'].item()
    return None, None


def load_cached_prediction_silent(model_name, start_time):
    """静默加载预测缓存"""
    from src.environment_cached import _get_cache_path
    cache_path = _get_cache_path(model_name, start_time)
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return None


def get_ground_truth_silent(start_time):
    """静默获取地面真值"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        gt_list.append(cached_weather)
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]  # 裁剪到719维


def compute_historical_mses(historical_time, num_weights=4):
    """
    计算历史MSE
    
    参数:
        historical_time: 历史预测的起始时间
        num_weights: 4 表示每个模型一个 MSE，16 表示每个变量每个模型一个 MSE
    """
    historical_gt = get_ground_truth_silent(historical_time)
    
    if num_weights == 4:
        # DDPG 模式：每个模型一个 MSE（所有变量平均）
        mses = np.zeros(NUM_BASE_MODELS, dtype=np.float32)
        for model_idx, name in enumerate(BASE_MODELS):
            forecast_full = load_cached_prediction_silent(name, historical_time)
            if forecast_full is None:
                raise RuntimeError(f"Cache not found for {name} at {historical_time}")
            
            # 确保时间步数匹配
            if forecast_full.shape[1] > PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            
            # 处理空间维度对齐
            if forecast_full.shape[3] == 720 and historical_gt.shape[3] == 719:
                forecast_full = forecast_full[:, :, :, :-1, :]
            
            mse = np.sqrt(np.mean((forecast_full - historical_gt)**2))
            mses[model_idx] = mse
        return mses
    else:
        # 多变量模式：每个变量每个模型一个 MSE
        mses = np.zeros((NUM_VARIABLES, NUM_BASE_MODELS), dtype=np.float32)
        for var_idx in range(NUM_VARIABLES):
            var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, historical_time)
                if forecast_full is None:
                    raise RuntimeError(f"Cache not found for {name} at {historical_time}")
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
                
                if var_f.shape[3] == 720 and var_gt.shape[3] == 719:
                    var_f = var_f[:, :, :, :-1, :]
                
                mse = np.sqrt(np.mean((var_f - var_gt)**2))
                mses[var_idx, model_idx] = mse
        return mses.flatten()


# =========================================================================
# 模型加载
# =========================================================================
def load_ddpg_actor(model_path, device):
    """加载 DDPG Actor 模型"""
    actor = Actor().to(device)
    actor.load_state_dict(torch.load(model_path, map_location=device))
    actor.eval()
    return actor


def load_supervised_multivar(model_path, device):
    """加载 Supervised MultiVar 模型"""
    model = ActorMultiVar().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# =========================================================================
# 评估函数
# =========================================================================
def evaluate_ddpg_model(actor, test_times, device):
    """
    评估 DDPG 模型（4权重，所有变量共享）
    """
    results = defaultdict(list)
    all_weights = []
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    with torch.no_grad():
        for test_time in test_times:
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取历史天气数据
            historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
            if historical_weather is None:
                print(f"  ⚠️ Skipping {test_time}: no weather cache")
                continue
            
            # 计算历史 MSE
            historical_mses = compute_historical_mses(historical_time, num_weights=4)
            
            # 预测权重
            # DDPG Actor 期望 6D 输入: (batch, hour, day, level, lati, longi)
            # historical_weather 形状可能是 (1, 1, 4, H, W) 或其他
            weather_tensor = torch.from_numpy(historical_weather).float()
            # 确保是 6D: (batch, hour, day, level, lati, longi)
            while weather_tensor.dim() < 6:
                weather_tensor = weather_tensor.unsqueeze(0)
            weather_tensor = weather_tensor.to(device)
            mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
            
            predicted_weights = actor(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]  # (4,)
            
            # 归一化
            predicted_weights = predicted_weights / (predicted_weights.sum() + 1e-8)
            all_weights.append(predicted_weights)
            
            # 获取当前时间的预测和 GT
            current_gt = get_ground_truth_silent(test_time)
            
            ensemble_forecast = None
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
                    forecast_full = forecast_full[:, :, :, :-1, :]
                
                # 计算单个模型的 RMSE
                model_rmse = np.sqrt(np.mean((forecast_full - current_gt)**2))
                results[f'model_{name}'].append(model_rmse)
                
                # 加权集成（所有变量使用相同权重）
                if ensemble_forecast is None:
                    ensemble_forecast = predicted_weights[model_idx] * forecast_full.copy()
                else:
                    ensemble_forecast += predicted_weights[model_idx] * forecast_full
            
            # 计算两种 RMSE
            # 1. 整体 RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            results['overall_rmse'].append(overall_rmse)
            
            # 2. 变量平均 RMSE
            var_rmses = []
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results[f'var_{var}'].append(var_rmse)
                var_rmses.append(var_rmse)
            
            var_avg_rmse = np.mean(var_rmses)
            results['var_avg_rmse'].append(var_avg_rmse)
    
    return results, all_weights


def evaluate_supervised_multivar_model(model, test_times, device):
    """
    评估 Supervised MultiVar 模型（16权重，每个变量独立）
    """
    results = defaultdict(list)
    all_weights = []
    
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    with torch.no_grad():
        for test_time in test_times:
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取当前天气数据
            current_weather, _ = load_cached_weather_silent(test_time, VARIABLES)
            if current_weather is None:
                print(f"  ⚠️ Skipping {test_time}: no weather cache")
                continue
            
            # 处理天气数据维度
            if current_weather.ndim == 5:
                current_weather = current_weather[0:1, 0:1, :, :, :]
                current_weather = current_weather.squeeze(0).squeeze(0)  # (4, H, W)
            elif current_weather.ndim == 4:
                current_weather = current_weather[0, :, :, :]  # (4, H, W)
            
            # 裁剪到 719
            TARGET_LAT = 719
            if current_weather.shape[1] > TARGET_LAT:
                diff = current_weather.shape[1] - TARGET_LAT
                start = diff // 2
                current_weather = current_weather[:, start:start+TARGET_LAT, :]
            
            # 计算历史 MSE（16个值）
            historical_mses = compute_historical_mses(historical_time, num_weights=16)
            
            # 预测权重
            weather_tensor = torch.from_numpy(current_weather).float().unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(historical_mses).float().unsqueeze(0).to(device)
            
            predicted_weights = model(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]  # (16,)
            predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            
            # 归一化（每行）
            for var_idx in range(NUM_VARIABLES):
                predicted_weights[var_idx] = predicted_weights[var_idx] / (predicted_weights[var_idx].sum() + 1e-8)
            
            all_weights.append(predicted_weights.flatten())
            
            # 获取当前时间的预测和 GT
            current_gt = get_ground_truth_silent(test_time)
            
            ensemble_forecast = np.zeros_like(current_gt)
            
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                if forecast_full.shape[3] == 720 and current_gt.shape[3] == 719:
                    forecast_full = forecast_full[:, :, :, :-1, :]
                
                # 计算单个模型的 RMSE
                model_rmse = np.sqrt(np.mean((forecast_full - current_gt)**2))
                results[f'model_{name}'].append(model_rmse)
                
                # 按变量加权集成
                for var_idx in range(NUM_VARIABLES):
                    var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
                    ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += predicted_weights[var_idx, model_idx] * var_f
            
            # 计算两种 RMSE
            # 1. 整体 RMSE
            overall_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            results['overall_rmse'].append(overall_rmse)
            
            # 2. 变量平均 RMSE
            var_rmses = []
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results[f'var_{var}'].append(var_rmse)
                var_rmses.append(var_rmse)
            
            var_avg_rmse = np.mean(var_rmses)
            results['var_avg_rmse'].append(var_avg_rmse)
    
    return results, all_weights


# =========================================================================
# 主函数
# =========================================================================
def main():
    print("="*70)
    print("🚀 模型 RMSE 评估脚本")
    print("="*70)
    print(f"测试时间: {TEST_TIMES[0].date()} 到 {TEST_TIMES[-1].date()}")
    print(f"变量: {VARIABLES}")
    print(f"基础模型: {BASE_MODELS}")
    print("="*70)
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    all_results = {}
    
    for model_info in MODELS_TO_EVALUATE:
        name = model_info["name"]
        path = model_info["path"]
        model_type = model_info["type"]
        desc = model_info["description"]
        
        print(f"\n{'='*60}")
        print(f"📊 评估模型: {name}")
        print(f"   路径: {path}")
        print(f"   描述: {desc}")
        print(f"{'='*60}")
        
        if not os.path.exists(path):
            print(f"   ❌ 模型文件不存在，跳过")
            all_results[name] = {"error": "模型文件不存在"}
            continue
        
        try:
            if model_type == "ddpg":
                model = load_ddpg_actor(path, device)
                results, weights = evaluate_ddpg_model(model, TEST_TIMES, device)
            elif model_type == "supervised_multivar":
                model = load_supervised_multivar(path, device)
                results, weights = evaluate_supervised_multivar_model(model, TEST_TIMES, device)
            else:
                print(f"   ❌ 未知模型类型: {model_type}")
                all_results[name] = {"error": f"未知模型类型: {model_type}"}
                continue
            
            # 计算平均值
            avg_overall_rmse = np.mean(results['overall_rmse']) if results['overall_rmse'] else 0
            avg_var_avg_rmse = np.mean(results['var_avg_rmse']) if results['var_avg_rmse'] else 0
            avg_weights = np.mean(weights, axis=0) if weights else None
            
            print(f"\n   📈 结果:")
            print(f"      整体 RMSE (Overall): {avg_overall_rmse:.6f}")
            print(f"      变量平均 RMSE (Var Avg): {avg_var_avg_rmse:.6f}")
            print(f"      各变量 RMSE:")
            for var in VARIABLES:
                var_rmse = np.mean(results[f'var_{var}']) if results[f'var_{var}'] else 0
                print(f"         {var}: {var_rmse:.6f}")
            
            print(f"      各基础模型 RMSE:")
            for model_name in BASE_MODELS:
                model_rmse = np.mean(results[f'model_{model_name}']) if results[f'model_{model_name}'] else 0
                print(f"         {model_name}: {model_rmse:.6f}")
            
            if avg_weights is not None:
                print(f"      平均权重: {avg_weights}")
            
            all_results[name] = {
                "description": desc,
                "overall_rmse": avg_overall_rmse,
                "var_avg_rmse": avg_var_avg_rmse,
                "var_rmses": {var: np.mean(results[f'var_{var}']) for var in VARIABLES},
                "model_rmses": {m: np.mean(results[f'model_{m}']) for m in BASE_MODELS},
                "avg_weights": avg_weights.tolist() if avg_weights is not None else None,
                "num_test_times": len(results['overall_rmse']),
            }
            
            # 释放模型
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            import traceback
            print(f"   ❌ 评估失败: {e}")
            traceback.print_exc()
            all_results[name] = {"error": str(e)}
    
    # 写入 Markdown 文件
    print(f"\n{'='*60}")
    print(f"📝 生成 Markdown 报告: {OUTPUT_MD}")
    print(f"{'='*60}")
    
    with open(OUTPUT_MD, 'w', encoding='utf-8') as f:
        f.write("# 模型 RMSE 评估结果\n\n")
        f.write(f"**评估时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**测试数据**: 2015年1月1日 - 2015年12月20日 (共36天)\n\n")
        f.write(f"**变量**: {', '.join(VARIABLES)}\n\n")
        f.write(f"**基础模型**: {', '.join(BASE_MODELS)}\n\n")
        f.write("---\n\n")
        
        # 汇总表格
        f.write("## 📊 RMSE 汇总对比\n\n")
        f.write("| 模型 | 整体 RMSE | 变量平均 RMSE | 说明 |\n")
        f.write("|------|-----------|---------------|------|\n")
        
        for name, result in all_results.items():
            if "error" in result:
                f.write(f"| {name} | ❌ | ❌ | {result['error']} |\n")
            else:
                f.write(f"| {name} | {result['overall_rmse']:.6f} | {result['var_avg_rmse']:.6f} | {result['description']} |\n")
        
        f.write("\n---\n\n")
        
        # 详细结果
        f.write("## 📋 详细结果\n\n")
        
        for name, result in all_results.items():
            f.write(f"### {name}\n\n")
            
            if "error" in result:
                f.write(f"**错误**: {result['error']}\n\n")
                continue
            
            f.write(f"**描述**: {result['description']}\n\n")
            f.write(f"**测试样本数**: {result['num_test_times']}\n\n")
            
            f.write("#### RMSE 结果\n\n")
            f.write("| 指标 | 值 |\n")
            f.write("|------|----|\n")
            f.write(f"| 整体 RMSE (Overall) | {result['overall_rmse']:.6f} |\n")
            f.write(f"| 变量平均 RMSE (Var Avg) | {result['var_avg_rmse']:.6f} |\n")
            
            f.write("\n#### 各变量 RMSE\n\n")
            f.write("| 变量 | RMSE |\n")
            f.write("|------|------|\n")
            for var, rmse in result['var_rmses'].items():
                f.write(f"| {var} | {rmse:.6f} |\n")
            
            f.write("\n#### 各基础模型 RMSE (未集成)\n\n")
            f.write("| 模型 | RMSE |\n")
            f.write("|------|------|\n")
            for model_name, rmse in result['model_rmses'].items():
                f.write(f"| {model_name} | {rmse:.6f} |\n")
            
            if result['avg_weights'] is not None:
                f.write("\n#### 平均权重\n\n")
                weights = result['avg_weights']
                if len(weights) == 4:
                    f.write("| 模型 | 权重 |\n")
                    f.write("|------|------|\n")
                    for i, model_name in enumerate(BASE_MODELS):
                        f.write(f"| {model_name} | {weights[i]:.6f} |\n")
                else:
                    # 16 权重
                    f.write("| 变量 | " + " | ".join(BASE_MODELS) + " |\n")
                    f.write("|------" + "|------" * len(BASE_MODELS) + "|\n")
                    for var_idx, var in enumerate(VARIABLES):
                        row = f"| {var} |"
                        for model_idx in range(NUM_BASE_MODELS):
                            idx = var_idx * NUM_BASE_MODELS + model_idx
                            row += f" {weights[idx]:.4f} |"
                        f.write(row + "\n")
            
            f.write("\n---\n\n")
        
        # 结论
        f.write("## 📌 说明\n\n")
        f.write("- **整体 RMSE (Overall RMSE)**: 直接对所有数据点（所有变量、所有时间步、所有空间点）计算 RMSE。数值范围大的变量（如 z500）会主导这个指标。\n\n")
        f.write("- **变量平均 RMSE (Var Avg RMSE)**: 先对每个变量分别计算 RMSE，然后取平均。每个变量权重相等，不会被数值范围大的变量主导。\n\n")
        f.write("- 两种 RMSE 各有优劣，整体 RMSE 更反映总体误差，变量平均 RMSE 更公平地对待每个变量。\n")
    
    print(f"✅ 报告已保存到: {OUTPUT_MD}")
    print("\n" + "="*70)
    print("评估完成！")
    print("="*70)


if __name__ == '__main__':
    main()
