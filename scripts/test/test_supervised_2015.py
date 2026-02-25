#!/usr/bin/env python
# test_supervised_2015.py
"""
测试监督学习模型在2015年每月1号、10号、20号的效果
"""
import os
# Add project root to path
import sys
# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

from src.networks_multi_var import ActorMultiVar, NUM_VARIABLES, TOTAL_WEIGHTS
from src.config import (
    VARIABLES, BASE_MODELS, NUM_BASE_MODELS, FORECAST_LEAD_TIME_HOURS,
    PREDICT_TIME, DEVICE, PREDICTION_CACHE_DIR, WEATHER_CACHE_DIR
)

# =========================================================================
# 配置
# =========================================================================
MODEL_PATH = "/data/work/wrm/project/weather-main/output_202602/supervised_multi_var/models/best_model.pth"
OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/supervised_test_2015"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 生成测试时间点：2015年每月1号、10号、20号
TEST_TIMES = []
for month in range(1, 13):
    for day in [1, 10, 20]:
        TEST_TIMES.append(datetime(2015, month, day))

print(f"共 {len(TEST_TIMES)} 个测试时间点")

# =========================================================================
# 数据加载函数（静默版）
# =========================================================================
def load_cached_weather_silent(start_time, variables):
    """静默加载缓存的天气数据"""
    cache_path = os.path.join(WEATHER_CACHE_DIR, start_time.strftime('%Y%m%d_%H%M%S.npy'))
    if not os.path.exists(cache_path):
        return None, None
    data = np.load(cache_path, allow_pickle=True).item()
    return data.get('weather_data'), data.get('time_ranges')

def load_cached_prediction_silent(model_name, start_time):
    """静默加载缓存的模型预测"""
    cache_path = os.path.join(PREDICTION_CACHE_DIR, model_name, start_time.strftime('%Y%m%d_%H%M%S.npy'))
    if not os.path.exists(cache_path):
        return None
    return np.load(cache_path)

def get_ground_truth_silent(start_time):
    """静默获取Ground Truth数据"""
    all_gt = []
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    for i in range(PREDICT_TIME):
        lead_hours = FORECAST_LEAD_TIME_HOURS * (i + 1)
        gt_time = start_time + timedelta(hours=lead_hours)
        weather_data, _ = load_cached_weather_silent(gt_time, VARIABLES)
        if weather_data is None:
            return None
        
        # 确保维度正确
        if weather_data.ndim == 5:
            gt_slice = weather_data[:, 0:1, :, :, :]
        else:
            gt_slice = weather_data[np.newaxis, np.newaxis, :, :, :]
        
        # 确保纬度维度为719
        if gt_slice.shape[3] == 720:
            gt_slice = gt_slice[:, :, :, :-1, :]
        elif gt_slice.shape[3] == 721:
            gt_slice = gt_slice[:, :, :, :-2, :]
        
        all_gt.append(gt_slice)
    
    gt_combined = np.concatenate(all_gt, axis=1)
    return gt_combined

def compute_historical_mses(historical_time):
    """计算历史MSE（16个值：4变量×4模型）"""
    historical_gt = get_ground_truth_silent(historical_time)
    if historical_gt is None:
        return None
    
    mses = np.zeros((NUM_VARIABLES, NUM_BASE_MODELS))
    
    for var_idx in range(NUM_VARIABLES):
        var_gt = historical_gt[:, :, var_idx:var_idx+1, :, :]
        
        for model_idx, name in enumerate(BASE_MODELS):
            forecast_full = load_cached_prediction_silent(name, historical_time)
            if forecast_full is None:
                return None
            
            # 确保时间步数匹配
            if forecast_full.shape[1] > PREDICT_TIME:
                forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
            
            var_f = forecast_full[:, :, var_idx:var_idx+1, :, :]
            var_gt_aligned = var_gt.copy()
            
            # 处理时间步维度对齐
            if var_f.shape[1] != var_gt_aligned.shape[1]:
                min_time_steps = min(var_f.shape[1], var_gt_aligned.shape[1])
                var_f = var_f[:, :min_time_steps, :, :, :]
                var_gt_aligned = var_gt_aligned[:, :min_time_steps, :, :, :]
            
            # 处理空间维度对齐
            if var_f.shape[3] == 720 and var_gt_aligned.shape[3] == 719:
                var_f = var_f[:, :, :, :-1, :]
            elif var_f.shape[3] != var_gt_aligned.shape[3]:
                min_dim = min(var_f.shape[3], var_gt_aligned.shape[3])
                var_f = var_f[:, :, :, :min_dim, :]
                var_gt_aligned = var_gt_aligned[:, :, :, :min_dim, :]
            
            mse = np.mean((var_f - var_gt_aligned)**2)
            mses[var_idx, model_idx] = mse
    
    return mses

# =========================================================================
# 评估函数
# =========================================================================
def evaluate(model, test_times, device):
    """评估模型"""
    model.eval()
    results = {}
    
    all_rmses = []
    all_weights = []
    
    # 初始化results字典
    for name in BASE_MODELS:
        results[name] = []
    results['Ensemble'] = []
    results['var_rmses'] = {var: [] for var in VARIABLES}
    results['lead_time_rmses'] = {f'lead_{FORECAST_LEAD_TIME_HOURS * (i+1)}h': [] for i in range(PREDICT_TIME)}
    results['test_times'] = []
    
    with torch.no_grad():
        for test_time in test_times:
            print(f"  评估 {test_time.strftime('%Y-%m-%d')}...", end=" ")
            
            TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
            historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
            
            # 获取当前天气数据
            current_weather, _ = load_cached_weather_silent(test_time, VARIABLES)
            if current_weather is None:
                print("跳过（无天气缓存）")
                continue
            
            current_weather = current_weather[0:1, 0:1, :, :, :]
            current_weather = current_weather.squeeze(0).squeeze(0)  # (4, H, W)
            if current_weather.shape[1] == 720:
                current_weather = current_weather[:, :-1, :]
            elif current_weather.shape[1] == 721:
                current_weather = current_weather[:, :-2, :]
            
            # 计算历史MSE
            historical_mses = compute_historical_mses(historical_time)
            if historical_mses is None:
                print("跳过（无历史缓存）")
                continue
            historical_mses_flat = historical_mses.flatten()
            
            # 预测权重
            weather_tensor = torch.from_numpy(current_weather).float().unsqueeze(0).to(device)
            mses_tensor = torch.from_numpy(historical_mses_flat).float().unsqueeze(0).to(device)
            
            predicted_weights = model(weather_tensor, mses_tensor)
            predicted_weights = predicted_weights.cpu().numpy()[0]  # (16,)
            predicted_weights = predicted_weights.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
            
            # 归一化
            for var_idx in range(NUM_VARIABLES):
                predicted_weights[var_idx] = predicted_weights[var_idx] / (predicted_weights[var_idx].sum() + 1e-8)
            
            # 计算集成预测
            current_gt = get_ground_truth_silent(test_time)
            if current_gt is None:
                print("跳过（无GT缓存）")
                continue
            
            ensemble_forecast = None
            
            for model_idx, name in enumerate(BASE_MODELS):
                forecast_full = load_cached_prediction_silent(name, test_time)
                if forecast_full is None:
                    continue
                
                # 确保时间步数匹配
                if forecast_full.shape[1] > PREDICT_TIME:
                    forecast_full = forecast_full[:, :PREDICT_TIME, :, :, :]
                
                # 处理维度对齐
                forecast_aligned = forecast_full.copy()
                gt_aligned = current_gt.copy()
                
                # 时间步维度对齐
                if forecast_aligned.shape[1] != gt_aligned.shape[1]:
                    min_time_steps = min(forecast_aligned.shape[1], gt_aligned.shape[1])
                    forecast_aligned = forecast_aligned[:, :min_time_steps, :, :, :]
                    gt_aligned = gt_aligned[:, :min_time_steps, :, :, :]
                
                # 空间维度对齐
                if forecast_aligned.shape[3] == 720 and gt_aligned.shape[3] == 719:
                    forecast_aligned = forecast_aligned[:, :, :, :-1, :]
                elif forecast_aligned.shape[3] != gt_aligned.shape[3]:
                    min_dim = min(forecast_aligned.shape[3], gt_aligned.shape[3])
                    forecast_aligned = forecast_aligned[:, :, :, :min_dim, :]
                    gt_aligned = gt_aligned[:, :, :, :min_dim, :]
                
                current_gt = gt_aligned
                
                if ensemble_forecast is None:
                    ensemble_forecast = np.zeros_like(gt_aligned)
                
                # 按变量加权累加
                for var_idx in range(NUM_VARIABLES):
                    var_f = forecast_aligned[:, :, var_idx:var_idx+1, :, :]
                    ensemble_forecast[:, :, var_idx:var_idx+1, :, :] += \
                        predicted_weights[var_idx, model_idx] * var_f
                
                # 计算各模型RMSE
                model_rmse = np.sqrt(np.mean((forecast_aligned - gt_aligned)**2))
                results[name].append(model_rmse)
            
            # 计算集成RMSE
            if ensemble_forecast.shape != current_gt.shape:
                min_time = min(ensemble_forecast.shape[1], current_gt.shape[1])
                min_dim = min(ensemble_forecast.shape[3], current_gt.shape[3])
                ensemble_forecast = ensemble_forecast[:, :min_time, :, :min_dim, :]
                current_gt = current_gt[:, :min_time, :, :min_dim, :]
            
            ensemble_rmse = np.sqrt(np.mean((ensemble_forecast - current_gt)**2))
            all_rmses.append(ensemble_rmse)
            results['Ensemble'].append(ensemble_rmse)
            results['test_times'].append(test_time)
            all_weights.append(predicted_weights.copy())
            
            # 计算每个变量的RMSE
            for var_idx, var in enumerate(VARIABLES):
                var_rmse = np.sqrt(np.mean((ensemble_forecast[:, :, var_idx:var_idx+1, :, :] - 
                                           current_gt[:, :, var_idx:var_idx+1, :, :])**2))
                results['var_rmses'][var].append(var_rmse)
            
            # 计算每个提前期的RMSE
            for t_idx in range(min(ensemble_forecast.shape[1], PREDICT_TIME)):
                lead_key = f'lead_{FORECAST_LEAD_TIME_HOURS * (t_idx+1)}h'
                lead_rmse = np.sqrt(np.mean((ensemble_forecast[:, t_idx:t_idx+1, :, :, :] - 
                                            current_gt[:, t_idx:t_idx+1, :, :, :])**2))
                results['lead_time_rmses'][lead_key].append(lead_rmse)
            
            print(f"RMSE={ensemble_rmse:.4f}")
    
    avg_rmse = np.mean(all_rmses) if all_rmses else 0
    return results, avg_rmse, all_weights

# =========================================================================
# 绘图和保存函数
# =========================================================================
def save_results(results, output_dir):
    """保存评估结果"""
    # 保存CSV
    csv_path = os.path.join(output_dir, "test_results.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # 写入表头
        header = ['Date'] + list(BASE_MODELS) + ['Ensemble'] + list(VARIABLES)
        writer.writerow(header)
        
        # 写入数据
        for i, test_time in enumerate(results['test_times']):
            row = [test_time.strftime('%Y-%m-%d')]
            for name in BASE_MODELS:
                row.append(f"{results[name][i]:.4f}")
            row.append(f"{results['Ensemble'][i]:.4f}")
            for var in VARIABLES:
                row.append(f"{results['var_rmses'][var][i]:.4f}")
            writer.writerow(row)
    
    print(f"结果已保存到 {csv_path}")
    
    # 生成图表
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 各模型RMSE随时间变化
    ax1 = axes[0, 0]
    x_labels = [t.strftime('%m-%d') for t in results['test_times']]
    for name in BASE_MODELS:
        ax1.plot(range(len(results['test_times'])), results[name], 'o-', label=name, alpha=0.7)
    ax1.plot(range(len(results['test_times'])), results['Ensemble'], 's-', label='Supervised Ensemble', 
             linewidth=2, markersize=8, color='red')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('RMSE')
    ax1.set_title('Model RMSE Over Time')
    ax1.legend()
    ax1.set_xticks(range(0, len(results['test_times']), 3))
    ax1.set_xticklabels([x_labels[i] for i in range(0, len(x_labels), 3)], rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # 2. 各模型平均RMSE柱状图
    ax2 = axes[0, 1]
    model_names = list(BASE_MODELS) + ['Ensemble']
    avg_rmses = []
    for name in BASE_MODELS:
        avg_rmses.append(np.mean(results[name]))
    avg_rmses.append(np.mean(results['Ensemble']))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = ax2.bar(model_names, avg_rmses, color=colors)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Average RMSE')
    ax2.set_title('Average RMSE by Model')
    for bar, rmse in zip(bars, avg_rmses):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{rmse:.4f}', ha='center', va='bottom', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 3. 各变量RMSE柱状图
    ax3 = axes[1, 0]
    var_avg_rmses = [np.mean(results['var_rmses'][var]) for var in VARIABLES]
    bars = ax3.bar(VARIABLES, var_avg_rmses, color=['#2ecc71', '#e74c3c', '#3498db', '#9b59b6'])
    ax3.set_xlabel('Variable')
    ax3.set_ylabel('Average RMSE')
    ax3.set_title('Average RMSE by Variable')
    for bar, rmse in zip(bars, var_avg_rmses):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{rmse:.4f}', ha='center', va='bottom', fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # 4. 各提前期RMSE折线图
    ax4 = axes[1, 1]
    lead_times = [f'{FORECAST_LEAD_TIME_HOURS * (i+1)}h' for i in range(PREDICT_TIME)]
    lead_avg_rmses = [np.mean(results['lead_time_rmses'][f'lead_{FORECAST_LEAD_TIME_HOURS * (i+1)}h']) 
                     for i in range(PREDICT_TIME)]
    ax4.plot(lead_times, lead_avg_rmses, 'o-', linewidth=2, markersize=8, color='#e74c3c')
    ax4.set_xlabel('Lead Time')
    ax4.set_ylabel('Average RMSE')
    ax4.set_title('Average RMSE by Lead Time')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "test_summary.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图表已保存到 {fig_path}")
    
    # 按月份汇总
    monthly_results = {}
    for i, test_time in enumerate(results['test_times']):
        month = test_time.month
        if month not in monthly_results:
            monthly_results[month] = {'Ensemble': [], 'models': {name: [] for name in BASE_MODELS}}
        monthly_results[month]['Ensemble'].append(results['Ensemble'][i])
        for name in BASE_MODELS:
            monthly_results[month]['models'][name].append(results[name][i])
    
    # 月度汇总图
    fig2, ax = plt.subplots(figsize=(14, 6))
    months = sorted(monthly_results.keys())
    month_labels = [f'{m}月' for m in months]
    
    x = np.arange(len(months))
    width = 0.15
    
    for idx, name in enumerate(BASE_MODELS):
        monthly_avg = [np.mean(monthly_results[m]['models'][name]) for m in months]
        ax.bar(x + idx * width, monthly_avg, width, label=name, alpha=0.8)
    
    monthly_ensemble_avg = [np.mean(monthly_results[m]['Ensemble']) for m in months]
    ax.bar(x + len(BASE_MODELS) * width, monthly_ensemble_avg, width, 
           label='Supervised Ensemble', alpha=0.8, color='red')
    
    ax.set_xlabel('Month')
    ax.set_ylabel('Average RMSE')
    ax.set_title('Monthly Average RMSE by Model')
    ax.set_xticks(x + width * len(BASE_MODELS) / 2)
    ax.set_xticklabels(month_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "monthly_summary.png")
    plt.savefig(fig2_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"月度汇总图已保存到 {fig2_path}")
    
    # 打印总结
    print("\n" + "="*60)
    print("测试结果总结")
    print("="*60)
    print(f"测试时间点数: {len(results['test_times'])}")
    print(f"\n各模型平均RMSE:")
    for name in BASE_MODELS:
        print(f"  {name}: {np.mean(results[name]):.4f}")
    print(f"  Supervised Ensemble: {np.mean(results['Ensemble']):.4f}")
    
    # 找最佳模型
    all_model_rmses = {name: np.mean(results[name]) for name in BASE_MODELS}
    all_model_rmses['Ensemble'] = np.mean(results['Ensemble'])
    best_model = min(all_model_rmses, key=all_model_rmses.get)
    print(f"\n最佳模型: {best_model} (RMSE: {all_model_rmses[best_model]:.4f})")
    
    print(f"\n各变量平均RMSE:")
    for var in VARIABLES:
        print(f"  {var}: {np.mean(results['var_rmses'][var]):.4f}")
    
    print(f"\n各提前期平均RMSE:")
    for i in range(PREDICT_TIME):
        lead_key = f'lead_{FORECAST_LEAD_TIME_HOURS * (i+1)}h'
        print(f"  {lead_key}: {np.mean(results['lead_time_rmses'][lead_key]):.4f}")

# =========================================================================
# 主函数
# =========================================================================
def main():
    print("="*60)
    print("测试监督学习模型 - 2015年全年（每月1、10、20号）")
    print("="*60)
    
    # 检查模型文件
    if not os.path.exists(MODEL_PATH):
        print(f"错误：模型文件不存在: {MODEL_PATH}")
        return
    
    # 加载模型
    print(f"\n加载模型: {MODEL_PATH}")
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    model = ActorMultiVar(num_variables=NUM_VARIABLES, num_base_models=NUM_BASE_MODELS)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"模型已加载到 {device}")
    
    # 评估
    print(f"\n开始评估 {len(TEST_TIMES)} 个时间点...")
    results, avg_rmse, all_weights = evaluate(model, TEST_TIMES, device)
    
    # 保存结果
    print(f"\n保存结果到 {OUTPUT_DIR}")
    save_results(results, OUTPUT_DIR)
    
    print("\n测试完成！")

if __name__ == "__main__":
    main()


