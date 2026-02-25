#!/usr/bin/env python
# eval_single_var_models.py
"""
评估单变量模型脚本
遍历output_single_var_vis/models下的所有模型checkpoint，评估并记录RMSE变化和最好值
"""
import os
# Add project root to path
import sys
# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import re
import csv
import glob
import gc
import numpy as np
import torch
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.agent_single_var import DDPGAgentSingleVar
from src.config import (
    VARIABLES, BASE_MODELS, FORECAST_LEAD_TIME_HOURS, 
    PREDICT_TIME, DEVICE
)

# =========================================================================
# 配置
# =========================================================================
MODELS_DIR = "/data/work/wrm/project/weather-main/output_202602/single_var_vis/models"
EVAL_OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/single_var_vis/eval_results"
TEST_TIMES = [datetime(2015, 1, d) for d in range(1, 11)]  # 2015-01-01 to 2015-01-10

os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)


# =========================================================================
# 缓存加载函数（静默版本）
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


def get_ground_truth_silent(start_time, var_idx):
    """静默获取单变量地面真值"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        cached_weather, _ = load_cached_weather_silent(t, VARIABLES)
        if cached_weather is None:
            raise RuntimeError(f"Weather cache not found for {t}")
        # 提取单变量
        single_var = cached_weather[:, :, var_idx:var_idx+1, :, :]
        # 如果天气数据是720维，裁剪到719维
        if single_var.shape[3] == 720:
            single_var = single_var[:, :, :, :-1, :]
        gt_list.append(single_var)
    
    gt = np.concatenate(gt_list, axis=1)
    # 再次确保维度是719维
    if gt.shape[3] == 720:
        gt = gt[:, :, :, :-1, :]
    return gt


# =========================================================================
# 评估函数
# =========================================================================
def evaluate_single_var(agent, test_time, device, var_name, var_idx):
    """评估单变量模型"""
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
    
    # 获取历史数据
    historical_weather, _ = load_cached_weather_silent(historical_time, VARIABLES)
    if historical_weather is None:
        raise RuntimeError(f"Weather cache not found for {historical_time}")
    
    # 提取单变量
    historical_weather_single = historical_weather[:, :, var_idx:var_idx+1, :, :]
    
    # 获取历史 GT
    historical_gt = get_ground_truth_silent(historical_time, var_idx)
    
    # 计算历史 RMSE
    individual_rmses = []
    for name in BASE_MODELS:
        historical_f = load_cached_prediction_silent(name, historical_time)
        if historical_f is None:
            raise RuntimeError(f"Cache not found for {name} at {historical_time}")
        # 提取单变量，处理维度对齐
        historical_f_single = historical_f[:, :PREDICT_TIME, var_idx:var_idx+1, :, :]
        # 使用GT的副本
        gt_for_comparison = historical_gt.copy()
        
        # 确保维度匹配：统一裁剪到719维
        if historical_f_single.shape[3] == 720:
            historical_f_single = historical_f_single[:, :, :, :-1, :]
        if gt_for_comparison.shape[3] == 720:
            gt_for_comparison = gt_for_comparison[:, :, :, :-1, :]
        
        # 最终检查：如果维度仍然不匹配，裁剪到较小的维度
        if historical_f_single.shape[3] != gt_for_comparison.shape[3]:
            min_dim = min(historical_f_single.shape[3], gt_for_comparison.shape[3])
            historical_f_single = historical_f_single[:, :, :, :min_dim, :]
            gt_for_comparison = gt_for_comparison[:, :, :, :min_dim, :]
        
        rmse = np.sqrt(np.mean((historical_f_single - gt_for_comparison)**2))
        individual_rmses.append(rmse)
        del historical_f
    
    del historical_gt
    
    # 生成权重
    weather_tensor = torch.from_numpy(historical_weather_single).squeeze(2)  # (1, 1, H, W)
    state = {
        'weather_data': weather_tensor,
        'model_mses': np.array(individual_rmses, dtype=np.float32)
    }
    weights = agent.select_action(state, add_noise=False)
    
    del weather_tensor, historical_weather
    torch.cuda.empty_cache()
    
    # 计算当前 RMSE
    current_gt_original = get_ground_truth_silent(test_time, var_idx)
    
    results = {}
    ensemble_forecast = None
    
    for i, name in enumerate(BASE_MODELS):
        current_f = load_cached_prediction_silent(name, test_time)
        if current_f is None:
            raise RuntimeError(f"Cache not found for {name} at {test_time}")
        # 提取单变量，处理维度对齐
        current_f_single = current_f[:, :PREDICT_TIME, var_idx:var_idx+1, :, :]
        # 使用GT的副本，避免修改原始GT
        current_gt = current_gt_original.copy()
        
        # 确保维度匹配：统一裁剪到719维（GT的维度）
        # 如果预测数据是720维，裁剪到719维；如果GT是720维，也裁剪到719维
        if current_f_single.shape[3] == 720:
            current_f_single = current_f_single[:, :, :, :-1, :]
        if current_gt.shape[3] == 720:
            current_gt = current_gt[:, :, :, :-1, :]
        
        # 最终检查：如果维度仍然不匹配，裁剪到较小的维度
        if current_f_single.shape[3] != current_gt.shape[3]:
            min_dim = min(current_f_single.shape[3], current_gt.shape[3])
            current_f_single = current_f_single[:, :, :, :min_dim, :]
            current_gt = current_gt[:, :, :, :min_dim, :]
        
        # 确保形状完全匹配
        assert current_f_single.shape == current_gt.shape, \
            f"Shape mismatch after alignment: {current_f_single.shape} vs {current_gt.shape}"
        
        results[name] = np.sqrt(np.mean((current_f_single - current_gt)**2))
        
        # 确保ensemble_forecast的维度与current_f_single一致
        if ensemble_forecast is None:
            ensemble_forecast = weights[i] * current_f_single.copy()
        else:
            # 确保维度匹配
            if ensemble_forecast.shape[3] != current_f_single.shape[3]:
                min_dim = min(ensemble_forecast.shape[3], current_f_single.shape[3])
                ensemble_forecast = ensemble_forecast[:, :, :, :min_dim, :]
                current_f_single = current_f_single[:, :, :, :min_dim, :]
            ensemble_forecast += weights[i] * current_f_single
        
        del current_f
    
    # 确保ensemble_forecast和current_gt_original维度匹配（应该已经是719维了）
    current_gt_final = current_gt_original.copy()
    if ensemble_forecast.shape[3] != current_gt_final.shape[3]:
        min_dim = min(ensemble_forecast.shape[3], current_gt_final.shape[3])
        ensemble_forecast = ensemble_forecast[:, :, :, :min_dim, :]
        current_gt_final = current_gt_final[:, :, :, :min_dim, :]
    results['RL_Ensemble'] = np.sqrt(np.mean((ensemble_forecast - current_gt_final)**2))
    
    del ensemble_forecast, current_gt_final, current_gt_original
    gc.collect()
    
    return results, weights


# =========================================================================
# 主评估函数
# =========================================================================
def evaluate_all_models(var_name="u850"):
    """评估指定变量的所有模型checkpoint"""
    print(f"\n{'='*60}")
    print(f"🔍 开始评估变量: {var_name}")
    print(f"{'='*60}")
    
    var_idx = VARIABLES.index(var_name)
    var_models_dir = os.path.join(MODELS_DIR, var_name)
    
    if not os.path.exists(var_models_dir):
        print(f"❌ 模型目录不存在: {var_models_dir}")
        return
    
    # 查找所有actor模型文件
    actor_pattern = os.path.join(var_models_dir, f"actor_{var_name}_*.pth")
    actor_files = glob.glob(actor_pattern)
    
    if len(actor_files) == 0:
        print(f"❌ 未找到模型文件: {actor_pattern}")
        return
    
    # 提取episode编号并排序
    episodes = []
    for f in actor_files:
        m = re.search(rf"actor_{re.escape(var_name)}_(\d+)\.pth$", f)
        if m:
            episodes.append(int(m.group(1)))
    
    episodes = sorted(episodes)
    print(f"📦 找到 {len(episodes)} 个模型checkpoint: {episodes[0]} - {episodes[-1]}")
    
    # 创建评估结果目录
    eval_dir = os.path.join(EVAL_OUTPUT_DIR, var_name)
    os.makedirs(eval_dir, exist_ok=True)
    
    # 初始化agent
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    agent = DDPGAgentSingleVar(variable_name=var_name)
    
    # 评估结果存储
    eval_summary = []  # [(episode, avg_rmse), ...]
    eval_details = []  # [(episode, test_time, rmse, weights), ...]
    
    best_rmse = float('inf')
    best_episode = None
    
    # 遍历所有模型
    for idx, episode in enumerate(episodes):
        print(f"\n[{idx+1}/{len(episodes)}] 评估 Episode {episode}...")
        
        try:
            # 加载模型
            agent.load(directory=var_models_dir, ROUND=episode)
            
            # 评估所有测试时间点
            episode_rmses = []
            for test_time in TEST_TIMES:
                try:
                    results, weights = evaluate_single_var(agent, test_time, device, var_name, var_idx)
                    rmse = results['RL_Ensemble']
                    episode_rmses.append(rmse)
                    eval_details.append((episode, test_time, results, weights))
                except Exception as e:
                    print(f"  ⚠️ 评估失败 {test_time}: {e}")
                    continue
            
            if len(episode_rmses) > 0:
                avg_rmse = np.mean(episode_rmses)
                eval_summary.append((episode, avg_rmse))
                print(f"  ✅ Episode {episode}: 平均RMSE = {avg_rmse:.6f}")
                
                if avg_rmse < best_rmse:
                    best_rmse = avg_rmse
                    best_episode = episode
                    print(f"  🏆 新的最佳模型! RMSE = {best_rmse:.6f}")
            else:
                print(f"  ⚠️ Episode {episode}: 无有效评估结果")
        
        except Exception as e:
            print(f"  ❌ Episode {episode} 加载/评估失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 保存评估结果
    print(f"\n{'='*60}")
    print(f"💾 保存评估结果...")
    print(f"{'='*60}")
    
    # 1. 保存汇总结果（RMSE变化）
    summary_csv = os.path.join(eval_dir, "eval_summary.csv")
    with open(summary_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Episode', 'Avg_RMSE'])
        for episode, avg_rmse in eval_summary:
            writer.writerow([episode, f"{avg_rmse:.6f}"])
    print(f"✅ 汇总结果已保存: {summary_csv}")
    
    # 2. 保存详细结果
    details_csv = os.path.join(eval_dir, "eval_details.csv")
    with open(details_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Episode', 'TestTime'] + [f'RMSE_{name}' for name in BASE_MODELS] + \
                 ['RMSE_RL_Ensemble'] + [f'Weight_{name}' for name in BASE_MODELS]
        writer.writerow(header)
        
        for episode, test_time, results, weights in eval_details:
            row = [episode, test_time.strftime("%Y%m%d%H")]
            # 添加各模型的RMSE
            for name in BASE_MODELS:
                row.append(f"{results.get(name, 0):.6f}")
            # 添加集成RMSE
            row.append(f"{results.get('RL_Ensemble', 0):.6f}")
            # 添加权重
            for i, name in enumerate(BASE_MODELS):
                row.append(f"{weights[i]:.6f}")
            writer.writerow(row)
    print(f"✅ 详细结果已保存: {details_csv}")
    
    # 3. 保存最佳模型记录
    best_record_file = os.path.join(eval_dir, "best_model_record.txt")
    with open(best_record_file, 'w') as f:
        f.write(f"best_episode: {best_episode}\n")
        f.write(f"best_rmse: {best_rmse:.6f}\n")
        f.write(f"variable: {var_name}\n")
        f.write(f"evaluation_time: {datetime.now().isoformat()}\n")
        f.write(f"total_checkpoints_evaluated: {len(episodes)}\n")
    print(f"✅ 最佳模型记录已保存: {best_record_file}")
    
    # 4. 绘制RMSE变化曲线
    if len(eval_summary) > 0:
        plot_path = os.path.join(eval_dir, "rmse_curve.png")
        episodes_list = [e for e, _ in eval_summary]
        rmses_list = [r for _, r in eval_summary]
        
        plt.figure(figsize=(12, 6))
        plt.plot(episodes_list, rmses_list, 'b-', linewidth=2, marker='o', markersize=4)
        if best_episode is not None:
            plt.axvline(x=best_episode, color='r', linestyle='--', linewidth=2, label=f'Best: Ep{best_episode}')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Average RMSE', fontsize=12)
        plt.title(f'{var_name} - RMSE变化曲线', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"✅ RMSE曲线已保存: {plot_path}")
    
    # 打印总结
    print(f"\n{'='*60}")
    print(f"📊 评估总结")
    print(f"{'='*60}")
    print(f"变量: {var_name}")
    print(f"评估的checkpoint数量: {len(episodes)}")
    print(f"有效评估结果数量: {len(eval_summary)}")
    if best_episode is not None:
        print(f"🏆 最佳模型: Episode {best_episode}")
        print(f"   最佳RMSE: {best_rmse:.6f}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="评估单变量模型")
    parser.add_argument(
        "--variable", "-v",
        type=str,
        default="u850",
        choices=VARIABLES,
        help=f"要评估的变量. 选项: {VARIABLES}"
    )
    
    args = parser.parse_args()
    evaluate_all_models(args.variable)

