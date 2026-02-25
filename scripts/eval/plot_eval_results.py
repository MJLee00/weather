#!/usr/bin/env python
"""
独立绘图脚本 - 用于可视化评估结果

使用方法:
    python plot_eval_results.py
    python plot_eval_results.py --input_dir ./output_multi_var_vis_phase2/eval_results
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 配置
VARIABLES = ["t850", "z500", "v925", "u850"]
DEFAULT_INPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/multi_var_vis_phase2/eval_results"
DEFAULT_OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/multi_var_vis_phase2/plots"


def plot_eval_rmse_by_var(df_summary, save_path):
    """
    绘制每个变量的评估 RMSE（每个变量单独的 y 轴刻度）
    
    Args:
        df_summary: eval_summary.csv 的 DataFrame
        save_path: 输出图片路径
    """
    if len(df_summary) < 1:
        print("No data to plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    episodes = df_summary['Episode'].values
    
    for var_idx, var in enumerate(VARIABLES):
        ax = axes[var_idx]
        col_name = f'Avg_RMSE_{var}'
        
        if col_name not in df_summary.columns:
            print(f"Warning: Column {col_name} not found")
            continue
        
        rmses = df_summary[col_name].values
        
        # 绘制该变量的 RMSE
        ax.plot(episodes, rmses, color=colors[var_idx], marker='o', markersize=6,
                linewidth=2, alpha=0.9, label=f'{var} RMSE')
        
        # 添加数值标注
        for i, (ep, rmse) in enumerate(zip(episodes, rmses)):
            ax.annotate(f'{rmse:.4f}', xy=(ep, rmse),
                       xytext=(0, 8), textcoords='offset points',
                       ha='center', fontsize=8, alpha=0.8)
        
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel('RMSE', fontsize=11)
        ax.set_title(f'Variable: {var}', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # 让 y 轴自动缩放到该变量的数据范围
        if len(rmses) > 0:
            y_min, y_max = min(rmses), max(rmses)
            y_margin = (y_max - y_min) * 0.15 if y_max > y_min else y_max * 0.1
            ax.set_ylim(y_min - y_margin, y_max + y_margin)
    
    plt.suptitle('Evaluation RMSE by Variable (Individual Scale)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_eval_rmse_comparison(df_summary, save_path):
    """
    绘制所有变量的 RMSE 对比图（双 y 轴处理不同量纲）
    
    Args:
        df_summary: eval_summary.csv 的 DataFrame
        save_path: 输出图片路径
    """
    if len(df_summary) < 1:
        print("No data to plot")
        return
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    episodes = df_summary['Episode'].values
    
    # 左 y 轴：t850, v925, u850（小量纲变量）
    small_scale_vars = ['t850', 'v925', 'u850']
    colors_small = ['#1f77b4', '#2ca02c', '#d62728']
    
    for i, var in enumerate(small_scale_vars):
        col_name = f'Avg_RMSE_{var}'
        if col_name in df_summary.columns:
            rmses = df_summary[col_name].values
            ax1.plot(episodes, rmses, marker='o', markersize=5, linewidth=2,
                    color=colors_small[i], label=var)
    
    ax1.set_xlabel('Episode', fontsize=11)
    ax1.set_ylabel('RMSE (t850, v925, u850)', fontsize=11, color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 右 y 轴：z500（大量纲变量）
    ax2 = ax1.twinx()
    col_z500 = 'Avg_RMSE_z500'
    if col_z500 in df_summary.columns:
        z500_rmses = df_summary[col_z500].values
        ax2.plot(episodes, z500_rmses, 'r-^', markersize=6, linewidth=2, label='z500')
        ax2.set_ylabel('RMSE (z500)', fontsize=11, color='tab:red')
        ax2.tick_params(axis='y', labelcolor='tab:red')
        ax2.legend(loc='upper right')
    
    plt.title('Evaluation RMSE - All Variables Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_eval_rmse_with_ensemble(df_summary, save_path):
    """
    绘制各变量 RMSE 与总体 Ensemble RMSE 的对比（使用子图避免量纲问题）
    """
    if len(df_summary) < 1:
        print("No data to plot")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    episodes = df_summary['Episode'].values
    
    # 前4个子图：各变量
    for var_idx, var in enumerate(VARIABLES):
        ax = axes[var_idx]
        col_name = f'Avg_RMSE_{var}'
        
        if col_name in df_summary.columns:
            rmses = df_summary[col_name].values
            ax.plot(episodes, rmses, color=colors[var_idx], marker='o', markersize=6,
                    linewidth=2, label=f'{var}')
            ax.fill_between(episodes, rmses, alpha=0.2, color=colors[var_idx])
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('RMSE')
        ax.set_title(f'{var}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # 第5个子图：总体 Ensemble
    ax = axes[4]
    col_ensemble = 'Avg_RMSE_Ensemble'
    if col_ensemble in df_summary.columns:
        ensemble_rmses = df_summary[col_ensemble].values
        ax.plot(episodes, ensemble_rmses, color=colors[4], marker='s', markersize=6,
                linewidth=2, label='Ensemble')
        ax.fill_between(episodes, ensemble_rmses, alpha=0.2, color=colors[4])
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('RMSE')
    ax.set_title('Ensemble (Overall)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 隐藏第6个子图
    axes[5].axis('off')
    
    plt.suptitle('Evaluation RMSE - Per Variable & Ensemble', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_detailed_by_test_time(df_results, save_path):
    """
    绘制每个测试时间点的详细 RMSE
    
    Args:
        df_results: eval_results.csv 的 DataFrame
        save_path: 输出图片路径
    """
    if len(df_results) < 1:
        print("No data to plot")
        return
    
    # 获取所有 episode
    episodes = sorted(df_results['Episode'].unique())
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    # 为每个 episode 使用不同颜色
    cmap = plt.cm.viridis
    colors = [cmap(i / max(len(episodes) - 1, 1)) for i in range(len(episodes))]
    
    for var_idx, var in enumerate(VARIABLES):
        ax = axes[var_idx]
        col_name = f'RMSE_{var}'
        
        if col_name not in df_results.columns:
            continue
        
        for ep_idx, ep in enumerate(episodes):
            ep_data = df_results[df_results['Episode'] == ep]
            test_times = range(len(ep_data))
            rmses = ep_data[col_name].values
            
            ax.plot(test_times, rmses, marker='o', markersize=4, linewidth=1.5,
                   alpha=0.7, color=colors[ep_idx], label=f'Ep {ep}')
        
        ax.set_xlabel('Test Time Index')
        ax.set_ylabel('RMSE')
        ax.set_title(f'Variable: {var}', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('RMSE by Test Time (per Episode)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_weights_heatmap(df_results, save_path):
    """
    绘制权重热力图
    """
    if len(df_results) < 1:
        print("No data to plot")
        return
    
    # 获取最后一个 episode 的平均权重
    last_ep = df_results['Episode'].max()
    last_data = df_results[df_results['Episode'] == last_ep]
    
    base_models = ['Pangu6', 'FuXi', 'FengWu', 'Aurora']
    weight_matrix = np.zeros((len(VARIABLES), len(base_models)))
    
    for var_idx, var in enumerate(VARIABLES):
        for model_idx, model in enumerate(base_models):
            col_name = f'Weight_{var}_{model}'
            if col_name in last_data.columns:
                weight_matrix[var_idx, model_idx] = last_data[col_name].mean()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(weight_matrix, cmap='YlOrRd', aspect='auto')
    
    # 添加颜色条
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Weight', rotation=-90, va="bottom")
    
    # 设置刻度
    ax.set_xticks(np.arange(len(base_models)))
    ax.set_yticks(np.arange(len(VARIABLES)))
    ax.set_xticklabels(base_models)
    ax.set_yticklabels(VARIABLES)
    
    # 添加数值标注
    for i in range(len(VARIABLES)):
        for j in range(len(base_models)):
            text = ax.text(j, i, f'{weight_matrix[i, j]:.3f}',
                          ha="center", va="center", color="black", fontsize=10)
    
    ax.set_title(f'Average Weights at Episode {last_ep}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Base Model')
    ax.set_ylabel('Variable')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Plot evaluation results')
    parser.add_argument('--input_dir', type=str, default=DEFAULT_INPUT_DIR,
                       help='Directory containing eval_results.csv and eval_summary.csv')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                       help='Directory to save plots')
    args = parser.parse_args()
    
    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print("📊 Evaluation Results Plotting Script")
    print("="*60)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print("="*60)
    
    # 读取数据
    summary_path = os.path.join(args.input_dir, "eval_summary.csv")
    results_path = os.path.join(args.input_dir, "eval_results.csv")
    
    df_summary = None
    df_results = None
    
    if os.path.exists(summary_path):
        df_summary = pd.read_csv(summary_path)
        print(f"✅ Loaded eval_summary.csv: {len(df_summary)} rows")
    else:
        print(f"⚠️ eval_summary.csv not found at {summary_path}")
    
    if os.path.exists(results_path):
        df_results = pd.read_csv(results_path)
        print(f"✅ Loaded eval_results.csv: {len(df_results)} rows")
    else:
        print(f"⚠️ eval_results.csv not found at {results_path}")
    
    print()
    
    # 生成图表
    if df_summary is not None and len(df_summary) > 0:
        print("📈 Generating plots from summary data...")
        
        # 1. 每个变量单独的 RMSE 图
        plot_eval_rmse_by_var(
            df_summary, 
            os.path.join(args.output_dir, "eval_rmse_by_var.png")
        )
        
        # 2. 所有变量对比图（双 y 轴）
        plot_eval_rmse_comparison(
            df_summary,
            os.path.join(args.output_dir, "eval_rmse_comparison.png")
        )
        
        # 3. 各变量 + Ensemble 的综合图
        plot_eval_rmse_with_ensemble(
            df_summary,
            os.path.join(args.output_dir, "eval_rmse_all.png")
        )
    
    if df_results is not None and len(df_results) > 0:
        print("📈 Generating plots from detailed results...")
        
        # 4. 按测试时间的详细图
        plot_detailed_by_test_time(
            df_results,
            os.path.join(args.output_dir, "eval_rmse_by_time.png")
        )
        
        # 5. 权重热力图
        plot_weights_heatmap(
            df_results,
            os.path.join(args.output_dir, "weights_heatmap.png")
        )
    
    print()
    print("="*60)
    print("✅ All plots generated successfully!")
    print(f"📁 Output directory: {args.output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
