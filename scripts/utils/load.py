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

# 核心库导入
import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

# 导入自定义组件（请确保路径正确）
from src.agent import DDPGAgent
from src.config import (
    BASE_MODELS, VARIABLES, FORECAST_LEAD_TIME_HOURS, 
    PREDICT_TIME, DEVICE, NUM_BASE_MODELS
)

# ------------------------------------------------------------
# 路径与全局配置
# ------------------------------------------------------------
OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/eval_results"
MODEL_LOAD_DIR = "/data/work/wrm/project/weather-main/output_202602/models" 
ROUND_TO_LOAD = 228
LEAD_HOURS = [FORECAST_LEAD_TIME_HOURS * (i + 1) for i in range(PREDICT_TIME)]

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# 核心辅助函数
# ------------------------------------------------------------

def get_ground_truth(data_source, start_time):
    """获取所有提前期的地面真值 [T, V, H, W]"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = data.fetch_data(
            data_source,
            np.array([t], dtype="datetime64[ns]"),
            VARIABLES,
            device=device,
        )
        # 裁剪经度以匹配模型输出 (360 -> 359)
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]

def run_base_model_inference(name, model, data_source, start_time):
    """运行单个基础模型的推理"""
    io = ZarrBackend()
    _io = run.deterministic(
        [start_time],
        PREDICT_TIME,
        model,
        data_source,
        io,
        device=device,
    )
    # 提取变量并拼接: [T, V, H, W]
    arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
    forecast = np.stack(arrays, axis=2)
    
    # 维度对齐逻辑：非 Aurora 模型通常需要裁剪经度
    if name != 'Aurora':
        forecast = forecast[:, :, :, :-1, :]
    return forecast

# ------------------------------------------------------------
# 绘图与保存函数
# ------------------------------------------------------------

def plot_combined_results(all_forecasts, gt):
    """将所有模型绘制在同一张图的子图中进行对比"""
    num_vars = len(VARIABLES)
    cols = 2
    rows = (num_vars + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    
    # 防止只有 1 个变量时 axes 不是数组
    if num_vars == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for v_idx, var in enumerate(VARIABLES):
        ax = axes[v_idx]
        for name, forecast in all_forecasts.items():
            rmses = []
            for t_idx in range(len(LEAD_HOURS)): # 使用 LEAD_HOURS 长度确保匹配
                # 计算每个时间步的 RMSE
                # 注意：确保你的 forecast 形状是 [batch, time, variable]
                rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                rmses.append(rmse)
            
            # 样式设置
            if name == "RL_Ensemble":
                ax.plot(LEAD_HOURS, rmses, label=name, marker='s', linewidth=3, color='black', zorder=10)
            else:
                ax.plot(LEAD_HOURS, rmses, label=name, marker='o', alpha=0.7, linestyle='--')

        ax.set_title(f"Variable: {var} (RMSE Comparison)", fontsize=14)
        ax.set_xlabel("Lead Time (Hours)")
        ax.set_ylabel("RMSE")
        
        # --- 关键优化：强制设置横坐标刻度 ---
        ax.set_xticks(LEAD_HOURS) 
        ax.set_xlim(min(LEAD_HOURS) - 2, max(LEAD_HOURS) + 2) # 留一点边距美观
        
        ax.legend()
        ax.grid(True, which='both', linestyle=':', alpha=0.5)

    # 删除多余子图
    for i in range(num_vars, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "combined_evaluation_plot.png")
    plt.savefig(save_path, dpi=300)
    plt.close() # 及时关闭释放内存
    print(f"📊 Comparison plot saved to {save_path}")

def save_combined_csv(all_forecasts, gt):
    """将所有模型的结果保存到同一个 CSV 文件"""
    csv_path = os.path.join(OUTPUT_DIR, "detailed_metrics_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model_Name", "Lead_Hour", "Variable", "RMSE"])
        
        for name, forecast in all_forecasts.items():
            for t_idx, lead in enumerate(LEAD_HOURS):
                for v_idx, var in enumerate(VARIABLES):
                    rmse = np.sqrt(np.mean((forecast[0][t_idx, v_idx] - gt[0][t_idx, v_idx])**2))
                    writer.writerow([name, lead, var, f"{rmse:.6f}"])
    print(f"📄 CSV report saved to {csv_path}")

# ------------------------------------------------------------
# 主程序
# ------------------------------------------------------------

def main():
    for step in range(31):
        start_time = datetime(2022, 1, 1)
        data_source = data.WB2ERA5(cache=True)
        for i in range(4):
            t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            # 2. 获取初始观测 (State)
            current_weather, _ = data.fetch_data(
                data_source,
                np.array([t], dtype="datetime64[ns]"),
                VARIABLES,
                device=device,
            )
        start_time = t
if __name__ == "__main__":
    main()