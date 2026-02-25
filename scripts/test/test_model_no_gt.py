"""
改进的测试脚本：支持在没有ground truth的情况下进行预测

使用场景：
1. 有ground truth：使用当前预测的RMSE作为model_mses（原方式）
2. 无ground truth：使用历史平均MSE或零向量作为model_mses（新方式）
"""
import os
# Add project root to path
import sys
# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import torch
import numpy as np
from datetime import datetime, timedelta
import importlib

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.agent import DDPGAgent
from src.config import (
    BASE_MODELS, VARIABLES, FORECAST_LEAD_TIME_HOURS, 
    PREDICT_TIME, DEVICE, NUM_BASE_MODELS
)
from src.test_utils import initialize_model_mses, get_model_mses_from_predictions

# 配置
OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/eval_results"
MODEL_LOAD_DIR = "/data/work/wrm/project/weather-main/output_202602/models" 
ROUND_TO_LOAD = 10
device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

# 历史MSE数据（可以从训练日志或之前的测试结果中获取）
# 格式: (num_samples, NUM_BASE_MODELS)
# 例如: [[0.5, 0.6, 0.4, 0.7], [0.52, 0.58, 0.42, 0.68], ...]
HISTORICAL_MSES = None  # 如果为None，将使用其他策略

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
    arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
    forecast = np.stack(arrays, axis=2)
    
    if name != 'Aurora':
        forecast = forecast[:, :, :, :-1, :]
    return forecast

def get_ground_truth(data_source, start_time):
    """获取ground truth（仅在评估时使用）"""
    gt_list = []
    for i in range(PREDICT_TIME):
        t = start_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
        x, _ = data.fetch_data(
            data_source,
            np.array([t], dtype="datetime64[ns]"),
            VARIABLES,
            device=device,
        )
        gt_list.append(x.cpu().numpy())
    
    gt = np.concatenate(gt_list, axis=1)
    return gt[:, :, :, :-1, :]

def predict_with_rl_agent(
    start_time: datetime,
    has_ground_truth: bool = False,
    model_mses_strategy: str = "zeros"
):
    """
    使用RL Agent进行预测
    
    参数:
        start_time: 预测起始时间
        has_ground_truth: 是否有ground truth（用于评估）
        model_mses_strategy: model_mses初始化策略
            - "zeros": 使用零向量（和训练时reset一样）
            - "historical_mean": 使用历史平均MSE
            - "from_predictions": 从当前预测计算MSE（需要ground truth）
    
    返回:
        forecasts: 字典，包含各模型和集成预测
        weights: RL Agent分配的权重
        model_mses: 使用的model_mses值
    """
    data_source = data.WB2ERA5(cache=True)
    
    # 1. 加载RL Agent
    agent = DDPGAgent()
    try:
        agent.load(MODEL_LOAD_DIR, ROUND=ROUND_TO_LOAD)
        print(f"✅ Loaded RL Agent (Round {ROUND_TO_LOAD})")
    except Exception as e:
        print(f"❌ Failed to load RL Agent: {e}")
        return None, None, None
    
    # 2. 获取当前天气数据
    current_weather, _ = data.fetch_data(
        data_source,
        np.array([start_time], dtype="datetime64[ns]"),
        VARIABLES,
        device=device,
    )
    
    # 3. 运行所有基础模型预测
    module = importlib.import_module("earth2studio.models.px")
    all_forecasts = {}
    
    print("🚀 Running base models...")
    for name in BASE_MODELS:
        print(f"  - {name}...")
        model_class = getattr(module, name)
        pkg = model_class.load_default_package()
        model_inst = model_class.load_model(pkg).to(device)
        model_inst.eval()
        
        forecast = run_base_model_inference(name, model_inst, data_source, start_time)
        all_forecasts[name] = forecast
        
        del model_inst
        torch.cuda.empty_cache()
    
    # 4. 确定model_mses策略
    if has_ground_truth and model_mses_strategy == "from_predictions":
        # 策略1: 从当前预测计算MSE（需要ground truth）
        print("📊 Computing model_mses from current predictions...")
        gt = get_ground_truth(data_source, start_time)
        model_mses = get_model_mses_from_predictions(all_forecasts, gt)
        print(f"  Model MSEs: {dict(zip(BASE_MODELS, model_mses))}")
        
    elif model_mses_strategy == "historical_mean":
        # 策略2: 使用历史平均MSE
        print("📊 Using historical mean MSEs...")
        model_mses = initialize_model_mses(
            strategy="historical_mean",
            historical_mses=HISTORICAL_MSES
        )
        print(f"  Model MSEs: {dict(zip(BASE_MODELS, model_mses))}")
        
    else:
        # 策略3: 使用零向量（默认，和训练时reset一样）
        print("📊 Using zero MSEs (same as training reset)...")
        model_mses = initialize_model_mses(strategy="zeros")
        print(f"  Model MSEs: {dict(zip(BASE_MODELS, model_mses))}")
    
    # 5. 构建状态并获取RL Agent权重
    state = {
        'weather_data': current_weather,
        'model_mses': model_mses
    }
    
    weights = agent.select_action(state, add_noise=False)
    print(f"⚖️ RL Agent Weights: {dict(zip(BASE_MODELS, [f'{w:.4f}' for w in weights]))}")
    
    # 6. 执行加权集成
    ensemble_forecast = np.zeros_like(all_forecasts[BASE_MODELS[0]])
    for i, name in enumerate(BASE_MODELS):
        ensemble_forecast += weights[i] * all_forecasts[name]
    
    all_forecasts["RL_Ensemble"] = ensemble_forecast
    
    return all_forecasts, weights, model_mses

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test RL Agent for weather forecasting")
    parser.add_argument("--start_time", type=str, default="2022-01-18",
                       help="Start time for prediction (YYYY-MM-DD)")
    parser.add_argument("--has_gt", action="store_true",
                       help="Whether ground truth is available for evaluation")
    parser.add_argument("--mse_strategy", type=str, default="zeros",
                       choices=["zeros", "historical_mean", "from_predictions"],
                       help="Strategy for initializing model_mses")
    
    args = parser.parse_args()
    
    start_time = datetime.strptime(args.start_time, "%Y-%m-%d")
    
    print("=" * 60)
    print("RL Agent Weather Forecasting Test")
    print("=" * 60)
    print(f"Start Time: {start_time}")
    print(f"Has Ground Truth: {args.has_gt}")
    print(f"MSE Strategy: {args.mse_strategy}")
    print("=" * 60)
    
    forecasts, weights, model_mses = predict_with_rl_agent(
        start_time=start_time,
        has_ground_truth=args.has_gt,
        model_mses_strategy=args.mse_strategy
    )
    
    if forecasts is None:
        print("❌ Prediction failed")
        return
    
    print("\n✅ Prediction completed!")
    print(f"  Forecasts shape: {forecasts['RL_Ensemble'].shape}")
    print(f"  Weights: {dict(zip(BASE_MODELS, weights))}")
    
    # 如果有ground truth，计算评估指标
    if args.has_gt:
        print("\n📊 Computing evaluation metrics...")
        data_source = data.WB2ERA5(cache=True)
        gt = get_ground_truth(data_source, start_time)
        
        for name, forecast in forecasts.items():
            rmse = np.sqrt(np.mean((forecast - gt) ** 2))
            print(f"  {name}: RMSE = {rmse:.6f}")

if __name__ == "__main__":
    main()




