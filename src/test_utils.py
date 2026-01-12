"""
测试工具函数：处理测试时model_mses的初始化问题
"""
import numpy as np
from typing import Optional, Dict, List
from src.config import NUM_BASE_MODELS

def initialize_model_mses(
    strategy: str = "zeros",
    historical_mses: Optional[np.ndarray] = None,
    default_value: float = 0.0
) -> np.ndarray:
    """
    初始化模型MSE值，用于测试时没有历史MSE的情况
    
    参数:
        strategy: 初始化策略
            - "zeros": 使用零向量（和训练时reset一样）
            - "historical_mean": 使用历史平均MSE
            - "default": 使用默认值
            - "uniform": 使用均匀分布的小值（模拟所有模型性能相近）
        historical_mses: 历史MSE值，形状为 (num_samples, NUM_BASE_MODELS)
        default_value: 默认值（当strategy="default"时使用）
    
    返回:
        model_mses: 形状为 (NUM_BASE_MODELS,) 的numpy数组
    """
    if strategy == "zeros":
        # 策略1: 使用零向量（和训练时reset一样）
        # 优点: 与训练时一致，Agent已经见过这种情况
        # 缺点: 没有利用历史信息
        return np.zeros(NUM_BASE_MODELS, dtype=np.float32)
    
    elif strategy == "historical_mean":
        # 策略2: 使用历史平均MSE
        # 优点: 利用历史信息，更准确
        # 缺点: 需要历史数据
        if historical_mses is None or len(historical_mses) == 0:
            print("⚠️ Warning: No historical MSEs provided, falling back to zeros")
            return np.zeros(NUM_BASE_MODELS, dtype=np.float32)
        
        return np.mean(historical_mses, axis=0).astype(np.float32)
    
    elif strategy == "default":
        # 策略3: 使用默认值
        # 适用于已知模型的大致性能范围
        return np.full(NUM_BASE_MODELS, default_value, dtype=np.float32)
    
    elif strategy == "uniform":
        # 策略4: 使用均匀分布的小值
        # 模拟所有模型性能相近的情况
        return np.full(NUM_BASE_MODELS, 0.1, dtype=np.float32)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def warm_up_models(
    env,
    num_warm_up_steps: int = 3,
    start_time: Optional = None
) -> np.ndarray:
    """
    预热阶段：运行几个预测步骤来收集真实的MSE值
    
    参数:
        env: WeatherEnv环境实例
        num_warm_up_steps: 预热步数
        start_time: 起始时间（如果为None，使用env.current_time）
    
    返回:
        average_mses: 平均MSE值，形状为 (NUM_BASE_MODELS,)
    """
    if start_time is not None:
        env.current_time = start_time
    
    collected_mses = []
    
    # 使用均匀权重进行预热
    uniform_action = np.ones(NUM_BASE_MODELS) / NUM_BASE_MODELS
    
    print(f"🔥 Warming up models for {num_warm_up_steps} steps...")
    
    for step in range(num_warm_up_steps):
        state, _ = env.reset() if step == 0 else (state, {})
        _, _, _, _, info = env.step(uniform_action)
        
        # 收集MSE值
        if 'individual_mses' in info:
            collected_mses.append(info['individual_mses'])
            print(f"  Step {step+1}/{num_warm_up_steps}: MSEs = {info['individual_mses']}")
    
    if len(collected_mses) > 0:
        average_mses = np.mean(collected_mses, axis=0)
        print(f"✅ Warm-up complete. Average MSEs: {average_mses}")
        return average_mses.astype(np.float32)
    else:
        print("⚠️ Warning: No MSEs collected during warm-up, using zeros")
        return np.zeros(NUM_BASE_MODELS, dtype=np.float32)


def get_model_mses_from_predictions(
    forecasts: Dict[str, np.ndarray],
    ground_truth: np.ndarray
) -> np.ndarray:
    """
    从预测结果和真实值计算MSE
    
    参数:
        forecasts: 字典，键为模型名，值为预测结果
        ground_truth: 真实值
    
    返回:
        model_mses: 每个模型的MSE值
    """
    from sklearn.metrics import mean_squared_error
    
    model_mses = []
    model_order = list(forecasts.keys())
    
    for name in model_order:
        forecast = forecasts[name]
        # 展平计算MSE
        mse = mean_squared_error(
            ground_truth.flatten(),
            forecast.flatten()
        )
        model_mses.append(mse)
    
    return np.array(model_mses, dtype=np.float32)

