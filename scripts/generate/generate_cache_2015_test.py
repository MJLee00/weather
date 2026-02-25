#!/usr/bin/env python3
"""
2015年测试数据缓存生成脚本
- 生成2015年每月1号、10号、20号的缓存数据（共36个测试时间点）
- 包括天气数据（Ground Truth）和模型预测缓存
- 天气数据缓存覆盖所有需要的时间点（含6h/12h/18h间隔）
- 支持断点续传（自动跳过已缓存的数据）

使用方法:
    CUDA_VISIBLE_DEVICES=0 python generate_cache_2015_test.py
"""

import os
# Add project root to path
import sys
# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import numpy as np
import torch
from datetime import datetime, timedelta
import importlib
import time

import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

from src.config import (
    VARIABLES, BASE_MODELS,
    PREDICTION_CACHE_DIR, WEATHER_CACHE_DIR,
    FORECAST_LEAD_TIME_HOURS, PREDICT_TIME
)

from src.environment import (
    save_weather_cache, 
    save_prediction_cache,
)
from src.environment_cached import (
    load_cached_weather,
    load_cached_prediction,
    _get_cache_path,
    _get_weather_cache_path,
)

# ============================================================
# 配置
# ============================================================

# 2015年每月1号和15号作为测试时间点
TEST_TIMES_2015 = []
for month in range(1, 13):
    TEST_TIMES_2015.append(datetime(2015, month, 1))
    TEST_TIMES_2015.append(datetime(2015, month, 10))
    TEST_TIMES_2015.append(datetime(2015, month, 20))

GPU_ID = 0  # 使用的 GPU

# ============================================================
# 辅助函数
# ============================================================

def check_weather_cache_exists(date, variables):
    """检查天气数据缓存是否存在"""
    cache_path = _get_weather_cache_path(date, variables)
    return os.path.exists(cache_path)


def check_prediction_cache_exists(model_name, date):
    """检查预测缓存是否存在"""
    cache_path = _get_cache_path(model_name, date)
    return os.path.exists(cache_path)


def get_all_required_weather_times(test_times):
    """
    获取所有需要的天气数据时间点（仅保留00点整点数据）
    包括：测试时间点、历史时间点、以及预测未来时间点
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    all_weather_times = set()
    for test_time in test_times:
        # 历史时间点（用于计算 RL 权重）
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_weather_times.add(historical_time)
        
        # 历史预测的未来时间点（用于计算历史 RMSE）
        for i in range(PREDICT_TIME):
            future_time = historical_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            all_weather_times.add(future_time)
        
        # 当前测试时间点
        all_weather_times.add(test_time)
        
        # 当前预测的未来时间点（用于计算测试 RMSE）
        for i in range(PREDICT_TIME):
            future_time = test_time + timedelta(hours=FORECAST_LEAD_TIME_HOURS * (i + 1))
            all_weather_times.add(future_time)
    
    return sorted(all_weather_times)


def get_all_required_prediction_times(test_times):
    """
    获取所有需要的预测时间点
    包括：测试时间点和对应的历史时间点
    """
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    
    all_times = set()
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_times.add(historical_time)
        all_times.add(test_time)
    
    return sorted(all_times)


# ============================================================
# 天气数据缓存
# ============================================================

def cache_weather_data(weather_times, device="cuda:0"):
    """缓存所有需要的天气数据"""
    print("\n" + "="*60)
    print("📡 Caching weather data (Ground Truth)...")
    print(f"   Variables: {VARIABLES}")
    print("="*60)
    
    data_source = data.WB2ERA5(cache=True)
    
    # 统计需要缓存的时间点
    times_to_cache = []
    for t in weather_times:
        if not check_weather_cache_exists(t, VARIABLES):
            times_to_cache.append(t)
    
    if not times_to_cache:
        print(f"✅ All {len(weather_times)} weather data points already cached!")
        return
    
    print(f"📥 Need to cache {len(times_to_cache)}/{len(weather_times)} weather data points...")
    
    for i, t in enumerate(times_to_cache):
        max_retry = 10
        for retry in range(max_retry):
            try:
                weather, coords = data.fetch_data(
                    data_source,
                    np.array([t], dtype="datetime64[ns]"),
                    VARIABLES,
                    device=device,
                )
                save_weather_cache(t, VARIABLES, weather, coords)
                print(f"   [{i+1}/{len(times_to_cache)}] {t} ✅")
                break
            except Exception as e:
                print(f"   [{i+1}/{len(times_to_cache)}] {t} ⚠️ Retry {retry+1}/{max_retry}: {e}")
                time.sleep(5)
        else:
            print(f"   [{i+1}/{len(times_to_cache)}] {t} ❌ Failed after {max_retry} retries")
    
    print("✅ Weather data caching complete!")


# ============================================================
# 模型预测缓存
# ============================================================

def cache_model_predictions(prediction_times, device="cuda:0"):
    """缓存所有模型的预测结果"""
    print("\n" + "="*60)
    print("🤖 Caching model predictions...")
    print(f"   Models: {BASE_MODELS}")
    print(f"   Prediction times: {len(prediction_times)}")
    print("="*60)
    
    data_source = data.WB2ERA5(cache=True)
    
    for model_name in BASE_MODELS:
        # 检查哪些时间点需要缓存
        times_to_cache = []
        for t in prediction_times:
            if not check_prediction_cache_exists(model_name, t):
                times_to_cache.append(t)
        
        if not times_to_cache:
            print(f"\n✅ [{model_name}] All {len(prediction_times)} predictions already cached!")
            continue
        
        print(f"\n🔄 [{model_name}] Loading model...")
        print(f"   Need to process {len(times_to_cache)}/{len(prediction_times)} predictions")
        
        # 加载模型
        module = importlib.import_module("earth2studio.models.px")
        model_class = getattr(module, model_name)
        pkg = model_class.load_default_package()
        model = model_class.load_model(pkg).to(device)
        model.eval()
        
        # 处理每个时间点
        for i, t in enumerate(times_to_cache):
            try:
                with torch.no_grad():
                    io = ZarrBackend()
                    _io = run.deterministic(
                        [t],
                        PREDICT_TIME,
                        model,
                        data_source,
                        io,
                        device=device,
                    )
                    
                    # 提取变量
                    arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
                    forecast = np.stack(arrays, axis=2)
                    
                    if model_name != 'Aurora':
                        forecast = forecast[:, :, :, :-1, :]
                    
                    # 保存预测
                    save_prediction_cache(model_name, t, forecast)
                    print(f"   [{model_name}][{i+1}/{len(times_to_cache)}] {t} ✅")
                    
            except Exception as e:
                print(f"   [{model_name}][{i+1}/{len(times_to_cache)}] {t} ❌ {e}")
        
        # 清理模型
        del model
        torch.cuda.empty_cache()
        print(f"✅ [{model_name}] Prediction caching complete!")
    
    print("\n✅ All model predictions cached!")


# ============================================================
# 主函数
# ============================================================

def main():
    print("="*60)
    print("🌤️  2015 Test Data Cache Generator")
    print("="*60)
    print(f"📅 Test times: 2015年每月1号和15号 (共{len(TEST_TIMES_2015)}个时间点)")
    print(f"🤖 Models: {BASE_MODELS}")
    print(f"🔢 Variables: {VARIABLES}")
    print(f"🖥️  Using GPU: {GPU_ID}")
    print(f"⏱️  Forecast: {PREDICT_TIME} steps x {FORECAST_LEAD_TIME_HOURS}h = {PREDICT_TIME * FORECAST_LEAD_TIME_HOURS}h")
    print()
    print("📅 Test Times:")
    for i, t in enumerate(TEST_TIMES_2015):
        print(f"   {i+1:2d}. {t}")
    print("="*60)
    
    device = f"cuda:{GPU_ID}"
    
    # 1. 计算所有需要的天气数据时间点
    weather_times = get_all_required_weather_times(TEST_TIMES_2015)
    print(f"\n📆 Total weather data points needed: {len(weather_times)}")
    
    # 2. 计算所有需要的预测时间点
    prediction_times = get_all_required_prediction_times(TEST_TIMES_2015)
    print(f"📆 Total prediction points needed: {len(prediction_times)}")
    
    # 3. 缓存天气数据
    cache_weather_data(weather_times, device=device)
    
    # 4. 缓存模型预测
    cache_model_predictions(prediction_times, device=device)
    
    print("\n" + "="*60)
    print("🎉 All done!")
    print("="*60)


if __name__ == "__main__":
    main()

