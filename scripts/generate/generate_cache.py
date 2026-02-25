#!/usr/bin/env python3
"""
高效缓存生成脚本
- 2022年全年数据（每天一个时间点）
- 模型串行推理（避免 asyncio/CUDA 冲突）
- 自动跳过已缓存的数据
- 支持断点续传

注意：由于 earth2studio/zarr 使用 asyncio，多进程/多线程会导致问题，
因此采用串行执行，依靠缓存机制加速后续运行。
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
    FULL_PREDICTION_CACHE_DIR, SAVE_FULL_PREDICTION
)

# 固定缓存时间步数为4（每个时间点预测后4个6小时时间步 = 24小时）
# 如需更长预测，应拆分到多个连续时间点
CACHE_PREDICT_TIME = 4
from src.environment import (
    save_weather_cache, load_cached_weather,
    save_prediction_cache, load_cached_prediction,
    save_full_prediction_cache,
    cache_all_model_vars, check_vars_cached, load_cached_var, save_cached_var
)

# 导入各模型需要的变量列表
from earth2studio.models.px.pangu import VARIABLES as PANGU_VARIABLES
from earth2studio.models.px.fuxi import VARIABLES as FUXI_VARIABLES
from earth2studio.models.px.fengwu import VARIABLES as FENGWU_VARIABLES
from earth2studio.models.px.aurora import VARIABLES as AURORA_VARIABLES

# 模型变量映射
MODEL_VARIABLES = {
 #   "Pangu6": list(PANGU_VARIABLES),
 #   "FuXi": list(FUXI_VARIABLES),
    "FengWu": list(FENGWU_VARIABLES),
    "Aurora": list(AURORA_VARIABLES),
}

# 所有模型需要的变量的并集（转换为列表避免元组相加问题）
ALL_MODEL_VARIABLES = sorted(list(set(
  #  list(PANGU_VARIABLES) + list(FUXI_VARIABLES) + 
    list(FENGWU_VARIABLES) + list(AURORA_VARIABLES)
)))

# ============================================================
# 配置
# ============================================================
START_DATE = datetime(2022, 1, 1)  # 扩展到2021年12月31日，用于2022年1月的历史数据
END_DATE = datetime(2022, 12, 31)  # 不包含
GPU_ID = 0  # 只使用 GPU 0
CACHE_INTERVAL_HOURS = 6  # 缓存间隔：每6小时缓存一次（0点、6点、12点、18点）

# ============================================================
# 辅助函数
# ============================================================

def get_all_dates(start_date, end_date, interval_hours=CACHE_INTERVAL_HOURS):
    """生成日期时间列表（包含每天多个时间点）
    
    Args:
        start_date: 起始日期
        end_date: 结束日期（不包含）
        interval_hours: 时间间隔（小时），默认为 CACHE_INTERVAL_HOURS (6小时)
                       设为 24 则只缓存每天 00:00
    
    Returns:
        日期时间列表，例如 interval_hours=6 时会生成 00:00, 06:00, 12:00, 18:00
    """
    dates = []
    current = start_date
    while current < end_date:
        dates.append(current)
        current += timedelta(hours=interval_hours)
    return dates


def check_cache_exists(model_name, date):
    """检查缓存是否存在"""
    from src.environment import _get_cache_path

    cache_path = _get_cache_path(model_name, date)
    return os.path.exists(cache_path)


def check_weather_cache_exists(date):
    """检查天气数据缓存是否存在"""
    cached, _ = load_cached_weather(date, VARIABLES)
    return cached is not None


def check_full_cache_exists(model_name, date):
    """检查完整预测缓存是否存在"""
    time_str = date.strftime("%Y%m%d_%H%M%S")
    meta_path = os.path.join(FULL_PREDICTION_CACHE_DIR, model_name, time_str, "_meta.txt")
    return os.path.exists(meta_path)
    


# ============================================================
# 天气数据缓存
# ============================================================

def cache_weather_data(dates, device="cuda:0"):
    """缓存所有日期的天气数据（4变量用于评估）"""
    print("\n" + "="*60)
    print("📡 Caching weather data (4 variables for evaluation)...")
    print("="*60)
    
    data_source = data.WB2ERA5(cache=True)
    
    # 统计需要缓存的日期
    dates_to_cache = []
    for date in dates:
        # 需要缓存当天和未来 CACHE_PREDICT_TIME 个时间步的数据（固定4步=24小时）
        for i in range(CACHE_PREDICT_TIME + 1):
            t = date + timedelta(hours=6 * i)
            if not check_weather_cache_exists(t):
                dates_to_cache.append(t)
    
    dates_to_cache = sorted(set(dates_to_cache))
    
    if not dates_to_cache:
        print("✅ All weather data (4 vars) already cached!")
        return
    
    print(f"📥 Need to cache {len(dates_to_cache)} weather data points...")
    
    for i, t in enumerate(dates_to_cache):
        try:
            weather, coords = data.fetch_data(
                data_source,
                np.array([t], dtype="datetime64[ns]"),
                VARIABLES,
                device=device,
            )
            save_weather_cache(t, VARIABLES, weather, coords)
            print(f"   [{i+1}/{len(dates_to_cache)}] {t}")
        except Exception as e:
            print(f"   ⚠️ Failed to cache {t}: {e}")
            time.sleep(5)
    
    print("✅ Weather data (4 vars) caching complete!")


def cache_model_input_vars(dates, device="cuda:0"):
    """
    缓存模型推理所需的所有变量（69+个变量）
    
    目录结构: weather_cache/by_var/{time_str}/{variable}.npy
    """
    print("\n" + "="*60)
    print("📡 Caching model input variables (all vars for inference)...")
    print(f"   Total unique variables: {len(ALL_MODEL_VARIABLES)}")
    print("="*60)
    
    data_source = data.WB2ERA5(cache=True)
    
    # 统计需要缓存的 (日期, 变量) 对
    tasks = []
    for date in dates:
        if not check_vars_cached(date, ALL_MODEL_VARIABLES):
            tasks.append(date)
    
    if not tasks:
        print("✅ All model input variables already cached!")
        return
    
    print(f"📥 Need to cache vars for {len(tasks)} dates...")
    
    for i, t in enumerate(tasks):
        try:
            # 检查哪些变量需要缓存
            vars_to_cache = [v for v in ALL_MODEL_VARIABLES if load_cached_var(t, v) is None]
            
            if not vars_to_cache:
                print(f"   [{i+1}/{len(tasks)}] {t} ✅ (already cached)")
                continue
            
            print(f"   [{i+1}/{len(tasks)}] {t} - caching {len(vars_to_cache)} vars...")
            
            # 分批获取（避免内存问题）
            batch_size = 20
            for j in range(0, len(vars_to_cache), batch_size):
                batch_vars = vars_to_cache[j:j+batch_size]
                
                weather, coords = data.fetch_data(
                    data_source,
                    np.array([t], dtype="datetime64[ns]"),
                    batch_vars,
                    device=device,
                )
                
                # 保存每个变量
                weather_np = weather.cpu().numpy()
                
                # 检查返回的数据形状
                if weather_np.shape[1] != len(batch_vars):
                    print(f"      ⚠️ Shape mismatch: got {weather_np.shape}, expected {len(batch_vars)} vars")
                    print(f"         batch_vars: {batch_vars}")
                    # 如果只有一个变量，可能是广播问题，跳过
                    if weather_np.shape[1] == 1 and len(batch_vars) > 1:
                        print(f"         Trying one-by-one...")
                        for var in batch_vars:
                            try:
                                single_weather, _ = data.fetch_data(
                                    data_source,
                                    np.array([t], dtype="datetime64[ns]"),
                                    [var],
                                    device=device,
                                )
                                var_data = single_weather.cpu().numpy()[:, 0, :, :]
                                save_cached_var(t, var, var_data)
                                del single_weather
                            except Exception as ve:
                                print(f"         Failed to cache var {var}: {ve}")
                        del weather
                        torch.cuda.empty_cache()
                        continue
                
                for k, var in enumerate(batch_vars):
                    if k < weather_np.shape[1]:
                        var_data = weather_np[:, k, :, :]  # [B, H, W]
                        save_cached_var(t, var, var_data)
                    else:
                        print(f"      ⚠️ Skipping var {var}: index {k} out of bounds")
                
                # 释放显存
                del weather
                torch.cuda.empty_cache()
            
            print(f"   [{i+1}/{len(tasks)}] {t} ✅")
            
        except Exception as e:
            print(f"   [{i+1}/{len(tasks)}] {t} ❌ {e}")
            time.sleep(5)
    
    print("✅ Model input variables caching complete!")


# ============================================================
# 模型预测缓存（单模型）
# ============================================================

def run_model_on_dates(model_name, dates, gpu_idx, data_source):
    """在指定 GPU 上运行单个模型的所有日期预测"""
    device = torch.device(f"cuda:{gpu_idx}")
    
    # 过滤已缓存的日期
    dates_to_run = [d for d in dates if not check_cache_exists(model_name, d)]
    
    if not dates_to_run:
        print(f"✅ [{model_name}] All dates already cached on GPU {gpu_idx}")
        return model_name, len(dates), 0
    
    print(f"🔄 [{model_name}] Loading model on GPU {gpu_idx}...")
    print(f"   Need to process {len(dates_to_run)}/{len(dates)} dates")
    
    # 加载模型
    module = importlib.import_module("earth2studio.models.px")
    model_class = getattr(module, model_name)
    pkg = model_class.load_default_package()
    model = model_class.load_model(pkg).to(device)
    model.eval()
    
    processed = 0
    for i, date in enumerate(dates_to_run):
        try:
            with torch.no_grad():
                io = ZarrBackend()
                _io = run.deterministic(
                    [date],
                    CACHE_PREDICT_TIME,  # 固定4个时间步
                    model,
                    data_source,
                    io,
                    device=device,
                )
                
                # 提取当前实验所需的变量
                arrays = [_io[v][:, 1:, :, :] for v in VARIABLES]
                forecast = np.stack(arrays, axis=2)
                
                if model_name != 'Aurora':
                    forecast = forecast[:, :, :, :-1, :]
                
                # 保存完整预测
                if SAVE_FULL_PREDICTION:
                    save_full_prediction_cache(model_name, date, _io)
                
                # 保存 4 变量预测
                save_prediction_cache(model_name, date, forecast)
                
                processed += 1
                print(f"   [{model_name}][{i+1}/{len(dates_to_run)}] {date} ✅")
                
        except Exception as e:
            print(f"   [{model_name}][{i+1}/{len(dates_to_run)}] {date} ❌ {e}")
    
    # 清理
    del model
    torch.cuda.empty_cache()
    
    return model_name, len(dates), processed


# ============================================================
# 串行缓存策略（避免 asyncio/CUDA 冲突）
# ============================================================

def run_sequential_caching(dates):
    """
    串行缓存策略：
    - 所有模型都在 GPU 0 上串行执行
    - 一个模型处理完所有日期后，再处理下一个模型
    - 简单可靠，避免 asyncio/CUDA 冲突
    - 依靠缓存机制，后续运行会很快（跳过已缓存的日期）
    """
    print("\n" + "="*60)
    print("🚀 Starting sequential model inference...")
    print(f"   Models: {BASE_MODELS}")
    print(f"   Dates: {len(dates)} ({dates[0]} to {dates[-1]})")
    print(f"   GPU: {GPU_ID}")
    print("="*60 + "\n")
    
    data_source = data.WB2ERA5(cache=True)
    
    start_time = time.time()
    all_results = []
    
    # 串行处理每个模型，都使用 GPU 0
    for model_name in BASE_MODELS:
        result = run_model_on_dates(model_name, dates, GPU_ID, data_source)
        all_results.append(result)
        print()  # 模型之间空一行
    
    elapsed = time.time() - start_time
    
    # 统计结果
    print("\n" + "="*60)
    print("📊 Summary:")
    print("="*60)
    total_processed = 0
    for model_name, total, processed in all_results:
        print(f"   {model_name}: {processed}/{total} dates processed")
        total_processed += processed
    
    print(f"\n⏱️  Total time: {elapsed/60:.1f} minutes")
    if total_processed > 0:
        print(f"📈 Average: {elapsed/total_processed:.1f} sec/prediction")
    print("="*60)


# ============================================================
# 主函数
# ============================================================

def main():
    print("="*60)
    print("🌤️  Weather Prediction Cache Generator")
    print("="*60)
    print(f"📅 Date range: {START_DATE.date()} to {END_DATE.date()}")
    print(f"🤖 Models: {BASE_MODELS}")
    print(f"🔢 Eval Variables (4): {VARIABLES}")
    print(f"🔢 Model Input Variables: {len(ALL_MODEL_VARIABLES)} unique vars")
    print(f"🖥️  Using GPU: {GPU_ID}")
    print()
    print("📁 Cache Structure:")
    print(f"   4-var predictions:    {PREDICTION_CACHE_DIR}/{{model}}/{{time}}.npy")
    print(f"   Full predictions:     {FULL_PREDICTION_CACHE_DIR}/{{model}}/{{time}}/{{var}}.npy")
    print(f"   Weather GT (4var):    {WEATHER_CACHE_DIR}/{{vars}}/{{time}}.npz")
    print(f"   Model input by var:   {WEATHER_CACHE_DIR}/by_var/{{time}}/{{var}}.npy")
    print(f"   SAVE_FULL_PREDICTION: {SAVE_FULL_PREDICTION}")
    print("="*60)
    
    # 生成所有日期（每 CACHE_INTERVAL_HOURS 小时一个时间点）
    dates = get_all_dates(START_DATE, END_DATE, interval_hours=CACHE_INTERVAL_HOURS)
    print(f"\n📆 Total time points to process: {len(dates)} (every {CACHE_INTERVAL_HOURS}h)")
    
    # 1. 先缓存天气数据（4变量，用于评估）
   # cache_weather_data(dates, device=f"cuda:{GPU_ID}")  # 跳过，已有缓存
    
    # 2. 缓存模型输入变量（所有变量，用于推理加速）
    cache_model_input_vars(dates, device=f"cuda:{GPU_ID}")  # 跳过，模型推理时会自动下载
    
    # 3. 串行缓存模型预测（只运行这一步来补充缺失的预测缓存）
    run_sequential_caching(dates)
    
    print("\n🎉 All done!")


if __name__ == "__main__":
    main()
