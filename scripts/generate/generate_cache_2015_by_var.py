#!/usr/bin/env python3
"""
2015年测试数据 by_var 缓存生成脚本
- 缓存模型推理所需的所有变量（69+个变量）到 weather_cache/by_var/
- 时间点包含预测时间点的 00:00 和 06:00（共144个）
- 支持断点续传（自动跳过已缓存的数据）

使用方法:
    CUDA_VISIBLE_DEVICES=0 python generate_cache_2015_by_var.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from datetime import datetime, timedelta
import time

import earth2studio.data as data

from src.config import (
    WEATHER_CACHE_DIR,
    FORECAST_LEAD_TIME_HOURS, PREDICT_TIME
)
from src.environment import save_cached_var, load_cached_var

from earth2studio.models.px.pangu import VARIABLES as PANGU_VARIABLES
from earth2studio.models.px.fuxi import VARIABLES as FUXI_VARIABLES
from earth2studio.models.px.fengwu import VARIABLES as FENGWU_VARIABLES
from earth2studio.models.px.aurora import VARIABLES as AURORA_VARIABLES

ALL_MODEL_VARIABLES = sorted(list(set(
    list(PANGU_VARIABLES) + list(FUXI_VARIABLES) +
    list(FENGWU_VARIABLES) + list(AURORA_VARIABLES)
)))

# ============================================================
# 配置
# ============================================================

TEST_TIMES_2015 = []
for month in range(1, 13):
    TEST_TIMES_2015.append(datetime(2015, month, 1))
    TEST_TIMES_2015.append(datetime(2015, month, 10))
    TEST_TIMES_2015.append(datetime(2015, month, 20))

GPU_ID = 0


def get_all_required_prediction_times(test_times):
    """获取所有需要模型推理的时间点（test + historical），含00:00和06:00"""
    TOTAL_LEAD_HOURS = FORECAST_LEAD_TIME_HOURS * PREDICT_TIME
    all_times = set()
    for test_time in test_times:
        historical_time = test_time - timedelta(hours=TOTAL_LEAD_HOURS)
        all_times.add(historical_time)
        all_times.add(test_time)

    base_times = sorted(all_times)
    with_06 = set(base_times)
    for t in base_times:
        with_06.add(t.replace(hour=6))
    return sorted(with_06)


# ============================================================
# 缓存函数
# ============================================================

def cache_model_input_vars(dates, device="cuda:0"):
    """缓存模型推理所需的所有变量"""
    print("\n" + "="*60)
    print("📡 Caching 2015 by_var data...")
    print(f"   Total unique variables: {len(ALL_MODEL_VARIABLES)}")
    print(f"   Total dates: {len(dates)}")
    print("="*60)

    data_source = data.WB2ERA5(cache=True)

    for i, t in enumerate(dates):
        try:
            vars_to_cache = [v for v in ALL_MODEL_VARIABLES if load_cached_var(t, v) is None]

            if not vars_to_cache:
                print(f"   [{i+1}/{len(dates)}] {t} ✅ (already cached)")
                continue

            print(f"   [{i+1}/{len(dates)}] {t} - caching {len(vars_to_cache)} vars...")

            batch_size = 20
            for j in range(0, len(vars_to_cache), batch_size):
                batch_vars = vars_to_cache[j:j+batch_size]

                max_retry = 5
                for retry in range(max_retry):
                    try:
                        weather, coords = data.fetch_data(
                            data_source,
                            np.array([t], dtype="datetime64[ns]"),
                            batch_vars,
                            device=device,
                        )

                        weather_np = weather.cpu().numpy()

                        if weather_np.shape[1] != len(batch_vars):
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
                        else:
                            for k, var in enumerate(batch_vars):
                                if k < weather_np.shape[1]:
                                    var_data = weather_np[:, k, :, :]
                                    save_cached_var(t, var, var_data)
                            del weather
                            torch.cuda.empty_cache()

                        break
                    except Exception as e:
                        print(f"      ⚠️ Batch retry {retry+1}/{max_retry}: {e}")
                        time.sleep(5)
                else:
                    print(f"      ❌ Batch failed after {max_retry} retries")

            print(f"   [{i+1}/{len(dates)}] {t} ✅")

        except Exception as e:
            print(f"   [{i+1}/{len(dates)}] {t} ❌ {e}")
            import traceback
            traceback.print_exc()
            time.sleep(5)

    print("\n✅ 2015 by_var caching complete!")


def main():
    prediction_times = get_all_required_prediction_times(TEST_TIMES_2015)

    print("="*60)
    print("🌤️  2015 Test Data by_var Cache Generator")
    print("="*60)
    print(f"📅 Test times: {len(TEST_TIMES_2015)} 个测试时间点")
    print(f"📅 Prediction times (test + historical): {len(prediction_times)} 个")
    print(f"🔢 Variables: {len(ALL_MODEL_VARIABLES)} unique vars")
    print(f"🖥️  Using GPU: {GPU_ID}")
    print(f"📁 Output: {WEATHER_CACHE_DIR}/by_var/")
    print("="*60)

    cache_model_input_vars(prediction_times, device=f"cuda:{GPU_ID}")

    print("\n🎉 Done!")


if __name__ == "__main__":
    main()
