#!/usr/bin/env python3
"""
生成 2020 年每月 1 号的天气数据缓存（用于测试）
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
import time

import earth2studio.data as data

from src.config import WEATHER_CACHE_DIR
from src.environment import save_cached_var, load_cached_var

# 导入所有模型需要的变量
from earth2studio.models.px.pangu import VARIABLES as PANGU_VARIABLES
from earth2studio.models.px.fuxi import VARIABLES as FUXI_VARIABLES
from earth2studio.models.px.fengwu import VARIABLES as FENGWU_VARIABLES
from earth2studio.models.px.aurora import VARIABLES as AURORA_VARIABLES

# 所有模型需要的变量的并集
ALL_MODEL_VARIABLES = sorted(list(set(
    list(PANGU_VARIABLES) + list(FUXI_VARIABLES) + 
    list(FENGWU_VARIABLES) + list(AURORA_VARIABLES)
)))

# 2020 年每月 1 号的日期（00:00 和 06:00 两个时间点，支持 lead_hours=6 的评估）
TEST_DATES = [
    # 1月
    datetime(2020, 1, 1, 0, 0, 0),
    datetime(2020, 1, 1, 6, 0, 0),
    # 2月
    datetime(2020, 2, 1, 0, 0, 0),
    datetime(2020, 2, 1, 6, 0, 0),
    # 3月
    datetime(2020, 3, 1, 0, 0, 0),
    datetime(2020, 3, 1, 6, 0, 0),
    # 4月
    datetime(2020, 4, 1, 0, 0, 0),
    datetime(2020, 4, 1, 6, 0, 0),
    # 5月
    datetime(2020, 5, 1, 0, 0, 0),
    datetime(2020, 5, 1, 6, 0, 0),
    # 6月
    datetime(2020, 6, 1, 0, 0, 0),
    datetime(2020, 6, 1, 6, 0, 0),
    # 7月
    datetime(2020, 7, 1, 0, 0, 0),
    datetime(2020, 7, 1, 6, 0, 0),
    # 8月
    datetime(2020, 8, 1, 0, 0, 0),
    datetime(2020, 8, 1, 6, 0, 0),
    # 9月
    datetime(2020, 9, 1, 0, 0, 0),
    datetime(2020, 9, 1, 6, 0, 0),
    # 10月
    datetime(2020, 10, 1, 0, 0, 0),
    datetime(2020, 10, 1, 6, 0, 0),
    # 11月
    datetime(2020, 11, 1, 0, 0, 0),
    datetime(2020, 11, 1, 6, 0, 0),
    # 12月
    datetime(2020, 12, 1, 0, 0, 0),
    datetime(2020, 12, 1, 6, 0, 0),
]

GPU_ID = 0


def cache_model_input_vars(dates, device="cuda:0"):
    """缓存模型推理所需的所有变量"""
    print("\n" + "="*60)
    print("📡 Caching 2020 test data (12 months x 1st day)...")
    print(f"   Total unique variables: {len(ALL_MODEL_VARIABLES)}")
    print(f"   Dates: {[d.strftime('%Y-%m-%d') for d in dates]}")
    print("="*60)
    
    data_source = data.WB2ERA5(cache=True)
    
    for i, t in enumerate(dates):
        try:
            # 检查哪些变量需要缓存
            vars_to_cache = [v for v in ALL_MODEL_VARIABLES if load_cached_var(t, v) is None]
            
            if not vars_to_cache:
                print(f"   [{i+1}/{len(dates)}] {t.strftime('%Y-%m-%d')} ✅ (already cached)")
                continue
            
            print(f"   [{i+1}/{len(dates)}] {t.strftime('%Y-%m-%d')} - caching {len(vars_to_cache)} vars...")
            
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
                
                if weather_np.shape[1] != len(batch_vars):
                    # 逐个获取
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
                        var_data = weather_np[:, k, :, :]
                        save_cached_var(t, var, var_data)
                
                del weather
                torch.cuda.empty_cache()
            
            print(f"   [{i+1}/{len(dates)}] {t.strftime('%Y-%m-%d')} ✅")
            
        except Exception as e:
            print(f"   [{i+1}/{len(dates)}] {t.strftime('%Y-%m-%d')} ❌ {e}")
            import traceback
            traceback.print_exc()
            time.sleep(5)
    
    print("\n✅ 2020 test data caching complete!")


def main():
    print("="*60)
    print("🌤️  2020 Test Data Cache Generator")
    print("="*60)
    print(f"📅 Dates: 2020 每月 1 号 (12 个月份 x 2 个时间点 = 24 个日期)")
    print(f"🔢 Variables: {len(ALL_MODEL_VARIABLES)} unique vars")
    print(f"🖥️  Using GPU: {GPU_ID}")
    print(f"📁 Output: {WEATHER_CACHE_DIR}/by_var/")
    print("="*60)
    
    cache_model_input_vars(TEST_DATES, device=f"cuda:{GPU_ID}")
    
    print("\n🎉 Done!")


if __name__ == "__main__":
    main()
