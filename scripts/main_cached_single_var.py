#!/usr/bin/env python
# main_cached_single_var.py
"""
单变量缓存版本的主入口文件 - 2022年全年训练，2015年1月测试

此版本:
1. 不加载预训练模型，直接使用已缓存的预测结果
2. 只训练单个气象变量的权重组合

配置:
    - 训练数据: 2022年1月1日 - 2022年12月31日
    - 测试数据: 2015年每月1号和15号 (24个时间点)
    - Batch Size: 64

使用方法:
    # 训练单个变量
    python main_cached_single_var.py --variable t850
    python main_cached_single_var.py -v z500
    python main_cached_single_var.py -v v925
    python main_cached_single_var.py -v u850

可选变量:
    t850, z500, v925, u850

前提条件:
    1. 确保 predictions_cache/ 目录中已存在所有模型的预测缓存
    2. 确保 weather_cache/ 目录中已存在所有需要的天气数据缓存
"""
import sys
import argparse

from src.training.train_cached_single_var import train_single_variable
from src.config import VARIABLES


def main():
    parser = argparse.ArgumentParser(
        description="Single Variable Weather Model Training (Cached Version) - 2022 Training, 2015 Testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Configuration:
    Training period: 2022-01-01 to 2022-12-31
    Test times: 2015-01-01 to 2015-01-10 (10 days)
    Batch size: 64

Examples:
    python main_cached_single_var.py --variable t850
    python main_cached_single_var.py -v z500
    python main_cached_single_var.py -v v925
    python main_cached_single_var.py -v u850
        """
    )
    parser.add_argument(
        "--variable", "-v",
        type=str,
        required=True,
        choices=VARIABLES,
        help=f"Target variable to train. Options: {VARIABLES}"
    )
    
    args = parser.parse_args()
    
    print(f"=" * 60)
    print(f"🌤️  Single Variable Training (Cached Mode)")
    print(f"=" * 60)
    print(f"Target Variable: {args.variable}")
    print(f"Available Variables: {VARIABLES}")
    print(f"Training: 2022 full year | Test: 2015 monthly (24 days)")
    print(f"Batch Size: 64")
    print(f"=" * 60)
    
    train_single_variable(args.variable)


if __name__ == '__main__':
    main()
