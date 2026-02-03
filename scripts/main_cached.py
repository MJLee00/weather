# main_cached.py
"""
缓存版本的主入口文件
此版本不加载预训练模型，直接使用已缓存的预测结果进行训练。

使用方法:
    python main_cached.py

前提条件:
    1. 确保 predictions_cache/ 目录中已存在所有模型的预测缓存
    2. 确保 weather_cache/ 目录中已存在所有需要的天气数据缓存
"""
from src.training.train_cached import train_cached

if __name__ == '__main__':
    train_cached()
