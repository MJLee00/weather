# src/replay_buffer_indexed.py
"""
基于索引的 Replay Buffer
利用已缓存的数据，只存储索引信息，采样时从缓存加载
极大减少内存/显存占用
"""
import numpy as np
import torch
import random
import os
from collections import deque
from datetime import datetime

from src.config import DEVICE, VARIABLES
from src.environment_cached import load_cached_weather, load_cached_prediction


class ReplayBufferIndexed:
    """
    基于索引的经验回放池
    
    只存储:
    - current_time: 当前时间点（用于加载 weather 和 prediction 缓存）
    - action: 动作
    - reward: 奖励  
    - next_time: 下一时间点
    - done: 是否结束
    - model_mses: 模型 MSE（小数组，可以直接存）
    - next_model_mses: 下一状态的模型 MSE
    
    采样时从缓存加载 weather_data
    """
    
    def __init__(self, buffer_size, batch_size):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.memory = deque(maxlen=buffer_size)
    
    def add(self, current_time, action, reward, next_time, done, model_mses, next_model_mses):
        """
        存储经验索引
        
        参数:
            current_time: datetime, 当前时间点
            action: numpy array, 动作
            reward: float, 奖励
            next_time: datetime, 下一时间点
            done: bool, 是否结束
            model_mses: numpy array, 当前状态的模型 MSE
            next_model_mses: numpy array, 下一状态的模型 MSE
        """
        experience = {
            'current_time': current_time,
            'action': action,
            'reward': reward,
            'next_time': next_time,
            'done': done,
            'model_mses': model_mses,
            'next_model_mses': next_model_mses
        }
        self.memory.append(experience)
    
    def sample(self):
        """从缓存加载数据并返回批次（静默版本，不打印日志）"""
        experiences = random.sample(list(self.memory), k=self.batch_size)
        
        weather_datas = []
        model_mses_list = []
        actions = []
        rewards = []
        next_weather_datas = []
        next_model_mses_list = []
        dones = []
        
        for exp in experiences:
            # 从缓存加载 weather_data（静默，不打印日志）
            # 缓存形状: (1, 1, vars, lat, lon) - 5D
            weather, _ = self._load_weather_silent(exp['current_time'])
            next_weather, _ = self._load_weather_silent(exp['next_time'])
            
            # 添加 day 维度使其成为 6D: (1, hour, day, vars, lat, lon)
            # 在 axis=2 处插入新维度
            weather = np.expand_dims(weather, axis=2)  # (1, 1, 1, vars, lat, lon)
            next_weather = np.expand_dims(next_weather, axis=2)
            
            weather_datas.append(weather)
            next_weather_datas.append(next_weather)
            model_mses_list.append(exp['model_mses'])
            next_model_mses_list.append(exp['next_model_mses'])
            actions.append(exp['action'])
            rewards.append(exp['reward'])
            dones.append(exp['done'])
        
        # 转换为张量并移到 GPU
        # vstack 后形状: (batch, 1, 1, vars, lat, lon) - 6D
        weather_datas = torch.from_numpy(np.vstack(weather_datas)).float().to(DEVICE)
        model_mses = torch.from_numpy(np.vstack(model_mses_list)).float().to(DEVICE)
        actions = torch.from_numpy(np.vstack(actions)).float().to(DEVICE)
        rewards = torch.from_numpy(np.array(rewards).reshape(-1, 1)).float().to(DEVICE)
        next_weather_datas = torch.from_numpy(np.vstack(next_weather_datas)).float().to(DEVICE)
        next_model_mses = torch.from_numpy(np.vstack(next_model_mses_list)).float().to(DEVICE)
        dones = torch.from_numpy(np.array(dones).astype(np.uint8).reshape(-1, 1)).float().to(DEVICE)
        
        return (weather_datas, model_mses, actions, rewards, next_weather_datas, next_model_mses, dones)
    
    def _load_weather_silent(self, time):
        """静默加载天气缓存（不打印日志）"""
        from src.environment_cached import _get_weather_cache_path
        cache_path = _get_weather_cache_path(time, VARIABLES)
        
        if os.path.exists(cache_path):
            cached = np.load(cache_path, allow_pickle=True)
            return cached['weather_data'], cached['coords'].item()
        
        # 如果静默加载失败，回退到原始方法
        return load_cached_weather(time, VARIABLES)
    
    def __len__(self):
        return len(self.memory)
    
    def clear(self):
        """清空缓存"""
        self.memory.clear()


class ReplayBufferIndexedSingleVar(ReplayBufferIndexed):
    """
    单变量版本的索引 Replay Buffer
    只加载目标变量的数据
    """
    
    def __init__(self, buffer_size, batch_size, target_var_idx):
        super().__init__(buffer_size, batch_size)
        self.target_var_idx = target_var_idx
    
    def sample(self):
        """从缓存加载单变量数据并返回批次"""
        experiences = random.sample(list(self.memory), k=self.batch_size)
        
        weather_datas = []
        model_mses_list = []
        actions = []
        rewards = []
        next_weather_datas = []
        next_model_mses_list = []
        dones = []
        
        for exp in experiences:
            # 从缓存加载 weather_data
            # 缓存形状: (1, 1, vars, lat, lon) - 5D
            weather, _ = load_cached_weather(exp['current_time'], VARIABLES)
            next_weather, _ = load_cached_weather(exp['next_time'], VARIABLES)
            
            # 提取单变量: (1, 1, 1, lat, lon) 从 (1, 1, vars, lat, lon)
            weather = weather[:, :, self.target_var_idx:self.target_var_idx+1, :, :]
            next_weather = next_weather[:, :, self.target_var_idx:self.target_var_idx+1, :, :]
            
            # 添加 day 维度使其成为 6D: (1, hour, day, vars, lat, lon)
            weather = np.expand_dims(weather, axis=2)
            next_weather = np.expand_dims(next_weather, axis=2)
            
            weather_datas.append(weather)
            next_weather_datas.append(next_weather)
            model_mses_list.append(exp['model_mses'])
            next_model_mses_list.append(exp['next_model_mses'])
            actions.append(exp['action'])
            rewards.append(exp['reward'])
            dones.append(exp['done'])
        
        # 转换为张量并移到 GPU
        # vstack 后形状: (batch, 1, 1, 1, lat, lon) - 6D
        weather_datas = torch.from_numpy(np.vstack(weather_datas)).float().to(DEVICE)
        model_mses = torch.from_numpy(np.vstack(model_mses_list)).float().to(DEVICE)
        actions = torch.from_numpy(np.vstack(actions)).float().to(DEVICE)
        rewards = torch.from_numpy(np.array(rewards).reshape(-1, 1)).float().to(DEVICE)
        next_weather_datas = torch.from_numpy(np.vstack(next_weather_datas)).float().to(DEVICE)
        next_model_mses = torch.from_numpy(np.vstack(next_model_mses_list)).float().to(DEVICE)
        dones = torch.from_numpy(np.array(dones).astype(np.uint8).reshape(-1, 1)).float().to(DEVICE)
        
        return (weather_datas, model_mses, actions, rewards, next_weather_datas, next_model_mses, dones)


