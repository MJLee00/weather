# src/replay_buffer_disk.py
"""
基于磁盘的 Replay Buffer，避免显存/内存累积
数据存储在磁盘上，只在采样时加载到内存
"""
import numpy as np
import torch
import os
import random
import pickle
from collections import deque
from src.config import DEVICE


class ReplayBufferDisk:
    """
    基于磁盘的经验回放池
    - 数据存储在磁盘上，避免内存累积
    - 采样时才加载到 GPU
    """
    
    def __init__(self, buffer_size, batch_size, cache_dir="./replay_buffer_cache"):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        
        # 创建缓存目录
        os.makedirs(cache_dir, exist_ok=True)
        
        # 使用 deque 存储文件索引
        self.indices = deque(maxlen=buffer_size)
        self.write_idx = 0
        
        # 扫描已有的缓存文件
        self._load_existing_indices()
    
    def _load_existing_indices(self):
        """加载已有的缓存文件索引"""
        if os.path.exists(self.cache_dir):
            files = [f for f in os.listdir(self.cache_dir) if f.endswith('.pkl')]
            if files:
                indices = [int(f.replace('.pkl', '')) for f in files]
                indices.sort()
                for idx in indices[-self.buffer_size:]:  # 只保留最近的
                    self.indices.append(idx)
                if indices:
                    self.write_idx = max(indices) + 1
    
    def _get_file_path(self, idx):
        return os.path.join(self.cache_dir, f"{idx}.pkl")
    
    def add(self, weather_data, model_mses, action, reward, next_weather_data, next_model_mses, done):
        """将经验存入磁盘"""
        # 确保数据在 CPU 上并转为 numpy
        if isinstance(weather_data, torch.Tensor):
            weather_data = weather_data.cpu().numpy()
        if isinstance(model_mses, torch.Tensor):
            model_mses = model_mses.cpu().numpy()
        if isinstance(next_weather_data, torch.Tensor):
            next_weather_data = next_weather_data.cpu().numpy()
        if isinstance(next_model_mses, torch.Tensor):
            next_model_mses = next_model_mses.cpu().numpy()
        
        experience = {
            'weather_data': weather_data,
            'model_mses': model_mses,
            'action': action,
            'reward': reward,
            'next_weather_data': next_weather_data,
            'next_model_mses': next_model_mses,
            'done': done
        }
        
        # 写入磁盘
        file_path = self._get_file_path(self.write_idx)
        with open(file_path, 'wb') as f:
            pickle.dump(experience, f)
        
        # 如果超出 buffer_size，删除最旧的文件
        if len(self.indices) >= self.buffer_size:
            old_idx = self.indices[0]
            old_path = self._get_file_path(old_idx)
            if os.path.exists(old_path):
                os.remove(old_path)
        
        self.indices.append(self.write_idx)
        self.write_idx += 1
    
    def sample(self):
        """从磁盘随机采样一批经验"""
        sampled_indices = random.sample(list(self.indices), k=self.batch_size)
        
        weather_datas = []
        model_mses_list = []
        actions = []
        rewards = []
        next_weather_datas = []
        next_model_mses_list = []
        dones = []
        
        for idx in sampled_indices:
            file_path = self._get_file_path(idx)
            with open(file_path, 'rb') as f:
                exp = pickle.load(f)
            
            weather_datas.append(exp['weather_data'])
            model_mses_list.append(exp['model_mses'])
            actions.append(exp['action'])
            rewards.append(exp['reward'])
            next_weather_datas.append(exp['next_weather_data'])
            next_model_mses_list.append(exp['next_model_mses'])
            dones.append(exp['done'])
        
        # 转换为张量并移到 GPU
        weather_datas = torch.from_numpy(np.vstack(weather_datas)).float().to(DEVICE)
        model_mses = torch.from_numpy(np.vstack(model_mses_list)).float().to(DEVICE)
        actions = torch.from_numpy(np.vstack(actions)).float().to(DEVICE)
        rewards = torch.from_numpy(np.vstack(rewards)).float().to(DEVICE)
        next_weather_datas = torch.from_numpy(np.vstack(next_weather_datas)).float().to(DEVICE)
        next_model_mses = torch.from_numpy(np.vstack(next_model_mses_list)).float().to(DEVICE)
        dones = torch.from_numpy(np.vstack(dones).astype(np.uint8)).float().to(DEVICE)
        
        return (weather_datas, model_mses, actions, rewards, next_weather_datas, next_model_mses, dones)
    
    def __len__(self):
        return len(self.indices)
    
    def clear(self):
        """清空缓存"""
        for idx in self.indices:
            file_path = self._get_file_path(idx)
            if os.path.exists(file_path):
                os.remove(file_path)
        self.indices.clear()
        self.write_idx = 0



