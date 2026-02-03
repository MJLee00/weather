# src/agent_multi_var.py
"""
多变量统一权重版本的DDPG Agent
一个模型学习所有变量的组合权重，输出16个权重（4变量 × 4模型）
"""
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pickle
import os

from src.networks_multi_var import ActorMultiVar, CriticMultiVar, NUM_VARIABLES, TOTAL_WEIGHTS
from src.replay_buffer import ReplayBuffer
from src.replay_buffer_disk import ReplayBufferDisk
from src.config import (
    DEVICE, ACTOR_LR, CRITIC_LR, GAMMA, TAU, 
    BATCH_SIZE, BUFFER_SIZE, NUM_BASE_MODELS, 
    EXPLORATION_NOISE, IS_COLLECT_OFFLINE_DATA
)


class DDPGAgentMultiVar:
    """
    多变量统一DDPG智能体
    一个Agent同时学习所有变量的权重组合，输出16个权重
    """

    def __init__(self, use_disk_buffer=True, buffer_cache_dir="./replay_buffer_cache_multi_var"):
        """
        初始化多变量统一智能体
        
        参数:
            use_disk_buffer: 是否使用基于磁盘的 buffer（避免显存/内存累积）
            buffer_cache_dir: 磁盘 buffer 的缓存目录
        """
        # 初始化Actor和Critic网络及其目标网络
        self.actor = ActorMultiVar().to(DEVICE)
        self.actor.load_state_dict(torch.load('/data/work/wrm/project/weather-main/output_supervised_multi_var/models/best_model.pth'))
        self.actor_target = ActorMultiVar().to(DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=ACTOR_LR)

        self.critic = CriticMultiVar().to(DEVICE)
        self.critic_target = CriticMultiVar().to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=CRITIC_LR)

        # 选择 buffer 类型
        if use_disk_buffer:
            self.replay_buffer = ReplayBufferDisk(BUFFER_SIZE, BATCH_SIZE, buffer_cache_dir)
            print(f"📁 Using disk-based replay buffer at: {buffer_cache_dir}")
        else:
            self.replay_buffer = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE)
            print("💾 Using memory-based replay buffer")
        
        # 多变量专用的数据文件
        self.data_file = "collected_experience_multi_var.pkl"

    def select_action(self, state, add_noise=True):
        """
        根据当前策略选择动作
        
        返回: (16,) 的权重数组，按变量分组：
            [var0_model0, var0_model1, var0_model2, var0_model3,
             var1_model0, var1_model1, var1_model2, var1_model3,
             var2_model0, var2_model1, var2_model2, var2_model3,
             var3_model0, var3_model1, var3_model2, var3_model3]
        """
        weather_data, model_mses = state['weather_data'], state['model_mses']
        weather_data = weather_data.unsqueeze(0).to(DEVICE)
        model_mses = torch.from_numpy(model_mses).float().unsqueeze(0).to(DEVICE)

        self.actor.eval()
        with torch.no_grad():
            action = self.actor(weather_data, model_mses).cpu().data.numpy().flatten()
        self.actor.train()

        if add_noise:
            # 对每组4个权重分别添加噪声并归一化
            action = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)  # (4, 4)
            for var_idx in range(NUM_VARIABLES):
                noise = np.random.normal(0, EXPLORATION_NOISE, size=NUM_BASE_MODELS)
                action[var_idx] = (action[var_idx] + noise).clip(0, 1)
                action[var_idx] /= np.sum(action[var_idx])  # 归一化每个变量的权重
            action = action.flatten()  # (16,)

        return action
    
    def get_weights_by_variable(self, action):
        """
        将16个权重按变量分组
        
        参数:
            action: (16,) 权重数组
            
        返回:
            dict: {变量索引: 该变量对应的4个模型权重}
        """
        action = action.reshape(NUM_VARIABLES, NUM_BASE_MODELS)
        return {var_idx: action[var_idx] for var_idx in range(NUM_VARIABLES)}

    def step(self, state, action, reward, next_state, done):
        """将经验存入回放池，并在需要时进行学习"""
        
        weather_data, model_mses = state['weather_data'], state['model_mses']
        weather_data = weather_data.unsqueeze(0)
        model_mses = torch.from_numpy(model_mses).float().unsqueeze(0)

        next_weather_data, next_model_mses = next_state['weather_data'], next_state['model_mses']
        next_weather_data = next_weather_data.unsqueeze(0)
        next_model_mses = torch.from_numpy(next_model_mses).float().unsqueeze(0)

        # 存入 buffer 时使用 CPU 张量，避免显存泄漏
        self.replay_buffer.add(
            weather_data.cpu(), model_mses.cpu(), action, reward, 
            next_weather_data.cpu(), next_model_mses.cpu(), done
        )

        self._save_experience_to_disk(state, action, reward, next_state, done)
        
        # 注意：update_model() 由训练脚本按 UPDATE_INTERVAL 控制调用，不在这里自动调用
        # 这可以避免每个 step 都加载大量数据到 GPU，减少显存占用

    def _save_experience_to_disk(self, state, action, reward, next_state, done):
        """将经验保存到磁盘"""
        state_data = {
            'weather_data': state['weather_data'].cpu().numpy(),
            'model_mses': state['model_mses']
        }
        
        next_state_data = {
            'weather_data': next_state['weather_data'].cpu().numpy(),
            'model_mses': next_state['model_mses']
        }
        
        experience = {
            'state': state_data,
            'action': action,
            'reward': reward,
            'next_state': next_state_data,
            'done': done
        }

        # if IS_COLLECT_OFFLINE_DATA:
        #     mode = 'ab' if os.path.exists(self.data_file) else 'wb'
        #     with open(self.data_file, mode) as f:
        #         pickle.dump(experience, f)

    def update_model(self):
        """从回放池中采样数据并更新网络"""
        weather, mses, actions, rewards, next_weather, next_mses, dones = self.replay_buffer.sample()

        with torch.no_grad():
            next_actions = self.actor_target(next_weather, next_mses)
            target_Q = self.critic_target(next_weather, next_mses, next_actions)
            target_Q = rewards + (GAMMA * target_Q * (1 - dones))

        current_Q = self.critic(weather, mses, actions)
        critic_loss = F.mse_loss(current_Q, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -self.critic(weather, mses, self.actor(weather, mses)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self._soft_update(self.critic, self.critic_target, TAU)
        self._soft_update(self.actor, self.actor_target, TAU)
        
        # --- 清理采样数据以释放 GPU 显存 ---
        del weather, mses, actions, rewards, next_weather, next_mses, dones
        del next_actions, target_Q, current_Q, critic_loss, actor_loss
        torch.cuda.empty_cache()

    def _soft_update(self, local_model, target_model, tau):
        """软更新模型参数"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save(self, directory="./models", ROUND=0):
        os.makedirs(directory, exist_ok=True)
        torch.save(self.actor.state_dict(), f'{directory}/actor_multi_var_{str(ROUND)}.pth')
        torch.save(self.critic.state_dict(), f'{directory}/critic_multi_var_{str(ROUND)}.pth')

    def load(self, directory="./models", ROUND=0):
        self.actor.load_state_dict(torch.load(f'{directory}/actor_multi_var_{str(ROUND)}.pth'))
        self.critic.load_state_dict(torch.load(f'{directory}/critic_multi_var_{str(ROUND)}.pth'))

    def load_best(self, directory="./models"):
        self.actor.load_state_dict(torch.load(f'{directory}/actor_multi_var_best.pth'))
        self.critic.load_state_dict(torch.load(f'{directory}/critic_multi_var_best.pth'))
