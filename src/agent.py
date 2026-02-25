import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pickle
import os

from src.networks import Actor, Critic
from src.replay_buffer import ReplayBuffer
from src.replay_buffer_disk import ReplayBufferDisk
from src.replay_buffer_indexed import ReplayBufferIndexed
from src.config import *


class DDPGAgent:
    """DDPG智能体，与环境交互并从经验中学习"""

    def __init__(self, use_indexed_buffer=True, use_disk_buffer=False, buffer_cache_dir="./replay_buffer_cache"):
        """
        参数:
            use_indexed_buffer: 是否使用基于索引的 buffer（利用已缓存的数据，最省内存）
            use_disk_buffer: 是否使用基于磁盘的 buffer（当 use_indexed_buffer=False 时生效）
            buffer_cache_dir: 磁盘 buffer 的缓存目录
        """
        # 初始化Actor和Critic网络及其目标网络
        self.actor = Actor().to(DEVICE)
        self.actor_target = Actor().to(DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=ACTOR_LR)

        self.critic = Critic().to(DEVICE)
        self.critic_target = Critic().to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=CRITIC_LR)

        # 选择 buffer 类型
        self.use_indexed_buffer = use_indexed_buffer
        if use_indexed_buffer:
            self.replay_buffer = ReplayBufferIndexed(BUFFER_SIZE, BATCH_SIZE)
            print("📇 Using indexed replay buffer (loads from cache on sample)")
        elif use_disk_buffer:
            self.replay_buffer = ReplayBufferDisk(BUFFER_SIZE, BATCH_SIZE, buffer_cache_dir)
            print(f"📁 Using disk-based replay buffer at: {buffer_cache_dir}")
        else:
            self.replay_buffer = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE)
            print("💾 Using memory-based replay buffer")
        
        self.data_file = "collected_experience.pkl"

    def select_action(self, state, add_noise=True):
        """根据当前策略选择动作"""
        weather_data, model_mses = state['weather_data'], state['model_mses']
        weather_data = weather_data.unsqueeze(0).to(DEVICE)
        model_mses = torch.from_numpy(model_mses).float().unsqueeze(0).to(DEVICE)

        self.actor.eval()
        with torch.no_grad():
            action = self.actor(weather_data, model_mses).cpu().data.numpy().flatten()
        self.actor.train()

        if add_noise:
            noise = np.random.normal(0, EXPLORATION_NOISE, size=NUM_BASE_MODELS)
            action = (action + noise).clip(0, 1)
            # 重新归一化以确保和为1
            action /= np.sum(action)

        return action

    def step(self, state, action, reward, next_state, done, current_time=None, next_time=None):
        """
        将经验存入回放池，并在需要时进行学习
        
        参数:
            state, action, reward, next_state, done: 标准 RL 经验
            current_time, next_time: 时间点（仅索引模式需要）
        """
        model_mses = state['model_mses']
        next_model_mses = next_state['model_mses']
        
        if self.use_indexed_buffer:
            # 索引模式：只存时间点和小数据
            if current_time is None or next_time is None:
                raise ValueError("索引模式需要提供 current_time 和 next_time")
            self.replay_buffer.add(
                current_time, action, reward, next_time, done,
                model_mses, next_model_mses
            )
        else:
            # 非索引模式：存完整数据到 CPU
            weather_data = state['weather_data'].unsqueeze(0)
            model_mses_tensor = torch.from_numpy(model_mses).float().unsqueeze(0)
            next_weather_data = next_state['weather_data'].unsqueeze(0)
            next_model_mses_tensor = torch.from_numpy(next_model_mses).float().unsqueeze(0)
            
            self.replay_buffer.add(
                weather_data.cpu(), model_mses_tensor.cpu(), action, reward, 
                next_weather_data.cpu(), next_model_mses_tensor.cpu(), done
            )

        # 保存样本到Pickle文件
        self._save_experience_to_disk(state, action, reward, next_state, done)
        
        # 注意：update_model() 由训练脚本按 UPDATE_INTERVAL 控制调用，不在这里自动调用
        # 这可以避免每个 step 都加载大量数据到 GPU，减少显存占用

    # --- 新增方法：保存经验到磁盘 ---
    def _save_experience_to_disk(self, state, action, reward, next_state, done):
        """
        将单个经验元组序列化并追加保存到Pickle文件中。
        注意：这里保存的是原始的 numpy array 和 Python 基础类型，而不是 GPU 张量。
        """
        
        # 1. 提取数据。为了通用性，我们保存CPU上的numpy数据
        # 注意：state 包含的是 tensor，我们需要转为 numpy
        state_data = {
            'weather_data': state['weather_data'].cpu().numpy(), # 假设传进来的是 tensor
            'model_mses': state['model_mses'] # 假设这个是 numpy
        }
        
        next_state_data = {
            'weather_data': next_state['weather_data'].cpu().numpy(),
            'model_mses': next_state['model_mses']
        }
        
        # 动作、奖励、终止标志通常是 numpy 或 Python 原生类型
        experience = {
            'state': state_data,
            'action': action,
            'reward': reward,
            'next_state': next_state_data,
            'done': done
        }

        # 2. 以追加模式写入文件
        # 注意：Pickle 在追加模式下，需要每次手动 dump 一个对象，读取时需要循环 load
        # if IS_COLLECT_OFFLINE_DATA:
        #     mode = 'ab' if os.path.exists(self.data_file) else 'wb'
        #     with open(self.data_file, mode) as f:
        #         pickle.dump(experience, f)

        # 可选：打印日志
        # print(f"Saved experience to {self.data_file}")

    # --- 其余方法保持不变 (update_model, _soft_update, save, load) ---
    def update_model(self):
        """从回放池中采样数据并更新网络"""
        weather, mses, actions, rewards, next_weather, next_mses, dones = self.replay_buffer.sample()

        # --- 更新Critic ---
        with torch.no_grad():
            next_actions = self.actor_target(next_weather, next_mses)
            target_Q = self.critic_target(next_weather, next_mses, next_actions)
            target_Q = rewards + (GAMMA * target_Q * (1 - dones))

        # 目标 Q 已经算完：尽早释放 next_* 大张量，降低显存峰值
        # （后续 critic/actor 更新只需要 weather/mses）
        del next_weather, next_mses, next_actions

        current_Q = self.critic(weather, mses, actions)
        critic_loss = F.mse_loss(current_Q, target_Q)

        # set_to_none=True 通常能略降显存/加速（不改变数学结果）
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        # critic 更新后：actions/target_Q/rewards/dones 已不再需要，尽早释放
        del actions, rewards, dones, target_Q, current_Q, critic_loss

        # --- 更新Actor ---
        # actor 更新只需要 critic 对 action 的梯度，不需要 critic 参数梯度：
        # 临时冻结 critic 参数，减少梯度/缓存开销（不影响对 actor 的梯度）
        critic_params = tuple(self.critic.parameters())
        critic_requires_grad = [p.requires_grad for p in critic_params]
        for p in critic_params:
            p.requires_grad_(False)

        actor_actions = self.actor(weather, mses)
        actor_loss = -self.critic(weather, mses, actor_actions).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        # 恢复 critic 参数梯度开关
        for p, rg in zip(critic_params, critic_requires_grad):
            p.requires_grad_(rg)

        # --- 软更新目标网络 ---
        self._soft_update(self.critic, self.critic_target, TAU)
        self._soft_update(self.actor, self.actor_target, TAU)
        
        # --- 清理采样数据以释放 GPU 显存 ---
        del weather, mses, actor_actions, actor_loss
        torch.cuda.empty_cache()

    def _soft_update(self, local_model, target_model, tau):
        """软更新模型参数: θ_target = τ*θ_local + (1.0-τ)*θ_target"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save(self, directory="./models", ROUND=0):
        torch.save(self.actor.state_dict(), f'{directory}/actor_{str(ROUND)}.pth')
        torch.save(self.critic.state_dict(), f'{directory}/critic_{str(ROUND)}.pth')

    def load(self, directory="./models", ROUND=0):
        self.actor.load_state_dict(torch.load(f'{directory}/actor_{str(ROUND)}.pth'))
        self.critic.load_state_dict(torch.load(f'{directory}/critic_{str(ROUND)}.pth'))
    def load_best(self, directory="./models"):
        self.actor.load_state_dict(torch.load(f'{directory}/actor_best.pth'))
        self.critic.load_state_dict(torch.load(f'{directory}/critic_best.pth'))