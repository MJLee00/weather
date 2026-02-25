#!/usr/bin/env python
# src/agent_multi_var_ppo.py
"""
Multi-variable PPO agent.
- Samples weights per variable from Dirichlet
- Uses GAE for advantage estimation
"""
import os
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Dirichlet

from src.config import DEVICE
from src.networks_multi_var_ppo import PPOActorMultiVar, PPOValueMultiVar, NUM_VARIABLES, NUM_BASE_MODELS


class PPOMemory:
    def __init__(self):
        self.weather_data = []
        self.model_mses = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

    def store(self, weather_data, model_mses, action_matrix, log_prob, value, reward, done):
        self.weather_data.append(weather_data.cpu())
        self.model_mses.append(torch.from_numpy(model_mses).float())
        self.actions.append(torch.from_numpy(action_matrix).float())
        self.log_probs.append(torch.tensor(log_prob, dtype=torch.float32))
        self.values.append(torch.tensor(value, dtype=torch.float32))
        self.rewards.append(torch.tensor(reward, dtype=torch.float32))
        self.dones.append(torch.tensor(done, dtype=torch.float32))

    def clear(self):
        self.weather_data.clear()
        self.model_mses.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()

    def __len__(self):
        return len(self.rewards)


class PPOAgentMultiVar:
    """
    Multi-variable PPO agent producing 16 weights (4 vars x 4 models).
    """
    def __init__(
        self,
        actor_lr=3e-4,
        critic_lr=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        update_epochs=4,
        minibatch_size=64,
        max_grad_norm=0.5,
        min_concentration=0.01,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm

        self.actor = PPOActorMultiVar(min_concentration=min_concentration).to(DEVICE)
        self.critic = PPOValueMultiVar().to(DEVICE)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.memory = PPOMemory()

    def _get_dist(self, weather_data, model_mses):
        concentration = self.actor(weather_data, model_mses)
        return Dirichlet(concentration)

    def select_action(self, state, deterministic=False):
        weather_data, model_mses = state['weather_data'], state['model_mses']
        weather_data = weather_data.unsqueeze(0).to(DEVICE)
        model_mses = torch.from_numpy(model_mses).float().unsqueeze(0).to(DEVICE)

        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            dist = self._get_dist(weather_data, model_mses)
            if deterministic:
                concentration = dist.concentration
                action = concentration / concentration.sum(dim=-1, keepdim=True)
            else:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            value = self.critic(weather_data, model_mses).squeeze(-1)
        self.actor.train()
        self.critic.train()

        action_matrix = action.squeeze(0).cpu().numpy()
        return action_matrix.flatten(), log_prob.item(), value.item(), action_matrix

    def store_transition(self, state, action_matrix, log_prob, value, reward, done):
        self.memory.store(
            state['weather_data'],
            state['model_mses'],
            action_matrix,
            log_prob,
            value,
            reward,
            done
        )

    def update(self):
        if len(self.memory) == 0:
            return

        weather_batch = torch.stack(self.memory.weather_data).to(DEVICE)
        model_mses_batch = torch.stack(self.memory.model_mses).to(DEVICE)
        actions_batch = torch.stack(self.memory.actions).to(DEVICE)
        old_log_probs = torch.stack(self.memory.log_probs).to(DEVICE)
        values = torch.stack(self.memory.values).to(DEVICE)
        rewards = torch.stack(self.memory.rewards).to(DEVICE)
        dones = torch.stack(self.memory.dones).to(DEVICE)

        advantages, returns = self._compute_gae(rewards, values, dones)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        num_samples = len(rewards)
        indices = np.arange(num_samples)

        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, num_samples, self.minibatch_size):
                batch_idx = indices[start:start + self.minibatch_size]

                dist = self._get_dist(weather_batch[batch_idx], model_mses_batch[batch_idx])
                log_probs = dist.log_prob(actions_batch[batch_idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1)
                ratio = torch.exp(log_probs - old_log_probs[batch_idx])

                surr1 = ratio * advantages[batch_idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages[batch_idx]
                actor_loss = -(torch.min(surr1, surr2) + self.entropy_coef * entropy).mean()

                values_pred = self.critic(weather_batch[batch_idx], model_mses_batch[batch_idx]).squeeze(-1)
                critic_loss = F.mse_loss(values_pred, returns[batch_idx])

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

        self.memory.clear()

    def _compute_gae(self, rewards, values, dones):
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        next_value = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
            next_value = values[t]
        returns = advantages + values
        return advantages.detach(), returns.detach()

    def save(self, directory="./models", tag=""):
        os.makedirs(directory, exist_ok=True)
        suffix = f"_{tag}" if tag else ""
        torch.save(self.actor.state_dict(), f"{directory}/ppo_actor_multi_var{suffix}.pth")
        torch.save(self.critic.state_dict(), f"{directory}/ppo_critic_multi_var{suffix}.pth")

    def load(self, directory="./models", tag=""):
        suffix = f"_{tag}" if tag else ""
        self.actor.load_state_dict(torch.load(f"{directory}/ppo_actor_multi_var{suffix}.pth"))
        self.critic.load_state_dict(torch.load(f"{directory}/ppo_critic_multi_var{suffix}.pth"))
