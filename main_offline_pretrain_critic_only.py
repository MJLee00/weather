# main_offline_pretrain_critic_only.py
"""
仅训练 Critic 的离线预训练脚本

核心思路：
1. Phase 1: 复用已有离线数据（或重新生成）
2. Phase 2: 使用大 batch + 梯度累积训练 Critic

特点：
    - 不训练 Actor，仅训练 Critic
    - 支持梯度累积实现大 effective batch size
    - 支持学习率调度（CosineAnnealing / ReduceLROnPlateau）
    - 支持验证集 early stopping

使用方法:
    python main_offline_pretrain_critic_only.py
"""
import numpy as np
from datetime import datetime, timedelta
import os, re, glob, argparse
import csv
import pickle
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.environment_cached import (
    WeatherEnvCached,
    load_cached_weather,
    load_cached_prediction
)
from src.networks import Critic
from src.networks_multi_var import CriticMultiVar, TOTAL_WEIGHTS, NUM_VARIABLES
from src.config import *


# =========================================================================
# 本地配置
# =========================================================================
USE_MULTI_VAR_WEIGHTS = True

# 天气缓存目录（可通过 --weather_cache_dir 覆盖）
_WEATHER_CACHE_DIR = WEATHER_CACHE_DIR

# 根据权重模式选择数据目录
if USE_MULTI_VAR_WEIGHTS:
    OFFLINE_DATA_DIR = "/data/work/wrm/project/weather-main/output_202602/offline_data_2022_16w"
    NUM_WEIGHTS = TOTAL_WEIGHTS
else:
    OFFLINE_DATA_DIR = "/data/work/wrm/project/weather-main/output_202602/offline_data_2022"
    NUM_WEIGHTS = NUM_BASE_MODELS

# ---------- Critic 训练超参 ----------
CRITIC_LR_INIT = 1e-3
CRITIC_MICRO_BATCH = 64        # 每次前向/反向的 micro batch
CRITIC_GRAD_ACCUM_STEPS = 8    # 梯度累积步数 → effective batch = 64 × 8 = 512
CRITIC_EPOCHS = 100
CRITIC_VAL_RATIO = 0.05        # 5% 数据做验证
CRITIC_EARLY_STOP_PATIENCE = 15
CRITIC_WEIGHT_DECAY = 1e-5
CRITIC_LR_SCHEDULER = "cosine"  # "cosine" | "plateau" | "none"
CRITIC_GRAD_CLIP = 1.0          # 梯度裁剪最大范数，0 表示不裁剪

# 输出目录
if USE_MULTI_VAR_WEIGHTS:
    OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/critic_only_pretrain_16w"
else:
    OUTPUT_DIR = "/data/work/wrm/project/weather-main/output_202602/critic_only_pretrain"
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# =========================================================================
# 数据加载辅助
# =========================================================================

def load_offline_data(path=None):
    if path is None:
        path = os.path.join(OFFLINE_DATA_DIR, "offline_experiences.pkl")
    with open(path, 'rb') as f:
        experiences = pickle.load(f)
    print(f"Loaded {len(experiences)} experiences from {path}")
    return experiences


def _get_weather_cache_path_local(time):
    """支持 by_var 子目录，与 train_supervised 一致"""
    var_str = "_".join(sorted(VARIABLES))
    time_str = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(_WEATHER_CACHE_DIR, var_str, f"{time_str}.npz")
    by_var = os.path.join(_WEATHER_CACHE_DIR, "by_var", var_str, f"{time_str}.npz")
    if os.path.exists(base):
        return base
    if os.path.exists(by_var):
        return by_var
    return base


def _load_weather_silent(time):
    cache_path = _get_weather_cache_path_local(time)
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached['weather_data'], cached['coords'].item()
    return load_cached_weather(time, VARIABLES)


def load_batch(experiences, batch_indices, device, debug_step=None):
    weather_list = []
    mses_list = []
    actions_list = []
    rewards_list = []

    for i, idx in enumerate(batch_indices):
        exp = experiences[idx]
        t = exp['current_time']
       # if debug_step is not None:
        #    print(f"  [load_batch step={debug_step}] loading sample {i+1}/{len(batch_indices)}: {t}", flush=True)
        weather, _ = _load_weather_silent(t)
        weather = np.expand_dims(weather, axis=2)  # (1,1,1,vars,lat,lon)
        weather_list.append(weather)
        mses_list.append(exp['model_mses'])
        actions_list.append(exp['action'])
        rewards_list.append(exp['reward'])

    weather_t = torch.from_numpy(np.vstack(weather_list)).float().to(device)
    mses_t = torch.from_numpy(np.vstack(mses_list)).float().to(device)
    actions_t = torch.from_numpy(np.vstack(actions_list)).float().to(device)
    rewards_t = torch.from_numpy(np.array(rewards_list).reshape(-1, 1)).float().to(device)

    return weather_t, mses_t, actions_t, rewards_t


# =========================================================================
# Critic 训练器（梯度累积版）
# =========================================================================

class CriticTrainer:
    def __init__(self, experiences,
                 micro_batch=CRITIC_MICRO_BATCH,
                 grad_accum_steps=CRITIC_GRAD_ACCUM_STEPS,
                 lr=CRITIC_LR_INIT,
                 weight_decay=CRITIC_WEIGHT_DECAY,
                 val_ratio=CRITIC_VAL_RATIO):
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        self.micro_batch = micro_batch
        self.grad_accum_steps = grad_accum_steps
        self.effective_batch = micro_batch * grad_accum_steps

        # 划分训练/验证集
        n = len(experiences)
        indices = np.random.permutation(n)
        n_val = max(int(n * val_ratio), 1)
        self.val_indices = indices[:n_val]
        self.train_indices = indices[n_val:]
        self.experiences = experiences

        print(f"Train samples: {len(self.train_indices)}, Val samples: {len(self.val_indices)}")
        print(f"Micro batch: {micro_batch}, Grad accum steps: {grad_accum_steps}, "
              f"Effective batch: {self.effective_batch}")

        # 模型
        if USE_MULTI_VAR_WEIGHTS:
            self.critic = CriticMultiVar().to(self.device)
        else:
            self.critic = Critic().to(self.device)

        self.optimizer = optim.AdamW(self.critic.parameters(), lr=lr, weight_decay=weight_decay)

        # 数据统计
        rewards = [exp['reward'] for exp in experiences]
        self.reward_mean = np.mean(rewards)
        self.reward_std = np.std(rewards) + 1e-8
        print(f"Reward stats: mean={self.reward_mean:.4f}, std={self.reward_std:.4f}, "
              f"min={min(rewards):.4f}, max={max(rewards):.4f}")

    # ----- 训练主循环 -----
    def train(self, epochs=CRITIC_EPOCHS,
              scheduler_type=CRITIC_LR_SCHEDULER,
              patience=CRITIC_EARLY_STOP_PATIENCE,
              grad_clip=CRITIC_GRAD_CLIP):

        # 学习率调度
        scheduler = self._build_scheduler(scheduler_type, epochs)

        n_train = len(self.train_indices)
        steps_per_epoch = n_train // self.micro_batch  # micro‐batch 级步数

        print(f"\n{'='*60}")
        print(f"Critic-Only Training")
        print(f"{'='*60}")
        print(f"  Epochs           : {epochs}")
        print(f"  Micro batches/ep : {steps_per_epoch}")
        print(f"  Optimizer steps  : ~{steps_per_epoch // self.grad_accum_steps}/ep")
        print(f"  Scheduler        : {scheduler_type}")
        print(f"  Grad clip        : {grad_clip}")
        print(f"{'='*60}\n")
        print(f"  [DEBUG] Weather cache dir: {_WEATHER_CACHE_DIR}", flush=True)
        # 预检查第一个 sample 的缓存路径
        first_idx = self.train_indices[0]
        first_t = self.experiences[first_idx]['current_time']
        first_path = _get_weather_cache_path_local(first_t)
        print(f"  [DEBUG] First sample time={first_t}, cache_path={first_path}, exists={os.path.exists(first_path)}", flush=True)

        best_val_loss = float('inf')
        no_improve = 0
        train_losses, val_losses = [], []

        for epoch in range(1, epochs + 1):
            # --- train ---
            self.critic.train()
            perm = np.random.permutation(self.train_indices)
            epoch_loss = 0.0
            n_opt_steps = 0

            self.optimizer.zero_grad()

            for step in range(steps_per_epoch):
                s = step * self.micro_batch
                e = s + self.micro_batch
                batch_idx = perm[s:e]

                dbg = step if (epoch == 1 and step < 3) else None
                weather, mses, actions, rewards = load_batch(
                    self.experiences, batch_idx, self.device, debug_step=dbg)

                if dbg is not None:
                    print(f"  [step={dbg}] batch loaded, running forward...", flush=True)
                q = self.critic(weather, mses, actions)
                loss = F.mse_loss(q, rewards)
                loss = loss / self.grad_accum_steps  # 归一化
                loss.backward()

                epoch_loss += loss.item() * self.grad_accum_steps  # 还原真实 loss

                if (step + 1) % self.grad_accum_steps == 0:
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.critic.parameters(), grad_clip)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    n_opt_steps += 1

                del weather, mses, actions, rewards, q, loss
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()

            # 处理末尾不足一个 accum 周期的梯度
            if steps_per_epoch % self.grad_accum_steps != 0:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(), grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad()
                n_opt_steps += 1

            avg_train = epoch_loss / max(steps_per_epoch, 1)
            train_losses.append(avg_train)

            # --- val ---
            avg_val = self._validate()
            val_losses.append(avg_val)

            # scheduler
            if scheduler is not None:
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(avg_val)
                else:
                    scheduler.step()

            # checkpoint
            improved = avg_val < best_val_loss
            if improved:
                best_val_loss = avg_val
                no_improve = 0
                self._save(os.path.join(MODELS_DIR, "critic_pretrained_best.pth"))
            else:
                no_improve += 1

            cur_lr = self.optimizer.param_groups[0]['lr']
            if epoch % 5 == 0 or epoch == 1 or improved:
                tag = " *" if improved else ""
                print(f"  Epoch {epoch:>4d}/{epochs}  "
                      f"train={avg_train:.6f}  val={avg_val:.6f}  "
                      f"lr={cur_lr:.2e}  opt_steps={n_opt_steps}{tag}")

            # 定期保存
            if epoch % 20 == 0:
                self._save(os.path.join(MODELS_DIR, f"critic_epoch_{epoch:04d}.pth"))

            # early stopping
            if patience > 0 and no_improve >= patience:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
                break

        print(f"\nTraining finished. Best val loss: {best_val_loss:.6f}")
        self._plot(train_losses, val_losses)
        return train_losses, val_losses

    # ----- 验证 -----
    @torch.no_grad()
    def _validate(self):
        self.critic.eval()
        n_val = len(self.val_indices)
        n_batches = max(n_val // self.micro_batch, 1)
        total_loss = 0.0

        for b in range(n_batches):
            s = b * self.micro_batch
            e = min(s + self.micro_batch, n_val)
            batch_idx = self.val_indices[s:e]

            weather, mses, actions, rewards = load_batch(
                self.experiences, batch_idx, self.device)

            q = self.critic(weather, mses, actions)
            loss = F.mse_loss(q, rewards)
            total_loss += loss.item()

            del weather, mses, actions, rewards, q, loss
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()

        return total_loss / n_batches

    # ----- 学习率调度器 -----
    def _build_scheduler(self, name, epochs):
        if name == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        elif name == "plateau":
            return ReduceLROnPlateau(self.optimizer, mode='min',
                                     factor=0.5, patience=5, min_lr=1e-6)
        return None

    # ----- 保存/加载 -----
    def _save(self, path):
        torch.save(self.critic.state_dict(), path)

    def load(self, path):
        self.critic.load_state_dict(torch.load(path, map_location=self.device))

    # ----- 绘图 -----
    def _plot(self, train_losses, val_losses):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(train_losses, label='Train Loss')
        ax.plot(val_losses, label='Val Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE Loss')
        ax.set_title('Critic Training Loss (Gradient Accumulation)')
        ax.legend()
        ax.grid(True)
        path = os.path.join(OUTPUT_DIR, "critic_train_loss.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Loss curve saved to {path}")


# =========================================================================
# 主函数
# =========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Critic-only offline pretraining")
    p.add_argument("--micro_batch", type=int, default=CRITIC_MICRO_BATCH)
    p.add_argument("--accum_steps", type=int, default=CRITIC_GRAD_ACCUM_STEPS)
    p.add_argument("--epochs", type=int, default=CRITIC_EPOCHS)
    p.add_argument("--lr", type=float, default=CRITIC_LR_INIT)
    p.add_argument("--weight_decay", type=float, default=CRITIC_WEIGHT_DECAY)
    p.add_argument("--scheduler", type=str, default=CRITIC_LR_SCHEDULER,
                    choices=["cosine", "plateau", "none"])
    p.add_argument("--patience", type=int, default=CRITIC_EARLY_STOP_PATIENCE)
    p.add_argument("--grad_clip", type=float, default=CRITIC_GRAD_CLIP)
    p.add_argument("--val_ratio", type=float, default=CRITIC_VAL_RATIO)
    p.add_argument("--data_path", type=str, default=None,
                    help="Path to offline_experiences.pkl")
    p.add_argument("--resume", type=str, default=None,
                    help="Path to checkpoint to resume from")
    p.add_argument("--weather_cache_dir", type=str, default=None,
                    help="Weather cache root (default: ./weather_cache)")
    return p.parse_args()


def main():
    global _WEATHER_CACHE_DIR
    args = parse_args()

    if args.weather_cache_dir:
        _WEATHER_CACHE_DIR = args.weather_cache_dir
        print(f"Weather cache dir: {_WEATHER_CACHE_DIR}")

    print("=" * 60)
    print("Critic-Only Offline Pretraining")
    print("=" * 60)
    if USE_MULTI_VAR_WEIGHTS:
        print(f"Weight mode: MULTI-VAR ({NUM_WEIGHTS} weights = "
              f"{NUM_VARIABLES} vars x {NUM_BASE_MODELS} models)")
    else:
        print(f"Weight mode: SINGLE ({NUM_WEIGHTS} weights)")

    effective = args.micro_batch * args.accum_steps
    print(f"Effective batch size: {args.micro_batch} x {args.accum_steps} = {effective}")
    print(f"Device: {DEVICE}")
    print("=" * 60 + "\n")

    # 加载离线数据
    experiences = load_offline_data(args.data_path)
    rewards = [exp['reward'] for exp in experiences]
    print(f"Total experiences: {len(experiences)}")
    print(f"Reward range: [{min(rewards):.4f}, {max(rewards):.4f}]\n")

    # 创建训练器
    trainer = CriticTrainer(
        experiences,
        micro_batch=args.micro_batch,
        grad_accum_steps=args.accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_ratio=args.val_ratio,
    )

    if args.resume:
        trainer.load(args.resume)
        print(f"Resumed from {args.resume}\n")

    trainer.train(
        epochs=args.epochs,
        scheduler_type=args.scheduler,
        patience=args.patience,
        grad_clip=args.grad_clip,
    )

    print("\nDone. Best critic saved to:",
          os.path.join(MODELS_DIR, "critic_pretrained_best.pth"))


if __name__ == '__main__':
    main()
