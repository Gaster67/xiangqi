"""
训练循环 — 从 ReplayBuffer 采样并更新网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataclasses import dataclass
from typing import Optional
import time

from network.resnet import XiangqiNet
from self_play.buffer import ReplayBuffer
from .checkpoint import save_checkpoint


@dataclass
class TrainConfig:
    """训练超参数。"""
    lr_init: float = 0.02             # 初始学习率
    lr_cycles: int = 300_000          # 余弦退火周期 (总步数)
    momentum: float = 0.9             # SGD 动量
    weight_decay: float = 1e-4        # L2 正则化系数
    batch_size: int = 1024            # 批次大小
    steps_per_iteration: int = 2000   # 每轮训练步数
    grad_clip: float = 1.0            # 梯度裁剪阈值
    value_loss_weight: float = 1.0    # 价值损失权重
    policy_loss_weight: float = 1.0   # 策略损失权重
    log_interval: int = 100           # 日志输出间隔
    save_interval: int = 500          # 检查点保存间隔


class Trainer:
    """管理一个网络的训练循环。"""

    def __init__(self, net: XiangqiNet, buffer: ReplayBuffer,
                 config: TrainConfig, device: torch.device,
                 optimizer: Optional[optim.Optimizer] = None,
                 scheduler: Optional[CosineAnnealingLR] = None):
        self.net = net
        self.buffer = buffer
        self.config = config
        self.device = device

        if optimizer is None:
            self.optimizer = optim.SGD(
                net.parameters(),
                lr=config.lr_init,
                momentum=config.momentum,
                weight_decay=config.weight_decay,
            )
        else:
            self.optimizer = optimizer

        if scheduler is None:
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config.lr_cycles,
            )
        else:
            self.scheduler = scheduler

        self.global_step = 0

    def train(self, checkpoint_dir: str, iteration: int) -> dict:
        """执行一轮训练。

        Args:
            checkpoint_dir: 检查点保存目录
            iteration: 当前训练轮次编号

        Returns:
            metrics: 最终训练指标字典
        """
        self.net.train()
        self.net.to(self.device)

        total_loss = 0.0
        total_value_loss = 0.0
        total_policy_loss = 0.0
        n_steps = 0

        if self.buffer.__len__() < self.config.batch_size:
            print(f"[Trainer] Buffer too small ({self.buffer.__len__()} < "
                  f"{self.config.batch_size}), skipping training")
            return {'total_loss': 0.0, 'value_loss': 0.0, 'policy_loss': 0.0}

        t_start = time.time()

        for step in range(self.config.steps_per_iteration):
            # 采样
            try:
                boards, pi_target, z_target = self.buffer.sample(
                    self.config.batch_size
                )
            except ValueError:
                break

            boards = boards.to(self.device)
            pi_target = pi_target.to(self.device)
            z_target = z_target.to(self.device)

            # 前向
            policy_logits, value = self.net(boards)

            # 损失计算
            value_loss = F.mse_loss(value.squeeze(-1), z_target.squeeze(-1))
            policy_loss = F.cross_entropy(policy_logits, pi_target)

            loss = (self.config.value_loss_weight * value_loss +
                    self.config.policy_loss_weight * policy_loss)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.config.grad_clip)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            total_value_loss += value_loss.item()
            total_policy_loss += policy_loss.item()
            n_steps += 1
            self.global_step += 1

            # 日志
            if step % self.config.log_interval == 0 and step > 0:
                avg_loss = total_loss / n_steps
                avg_v = total_value_loss / n_steps
                avg_p = total_policy_loss / n_steps
                lr = self.optimizer.param_groups[0]['lr']
                elapsed = time.time() - t_start
                print(f"  [Train] step={step}/{self.config.steps_per_iteration} "
                      f"loss={avg_loss:.4f} v={avg_v:.4f} p={avg_p:.4f} "
                      f"lr={lr:.6f} time={elapsed:.1f}s")

            # 保存检查点
            if step % self.config.save_interval == 0 and step > 0:
                save_checkpoint(
                    self.net, self.optimizer, iteration,
                    path=f"{checkpoint_dir}/iter_{iteration:03d}_step{step}.pt",
                    extra={'global_step': self.global_step,
                           'scheduler_state_dict': self.scheduler.state_dict()},
                )

        metrics = {
            'total_loss': total_loss / max(n_steps, 1),
            'value_loss': total_value_loss / max(n_steps, 1),
            'policy_loss': total_policy_loss / max(n_steps, 1),
            'lr': self.optimizer.param_groups[0]['lr'],
            'train_steps': n_steps,
            'train_time': time.time() - t_start,
        }
        return metrics

    def compute_loss(self, policy_logits: torch.Tensor,
                     value: torch.Tensor,
                     pi_target: torch.Tensor,
                     z_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算分解损失，供外部调用。"""
        value_loss = F.mse_loss(value.squeeze(-1), z_target.squeeze(-1))
        policy_loss = F.cross_entropy(policy_logits, pi_target)
        total = (self.config.value_loss_weight * value_loss +
                 self.config.policy_loss_weight * policy_loss)
        return total, value_loss, policy_loss
