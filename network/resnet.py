"""
ResNet 双头网络 — AlphaZero 风格的策略+价值网络
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


@dataclass
class NetworkConfig:
    """网络超参数"""
    input_channels: int = 16       # 棋盘张量通道数
    board_rows: int = 10           # 10 行
    board_cols: int = 9            # 9 列
    num_filters: int = 256         # 卷积通道数
    num_res_blocks: int = 10       # 残差块数量
    policy_head_filters: int = 32  # Policy 头卷积通道
    value_head_filters: int = 32   # Value 头卷积通道
    value_hidden: int = 256        # Value 头全连接层大小
    vocab_size: int = 2086         # 走法词表大小 (运行时设置)


class ResidualBlock(nn.Module):
    """残差块: Conv3x3 → BN → ReLU → Conv3x3 → BN → Add → ReLU"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class XiangqiNet(nn.Module):
    """AlphaZero 风格的中国象棋神经网络。

    输入: (batch, 16, 10, 9) 棋盘张量
    输出: (policy_logits, value)
      - policy_logits: (batch, vocab_size) — 未归一化的对数概率
      - value: (batch, 1) — tanh 值 ∈ [-1, 1]
    """

    def __init__(self, config: NetworkConfig | None = None):
        super().__init__()
        if config is None:
            config = NetworkConfig()
        self.config = config

        # ── 输入层 ──
        self.conv_input = nn.Conv2d(
            config.input_channels, config.num_filters,
            kernel_size=3, padding=1, bias=False,
        )
        self.bn_input = nn.BatchNorm2d(config.num_filters)

        # ── 残差塔 ──
        self.res_blocks = nn.ModuleList([
            ResidualBlock(config.num_filters)
            for _ in range(config.num_res_blocks)
        ])

        # ── Policy Head ──
        self.policy_conv = nn.Conv2d(
            config.num_filters, config.policy_head_filters,
            kernel_size=1, bias=False,
        )
        self.policy_bn = nn.BatchNorm2d(config.policy_head_filters)
        policy_flat_size = config.policy_head_filters * config.board_rows * config.board_cols
        self.policy_fc = nn.Linear(policy_flat_size, config.vocab_size)

        # ── Value Head ──
        self.value_conv = nn.Conv2d(
            config.num_filters, config.value_head_filters,
            kernel_size=1, bias=False,
        )
        self.value_bn = nn.BatchNorm2d(config.value_head_filters)
        value_flat_size = config.value_head_filters * config.board_rows * config.board_cols
        self.value_fc1 = nn.Linear(value_flat_size, config.value_hidden)
        self.value_fc2 = nn.Linear(config.value_hidden, 1)

        self._init_weights()

    def _init_weights(self):
        """权重初始化。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                # fan_in 模式防大方差输入被放大 (如 value_fc1: 2880→256)
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

        # Policy FC: fan_in 保持稳定
        nn.init.kaiming_normal_(self.policy_fc.weight, mode='fan_in',
                                nonlinearity='linear')
        # Value FC2 (256→1): 用小权重防 tanh 饱和
        nn.init.normal_(self.value_fc2.weight, mean=0.0, std=0.01)

    def calibrate_batchnorm(self, device: torch.device, n_batches: int = 50):
        """用模拟棋盘数据更新 BN running stats。

        真实棋盘张量统计: 稀疏 0/1 特征 (约18%为1), 各通道均值~0.19, std~0.39。
        用 Bernoulli 采样模拟该分布，使 BN 在 eval 模式下正确归一化。
        """
        self.train()
        for _ in range(n_batches):
            # 模拟棋盘输入: 前14通道为稀疏二值, 通道14为走子方, 通道15为空
            x = torch.zeros(16, 16, 10, 9, device=device)
            x[:, :14] = (torch.rand(16, 14, 10, 9, device=device) < 0.18).float()
            x[:, 14] = (torch.rand(16, 10, 9, device=device) < 0.5).float()
            self.forward(x)
        self.eval()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播 (训练模式)。

        Returns:
            policy_logits: (batch, vocab_size) 原始 logits
            value: (batch, 1) tanh 值 ∈ [-1, 1]
        """
        # 共享躯干
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            x = block(x)

        # Policy 头
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.flatten(1)  # (batch, 32*10*9)
        policy_logits = self.policy_fc(p)

        # Value 头
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value

    @torch.no_grad()
    def inference(self, board_tensor: torch.Tensor,
                  legal_mask: torch.Tensor | None = None
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """单样本推理 (MCTS 用)，不保留梯度。

        Args:
            board_tensor: (1, 16, 10, 9) 或 (16, 10, 9)
            legal_mask: (vocab_size,) bool 合法走法遮罩

        Returns:
            policy_probs: (vocab_size,) softmax 概率 (仅合法走法)
            value: float ∈ [-1, 1]
        """
        self.eval()
        if board_tensor.dim() == 3:
            board_tensor = board_tensor.unsqueeze(0)  # (1, 16, 10, 9)

        policy_logits, value = self.forward(board_tensor)

        # 对非法走法施加遮罩
        if legal_mask is not None:
            legal_mask = legal_mask.to(policy_logits.device)
            policy_logits = policy_logits.clone()
            policy_logits[0, ~legal_mask] = -float('inf')

        policy_probs = F.softmax(policy_logits[0], dim=0)

        return policy_probs, value.item()

    def update_vocab_size(self, vocab_size: int):
        """更新 Policy 头输出维度 (如果 vocab 大小与初始化时不同)。"""
        if vocab_size == self.config.vocab_size:
            return

        self.config.vocab_size = vocab_size
        policy_flat_size = (self.config.policy_head_filters *
                           self.config.board_rows * self.config.board_cols)
        self.policy_fc = nn.Linear(policy_flat_size, vocab_size)
        nn.init.kaiming_normal_(self.policy_fc.weight, mode='fan_out',
                                nonlinearity='linear')
        if self.policy_fc.bias is not None:
            nn.init.constant_(self.policy_fc.bias, 0.0)
