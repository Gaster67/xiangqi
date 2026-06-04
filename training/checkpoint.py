"""
模型检查点 — 保存/加载模型、优化器、缓冲区
"""

import os
import torch
from pathlib import Path
from typing import Optional

from network.resnet import XiangqiNet


def save_checkpoint(net: XiangqiNet,
                    optimizer: Optional[torch.optim.Optimizer],
                    iteration: int,
                    path: str,
                    extra: dict | None = None):
    """保存检查点。

    Args:
        net: 网络模型
        optimizer: 优化器 (可为 None)
        iteration: 当前迭代编号
        path: 保存路径 (.pt)
        extra: 额外数据 (如 buffer 状态, scheduler 状态等)
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    state = {
        'iteration': iteration,
        'model_state_dict': net.state_dict(),
        'config': net.config,
    }

    if optimizer is not None:
        state['optimizer_state_dict'] = optimizer.state_dict()

    if extra is not None:
        state.update(extra)

    torch.save(state, path)


def load_checkpoint(path: str, device: torch.device,
                    net: XiangqiNet | None = None,
                    optimizer: torch.optim.Optimizer | None = None
                    ) -> dict:
    """加载检查点。

    Returns:
        dict 包含 iteration, model_state_dict 等。
        如果提供了 net/optimizer, 会直接加载到它们的状态中。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(path, map_location=device, weights_only=False)

    if net is not None and 'model_state_dict' in state:
        net.load_state_dict(state['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in state:
        optimizer.load_state_dict(state['optimizer_state_dict'])

    return state


def get_best_model_path(checkpoint_dir: str) -> str:
    """获取最佳模型路径。"""
    return os.path.join(checkpoint_dir, 'best.pt')


def get_latest_model_path(checkpoint_dir: str) -> str:
    """获取最新模型路径。"""
    return os.path.join(checkpoint_dir, 'latest.pt')


def get_iteration_path(checkpoint_dir: str, iteration: int) -> str:
    """获取指定迭代的模型路径。"""
    return os.path.join(checkpoint_dir, f'iter_{iteration:03d}.pt')
