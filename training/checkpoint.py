"""
模型检查点 — 保存/加载模型、优化器、缓冲区
"""

import os
import torch
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

from config import NetworkConfig as TrainingNetworkConfig
from network.resnet import XiangqiNet, NetworkConfig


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
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    state = {
        'iteration': iteration,
        'model_state_dict': net.state_dict(),
        # 保存为普通字典，避免新 checkpoint 依赖任意 Python 类反序列化。
        'config': vars(net.config),
    }

    if optimizer is not None:
        state['optimizer_state_dict'] = optimizer.state_dict()

    if extra is not None:
        state.update(extra)

    with NamedTemporaryFile(dir=parent or '.', suffix='.pt.tmp', delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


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

    # 初版检查点保存的是配置类，仅允许加载项目中已知的两种配置类。
    with torch.serialization.safe_globals([NetworkConfig, TrainingNetworkConfig]):
        state = torch.load(path, map_location=device, weights_only=True)

    if net is not None and 'model_state_dict' in state:
        net.load_state_dict(state['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in state:
        optimizer.load_state_dict(state['optimizer_state_dict'])

    return state


def load_model(path: str, device: torch.device,
               default_config=None) -> tuple[XiangqiNet, dict]:
    """按 checkpoint 中保存的网络配置加载推理模型。"""
    state = load_checkpoint(path, device)
    config = state.get('config', default_config)
    if config is None:
        raise ValueError(f"Checkpoint has no network config: {path}")
    if isinstance(config, TrainingNetworkConfig):
        config = vars(config)
    if isinstance(config, dict):
        config = NetworkConfig(**config)
    net = XiangqiNet(config).to(device)
    net.load_state_dict(state['model_state_dict'])
    return net, state


def get_best_model_path(checkpoint_dir: str) -> str:
    """获取最佳模型路径。"""
    return os.path.join(checkpoint_dir, 'best.pt')


def get_latest_model_path(checkpoint_dir: str) -> str:
    """获取最新模型路径。"""
    return os.path.join(checkpoint_dir, 'latest.pt')


def get_iteration_path(checkpoint_dir: str, iteration: int) -> str:
    """获取指定迭代的模型路径。"""
    return os.path.join(checkpoint_dir, f'iter_{iteration:03d}.pt')
