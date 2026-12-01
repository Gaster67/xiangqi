"""
全局配置 — 所有超参数集中管理
"""

import os
import torch
from dataclasses import dataclass

# ── 路径 ────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── 设备 ────────────────────────────────────────────
device_name = os.environ.get("XIANGQI_DEVICE", "auto").strip().lower()
if device_name not in {"auto", "cuda", "cpu"}:
    raise ValueError("XIANGQI_DEVICE 必须是 auto、cuda 或 cpu")
if device_name == "auto":
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
elif device_name == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA 不可用，请检查 NVIDIA 驱动和 PyTorch 的 CUDA 版本")
DEVICE = torch.device(device_name)


@dataclass
class MCTSConfig:
    """MCTS 搜索超参数。"""
    num_simulations: int = 800         # 自对弈时模拟次数
    eval_simulations: int = 400        # 评估时模拟次数
    c_puct: float = 2.0                # PUCT 探索常数
    dirichlet_alpha: float = 0.3       # Dirichlet 噪声浓度
    dirichlet_epsilon: float = 0.25    # 噪声混合比
    temperature: float = 1.0           # 默认温度
    virtual_loss: int = 1              # 虚拟损失


@dataclass
class NetworkConfig:
    """神经网络超参数。"""
    input_channels: int = 16
    board_rows: int = 10
    board_cols: int = 9
    num_filters: int = 256
    num_res_blocks: int = 10
    policy_head_filters: int = 32
    value_head_filters: int = 32
    value_hidden: int = 256
    vocab_size: int = 2550            # 运行时会被覆盖


@dataclass
class SelfPlayConfig:
    """自对弈超参数。"""
    games_per_iteration: int = 100     # 每轮自对弈局数
    temperature_init: float = 1.0      # 开局温度
    temperature_final: float = 0.1     # 残局温度
    temperature_cutoff: int = 30       # 前 N 步使用高温
    max_moves: int = 200               # 最大步数
    resign_threshold: float = -0.9     # 认输价值阈值


@dataclass
class TrainConfig:
    """训练超参数。"""
    lr_init: float = 0.02
    lr_cycles: int = 300_000
    momentum: float = 0.9
    weight_decay: float = 1e-4
    batch_size: int = 1024
    steps_per_iteration: int = 2000
    grad_clip: float = 1.0
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0
    log_interval: int = 100
    save_interval: int = 500


@dataclass
class BufferConfig:
    """经验回放缓冲配置。"""
    max_size: int = 500_000            # 最大存储样本数
    min_size_for_training: int = 4096  # 开始训练的最小样本数


@dataclass
class ArenaConfig:
    """竞技场评估配置。"""
    num_games: int = 200               # 评估对局数
    win_rate_threshold: float = 0.55   # 晋升阈值
    mcts_simulations: int = 400        # 评估用 MCTS 模拟数
    c_puct: float = 2.0               # PUCT 探索常数
    temperature: float = 0.1           # 低温偏确定性
    max_moves: int = 200               # 最大回合数


@dataclass
class PipelineConfig:
    """训练流水线总配置。"""
    max_iterations: int = 1000         # 最大训练轮数
    min_buffer_games: int = 50         # 初始预热对局数
    save_latest_only: bool = False     # 是否仅保留 latest.pt
    seed: int = 42                     # 随机种子


# ── 默认配置实例 ────────────────────────────────────
mcts_config = MCTSConfig()
network_config = NetworkConfig()
self_play_config = SelfPlayConfig()
train_config = TrainConfig()
buffer_config = BufferConfig()
arena_config = ArenaConfig()
pipeline_config = PipelineConfig()
