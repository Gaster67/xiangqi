"""
经验回放缓冲区 — 环形存储自对弈数据
"""

import os
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import torch


class ReplayBuffer:
    """定长环形缓冲区，存储 (board_tensor, policy_pi, outcome_value) 元组。

    当超出 max_size 时，自动丢弃最旧的数据。
    """

    def __init__(self, max_size: int = 500_000):
        self.max_size = max_size
        self.boards: deque[np.ndarray] = deque(maxlen=max_size)
        self.policies: deque[np.ndarray] = deque(maxlen=max_size)
        self.outcomes: deque[float] = deque(maxlen=max_size)

    def push(self, examples: list[tuple[np.ndarray, np.ndarray, float]]):
        """批量添加训练样本。

        Args:
            examples: [(board_tensor, pi, z), ...]
        """
        for board_t, pi, z in examples:
            self.boards.append(board_t)
            self.policies.append(pi)
            self.outcomes.append(z)

    def push_single(self, board_t: np.ndarray, pi: np.ndarray, z: float):
        """添加单个训练样本。"""
        self.boards.append(board_t)
        self.policies.append(pi)
        self.outcomes.append(z)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """随机采样一个批次。

        Returns:
            boards_batch:  (B, 16, 10, 9) float32
            policy_batch:  (B, vocab_size) float32
            value_batch:   (B, 1) float32
        """
        n = len(self.boards)
        if n == 0:
            raise ValueError("Buffer is empty")

        indices = np.random.choice(n, min(batch_size, n), replace=False)

        board_list = [self.boards[i] for i in indices]
        policy_list = [self.policies[i] for i in indices]
        value_list = [self.outcomes[i] for i in indices]

        boards_batch = torch.from_numpy(np.stack(board_list))
        policy_batch = torch.from_numpy(np.stack(policy_list))
        value_batch = torch.tensor(value_list, dtype=torch.float32).unsqueeze(1)

        return boards_batch, policy_batch, value_batch

    def __len__(self) -> int:
        return len(self.boards)

    @property
    def is_ready(self, min_size: int = 1024) -> bool:
        """缓冲区是否有足够数据开始训练。"""
        return len(self) >= min_size

    def save(self, path: str):
        """保存缓冲区到压缩 .npz 文件。"""
        if len(self) == 0:
            return
        path = os.fspath(path)
        if not path.endswith('.npz'):
            path += '.npz'
        parent = os.path.dirname(path) or '.'
        with NamedTemporaryFile(dir=parent, suffix='.npz', delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(
                temporary_path,
                boards=np.array(list(self.boards)),
                policies=np.array(list(self.policies)),
                outcomes=np.array(list(self.outcomes)),
            )
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def load(self, path: str) -> bool:
        """从 .npz 文件加载缓冲区。保留最近 max_size 条数据。"""
        if not os.path.exists(path):
            return False
        data = np.load(path)
        boards = data['boards']
        n = min(len(boards), self.max_size)
        start = len(boards) - n  # 超出时保留最新的
        self.boards = deque(boards[start:], maxlen=self.max_size)
        self.policies = deque(data['policies'][start:], maxlen=self.max_size)
        self.outcomes = deque(data['outcomes'][start:], maxlen=self.max_size)
        return True

    def clear(self):
        """清空缓冲区。"""
        self.boards.clear()
        self.policies.clear()
        self.outcomes.clear()

    def stats(self) -> dict:
        """返回缓冲区统计信息。"""
        if len(self) == 0:
            return {'size': 0, 'avg_value': 0.0, 'red_win_pct': 0.0, 'black_win_pct': 0.0, 'draw_pct': 0.0}

        values = np.array(list(self.outcomes))
        return {
            'size': len(self),
            'avg_value': float(values.mean()),
            'red_win_pct': float((values > 0).mean() * 100),
            'black_win_pct': float((values < 0).mean() * 100),
            'draw_pct': float((values == 0).mean() * 100),
        }
