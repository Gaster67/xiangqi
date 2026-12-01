"""
批量推理封装 — MCTS 叶节点批量评估
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional

from .resnet import XiangqiNet
from .board_tensor import board_to_tensor
from engine.board import Board


class BatchInference:
    """批量推理器: 收集多个 MCTS 叶节点，一次性 GPU 前向。

    Usage:
        infer = BatchInference(net, device)
        # 在 MCTS 叶节点
        infer.submit(board, legal_mask=None)
        # 批量评估
        results = infer.flush()  # -> list of (policy_probs, value)
    """

    def __init__(self, net: XiangqiNet, device: torch.device,
                 max_batch_size: int = 64):
        self.net = net
        self.device = device
        self.max_batch_size = max_batch_size

        # 待评估队列
        self._boards: list[np.ndarray] = []
        self._masks: list[Optional[torch.Tensor]] = []

    def submit(self, board: Board, legal_mask: torch.Tensor | None = None) -> int:
        """提交一个局面待评估。返回此提交的 ID (在 flush 结果中的索引)。"""
        tensor = board_to_tensor(board)
        self._boards.append(tensor)
        self._masks.append(legal_mask)
        return len(self._boards) - 1

    def is_ready(self) -> bool:
        """队列是否已满，需要 flush。"""
        return len(self._boards) >= self.max_batch_size

    def is_empty(self) -> bool:
        return len(self._boards) == 0

    def flush(self) -> list[tuple[np.ndarray, float]]:
        """批量评估所有已提交的局面。

        Returns:
            list of (policy_probs: np.ndarray[vocab_size], value: float)
        """
        if not self._boards:
            return []

        batch = torch.from_numpy(np.stack(self._boards)).to(self.device)

        with torch.no_grad():
            policy_logits, values = self.net(batch)

        results = []
        for i in range(len(self._boards)):
            logits = policy_logits[i]
            mask = self._masks[i]

            if mask is not None:
                mask = mask.to(logits.device)
                logits = logits.clone()
                logits[~mask] = -float('inf')

            probs = F.softmax(logits, dim=0).cpu().numpy()
            val = float(values[i].item())
            results.append((probs, val))

        # 清空队列
        self._boards.clear()
        self._masks.clear()

        return results

    def evaluate_single(self, board: Board,
                        legal_mask: torch.Tensor | None = None
                        ) -> tuple[np.ndarray, float]:
        """立即评估单个局面 (不缓存)。"""
        tensor = board_to_tensor(board)
        x = torch.from_numpy(tensor).unsqueeze(0).to(self.device)
        mask_on_device = legal_mask.to(self.device) if legal_mask is not None else None
        return self.net.inference(x, mask_on_device)
