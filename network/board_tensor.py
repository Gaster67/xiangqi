"""
棋盘 → 张量转换 — 将 Board 转为 (16, 10, 9) 的神经网络输入张量
"""

import numpy as np
import torch

from engine.constants import (
    ROWS, COLS, EMPTY, Color, PieceType, piece_color, piece_type,
)
from engine.board import Board

# 输入平面定义:
# 通道 0~6:  黑方 King/Advisor/Elephant/Knight/Rook/Cannon/Pawn
# 通道 7~13: 红方 King/Advisor/Elephant/Knight/Rook/Cannon/Pawn
# 通道 14:   走子方 (全1=黑方, 全0=红方)
# 通道 15:   重复标记 (全1=该局面已出现过)
NUM_CHANNELS = 16


def board_to_tensor(board: Board, repetition_flag: bool = False) -> np.ndarray:
    """将棋盘转换为 (NUM_CHANNELS, ROWS, COLS) 的 float32 numpy 数组。

    Args:
        board: 当前棋盘
        repetition_flag: 该局面是否已出现过 (用于重复检测)

    Returns:
        np.ndarray shape (16, 10, 9) dtype float32
    """
    tensor = np.zeros((NUM_CHANNELS, ROWS, COLS), dtype=np.float32)

    for r in range(ROWS):
        for c in range(COLS):
            p = int(board.grid[r, c])
            if p == EMPTY:
                continue
            color = piece_color(p)
            pt = piece_type(p)
            if color is None or pt is None:
                continue

            channel_offset = 0 if color == Color.BLACK else 7
            channel = channel_offset + (int(pt) - 1)  # PieceType: 1~7
            if 0 <= channel < 14:
                tensor[channel, r, c] = 1.0

    # 走子方
    if board.side_to_move == Color.BLACK:
        tensor[14, :, :] = 1.0

    # 重复标记
    if repetition_flag:
        tensor[15, :, :] = 1.0

    return tensor


def boards_to_batch(boards: list[Board],
                    repetition_flags: list[bool] | None = None) -> torch.Tensor:
    """批量转换棋盘为 (batch, 16, 10, 9) 张量。"""
    if repetition_flags is None:
        repetition_flags = [False] * len(boards)

    batch = np.zeros((len(boards), NUM_CHANNELS, ROWS, COLS), dtype=np.float32)
    for i, (board, flag) in enumerate(zip(boards, repetition_flags)):
        batch[i] = board_to_tensor(board, flag)

    return torch.from_numpy(batch)
