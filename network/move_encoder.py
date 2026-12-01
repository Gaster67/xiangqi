"""
走法词表 — 将所有几何上可能的 (src, dst) 映射到平坦索引 (~2086)
"""

import numpy as np
import torch
from typing import Optional

from engine.constants import ROWS, COLS


class MoveEncoder:
    """预计算走法词汇表。

    包含所有在 10×9 棋盘上几何可达的 (src_r, src_c, dst_r, dst_c) 对:
    - 同行/同列滑行 (覆盖车、炮、将、兵的所有非斜线移动)
    - 马步 L 形 (8 种)
    - 斜行 1 步 (4 种, 士)
    - 斜行 2 步 (4 种, 象)
    """

    def __init__(self):
        self.idx_to_move: list[tuple[int, int, int, int]] = []
        self.move_to_idx: dict[tuple[int, int, int, int], int] = {}
        self._build()

    def _build(self):
        pairs = set()

        for r1 in range(ROWS):
            for c1 in range(COLS):
                # A: 同行/同列所有非自身格 (滑行)
                for c2 in range(COLS):
                    if c2 != c1:
                        pairs.add((r1, c1, r1, c2))
                for r2 in range(ROWS):
                    if r2 != r1:
                        pairs.add((r1, c1, r2, c1))

                # B: 马步 L 形 (8 种)
                for dr, dc in [(-2, -1), (-2, 1), (-1, -2), (-1, 2),
                               (1, -2), (1, 2), (2, -1), (2, 1)]:
                    r2, c2 = r1 + dr, c1 + dc
                    if 0 <= r2 < ROWS and 0 <= c2 < COLS:
                        pairs.add((r1, c1, r2, c2))

                # C: 斜行 1 步
                for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                    r2, c2 = r1 + dr, c1 + dc
                    if 0 <= r2 < ROWS and 0 <= c2 < COLS:
                        pairs.add((r1, c1, r2, c2))

                # D: 斜行 2 步
                for dr, dc in [(-2, -2), (-2, 2), (2, -2), (2, 2)]:
                    r2, c2 = r1 + dr, c1 + dc
                    if 0 <= r2 < ROWS and 0 <= c2 < COLS:
                        pairs.add((r1, c1, r2, c2))

        # 排序以保证一致性
        self.idx_to_move = sorted(pairs)
        self.move_to_idx = {m: i for i, m in enumerate(self.idx_to_move)}

    @property
    def vocab_size(self) -> int:
        return len(self.idx_to_move)

    # ── 编码/解码 ──────────────────────────────────────
    def encode(self, src_r: int, src_c: int, dst_r: int, dst_c: int) -> int:
        """将 (src_r, src_c, dst_r, dst_c) 编码为词表索引。"""
        return self.move_to_idx[(src_r, src_c, dst_r, dst_c)]

    def decode(self, idx: int) -> tuple[int, int, int, int]:
        """将词表索引解码为 (src_r, src_c, dst_r, dst_c)。"""
        return self.idx_to_move[idx]

    # ── Mask ───────────────────────────────────────────
    def legal_mask(self, legal_moves: list) -> torch.Tensor:
        """为合法走法生成 boolean mask, shape (vocab_size,)。"""
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        for move in legal_moves:
            idx = self.encode(move.src_row, move.src_col,
                              move.dst_row, move.dst_col)
            mask[idx] = True
        return mask

    # ── Policy 转换 ────────────────────────────────────
    def policy_from_visit_counts(self,
                                  visit_counts: dict[int, int],
                                  temperature: float = 1.0) -> np.ndarray:
        """将 MCTS 访问计数转为 policy π 向量。

        Args:
            visit_counts: {move_idx: visit_count, ...}
            temperature: 温度参数 τ, 小值趋向确定性

        Returns:
            np.ndarray shape (vocab_size,) sum=1.0
        """
        pi = np.zeros(self.vocab_size, dtype=np.float32)
        if not visit_counts:
            return pi

        best_idx = max(visit_counts, key=visit_counts.get)
        max_visits = visit_counts[best_idx]
        if max_visits == 0:
            return pi

        if temperature < 1e-8:
            # 温度接近 0 → argmax
            pi[best_idx] = 1.0
            return pi

        for idx, count in visit_counts.items():
            pi[idx] = (count / max_visits) ** (1.0 / temperature)
        pi /= pi.sum()
        return pi

    # ── 辅助 ───────────────────────────────────────────
    def policy_to_move_and_prob(self, pi: np.ndarray,
                                temperature: float = 1.0) -> list[tuple[tuple, float]]:
        """将 policy 向量转为 [(src_r,src_c,dst_r,dst_c), prob] 列表。"""
        results = []
        for idx, prob in enumerate(pi):
            if prob > 0:
                results.append((self.idx_to_move[idx], float(prob)))
        return results
