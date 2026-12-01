"""
棋盘状态 — 10×9 不可变棋盘 + 递增 Zobrist 哈希 + FEN 序列化
"""

import random
import numpy as np
from typing import Optional

from .constants import (
    ROWS, COLS, EMPTY, INITIAL_FEN,
    Color, PieceType, piece, piece_color, piece_type,
)
from .move import Move

# ── Zobrist 哈希表 (会话内固定) ──────────────────────────
_random = random.Random(42)  # 固定种子，可复现
_zobrist_piece: np.ndarray  # shape (15, ROWS, COLS)  — 15 包含 0=空
_zobrist_side: int  # 轮到黑方时异或此值

def _init_zobrist():
    global _zobrist_piece, _zobrist_side
    _zobrist_piece = np.zeros((15, ROWS, COLS), dtype=np.uint64)
    # 空格不参与哈希；只为实际棋子生成随机值。
    for p in range(1, 15):
        for r in range(ROWS):
            for c in range(COLS):
                _zobrist_piece[p, r, c] = _random.getrandbits(64)
    _zobrist_side = _random.getrandbits(64)

_init_zobrist()


class Board:
    """不可变棋盘。

    内部使用 int8 numpy 数组存储，通过 copy-on-write 保证
    MCTS 中不同分支不会互相影响。
    """

    __slots__ = ('grid', 'side_to_move', '_hash',
                 'halfmove_clock', 'fullmove_number')

    def __init__(self, fen: str | None = None):
        if fen is None:
            fen = INITIAL_FEN
        self.grid: np.ndarray = np.zeros((ROWS, COLS), dtype=np.int8)
        self.side_to_move: Color = Color.RED
        self._hash: int = 0
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1
        self._from_fen(fen)

    # ── FEN 解析 ────────────────────────────────────────
    def _from_fen(self, fen: str) -> None:
        """从 FEN 字符串初始化棋盘。"""
        # 字符 -> 内部编码
        char_to_piece: dict[str, int] = {
            # 黑方 (小写)
            'k': piece(Color.BLACK, PieceType.KING),
            'a': piece(Color.BLACK, PieceType.ADVISOR),
            'b': piece(Color.BLACK, PieceType.ELEPHANT),  # Bishop
            'n': piece(Color.BLACK, PieceType.KNIGHT),     # kNight
            'r': piece(Color.BLACK, PieceType.ROOK),
            'c': piece(Color.BLACK, PieceType.CANNON),
            'p': piece(Color.BLACK, PieceType.PAWN),
            # 红方 (大写)
            'K': piece(Color.RED, PieceType.KING),
            'A': piece(Color.RED, PieceType.ADVISOR),
            'B': piece(Color.RED, PieceType.ELEPHANT),
            'N': piece(Color.RED, PieceType.KNIGHT),
            'R': piece(Color.RED, PieceType.ROOK),
            'C': piece(Color.RED, PieceType.CANNON),
            'P': piece(Color.RED, PieceType.PAWN),
        }

        parts = fen.strip().split()
        board_str, side_str = parts[0], parts[1]

        row, col = 0, 0
        for ch in board_str:
            if ch == '/':
                row += 1
                col = 0
            elif ch.isdigit():
                col += int(ch)
            else:
                self.grid[row, col] = char_to_piece.get(ch, EMPTY)
                col += 1

        self.side_to_move = Color.RED if side_str.lower() == 'w' else Color.BLACK

        # 可选字段
        if len(parts) > 2:
            self.halfmove_clock = int(parts[3]) if len(parts) > 3 else 0
            self.fullmove_number = int(parts[4]) if len(parts) > 4 else 1

        self._hash = self._compute_hash()

    def _compute_hash(self) -> int:
        h = 0
        for r in range(ROWS):
            for c in range(COLS):
                p = int(self.grid[r, c])
                h ^= int(_zobrist_piece[p, r, c])
        if self.side_to_move == Color.BLACK:
            h ^= _zobrist_side
        return h

    # ── 查询 ────────────────────────────────────────────
    def piece_at(self, row: int, col: int) -> int:
        return int(self.grid[row, col])

    @property
    def zobrist_hash(self) -> int:
        return self._hash

    # ── 走子 (返回新棋盘) ────────────────────────────────
    def apply_move(self, move: Move) -> 'Board':
        """执行走法，返回新 Board 对象。不验证合法性。"""
        new_board = Board.__new__(Board)
        new_board.grid = self.grid.copy()
        new_board.side_to_move = self.side_to_move.opponent()
        new_board.halfmove_clock = self.halfmove_clock + 1
        new_board.fullmove_number = self.fullmove_number + (
            1 if self.side_to_move == Color.BLACK else 0
        )

        src_piece = int(new_board.grid[move.src_row, move.src_col])
        dst_piece = int(new_board.grid[move.dst_row, move.dst_col])

        # 吃子或兵/卒移动重置半步钟
        if dst_piece != EMPTY or piece_type(src_piece) == PieceType.PAWN:
            new_board.halfmove_clock = 0

        # 更新 Zobrist 哈希 (增量)
        h = self._hash
        # 移除源格棋子
        h ^= int(_zobrist_piece[src_piece, move.src_row, move.src_col])
        # 移除目标格棋子 (如果有)
        if dst_piece != EMPTY:
            h ^= int(_zobrist_piece[dst_piece, move.dst_row, move.dst_col])
        # 放入目标格
        h ^= int(_zobrist_piece[src_piece, move.dst_row, move.dst_col])
        # 源格清空 (0 号对应空)
        h ^= int(_zobrist_piece[0, move.src_row, move.src_col])
        # 翻转走子方
        h ^= _zobrist_side
        new_board._hash = h

        # 更新棋盘
        new_board.grid[move.dst_row, move.dst_col] = src_piece
        new_board.grid[move.src_row, move.src_col] = EMPTY

        return new_board

    def copy(self) -> 'Board':
        """深拷贝。"""
        b = Board.__new__(Board)
        b.grid = self.grid.copy()
        b.side_to_move = self.side_to_move
        b._hash = self._hash
        b.halfmove_clock = self.halfmove_clock
        b.fullmove_number = self.fullmove_number
        return b

    # ── 显示 ────────────────────────────────────────────
    def to_fen(self) -> str:
        """输出 FEN 字符串。"""
        rows = []
        for r in range(ROWS):
            row_str = ""
            empty_count = 0
            for c in range(COLS):
                p = int(self.grid[r, c])
                if p == EMPTY:
                    empty_count += 1
                else:
                    if empty_count > 0:
                        row_str += str(empty_count)
                        empty_count = 0
                    row_str += self._piece_char(p)
            if empty_count > 0:
                row_str += str(empty_count)
            rows.append(row_str)

        side = 'w' if self.side_to_move == Color.RED else 'b'
        return f"{'/'.join(rows)} {side}"

    @staticmethod
    def _piece_char(p: int) -> str:
        """内部编码 -> FEN 字符。"""
        chars = ['', 'k', 'a', 'b', 'n', 'r', 'c', 'p',
                 'K', 'A', 'B', 'N', 'R', 'C', 'P']
        return chars[p] if 0 <= p < len(chars) else '?'

    def __repr__(self) -> str:
        return f"Board(fen='{self.to_fen()}')"

    def display(self) -> str:
        """在终端打印棋盘的可视化字符串。"""
        black_names = {1: '将', 2: '士', 3: '象', 4: '马', 5: '車', 6: '炮', 7: '卒'}
        red_names = {8: '帅', 9: '仕', 10: '相', 11: '馬', 12: '車', 13: '砲', 14: '兵'}

        lines = []
        lines.append("   a  b  c  d  e  f  g  h  i")
        lines.append("  ┌──┬──┬──┬──┬──┬──┬──┬──┬──┐")
        for r in range(ROWS):
            row = f"{r} │"
            for c in range(COLS):
                p = int(self.grid[r, c])
                if p == EMPTY:
                    row += " · "
                elif p <= 7:
                    row += f" {black_names.get(p, '?')}"
                else:
                    row += f" {red_names.get(p, '?')}"
                if c < COLS - 1:
                    row += "│"
            row += f"│ {r}"
            lines.append(row)
            if r < ROWS - 1:
                lines.append("  ├──┼──┼──┼──┼──┼──┼──┼──┼──┤")
        lines.append("  └──┴──┴──┴──┴──┴──┴──┴──┴──┘")
        lines.append("   a  b  c  d  e  f  g  h  i")
        side = "红方" if self.side_to_move == Color.RED else "黑方"
        lines.append(f"  轮到: {side}")
        return "\n".join(lines)
