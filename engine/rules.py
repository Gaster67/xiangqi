"""
规则判定: 终局检测、重复局面、和棋条件
"""

from collections import Counter
from typing import Optional

from .constants import ROWS, COLS, EMPTY, Color, PieceType, piece_color, piece_type
from .board import Board
from .move_gen import MoveGenerator


class GameResult:
    """对局结果。"""
    NONE = 0        # 对局进行中
    RED_WIN = 1     # 红方胜
    BLACK_WIN = -1  # 黑方胜
    DRAW = 2        # 和棋


class RepetitionDetector:
    """基于 Zobrist 哈希的重复局面检测。

    简化规则: 任一局面出现 ≥3 次则判和。
    完整亚洲规则需区分"长将"和"长捉"，此处用简化版。
    """

    def __init__(self):
        self._history: Counter[int] = Counter()

    def record(self, board: Board) -> None:
        self._history[board.zobrist_hash] += 1

    def is_threefold(self, board: Board) -> bool:
        return self._history.get(board.zobrist_hash, 0) >= 2  # 加上当前=3次

    def clear(self) -> None:
        self._history.clear()


def get_game_outcome(board: Board, move_gen: MoveGenerator | None = None,
                     halfmove_clock: int = 0,
                     rep_detector: RepetitionDetector | None = None) -> int:
    """判定当前局面的对局结果。

    Returns:
        GameResult.NONE / RED_WIN / BLACK_WIN / DRAW
    """
    if move_gen is None:
        move_gen = MoveGenerator(board)

    side = board.side_to_move

    # 将死: 当前走子方无合法走法且被将军
    if move_gen.is_checkmate():
        return GameResult.BLACK_WIN if side == Color.RED else GameResult.RED_WIN

    # 困毙: 无合法走法但未被将军 (中国规则: 困毙方输)
    if move_gen.is_stalemate():
        return GameResult.BLACK_WIN if side == Color.RED else GameResult.RED_WIN

    # 重复局面 (3次出现)
    if rep_detector is not None and rep_detector.is_threefold(board):
        return GameResult.DRAW

    # 自然限着 (半步钟 ≥ 120 即 60 回合无吃子/兵移动)
    if halfmove_clock >= 120:
        return GameResult.DRAW

    # 残局和棋检测: 双方都缺少足够子力将死对方
    if _is_insufficient_material(board):
        return GameResult.DRAW

    return GameResult.NONE


def _is_insufficient_material(board: Board) -> bool:
    """子力不足以将死对方。

    简化判断:
    - 双方各只剩将/帅 → 和
    - 一方剩将+士, 另一方只有将 → 和 (单士无法杀)
    - 一方剩将+象, 另一方只有将 → 和 (单象无法杀)
    - 双方剩将+士象 (无车马炮兵) → 和
    """
    red_pieces: list[PieceType] = []
    black_pieces: list[PieceType] = []

    for r in range(ROWS):
        for c in range(COLS):
            p = int(board.grid[r, c])
            if p == EMPTY:
                continue
            pt = piece_type(p)
            if pt is None:
                continue
            (red_pieces if piece_color(p) == Color.RED else black_pieces).append(pt)

    # 只有将/王
    if len(red_pieces) <= 2 and len(black_pieces) <= 2:
        # 检查是否有攻击性子力 (车、马、炮、兵)
        all_non_king = [pt for pt in red_pieces + black_pieces if pt != PieceType.KING]
        attacking = {PieceType.ROOK, PieceType.KNIGHT, PieceType.CANNON, PieceType.PAWN}
        if not any(pt in attacking for pt in all_non_king):
            # 只剩将+士象
            # 简单判断: 双方都只有≤2个攻击无关子力
            return True

    return False
