"""
中国象棋常量定义 — 棋子类型、颜色、棋盘尺寸、初始布局
"""

from enum import IntEnum

# 棋盘尺寸
ROWS = 10  # 0(黑方底线) ~ 9(红方底线)
COLS = 9   # 0(左) ~ 8(右)


class Color(IntEnum):
    """棋子颜色 / 走子方"""
    RED = 0
    BLACK = 1

    def opponent(self) -> 'Color':
        return Color.BLACK if self == Color.RED else Color.RED


class PieceType(IntEnum):
    """棋子类型 (1~7)"""
    KING = 1      # 将/帅
    ADVISOR = 2   # 士/仕
    ELEPHANT = 3  # 象/相
    KNIGHT = 4    # 马
    ROOK = 5      # 車/车
    CANNON = 6    # 炮
    PAWN = 7      # 卒/兵


# 棋子编码: 0=空, 1~7=黑方, 8~14=红方
# 黑方: King=1, Advisor=2, ..., Pawn=7
# 红方: King=8, Advisor=9, ..., Pawn=14
EMPTY = 0
BLACK_OFFSET = 0
RED_OFFSET = 7


def piece(color: Color, piece_type: PieceType) -> int:
    """返回内部棋盘上的棋子编码。"""
    if color == Color.BLACK:
        return BLACK_OFFSET + int(piece_type)
    else:
        return RED_OFFSET + int(piece_type)


def piece_color(p: int) -> Color | None:
    """返回棋子 p 的颜色; p==0 返回 None。"""
    if p == EMPTY:
        return None
    return Color.BLACK if p <= 7 else Color.RED


def piece_type(p: int) -> PieceType | None:
    """返回棋子 p 的类型; p==0 返回 None。"""
    if p == EMPTY:
        return None
    return PieceType(p if p <= 7 else p - 7)


# 中文棋子名称 (用于显示)
PIECE_NAME = {
    1: '将', 2: '士', 3: '象', 4: '马', 5: '車', 6: '炮', 7: '卒',
    8: '帅', 9: '仕', 10: '相', 11: '馬', 12: '車', 13: '砲', 14: '兵',
}

# 标准开局 FEN
INITIAL_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w"

# 棋盘范围
def in_board(row: int, col: int) -> bool:
    return 0 <= row < ROWS and 0 <= col < COLS

# 红方九宫
RED_PALACE = {(7, 3), (7, 4), (7, 5), (8, 3), (8, 4), (8, 5), (9, 3), (9, 4), (9, 5)}
# 黑方九宫
BLACK_PALACE = {(0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5)}

def in_palace(row: int, col: int, color: Color) -> bool:
    return (row, col) in (RED_PALACE if color == Color.RED else BLACK_PALACE)

# 红方半场 (象不能过河)
def in_own_half(row: int, color: Color) -> bool:
    return row >= 5 if color == Color.RED else row <= 4
