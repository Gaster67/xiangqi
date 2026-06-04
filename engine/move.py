"""
走法数据结构
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Move:
    """中国象棋一步走法: (src_row, src_col) -> (dst_row, dst_col)

    不可变(frozen=True)保证 hash 稳定性，适合用作 dict key。
    """
    src_row: int
    src_col: int
    dst_row: int
    dst_col: int

    def __repr__(self) -> str:
        return f"({self.src_row},{self.src_col})→({self.dst_row},{self.dst_col})"

    def to_ucci(self) -> str:
        """转为 UCCI 格式字符串，如 'a0a1' (列用小写字母)。"""
        col_names = "abcdefghi"
        return f"{col_names[self.src_col]}{self.src_row}" \
               f"{col_names[self.dst_col]}{self.dst_row}"
