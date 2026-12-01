"""
走法生成 — 为中国象棋 7 种棋子生成合法走法
"""

import numpy as np
from typing import Optional

from .constants import (
    ROWS, COLS, EMPTY, in_board, in_palace, in_own_half,
    RED_PALACE, BLACK_PALACE,
    Color, PieceType, piece, piece_color, piece_type,
)
from .board import Board
from .move import Move


class MoveGenerator:
    """为给定棋盘生成所有合法走法。"""

    # 马腿偏移: (行腿Δ, 列腿Δ, 行落点Δ, 列落点Δ)
    _KNIGHT_DELTAS = [
        (-1, 0, -2, -1), (-1, 0, -2, 1),
        (0, -1, -1, -2), (0, -1, 1, -2),
        (0, 1, -1, 2),   (0, 1, 1, 2),
        (1, 0, 2, -1),   (1, 0, 2, 1),
    ]

    # 象眼偏移 (中点)
    _ELEPHANT_EYE = {
        (-2, -2): (-1, -1), (-2, 2): (-1, 1),
        (2, -2): (1, -1),   (2, 2): (1, 1),
    }

    def __init__(self, board: Board):
        self.board = board
        self._attacked: np.ndarray | None = None  # 对手攻击方格, 延迟计算

    # ═══════════════════════════════════════════════════════
    # 公共 API
    # ═══════════════════════════════════════════════════════

    def legal_moves(self) -> list[Move]:
        """返回当前局面所有合法走法。"""
        pseudo = self._pseudo_legal_moves()
        return [m for m in pseudo if not self._leaves_king_in_check(m)]

    def is_in_check(self, side: int | None = None) -> bool:
        """检查指定方是否被将军。side=None 使用当前走子方。"""
        if side is None:
            side = self.board.side_to_move
        king_pos = self._find_king(side)
        if king_pos is None:
            return False
        return self._is_square_attacked(king_pos[0], king_pos[1], Color(side).opponent())

    def is_checkmate(self) -> bool:
        """当前走子方是否被将死。"""
        return self.is_in_check() and len(self.legal_moves()) == 0

    def is_stalemate(self) -> bool:
        """当前走子方是否困毙 (无子可动且未被将军)。"""
        return (not self.is_in_check()) and len(self.legal_moves()) == 0

    # ═══════════════════════════════════════════════════════
    # 伪合法走法 (不检查走后是否被将军)
    # ═══════════════════════════════════════════════════════

    def _pseudo_legal_moves(self) -> list[Move]:
        moves = []
        side = self.board.side_to_move
        # 对方将/帅的内部编码: 绝不可被吃
        opp_king = piece(side.opponent(), PieceType.KING)
        for r in range(ROWS):
            for c in range(COLS):
                p = int(self.board.grid[r, c])
                if p == EMPTY:
                    continue
                if piece_color(p) != side:
                    continue
                pt = piece_type(p)
                if pt == PieceType.KING:
                    moves.extend(self._king_moves(r, c))
                elif pt == PieceType.ADVISOR:
                    moves.extend(self._advisor_moves(r, c))
                elif pt == PieceType.ELEPHANT:
                    moves.extend(self._elephant_moves(r, c))
                elif pt == PieceType.KNIGHT:
                    moves.extend(self._knight_moves(r, c))
                elif pt == PieceType.ROOK:
                    moves.extend(self._rook_moves(r, c))
                elif pt == PieceType.CANNON:
                    moves.extend(self._cannon_moves(r, c))
                elif pt == PieceType.PAWN:
                    moves.extend(self._pawn_moves(r, c))
        # 绝对不能吃对方的将/帅 — 将死是终局，不是吃子
        moves = [m for m in moves
                 if int(self.board.grid[m.dst_row, m.dst_col]) != opp_king]
        return moves

    # ── 帅/将 ──────────────────────────────────────────
    def _king_moves(self, r: int, c: int) -> list[Move]:
        moves = []
        side = self.board.side_to_move
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr, nc = r + dr, c + dc
            if not in_board(nr, nc):
                continue
            if not in_palace(nr, nc, side):
                continue
            dst = int(self.board.grid[nr, nc])
            if dst != EMPTY and piece_color(dst) == side:
                continue
            moves.append(Move(r, c, nr, nc))
        return moves

    # ── 士/仕 ──────────────────────────────────────────
    def _advisor_moves(self, r: int, c: int) -> list[Move]:
        moves = []
        side = self.board.side_to_move
        for dr, dc in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            nr, nc = r + dr, c + dc
            if not in_board(nr, nc):
                continue
            if not in_palace(nr, nc, side):
                continue
            dst = int(self.board.grid[nr, nc])
            if dst != EMPTY and piece_color(dst) == side:
                continue
            moves.append(Move(r, c, nr, nc))
        return moves

    # ── 象/相 ──────────────────────────────────────────
    def _elephant_moves(self, r: int, c: int) -> list[Move]:
        moves = []
        side = self.board.side_to_move
        for (dr, dc), (er, ec) in self._ELEPHANT_EYE.items():
            nr, nc = r + dr, c + dc
            if not in_board(nr, nc):
                continue
            # 象不能过河
            if not in_own_half(nr, side):
                continue
            # 象眼 (中点) 不能被堵
            eye_r, eye_c = r + er, c + ec
            if int(self.board.grid[eye_r, eye_c]) != EMPTY:
                continue
            dst = int(self.board.grid[nr, nc])
            if dst != EMPTY and piece_color(dst) == side:
                continue
            moves.append(Move(r, c, nr, nc))
        return moves

    # ── 马 ────────────────────────────────────────────
    def _knight_moves(self, r: int, c: int) -> list[Move]:
        moves = []
        side = self.board.side_to_move
        for leg_dr, leg_dc, dst_dr, dst_dc in self._KNIGHT_DELTAS:
            leg_r, leg_c = r + leg_dr, c + leg_dc
            nr, nc = r + dst_dr, c + dst_dc
            if not in_board(nr, nc):
                continue
            # 马脚 (蹩脚) 检查
            if int(self.board.grid[leg_r, leg_c]) != EMPTY:
                continue
            dst = int(self.board.grid[nr, nc])
            if dst != EMPTY and piece_color(dst) == side:
                continue
            moves.append(Move(r, c, nr, nc))
        return moves

    # ── 车/車 ──────────────────────────────────────────
    def _rook_moves(self, r: int, c: int) -> list[Move]:
        return self._slide_moves(r, c, [(1, 0), (-1, 0), (0, 1), (0, -1)])

    # ── 炮 ────────────────────────────────────────────
    def _cannon_moves(self, r: int, c: int) -> list[Move]:
        """炮: 不吃子时直线滑行，吃子时必须跳过恰好一个炮架。"""
        moves = []
        side = self.board.side_to_move
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            # 非吃子滑行: 遇到第一个棋子停止 (不跳过)
            nr, nc = r + dr, c + dc
            while in_board(nr, nc):
                dst = int(self.board.grid[nr, nc])
                if dst == EMPTY:
                    moves.append(Move(r, c, nr, nc))
                else:
                    break  # 遇到阻挡，不能再走
                nr += dr
                nc += dc

            # 吃子: 先找炮架 (上面停止处的棋子)
            screen_r, screen_c = nr, nc
            if not in_board(screen_r, screen_c) or int(self.board.grid[screen_r, screen_c]) == EMPTY:
                continue  # 没有炮架

            # 跳过炮架后继续搜索第一个棋子 (吃子目标)
            nr, nc = screen_r + dr, screen_c + dc
            while in_board(nr, nc):
                dst = int(self.board.grid[nr, nc])
                if dst != EMPTY:
                    if piece_color(dst) != side:
                        moves.append(Move(r, c, nr, nc))
                    break  # 找到第一个棋子就停 (无论敌我)
                nr += dr
                nc += dc
        return moves

    # ── 兵/卒 ──────────────────────────────────────────
    def _pawn_moves(self, r: int, c: int) -> list[Move]:
        moves = []
        side = self.board.side_to_move
        forward = -1 if side == Color.RED else 1  # 红向前=行号减小(向上), 黑向前=行号增大(向下)
        crossed = not in_own_half(r, side)  # 是否已过河

        # 向前
        nr = r + forward
        if in_board(nr, c):
            dst = int(self.board.grid[nr, c])
            if dst == EMPTY or piece_color(dst) != side:
                moves.append(Move(r, c, nr, c))

        # 过河后可左右
        if crossed:
            for dc in [-1, 1]:
                nc = c + dc
                if in_board(r, nc):
                    dst = int(self.board.grid[r, nc])
                    if dst == EMPTY or piece_color(dst) != side:
                        moves.append(Move(r, c, r, nc))
        return moves

    # ── 直线滑行 (车用) ────────────────────────────────
    def _slide_moves(self, r: int, c: int, directions: list[tuple[int, int]]) -> list[Move]:
        moves = []
        side = self.board.side_to_move
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            while in_board(nr, nc):
                dst = int(self.board.grid[nr, nc])
                if dst == EMPTY:
                    moves.append(Move(r, c, nr, nc))
                else:
                    if piece_color(dst) != side:
                        moves.append(Move(r, c, nr, nc))
                    break  # 遇到棋子就停
                nr += dr
                nc += dc
        return moves

    # ═══════════════════════════════════════════════════════
    # 将军检测
    # ═══════════════════════════════════════════════════════

    def _leaves_king_in_check(self, move: Move) -> bool:
        """模拟执行走法后，己方国王是否被将军。"""
        new_board = self.board.apply_move(move)
        gen = MoveGenerator(new_board)
        return gen.is_in_check(new_board.side_to_move.opponent())  # 走子后轮到对方

    def _find_king(self, side: int) -> Optional[tuple[int, int]]:
        """找到指定方国王的位置。"""
        king_piece = 1 if side == Color.BLACK else 8
        for r in range(ROWS):
            for c in range(COLS):
                if int(self.board.grid[r, c]) == king_piece:
                    return (r, c)
        return None

    def _is_square_attacked(self, row: int, col: int, attacker_side: Color) -> bool:
        """检查格子 (row, col) 是否被 attacker_side 攻击。"""
        return (
            self._attacked_by_king(row, col, attacker_side) or
            self._attacked_by_advisor(row, col, attacker_side) or
            self._attacked_by_elephant(row, col, attacker_side) or
            self._attacked_by_knight(row, col, attacker_side) or
            self._attacked_by_rook(row, col, attacker_side) or
            self._attacked_by_cannon(row, col, attacker_side) or
            self._attacked_by_pawn(row, col, attacker_side) or
            self._attacked_by_flying_general(row, col, attacker_side)
        )

    def _attacked_by_king(self, r: int, c: int, attacker: Color) -> bool:
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr, nc = r + dr, c + dc
            if not in_board(nr, nc):
                continue
            p = int(self.board.grid[nr, nc])
            if piece_color(p) == attacker and piece_type(p) == PieceType.KING:
                return True
        return False

    def _attacked_by_advisor(self, r: int, c: int, attacker: Color) -> bool:
        for dr, dc in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            nr, nc = r + dr, c + dc
            if not in_board(nr, nc):
                continue
            p = int(self.board.grid[nr, nc])
            if piece_color(p) == attacker and piece_type(p) == PieceType.ADVISOR:
                return True
        return False

    def _attacked_by_elephant(self, r: int, c: int, attacker: Color) -> bool:
        for (dr, dc), (er, ec) in self._ELEPHANT_EYE.items():
            nr, nc = r + dr, c + dc
            if not in_board(nr, nc):
                continue
            p = int(self.board.grid[nr, nc])
            if not (piece_color(p) == attacker and piece_type(p) == PieceType.ELEPHANT):
                continue
            eye_r, eye_c = r + er, c + ec
            if int(self.board.grid[eye_r, eye_c]) == EMPTY:
                return True
        return False

    def _attacked_by_knight(self, r: int, c: int, attacker: Color) -> bool:
        for leg_dr, leg_dc, dst_dr, dst_dc in self._KNIGHT_DELTAS:
            nr, nc = r + dst_dr, c + dst_dc
            if not in_board(nr, nc):
                continue
            p = int(self.board.grid[nr, nc])
            if not (piece_color(p) == attacker and piece_type(p) == PieceType.KNIGHT):
                continue
            leg_r, leg_c = r + leg_dr, c + leg_dc
            if int(self.board.grid[leg_r, leg_c]) == EMPTY:
                return True
        return False

    def _attacked_by_rook(self, r: int, c: int, attacker: Color) -> bool:
        """检查直线是否有车攻击。需要检查将帅对面。"""
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr, nc = r + dr, c + dc
            while in_board(nr, nc):
                p = int(self.board.grid[nr, nc])
                if p != EMPTY:
                    if piece_color(p) == attacker and piece_type(p) == PieceType.ROOK:
                        return True
                    break  # 被其他棋子挡住
                nr += dr
                nc += dc
        return False

    def _attacked_by_cannon(self, r: int, c: int, attacker: Color) -> bool:
        """炮必须跳过恰好一个炮架才能攻击。"""
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr, nc = r + dr, c + dc
            # 找炮架
            while in_board(nr, nc):
                p = int(self.board.grid[nr, nc])
                if p != EMPTY:
                    break  # 找到第一个棋子 = 炮架
                nr += dr
                nc += dc
            if not in_board(nr, nc):
                continue
            # 跳过炮架后搜索
            nr, nc = nr + dr, nc + dc
            while in_board(nr, nc):
                p = int(self.board.grid[nr, nc])
                if p != EMPTY:
                    if piece_color(p) == attacker and piece_type(p) == PieceType.CANNON:
                        return True
                    break
                nr += dr
                nc += dc
        return False

    def _attacked_by_pawn(self, r: int, c: int, attacker: Color) -> bool:
        """兵/卒攻击方向取决于是否过河。"""
        forward = -1 if attacker == Color.RED else 1  # 兵的"前"是敌人的方向

        # 检查正前方 (即兵向我方走)
        nr, nc = r - forward, c
        if in_board(nr, nc):
            p = int(self.board.grid[nr, nc])
            if piece_color(p) == attacker and piece_type(p) == PieceType.PAWN:
                return True

        # 只有过河后的兵/卒可以左右攻击。
        if not in_own_half(r, attacker):
            for dc in [-1, 1]:
                nc_check = c + dc
                if in_board(r, nc_check):
                    p = int(self.board.grid[r, nc_check])
                    if piece_color(p) == attacker and piece_type(p) == PieceType.PAWN:
                        return True
        return False

    def _attacked_by_flying_general(self, row: int, col: int, attacker: Color) -> bool:
        """将帅对面: 两王在同一列且中间无遮挡。"""
        king_piece = 1 if attacker == Color.BLACK else 8
        defender_king = 8 if attacker == Color.BLACK else 1

        # 找到攻击方的王
        attacker_king_pos = None
        for r in range(ROWS):
            for c2 in range(COLS):
                if int(self.board.grid[r, c2]) == king_piece:
                    attacker_king_pos = (r, c2)
                    break
            if attacker_king_pos:
                break

        if attacker_king_pos is None:
            return False

        ak_r, ak_c = attacker_king_pos

        # 攻击方的王与目标格 (被检查的是己方王) 在同一列?
        # 注意: 这是用于检查自己王是否被攻击, 所以 (row,col) 是己方王位置
        if ak_c != col:
            return False

        # 检查两王之间是否有棋子
        min_r, max_r = min(ak_r, row), max(ak_r, row)
        for mid_r in range(min_r + 1, max_r):
            if int(self.board.grid[mid_r, col]) != EMPTY:
                return False
        return True  # 飞将成立
