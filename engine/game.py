"""
高层 Game 类 — 管理对局流程
"""

from typing import Optional

from .constants import Color
from .board import Board
from .move import Move
from .move_gen import MoveGenerator
from .rules import GameResult, RepetitionDetector, get_game_outcome


class Game:
    """一局中国象棋。

    Usage:
        game = Game()
        while not game.is_over():
            move = choose_move(game.legal_moves())
            game.make_move(move)
        print(game.outcome())
    """

    def __init__(self, fen: str | None = None):
        self.board = Board(fen)
        self.move_gen = MoveGenerator(self.board)
        self.rep_detector = RepetitionDetector()
        self.rep_detector.record(self.board)

        self._move_history: list[Move] = []
        self._board_history: list[Board] = [self.board]
        self._result: int = GameResult.NONE

    # ── 属性 ────────────────────────────────────────────
    @property
    def legal_moves(self) -> list[Move]:
        return self.move_gen.legal_moves()

    @property
    def move_number(self) -> int:
        """当前已走回合数 (每方各走一步 = 1 回合)。"""
        return self.board.fullmove_number

    @property
    def result(self) -> int:
        return self._result

    # ── 操作 ────────────────────────────────────────────
    def make_move(self, move: Move) -> Board:
        """执行走法，更新游戏状态。"""
        assert self._result == GameResult.NONE, "Game is already over"

        self._move_history.append(move)
        self.board = self.board.apply_move(move)
        self._board_history.append(self.board)

        self.move_gen = MoveGenerator(self.board)
        self.rep_detector.record(self.board)

        self._result = get_game_outcome(
            self.board, self.move_gen,
            halfmove_clock=self.board.halfmove_clock,
            rep_detector=self.rep_detector,
        )
        return self.board

    def undo_move(self) -> Move | None:
        """撤销上一步。"""
        if len(self._move_history) == 0:
            return None
        self._move_history.pop()
        self._board_history.pop()
        self.board = self._board_history[-1]
        self.move_gen = MoveGenerator(self.board)
        # 悔棋后从当前棋谱重建重复局面计数，避免旧分支污染后续判和。
        self.rep_detector.clear()
        for board in self._board_history:
            self.rep_detector.record(board)
        self._result = GameResult.NONE
        return self._move_history[-1] if self._move_history else None

    # ── 终局 ────────────────────────────────────────────
    def is_over(self) -> bool:
        return self._result != GameResult.NONE

    def outcome(self) -> int:
        """返回终局结果，从红方视角: +1=红胜, -1=黑胜, 0=和棋。

        注意: 训练时黑方局面需将 z 取反。
        """
        if self._result == GameResult.RED_WIN:
            return 1
        elif self._result == GameResult.BLACK_WIN:
            return -1
        elif self._result == GameResult.DRAW:
            return 0
        return 0  # 未终局默认

    def outcome_str(self) -> str:
        if self._result == GameResult.NONE:
            return "进行中"
        o = self.outcome()
        if o == 1:
            return "红方胜"
        elif o == -1:
            return "黑方胜"
        elif o == 0:
            return "和棋"
        return "进行中"

    # ── 显示 ────────────────────────────────────────────
    def display(self) -> str:
        return self.board.display()

    def __repr__(self) -> str:
        return f"Game(fen='{self.board.to_fen()}', result={self.outcome_str()})"
