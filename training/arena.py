"""
竞技场 — 新旧模型对弈评估
"""

import torch
from typing import Optional

from engine.game import Game
from engine.board import Board
from engine.move_gen import MoveGenerator
from engine.constants import Color
from engine.rules import GameResult

from network.resnet import XiangqiNet
from network.move_encoder import MoveEncoder
from network.board_tensor import board_to_tensor

from mcts.search import run_mcts, select_move_from_policy, MCTSConfig
from config import ArenaConfig


class PitArena:
    """在两个模型之间进行多局对弈，统计胜负。

    每个模型各执红黑方半局，消除先手优势。
    """

    def __init__(self, encoder: MoveEncoder, config: ArenaConfig,
                 device: torch.device):
        self.encoder = encoder
        self.config = config
        self.device = device

    def evaluate(self, champion: XiangqiNet,
                 challenger: XiangqiNet) -> dict:
        """评估挑战者 vs 冠军。

        Returns:
            {
                'challenger_wins': int,
                'champion_wins': int,
                'draws': int,
                'challenger_win_rate': float,
                'n_games': int,
            }
        """
        if self.config.num_games <= 0:
            raise ValueError("评估对局数必须大于 0")
        mcts_cfg = MCTSConfig(
            num_simulations=self.config.mcts_simulations,
            c_puct=self.config.c_puct,
            temperature=self.config.temperature,
        )

        challenger_wins = 0
        champion_wins = 0
        draws = 0

        champion.eval()
        challenger.eval()

        print(f"[Arena] Starting {self.config.num_games} evaluation games...")
        print(f"  MCTS sims: {self.config.mcts_simulations}, "
              f"temp: {self.config.temperature}")

        for i in range(self.config.num_games):
            # 轮流执先手
            if i % 2 == 0:
                red_net, black_net = challenger, champion
            else:
                red_net, black_net = champion, challenger

            result, n_moves = self._play_one_game(
                red_net, black_net, mcts_cfg,
            )

            challenger_is_red = (i % 2 == 0)
            if result == GameResult.RED_WIN:
                if challenger_is_red:
                    challenger_wins += 1
                else:
                    champion_wins += 1
            elif result == GameResult.BLACK_WIN:
                if challenger_is_red:
                    champion_wins += 1
                else:
                    challenger_wins += 1
            else:
                draws += 1

            if (i + 1) % 20 == 0:
                total = i + 1
                wr = challenger_wins / max(total, 1)
                print(f"  [Arena] {total}/{self.config.num_games} games, "
                      f"challenger WR: {wr:.3f} "
                      f"(W:{challenger_wins} L:{champion_wins} D:{draws})")

        total = challenger_wins + champion_wins + draws
        wr = challenger_wins / max(total, 1) if total > 0 else 0.0

        print(f"[Arena] Final: challenger WR={wr:.3f} "
              f"({challenger_wins}W/{champion_wins}L/{draws}D)")

        return {
            'challenger_wins': challenger_wins,
            'champion_wins': champion_wins,
            'draws': draws,
            'challenger_win_rate': wr,
            'n_games': total,
        }

    def _play_one_game(self, red_net: XiangqiNet,
                       black_net: XiangqiNet,
                       mcts_cfg: MCTSConfig) -> tuple[int, int]:
        """执行一局对弈。

        Returns:
            (game_result, num_moves)
        """
        game = Game()
        move_count = 0

        while not game.is_over() and move_count < self.config.max_moves:
            current_net = red_net if game.board.side_to_move == Color.RED else black_net

            pi = run_mcts(
                game.board, current_net, self.encoder,
                mcts_cfg, self.device, add_noise=False,
            )

            move = select_move_from_policy(pi, self.encoder)
            game.make_move(move)
            move_count += 1

        # 达到步数上限仍未结束时，按和棋返回，避免暴露内部状态并误报进行中。
        result = game.result if game.is_over() else GameResult.DRAW
        return result, move_count
