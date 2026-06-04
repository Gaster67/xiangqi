"""
竞技场 — 新旧模型对弈评估
"""

import torch
import numpy as np
from typing import Optional

from engine.game import Game
from engine.move import Move
from engine.board import Board
from engine.move_gen import MoveGenerator
from engine.constants import Color
from engine.rules import GameResult

from network.resnet import XiangqiNet
from network.move_encoder import MoveEncoder
from network.board_tensor import board_to_tensor

from mcts.search import run_mcts, MCTSConfig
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

            # 选择最佳走法 (温度小时接近 argmax)
            if mcts_cfg.temperature < 1e-6:
                best_idx = int(np.argmax(pi))
            else:
                pi_temp = pi ** (1.0 / mcts_cfg.temperature)
                pi_temp /= pi_temp.sum()
                best_idx = int(np.random.choice(len(pi_temp), p=pi_temp))

            src_r, src_c, dst_r, dst_c = self.encoder.decode(best_idx)
            move = Move(src_r, src_c, dst_r, dst_c)

            if move not in game.legal_moves:
                # 非法走法 (应该是 masked 了, 这里做防御)
                # 随机选一个合法走法
                legal = game.legal_moves
                if not legal:
                    break
                move = legal[np.random.randint(len(legal))]

            game.make_move(move)
            move_count += 1

        return game._result, move_count
