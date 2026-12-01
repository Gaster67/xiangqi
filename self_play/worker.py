"""
自对弈 Worker — 运行 MCTS 自对弈生成训练数据
"""

import numpy as np
import torch
from dataclasses import dataclass
from typing import Optional

from engine.board import Board
from engine.game import Game
from engine.constants import Color
from engine.move import Move

from network.resnet import XiangqiNet
from network.move_encoder import MoveEncoder
from network.board_tensor import board_to_tensor

from mcts.search import run_mcts, select_move_from_policy, MCTSConfig


@dataclass
class SelfPlayConfig:
    """自对弈超参数。"""
    temperature_init: float = 1.0     # 开局温度 (鼓励探索)
    temperature_final: float = 0.1    # 残局温度 (偏向最优)
    temperature_cutoff: int = 30      # 前 N 回合用高温, 之后用低温
    max_moves: int = 200              # 最大回合数 (防止无限循环)
    resign_threshold: float = -0.9    # 价值 < 此值则认输


class SelfPlayWorker:
    """用 MCTS + NN 完成一局自对弈，生成训练样本。"""

    def __init__(self, net: XiangqiNet, encoder: MoveEncoder,
                 mcts_config: MCTSConfig, sp_config: SelfPlayConfig,
                 device: torch.device):
        self.net = net
        self.encoder = encoder
        self.mcts_config = mcts_config
        self.sp_config = sp_config
        self.device = device

    def play_game(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """运行一局自对弈。

        Returns:
            training_examples: [(board_tensor, pi, z_adjusted), ...]
            每个样本的 z 从该局面走子方视角表示。
        """
        game = Game()
        examples: list[tuple[np.ndarray, np.ndarray, float]] = []
        outcome: int | None = None

        move_count = 0
        while not game.is_over() and move_count < self.sp_config.max_moves:
            # 选择温度
            temperature = (
                self.sp_config.temperature_init
                if move_count < self.sp_config.temperature_cutoff
                else self.sp_config.temperature_final
            )

            # MCTS 搜索
            mcts_temp_config = MCTSConfig(
                num_simulations=self.mcts_config.num_simulations,
                c_puct=self.mcts_config.c_puct,
                dirichlet_alpha=self.mcts_config.dirichlet_alpha,
                dirichlet_epsilon=self.mcts_config.dirichlet_epsilon,
                temperature=temperature,
            )

            pi = run_mcts(
                game.board, self.net, self.encoder,
                mcts_temp_config, self.device, add_noise=True,
            )

            # 记录样本 (board_tensor, pi)
            board_t = board_to_tensor(game.board)
            examples.append((board_t, pi, None))  # z 稍后填入

            # 认输检测：使用当前走子方视角的 NN value。
            board_t_copy = board_to_tensor(game.board)
            x = torch.from_numpy(board_t_copy).unsqueeze(0).to(self.device)
            legal_mask = self.encoder.legal_mask(game.legal_moves)
            with torch.no_grad():
                _, value = self.net.inference(x, legal_mask)

            if value < self.sp_config.resign_threshold:
                # 认输时局面尚未由规则引擎结束，直接按认输方计算结果。
                resigned_side = game.board.side_to_move
                outcome = -1 if resigned_side == Color.RED else 1
                break

            # 采样并执行走法
            move = select_move_from_policy(pi, self.encoder)
            game.make_move(move)
            move_count += 1

        # ── 填入 z 值 ──
        if outcome is None:
            # 达到 max_moves 的未结束对局按和棋处理。
            outcome = game.outcome()  # 1=红胜, -1=黑胜, 0=和
        result_examples = []
        for board_t, pi, _ in examples:
            # 从该局面走子方视角调整 z
            # 注意: examples 是交替红/黑视角的
            # board_t[14] 通道指示走子方 (全1=黑), 取第一个元素
            side_is_black = board_t[14, 0, 0] > 0.5
            z = outcome if not side_is_black else -outcome
            result_examples.append((board_t, pi, float(z)))

        return result_examples
