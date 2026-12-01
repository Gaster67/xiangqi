"""
MCTS 搜索 — AlphaZero 风格的蒙特卡洛树搜索
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import Optional

import torch

from engine.board import Board
from engine.move import Move
from engine.move_gen import MoveGenerator
from engine.rules import GameResult, get_game_outcome
from engine.constants import Color

from network.resnet import XiangqiNet
from network.move_encoder import MoveEncoder
from network.board_tensor import board_to_tensor

from .node import MCTSNode
from .puct import add_dirichlet_noise


@dataclass
class MCTSConfig:
    """MCTS 搜索超参数。"""
    num_simulations: int = 800       # 每次搜索的模拟次数
    c_puct: float = 2.0              # PUCT 探索常数
    dirichlet_alpha: float = 0.3     # Dirichlet 噪声 alpha
    dirichlet_epsilon: float = 0.25  # Dirichlet 噪声混合比
    temperature: float = 1.0         # 策略温度
    virtual_loss: int = 1            # 虚拟损失值 (并行 MCTS 用)


def run_mcts(root_state: Board, net: XiangqiNet, encoder: MoveEncoder,
             config: MCTSConfig, device: torch.device,
             add_noise: bool = False) -> np.ndarray:
    """运行 MCTS 搜索，返回改进的策略 π。

    Args:
        root_state: 根局面
        net: 神经网络 (推理模式)
        encoder: 走法编码器
        config: MCTS 配置
        device: torch device
        add_noise: 是否添加 Dirichlet 噪声 (训练时为 True)

    Returns:
        π: np.ndarray shape (vocab_size,) — 走法概率分布
    """
    if config.num_simulations <= 0:
        raise ValueError("MCTS 模拟次数必须大于 0")
    net.eval()

    # ── 1. 创建根节点 ──
    root = MCTSNode()
    move_gen = MoveGenerator(root_state)
    legal_moves = move_gen.legal_moves()

    # 终局: 返回空 policy
    if not legal_moves:
        return np.zeros(encoder.vocab_size, dtype=np.float32)

    # ── 2. 展开根节点 ──
    board_t = board_to_tensor(root_state)
    x = torch.from_numpy(board_t).unsqueeze(0).to(device)
    legal_mask = encoder.legal_mask(legal_moves)

    with torch.no_grad():
        policy_probs, _ = net.inference(x, legal_mask)
    policy_probs = policy_probs.cpu().numpy()

    # 为每个合法走法创建子节点
    prior_dict = {}
    for move in legal_moves:
        idx = encoder.encode(move.src_row, move.src_col,
                             move.dst_row, move.dst_col)
        prior_dict[idx] = float(policy_probs[idx])

    # ── 3. Dirichlet 噪声 ──
    if add_noise:
        prior_dict = add_dirichlet_noise(
            prior_dict,
            alpha=config.dirichlet_alpha,
            epsilon=config.dirichlet_epsilon,
        )

    root.expand(prior_dict)

    # ── 4. MCTS 模拟循环 ──
    for _ in range(config.num_simulations):
        node = root
        state = root_state
        search_path: list[MCTSNode] = [root]
        search_moves: list[int] = []  # move_idx 列表

        # ── SELECT ──
        while node.is_expanded and node.children is not None and len(node.children) > 0:
            move_idx, child = node.select_child(config.c_puct)
            # 应用选中走法的虚拟损失
            child.add_virtual_loss(config.virtual_loss)
            search_moves.append(move_idx)

            # 解码走法并应用到棋盘
            src_r, src_c, dst_r, dst_c = encoder.decode(move_idx)
            move = Move(src_r, src_c, dst_r, dst_c)
            state = state.apply_move(move)

            node = child
            search_path.append(node)

        # ── EXPAND & EVALUATE ──
        leaf_move_gen = MoveGenerator(state)
        leaf_moves = leaf_move_gen.legal_moves()

        # 检查终局
        outcome = get_game_outcome(state, leaf_move_gen, halfmove_clock=state.halfmove_clock)
        if outcome != GameResult.NONE:
            if outcome == GameResult.DRAW:
                value = 0.0
            elif outcome == GameResult.RED_WIN:
                value = 1.0 if state.side_to_move == Color.RED else -1.0
            else:  # BLACK_WIN
                value = 1.0 if state.side_to_move == Color.BLACK else -1.0
        else:
            # NN 评估
            board_t = board_to_tensor(state)
            x = torch.from_numpy(board_t).unsqueeze(0).to(device)
            leaf_mask = encoder.legal_mask(leaf_moves)

            with torch.no_grad():
                leaf_probs, value = net.inference(x, leaf_mask)
            leaf_probs = leaf_probs.cpu().numpy()

            # 展开叶节点
            leaf_prior_dict = {}
            for move in leaf_moves:
                idx = encoder.encode(move.src_row, move.src_col,
                                     move.dst_row, move.dst_col)
                leaf_prior_dict[idx] = float(leaf_probs[idx])

            node.expand(leaf_prior_dict)

        # ── BACKPROPAGATE ──
        # 从叶节点向上反向传播, 每层翻转价值符号
        for n in reversed(search_path):
            n.update(value)
            n.remove_virtual_loss(config.virtual_loss)
            value = -value  # 下一层是对方视角

    # ── 5. 从根节点访问计数计算 π ──
    return encoder.policy_from_visit_counts(
        root.child_visits(),
        temperature=config.temperature,
    )


def select_move_from_policy(pi: np.ndarray, encoder: MoveEncoder,
                            temperature: float = 1.0) -> Move:
    """从策略分布中采样一步走法。

    Args:
        pi: 走法概率分布 (vocab_size,)
        encoder: 走法编码器
        temperature: 采样温度

    Returns:
        采样的 Move
    """
    peak = float(pi.max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("策略分布为空或无效")
    if temperature < 1e-8:
        # 确定性选择
        best_idx = int(np.argmax(pi))
    else:
        # 温度采样
        pi_temp = np.power(pi.astype(np.float64) / peak, 1.0 / temperature)
        pi_temp /= pi_temp.sum()
        best_idx = int(np.random.choice(len(pi_temp), p=pi_temp))

    src_r, src_c, dst_r, dst_c = encoder.decode(best_idx)
    return Move(src_r, src_c, dst_r, dst_c)
