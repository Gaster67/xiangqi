"""
中国象棋 AlphaZero AI — 主入口

用法:
  python main.py train              # 完整训练流水线
  python main.py play               # 人机对弈
  python main.py evaluate A.pt B.pt # 模型对战评估
  python main.py selfplay N         # 生成 N 局自对弈数据
"""

import os
import sys

# 必须在 import torch 前设置，解决 Windows OMP DLL 冲突
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import random
import argparse
from copy import deepcopy
import numpy as np
import torch

from config import (
    DEVICE, CHECKPOINT_DIR,
    mcts_config, network_config, self_play_config,
    train_config, buffer_config, arena_config, pipeline_config,
    MCTSConfig, NetworkConfig, SelfPlayConfig, TrainConfig, ArenaConfig,
)
from engine.board import Board
from engine.game import Game
from engine.move import Move
from engine.move_gen import MoveGenerator
from engine.constants import Color
from engine.rules import GameResult

from network.move_encoder import MoveEncoder
from network.resnet import XiangqiNet
from network.board_tensor import board_to_tensor

from mcts.search import run_mcts, select_move_from_policy
from mcts.node import MCTSNode

from self_play.worker import SelfPlayWorker
from self_play.buffer import ReplayBuffer

from training.trainer import Trainer
from training.arena import PitArena
from training.checkpoint import (
    save_checkpoint, load_checkpoint, load_model,
    get_best_model_path, get_latest_model_path, get_iteration_path,
)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═══════════════════════════════════════════════════════════
# 训练流水线
# ═══════════════════════════════════════════════════════════

def cmd_train(args):
    """完整 AlphaZero 训练流水线。"""
    set_seed(pipeline_config.seed)

    # 不同模式使用独立检查点目录，避免互相覆盖
    if args.mid:
        ckpt_dir = os.path.join(CHECKPOINT_DIR, 'mid')
    elif args.tiny:
        ckpt_dir = os.path.join(CHECKPOINT_DIR, 'tiny')
    else:
        ckpt_dir = CHECKPOINT_DIR
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"[Main] Device: {DEVICE}")
    print(f"[Main] Checkpoint dir: {ckpt_dir}")

    # Fast mode: override configs for quick CPU testing
    if args.fast:
        print("[Main] ⚡ Fast mode — reduced games for quick testing")
        pipeline_config.min_buffer_games = 5
        pipeline_config.max_iterations = 3
        self_play_config.games_per_iteration = 5
        mcts_config.num_simulations = 100
        arena_config.num_games = 10
        arena_config.mcts_simulations = 50
        train_config.steps_per_iteration = 200
        train_config.batch_size = 256

    # Tiny mode: ultra-small network + minimal settings for practical CPU training
    if args.tiny:
        print("[Main] 🐜 Tiny mode — small network (64f/3b) + minimal sims for CPU")
        pipeline_config.min_buffer_games = 3
        pipeline_config.max_iterations = 999999  # 不限轮，手动 Ctrl+C 停止
        self_play_config.games_per_iteration = 3
        self_play_config.max_moves = 300         # 减少平局
        mcts_config.num_simulations = 50
        arena_config.num_games = 6
        arena_config.mcts_simulations = 25
        train_config.steps_per_iteration = 100
        train_config.batch_size = 256

    # Mid mode: balanced network + meaningful MCTS for practical CPU learning
    if args.mid:
        print("[Main] 🐅 Mid mode — medium network (128f/5b) + 300 sims for CPU")
        pipeline_config.min_buffer_games = 10
        pipeline_config.max_iterations = 999999  # 不限轮，手动 Ctrl+C 停止
        self_play_config.games_per_iteration = 10
        self_play_config.max_moves = 300         # 减少平局
        mcts_config.num_simulations = 300        # 300 次模拟产生有意义信号
        arena_config.num_games = 20
        arena_config.mcts_simulations = 100      # 评估用 100 次模拟
        train_config.steps_per_iteration = 200
        train_config.batch_size = 256

    # ── 进度打印间隔（根据局数自适应）──
    warmup_interval = max(1, pipeline_config.min_buffer_games // 5)
    selfplay_interval = max(1, self_play_config.games_per_iteration // 5)

    # 初始化
    encoder = MoveEncoder()
    net_config = NetworkConfig(vocab_size=encoder.vocab_size)

    # Tiny: 缩小网络架构 (64通道/3残差块 vs 默认256/10)，推理快 ~50 倍
    if args.tiny:
        net_config.num_filters = 64
        net_config.num_res_blocks = 3
        net_config.policy_head_filters = 16
        net_config.value_head_filters = 16
        net_config.value_hidden = 128

    # Mid: 中等网络 (128通道/5残差块)，推理 ~4ms，约 4 倍于 tiny
    if args.mid:
        net_config.num_filters = 128
        net_config.num_res_blocks = 5
        net_config.policy_head_filters = 24
        net_config.value_head_filters = 24
        net_config.value_hidden = 192

    net = XiangqiNet(net_config).to(DEVICE)
    buffer = ReplayBuffer(max_size=buffer_config.max_size)

    best_model_path = get_best_model_path(ckpt_dir)
    latest_model_path = get_latest_model_path(ckpt_dir)
    buffer_path = os.path.join(ckpt_dir, 'buffer.npz')

    # 尝试从检查点恢复
    start_iteration = 0
    champion_iteration = None
    resume_optimizer_state = None
    resume_scheduler_state = None
    resume_global_step = 0
    state = None

    if os.path.exists(latest_model_path):
        print(f"[Main] Resuming from {latest_model_path}")
        state = load_checkpoint(latest_model_path, DEVICE)
        start_iteration = state['iteration'] + 1

    if state is not None and 'champion_iteration' in state:
        champion_iteration = state['champion_iteration']
        net.load_state_dict(state['model_state_dict'])
    elif os.path.exists(best_model_path):
        # 旧版在评估前保存 latest.pt，只从 best.pt 恢复已晋升的权重。
        print(f"[Main] Loading best model from {best_model_path}")
        champion_state = load_checkpoint(best_model_path, DEVICE, net=net)
        champion_iteration = champion_state['iteration']
        start_iteration = max(start_iteration, champion_iteration + 1)
        if state is not None and state['iteration'] != champion_iteration:
            state = None
    else:
        # 没有晋升记录时，用相同种子重建初始冠军。
        print("[Main] Calibrating BatchNorm running stats...")
        net.calibrate_batchnorm(DEVICE)
        state = None

    if state is not None:
        resume_optimizer_state = state.get('optimizer_state_dict')
        resume_scheduler_state = state.get('scheduler_state_dict')
        resume_global_step = state.get('global_step', 0)

    # 恢复经验回放缓冲区
    if start_iteration > 0 and os.path.exists(buffer_path):
        loaded = buffer.load(buffer_path)
        if loaded:
            print(f"[Main] Buffer restored: {buffer.stats()}")

    # 初始预热: 用随机 NN + MCTS 生成一些初始数据
    if len(buffer) < buffer_config.min_size_for_training and start_iteration == 0:
        print(f"[Main] Warm-up: generating {pipeline_config.min_buffer_games} games...")
        warm_worker = SelfPlayWorker(
            net, encoder, mcts_config, self_play_config, DEVICE,
        )
        for i in range(pipeline_config.min_buffer_games):
            examples = warm_worker.play_game()
            buffer.push(examples)
            if (i + 1) % warmup_interval == 0:
                print(f"  Warm-up: {i + 1}/{pipeline_config.min_buffer_games} games, "
                      f"buffer: {len(buffer)}")

    # 如果从 checkpoint 恢复但已达上限，自动扩增迭代数
    if start_iteration > 0 and start_iteration >= pipeline_config.max_iterations:
        pipeline_config.max_iterations = start_iteration + (5 if args.tiny else 10)
        print(f"[Main] Auto-extending max_iterations to {pipeline_config.max_iterations}")

    # 主训练循环
    for iteration in range(start_iteration, pipeline_config.max_iterations):
        print(f"\n{'='*60}")
        print(f"[Main] Iteration {iteration + 1}/{pipeline_config.max_iterations}")
        print(f"{'='*60}")

        # ── Phase 1: 自对弈 ──
        print(f"[Main] Phase 1: Self-play ({self_play_config.games_per_iteration} games)")
        net.eval()
        worker = SelfPlayWorker(
            net, encoder, mcts_config, self_play_config, DEVICE,
        )
        for i in range(self_play_config.games_per_iteration):
            examples = worker.play_game()
            buffer.push(examples)
            if (i + 1) % selfplay_interval == 0:
                print(f"  Self-play: {i + 1}/{self_play_config.games_per_iteration} "
                      f"games, buffer: {len(buffer)}, "
                      f"last game length: {len(examples)} moves")
        print(f"  Buffer stats: {buffer.stats()}")

        # ── Phase 2: 训练 ──
        print(f"[Main] Phase 2: Training ({train_config.steps_per_iteration} steps)")
        challenger = XiangqiNet(net_config).to(DEVICE)
        challenger.load_state_dict(net.state_dict())  # 从当前冠军复制

        trainer = Trainer(challenger, buffer, train_config, DEVICE)
        if resume_optimizer_state is not None:
            # 挑战者训练时可能原地更新动量，保留一份与冠军匹配的状态。
            trainer.optimizer.load_state_dict(deepcopy(resume_optimizer_state))
        if resume_scheduler_state is not None:
            trainer.scheduler.load_state_dict(resume_scheduler_state)
        trainer.global_step = resume_global_step

        metrics = trainer.train(ckpt_dir, iteration)
        print(f"  Training done: {metrics}")

        # ── Phase 3: 评估 ──
        print(f"[Main] Phase 3: Arena evaluation ({arena_config.num_games} games)")
        arena = PitArena(encoder, arena_config, DEVICE)
        result = arena.evaluate(net, challenger)
        wr = result['challenger_win_rate']
        promoted = wr >= arena_config.win_rate_threshold

        if promoted:
            print(f"[Main] ✓ Challenger promoted! WR={wr:.3f} >= {arena_config.win_rate_threshold}")
            net.load_state_dict(challenger.state_dict())  # 下一轮自对弈用新模型
            champion_iteration = iteration
            resume_optimizer_state = trainer.optimizer.state_dict()
            resume_scheduler_state = trainer.scheduler.state_dict()
            resume_global_step = trainer.global_step
        else:
            print(f"[Main] ✗ Challenger rejected. WR={wr:.3f} < {arena_config.win_rate_threshold}")

        # 评估结束后保存可续跑状态，权重、优化器和调度器都对应当前冠军。
        buffer.save(buffer_path)
        checkpoint_extra = {
            'champion_iteration': champion_iteration,
            'scheduler_state_dict': resume_scheduler_state,
            'global_step': resume_global_step,
        }
        if resume_optimizer_state is not None:
            checkpoint_extra['optimizer_state_dict'] = resume_optimizer_state
        save_checkpoint(net, None, iteration, path=latest_model_path, extra=checkpoint_extra)

        if promoted:
            save_checkpoint(net, None, iteration, path=best_model_path)
        if (promoted and not pipeline_config.save_latest_only) or (iteration + 1) % 10 == 0:
            save_checkpoint(net, None, iteration, path=get_iteration_path(ckpt_dir, iteration))

    print(f"\n[Main] 训练结束，续跑检查点：{latest_model_path}")
    if champion_iteration is not None:
        print(f"[Main] 冠军模型：{best_model_path}")


# ═══════════════════════════════════════════════════════════
# 人机对弈
# ═══════════════════════════════════════════════════════════

def cmd_play(args):
    """人机对弈模式。"""
    set_seed(pipeline_config.seed)

    encoder = MoveEncoder()
    net_config = NetworkConfig(vocab_size=encoder.vocab_size)

    # 加载模型
    model_path = args.model or get_best_model_path(CHECKPOINT_DIR)
    if args.model or os.path.exists(model_path):
        print(f"[Play] Loading model: {model_path}")
        net, _ = load_model(model_path, DEVICE, net_config)
    else:
        net = XiangqiNet(net_config).to(DEVICE)
        print(f"[Play] Warning: model not found at {model_path}, using random weights")
    net.eval()

    # 选择人机颜色
    human_color = Color.RED if args.color == 'red' else Color.BLACK
    ai_color = human_color.opponent()

    game = Game()
    play_mcts_config = MCTSConfig(
        num_simulations=args.sims,
        c_puct=mcts_config.c_puct,
        temperature=0.1,
    )

    print(f"[Play] You play {'红方' if human_color == Color.RED else '黑方'}")
    print(f"[Play] AI uses {play_mcts_config.num_simulations} MCTS simulations")
    print()

    while not game.is_over():
        print(game.board.display())
        print()

        if game.board.side_to_move == human_color:
            # 人类走棋
            legal = game.legal_moves
            print(f"Legal moves ({len(legal)}):")
            for i, m in enumerate(legal):
                print(f"  {i}: {m.to_ucci()}  [{m}]", end="")
                if (i + 1) % 4 == 0:
                    print()
            print()

            while True:
                try:
                    choice = input("Choose move (index): ").strip()
                    if choice.lower() == 'q':
                        print("Quit.")
                        return
                    idx = int(choice)
                    if 0 <= idx < len(legal):
                        move = legal[idx]
                        break
                    print(f"Invalid index. Choose 0-{len(legal)-1}")
                except ValueError:
                    # 尝试 UCCI 格式
                    try:
                        col_names = "abcdefghi"
                        src_col = col_names.index(choice[0])
                        src_row = int(choice[1])
                        dst_col = col_names.index(choice[2])
                        dst_row = int(choice[3])
                        move = Move(src_row, src_col, dst_row, dst_col)
                        if move in legal:
                            break
                        print("Illegal move, try again.")
                    except (ValueError, IndexError):
                        print("Invalid format. Use index or UCCI (e.g. 'b0c2')")

            game.make_move(move)
        else:
            # AI 走棋
            print("AI is thinking...")
            pi = run_mcts(
                game.board, net, encoder, play_mcts_config,
                DEVICE, add_noise=False,
            )
            move = select_move_from_policy(pi, encoder)
            print(f"AI plays: {move.to_ucci()}  [{move}]")
            game.make_move(move)
            print()

    # 终局
    print(game.board.display())
    print(f"\nGame over: {game.outcome_str()}")


# ═══════════════════════════════════════════════════════════
# 模型对战评估
# ═══════════════════════════════════════════════════════════

def cmd_evaluate(args):
    """评估两个模型的对战胜率。"""
    set_seed(pipeline_config.seed)

    encoder = MoveEncoder()
    net_config = NetworkConfig(vocab_size=encoder.vocab_size)

    print(f"[Evaluate] Loading model A: {args.model_a}")
    model_a, _ = load_model(args.model_a, DEVICE, net_config)
    print(f"[Evaluate] Loading model B: {args.model_b}")
    model_b, _ = load_model(args.model_b, DEVICE, net_config)

    arena_cfg = ArenaConfig(
        num_games=args.games,
        mcts_simulations=args.sims,
        temperature=0.1,
    )
    arena = PitArena(encoder, arena_cfg, DEVICE)
    result = arena.evaluate(model_a, model_b)
    print(f"\n模型 A 胜率：{result['champion_wins'] / result['n_games']:.3f}")
    print(f"模型 B 胜率：{result['challenger_win_rate']:.3f}")


# ═══════════════════════════════════════════════════════════
# 生成自对弈数据
# ═══════════════════════════════════════════════════════════

def cmd_selfplay(args):
    """生成自对弈数据并保存。"""
    set_seed(pipeline_config.seed)

    encoder = MoveEncoder()
    net_config = NetworkConfig(vocab_size=encoder.vocab_size)

    model_path = args.model or get_best_model_path(CHECKPOINT_DIR)
    if args.model or os.path.exists(model_path):
        print(f"[SelfPlay] Loading model: {model_path}")
        net, _ = load_model(model_path, DEVICE, net_config)
    else:
        net = XiangqiNet(net_config).to(DEVICE)
        print(f"[SelfPlay] 未找到默认模型 {model_path}，使用随机权重")
    net.eval()

    n_games = args.n_games or 100
    worker = SelfPlayWorker(net, encoder, mcts_config, self_play_config, DEVICE)

    all_examples = []
    for i in range(n_games):
        examples = worker.play_game()
        all_examples.extend(examples)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n_games} games, {len(all_examples)} examples total")

    # 保存
    import pickle
    output_path = args.output or "selfplay_data.pkl"
    with open(output_path, 'wb') as f:
        pickle.dump(all_examples, f)
    print(f"[SelfPlay] Saved {len(all_examples)} examples to {output_path}")


# ═══════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="中国象棋 AlphaZero AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train                    # Start full training pipeline
  python main.py play                     # Play against AI (console)
  python main.py gui                      # Play with graphical board
  python main.py play --color black       # Play as black
  python main.py evaluate A.pt B.pt       # Evaluate two models
  python main.py selfplay 100             # Generate 100 self-play games
        """,
    )

    subparsers = parser.add_subparsers(dest='command', help='Command')

    # train
    train_parser = subparsers.add_parser('train', help='Run full training pipeline')
    train_parser.add_argument('--fast', action='store_true',
                              help='Fast test mode: reduced games/sims/iterations for CPU testing')
    train_parser.add_argument('--tiny', action='store_true',
                              help='Tiny mode: small network (64f/3b) + minimal sims for CPU training')
    train_parser.add_argument('--mid', action='store_true',
                              help='Mid mode: medium network (128f/5b) + 300 sims for practical CPU learning')

    # play
    play_parser = subparsers.add_parser('play', help='Play against AI')
    play_parser.add_argument('--model', type=str, help='Model checkpoint path')
    play_parser.add_argument('--color', choices=['red', 'black'], default='red',
                             help='Your color (default: red)')
    play_parser.add_argument('--sims', type=int, default=800,
                             help='MCTS simulations per move')

    # evaluate
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate two models')
    eval_parser.add_argument('model_a', type=str, help='Model A path')
    eval_parser.add_argument('model_b', type=str, help='Model B path')
    eval_parser.add_argument('--games', type=int, default=200,
                             help='Number of evaluation games')
    eval_parser.add_argument('--sims', type=int, default=400,
                             help='MCTS simulations per move')

    # selfplay
    # gui
    gui_parser = subparsers.add_parser('gui', help='Play against AI with graphical board')
    gui_parser.add_argument('--model', type=str, help='Model checkpoint path')
    gui_parser.add_argument('--color', choices=['red', 'black'], default='red',
                            help='Your color (default: red)')
    gui_parser.add_argument('--sims', type=int, default=400,
                            help='MCTS simulations per move')

    sp_parser = subparsers.add_parser('selfplay', help='Generate self-play data')
    sp_parser.add_argument('n_games', type=int, nargs='?', default=100,
                           help='Number of games')
    sp_parser.add_argument('--model', type=str, help='Model checkpoint path')
    sp_parser.add_argument('--output', type=str, help='Output file path')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == 'gui':
        from gui_play import run_gui
        run_gui(args)
    else:
        {
            'train': cmd_train,
            'play': cmd_play,
            'evaluate': cmd_evaluate,
            'selfplay': cmd_selfplay,
        }[args.command](args)


if __name__ == '__main__':
    main()
