import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import main
from config import DEVICE, MCTSConfig, NetworkConfig, TrainConfig
from engine.board import Board
from engine.constants import Color
from engine.game import Game
from engine.move import Move
from engine.move_gen import MoveGenerator
from engine.rules import GameResult, get_game_outcome
from gui_play import ChineseChessGUI
from mcts.search import run_mcts, select_move_from_policy
from network.move_encoder import MoveEncoder
from network.resnet import NetworkConfig as InferenceNetworkConfig, XiangqiNet
from training.arena import PitArena
from training.checkpoint import load_checkpoint, load_model, save_checkpoint


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_network_config(vocab_size):
    return NetworkConfig(
        vocab_size=vocab_size,
        num_filters=4,
        num_res_blocks=1,
        policy_head_filters=2,
        value_head_filters=2,
        value_hidden=4,
    )


@pytest.fixture
def small_model():
    encoder = MoveEncoder()
    net = XiangqiNet(small_network_config(encoder.vocab_size)).to(DEVICE).eval()
    return net, encoder


def test_search_scores_opponent_value_from_current_players_view():
    board = Board()
    encoder = MoveEncoder()
    bad, good = MoveGenerator(board).legal_moves()[:2]
    bad_idx = encoder.encode(bad.src_row, bad.src_col, bad.dst_row, bad.dst_col)
    good_idx = encoder.encode(good.src_row, good.src_col, good.dst_row, good.dst_col)
    root_policy = torch.zeros(encoder.vocab_size)
    root_policy[[bad_idx, good_idx]] = 0.5
    leaf_policy = torch.full((encoder.vocab_size,), 1.0 / encoder.vocab_size)
    net = Mock()
    net.inference.side_effect = [
        (root_policy, 0.0),
        (leaf_policy, 0.9),
        (leaf_policy, -0.9),
        (leaf_policy, 0.0),
    ]

    policy = run_mcts(board, net, encoder, MCTSConfig(num_simulations=3, c_puct=1.0),
                      torch.device("cpu"))

    assert policy[bad_idx] == pytest.approx(1 / 3)
    assert policy[good_idx] == pytest.approx(2 / 3)


def test_search_values_checkmate_as_loss_for_side_to_move():
    board = Board("3k5/9/4R4/9/9/9/9/9/9/4K4 w")
    win = Move(2, 4, 1, 4)
    other = Move(2, 4, 0, 4)
    assert get_game_outcome(board.apply_move(win)) == GameResult.RED_WIN
    assert get_game_outcome(board.apply_move(other)) == GameResult.NONE
    encoder = MoveEncoder()
    win_idx = encoder.encode(win.src_row, win.src_col, win.dst_row, win.dst_col)
    other_idx = encoder.encode(other.src_row, other.src_col, other.dst_row, other.dst_col)
    root_policy = torch.zeros(encoder.vocab_size)
    root_policy[[win_idx, other_idx]] = 0.5
    net = Mock()
    net.inference.return_value = (root_policy, 0.0)

    policy = run_mcts(board, net, encoder, MCTSConfig(num_simulations=2, c_puct=1.0),
                      torch.device("cpu"))

    assert policy[win_idx] == 1.0
    assert net.inference.call_count == 1


def test_sampling_preserves_temperature_already_applied_to_visits(monkeypatch):
    encoder = MoveEncoder()
    policy = encoder.policy_from_visit_counts({0: 800, 1: 400}, temperature=0.01)
    assert np.isfinite(policy).all()
    assert policy.sum() == pytest.approx(1)
    assert policy[1] == pytest.approx(0.5 ** 100, rel=1e-6, abs=0)

    choice = Mock(return_value=0)
    monkeypatch.setattr(np.random, "choice", choice)
    select_move_from_policy(policy, encoder)
    np.testing.assert_allclose(choice.call_args.kwargs["p"], policy)


@pytest.mark.parametrize("config_type", [dict, NetworkConfig, InferenceNetworkConfig])
def test_checkpoint_loads_current_and_legacy_configurations(tmp_path, small_model, config_type):
    model, _ = small_model
    path = tmp_path / "model.pt"
    if config_type is dict:
        save_checkpoint(model, None, 0, path)
    else:
        legacy_config = config_type(**vars(model.config))
        torch.save({"config": legacy_config, "model_state_dict": model.state_dict()}, path)

    restored, _ = load_model(path, DEVICE)

    assert vars(restored.config) == vars(model.config)
    for key, value in restored.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])


def test_checkpoint_rejects_unknown_configuration_class(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"config": SimpleNamespace(num_filters=4)}, path)

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path, DEVICE)


def test_cli_reports_wins_for_correct_model(tmp_path, small_model, monkeypatch, capsys):
    model, _ = small_model
    model_path = tmp_path / "model.pt"
    save_checkpoint(model, None, 0, model_path)
    two_wins_for_b = Mock(side_effect=[(GameResult.RED_WIN, 1), (GameResult.BLACK_WIN, 1)])
    monkeypatch.setattr(PitArena, "_play_one_game", two_wins_for_b)

    main.cmd_evaluate(SimpleNamespace(model_a=model_path, model_b=model_path, games=2, sims=2))

    output = capsys.readouterr().out
    assert "模型 A 胜率：0.000" in output
    assert "模型 B 胜率：1.000" in output


def test_gui_black_player_can_continue_after_undo(monkeypatch, small_model):
    import pygame

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    model, encoder = small_model
    gui = ChineseChessGUI(model, encoder, sims=2, human_color=Color.BLACK)
    try:
        gui._ai_move()
        after_opening = gui.game.board.to_fen()
        opening_move = gui.last_move
        gui._undo()
        assert gui.game.board.side_to_move == Color.BLACK
        assert gui.game.board.to_fen() == after_opening

        gui._make_human_move(gui.game.legal_moves[0])
        gui._undo()
        assert gui.game.board.to_fen() == after_opening
        assert gui.last_move == opening_move
    finally:
        pygame.quit()


def test_training_resume_uses_champion_and_matching_optimizer(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(main, "NetworkConfig", small_network_config)
    monkeypatch.setattr(main.pipeline_config, "min_buffer_games", 1)
    monkeypatch.setattr(main.pipeline_config, "max_iterations", 1)
    monkeypatch.setattr(main.self_play_config, "games_per_iteration", 1)
    monkeypatch.setattr(main.self_play_config, "max_moves", 2)
    monkeypatch.setattr(main.self_play_config, "resign_threshold", -2)
    monkeypatch.setattr(main.mcts_config, "num_simulations", 2)
    monkeypatch.setattr(main, "train_config", TrainConfig(steps_per_iteration=1, batch_size=2))
    monkeypatch.setattr(main.arena_config, "num_games", 2)
    monkeypatch.setattr(main.arena_config, "mcts_simulations", 2)
    monkeypatch.setattr(main.arena_config, "max_moves", 2)
    monkeypatch.setattr(main.arena_config, "win_rate_threshold", 0)
    args = SimpleNamespace(mid=False, tiny=False, fast=False)

    main.cmd_train(args)

    latest = tmp_path / "latest.pt"
    champion = load_checkpoint(latest, DEVICE)
    assert champion["champion_iteration"] == 0
    assert champion["global_step"] == 1
    assert champion["optimizer_state_dict"]["state"]
    assert (tmp_path / "best.pt").is_file()

    monkeypatch.setattr(main.pipeline_config, "max_iterations", 2)
    monkeypatch.setattr(main.arena_config, "win_rate_threshold", 1)
    main.cmd_train(args)

    resumed = load_checkpoint(latest, DEVICE)
    assert resumed["iteration"] == 1
    assert resumed["champion_iteration"] == 0
    assert resumed["global_step"] == champion["global_step"]
    assert resumed["scheduler_state_dict"] == champion["scheduler_state_dict"]
    for key, value in champion["model_state_dict"].items():
        assert torch.equal(resumed["model_state_dict"][key], value)
    for key, stats in champion["optimizer_state_dict"]["state"].items():
        actual = resumed["optimizer_state_dict"]["state"][key]["momentum_buffer"]
        assert torch.equal(actual, stats["momentum_buffer"])

    # 模拟旧版评估前写入的 latest.pt，其中的挑战者权重比 best.pt 更新。
    resumed.pop("champion_iteration")
    first_weight = next(iter(resumed["model_state_dict"]))
    resumed["model_state_dict"][first_weight] = resumed["model_state_dict"][first_weight] + 1
    torch.save(resumed, latest)
    monkeypatch.setattr(main.pipeline_config, "max_iterations", 3)
    main.cmd_train(args)

    recovered = load_checkpoint(latest, DEVICE)
    assert recovered["iteration"] == 2
    assert recovered["champion_iteration"] == 0
    assert recovered["global_step"] == 0
    assert "optimizer_state_dict" not in recovered
    assert torch.equal(recovered["model_state_dict"][first_weight],
                       champion["model_state_dict"][first_weight])
