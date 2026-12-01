from engine.board import Board
from engine.constants import Color
from engine.game import Game
from engine.move import Move
from engine.move_gen import MoveGenerator
from engine.rules import GameResult


def test_incremental_hash_matches_recomputed_hash():
    board = Board()
    for move in (Move(6, 0, 5, 0), Move(3, 0, 4, 0)):
        board = board.apply_move(move)
        assert board.zobrist_hash == board._compute_hash()


def test_pawn_attacks_sideways_only_after_crossing_river():
    before = MoveGenerator(Board("4k4/9/9/9/9/9/6P2/9/9/4K4 w"))
    assert not before._attacked_by_pawn(6, 5, Color.RED)
    assert before._attacked_by_pawn(5, 6, Color.RED)

    after = MoveGenerator(Board("4k4/9/9/9/4P4/9/9/9/9/4K4 w"))
    assert after._attacked_by_pawn(4, 5, Color.RED)


def test_undo_rebuilds_repetition_history():
    game = Game()
    move = game.legal_moves[0]
    game.make_move(move)
    game.undo_move()
    assert sum(game.rep_detector._history.values()) == 1
    assert game.rep_detector._history[game.board.zobrist_hash] == 1


def test_ongoing_game_is_not_reported_as_draw():
    assert Game().outcome_str() == "进行中"


def test_draw_requires_three_occurrences_including_initial_position():
    game = Game()
    cycle = (Move(9, 1, 7, 2), Move(0, 1, 2, 2), Move(7, 2, 9, 1), Move(2, 2, 0, 1))

    for move in cycle:
        assert move in game.legal_moves
        game.make_move(move)
    assert game.result == GameResult.NONE

    for move in cycle:
        game.make_move(move)
    assert game.result == GameResult.DRAW

    game.undo_move()
    assert game.result == GameResult.NONE
    game.make_move(cycle[-1])
    assert game.result == GameResult.DRAW


def test_starting_position_perft():
    def perft(board, depth):
        moves = MoveGenerator(board).legal_moves()
        if depth == 1:
            return len(moves)
        return sum(perft(board.apply_move(move), depth - 1) for move in moves)

    board = Board()
    assert [perft(board, depth) for depth in (1, 2, 3)] == [44, 1920, 79666]
