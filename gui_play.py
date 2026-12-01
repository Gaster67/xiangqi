"""
中国象棋 GUI 对弈界面 — 基于 pygame

用法:
  python gui_play.py                      # 执红对弈
  python gui_play.py --color black        # 执黑对弈
  python gui_play.py --sims 200           # AI 搜索 200 次模拟
  python gui_play.py --model best.pt      # 指定模型
"""

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import sys
import argparse
import numpy as np

import pygame
import pygame.freetype

import torch
from config import DEVICE, CHECKPOINT_DIR, mcts_config
from engine.game import Game
from engine.move import Move
from engine.constants import (
    ROWS, COLS, EMPTY, Color, PieceType,
    piece_color, piece_type, PIECE_NAME,
)
from engine.rules import GameResult
from network.move_encoder import MoveEncoder
from network.resnet import XiangqiNet, NetworkConfig
from mcts.search import run_mcts, select_move_from_policy
from training.checkpoint import get_best_model_path, load_checkpoint, load_model

# ═══════════════════════════════════════════════════════════
# 显示常量
# ═══════════════════════════════════════════════════════════
WINDOW_WIDTH = 720
WINDOW_HEIGHT = 800
MARGIN_LEFT = 70
MARGIN_TOP = 60
CELL_SIZE = 65
PIECE_RADIUS = 28
STATUS_HEIGHT = 50

# 棋盘坐标 → 屏幕坐标
def board_to_screen(row: int, col: int) -> tuple[int, int]:
    x = MARGIN_LEFT + col * CELL_SIZE
    y = MARGIN_TOP + row * CELL_SIZE
    return x, y

# 屏幕坐标 → 棋盘坐标 (最近交叉点, 超出范围返回 None)
def screen_to_board(x: int, y: int) -> tuple[int, int] | None:
    col = round((x - MARGIN_LEFT) / CELL_SIZE)
    row = round((y - MARGIN_TOP) / CELL_SIZE)
    if 0 <= row < ROWS and 0 <= col < COLS:
        # 检查是否在交叉点附近
        sx, sy = board_to_screen(row, col)
        if abs(x - sx) < CELL_SIZE // 2 and abs(y - sy) < CELL_SIZE // 2:
            return row, col
    return None

# 颜色
COLOR_BG = (240, 225, 190)         # 棋盘背景 (木色)
COLOR_GRID = (60, 40, 20)          # 棋盘线条
COLOR_RED_PIECE = (200, 30, 30)    # 红方棋子文字
COLOR_BLACK_PIECE = (20, 20, 20)   # 黑方棋子文字
COLOR_PIECE_BG = (255, 245, 220)   # 棋子底色
COLOR_PIECE_BORDER = (80, 50, 20)  # 棋子边框
COLOR_SELECTED = (255, 255, 100)   # 选中高亮
COLOR_LEGAL_MOVE = (100, 200, 80)  # 合法走法指示
COLOR_LAST_MOVE = (255, 220, 100)  # 上一步走法
COLOR_STATUS_BG = (50, 40, 30)     # 状态栏
COLOR_STATUS_TEXT = (255, 255, 255)
COLOR_AI_THINK = (255, 180, 60)    # AI 思考提示

# 棋子中文名 (用于显示) — 复用 constants 中的 PIECE_NAME


class ChineseChessGUI:
    """中国象棋 GUI 对弈界面。"""

    def __init__(self, net: XiangqiNet, encoder: MoveEncoder,
                 sims: int = 400, human_color: Color = Color.RED):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("中国象棋 AlphaZero AI")
        self.clock = pygame.time.Clock()

        # 字体
        self._init_fonts()

        # 游戏状态
        self.net = net
        self.net.eval()
        self.encoder = encoder
        self.game = Game()
        self.human_color = human_color
        self.ai_color = human_color.opponent()
        self.sims = sims
        self.selected: tuple[int, int] | None = None  # 选中的格子
        self.legal_dests: set[tuple[int, int]] = set()  # 选中棋子的合法目标
        self.last_move: tuple[int, int, int, int] | None = None  # (sr, sc, dr, dc)
        self.status_text = ""
        self.game_over = False
        self.ai_thinking = False

        # 构建合法走法快速查找
        self._build_legal_map()

    def _init_fonts(self):
        """加载中文字体。"""
        # Windows 常见中文字体路径
        font_paths = [
            "C:/Windows/Fonts/msyh.ttc",    # 微软雅黑
            "C:/Windows/Fonts/simhei.ttf",  # 黑体
            "C:/Windows/Fonts/simsun.ttc",  # 宋体
            "C:/Windows/Fonts/simkai.ttf",  # 楷体
        ]
        font_path = None
        for fp in font_paths:
            if os.path.exists(fp):
                font_path = fp
                break

        if font_path:
            self.font_piece = pygame.freetype.Font(font_path, 26)
            self.font_status = pygame.freetype.Font(font_path, 20)
            self.font_small = pygame.freetype.Font(font_path, 14)
        else:
            # 回退: 使用 pygame 默认字体 (不支持中文但不会崩溃)
            self.font_piece = pygame.freetype.SysFont(None, 26)
            self.font_status = pygame.freetype.SysFont(None, 20)
            self.font_small = pygame.freetype.SysFont(None, 14)

    def _build_legal_map(self):
        """为当前选中棋子构建合法目标集合。"""
        self.legal_dests.clear()
        if self.selected is None:
            return
        sr, sc = self.selected
        for move in self.game.legal_moves:
            if move.src_row == sr and move.src_col == sc:
                self.legal_dests.add((move.dst_row, move.dst_col))

    def _piece_name(self, p: int) -> str:
        """获取棋子的中文显示名。"""
        return PIECE_NAME.get(p, '?')

    def _piece_color(self, p: int) -> tuple[int, int, int]:
        """获取棋子文字颜色。"""
        color = piece_color(p)
        if color == Color.RED:
            return COLOR_RED_PIECE
        return COLOR_BLACK_PIECE

    # ══════════════════════════════════════════════════════
    # 绘制
    # ══════════════════════════════════════════════════════

    def _draw_board(self):
        """绘制棋盘网格和楚河汉界。"""
        self.screen.fill(COLOR_BG)

        # 画格子线 (9列 × 10行交叉点)
        for r in range(ROWS):
            y = MARGIN_TOP + r * CELL_SIZE
            x1 = MARGIN_LEFT
            x2 = MARGIN_LEFT + (COLS - 1) * CELL_SIZE
            if r == 0 or r == ROWS - 1:
                # 顶边和底边: 加粗
                pygame.draw.line(self.screen, COLOR_GRID, (x1, y), (x2, y), 2)
            else:
                pygame.draw.line(self.screen, COLOR_GRID, (x1, y), (x2, y), 1)

        for c in range(COLS):
            x = MARGIN_LEFT + c * CELL_SIZE
            y1 = MARGIN_TOP
            y2 = MARGIN_TOP + (ROWS - 1) * CELL_SIZE
            if c == 0 or c == COLS - 1:
                pygame.draw.line(self.screen, COLOR_GRID, (x, y1), (x, y2), 2)
            else:
                pygame.draw.line(self.screen, COLOR_GRID, (x, y1), (x, y2), 1)

        # 楚河汉界 (第4-5行之间)
        y_river_top = MARGIN_TOP + 4 * CELL_SIZE
        y_river_bot = MARGIN_TOP + 5 * CELL_SIZE
        self.font_small.render_to(self.screen,
            (MARGIN_LEFT + 50, y_river_top + 8), "楚  河",
            (40, 30, 20))
        self.font_small.render_to(self.screen,
            (MARGIN_LEFT + 350, y_river_top + 8), "汉  界",
            (40, 30, 20))

        # 边框线条断开 (河界处)
        left_x = MARGIN_LEFT
        right_x = MARGIN_LEFT + (COLS - 1) * CELL_SIZE
        # 左边线在河界处断开
        pygame.draw.line(self.screen, COLOR_GRID,
            (left_x, MARGIN_TOP), (left_x, y_river_top), 2)
        pygame.draw.line(self.screen, COLOR_GRID,
            (left_x, y_river_bot), (left_x, MARGIN_TOP + (ROWS - 1) * CELL_SIZE), 2)
        # 右边线在河界处断开
        pygame.draw.line(self.screen, COLOR_GRID,
            (right_x, MARGIN_TOP), (right_x, y_river_top), 2)
        pygame.draw.line(self.screen, COLOR_GRID,
            (right_x, y_river_bot), (right_x, MARGIN_TOP + (ROWS - 1) * CELL_SIZE), 2)

        # 九宫斜线
        for (r1, c1, r2, c2) in [
            (0, 3, 2, 5), (0, 5, 2, 3),  # 黑方九宫
            (7, 3, 9, 5), (7, 5, 9, 3),  # 红方九宫
        ]:
            x1, y1 = board_to_screen(r1, c1)
            x2, y2 = board_to_screen(r2, c2)
            pygame.draw.line(self.screen, COLOR_GRID, (x1, y1), (x2, y2), 1)

        # 列标 (a-i) 和行标 (0-9)
        for c in range(COLS):
            x, _ = board_to_screen(0, c)
            self.font_small.render_to(self.screen,
                (x - 5, MARGIN_TOP - 22), chr(ord('a') + c), COLOR_GRID)
        for r in range(ROWS):
            _, y = board_to_screen(r, 0)
            self.font_small.render_to(self.screen,
                (MARGIN_LEFT - 22, y - 7), str(r), COLOR_GRID)

    def _draw_pieces(self):
        """绘制所有棋子。"""
        for r in range(ROWS):
            for c in range(COLS):
                p = int(self.game.board.grid[r, c])
                if p == EMPTY:
                    continue
                self._draw_piece(r, c, p)

    def _draw_piece(self, r: int, c: int, p: int,
                    highlight: bool = False):
        """在棋盘交叉点 (r, c) 处绘制一个棋子。"""
        x, y = board_to_screen(r, c)
        name = self._piece_name(p)
        text_color = self._piece_color(p)

        # 棋子底色圆
        if highlight:
            pygame.draw.circle(self.screen, COLOR_SELECTED,
                             (x, y), PIECE_RADIUS + 3)
        pygame.draw.circle(self.screen, COLOR_PIECE_BG,
                         (x, y), PIECE_RADIUS)
        pygame.draw.circle(self.screen, COLOR_PIECE_BORDER,
                         (x, y), PIECE_RADIUS, 2)

        # 棋子文字
        text_rect = self.font_piece.get_rect(name)
        self.font_piece.render_to(self.screen,
            (x - text_rect.width // 2, y - text_rect.height // 2),
            name, text_color)

    def _draw_highlights(self):
        """高亮选中的棋子及其合法走法目标。"""
        if self.selected is None:
            return

        sr, sc = self.selected
        # 选中棋子: 重绘带高亮
        p = int(self.game.board.grid[sr, sc])
        if p != EMPTY:
            self._draw_piece(sr, sc, p, highlight=True)

        # 合法走法目标: 小绿点
        for dr, dc in self.legal_dests:
            dst_p = int(self.game.board.grid[dr, dc])
            dx, dy = board_to_screen(dr, dc)
            if dst_p != EMPTY:
                # 吃子指示: 绿色圆环
                pygame.draw.circle(self.screen, COLOR_LEGAL_MOVE,
                                 (dx, dy), PIECE_RADIUS + 2, 3)
            else:
                # 移动指示: 实心小绿点
                pygame.draw.circle(self.screen, COLOR_LEGAL_MOVE,
                                 (dx, dy), 8)

        # 上一步走法标记
        if self.last_move:
            for (r, c) in [(self.last_move[0], self.last_move[1]),
                           (self.last_move[2], self.last_move[3])]:
                px, py = board_to_screen(r, c)
                s = pygame.Surface((PIECE_RADIUS * 2 + 6, PIECE_RADIUS * 2 + 6),
                                   pygame.SRCALPHA)
                pygame.draw.rect(s, (*COLOR_LAST_MOVE, 80),
                               s.get_rect(), border_radius=6)
                self.screen.blit(s, (px - PIECE_RADIUS - 3,
                                    py - PIECE_RADIUS - 3))

    def _draw_status(self):
        """底部状态栏。"""
        y = WINDOW_HEIGHT - STATUS_HEIGHT
        pygame.draw.rect(self.screen, COLOR_STATUS_BG,
                        (0, y, WINDOW_WIDTH, STATUS_HEIGHT))

        if self.game_over:
            text = f"对局结束: {self.game.outcome_str()}"
        elif self.ai_thinking:
            text = "AI 思考中..."
        else:
            side = "红方" if self.game.board.side_to_move == Color.RED else "黑方"
            text = f"轮到: {side}  |  你是{'红方' if self.human_color == Color.RED else '黑方'}"

        text_rect = self.font_status.get_rect(text)
        self.font_status.render_to(self.screen,
            (15, y + (STATUS_HEIGHT - text_rect.height) // 2),
            text, COLOR_STATUS_TEXT)

    # ══════════════════════════════════════════════════════
    # 交互逻辑
    # ══════════════════════════════════════════════════════

    def _handle_click(self, row: int, col: int):
        """处理棋盘点击。"""
        if self.game_over or self.ai_thinking:
            return
        if self.game.board.side_to_move != self.human_color:
            return  # 不是玩家回合

        p = int(self.game.board.grid[row, col])

        if self.selected is None:
            # 选择己方棋子
            if p != EMPTY and piece_color(p) == self.human_color:
                self.selected = (row, col)
                self._build_legal_map()
        else:
            sr, sc = self.selected
            if (row, col) == (sr, sc):
                # 再次点击同一棋子: 取消选择
                self.selected = None
                self.legal_dests.clear()
            elif (row, col) in self.legal_dests:
                # 合法走法: 执行
                self._make_human_move(Move(sr, sc, row, col))
            elif p != EMPTY and piece_color(p) == self.human_color:
                # 点击另一己方棋子: 切换选择
                self.selected = (row, col)
                self._build_legal_map()
            else:
                # 点击非法目标: 取消选择
                self.selected = None
                self.legal_dests.clear()

    def _make_human_move(self, move: Move):
        """执行人类玩家的走法。"""
        self.last_move = (move.src_row, move.src_col,
                         move.dst_row, move.dst_col)
        self.game.make_move(move)
        self.selected = None
        self.legal_dests.clear()

        if self.game.is_over():
            self.game_over = True
            self.status_text = self.game.outcome_str()
            return

        # 触发 AI 思考
        self._ai_move()

    def _ai_move(self):
        """AI 思考并走棋。"""
        self.ai_thinking = True
        self._render()  # 刷新显示 "AI 思考中"

        # 构建 MCTS 配置
        from config import MCTSConfig
        play_config = MCTSConfig(
            num_simulations=self.sims,
            c_puct=mcts_config.c_puct,
            temperature=0.1,
        )

        pi = run_mcts(
            self.game.board, self.net, self.encoder,
            play_config, DEVICE, add_noise=False,
        )
        move = select_move_from_policy(pi, self.encoder)
        self.last_move = (move.src_row, move.src_col,
                         move.dst_row, move.dst_col)
        self.game.make_move(move)
        self.ai_thinking = False

        if self.game.is_over():
            self.game_over = True

    # ══════════════════════════════════════════════════════
    # 主循环
    # ══════════════════════════════════════════════════════

    def _render(self):
        """完整重绘。"""
        self._draw_board()
        self._draw_highlights()
        self._draw_pieces()
        self._draw_status()
        pygame.display.flip()

    def run(self):
        """主循环。"""
        # 如果 AI 先手 (玩家选黑方), AI 先走
        if self.game.board.side_to_move == self.ai_color:
            self._ai_move()

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_u and not self.ai_thinking:
                        # U 键: 悔棋 (撤销 AI 步 + 玩家步)
                        self._undo()
                    elif event.key == pygame.K_r and self.game_over:
                        # R 键: 重新开始
                        self._restart()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # 左键
                        pos = screen_to_board(*event.pos)
                        if pos is not None:
                            self._handle_click(*pos)

            self._render()
            self.clock.tick(60)

        pygame.quit()

    def _undo(self):
        """悔棋: 撤销 AI 上一步 + 玩家上一步。"""
        opening_moves = int(self.human_color == Color.BLACK)
        if self.game_over or len(self.game._move_history) <= opening_moves:
            return
        self.game.undo_move()
        last_move = self.game.undo_move()
        self.selected = None
        self.legal_dests.clear()
        if last_move is not None:
            self.last_move = (last_move.src_row, last_move.src_col,
                              last_move.dst_row, last_move.dst_col)
        else:
            self.last_move = None

    def _restart(self):
        """重新开始对局。"""
        self.game = Game()
        self.selected = None
        self.legal_dests.clear()
        self.last_move = None
        self.game_over = False
        self.ai_thinking = False
        if self.game.board.side_to_move == self.ai_color:
            self._ai_move()


# ═══════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════

def run_gui(args):
    """从 main.py 或命令行调用的入口。"""
    print("[GUI] Loading model...")
    encoder = MoveEncoder()
    net_config = NetworkConfig(vocab_size=encoder.vocab_size)

    model_path = args.model or get_best_model_path(CHECKPOINT_DIR)
    if args.model or os.path.exists(model_path):
        print(f"[GUI] Loading: {model_path}")
        net, _ = load_model(model_path, DEVICE, net_config)
    else:
        net = XiangqiNet(net_config).to(DEVICE)
        print(f"[GUI] Warning: model not found at {model_path}, using random weights")
    net.eval()

    color_map = {'red': Color.RED, 'black': Color.BLACK}
    human_color = color_map.get(args.color, Color.RED)

    print(f"[GUI] You play {'红方' if human_color == Color.RED else '黑方'}")
    print(f"[GUI] AI uses {args.sims} MCTS simulations")
    print("[GUI] Controls: 鼠标点击走棋 | U=悔棋 | R=重新开始 | ESC=退出")

    gui = ChineseChessGUI(net, encoder, sims=args.sims, human_color=human_color)
    gui.run()


def main():
    parser = argparse.ArgumentParser(description="中国象棋 GUI 对弈")
    parser.add_argument('--model', type=str, help='Model checkpoint path')
    parser.add_argument('--color', choices=['red', 'black'], default='red',
                        help='Your color (default: red)')
    parser.add_argument('--sims', type=int, default=400,
                        help='MCTS simulations per move (default: 400)')
    args = parser.parse_args()
    run_gui(args)


if __name__ == '__main__':
    main()
