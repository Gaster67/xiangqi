# 中国象棋 AlphaZero AI

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 AlphaZero 算法的中国象棋人工智能引擎。从零开始，通过自对弈强化学习学会下棋。

## ✨ 特性

- **规则完备** — 7种棋子走法、将军检测、困毙/将杀判定，Perft 测试全通过
- **AlphaZero 架构** — ResNet 双头网络 + MCTS PUCT 搜索 + 自对弈强化学习
- **多训练模式** — `--fast` 快速验证 / `--tiny` 轻量尝试 / `--mid` 实战训练
- **无缝续跑** — 中断自动恢复，网络权重/优化器/经验池全部持久化
- **图形界面** — pygame 棋盘，中文棋子渲染，点击走棋，合法走法提示
- **纯 CPU 可跑** — 无需 GPU，普通电脑即可运行（大模型训练需耐心）

## 📁 项目结构

```
xiangqi/
├── engine/              # 规则引擎
│   ├── board.py         # 棋盘状态 (10×9)
│   ├── constants.py     # 棋子/颜色/棋盘常量
│   ├── move.py          # 走法数据结构
│   ├── move_gen.py      # 合法走法生成 (7种棋子)
│   ├── game.py          # 对局管理
│   └── rules.py         # 将军/将杀/困毙检测
├── network/             # 神经网络
│   ├── resnet.py        # ResNet 双头 (Policy + Value)
│   ├── board_tensor.py  # 棋盘 → 16通道张量编码
│   ├── move_encoder.py  # 走法 ↔ 词表索引
│   └── inference.py     # 批量推理
├── mcts/                # 蒙特卡洛树搜索
│   ├── search.py        # MCTS 搜索 + PUCT
│   ├── node.py          # 搜索树节点
│   └── puct.py          # PUCT 评分函数
├── self_play/           # 自对弈
│   ├── worker.py        # 自对弈生成训练数据
│   └── buffer.py        # 经验回放缓冲区
├── training/            # 训练管道
│   ├── trainer.py       # 训练循环 + 损失函数
│   ├── arena.py         # 模型对战评估 (Pit Arena)
│   └── checkpoint.py    # 模型保存/加载
├── main.py              # CLI 入口 (train/play/gui/evaluate)
├── gui_play.py          # pygame 图形界面
└── config.py            # 全局配置
```

## 🚀 快速开始

### 安装

```bash
pip install torch numpy pygame
```

### 训练

```bash
# 快速验证 (3轮，~10分钟)
python main.py train --fast

# 轻量训练 (64通道/3残差块，~2分钟/轮)
python main.py train --tiny

# 实战训练 (128通道/5残差块/300 MCTS模拟，~30分钟/轮)
python main.py train --mid
```

训练可随时 Ctrl+C 中断，下次运行自动续上。

### 对弈

```bash
# 控制台对弈
python main.py play --sims 200

# 图形界面对弈 (需 pip install pygame)
python main.py gui --sims 200
```

### 更多命令

```bash
# 模型评估
python main.py evaluate model_a.pt model_b.pt --games 100

# 批量生成自对弈数据
python main.py selfplay 100 --output data.pkl
```

## 🧪 验证

### Perft (走法生成正确性)

| 深度 | 走法数 | 状态 |
|------|--------|------|
| 1 | 44 | ✅ |
| 2 | 1,920 | ✅ |
| 3 | 77,508 | ✅ |

### Checkmate 测试

| 测试用例 | 说明 | 状态 |
|----------|------|------|
| 禁吃将 | 不能直接吃掉对方将/帅 | ✅ |
| 双车绝杀 | 双车交错将杀检测 | ✅ |
| 将军可逃 | 被将时可以应将 | ✅ |
| 闷宫杀 | 将/帅无路可走判定 | ✅ |
| 飞将规则 | 将帅对面检测 | ✅ |

## 🧠 技术细节

### 网络架构

```
输入: (16, 10, 9) 棋盘张量
  ↓
Conv 3×3 → BN → ReLU
  ↓
残差块 × N (N=3/5/10)
  ↓
├─ Policy Head: Conv 1×1 → BN → FC → 走法概率
└─ Value Head:  Conv 1×1 → BN → FC → FC → tanh → [-1, 1]
```

### MCTS 搜索

- **选择**: PUCT 公式 `Q(s,a) + c_puct × P(s,a) × √N(s) / (1 + N(s,a))`
- **展开**: 叶节点用网络评估，生成 Policy + Value 先验
- **回传**: 沿路径更新 Q 值和访问计数
- **噪声**: 根节点添加 Dirichlet 噪声促进探索

### 训练模式对比

| 模式 | 网络规模 | MCTS模拟 | 每轮对局 | 每轮耗时 | 用途 |
|------|----------|----------|----------|----------|------|
| `--fast` | 默认(256f/10b) | 100 | 5 | ~5分钟 | 验证管道是否正常 |
| `--tiny` | 64f/3b (4M) | 50 | 3 | ~2分钟 | 极速开发调试 |
| `--mid` | 128f/5b (7M) | 300 | 10 | ~30分钟 | 🎯 实用CPU训练 |

> **注意**：象棋状态空间巨大（~10^48），纯 CPU 训练从零开始需要大量时间。`--mid` 模式预计需要 100-200 轮迭代（约 2-4 天）才能开始展现基本棋力。

## 📝 许可

MIT License

## 🙏 参考

- [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815) — DeepMind AlphaZero 论文
- [A Simple AlphaZero Framework](https://github.com/suragnair/alpha-zero-general) — AlphaZero 通用框架参考
