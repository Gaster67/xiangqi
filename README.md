# 中国象棋 AlphaZero AI

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 AlphaZero 算法的中国象棋人工智能引擎。从零开始，通过自对弈强化学习学会下棋。

## ✨ 特性

- **象棋规则** — 支持七种棋子的走法、将军、将死和困毙。三次重复判和，采用简化规则
- **AlphaZero 架构** — ResNet 双头网络 + MCTS PUCT 搜索 + 自对弈强化学习
- **多训练模式** — `--fast` 快速验证 / `--tiny` 轻量尝试 / `--mid` 实战训练
- **训练续跑** — 从最近完成评估的训练轮恢复，沿用冠军权重、配套优化器状态和经验池
- **图形界面** — pygame 棋盘，中文棋子渲染，点击走棋，合法走法提示
- **支持 CUDA 和 CPU** — PyTorch 检测到 CUDA 时自动使用 NVIDIA GPU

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

### Windows 安装

```powershell
python -m venv .venv
```

RTX 50 系列可安装 CUDA 12.8 构建。以下版本已在 RTX 5050 Laptop GPU 上验证。

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:XIANGQI_DEVICE = "cuda"
.\.venv\Scripts\python.exe -c "from config import DEVICE; import torch; print(DEVICE, torch.cuda.get_device_name()); print(torch.ones(1, device=DEVICE))"
```

纯 CPU 环境使用以下命令安装。

```powershell
.\.venv\Scripts\python.exe -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:XIANGQI_DEVICE = "cpu"
```

`XIANGQI_DEVICE` 默认是 `auto`，优先选用 CUDA。显式设置为 `cuda` 时，CUDA 不可用会报错。其他平台可按官方说明选择 PyTorch 构建，再安装 `requirements.txt`。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

### 训练

```powershell
# 快速验证训练流程
.\.venv\Scripts\python.exe main.py train --fast

# 小模型训练
.\.venv\Scripts\python.exe main.py train --tiny

# 中型模型训练
.\.venv\Scripts\python.exe main.py train --mid
```

默认训练与 `--fast` 使用 `checkpoints/`。小模型和中型模型分别使用 `checkpoints/tiny/` 和 `checkpoints/mid/`。用 Ctrl+C 停止后，再次执行相同命令会从 `latest.pt` 记录的已评估轮次继续。通过评估晋升的模型会另存为 `best.pt`。

### 对弈

```powershell
# 控制台对弈，指定已训练的小模型
.\.venv\Scripts\python.exe main.py play --model checkpoints/tiny/best.pt --sims 200

# 图形界面对弈，执黑
.\.venv\Scripts\python.exe main.py gui --model checkpoints/tiny/best.pt --sims 200 --color black
```

未指定 `--model` 时，程序查找 `checkpoints/best.pt`，缺少该文件时使用随机权重。GUI 支持鼠标走棋、`U` 悔棋、终局后按 `R` 重开，以及 `Esc` 退出。

### 更多命令

```powershell
# 模型评估
.\.venv\Scripts\python.exe main.py evaluate model_a.pt model_b.pt --games 100

# 批量生成自对弈数据
.\.venv\Scripts\python.exe main.py selfplay 100 --output data.pkl
```

## 🧪 验证

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

| 开局 Perft 深度 | 合法走法序列数 |
|---|---:|
| 1 | 44 |
| 2 | 1,920 |
| 3 | 79,666 |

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

| 模式 | 网络规模 | 每步 MCTS 模拟 | 每轮自对弈局数 | 用途 |
|---|---|---:|---:|---|
| `--fast` | 256 通道、10 残差块 | 100 | 5 | 验证训练流程 |
| `--tiny` | 64 通道、3 残差块 | 50 | 3 | 轻量训练与调试 |
| `--mid` | 128 通道、5 残差块 | 300 | 10 | 中型模型训练 |

棋盘规则和搜索树在 CPU 上处理。CUDA 用于神经网络推理和训练，每轮耗时取决于对局步数、搜索次数和设备。

## 📝 许可

MIT License

## 🙏 参考

- [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815) — DeepMind AlphaZero 论文
- [A Simple AlphaZero Framework](https://github.com/suragnair/alpha-zero-general) — AlphaZero 通用框架参考
