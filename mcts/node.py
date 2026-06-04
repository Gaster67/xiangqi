"""
MCTS 树节点
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MCTSNode:
    """蒙特卡洛树搜索节点。

    每个节点代表一个棋盘局面。边 (children) 对应走法,
    key = 走法词表索引。

    虚拟损失用于并行 MCTS: 在选择阶段暂时增加 N 和
    virtual_loss, 使兄弟线程避开同一路径, 批次评估后撤销。
    """

    parent: Optional['MCTSNode'] = None
    prior_prob: float = 0.0       # P(s,a) 来自 NN Policy
    visit_count: int = 0          # N(s,a)
    total_value: float = 0.0      # W(s,a) — 累积价值 (从当前方视角)
    virtual_loss: int = 0         # 并行 MCTS 虚拟损失计数
    children: dict[int, 'MCTSNode'] | None = None  # move_idx -> child
    is_expanded: bool = False     # 是否已用 NN 评估过

    @property
    def q_value(self) -> float:
        """平均动作价值 Q(s,a) = W / N。"""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    @property
    def effective_visits(self) -> int:
        """用于 PUCT 的有效访问计数 (含虚拟损失)。"""
        return self.visit_count + self.virtual_loss

    def expand(self, prior_probs: dict[int, float]):
        """展开节点: 为 NN 预测概率 > 0 的走法创建子节点。

        Args:
            prior_probs: {move_idx: prior_probability, ...}
        """
        self.children = {}
        for move_idx, prob in prior_probs.items():
            if prob > 0:
                self.children[move_idx] = MCTSNode(
                    parent=self, prior_prob=prob
                )
        self.is_expanded = True

    def select_child(self, c_puct: float) -> tuple[int, 'MCTSNode']:
        """根据 PUCT 选择最佳子节点。

        Returns:
            (move_idx, child_node)
        """
        assert self.children is not None and len(self.children) > 0

        parent_visits_sqrt = sum(
            c.effective_visits for c in self.children.values()
        ) ** 0.5

        best_idx = -1
        best_score = -float('inf')

        for move_idx, child in self.children.items():
            # PUCT = Q + c_puct * P * sqrt(N_parent) / (1 + N_child)
            q = child.q_value
            u = c_puct * child.prior_prob * parent_visits_sqrt / (
                1.0 + child.effective_visits
            )
            score = q + u

            if score > best_score:
                best_score = score
                best_idx = move_idx

        return best_idx, self.children[best_idx]

    def update(self, value: float):
        """反向传播更新: N += 1, W += value。"""
        self.visit_count += 1
        self.total_value += value

    def add_virtual_loss(self, count: int = 1):
        self.virtual_loss += count

    def remove_virtual_loss(self, count: int = 1):
        self.virtual_loss = max(0, self.virtual_loss - count)

    def child_visits(self) -> dict[int, int]:
        """返回 {move_idx: visit_count, ...}。"""
        if self.children is None:
            return {}
        return {idx: child.visit_count for idx, child in self.children.items()}

    def __repr__(self) -> str:
        return (f"MCTSNode(N={self.visit_count}, Q={self.q_value:.4f}, "
                f"P={self.prior_prob:.4f}, expanded={self.is_expanded}, "
                f"children={len(self.children) if self.children else 0})")
