"""
PUCT 公式和 Dirichlet 噪声
"""

import numpy as np


def puct_score(child_q: float, child_p: float, parent_n_sqrt: float,
               child_n: int, c_puct: float) -> float:
    """PUCT 公式: Q + c_puct * P * sqrt(ΣN_parent) / (1 + N_child)

    Args:
        child_q: 子节点平均价值 Q
        child_p: 子节点先验概率 P
        parent_n_sqrt: 父节点 visit_count 的平方根
        child_n: 子节点有效 visit_count (含 virtual loss)
        c_puct: 探索常数

    Returns:
        PUCT 评分
    """
    exploration = c_puct * child_p * parent_n_sqrt / (1.0 + child_n)
    return child_q + exploration


def add_dirichlet_noise(priors: dict[int, float], alpha: float = 0.3,
                        epsilon: float = 0.25) -> dict[int, float]:
    """向根节点先验概率添加 Dirichlet 噪声 (训练时用)。

    新概率 = (1 - ε) * 原始先验 + ε * Dirichlet(α)

    Args:
        priors: {move_idx: prior_prob, ...}
        alpha: Dirichlet 浓度参数, 越小越稀疏
        epsilon: 噪声混合比

    Returns:
        掺噪后的 {move_idx: probability, ...}
    """
    n = len(priors)
    if n == 0:
        return priors

    indices = list(priors.keys())
    noise = np.random.dirichlet([alpha] * n)

    noised = {}
    for i, idx in enumerate(indices):
        noised[idx] = (1.0 - epsilon) * priors[idx] + epsilon * noise[i]

    return noised
