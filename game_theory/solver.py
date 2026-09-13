"""
Game-Theoretic Minimax Equilibrium Solver
=========================================
Solves the zero-sum matrix game:
    v* = max_p min_q (p^T A q)
subject to:
    sum(p_i) = 1, p_i >= 0
    sum(q_j) = 1, q_j >= 0

Where rows correspond to Defender strategies (single models and ensembles),
and columns correspond to Attacker strategies (attack vectors).
Uses Linear Programming via scipy.optimize.linprog.
"""

from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import linprog


def solve_minimax_game(payoff_matrix: np.ndarray,
                       defense_names: List[str] = None,
                       attack_names: List[str] = None) -> Dict:
    """
    Solves for the Defender's optimal mixed strategy p* and Attacker's strategy q*.

    Args:
        payoff_matrix: (m x n) matrix of defense payoffs (e.g. Robust Accuracy or AUROC in [0, 1])
        defense_names: list of m defense strategy names
        attack_names: list of n attack strategy names

    Returns:
        dict containing:
          - 'game_value': guaranteed robust payoff v*
          - 'defender_distribution': optimal p* vector
          - 'attacker_distribution': optimal q* vector
          - 'uniform_value': worst-case payoff under uniform defender strategy
          - 'game_advantage': gain of minimax strategy over uniform baseline
    """
    m, n = payoff_matrix.shape
    defense_names = defense_names or [f"Defense_{i}" for i in range(m)]
    attack_names = attack_names or [f"Attack_{j}" for j in range(n)]

    # ─── 1. Solve Defender Problem ───
    # Maximize v subject to: sum_i p_i * A_{i, j} >= v for all j, sum_i p_i = 1, p_i >= 0
    # In standard linprog form: minimize c^T x where x = [p_1, ..., p_m, v]
    # c = [0, ..., 0, -1]
    c_def = np.zeros(m + 1)
    c_def[-1] = -1.0

    # Constraints: -sum_i p_i * A_{i, j} + v <= 0 for each attack column j
    # shape: (n, m + 1)
    A_ub_def = np.zeros((n, m + 1))
    for j in range(n):
        A_ub_def[j, :m] = -payoff_matrix[:, j]
        A_ub_def[j, m] = 1.0
    b_ub_def = np.zeros(n)

    # Equality: sum(p_i) = 1, v has 0 coefficient
    A_eq_def = np.zeros((1, m + 1))
    A_eq_def[0, :m] = 1.0
    b_eq_def = np.array([1.0])

    bounds_def = [(0.0, 1.0) for _ in range(m)] + [(None, None)]

    res_def = linprog(c=c_def, A_ub=A_ub_def, b_ub=b_ub_def,
                      A_eq=A_eq_def, b_eq=b_eq_def, bounds=bounds_def,
                      method="highs")

    if not res_def.success:
        # Fallback to simplex if HiGHS fails
        res_def = linprog(c=c_def, A_ub=A_ub_def, b_ub=b_ub_def,
                          A_eq=A_eq_def, b_eq=b_eq_def, bounds=bounds_def,
                          method="simplex")

    p_star = np.clip(res_def.x[:m], 0.0, 1.0)
    p_star = p_star / (p_star.sum() + 1e-12)
    game_val = float(res_def.x[m])

    # ─── 2. Solve Attacker Problem ───
    # Minimize v subject to: sum_j q_j * A_{i, j} <= v for all i, sum_j q_j = 1, q_j >= 0
    c_att = np.zeros(n + 1)
    c_att[-1] = 1.0

    # Constraints: sum_j q_j * A_{i, j} - v <= 0 for each defense row i
    A_ub_att = np.zeros((m, n + 1))
    for i in range(m):
        A_ub_att[i, :n] = payoff_matrix[i, :]
        A_ub_att[i, n] = -1.0
    b_ub_att = np.zeros(m)

    A_eq_att = np.zeros((1, n + 1))
    A_eq_att[0, :n] = 1.0
    b_eq_att = np.array([1.0])

    bounds_att = [(0.0, 1.0) for _ in range(n)] + [(None, None)]

    res_att = linprog(c=c_att, A_ub=A_ub_att, b_ub=b_ub_att,
                      A_eq=A_eq_att, b_eq=b_eq_att, bounds=bounds_att,
                      method="highs")

    if not res_att.success:
        res_att = linprog(c=c_att, A_ub=A_ub_att, b_ub=b_ub_att,
                          A_eq=A_eq_att, b_eq=b_eq_att, bounds=bounds_att,
                          method="simplex")

    q_star = np.clip(res_att.x[:n], 0.0, 1.0)
    q_star = q_star / (q_star.sum() + 1e-12)

    # ─── 3. Baseline Comparison: Uniform Defense ───
    p_uniform = np.ones(m) / m
    uniform_payoffs = p_uniform @ payoff_matrix
    uniform_val = float(np.min(uniform_payoffs))
    advantage = game_val - uniform_val

    return {
        "game_value": game_val,
        "defender_distribution": {name: float(prob) for name, prob in zip(defense_names, p_star)},
        "attacker_distribution": {name: float(prob) for name, prob in zip(attack_names, q_star)},
        "uniform_value": uniform_val,
        "game_advantage": advantage,
        "payoff_matrix": payoff_matrix.tolist(),
        "defense_names": defense_names,
        "attack_names": attack_names,
    }
