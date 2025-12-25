# column_generation.py
"""列生成法による解法"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple, Optional

from .models import CuttingStockInstance, solve_bfd


def _pricing_knapsack(L: int, w: List[int], pi: List[float]) -> Tuple[float, List[int]]:
    """価格付け問題: max Σ π_i a_i s.t. Σ w_i a_i ≤ L"""
    m = len(w)
    dp = [-1e100] * (L + 1)
    prev: List[Tuple[int, int]] = [(-1, -1)] * (L + 1)
    dp[0] = 0.0

    for t in range(L + 1):
        if dp[t] < -1e50:
            continue
        for i in range(m):
            nt = t + w[i]
            if nt <= L:
                val = dp[t] + pi[i]
                if val > dp[nt] + 1e-12:
                    dp[nt] = val
                    prev[nt] = (t, i)

    best_t = max(range(L + 1), key=lambda t: dp[t])
    best_val = dp[best_t]

    counts = [0] * m
    t = best_t
    while t != 0 and prev[t][0] != -1:
        pt, i = prev[t]
        counts[i] += 1
        t = pt

    return best_val, counts


def _solve_master_lp(A: List[List[int]], d: List[int], c: List[float]) -> Tuple[List[float], List[float], float]:
    """主問題LP: min Σ c_p x_p s.t. Σ a_{ip} x_p ≥ d_i"""
    try:
        import numpy as np
        from scipy.optimize import linprog
    except Exception as e:
        raise RuntimeError("scipy が必要です") from e

    A_np = np.array(A, dtype=float)
    m_rows, p = A_np.shape
    c_np = np.array(c, dtype=float)

    # linprog は ≤ 形式なので符号反転
    A_ub = -A_np
    b_ub = -np.array(d, dtype=float)

    bounds = [(0, None)] * p
    res = linprog(c_np, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP 失敗: {res.message}")

    x = res.x.tolist()
    obj = float(res.fun)
    pi = (-res.ineqlin.marginals).tolist()

    return x, pi, obj


def solve_column_generation(
    inst: CuttingStockInstance,
    *,
    iter_limit: int = 200,
    time_limit_sec: float = 10.0,
    rc_tol: float = 1e-7,
) -> Dict:
    t0 = time.perf_counter()
    m = inst.m
    w = inst.w
    d = inst.d

    aborted = False
    best_cost, best_patterns = solve_bfd(inst)

    # 初期パターン: 各(母材タイプ, 製品)で最大詰め
    patterns: List[Tuple[int, List[int]]] = []
    for k in range(inst.K):
        for i in range(m):
            a = [0] * m
            a[i] = max(1, inst.L[k] // w[i])
            patterns.append((k, a))

    lp_obj: Optional[float] = None
    lp_x: Optional[List[float]] = None

    def time_up() -> bool:
        return (time.perf_counter() - t0) > time_limit_sec

    for it in range(iter_limit):
        if time_up():
            aborted = True
            break

        A = [[patterns[p][1][i] for p in range(len(patterns))] for i in range(m)]
        c = [inst.C[patterns[p][0]] for p in range(len(patterns))]

        try:
            x, pi, obj = _solve_master_lp(A, d, c)
        except RuntimeError:
            aborted = True
            lp_obj = None
            lp_x = None
            break

        lp_obj, lp_x = obj, x

        # 各母材タイプで価格付け問題を解き、reduced_cost < 0 のパターンを追加
        best_reduced_cost = 0.0
        best_new_pattern: Optional[Tuple[int, List[int]]] = None

        for k in range(inst.K):
            best_val, new_a = _pricing_knapsack(inst.L[k], w, pi)
            reduced_cost = inst.C[k] - best_val

            if reduced_cost < best_reduced_cost - rc_tol:
                best_reduced_cost = reduced_cost
                best_new_pattern = (k, new_a)

        if best_new_pattern is None:
            break

        k, new_a = best_new_pattern
        if sum(new_a) == 0 or (k, new_a) in [(p[0], p[1]) for p in patterns]:
            break

        patterns.append((k, new_a))

    # 整数化: LP解を切り上げ
    if lp_x is not None:
        chosen: List[Tuple[int, List[int]]] = []
        for (k, a), val in zip(patterns, lp_x):
            cnt = math.ceil(val - 1e-9)
            for _ in range(cnt):
                chosen.append((k, a[:]))

        int_cost = sum(inst.C[k] for k, _ in chosen)
        if int_cost < best_cost:
            best_cost = int_cost
            best_patterns = chosen

    t1 = time.perf_counter()

    return {
        "name": "Column Generation",
        "cost": best_cost,
        "patterns": best_patterns,
        "time_sec": t1 - t0,
    }
