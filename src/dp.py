# dp.py
"""DPによる解法"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple, Optional

from .models import CuttingStockInstance, solve_bfd


def solve_dp_anytime(
    inst: CuttingStockInstance,
    *,
    max_states: int = 300_000,
    time_limit_sec: float = 10.0,
) -> Dict:
    t0 = time.perf_counter()

    m = inst.m
    w = inst.w
    d0 = tuple(inst.d)

    max_L = max(inst.L)
    min_C = min(inst.C)

    def time_up() -> bool:
        return (time.perf_counter() - t0) > time_limit_sec

    best_cost, best_patterns = solve_bfd(inst)

    # パターン列挙: (母材タイプk, (a_0, ..., a_{m-1}))
    patterns: List[Tuple[int, Tuple[int, ...]]] = []
    pattern_enum_aborted = False

    def rec(k: int, i: int, rem: int, cur: List[int]) -> None:
        nonlocal pattern_enum_aborted
        if pattern_enum_aborted or time_up():
            pattern_enum_aborted = True
            return
        if i == m:
            if any(cur):
                patterns.append((k, tuple(cur)))
            return
        max_take = min(d0[i], rem // w[i])
        for cnt in range(max_take + 1):
            cur.append(cnt)
            rec(k, i + 1, rem - cnt * w[i], cur)
            cur.pop()

    for k in range(inst.K):
        if pattern_enum_aborted:
            break
        rec(k, 0, inst.L[k], [])

    if pattern_enum_aborted:
        t1 = time.perf_counter()
        return {
            "name": "DP",
            "cost": best_cost,
            "patterns": best_patterns,
            "time_sec": t1 - t0,
        }

    # 充填率が高い順にソート（枝刈りを早める）
    patterns.sort(key=lambda p: sum(p[1][i] * w[i] for i in range(m)) / inst.C[p[0]], reverse=True)

    visited_states = 0
    aborted = False
    memo: Dict[Tuple[int, ...], int] = {}

    def lower_bound(state: Tuple[int, ...]) -> int:
        rem_len = sum(state[i] * w[i] for i in range(m))
        return math.ceil(rem_len / max_L) * min_C

    cur_patterns: List[Tuple[int, Tuple[int, ...]]] = []

    def dfs(state: Tuple[int, ...], used_cost: int) -> Optional[int]:
        nonlocal visited_states, aborted, best_cost, best_patterns

        if aborted:
            return None

        visited_states += 1
        if visited_states > max_states or time_up():
            aborted = True
            return None

        if all(x == 0 for x in state):
            if used_cost < best_cost:
                best_cost = used_cost
                best_patterns = [(k, list(a)) for k, a in cur_patterns]
            return 0

        # 枝刈り: 下界 + 現在コスト >= 暫定解
        if used_cost + lower_bound(state) >= best_cost:
            return None

        if state in memo:
            if used_cost + memo[state] >= best_cost:
                return memo[state]

        best_add: Optional[int] = None

        for k, a in patterns:
            if all(a[i] <= state[i] for i in range(m)):
                nxt = tuple(state[i] - a[i] for i in range(m))
                cur_patterns.append((k, a))
                sub = dfs(nxt, used_cost + inst.C[k])
                cur_patterns.pop()

                if aborted:
                    return None

                if sub is not None:
                    cand = inst.C[k] + sub
                    if best_add is None or cand < best_add:
                        best_add = cand

        if best_add is not None:
            memo[state] = best_add

        return best_add

    dfs(d0, 0)

    t1 = time.perf_counter()

    return {
        "name": "DP",
        "cost": best_cost,
        "patterns": best_patterns,
        "time_sec": t1 - t0,
    }
