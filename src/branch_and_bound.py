# branch_and_bound.py
"""分枝限定法による解法"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

from .models import CuttingStockInstance, solve_bfd


def solve_branch_and_bound(
    inst: CuttingStockInstance,
    *,
    time_limit_sec: float = 10.0,
    node_limit: int = 2_000_000,
) -> Dict:
    t0 = time.perf_counter()
    m = inst.m

    items: List[Tuple[int, int]] = []
    for i, (wi, di) in enumerate(zip(inst.w, inst.d)):
        items.extend([(wi, i)] * di)
    items.sort(key=lambda x: (-x[0], x[1]))

    total_len = sum(x for x, _ in items)
    max_L = max(inst.L)
    min_C = min(inst.C)

    best_cost, best_patterns = solve_bfd(inst)

    bins: List[Tuple[int, int, List[int]]] = []
    aborted = False
    visited_nodes = 0

    def lower_bound(remaining_sum_len: int) -> int:
        return math.ceil(remaining_sum_len / max_L) * min_C

    def current_cost() -> int:
        return sum(inst.C[k] for k, _, _ in bins)

    def should_abort() -> bool:
        nonlocal aborted
        if time.perf_counter() - t0 > time_limit_sec:
            aborted = True
            return True
        return False

    def dfs(idx: int, remaining_sum_len: int) -> None:
        nonlocal best_cost, best_patterns, visited_nodes, aborted

        if aborted:
            return

        visited_nodes += 1
        if visited_nodes > node_limit or should_abort():
            aborted = True
            return

        if idx == len(items):
            cost = current_cost()
            if cost < best_cost:
                best_cost = cost
                best_patterns = [(k, counts[:]) for k, _, counts in bins]
            return

        if current_cost() + lower_bound(remaining_sum_len) >= best_cost:
            return

        length, i = items[idx]

        # 対称性カット: 同じ(母材タイプ, 残容量)は一度だけ試す
        tried = set()

        for bi, (k, rem, counts) in enumerate(bins):
            if rem < length:
                continue
            key = (k, rem)
            if key in tried:
                continue
            tried.add(key)

            bins[bi] = (k, rem - length, counts)
            counts[i] += 1
            dfs(idx + 1, remaining_sum_len - length)
            counts[i] -= 1
            bins[bi] = (k, rem, counts)

            if aborted:
                return

        for k in range(inst.K):
            if inst.L[k] < length:
                continue
            if current_cost() + inst.C[k] >= best_cost:
                continue

            counts = [0] * m
            counts[i] = 1
            bins.append((k, inst.L[k] - length, counts))
            dfs(idx + 1, remaining_sum_len - length)
            bins.pop()

            if aborted:
                return

    dfs(0, total_len)

    t1 = time.perf_counter()

    return {
        "name": "Branch & Bound",
        "cost": best_cost,
        "patterns": best_patterns,
        "time_sec": t1 - t0,
    }
