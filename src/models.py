# models.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class CuttingStockInstance:
    """
    切り出し在庫問題のインスタンス

    I = {0, ..., m-1}: 製品タイプ集合
    K = {0, ..., K-1}: 母材タイプ集合
    """
    w: List[int]  # w[i]: 製品 i の長さ
    d: List[int]  # d[i]: 製品 i の需要本数
    L: List[int]  # L[k]: 母材タイプ k の長さ
    C: List[int]  # C[k]: 母材タイプ k のコスト

    @staticmethod
    def create(
        w: List[int],
        d: List[int],
        L: int | List[int],
        C: int | List[int] | None = None,
    ) -> "CuttingStockInstance":
        L_list = [L] if isinstance(L, int) else list(L)
        if C is None:
            C_list = L_list[:]
        elif isinstance(C, int):
            C_list = [C]
        else:
            C_list = list(C)
        return CuttingStockInstance(w=w, d=d, L=L_list, C=C_list)

    @property
    def m(self) -> int:
        return len(self.w)

    @property
    def K(self) -> int:
        return len(self.L)


def solve_bfd(inst: CuttingStockInstance) -> Tuple[int, List[Tuple[int, List[int]]]]:
    """Best-Fit Decreasing による実行可能解"""
    m = inst.m

    items: List[Tuple[int, int]] = []
    for i, (wi, di) in enumerate(zip(inst.w, inst.d)):
        items.extend([(wi, i)] * di)
    items.sort(key=lambda x: (-x[0], x[1]))

    sorted_stocks = sorted(range(inst.K), key=lambda k: -inst.L[k])
    bins: List[Tuple[int, int, List[int]]] = []

    for length, i in items:
        best_bin = -1
        best_after = None

        for bi, (k, rem, counts) in enumerate(bins):
            if length <= rem:
                after = rem - length
                if best_after is None or after < best_after:
                    best_after = after
                    best_bin = bi

        if best_bin != -1:
            k, rem, counts = bins[best_bin]
            bins[best_bin] = (k, rem - length, counts)
            counts[i] += 1
        else:
            for k in sorted_stocks:
                if inst.L[k] >= length:
                    counts = [0] * m
                    counts[i] = 1
                    bins.append((k, inst.L[k] - length, counts))
                    break

    total_cost = sum(inst.C[k] for k, _, _ in bins)
    patterns = [(k, counts) for k, _, counts in bins]

    return total_cost, patterns
