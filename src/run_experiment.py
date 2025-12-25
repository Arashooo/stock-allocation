# run_experiment.py
from __future__ import annotations

from typing import Dict, List

from .models import CuttingStockInstance
from .dp import solve_dp_anytime
from .branch_and_bound import solve_branch_and_bound
from .column_generation import solve_column_generation

# 再帰制限を考慮してスキップ
MAX_ITEMS_FOR_BNB = 500


def print_results_table(results: List[Dict]) -> None:
    headers = ["name", "cost", "time_sec"]
    colw = {h: len(h) for h in headers}

    for r in results:
        colw["name"] = max(colw["name"], len(str(r.get("name", "-"))))
        colw["cost"] = max(colw["cost"], len(str(r.get("cost", "-"))))
        time_sec = r.get("time_sec")
        colw["time_sec"] = max(colw["time_sec"], len(f'{time_sec:.4f}' if time_sec else "-"))

    line = " | ".join(h.ljust(colw[h]) for h in headers)
    sep = "-+-".join("-" * colw[h] for h in headers)
    print(line)
    print(sep)

    for r in results:
        time_sec = r.get("time_sec")
        time_str = "-" if time_sec is None else f'{time_sec:.4f}'
        print(
            " | ".join(
                [
                    str(r.get("name", "-")).ljust(colw["name"]),
                    str(r.get("cost", "-")).rjust(colw["cost"]),
                    time_str.rjust(colw["time_sec"]),
                ]
            )
        )


def run_all(
    inst: CuttingStockInstance,
    *,
    dp_max_states: int = 300_000,
    dp_time_limit_sec: float = 10.0,
    bnb_time_limit_sec: float = 10.0,
    bnb_node_limit: int = 2_000_000,
    cg_time_limit_sec: float = 10.0,
    cg_iter_limit: int = 200,
) -> List[Dict]:
    results: List[Dict] = []

    total_items = sum(inst.d)
    skip_dp_bnb = total_items > MAX_ITEMS_FOR_BNB

    if skip_dp_bnb:
        results.append({"name": "DP", "cost": "-"})
        results.append({"name": "Branch & Bound", "cost": "-"})
    else:
        results.append(solve_dp_anytime(inst, max_states=dp_max_states, time_limit_sec=dp_time_limit_sec))
        results.append(
            solve_branch_and_bound(
                inst,
                time_limit_sec=bnb_time_limit_sec,
                node_limit=bnb_node_limit,
            )
        )

    results.append(
        solve_column_generation(
            inst,
            time_limit_sec=cg_time_limit_sec,
            iter_limit=cg_iter_limit,
        )
    )

    return results


# (名前, L, C, w, d)
INSTANCES = [
    ("A", [500, 1000, 1500], None, [50, 100, 150, 200], [50, 40, 30, 20]),
    ("B", [10000, 20000, 30000], None, [100, 150, 200, 250], [100, 90, 80, 70]),
    ("C", [1000, 1500, 2000, 2500, 3000], None,
     [100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800],
     [200, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]),
    ("D", [6000, 9000, 12000], None,
     [500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500],
     [300, 250, 200, 180, 150, 120, 100, 80, 50]),
]


def main() -> None:
    for name, L, C, w, d in INSTANCES:
        inst = CuttingStockInstance.create(w=w, d=d, L=L, C=C)

        L_str = inst.L if len(inst.L) > 1 else inst.L[0]
        C_str = inst.C if inst.C != inst.L else "=L"
        print(f"=== {name}: L={L_str}, C={C_str} ===")
        print(f"製品タイプ数={inst.m}, 総本数={sum(d)}, 総長さ={sum(wi * di for wi, di in zip(w, d))}")
        print()

        results = run_all(inst)

        print_results_table(results)
        print()
        print()


if __name__ == "__main__":
    main()
