"""Benchmark tables for coprune-lab. Run: python3 benchmarks/bench_coprune.py

Pools of windows are generated once per configuration and reused across
parameter sweeps (paired comparisons, less Monte Carlo noise).
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coprune_lab import (  # noqa: E402
    deficit_rate_bound,
    generate_window,
    prune,
    simulate_ledger,
    speedup,
)

N = 120


def pool(seed, width=8, n=N, **kw):
    rng = random.Random(seed)
    return [generate_window(rng, width, **kw) for _ in range(n)]


def avg(xs):
    return sum(xs) / len(xs)


def main():
    print("== 1. Union growth vs window width (E=512, top-10) ==")
    for noise in (0.5, 1.0, 2.0):
        row = []
        for w in (1, 2, 4, 8, 16, 32):
            row.append(f"W={w}:{avg([len(x.union()) for x in pool(1, w, noise=noise)]):.1f}")
        print(f"  noise={noise}: " + "  ".join(row))

    base = pool(11, 8)
    print(f"\n== 2. Core union size vs k_min (W=8, unpruned union "
          f"{avg([len(x.union()) for x in base]):.1f}) ==")
    print("  " + "  ".join(
        f"k_min={k}:{avg([len(x.core_union(k)) for x in base]):.1f}"
        for k in range(0, 11)))

    print("\n== 3. Retained mass vs budget x k_min (W=8, aggregate) ==")
    print("  budget | " + " ".join(f"k={k:<5}" for k in (0, 1, 2, 3, 4, 6)))
    for b in (16, 24, 32, 40, 48):
        cells = []
        for k in (0, 1, 2, 3, 4, 6):
            cells.append(f"{avg([prune(x, k, b).retained_mass for x in base]):.3f}")
        print(f"  {b:<6} | " + "  ".join(cells))

    print("\n== 4. Worst-token mass + core-truncation rate vs k_min ==")
    for b in (16, 24, 32):
        cells = []
        for k in (0, 1, 2, 3, 4, 6):
            rs = [prune(x, k, b) for x in base]
            cells.append(f"k={k}:{avg([r.worst_mass for r in rs]):.3f}"
                         f"/{avg([r.core_truncated for r in rs]):.0%}")
        print(f"  budget={b}: " + "  ".join(cells))

    print("\n== 5. Residual selection strategy (W=8, k_min=2, budget=32) ==")
    for strat in ("aggregate", "max_weight", "round_robin", "random"):
        rs = [prune(x, 2, 32, strat, random.Random(i))
              for i, x in enumerate(base)]
        print(f"  {strat:<12} mean={avg([r.retained_mass for r in rs]):.4f} "
              f"worst={avg([r.worst_mass for r in rs]):.4f}")

    print("\n== 6. Retained mass vs routing-weight skew alpha (budget=32) ==")
    for alpha in (0.0, 0.5, 1.0, 1.5, 2.0):
        p = pool(5, 8, alpha=alpha)
        print(f"  alpha={alpha}: {avg([prune(x, 2, 32).retained_mass for x in p]):.4f}")

    print("\n== 7. Retained mass vs routing correlation (budget=32) ==")
    for noise in (0.5, 1.0, 1.5, 2.0):
        p = pool(6, 8, noise=noise)
        u = avg([len(x.union()) for x in p])
        m = avg([prune(x, 2, 32).retained_mass for x in p])
        print(f"  noise={noise}: union={u:.1f} retained={m:.4f}")

    print("\n== 8. Verify-step speedup vs fetch cost (union 50 -> budget) ==")
    for fc in (0.1, 0.5, 1.0, 3.0):
        print(f"  fetch_cost={fc}: " + "  ".join(
            f"B={b}:{speedup(50, b, 8, 10, fetch_cost=fc):.3f}x"
            for b in (40, 32, 24, 16)))

    print("\n== 9. Batch of 8 sequences, W=4 each: distinct experts ==")
    rng = random.Random(12)
    unions, pruned = [], []
    for _ in range(60):
        wins = [generate_window(rng, 4) for _ in range(8)]
        unions.append(len(set().union(*[w.union() for w in wins])))
        pruned.append(len(set().union(*[prune(w, 2, 24).kept for w in wins])))
    print(f"  unpruned union={avg(unions):.1f}  per-sequence prune to 24 "
          f"-> total distinct={avg(pruned):.1f}")

    print("\n== 10. DriftGuard ledger (20k steps, cap=3) ==")
    for mode in ("strict", "always", "guard"):
        r = simulate_ledger(20000, 7, mode=mode)
        print(f"  {mode:<7} extra={r.extra_accepts:<6} "
              f"deficit/step={r.total_deficit / 20000:.4f} "
              f"max_ledger={r.max_ledger:.3f}")
    for decay in (0.9, 0.95, 0.99, 0.999):
        r = simulate_ledger(20000, 7, decay=decay, mode="guard")
        print(f"  decay={decay:<6} extra={r.extra_accepts:<6} "
              f"deficit/step={r.total_deficit / 20000:.4f} "
              f"(bound {deficit_rate_bound(3.0, decay):.4f})")


if __name__ == "__main__":
    main()
