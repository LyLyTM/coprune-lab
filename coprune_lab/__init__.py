"""coprune-lab: toy simulation of CoPrune expert pruning + DriftGuard ledger."""

from .core import (  # noqa: F401
    LedgerResult,
    PruneResult,
    Window,
    deficit_rate_bound,
    generate_window,
    mean_over_windows,
    prune,
    rank_weights,
    renormalized,
    simulate_ledger,
    speedup,
    window_time,
)

__version__ = "0.1.0"
