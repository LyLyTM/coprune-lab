"""Toy simulation of window-aware expert pruning (CoPrune) and a bounded
acceptance-deficit ledger (DriftGuard), inspired by LuckySpec
(arXiv:2612.19204).

Pure Python, no real model. A verification window is W tokens, each routed
to top-k experts out of E with rank-decayed routing weights. Experts shared
inside the window are fetched once, so the cost driver is the size of the
*union* of routed experts, not W*k. CoPrune keeps every token's top-k_min
core experts, then spends the remaining distinct-expert budget on residual
experts chosen by aggregate normalized routing utility across the window,
and renormalizes each token's surviving weights to the original sum.

The questions this toy can answer exactly:
  * how fast the unpruned union grows with W and with routing correlation;
  * for a fixed distinct-expert budget, which k_min retains the most
    routing mass (the core guarantee is not free: core unions eat budget);
  * whether aggregate-utility residual selection beats per-token fairness
    (round-robin), max-single-weight, and random selection;
  * how much fetch-time saving a given mass loss buys;
  * whether a bounded leaky-integrator ledger really bounds the long-run
    rate of relaxed-acceptance deficit, and at what acceptance cost.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Routing window generation
# --------------------------------------------------------------------------

def rank_weights(k: int, alpha: float) -> list[float]:
    """Routing weights by rank: w_r proportional to (r+1)^-alpha, sum 1."""
    if k <= 0:
        raise ValueError("k must be positive")
    raw = [(r + 1) ** (-alpha) for r in range(k)]
    s = sum(raw)
    return [x / s for x in raw]


@dataclass
class Window:
    """One verification window: per token, [(expert, weight), ...] by rank."""
    tokens: list[list[tuple[int, float]]]

    @property
    def width(self) -> int:
        return len(self.tokens)

    def union(self) -> set[int]:
        out: set[int] = set()
        for tok in self.tokens:
            out.update(e for e, _ in tok)
        return out

    def core_union(self, k_min: int) -> set[int]:
        out: set[int] = set()
        for tok in self.tokens:
            out.update(e for e, _ in tok[:k_min])
        return out


def generate_window(
    rng: random.Random,
    width: int,
    n_experts: int = 512,
    topk: int = 10,
    alpha: float = 1.0,
    topic_size: int = 64,
    topic_boost: float = 2.0,
    noise: float = 1.0,
) -> Window:
    """Window whose tokens share a latent topic: a random subset of
    `topic_size` experts gets a score boost, each token adds Gaussian
    noise, and the top-`topk` experts receive rank-decayed weights.

    noise -> 0 makes every token route identically (union = topk);
    topic_boost -> 0 with large noise makes tokens near-independent.
    """
    topic = set(rng.sample(range(n_experts), topic_size))
    weights = rank_weights(topk, alpha)
    tokens = []
    for _ in range(width):
        scored = [
            ((topic_boost if e in topic else 0.0) + rng.gauss(0.0, noise), e)
            for e in range(n_experts)
        ]
        scored.sort(reverse=True)
        tokens.append([(e, weights[r]) for r, (_, e) in enumerate(scored[:topk])])
    return Window(tokens)


# --------------------------------------------------------------------------
# Pruning strategies
# --------------------------------------------------------------------------

@dataclass
class PruneResult:
    kept: set[int]            # distinct experts fetched for the window
    retained_mass: float      # mean per-token routing mass kept, in [0, 1]
    worst_mass: float         # min per-token retained mass
    core_truncated: bool      # True if budget < core union (guarantee broken)

    @property
    def distinct(self) -> int:
        return len(self.kept)

    @property
    def l1_error(self) -> float:
        """Mean L1 distance between original weights and the renormalized
        pruned weights. Exactly 2*(1 - retained_mass) tokenwise."""
        return 2.0 * (1.0 - self.retained_mass)


def _residual_scores(window: Window, core: set[int], strategy: str,
                     rng: random.Random) -> list[int]:
    """Residual (non-core) routed experts, best first, per strategy."""
    agg: dict[int, float] = {}
    mx: dict[int, float] = {}
    for tok in window.tokens:
        for e, w in tok:
            if e in core:
                continue
            agg[e] = agg.get(e, 0.0) + w
            mx[e] = max(mx.get(e, 0.0), w)
    if strategy == "aggregate":
        return sorted(agg, key=lambda e: (-agg[e], e))
    if strategy == "max_weight":
        return sorted(mx, key=lambda e: (-mx[e], e))
    if strategy == "random":
        out = list(agg)
        rng.shuffle(out)
        return out
    if strategy == "round_robin":
        # Per-token fairness: cycle through tokens, each claims its best
        # remaining residual expert.
        chosen: list[int] = []
        seen: set[int] = set()
        queues = [[e for e, _ in tok if e not in core] for tok in window.tokens]
        progressed = True
        while progressed:
            progressed = False
            for q in queues:
                while q and q[0] in seen:
                    q.pop(0)
                if q:
                    e = q.pop(0)
                    seen.add(e)
                    chosen.append(e)
                    progressed = True
        return chosen
    raise ValueError(f"unknown strategy: {strategy}")


def prune(window: Window, k_min: int, budget: int,
          strategy: str = "aggregate",
          rng: random.Random | None = None) -> PruneResult:
    """CoPrune-style pruning to at most `budget` distinct experts.

    Core = union of each token's top-k_min. If the core alone exceeds the
    budget the guarantee cannot hold: core experts are then ranked by
    aggregate utility and truncated, and `core_truncated` is set so callers
    can see the regime instead of silently assuming the guarantee.
    """
    if budget <= 0:
        raise ValueError("budget must be positive")
    rng = rng or random.Random(0)
    core = window.core_union(k_min)
    truncated = False
    if len(core) > budget:
        truncated = True
        agg: dict[int, float] = {}
        for tok in window.tokens:
            for e, w in tok:
                if e in core:
                    agg[e] = agg.get(e, 0.0) + w
        kept = set(sorted(core, key=lambda e: (-agg[e], e))[:budget])
    else:
        kept = set(core)
        room = budget - len(kept)
        if room > 0:
            kept.update(_residual_scores(window, core, strategy, rng)[:room])
    masses = [
        sum(w for e, w in tok if e in kept) for tok in window.tokens
    ]
    return PruneResult(
        kept=kept,
        retained_mass=sum(masses) / len(masses),
        worst_mass=min(masses),
        core_truncated=truncated,
    )


def renormalized(window: Window, kept: set[int]) -> list[list[tuple[int, float]]]:
    """Per-token surviving weights rescaled to the original weight sum (1)."""
    out = []
    for tok in window.tokens:
        surv = [(e, w) for e, w in tok if e in kept]
        m = sum(w for _, w in surv)
        out.append([(e, w / m) for e, w in surv] if m > 0 else [])
    return out


# --------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------

def window_time(distinct: int, width: int, topk: int,
                fetch_cost: float = 1.0, slot_cost: float = 0.02,
                fixed: float = 5.0) -> float:
    """Toy verify-step time: fixed cost + fetching each distinct expert's
    weights once + per routed slot compute. Fetch dominates when experts
    are large / off-device; slot cost dominates when everything is resident.
    """
    return fixed + fetch_cost * distinct + slot_cost * width * topk


def speedup(unpruned_distinct: int, pruned_distinct: int, width: int,
            topk: int, **kw) -> float:
    return (window_time(unpruned_distinct, width, topk, **kw)
            / window_time(pruned_distinct, width, topk, **kw))


# --------------------------------------------------------------------------
# Monte Carlo helpers
# --------------------------------------------------------------------------

def mean_over_windows(n_windows: int, seed: int, fn, **gen_kw):
    """Average fn(window) over generated windows (fn may return a tuple)."""
    rng = random.Random(seed)
    width = gen_kw.pop("width")
    acc = None
    for _ in range(n_windows):
        val = fn(generate_window(rng, width, **gen_kw))
        if acc is None:
            acc = list(val) if isinstance(val, tuple) else val
        elif isinstance(val, tuple):
            for i, v in enumerate(val):
                acc[i] += v
        else:
            acc += val
    if isinstance(acc, list):
        return tuple(a / n_windows for a in acc)
    return acc / n_windows


# --------------------------------------------------------------------------
# DriftGuard-style bounded deficit ledger
# --------------------------------------------------------------------------

@dataclass
class LedgerResult:
    extra_accepts: int        # relaxed accepts beyond strict verification
    total_deficit: float      # summed log-prob deficit of relaxed accepts
    max_ledger: float         # peak ledger value (must stay <= cap)
    offered: int              # relaxable candidates offered


def simulate_ledger(n_steps: int, seed: int, cap: float = 3.0,
                    decay: float = 0.95, offer_rate: float = 0.3,
                    deficit_mean: float = 0.7,
                    protected_frac: float = 0.1,
                    mode: str = "guard") -> LedgerResult:
    """Each step may offer a draft token that strict verification rejects
    but relaxed acceptance could take at a log-prob deficit d ~ Exp(mean).
    A fraction `protected_frac` of offers touch protected vocabulary and
    can never be relaxed. Modes:
      strict -- never relax (baseline);
      always -- relax every unprotected offer (unbounded deficit rate);
      guard  -- relax only if the leaky ledger L <- decay*L + d stays
                within `cap` (L decays every step regardless).
    """
    rng = random.Random(seed)
    ledger = 0.0
    extra = 0
    total_deficit = 0.0
    max_ledger = 0.0
    offered = 0
    for _ in range(n_steps):
        ledger *= decay
        if rng.random() >= offer_rate:
            continue
        if rng.random() < protected_frac:
            continue
        offered += 1
        d = rng.expovariate(1.0 / deficit_mean)
        take = False
        if mode == "always":
            take = True
        elif mode == "guard":
            take = ledger + d <= cap
        elif mode != "strict":
            raise ValueError(f"unknown mode: {mode}")
        if take:
            extra += 1
            total_deficit += d
            ledger += d
            max_ledger = max(max_ledger, ledger)
    return LedgerResult(extra, total_deficit, max_ledger, offered)


def deficit_rate_bound(cap: float, decay: float) -> float:
    """Steady-state ceiling on accepted deficit per step for the guard:
    the ledger sheds at most (1-decay)*cap per step, so in the long run
    accepted deficit per step cannot exceed that (plus a one-off cap)."""
    return (1.0 - decay) * cap
