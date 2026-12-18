import random
import unittest

from coprune_lab import (
    Window,
    deficit_rate_bound,
    generate_window,
    prune,
    rank_weights,
    renormalized,
    simulate_ledger,
    speedup,
    window_time,
)


def hand_window():
    # 3 tokens, weights already normalized per token.
    return Window(tokens=[
        [(1, 0.5), (2, 0.3), (3, 0.2)],
        [(1, 0.5), (4, 0.3), (5, 0.2)],
        [(6, 0.6), (2, 0.25), (7, 0.15)],
    ])


class TestWeightsAndGeneration(unittest.TestCase):
    def test_rank_weights_sum_to_one(self):
        for alpha in (0.0, 0.5, 1.0, 2.0):
            self.assertAlmostEqual(sum(rank_weights(10, alpha)), 1.0)

    def test_rank_weights_flat_at_alpha_zero(self):
        self.assertTrue(all(abs(w - 0.1) < 1e-12 for w in rank_weights(10, 0.0)))

    def test_rank_weights_decreasing_for_positive_alpha(self):
        w = rank_weights(10, 1.0)
        self.assertTrue(all(w[i] > w[i + 1] for i in range(9)))

    def test_generated_window_shape(self):
        win = generate_window(random.Random(0), width=8)
        self.assertEqual(win.width, 8)
        for tok in win.tokens:
            self.assertEqual(len(tok), 10)
            self.assertEqual(len({e for e, _ in tok}), 10)
            self.assertAlmostEqual(sum(w for _, w in tok), 1.0)

    def test_zero_noise_identical_routing(self):
        win = generate_window(random.Random(0), width=8, noise=0.0)
        self.assertEqual(len(win.union()), 10)

    def test_union_grows_with_width(self):
        rng = random.Random(1)
        small = [len(generate_window(rng, 2).union()) for _ in range(30)]
        rng = random.Random(1)
        large = [len(generate_window(rng, 16).union()) for _ in range(30)]
        self.assertGreater(sum(large) / 30, sum(small) / 30 + 10)


class TestPrune(unittest.TestCase):
    def test_full_budget_keeps_everything(self):
        win = hand_window()
        r = prune(win, k_min=1, budget=len(win.union()))
        self.assertEqual(r.retained_mass, 1.0)
        self.assertEqual(r.worst_mass, 1.0)
        self.assertFalse(r.core_truncated)

    def test_budget_respected(self):
        rng = random.Random(2)
        for _ in range(20):
            win = generate_window(rng, 8)
            for budget in (8, 16, 24, 32):
                self.assertLessEqual(prune(win, 2, budget).distinct, budget)

    def test_core_guarantee_when_budget_allows(self):
        rng = random.Random(3)
        for _ in range(20):
            win = generate_window(rng, 8)
            core = win.core_union(2)
            r = prune(win, 2, budget=len(core) + 5)
            self.assertTrue(core <= r.kept)
            self.assertFalse(r.core_truncated)

    def test_core_truncation_flagged(self):
        win = hand_window()  # core union at k_min=2 is {1,2,4,6}, size 4
        r = prune(win, k_min=2, budget=3)
        self.assertTrue(r.core_truncated)
        self.assertEqual(r.distinct, 3)

    def test_aggregate_picks_shared_residual(self):
        # Core (k_min=1) = {1, 6}; one residual slot. Aggregate utilities:
        # expert 2 appears twice (0.3+0.25=0.55) vs 4 (0.3), 3/5 (0.2), 7.
        r = prune(hand_window(), k_min=1, budget=3, strategy="aggregate")
        self.assertEqual(r.kept, {1, 6, 2})

    def test_max_weight_ignores_sharing(self):
        # Max single weights: 4 and 2 both peak at 0.3; tie broken by id,
        # but the point is sharing gives expert 2 no bonus here.
        r = prune(hand_window(), k_min=1, budget=3, strategy="max_weight")
        self.assertIn(2, r.kept)  # tie-break only; see benchmark for the gap

    def test_aggregate_beats_random_on_average(self):
        rng = random.Random(4)
        agg = rnd = 0.0
        for i in range(40):
            win = generate_window(rng, 8)
            agg += prune(win, 2, 24, "aggregate").retained_mass
            rnd += prune(win, 2, 24, "random", random.Random(i)).retained_mass
        self.assertGreater(agg, rnd + 2.0)  # >5 points per window

    def test_more_budget_never_hurts_mass(self):
        rng = random.Random(5)
        for _ in range(20):
            win = generate_window(rng, 8)
            masses = [prune(win, 2, b).retained_mass for b in (12, 20, 28, 40)]
            self.assertTrue(all(masses[i] <= masses[i + 1] + 1e-12
                                  for i in range(3)))

    def test_renormalized_sums_preserved(self):
        win = hand_window()
        r = prune(win, k_min=1, budget=3)
        for tok in renormalized(win, r.kept):
            self.assertAlmostEqual(sum(w for _, w in tok), 1.0)

    def test_l1_error_identity(self):
        win = hand_window()
        r = prune(win, k_min=1, budget=3)
        renorm = renormalized(win, r.kept)
        l1 = 0.0
        for orig, new in zip(win.tokens, renorm):
            new_d = dict(new)
            l1 += sum(abs(new_d.get(e, 0.0) - w) for e, w in orig)
        self.assertAlmostEqual(l1 / win.width, r.l1_error)

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            prune(hand_window(), 1, 3, strategy="nope")


class TestCostModel(unittest.TestCase):
    def test_time_increases_with_distinct(self):
        self.assertLess(window_time(20, 8, 10), window_time(40, 8, 10))

    def test_speedup_above_one_when_pruning(self):
        self.assertGreater(speedup(50, 32, 8, 10), 1.0)
        self.assertEqual(speedup(32, 32, 8, 10), 1.0)

    def test_fetch_dominated_regime_speedup_near_ratio(self):
        # Huge fetch cost: speedup -> distinct ratio 50/25 = 2.
        s = speedup(50, 25, 8, 10, fetch_cost=1000.0, fixed=0.0, slot_cost=0.0)
        self.assertAlmostEqual(s, 2.0)


class TestLedger(unittest.TestCase):
    def test_strict_never_relaxes(self):
        r = simulate_ledger(5000, 0, mode="strict")
        self.assertEqual(r.extra_accepts, 0)
        self.assertEqual(r.total_deficit, 0.0)

    def test_guard_ledger_never_exceeds_cap(self):
        for cap in (0.5, 1.0, 3.0):
            r = simulate_ledger(20000, 1, cap=cap, mode="guard")
            self.assertLessEqual(r.max_ledger, cap + 1e-9)

    def test_guard_between_strict_and_always(self):
        always = simulate_ledger(20000, 2, mode="always")
        guard = simulate_ledger(20000, 2, mode="guard")
        self.assertGreater(guard.extra_accepts, 0)
        self.assertLess(guard.extra_accepts, always.extra_accepts)
        self.assertLess(guard.total_deficit, always.total_deficit)

    def test_deficit_rate_respects_bound(self):
        n = 60000
        for decay in (0.9, 0.95, 0.99):
            r = simulate_ledger(n, 3, cap=3.0, decay=decay, mode="guard")
            # Long-run rate <= (1-decay)*cap, plus one-off cap amortized.
            self.assertLessEqual(r.total_deficit / n,
                                 deficit_rate_bound(3.0, decay) + 3.0 / n + 1e-9)

    def test_slower_decay_accepts_less(self):
        fast = simulate_ledger(20000, 4, decay=0.9, mode="guard")
        slow = simulate_ledger(20000, 4, decay=0.99, mode="guard")
        self.assertGreater(fast.extra_accepts, slow.extra_accepts)

    def test_protected_offers_never_relaxed(self):
        r = simulate_ledger(5000, 5, protected_frac=1.0, mode="always")
        self.assertEqual(r.extra_accepts, 0)
        self.assertEqual(r.offered, 0)


if __name__ == "__main__":
    unittest.main()
