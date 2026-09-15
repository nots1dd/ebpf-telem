"""Unit tests for benchmarks/stats.py (stdlib unittest, no GPU needed)."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                "..")))
from benchmarks import stats  # noqa: E402


def make_samples(base_tok_s, n=20, jitter=2.0, seed=0):
    """Synthetic ok-request samples around a mean tok/s."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        tok = base_tok_s + rng.uniform(-jitter, jitter)
        out.append({"ok": True, "latency_ms": 1000.0 * 64.0 / tok,
                    "tok_s": tok})
    return out


def make_rep(static_tok, adaptive_tok, seed):
    return {
        "static": {"samples": make_samples(static_tok, seed=seed)},
        "adaptive": {"samples": make_samples(adaptive_tok, seed=seed + 1000)},
    }


class TestPercentile(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(stats.percentile([1, 2, 3], 50), 2)
        self.assertEqual(stats.percentile([10], 99), 10)
        self.assertIsNone(stats.percentile([], 50))

    def test_interpolation(self):
        # unsorted input is sorted internally
        self.assertAlmostEqual(stats.percentile([4, 1, 3, 2], 25), 1.75)
        self.assertAlmostEqual(stats.percentile([1, 2, 3, 4], 100), 4)

    def test_monotonic(self):
        vals = list(range(1, 101))
        self.assertLessEqual(stats.percentile(vals, 50),
                             stats.percentile(vals, 95))
        self.assertLessEqual(stats.percentile(vals, 95),
                             stats.percentile(vals, 99))


class TestSummarizeArm(unittest.TestCase):
    def test_availability_and_means(self):
        samples = make_samples(100.0, n=10, seed=1)
        samples += [{"ok": False, "latency_ms": None, "tok_s": None}]
        s = stats.summarize_arm(samples)
        self.assertEqual(s["n"], 11)
        self.assertEqual(s["errors"], 1)
        self.assertAlmostEqual(s["availability"], 10 / 11)
        self.assertAlmostEqual(s["mean_tok_s"], 100.0, delta=2.0)
        self.assertIsNotNone(s["p50_latency_ms"])
        self.assertLessEqual(s["p50_latency_ms"], s["p99_latency_ms"])

    def test_empty(self):
        s = stats.summarize_arm([])
        self.assertEqual(s["n"], 0)
        self.assertEqual(s["availability"], 0.0)
        self.assertIsNone(s["mean_tok_s"])


class TestBootstrapCI(unittest.TestCase):
    def test_ci_contains_true_delta(self):
        # synthetic paired data with a known +10 tok/s adaptive advantage
        rng = random.Random(7)
        deltas = [10.0 + rng.gauss(0, 1.5) for _ in range(8)]
        res = stats.bootstrap_ci(deltas)
        lo, hi = res["ci95"]
        self.assertLessEqual(lo, 10.0)
        self.assertGreaterEqual(hi, 10.0)
        self.assertAlmostEqual(res["mean"], sum(deltas) / len(deltas))
        self.assertGreater(lo, 0.0)  # strong effect: CI excludes 0

    def test_reproducible_seed(self):
        deltas = [1.0, -2.0, 3.0, 0.5, -0.5, 2.0]
        a = stats.bootstrap_ci(deltas)
        b = stats.bootstrap_ci(deltas)
        self.assertEqual(a["ci95"], b["ci95"])

    def test_empty(self):
        res = stats.bootstrap_ci([])
        self.assertIsNone(res["mean"])
        self.assertEqual(res["ci95"], [None, None])


class TestWilcoxon(unittest.TestCase):
    def test_clear_effect_significant(self):
        # 20 pairs all positive with healthy magnitude -> tiny p
        rng = random.Random(3)
        deltas = [5.0 + rng.gauss(0, 1.0) for _ in range(20)]
        res = stats.wilcoxon_signed_rank(deltas)
        self.assertEqual(res["n"], 20)
        self.assertIsNotNone(res["p"])
        self.assertLess(res["p"], 0.001)

    def test_pure_noise_not_significant(self):
        # symmetric noise around zero -> p should not be tiny
        rng = random.Random(11)
        deltas = [rng.gauss(0, 1.0) for _ in range(20)]
        res = stats.wilcoxon_signed_rank(deltas)
        self.assertGreater(res["p"], 0.01)

    def test_zeros_dropped_and_empty(self):
        res = stats.wilcoxon_signed_rank([0.0, 0.0])
        self.assertEqual(res["n"], 0)
        self.assertIsNone(res["p"])

    def test_ties_average_ranks(self):
        res = stats.wilcoxon_signed_rank([1.0, 1.0, -1.0, 2.0])
        self.assertEqual(res["n"], 4)
        self.assertIsNotNone(res["p"])
        self.assertGreaterEqual(res["p"], 0.0)
        self.assertLessEqual(res["p"], 1.0)


class TestPairedAnalysis(unittest.TestCase):
    def test_end_to_end_delta_and_ci(self):
        true_delta = 10.0
        reps = [make_rep(100.0, 100.0 + true_delta, seed=i)
                for i in range(6)]
        for r in reps:
            r["transitions"] = 1
            r["dead_ms"] = 5.0
        out = stats.paired_analysis(reps, metric="mean_tok_s")
        self.assertEqual(out["paired"]["n_pairs"], 6)
        lo, hi = out["paired"]["ci95"]
        self.assertLessEqual(lo, true_delta)
        self.assertGreaterEqual(hi, true_delta)
        self.assertGreater(lo, 0.0)
        self.assertTrue(out["paired"]["claim_supported"])
        self.assertEqual(out["transitions_total"], 6)
        self.assertEqual(out["dead_ms_total"], 30.0)
        self.assertEqual(out["dead_ms_max"], 5.0)
        self.assertEqual(out["static"]["n"], 6 * 20)
        self.assertEqual(out["adaptive"]["n"], 6 * 20)

    def test_no_effect_claim_not_supported(self):
        reps = [make_rep(100.0, 100.0, seed=50 + i) for i in range(6)]
        out = stats.paired_analysis(reps, metric="mean_tok_s")
        lo, hi = out["paired"]["ci95"]
        self.assertLessEqual(lo, 0.0)
        self.assertGreaterEqual(hi, 0.0)
        self.assertFalse(out["paired"]["claim_supported"])

    def test_availability_metric(self):
        reps = []
        for i in range(4):
            static_samples = [{"ok": False, "latency_ms": None, "tok_s": None}
                              for _ in range(10)]
            reps.append({"static": {"samples": static_samples},
                         "adaptive": {"samples": make_samples(80.0, n=10,
                                                              seed=i)}})
        out = stats.paired_analysis(reps, metric="availability")
        self.assertEqual(out["paired"]["n_pairs"], 4)
        self.assertAlmostEqual(out["paired"]["mean_delta"], 1.0)

    def test_unknown_metric_rejected(self):
        with self.assertRaises(ValueError):
            stats.paired_analysis([], metric="bogus")


if __name__ == "__main__":
    unittest.main()
