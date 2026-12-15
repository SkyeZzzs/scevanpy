"""Stage 3 unit tests: vegaMC segmentation, indexed heap invariants, and bootstrap p-values."""

from __future__ import annotations

import unittest

import numpy as np

from scevanpy.vegamc import run_vegamc


class TestVegaMC(unittest.TestCase):
    def test_synthetic_step_breakpoints_and_determinism(self) -> None:
        rng = np.random.default_rng(123)
        n_cells = 40
        # 2 chromosomes, 100 genes each, clear step at gene 50 on chr 1
        chrs = np.concatenate([np.ones(100, dtype=np.int32), np.full(100, 2, dtype=np.int32)])
        pos = np.concatenate([
            np.arange(1, 101, dtype=np.int64) * 50000,
            np.arange(1, 101, dtype=np.int64) * 50000,
        ])
        X = rng.normal(0.0, 0.05, size=(200, n_cells))
        X[0:50, :] += 0.6
        X[50:100, :] -= 0.6
        X[100:200, :] += 0.0

        res1 = run_vegamc(X, chrs, pos, beta=0.5, n_jobs=1, random_state=7)
        res4 = run_vegamc(X, chrs, pos, beta=0.5, n_jobs=4, random_state=7)

        # Thread-count invariance (exact bit-for-bit equality across 1 vs 4 threads)
        np.testing.assert_array_equal(res1.breaks_1based, res4.breaks_1based)
        np.testing.assert_array_equal(res1.segmentation["Start"].to_numpy(), res4.segmentation["Start"].to_numpy())
        np.testing.assert_array_equal(res1.segmentation["End"].to_numpy(), res4.segmentation["End"].to_numpy())
        np.testing.assert_array_equal(res1.segmentation["L.pv"].to_numpy(), res4.segmentation["L.pv"].to_numpy())
        np.testing.assert_array_equal(res1.segmentation["G.pv"].to_numpy(), res4.segmentation["G.pv"].to_numpy())

        # Must recover exact breakpoints 1, 51, 101, 200
        self.assertIn(1, res1.breaks_1based)
        self.assertIn(51, res1.breaks_1based)
        self.assertIn(101, res1.breaks_1based)
        self.assertIn(200, res1.breaks_1based)
        self.assertEqual(len(res1.segmentation), 3)
        # First segment strongly gained, second strongly lost
        self.assertLess(res1.segmentation["G.pv"].iloc[0], 0.01)
        self.assertLess(res1.segmentation["L.pv"].iloc[1], 0.01)


if __name__ == "__main__":
    unittest.main()
