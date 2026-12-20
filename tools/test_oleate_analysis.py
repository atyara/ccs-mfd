"""Regression checks for the event definition and run windows."""
import unittest
import numpy as np

from oleate_analysis import compare, first, grids, start_step, window
from run_oleate import EVERY, HORIZON, SEEDS


class TestOleate(unittest.TestCase):
    def test_strict_threshold_including_last_frame(self):
        h = [0.01] + [0.02] * 10
        self.assertIsNone(first(h[:-1]))
        self.assertEqual(first(h), 2 * EVERY)
        self.assertEqual(first(h, level=0.02, hold=1), None)

    def test_interruption_and_reclosure(self):
        h = [0.04] * 9 + [0, 0.001] + [0.1] * 10 + [0]
        self.assertEqual(start_step(h), 11 * EVERY)
        result = window(h, h)
        self.assertEqual(result["first_above_1pct"], EVERY)
        self.assertEqual(result["sustained_1pct"], 12 * EVERY)
        self.assertEqual(result["sustained_5pct"], 12 * EVERY)
        self.assertIsNone(result["sustained_10pct"])
        self.assertEqual(result["min_H_since_event"], 0)

    def test_follow_up_must_not_leak_into_early_endpoint(self):
        h = [0] * (HORIZON // EVERY - 9) + [0.15] * 11
        self.assertIsNone(first(h[:HORIZON // EVERY]))
        self.assertEqual(first(h), HORIZON - 8 * EVERY)

    def test_project_and_wrap(self):
        f = dict(box=np.array([4, 4, 6], dtype=np.float32),
                 pos=np.array([[0, 0, 1], [1.5, 0, 4], [3.9, 0, 5], [2, 2, 5]], dtype=np.float32))
        tr = dict(frames=[None, f])
        self.assertEqual(list(grids(tr, [True, True, True, False])), [[0.5, 0.5]])
        self.assertEqual(list(grids(tr, [True, False, True, False])), [[0.5, 0.75]])

    def test_pair_only_new_seeds(self):
        rows = [dict(arm="archive", seed=1)]
        for arm in ("fixed", "tension"):
            for seed in SEEDS:
                event = EVERY if seed == 5 or (seed == 4 and arm == "tension") else None
                rows.append(dict(arm=arm, seed=seed, windows={str(HORIZON): dict(sustained_1pct=event)}))
        result = compare(rows)
        self.assertEqual(result["both"], [5])
        self.assertEqual(result["tension_only"], [4])
        self.assertEqual(result["two_sided_sign_p"], 1)


if __name__ == "__main__":
    unittest.main()
