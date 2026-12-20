"""Small independent checks on the composition comparison, without GPU files."""
import copy
from pathlib import Path
import unittest

import numpy as np

from check_evidence import onset
from composition_analysis import RATIOS, SEEDS, empty_distance, summarize
from oleate_analysis import first
from run_composition import arguments, folder


class CompositionTests(unittest.TestCase):
    def test_comparison_never_overwrites_parent(self):
        names = {folder(r,s) for r in RATIOS for s in SEEDS}
        self.assertEqual(len(names), 32)
        for r in RATIOS:
            for seed in SEEDS:
                args = arguments(r, seed)
                self.assertEqual(args[args.index("--steps")+1], "500000" if r == 4 else "150000")
                self.assertEqual(args[args.index("--mix")+1], f"DMPC=1,OLN={r}")
                self.assertEqual(Path(args[-1]), folder(r,seed))

    def test_detection_and_censoring(self):
        h = [0.01] + [0.1]*9
        self.assertIsNone(onset(h))
        self.assertEqual(onset(h+[0.1]), 2000)
        rng = np.random.default_rng(42)
        for _ in range(50):
            h = rng.choice([.0,.01,.03,.10,.11], size=150)
            for level in (.01,.05,.10):
                self.assertEqual(first(h, level), onset(h, level))

    def test_periodic_distance_to_empty_cell(self):
        # 3x3 lattice, only the upper right cell centred at (5,5) is empty.
        frame = dict(box=np.array([6.,6.,6.]),
                     pos=np.array([[i,j,3.] for i in [1,3,5] for j in [1,3,5] if i+j != 10]))
        d = empty_distance(frame, np.ones(8, dtype=bool), np.zeros(2))
        self.assertAlmostEqual(d, np.sqrt(2))

    def test_disjoint_series_and_incomplete_followup(self):
        cases = []
        for ratio in RATIOS:
            for seed in SEEDS:
                t = 5000 if ratio == 6 else None
                cases.append(dict(ratio=ratio, seed=seed, sustained_1pct=t, shifted_1pct=t,
                                  sustained_5pct=t, sustained_10pct=t, last_H=.3 if t else 0.,
                                  largest_final_aggregate=2666, first_empty_with_new_path=False,
                                  episodes=[dict(heads=9,local_16k=True,next_frame={"path_within_2rc": False}),
                                            dict(heads=8,local_16k=False,next_frame={"path_within_2rc": True}),
                                            dict(heads=14,local_16k=None)]))
        rates, test = summarize(cases)
        self.assertEqual(rates["6"]["sustained_1pct"], 8)
        self.assertEqual(rates["3"]["sustained_1pct"], 0)
        self.assertGreater(rates["3"]["ci95"][1], .3)
        self.assertLess(rates["6"]["ci95"][0], .7)
        self.assertEqual(test["complete"], 48)
        self.assertEqual(test["high"], dict(n=24,local=24))
        self.assertEqual(test["low"], dict(n=24,local=0))
        self.assertEqual(test["path_lost"], dict(n=24,local=24))
        self.assertEqual(test["path_nearby"], dict(n=24,local=0))
        with self.assertRaises(ValueError):
            summarize(cases[:-1])
        duplicate = copy.deepcopy(cases)
        duplicate[0]["seed"] = duplicate[1]["seed"]
        with self.assertRaises(ValueError):
            summarize(duplicate)


if __name__ == "__main__":
    unittest.main()
