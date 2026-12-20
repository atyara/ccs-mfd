"""Synthetic regression tests for the two-bilayer pressure analysis."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osmotic_analysis as analysis
import paper_curve as curve
import paper_osmotic as osmotic
import paper_range as controls


def sample_run():
    # Each row carries the counts since the previous frame, as in osmotic.csv.
    # After the first tenth, hydration changes from 10 to 12 and back.
    rows = [dict(step=str(s), gap=str(gap), f_in=str(i), f_out=str(o), x="0.2", rho="3")
            for s, gap, i, o in ((0, 10000, 0, 0), (10, 10000, 999, 999),
                                 (55, 12000, 2500, 500), (100, 10000, 500, 2500))]
    return dict(rows=rows, steps=100, unit_atm=10, waters_per_bead=2, lipids=2000, t_mixed=None)


class FluxTests(unittest.TestCase):
    def test_reconstructed_curve_passes_through_full_hydration(self):
        self.assertAlmostEqual(curve.measured(25.7), 0.0)

    def test_adjacent_windows_count_each_interval_once(self):
        run = sample_run()
        early = osmotic.flux([run], steps=(10, 55))
        late = osmotic.flux([run], steps=(55, 100))
        total = analysis.flux_fields(run["rows"], 10, 2, 2000)
        for key in ("n_in", "n_out"):
            self.assertEqual(early[key] + late[key], total[key])
            self.assertEqual(total[key], 3000)
        self.assertAlmostEqual(early["p"], 30 * math.log(5 / 0.8))
        self.assertAlmostEqual(late["p"], 30 * math.log(0.2 / 0.8))
        self.assertAlmostEqual(early["err"], 30 * math.sqrt(1 / 2500 + 1 / 500))
        self.assertAlmostEqual(total["p_atm"], -30 * math.log(0.8))
        self.assertAlmostEqual(total["pi_flux_atm"], total["p_atm"])

    def test_opposite_fluxes_share_the_same_midpoint_bin(self):
        run = sample_run()
        bins = curve.binned(run, skip=0.1)
        self.assertEqual(len(bins), 1)
        nw, pressure, error, events, pi = bins[0]
        self.assertEqual((nw, events), (11, 6000))
        self.assertAlmostEqual(pressure, pi)
        self.assertAlmostEqual(error, 30 * math.sqrt(2 / 3000))
        self.assertIsNone(controls.in_range([run], 10, 11))
        self.assertAlmostEqual(controls.in_range([run], 11, 12)["p"], pressure)

    def test_stop_before_mixing(self):
        run = dict(sample_run(), t_mixed=100)
        result = controls.in_range([run], 11, 12)
        self.assertEqual((result["n_in"], result["n_out"]), (2500, 500))
        self.assertIsNone(controls.water_at(run, 100))
        self.assertEqual(controls.water_at(run, 55, width=45), 12)

    def test_no_pressure_for_one_way_flux(self):
        run = sample_run()
        run["rows"][-1]["f_out"] = "0"
        result = osmotic.flux([run], steps=(55, 100))
        self.assertIsNone(result["p"])
        self.assertIsNone(result["err"])

    def test_pooling_weights_and_unique_run_count(self):
        points = [dict(run="a", n_w=16.5, p=20, err=2), dict(run="a", n_w=17.5, p=10, err=1),
                  dict(run="b", n_w=18, p=100, err=1)]
        result, = curve.pooled(points, [(16, 18)])
        self.assertEqual(result["runs"], 1)
        self.assertAlmostEqual(result["n_w"], 17.3)
        self.assertAlmostEqual(result["p"], 12)
        self.assertAlmostEqual(result["err"], math.sqrt(0.8))


if __name__ == "__main__":
    unittest.main()
