"""Synthetic checks of solvent sampling and chain geometry. No trajectories required."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capacitance import capacitance, layer_profile
from chain_stats import chain_pairs
from export_f import json_values
from repeat_membranes import sample_water


def slab(stride):
    # Two equal layers either side of z=0. One full-sampled ion and
    # one chain bead per side, plus 25 water beads or their representative.
    types = [1, 2] + [0] * (25 // stride)
    tags = [1, 10] + [0] * (25 // stride)
    pos = np.zeros((2 * len(types), 3))
    pos[:, 2] = np.repeat([15.0, 1.0], len(types))
    return dict(types=np.array(types * 2), tags=np.array(tags * 2),
                nf=1, frames=[dict(pos=pos)], lbox=np.array([16., 16., 16.]))


class LayerTests(unittest.TestCase):
    names = ["H2O", "Et", "NaW"]
    eps = np.array([74., 2., 74.])

    def test_stride_restores_full_profile_across_periodic_boundary(self):
        complete = layer_profile(slab(1), self.names, self.eps, 1, 6)
        sampled = layer_profile(slab(25), self.names, self.eps, 25, 6)
        np.testing.assert_allclose(complete, [(26 * 74 + 2) / 27] * 2)
        np.testing.assert_allclose(sampled, complete)

    def test_empty_layer_is_not_assigned_zero_permittivity(self):
        with self.assertRaisesRegex(ValueError, "empty layer"):
            layer_profile(slab(1), self.names, self.eps, 1, 1)

    def test_matched_water_offsets_keep_every_ion_and_chain_bead(self):
        complete = slab(1)
        complete["ids"] = np.arange(len(complete["types"]))
        full, weighted, unweighted = sample_water(complete, self.names, self.eps, 25, 6, 6)
        self.assertEqual(len(weighted), 25)
        np.testing.assert_allclose(weighted, full)
        self.assertLess(unweighted, full)
        self.assertAlmostEqual(full, capacitance(layer_profile(complete, self.names, self.eps, 1, 6), 74, 6, 6) * 100)

    def test_non_insulating_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no positive excess"):
            capacitance(np.array([74.0, 74.0]), 74, 0.1, 6)

    def test_zero_stride_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "water_stride"):
            layer_profile(slab(1), self.names, self.eps, 0, 6)


class ChainTests(unittest.TestCase):
    def test_all_pairs_without_crossing_chain_boundaries(self):
        chains = [np.arange(6), np.arange(6, 10)]
        for sep in (1, 2, 3):
            with self.subTest(separation=sep):
                expected = [(i, i + sep) for start, end in [(0, 6), (6, 10)] for i in range(start, end - sep)]
                np.testing.assert_array_equal(chain_pairs(chains, sep), expected)


class ExportTests(unittest.TestCase):
    def test_missing_legacy_measurements_are_null(self):
        data = {"times": [0.0, float("nan"), 1.25, float("inf"), np.float32("nan")]}
        self.assertEqual(json_values(data), {"times": [0.0, None, 1.25, None, None]})


if __name__ == "__main__":
    unittest.main()
