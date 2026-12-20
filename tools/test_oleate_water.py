"""Synthetic tests of water connectivity in planar DMPC/oleate sheets."""
import unittest

import numpy as np

if __package__:
    from .oleate_water import water_series, water_sites
else:
    from oleate_water import water_series, water_sites


def sheet(path_z, steps=(1000,), centre=(8.0, 7.0, 8.0)):
    """Two flat chain layers and a narrow zigzag column of water between them."""
    box = np.array([16., 14., 16.])
    x, y, z = np.meshgrid(np.arange(-8, 8), np.arange(-7, 7), [-1., 1.])
    chains = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    water = np.column_stack((np.where(np.arange(len(path_z)) % 2, 0.1, -0.1),
                             np.zeros(len(path_z)), path_z))
    pos = (np.vstack((chains, water)) + centre) % box
    types = np.array(["Et"] * len(chains) + ["H2O"] * len(water))
    frames = [dict(step=step, pos=pos, box=box) for step in steps]
    return dict(frames=frames, ids=np.arange(len(pos)), version=3), types


class WaterSeriesTests(unittest.TestCase):
    def test_inclusive_step_window_and_periodic_crossing(self):
        steps = (0, 500, 1000, 1500, 2000, 2500)
        tr, types = sheet(np.linspace(-4., 4., 11), steps, centre=(0., 0., 0.3))
        self.assertEqual(water_series(tr, types, 2000), [1000, 1500, 2000])

    def test_both_sides_wet_but_disconnected(self):
        zs = np.linspace(-4., 4., 11)
        tr, types = sheet(zs[zs != 0])
        self.assertEqual(water_series(tr, types, 1000), [])

    def test_centroid_near_periodic_seam(self):
        tr, types = sheet(np.linspace(-4., 4., 11), centre=(0.04, 13.95, 8.))
        centres = water_sites(tr, types, 1000)[1000]
        self.assertEqual(centres.shape, (1, 2))
        distance = (centres[0] - [0.04 / 16., 13.95 / 14.] + 0.5) % 1 - 0.5
        self.assertLess(np.linalg.norm(distance), 0.01)

    def test_core_path_alone_is_insufficient(self):
        tr, types = sheet(np.linspace(-2., 2., 7))
        self.assertEqual(water_series(tr, types, 1000), [])

    def test_hydrated_ion_does_not_complete_a_water_path(self):
        tr, types = sheet(np.linspace(-4., 4., 11))
        types[-6] = "NaW"
        self.assertEqual(water_series(tr, types, 1000), [])

    def test_reject_subsampled_ids(self):
        tr, types = sheet(np.linspace(-4., 4., 11))
        tr["ids"][-1] += 3
        with self.assertRaisesRegex(ValueError, "water-stride"):
            water_series(tr, types, 1000)


if __name__ == "__main__":
    unittest.main()
