"""Bridge analysis. Set MFD_BRIDGE_GPU_TEST=1 to also check the actual CUDA pulse."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bridge_analysis import outcome, contrast
from bridge_sites import SITES, counts, read, types_for
from run_bridges import EVERY, STEPS, options, EXE
from vesicle_analysis import open_traj, wrap


class BridgeTests(unittest.TestCase):
    def test_ephemeral_openings_and_window_boundary(self):
        h = np.zeros(STEPS // EVERY)
        self.assertFalse(outcome(h, None)["local"])
        location = dict(distance_rc=1.2, step=7000)
        h[7000 // EVERY:] = .02
        self.assertIsNone(outcome(h, location)["sustained"])
        h[7000 // EVERY - 1] = .02
        self.assertEqual(outcome(h, location)["sustained"], 7000)
        self.assertTrue(outcome(h, location)["local"])
        h[-1] = .01
        self.assertFalse(outcome(h, location)["local"])

    def test_far_opening_does_not_count_as_local(self):
        result = outcome(np.full(STEPS // EVERY, .1), dict(distance_rc=7, step=100))
        self.assertFalse(result["local"])
        self.assertEqual(result["sustained"], 1000)

    def test_exploratory_cylinders(self):
        ty = np.array(["HAcN", "DMPN", "NaW", "H2O", "H2O", "Pr", "MeAc"])
        d = np.array([[1.7, 0, -.5], [0, 0, 1.8], [0, .1, 2.], [1.49, 0, 0],
                      [1.6, 0, 0], [1.85, 0, -.2], [0, 2.1, 0]])
        self.assertEqual(counts(ty, d), dict(oleate=1, dmpc=1, sodium=0, water=1, tails=1))

    def test_cluster_signs(self):
        rows = [dict(site="test", parent_seed=1, noise=x, arm=a, local=a == "attract")
                for x in range(4) for a in ("free", "attract")]
        self.assertEqual(contrast(rows, "attract")["two_sided_cluster_sign_p"], 1.)
        self.assertEqual(contrast(rows, "attract")["gained"], 4)

    @unittest.skipUnless(os.environ.get("MFD_BRIDGE_GPU_TEST") == "1", "requires CUDA and source trajectories")
    def test_force_on_second_drift(self):
        """For a two-step pulse only force step 1 is active. The difference
        between the opposite pulses is dt^2 times the force difference."""
        site = next(r for r in read(SITES) if r["name"] == "t4_6")

        def frames(path):
            t = open_traj(path / "traj.bin")
            return t["frames"].copy(), types_for(path, t)

        def probe(arm):
            with TemporaryDirectory() as work:
                p = Path(work)
                args = options(site, 629987, arm, p)
                for key in ("--steps", "--frames"):
                    args[args.index(key) + 1] = "2"
                args[-1] = args[-1].rsplit(",", 1)[0] + ",2"
                subprocess.run([EXE, *args], stdout=subprocess.DEVNULL, check=True)
                self.assertIn("CUDA", read(p / "summary.json")["backend"])
                return frames(p)

        a, ty = probe("repel")
        b, _ = probe("attract")
        box = a[1]["box"].astype(float)
        d = wrap(a[1]["pos"] - box * site["site"], box)
        q = np.sum(d*d, axis=1) / 9
        target = (q < 1) & (ty == "HAcN")
        expected = np.zeros_like(d)
        expected[target] = .04**2 * (310 / 298) * (4 * 12 / 9) * (1 - q[target, None]) * d[target]
        self.assertGreater(np.max(abs(expected)), 0.001)
        np.testing.assert_allclose(wrap(a[2]["pos"] - b[2]["pos"], box), expected, atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
