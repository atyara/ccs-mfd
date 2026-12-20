"""Regression checks with local profiles. Run with python -I tools/test_cosmo.py."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmo_aij as c
import orca_profiles
import orca_sigma

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROFILES = DATA / "cosmo_pyscf"


class CosmoTests(unittest.TestCase):
    def test_anchor_report_without_write_options(self):
        out = io.StringIO()
        with redirect_stdout(out):
            c.cmd_anchors([str(PROFILES)])
        self.assertIn("41.89 ->  43.02", out.getvalue())
        self.assertIn("Hefter", out.getvalue())

    def test_auxiliary_profiles_and_anchored_pairs(self):
        mols = c.load(PROFILES, {**c.FRAGMENTS, **c.EXTRA})
        nseg, _ = c.segments_per_bead(mols, 68.8)
        base = ["EO", "H2O", "CisButene", "EtOH", "Et"]
        for version in (7, 8, 9):
            _, _, _, temps, pairs = c.read_particle_set(DATA / f"AA_C{version:02d}_v68.8.txt")
            with patch.multiple(c, ANCHOR=version >= 8, ANCHOR_ALKANE=version >= 9):
                matrix, = c.base_matrix(mols, base, [310.0], nseg)
            for _, p, q, values in pairs:
                if p in base and q in base:
                    self.assertEqual(round(matrix[p, q], 4), values[temps.index(310.0)])
                    self.assertEqual(matrix[p, q], matrix[q, p])

    def test_orca_reference(self):
        path = DATA / "orca_test_nist" / "ethanol"
        meta, profile = orca_sigma.convert(str(path.with_suffix(".cpcm")))
        ref, expected = orca_sigma.read_sigma(path.with_suffix(".sigma"))
        np.testing.assert_allclose(profile, expected, atol=1e-10)
        self.assertEqual(meta["disp. flag"], ref["disp. flag"])
        self.assertAlmostEqual(meta["disp. e/kB [K]"], ref["disp. e/kB [K]"])

    @unittest.skipUnless(find_spec("rdkit"), "RDKit required for geometry")
    def test_ether_conformers(self):
        for name in ("DMOEg", "Diglymeg"):
            smiles, charge, _ = orca_profiles.MOLECULES[name]
            atoms = orca_profiles.geometry(smiles, charge, name)
            xyz = ROOT / "runs" / "pyscf" / f"{name}_tgt_start.xyz"
            expected = np.loadtxt(xyz, skiprows=2, usecols=(1, 2, 3))
            np.testing.assert_allclose([a[2:] for a in atoms], expected)


if __name__ == "__main__":
    unittest.main()
