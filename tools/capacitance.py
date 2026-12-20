"""Capacitance a flat bilayer of the model would have if the long-range sum used the local permittivity.

usage: python tools/capacitance.py [--dz 0.1] <run dir> [...] (traj.bin, last half of the frames)

The Ewald sum of the engine uses the permittivity of water everywhere. For a flat membrane the field
of a charge imbalance is normal to it, and the layers of different permittivity lie in series:
    1 / C = (1 / eps0) * integral dz (1 / eps(z) - 1 / eps_water)
eps(z): mean permittivity of the beads in the layer at z (beads of one layer lie side by side, their
permittivities add like capacitors in parallel; all beads have the same volume). The permittivities
are those of the liquids of the fragments, the ones the Born term of the engine uses.
Pool counts in layers of width dz (in r_c) before taking the reciprocal of the layer mean.
The trajectory samples solvent beads at water_stride and includes every lipid and ion.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import SOLVENT, open_traj, frame_box, circ_mean  # noqa: E402

EPS0 = 8.8541878128e-12


def permittivities(set_file, names, t_k):
    eps, on = {}, False
    with open(set_file, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("[Permittivity]"):
                on = True
            elif ln.startswith("[/"):
                on = False
            elif on and not ln.startswith("#") and len(ln.split()) >= 2:
                f = ln.split()
                eps[f[0]] = float(f[1])
    t = t_k - 273.15
    eps["H2O"] = 87.740 - 0.40008 * t + 9.398e-4 * t * t - 1.410e-6 * t ** 3
    parent = {"TriMeNP": "TriMeN", "TriMeNH2P": "TriMeN", "DMPN": "DMP", "H2Om": "H2O", "MeNH2P": "MeNH2", "HAcN": "HAc"}
    parent.update(dict.fromkeys(("NaW", "CaW", "ClW"), "H2O"))
    return np.array([eps[parent.get(n, n)] for n in names])


def layer_profile(tr, names, eps_t, stride, dz):
    ty = tr["types"]
    chain = ty == names.index("Et")
    nf = tr["nf"]
    if not nf or not chain.any() or not (ty == names.index("H2O")).any():
        raise ValueError("expected frames containing a bilayer with Et chains and water")
    if stride < 1 or not np.isfinite(stride) or not 0 < dz <= 6:
        raise ValueError("invalid water_stride or layer width")
    weights = np.where(tr["tags"] == SOLVENT, float(stride), 1.0)
    weighted_eps = weights * eps_t[ty]
    half = int(round(6.0 / dz))
    edges = np.arange(-half, half + 1) * dz
    count = np.zeros(2 * half)
    eps_sum = np.zeros_like(count)
    for f in range(nf // 2, nf):
        P = np.asarray(tr["frames"][f]["pos"], dtype=np.float64)
        box = frame_box(tr, f)
        z = (P[:, 2] - circ_mean(P[chain, 2], box[2]) + 0.5 * box[2]) % box[2] - 0.5 * box[2]
        count += np.histogram(z, edges, weights=weights)[0]
        eps_sum += np.histogram(z, edges, weights=weighted_eps)[0]
    if np.any(count == 0):
        raise ValueError("empty layer in the pooled profile; check box height, water sampling and --dz")
    return eps_sum / count


def capacitance(profile, eps_water, dz, rc):
    """Specific capacitance in F/m², for one profile or a batch of profiles."""
    excess = np.sum(1.0 / profile - 1.0 / eps_water, axis=-1) * dz * rc * 1e-10
    if not np.all(np.isfinite(excess)) or np.any(excess <= 0):
        raise ValueError("no positive excess inverse capacitance")
    return EPS0 / excess


def analyse(run, set_file="data/AA_C08_v68.8.txt", dz=0.1):
    with open(os.path.join(run, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    rc, names = meta["rc_angstrom"], meta["types"]
    eps_t = permittivities(set_file, names, meta.get("temperature_k", 310.0))
    tr = open_traj(os.path.join(run, "traj.bin"))
    profile = layer_profile(tr, names, eps_t, meta["water_stride"], dz)
    n = tr["nf"] - tr["nf"] // 2
    c = capacitance(profile, eps_t[names.index("H2O")], dz, rc)
    excess = EPS0 / c
    print("%s: %d frames, eps in the middle %.2f, 1/C = %.2f A / eps0 -> C = %.2f uF/cm^2 (a slab of eps = 2 would be %.1f A thick)" % (
        run, n, profile[len(profile) // 2], excess * 1e10, c * 100.0, 2.0 * excess * 1e10))
    return c


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", type=float, default=0.1, help="layer width in r_c")
    parser.add_argument("--set", default="data/AA_C08_v68.8.txt", help="particle set")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    for r in args.runs:
        analyse(r, args.set, args.dz)
