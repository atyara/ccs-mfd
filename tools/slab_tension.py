"""Interfacial tension and density of an alkane slab in water (membrane run of an alkane, no
barostat, --ptensor-every 10).

usage: python tools/slab_tension.py <run dir> [...]
  gamma = L_z (P_zz - P_lat) / 2 (two interfaces), mean over the last two thirds of
  observables.csv, in mN/m (energy unit k_B 298 K, length r_c of the run), with the standard error
  from five blocks;
  volume per carbon in the middle of the slab (|z| < 6 A) from traj.bin, A^3.
Measured: dodecane / water 52.8 mN/m at 20 C (about 51 at 37 C); liquid dodecane 384 A^3 per
molecule at 310 K, 32.0 A^3 per carbon (0.737 g/cm^3).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

CARBONS = {"Et": 2, "Pr": 3, "Bu": 4}
UNIT_J = 1.380649e-23 * 298.0


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
    rc, names = meta["rc_angstrom"], meta["types"]
    o = np.genfromtxt(os.path.join(run, "observables.csv"), delimiter=",", names=True)
    o = o[len(o) // 3:]
    g = 0.5 * o["lz"] * (o["p_zz"] - o["p_lat"])
    conv = UNIT_J / (rc * 1e-10) ** 2 * 1e3
    blocks = [b.mean() for b in np.array_split(g, 5)]
    tr = open_traj(os.path.join(run, "traj.bin"))
    ty = tr["types"].astype(int)
    w = np.zeros(len(ty))
    for nm, c in CARBONS.items():
        if nm in names:
            w[ty == names.index(nm)] = c
    sel = w > 0
    num, vol = 0.0, 0.0
    for f in range(tr["nf"] // 2, tr["nf"]):
        P = np.asarray(tr["frames"][f]["pos"], dtype=np.float64)
        box = frame_box(tr, f)
        ang = P[sel, 2] / box[2] * 2 * np.pi
        z0 = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) * box[2]
        z = P[sel, 2] - z0
        z = (z - box[2] * np.round(z / box[2])) * rc
        num += w[sel][np.abs(z) < 6.0].sum()
        vol += 12.0 * box[0] * box[1] * rc * rc
    res = {"gamma_mN_m": float(g.mean() * conv), "gamma_sem": float(np.std(blocks) / 2.0 * conv), "gamma_engine": float(g.mean()),
           "v_carbon": float(vol / num) if num else float("nan"), "kT": float(o["kT"].mean()), "pressure": float(o["pressure"].mean())}
    json.dump(res, open(os.path.join(run, "slab_tension.json"), "w", encoding="ascii"), indent=1)
    print("%-22s gamma %6.2f +- %.2f mN/m (%.3f engine units)   volume per carbon %5.1f A^3   kT %.3f  p %.2f" % (
        os.path.basename(os.path.normpath(run)), res["gamma_mN_m"], res["gamma_sem"], res["gamma_engine"], res["v_carbon"], res["kT"], res["pressure"]))
    return res


if __name__ == "__main__":
    for r in sys.argv[1:]:
        try:
            analyse(r)
        except Exception as e:
            print("%-22s failed: %s" % (r, e))
