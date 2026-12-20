"""Temperature, energy and area of the runs: block means and drift (observables.csv).

usage: python runs/eps/drift.py <run dir> [...]
"""
import json
import os
import sys

import numpy as np


def cols(path):
    with open(path, encoding="utf-8") as fh:
        names = fh.readline().strip().split(",")
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return {n: d[:, i] for i, n in enumerate(names)}


for run in sys.argv[1:]:
    meta = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    o = cols(os.path.join(run, "observables.csv"))
    step = o["step"]
    n = len(step)
    rc = meta["rc_angstrom"]
    nl = meta.get("n_lipids", 0)
    line = lambda y: np.polyfit(step / 1e4, y, 1)[0]
    blocks = lambda y: " ".join("%.4f" % b.mean() for b in np.array_split(y, 5))
    print("%s: %d steps, %d samples, %s steps/s%s" % (run, int(step[-1]), n, "%.1f" % meta["steps_per_second"],
          ", %.2f iterations per step, mean residual %.1e, not converged %d" % (meta["eps_iterations_per_step"], meta["eps_mean_residual"], meta["eps_unconverged"]) if "eps" in meta else ""))
    print("   kT: mean %.4f, five blocks %s, drift %+.5f per 10000 steps" % (o["kT"].mean(), blocks(o["kT"]), line(o["kT"])))
    late = step > step[-1] * 0.2
    uc = o["u_cons"] / meta["n_beads"]
    print("   u_cons per bead: five blocks %s, drift after the first fifth %+.5f per 10000 steps" % (blocks(uc), np.polyfit(step[late] / 1e4, uc[late], 1)[0]))
    ub = o["u_bond"] / meta["n_beads"]
    print("   u_bond per bead: five blocks %s" % blocks(ub))
    if nl and o["lx"].std() > 0:
        apl = 2.0 * o["lx"] * o["ly"] / nl * rc * rc
        half = apl[step > step[-1] * 0.5]
        b = np.array([x.mean() for x in np.array_split(half, 5)])
        print("   area per lipid [A^2]: five blocks %s; second half %.2f +- %.2f" % (" ".join("%.2f" % x.mean() for x in np.array_split(apl, 5)), half.mean(), b.std(ddof=1) / np.sqrt(5)))
    for k in ("flipflop_other_leaflet", "flipflop_transitions"):
        if k in meta:
            print("   %s: %s" % (k, meta[k]))
