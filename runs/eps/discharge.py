"""Course of a charge imbalance: net charge above the membrane, crossings, potential step in time.

usage: python runs/eps/discharge.py <run dir> [...]   (after tools/x_analysis.py imbalance <run dir>)
Potential step as in tools/eps_capacitance.py (water 1 to 3.5 r_c from each wall), means over the
first 800 steps and over the time before the first and after the last crossing.
"""
import json
import os
import sys

import numpy as np

for run in sys.argv[1:]:
    meta = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(run, "x.json"), encoding="utf-8"))
    kt = 1.380649e-23 * meta["temperature_k"] / 1.602176634e-19
    lz = meta["box_dpd"][2]
    with open(os.path.join(run, "potential.csv"), encoding="utf-8") as fh:
        fh.readline()
        z = np.array([float(v) for v in fh.readline().split(",")[3:]])
        a = np.array([[float(v) for v in ln.split(",")] for ln in fh if ln.strip()])
    step, phi = a[:, 0], a[:, 3:]
    dv = (phi[:, (z <= lz - 1) & (z >= lz - 3.5)].mean(1) - phi[:, (z >= 1) & (z <= 3.5)].mean(1)) * kt
    us = meta["step_ns"] * 1e-3
    q = [s["q_up"] for s in d["series"]]
    cr = d["crossings"]
    area = meta["box_dpd"][0] * meta["box_dpd"][1] * (meta["rc_angstrom"] * 0.1) ** 2
    print("%s: %.1f nm^2, %.2f us; net charge above %+d -> %+d; potential step of the first 800 steps %+.3f V" % (
        run, area, step[-1] * us, q[0], q[-1], dv[step <= 800].mean()))
    if cr:
        t0, t1 = cr[0]["t_us"], cr[-1]["t_us"]
        every = d["series"][1]["t_us"] - d["series"][0]["t_us"]
        before = dv[step * us < t0 - every]
        after = dv[step * us > t1]
        print("   %d crossings between %.2f and %.2f us (frames every %.3f us), %d events, largest hole fraction %.3f; potential step before %s, after %+.3f V; most ions in the core in one frame %d" % (
            len(cr), t0, t1, every, len(d["events"]), d["hole_max"], "%+.3f V" % before.mean() if len(before) else "-", after.mean() if len(after) else float("nan"),
            max(s["ions_core"] for s in d["series"])))
        for e in d["events"]:
            print("   event: %d ions, %.2f to %.2f us, near x, y = %.1f, %.1f r_c" % (e["n"], e["t0_us"], e["t1_us"], e["xy"][0], e["xy"][1]))
    else:
        print("   no crossing; potential step %+.3f V (mean of the run)" % dv.mean())
