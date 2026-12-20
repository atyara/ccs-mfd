"""Cation-anion pair distribution g(r) of the ion runs (second half of the frames).

usage: python tools/ions_gr.py <out json> <run dir> [<run dir> ...]
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

RMAX, NB = 3.0, 60


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    ion = np.nonzero(tr["tags"] == 10)[0]
    cat, an = ion[tn[ion] == "MeNH2P"], ion[tn[ion] == "HAcN"]
    edges = np.linspace(0, RMAX, NB + 1)
    h = np.zeros(NB)
    nf = len(tr["frames"])
    used = 0
    for f in range(nf // 2, nf):
        box = frame_box(tr, f)
        p = np.mod(np.asarray(tr["frames"][f]["pos"], dtype=np.float64), box)
        p[p >= box] = 0.0
        ta = cKDTree(p[an], boxsize=box)
        d, _ = ta.query(p[cat], k=min(64, len(an)), distance_upper_bound=RMAX)
        d = d[np.isfinite(d)]
        h += np.histogram(d, edges)[0]
        rho = len(an) / np.prod(box)
        used += 1
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = h / (used * len(cat) * rho * shell)
    return dict(run=os.path.basename(run), rc=meta["rc_angstrom"], r=[round(float(x), 3) for x in 0.5 * (edges[1:] + edges[:-1])], g=[round(float(x), 3) for x in g])


if __name__ == "__main__":
    out = [analyse(r) for r in sys.argv[2:]]
    json.dump(out, open(sys.argv[1], "w"))
    for o in out:
        print(o["run"], "g(r) at", o["r"][:8], "=", o["g"][:8])
