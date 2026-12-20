"""State of the Zn(Ri)2 layer of wall runs: where the ZnAc heads are and whether the wall is
covered (lateral occupancy of all layer beads on a grid of about 2 nm).

usage: python tools/zn_layer.py <run dir> [<run dir> ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402


def analyse(run, frames=(0.5, 1.0)):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    rc = meta["rc_angstrom"] / 10
    layer = np.isin(tr["tags"], [1, 2])
    head = layer & (tn == "ZnAc")
    nf = len(tr["frames"])
    out = []
    for fr in frames:
        f = min(nf - 1, int(round(fr * (nf - 1))))
        p = np.asarray(tr["frames"][f]["pos"], dtype=float)
        box = frame_box(tr, f)
        nb = max(4, int(round(box[0] * rc / 2.0)))
        g = np.histogram2d(np.mod(p[layer, 0], box[0]), np.mod(p[layer, 1], box[1]), bins=nb, range=[[0, box[0]], [0, box[1]]])[0]
        z = p[head, 2] * rc
        zl = p[layer, 2] * rc
        # film thickness if spread evenly: volume of the layer beads / area
        even = layer.sum() / 3.0 / (box[0] * box[1]) * rc
        out.append(dict(frame=f, cells=nb * nb, empty=int((g < 0.15 * g.mean()).sum()), thin=int((g < 0.5 * g.mean()).sum()), cv=float(g.std() / g.mean()),
                        head_pct=[float(np.percentile(z, q)) for q in (5, 25, 50, 75, 95)], top=float(np.percentile(zl, 95)), even=float(even)))
    return dict(run=os.path.basename(run), n=int(head.sum()), states=out)


if __name__ == "__main__":
    for run in sys.argv[1:]:
        r = analyse(run)
        for s in r["states"]:
            print("%-16s %d Zn(Ri)2, frame %3d: %d of %d cells empty, %d thin, CV %.2f; heads at %s nm; layer top (95 %%) %.1f nm, even film %.1f nm" % (
                r["run"], r["n"], s["frame"], s["empty"], s["cells"], s["thin"], s["cv"], " ".join("%.1f" % x for x in s["head_pct"]), s["top"], s["even"]))
        json.dump(r, open(os.path.join(run, "layer.json"), "w"))
