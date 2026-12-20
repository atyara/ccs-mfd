"""Flatness of the membrane after vesicle fusion (6.1.5), with or without barostat.

usage: python tools/dent_analysis.py <run dir> [<run dir> ...]

Per frame (written to <run>/dent.csv):
  lx, lz       box lengths [r_c]
  depth        how far the lipids reach below the membrane plane: 1st percentile of the
               height of all lipid tail beads (membrane + vesicle) relative to the plane
               (circular mean of the membrane tails) [r_c, positive = below]
  rough        r.m.s. height of the local mid-plane of all lipids on a 6 r_c grid [r_c]
  flat         fraction of all lipids whose tail centre lies within 3 r_c of the plane
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap, circ_mean, cells  # noqa: E402

TAIL = (1, 2)


def analyse(run):
    tr = open_traj(os.path.join(run, "traj.bin"))
    types, tags, mols, fr = tr["types"], tr["tags"], tr["mols"], tr["frames"]
    lip = np.isin(tags, (1, 2, 4, 5))
    tail = lip & np.isin(types, TAIL)
    mem_tail = np.nonzero(np.isin(tags, (1, 2)) & np.isin(types, TAIL))[0]
    tail_idx = np.nonzero(tail)[0]
    um, inv = np.unique(mols[tail_idx], return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    rows = []
    for f in range(tr["nf"]):
        p = np.asarray(fr[f]["pos"], dtype=np.float64)
        lb = frame_box(tr, f)
        zc = circ_mean(p[mem_tail, 2], lb[2])
        h = wrap(p[tail_idx, 2] - zc, lb[2])
        depth = -np.percentile(h, 1)
        # tail centre per lipid (relative heights are small within a lipid: plain mean of h)
        hl = np.bincount(inv, h) / cnt
        flat = float((np.abs(hl) < 3.0).mean())
        nx = ny = max(1, int(lb[0] // 6))
        ix, iy = cells(p[tail_idx], lb, nx, ny)
        k = ix * ny + iy
        s = np.bincount(k, h, nx * ny)
        c = np.bincount(k, minlength=nx * ny)
        m = c > 0
        loc = s[m] / c[m]
        rough = float(np.sqrt(np.mean((loc - loc.mean()) ** 2)))
        rows.append((int(fr[f]["step"]), lb[0], lb[2], depth, rough, flat))
    return np.array(rows)


def main():
    import json
    for run in sys.argv[1:]:
        meta = json.load(open(os.path.join(run, "meta.json")))
        a = analyse(run)
        t = a[:, 0] * meta["step_ns"] * 1e-3
        out = np.column_stack([a[:, 0], t, a[:, 1:]])
        np.savetxt(os.path.join(run, "dent.csv"), out, delimiter=",", header="step,time_us,lx,lz,depth,rough,flat", comments="", fmt="%.6g")
        rc = meta["rc_angstrom"] / 10
        print(run)
        for r, tt in zip(a[::25], t[::25]):
            print(f"  t {tt:5.2f} us  box {r[1] * rc:5.1f} x {r[2] * rc:5.1f} nm  depth {r[3] * rc:5.1f} nm  rough {r[4] * rc:4.1f} nm  flat {r[5]:.2f}")
        print(f"  end: box {a[-1, 1] * rc:.1f} x {a[-1, 2] * rc:.1f} nm, depth {a[-1, 3] * rc:.1f} nm, rough {a[-1, 4] * rc:.1f} nm, flat {a[-1, 5]:.2f}")


if __name__ == "__main__":
    main()
