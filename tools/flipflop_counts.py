"""Flip-flop counts under different counting rules, from a membrane traj.bin.

usage: python tools/flipflop_counts.py <run dir>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from export_viz import read_traj  # noqa: E402
from fusion_analysis import circ_mean, local_midplane, wrap  # noqa: E402


def counts(run):
    tr = read_traj(os.path.join(run, "traj.bin"))
    lbox = tr["lbox"].astype(np.float64)
    types, tags = tr["types"], tr["tags"]
    tail = np.isin(types, (1, 2)) & (tags > 0)
    heads = {"TriMeNH2P": np.nonzero((types == 4) & np.isin(tags, (1, 2)))[0],
             "DMPN": np.nonzero((types == 3) & np.isin(tags, (1, 2)))[0]}
    sign0 = np.where(tags[heads["TriMeNH2P"]] == 2, 1.0, -1.0)  # upper leaflet: +1
    out = []
    ever = np.zeros(len(sign0), bool)
    state = sign0.copy()
    trans = 0
    for f in range(len(tr["steps"])):
        p = tr["pos"][f].astype(np.float64)
        zc = circ_mean(p[tail, 2], lbox[2])
        zg, nx, ny = local_midplane(p[tail], lbox, z_ref=zc)
        row = {}
        for name, idx in heads.items():
            hp = p[idx]
            hx = np.minimum((hp[:, 0] / lbox[0] * nx).astype(int), nx - 1)
            hy = np.minimum((hp[:, 1] / lbox[1] * ny).astype(int), ny - 1)
            dz = wrap(hp[:, 2] - zg[hx, hy], lbox[2]) * sign0  # > 0: own side
            row[name + "_other"] = int((dz < 0).sum())
            row[name + "_core"] = int((np.abs(dz) < 1.0).sum())
            row[name + "_other_0.75"] = int((dz < -0.75).sum())
            if name == "TriMeNH2P":
                s = wrap(hp[:, 2] - zg[hx, hy], lbox[2])
                new = np.where(s > 0.75, 1.0, np.where(s < -0.75, -1.0, state))
                trans += int((new != state).sum())
                state = new
                ever |= state != sign0
        row["ever_crossed"] = int(ever.sum())
        row["transitions"] = trans
        out.append((int(tr["steps"][f]), row))
    return out


def main():
    out = counts(sys.argv[1])
    keys = list(out[0][1].keys())
    print("step    " + " ".join(f"{k:>18}" for k in keys))
    for s, r in out[:: max(1, len(out) // 12)] + [out[-1]]:
        print(f"{s:6d}  " + " ".join(f"{r[k]:18d}" for k in keys))
    last = np.array([[r[k] for k in keys] for _, r in out[len(out) // 2:]])
    print("mean over 2nd half: " + ", ".join(f"{k} {v:.1f}" for k, v in zip(keys, last.mean(0))))


if __name__ == "__main__":
    main()
