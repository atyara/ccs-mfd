"""Micelle/vesicle + membrane fusion analysis on a traj.bin (MFDTRJ02).

usage: python tools/fusion_analysis.py <run dir> [--every k]

Per frame (written to <run>/fusion.csv):
  contact      micelle tail beads within 1 r_c of a membrane tail bead (hydrophobic contact)
  in_micelle   micelle lipids not (yet) in the membrane
  proximal     micelle lipids in the leaflet facing the micelle (lower leaflet): tails inside
               the membrane core (tail centre within 2.5 r_c of the local mid-plane)
  distal       micelle lipids whose head reached the opposite (upper) side of the mid-plane
  com_dz       height of the micelle lipids' centre of mass above the membrane mid-plane [r_c]
  spread       rms lateral distance of micelle lipid heads from their centre [r_c]
  bulge        largest local mid-plane displacement of the membrane [r_c]
"""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from export_viz import read_traj  # noqa: E402

TAIL = (1, 2)       # Et, MeAc
HEAD = 4            # TriMeNH2P (START fragment)
MICELLE = (4, 5, 7)  # vesicle outer/inner, micelle
MEMBRANE = (1, 2)   # lower/upper leaflet


def circ_mean(z, l):
    a = z / l * 2 * np.pi
    return (np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi) * l) % l


def wrap(d, l):
    return d - l * np.round(d / l)


def local_midplane(p_tail, lbox, cell=6.0, z_ref=None):
    """Mid-plane height on an xy grid from membrane tail beads (circular mean per cell)."""
    nx = max(1, int(lbox[0] // cell))
    ny = max(1, int(lbox[1] // cell))
    ix = np.minimum((p_tail[:, 0] / lbox[0] * nx).astype(int), nx - 1)
    iy = np.minimum((p_tail[:, 1] / lbox[1] * ny).astype(int), ny - 1)
    a = p_tail[:, 2] / lbox[2] * 2 * np.pi
    k = ix * ny + iy
    s = np.bincount(k, np.sin(a), nx * ny)
    c = np.bincount(k, np.cos(a), nx * ny)
    n = np.bincount(k, None, nx * ny)
    zg = (np.arctan2(s, c) / (2 * np.pi) * lbox[2]) % lbox[2]
    zg[n == 0] = z_ref if z_ref is not None else circ_mean(p_tail[:, 2], lbox[2])
    return zg.reshape(nx, ny), nx, ny


def analyse(run, every=1):
    tr = read_traj(os.path.join(run, "traj.bin"))
    lbox = tr["lbox"].astype(np.float64)
    types, tags, mols = tr["types"], tr["tags"], tr["mols"]
    mic = np.isin(tags, MICELLE)
    mem = np.isin(tags, MEMBRANE)
    tail = np.isin(types, TAIL)
    mic_tail, mem_tail = mic & tail, mem & tail
    mic_head_idx = np.nonzero(mic & (types == HEAD))[0]
    # molecule of every micelle lipid bead -> lipid index
    mic_mols = np.unique(mols[mic])
    lip_of = {m: i for i, m in enumerate(mic_mols)}
    mic_bead_lip = np.array([lip_of[m] for m in mols[mic]])
    nmic = len(mic_mols)
    mt_idx = np.nonzero(mic_tail)[0]
    mt_lip = np.array([lip_of[m] for m in mols[mt_idx]])
    mt_cnt = np.bincount(mt_lip, None, nmic)
    rows = []
    for f in range(0, len(tr["steps"]), every):
        p = tr["pos"][f].astype(np.float64)
        zc = circ_mean(p[mem_tail, 2], lbox[2])
        zg, nx, ny = local_midplane(p[mem_tail], lbox, z_ref=zc)
        # membrane head layer half-distance (proximal side) from membrane heads, global
        mh = p[mem & (types == HEAD)]
        gx = np.minimum((mh[:, 0] / lbox[0] * nx).astype(int), nx - 1)
        gy = np.minimum((mh[:, 1] / lbox[1] * ny).astype(int), ny - 1)
        dzh = wrap(mh[:, 2] - zg[gx, gy], lbox[2])
        head_layer = np.median(np.abs(dzh))
        # micelle heads relative to the local mid-plane
        hp = p[mic_head_idx]
        hx = np.minimum((hp[:, 0] / lbox[0] * nx).astype(int), nx - 1)
        hy = np.minimum((hp[:, 1] / lbox[1] * ny).astype(int), ny - 1)
        dz = wrap(hp[:, 2] - zg[hx, hy], lbox[2])
        side = np.sign(np.median(wrap(p[mic, 2] - zc, lbox[2])))  # micelle below (-1) or above (+1) at start
        if f == 0:
            side0 = side if side != 0 else -1.0
        s = dz * side0  # > 0: towards the micelle side
        tp = p[mt_idx]
        tx = np.minimum((tp[:, 0] / lbox[0] * nx).astype(int), nx - 1)
        ty = np.minimum((tp[:, 1] / lbox[1] * ny).astype(int), ny - 1)
        tz = np.bincount(mt_lip, wrap(tp[:, 2] - zg[tx, ty], lbox[2]), nmic) / mt_cnt * side0
        distal_m = s < -0.5
        prox_m = ~distal_m & (np.abs(tz) < 2.5)
        distal = int(distal_m.sum())
        proximal = int(prox_m.sum())
        in_micelle = nmic - distal - proximal
        # hydrophobic contact
        tree = cKDTree(np.mod(p[mem_tail], lbox), boxsize=lbox)
        dmin, _ = tree.query(np.mod(p[mic_tail], lbox), k=1, distance_upper_bound=1.0)
        contact = int(np.isfinite(dmin).sum())
        # centre of mass height and lateral spread of the micelle lipids
        com_dz = wrap(circ_mean(p[mic, 2], lbox[2]) - zc, lbox[2])
        cx, cy = circ_mean(hp[:, 0], lbox[0]), circ_mean(hp[:, 1], lbox[1])
        spread = float(np.sqrt(np.mean(wrap(hp[:, 0] - cx, lbox[0]) ** 2 + wrap(hp[:, 1] - cy, lbox[1]) ** 2)))
        bulge = float(np.max(np.abs(wrap(zg - zc, lbox[2]))))
        rows.append((int(tr["steps"][f]), contact, in_micelle, proximal, distal, com_dz, spread, bulge, head_layer))
    return np.array(rows, dtype=np.float64), nmic


def main():
    run = sys.argv[1]
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    rows, nmic = analyse(run, every)
    import json
    meta = json.load(open(os.path.join(run, "meta.json")))
    t = rows[:, 0] * meta["step_ns"] * 1e-3
    head = "step,time_us,contact,in_micelle,proximal,distal,com_dz,spread,bulge,head_layer"
    out = np.column_stack([rows[:, 0], t, rows[:, 1:]])
    np.savetxt(os.path.join(run, "fusion.csv"), out, delimiter=",", header=head, comments="", fmt="%.5g")
    print(f"{nmic} micelle lipids")
    for r, tt in zip(rows, t):
        print(f"{int(r[0]):>7} {tt:6.3f} us  contact {int(r[1]):>5}  micelle {int(r[2]):>4}  proximal {int(r[3]):>4}  distal {int(r[4]):>4}"
              f"  com_dz {r[5]:6.2f}  spread {r[6]:5.2f}  bulge {r[7]:5.2f}  heads {r[8]:4.2f}")


if __name__ == "__main__":
    main()
