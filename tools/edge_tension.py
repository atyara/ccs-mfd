"""Edge (line) tension of a bilayer from a run with too few lipids for the fixed box (runs/run_p4.sh).

usage: python tools/edge_tension.py <run dir> [<run dir> ...]      (writes <run>/edge.json)

The bilayer lies in the xy plane and has torn. In equilibrium the lateral tension of the box,
gamma = L_z (p_zz - p_lat), is the pull of the edge alone:
  ribbon (the membrane spans the box in one direction only): the membrane is free to change its
      width, so it carries no tension; a cut across the ribbon meets two edges, 2 lambda / L, and
      the mean over both lateral directions is gamma = lambda / L           ->  lambda = gamma L
  hole (the membrane spans the box in both directions): the membrane tension balances the edge
      of a round hole of radius r, gamma = lambda / r                        ->  lambda = gamma r
      with r from the area of the hole.
Shape per stored frame from the xy columns (GRID r_c) that hold tail beads; both from the second
half of the run. The error is that of the mean tension over BLOCKS blocks.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

TAILS = ("Et", "Pr", "Bu", "CisButene", "Me")
GRID = 1.5
BLOCKS = 5
KB = 1.380649e-23


def shape(P, box):
    """Occupied share of the xy columns, and in how many lateral directions the membrane spans the box."""
    n = max(4, int(box[0] / GRID))
    ij = np.floor(np.mod(P[:, :2], box[:2]) / box[:2] * n).astype(int) % n
    occ = np.zeros((n, n), bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_closing(np.pad(occ, 2, mode="wrap"), iterations=1)[2:-2, 2:-2]     # single empty columns inside the membrane
    free_x = (~occ).all(axis=1).any()       # a strip of water at one x for all y: the membrane does not span x
    free_y = (~occ).all(axis=0).any()
    return occ.mean(), 2 - int(free_x) - int(free_y), occ


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    rc = meta["rc_angstrom"]
    t_k = meta.get("temperature_k", 310.0)
    rows = list(csv.DictReader(open(os.path.join(run, "observables.csv"))))
    rows = rows[len(rows) // 2:]
    g = np.array([float(r["lz"]) * (float(r["p_zz"]) - float(r["p_lat"])) for r in rows])
    unit = KB * t_k / (rc * 1e-10) ** 2 * 1e3                    # kT / r_c^2 in mN/m
    blocks = np.array([b.mean() for b in np.array_split(g, BLOCKS)]) * unit
    gamma, sem = float(blocks.mean()), float(blocks.std(ddof=1) / np.sqrt(BLOCKS))
    tr = open_traj(os.path.join(run, "traj.bin"))
    names = meta["types"]
    tail = np.isin(tr["types"], [names.index(t) for t in TAILS if t in names])
    occs, ranks = [], []
    for f in range(tr["nf"] // 2, tr["nf"]):
        box = frame_box(tr, f)
        o, k, _ = shape(np.asarray(tr["frames"][f]["pos"][tail], dtype=np.float64), box)
        occs.append(o)
        ranks.append(k)
    l_nm = float(frame_box(tr, tr["nf"] - 1)[0]) * rc / 10
    occ = float(np.mean(occs))
    rank = int(np.round(np.median(ranks)))
    same = float(np.mean(np.array(ranks) == rank))
    out = dict(run=run, gamma_mN_m=gamma, gamma_sem=sem, box_nm=l_nm, membrane_share=occ, rank=rank, rank_share=same,
               steps=int(float(rows[-1]["step"])))
    if rank == 1:
        out.update(shape="ribbon", width_nm=occ * l_nm, lambda_pN=gamma * l_nm, lambda_sem=sem * l_nm)
    elif rank == 2:
        r = float(np.sqrt((1 - occ) / np.pi)) * l_nm
        out.update(shape="hole", radius_nm=r, lambda_pN=gamma * r, lambda_sem=sem * r)
    else:
        out.update(shape="patch", lambda_pN=None, lambda_sem=None)
    json.dump(out, open(os.path.join(run, "edge.json"), "w"), indent=1)
    return out


def main():
    for run in sys.argv[1:]:
        if not os.path.exists(os.path.join(run, "observables.csv")):
            print(f"{run}: no observables.csv")
            continue
        o = analyse(run)
        geo = "width %.1f nm" % o["width_nm"] if o["shape"] == "ribbon" else "radius %.1f nm" % o["radius_nm"] if o["shape"] == "hole" else ""
        lam = "-" if o["lambda_pN"] is None else "%.1f +- %.1f pN" % (o["lambda_pN"], o["lambda_sem"])
        print(f"{run}: {o['shape']} ({o['rank_share']:.0%} of the frames; membrane on {o['membrane_share']:.2f} of the box, {geo}), "
              f"tension {o['gamma_mN_m']:.2f} +- {o['gamma_sem']:.2f} mN/m, box {o['box_nm']:.1f} nm, edge tension {lam}")


if __name__ == "__main__":
    main()
