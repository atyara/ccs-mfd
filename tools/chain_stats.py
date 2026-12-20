"""Distances between beads of the alkyl chains of the lipids in a run, against the real chain
(rotational isomeric states, tools/ris_stiffness.py): bonded beads (r12), next but one (r13),
third neighbours (r14); and the order of the chains along the bilayer normal z.

usage: python tools/chain_stats.py <run dir> [...]      (reads traj.bin, last half of the frames)
Order: S = <(3 cos^2 beta - 1) / 2> of the vector between next-but-one beads against z.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

RIS = {"r12": (2.431, 0.140), "r13": (4.570, 0.349), "r14": (6.527, 0.582)}     # Et beads, 310 K, E_gauche 500 cal/mol


def chain_pairs(chains, separation):
    """All pairs at this separation, including the ends of each chain exactly once."""
    return np.concatenate([np.column_stack((c[:-separation], c[separation:])) for c in chains])


def analyse(run):
    with open(os.path.join(run, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    rc, names = meta["rc_angstrom"], meta["types"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    ty, mol = tr["types"], tr["mols"]
    et = names.index("Et")
    ids = np.flatnonzero(ty == et)
    # runs of consecutive ids of Et beads in one molecule are the chains (builder order)
    brk = np.flatnonzero((np.diff(ids) != 1) | (np.diff(mol[ids]) != 0)) + 1
    chains = [c for c in np.split(ids, brk) if len(c) >= 4]
    if not chains or not tr["nf"]:
        raise ValueError(f"{run}: expected frames with chains of at least four consecutive Et beads")
    pairs = {f"r1{sep + 1}": chain_pairs(chains, sep) for sep in (1, 2, 3)}
    out = {k: [] for k in ("r12", "r13", "r14", "S")}
    nf = tr["nf"]
    for f in range(nf // 2, nf, max(1, nf // 40)):
        P = np.asarray(tr["frames"][f]["pos"], dtype=np.float64)
        box = frame_box(tr, f)
        for k, indices in pairs.items():
            v = P[indices[:, 1]] - P[indices[:, 0]]
            v -= box * np.round(v / box)
            out[k].append(np.sqrt((v ** 2).sum(1)) * rc)
            if k == "r13":
                c2 = (v[:, 2] ** 2) / (v ** 2).sum(1)
                out["S"].append(1.5 * c2 - 0.5)
    res = {k: (float(np.mean(np.concatenate(v))), float(np.std(np.concatenate(v)))) for k, v in out.items()}
    print("%s: %d chains" % (run, len(chains)))
    for k in ("r12", "r13", "r14"):
        print("   %s  %.2f +- %.2f A     real chain %.2f +- %.2f A" % (k, res[k][0], res[k][1], RIS[k][0], RIS[k][1]))
    print("   order S of the chain segments %.3f" % res["S"][0])
    return res


if __name__ == "__main__":
    for r in sys.argv[1:]:
        analyse(r)
