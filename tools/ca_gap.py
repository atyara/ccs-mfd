"""Two PS bilayers with their counter-ions (mfd osmotic --ions 0): water and cations between them against time.

usage: python tools/ca_gap.py <run dir> [<run dir> ...]     (writes <run>/gap.json, prints a table)

Per frame: the two phosphate planes that face each other (mean height of the phosphate beads of the two inner
leaflets), their distance, the water beads and the cations between the two bilayer mid-planes, the cations within
r_c of a phosphate or carboxylate bead of both bilayers at once (bridges), and the chain beads of one bilayer
nearer to the mid-plane of the other (mixing).
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

WATERS_PER_BEAD = 68.8 / 30.0
CHAIN = ("Me", "Et", "Pr", "Bu", "CisButene")
ANION = ("DMPN", "HAcN")


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    rc_nm = meta["rc_angstrom"] / 10
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    cat_name = "CaW" if "CaW" in names else "NaW"
    lip = np.nonzero(np.isin(tn, CHAIN + ANION + ("MeAc", "GlyZ", "MeNH2P", "TriMeNP")))[0]
    chain = np.nonzero(np.isin(tn, CHAIN))[0]
    phos = np.nonzero(tn == "DMPN")[0]
    an = np.nonzero(np.isin(tn, ANION))[0]
    cat = np.nonzero(tn == cat_name)[0]
    wat = np.nonzero(tn == "H2O")[0]
    mol = tr["mols"]
    n_lip = len(phos) // 2
    rows = []
    which = None
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        box = np.asarray(frame_box(tr, f), float)
        pos = np.asarray(fr["pos"], float)
        z = pos[:, 2]
        if which is None:
            # the two bilayers: chain beads below / above the middle of the first frame's chain distribution
            zc = z[chain]
            cut = np.median(zc)
            lower = set(mol[chain][zc < cut])
            which = np.array([0 if m in lower else 1 for m in mol])
        mid = [np.mean(z[chain][which[chain] == k]) for k in (0, 1)]
        lo, hi = min(mid), max(mid)
        inner = lambda idx: idx[(z[idx] > lo) & (z[idx] < hi)]  # noqa: E731
        p_in = inner(phos)
        pl = [np.mean(z[p_in][which[p_in] == k]) for k in (0, 1)]
        n_w, c_in = len(inner(wat)), inner(cat)
        # cations that touch anionic beads of both bilayers
        tree = cKDTree(np.mod(pos[an], box), boxsize=box)
        bridge = 0
        for nb in tree.query_ball_point(np.mod(pos[c_in], box), 1.0):
            if len({which[an[j]] for j in nb}) == 2:
                bridge += 1
        zc = z[chain]
        own = np.abs(zc - np.array(mid)[which[chain]])
        other = np.abs(zc - np.array(mid)[1 - which[chain]])
        rows.append(dict(step=int(fr["step"]), plane_gap_nm=abs(pl[1] - pl[0]) * rc_nm, waters_per_lipid=n_w * WATERS_PER_BEAD / n_lip,
                         cations_between=len(c_in), bridges=bridge, mixed_chain_fraction=float(np.mean(other < own)),
                         area_A2=box[0] * box[1] * (10 * rc_nm) ** 2 / (n_lip / 2)))
    out = dict(run=run.replace("\\", "/"), cation=cat_name, lipids_per_bilayer=int(n_lip), cations=len(cat), rows=rows)
    json.dump(out, open(os.path.join(run, "gap.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    for run in sys.argv[1:]:
        o = analyse(run.rstrip("/"))
        r = o["rows"]
        print(f"{o['run']}: {o['cation']}, {o['lipids_per_bilayer']} lipids per bilayer, {len(r)} frames")
        print("   step     gap/nm  waters/lipid  cations between  bridging  mixed chains  area/A2")
        for x in r[:: max(1, len(r) // 10)] + [r[-1]]:
            print(f"   {x['step']:8d} {x['plane_gap_nm']:6.2f} {x['waters_per_lipid']:10.1f} {x['cations_between']:12d} {x['bridges']:10d} {x['mixed_chain_fraction']:10.3f} {x['area_A2']:9.1f}")
