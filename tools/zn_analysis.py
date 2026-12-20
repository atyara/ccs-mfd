"""Thesis 7.3.1 / 7.3.2: amino acids and His_n peptides on a zinc ricinoleate Zn(Ri)2 layer.

usage: python tools/zn_analysis.py <run dir> [<run dir> ...]

Per stored frame (<run>/zn.csv, summary <run>/zn.json):
  z_surf     upper surface of the layer: 75th percentile of the ZnAc heights [r_c]
  per guest species (His, the partner amino acid, His_n):
    zone     fraction of molecules with a marker bead at z <= z_surf + ZONE (thesis metric of
             7.3.2: imidazole beads "im Bereich des Bodens der Box bis knapp über die
             Zinkacetatfragmente"); marker = imidazole for His and His_n, any bead otherwise
    contact  fraction of molecules with a marker bead closer than CONTACT r_c to a ZnAc bead
    tails    fraction with any bead closer than CONTACT to a ricinoleate tail bead (Et, CisButene)
    zoneall, contactall   as zone and contact, but with every bead as marker (fair His/partner comparison)
    deep     fraction with a side-chain bead (Imidazole, Ph, Pyrrole, Pr, Et, Me, AzolidPBB) below the
             median ZnAc height, i.e. pushed in between the ZnAc heads towards the chains
  pulled     ZnAc beads more than PULL r_c above z_surf (heads pulled out of the layer)
  cluster    mean size of the guest aggregates (bead contacts < CONTACT), weighted by molecules
  largest    molecules in the largest guest aggregate
Single-His run (periodic, double layer): distance of the imidazole bead to the nearest ZnAc
and the contact fraction over time.
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

ZONE = 1.0
CONTACT = 1.0
PULL = 2.0
# MFD_CONTACT_A=<distance in A>: contact and zone at this physical distance instead of 1 r_c (PULL
# twice as far), to compare runs with different length units; output then goes to zn_A.csv / .json
CONTACT_A = float(os.environ["MFD_CONTACT_A"]) if "MFD_CONTACT_A" in os.environ else None
SUFFIX = "_A" if CONTACT_A else ""
TAIL = ("Et", "CisButene")
SIDE = ("Imidazole", "Ph", "Pyrrole", "Pr", "Et", "Me", "AzolidPBB")


def species_name(names):
    s = set(names)
    if "Pyrrole" in s:
        return "Trp"
    if "MeAcNHBB" in s:
        return "His%d" % sum(1 for n in names if n == "Imidazole")
    if "Imidazole" in s:
        return "His"
    if "Ph" in s:
        return "Phe"
    if "Pr" in s:
        return "Leu"
    if "Et" in s:
        return "Ile"
    if "AzolidPBB" in s:
        return "Pro"
    return "Ala"


def tree_of(p, box, walls):
    if walls:
        bs = np.array([box[0], box[1], 4 * box[2] + 10])
        q = np.column_stack([np.mod(p[:, 0], box[0]), np.mod(p[:, 1], box[1]), p[:, 2] + box[2] + 1])
    else:
        bs = box
        q = np.mod(p, box)
    q = np.minimum(q, np.nextafter(bs, 0))
    return cKDTree(q, boxsize=bs), q, bs


def to_tree_space(p, box, walls):
    if walls:
        return np.column_stack([np.mod(p[:, 0], box[0]), np.mod(p[:, 1], box[1]), p[:, 2] + box[2] + 1])
    return np.mod(p, box)


def analyse(run):
    global ZONE, CONTACT, PULL
    meta = json.load(open(os.path.join(run, "meta.json")))
    if CONTACT_A:
        CONTACT = ZONE = CONTACT_A / meta["rc_angstrom"]
        PULL = 2 * CONTACT
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = np.array(meta["types"])[tr["types"]]
    tags, mols = tr["tags"], tr["mols"]
    walls = "single" not in os.path.basename(run)
    zn = np.nonzero(tn == "ZnAc")[0]
    tail = np.nonzero(np.isin(tn, TAIL) & (tags != 8))[0]
    gidx = np.nonzero(tags == 8)[0]
    gm = mols[gidx]
    um, inv = np.unique(gm, return_inverse=True)
    sp_of_mol = np.array([species_name(list(tn[gidx[inv == k]])) for k in range(len(um))])
    species = sorted(set(sp_of_mol), key=lambda s: (s != "His", s))
    marker = np.isin(tn[gidx], ("Imidazole",))
    # molecules without imidazole use all their beads as markers
    has_im = np.array([marker[inv == k].any() for k in range(len(um))])
    marker = marker | ~has_im[inv]
    side = np.isin(tn[gidx], SIDE)
    step_ns = meta["step_ns"]
    rows = []
    for f in range(tr["nf"]):
        P = np.asarray(tr["frames"][f]["pos"], np.float64)
        box = frame_box(tr, f)
        z_zn = P[zn, 2]
        row = dict(step=int(tr["frames"][f]["step"]), time_us=float(tr["frames"][f]["step"]) * step_ns * 1e-3)
        t_zn, _, _ = tree_of(P[zn], box, walls)
        t_tl, _, _ = tree_of(P[tail], box, walls)
        q = to_tree_space(P[gidx], box, walls)
        d_zn, _ = t_zn.query(q, distance_upper_bound=CONTACT)
        d_tl, _ = t_tl.query(q, distance_upper_bound=CONTACT)
        if walls:
            z_surf = float(np.percentile(z_zn, 75))
            row["z_surf"] = z_surf
            row["pulled"] = int(np.sum(z_zn > z_surf + PULL))
            low = P[gidx, 2] <= z_surf + ZONE
            deep = side & (P[gidx, 2] < float(np.median(z_zn)))
        else:
            low = np.zeros(len(gidx), bool)
            deep = np.zeros(len(gidx), bool)
        near = d_zn < CONTACT
        touch_tail = d_tl < CONTACT
        cnt = lambda m: np.bincount(inv, m, len(um)) > 0
        mz, mc, mt = cnt(marker & low), cnt(marker & near), cnt(touch_tail)
        mza, mca, md = cnt(low), cnt(near), cnt(deep)
        for s in species:
            k = sp_of_mol == s
            row[f"zone_{s}"] = float(mz[k].mean())
            row[f"contact_{s}"] = float(mc[k].mean())
            row[f"tails_{s}"] = float(mt[k].mean())
            row[f"zoneall_{s}"] = float(mza[k].mean())
            row[f"contactall_{s}"] = float(mca[k].mean())
            if walls:
                row[f"deep_{s}"] = float(md[k].mean())
        if not walls:
            # the single His: nearest ZnAc and its height relative to the layer
            im = gidx[tn[gidx] == "Imidazole"]
            d, _ = t_zn.query(to_tree_space(P[im], box, walls))
            row["d_zn"] = float(d.min())
        if len(um) > 1:
            tg, _, _ = tree_of(P[gidx], box, walls)
            pr = tg.query_pairs(CONTACT, output_type="ndarray")
            if len(pr):
                a, b = inv[pr[:, 0]], inv[pr[:, 1]]
                sel = a != b
                g = coo_matrix((np.ones(sel.sum()), (a[sel], b[sel])), shape=(len(um), len(um)))
                _, lab = connected_components(g, directed=False)
                sizes = np.bincount(lab)
                row["cluster"] = float((sizes ** 2).sum() / sizes.sum())  # molecule-weighted mean size
                row["largest"] = int(sizes.max())
            else:
                row["cluster"] = 1.0
                row["largest"] = 1
        rows.append(row)
    keys = list(rows[0].keys())
    with open(os.path.join(run, "zn" + SUFFIX + ".csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.6g}" for k in keys) + "\n")
    # end values: mean over the last 10 % of the frames
    tail_n = max(1, len(rows) // 10)
    end = {k: float(np.mean([r[k] for r in rows[-tail_n:]])) for k in keys if k not in ("step", "time_us")}
    summary = dict(run=run, walls=walls, species=species, n_per_species={s: int((sp_of_mol == s).sum()) for s in species},
                   rc=meta.get("rc_angstrom"), contact_rc=CONTACT, step_ns=step_ns, t_end_us=rows[-1]["time_us"], end=end, frames=len(rows))
    json.dump(summary, open(os.path.join(run, "zn" + SUFFIX + ".json"), "w"), indent=1)
    return summary


if __name__ == "__main__":
    for run in sys.argv[1:]:
        s = analyse(run)
        print(run, json.dumps(s["end"], indent=None)[:400])
