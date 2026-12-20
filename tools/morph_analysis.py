"""Morphology of lipid aggregates (thesis 6.1.3 micelle formation, 6.1.4 vesicle formation).

usage: python tools/morph_analysis.py <run dir> [<run dir> ...]

Per stored frame (written to <run>/morph.csv, summary in <run>/morph.json):
  aggregates of lipids: tail beads closer than CONTACT r_c (periodic), plus the bonds of a lipid;
  only aggregates of at least MIN_AGG lipids count.
  periodicity rank of an aggregate: dimension of the lattice spanned by the closed loops of its
  contact graph through the periodic boundaries (2 = sheet spanning the box, 1 = tube, 0 = finite)
  water cavities: empty voxels (no lipid bead, grid VOX r_c) not connected to the bulk solvent,
  at least MIN_CAV voxels; assigned to the nearest aggregate
  holes: for sheets the fraction of xy columns (HOLE_GRID r_c) without tail beads of the sheet
  class of the largest aggregate:
     sheet      rank 2, hole fraction < HOLE_SMALL           "Doppelschicht"
     holes      rank 2, hole fraction HOLE_SMALL..HOLE_NET    "Doppelschicht mit Loch"
     network    rank 2, hole fraction > HOLE_NET              "verzweigte Röhren"
     tube       rank 1                                         "Röhre"
     liposome   rank 0 with water cavity                       "Liposom/Vesikel"
     micelle    rank 0 without                                 "Mizelle"
  asphericity of the largest finite aggregate from its gyration tensor (0 = sphere).
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap  # noqa: E402
from result_json import json_values  # noqa: E402

TAILS = ("Et", "Pr", "CisButene", "MeAc", "Me")
CONTACT = 1.0
MIN_AGG = 10
VOX = 1.0
MIN_CAV = 20
HOLE_GRID = 1.5
HOLE_SMALL, HOLE_NET = 0.02, 0.25
LIPID_TAGS = (1, 2, 3, 4, 5, 7)


def periodic_labels(free):
    """Connected components of a boolean 3D grid with periodic boundaries."""
    lab, n = ndimage.label(free)
    if n == 0:
        return lab, 0
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ax in range(3):
        a = np.take(lab, 0, axis=ax).ravel()
        b = np.take(lab, -1, axis=ax).ravel()
        m = (a > 0) & (b > 0)
        for u, v in set(zip(a[m].tolist(), b[m].tolist())):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    roots = np.array([find(x) for x in range(n + 1)])
    return roots[lab], n


def lattice_rank(vectors):
    if len(vectors) == 0:
        return 0
    v = np.unique(np.asarray(vectors, int), axis=0)
    v = v[np.any(v != 0, axis=1)]
    return int(np.linalg.matrix_rank(v)) if len(v) else 0


def analyse_frame(P, box, tail_idx, tail_lip, lip_idx, n_lip, lip_first_tail):
    p = np.minimum(np.mod(P[tail_idx], box), np.nextafter(box, 0))
    tree = cKDTree(p, boxsize=box)
    pr = tree.query_pairs(CONTACT, output_type="ndarray")
    # star edges inside every lipid (tail beads of one lipid stay connected)
    star = np.stack([lip_first_tail[tail_lip], np.arange(len(tail_idx))], 1)
    star = star[star[:, 0] != star[:, 1]]
    edges = np.concatenate([pr, star])
    nb = len(tail_idx)
    g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(nb, nb)).tocsr()
    ncomp, comp = connected_components(g, directed=False)
    # aggregate of every lipid (via its first tail bead)
    lip_comp = comp[lip_first_tail]
    sizes = np.bincount(lip_comp, minlength=ncomp)
    order = np.argsort(-sizes)
    aggs = [c for c in order if sizes[c] >= MIN_AGG]
    # unwrap every aggregate along a BFS tree, closed loops through the boundaries give its rank
    gsym = (g + g.T).tocsr()
    res = []
    for c in aggs:
        nodes = np.nonzero(comp == c)[0]
        root = nodes[0]
        bfs, pred = breadth_first_order(gsym, root, directed=False, return_predecessors=True)
        u = np.zeros((nb, 3))
        u[root] = p[root]
        for v in bfs[1:]:
            w = pred[v]
            u[v] = u[w] + wrap(p[v] - p[w], box)
        sel = np.isin(edges[:, 0], nodes)
        e = edges[sel]
        cyc = u[e[:, 0]] + wrap(p[e[:, 1]] - p[e[:, 0]], box) - u[e[:, 1]]
        k = np.round(cyc / box).astype(int)
        rank = lattice_rank(k[np.any(k != 0, axis=1)])
        pts = u[nodes]
        cen = pts.mean(0)
        gt = np.cov((pts - cen).T, bias=True)
        ev = np.sort(np.linalg.eigvalsh(gt))
        rg2 = ev.sum()
        asph = ((ev[2] - 0.5 * (ev[0] + ev[1])) / rg2) if rg2 > 0 else 0.0
        hole = np.nan
        if rank == 2:
            gx = np.maximum(1, np.floor(box[:2] / HOLE_GRID).astype(int))
            ix = np.minimum((p[nodes, 0] / box[0] * gx[0]).astype(int), gx[0] - 1)
            iy = np.minimum((p[nodes, 1] / box[1] * gx[1]).astype(int), gx[1] - 1)
            occ = np.zeros((gx[0], gx[1]), bool)
            occ[ix, iy] = True
            hole = 1.0 - occ.mean()
        res.append(dict(comp=int(c), lipids=int(sizes[c]), rank=rank, asph=float(asph), rg=float(np.sqrt(rg2)),
                        centre=np.mod(cen, box), hole=float(hole), cavity=0))
    # water cavities
    gv = np.maximum(1, np.floor(box / VOX).astype(int))
    q = np.mod(P[lip_idx], box)
    iv = np.minimum((q / box * gv).astype(int), gv - 1)
    occ = np.zeros(gv, bool)
    occ[iv[:, 0], iv[:, 1], iv[:, 2]] = True
    lab, n = periodic_labels(~occ)
    cav_list = []
    if n:
        vol = np.bincount(lab.ravel())
        vol[0] = 0
        bulk = vol.argmax()
        cand = [r for r in np.nonzero(vol >= MIN_CAV)[0] if r != bulk]
        for r in cand:
            vox = np.argwhere(lab == r)
            # centre of the cavity (periodic, around its first voxel)
            c0 = (vox[0] + 0.5) * box / gv
            cc = c0 + wrap((vox + 0.5) * box / gv - c0, box).mean(0)
            d, j = tree.query(np.mod(cc, box))
            cav_list.append((int(vol[r]), int(comp[j])))
    for vol_, c in cav_list:
        for a in res:
            if a["comp"] == c:
                a["cavity"] += vol_
    return res


def classify(a):
    if a["rank"] >= 2:
        if a["hole"] > HOLE_NET:
            return "network"
        return "holes" if a["hole"] > HOLE_SMALL else "sheet"
    if a["rank"] == 1:
        return "tube"
    return "liposome" if a["cavity"] >= MIN_CAV else "micelle"


def analyse(run, frames=None):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    rc, step_ns = meta["rc_angstrom"], meta["step_ns"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    lip = np.isin(tr["tags"], LIPID_TAGS)
    lip_idx = np.nonzero(lip)[0]
    tail_idx = np.nonzero(lip & np.isin(tn, TAILS))[0]
    lip_mol = np.unique(tr["mols"][lip_idx])
    n_lip = len(lip_mol)
    tail_lip = np.searchsorted(lip_mol, tr["mols"][tail_idx])
    lip_first_tail = np.zeros(n_lip, int)
    lip_first_tail[tail_lip[::-1]] = np.arange(len(tail_idx))[::-1]
    rows = []
    fr_list = range(tr["nf"]) if frames is None else frames
    for f in fr_list:
        fr = tr["frames"][f]
        box = frame_box(tr, f)
        P = np.asarray(fr["pos"], np.float64)
        res = analyse_frame(P, box, tail_idx, tail_lip, lip_idx, n_lip, lip_first_tail)
        kinds = [classify(a) for a in res]
        big = res[0] if res else None
        fin = [a for a in res if a["rank"] == 0]
        rows.append(dict(
            step=int(fr["step"]), time_us=float(fr["step"]) * step_ns * 1e-3, n_agg=len(res),
            largest=big["lipids"] if big else 0, largest_kind=kinds[0] if res else "none",
            largest_rank=big["rank"] if big else -1, hole=big["hole"] if big else np.nan,
            n_micelle=kinds.count("micelle"), n_liposome=kinds.count("liposome"), n_tube=kinds.count("tube"),
            n_sheet=sum(k in ("sheet", "holes", "network") for k in kinds),
            cavity=big["cavity"] if big else 0, cav_total=sum(a["cavity"] for a in res),
            asph=fin[0]["asph"] if fin else np.nan, rg_A=fin[0]["rg"] * rc if fin else np.nan,
            kinds=";".join(f"{k}:{a['lipids']}:{a['cavity']}" for k, a in zip(kinds, res)),
        ))
    keys = list(rows[0].keys())
    with open(os.path.join(run, "morph.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    last = rows[-1]
    summ = dict(final=last, n_lipids=n_lip, rc=rc, frames=len(rows))
    with open(os.path.join(run, "morph.json"), "w", encoding="utf-8") as fh:
        json.dump(json_values(summ), fh, indent=1, default=float, allow_nan=False)
    return rows


if __name__ == "__main__":
    for run in sys.argv[1:]:
        rows = analyse(run)
        r = rows[-1]
        print(f"{run}: t = {r['time_us']:.2f} us, {r['n_agg']} aggregates, largest {r['largest']} ({r['largest_kind']}, rank {r['largest_rank']}, "
              f"hole {r['hole']:.3f}, cavity {r['cavity']}), micelles {r['n_micelle']}, liposomes {r['n_liposome']}, tubes {r['n_tube']} | {r['kinds']}")
