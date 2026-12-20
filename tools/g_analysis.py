"""Counter-test of the detergent experiment (runs/f7): what is left of a bilayer patch with free
edges, and what forms from a random start?

usage: python tools/g_analysis.py <run dir> ...

Per run: aggregates over time (tools/morph_analysis.py) and, for the last frame, every aggregate
with its composition (two-chain lipid / detergent) and its shape from the gyration tensor
(square roots of the three eigenvalues in nm, smallest first):
   disc    a << b ~ c     (bilayer piece: a is about the thickness / sqrt(12))
   rod     a ~ b << c
   globule a ~ b ~ c
Writes <run>/x.json and prints one line.
"""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
import morph_analysis as ma  # noqa: E402
from vesicle_analysis import open_traj, frame_box, wrap  # noqa: E402


FLAT_R = 4.0   # nm


def shape(ev_nm):
    a, b, c = ev_nm
    if c > 1.6 * b:
        return "rod"
    if b > 1.6 * a:
        return "disc"
    return "globule"


def last_frame(run, meta, tr):
    names = np.array(meta["types"])
    rc = meta["rc_angstrom"] / 10.0
    tn = names[tr["types"]]
    lip = np.isin(tr["tags"], ma.LIPID_TAGS)
    tail_idx = np.nonzero(lip & np.isin(tn, ma.TAILS))[0]
    lip_mol = np.unique(tr["mols"][lip])
    n_beads = np.bincount(np.searchsorted(lip_mol, tr["mols"][lip]), minlength=len(lip_mol))
    two_chain = n_beads == n_beads.max() if len(np.unique(n_beads)) > 1 else np.ones(len(lip_mol), bool)
    if len(np.unique(n_beads)) == 1 and n_beads[0] < 14:
        two_chain[:] = False
    tail_lip = np.searchsorted(lip_mol, tr["mols"][tail_idx])
    first = np.zeros(len(lip_mol), int)
    first[tail_lip[::-1]] = np.arange(len(tail_idx))[::-1]
    f = tr["nf"] - 1
    box = frame_box(tr, f)
    P = np.asarray(tr["frames"][f]["pos"], np.float64)
    p = np.minimum(np.mod(P[tail_idx], box), np.nextafter(box, 0))
    tree = cKDTree(p, boxsize=box)
    pr = tree.query_pairs(ma.CONTACT, output_type="ndarray")
    star = np.stack([first[tail_lip], np.arange(len(tail_idx))], 1)
    star = star[star[:, 0] != star[:, 1]]
    edges = np.concatenate([pr, star])
    nb = len(tail_idx)
    g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(nb, nb)).tocsr()
    ncomp, comp = connected_components(g, directed=False)
    lip_comp = comp[first]
    sizes = np.bincount(lip_comp, minlength=ncomp)
    gsym = (g + g.T).tocsr()
    aggs = []
    for c in np.argsort(-sizes):
        if sizes[c] < ma.MIN_AGG:
            break
        nodes = np.nonzero(comp == c)[0]
        bfs, pred = breadth_first_order(gsym, nodes[0], directed=False, return_predecessors=True)
        u = np.zeros((nb, 3))
        u[nodes[0]] = p[nodes[0]]
        for v in bfs[1:]:
            u[v] = u[pred[v]] + wrap(p[v] - p[pred[v]], box)
        pts = u[nodes]
        ev = np.sqrt(np.maximum(np.sort(np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T, bias=True))), 0)) * rc
        members = lip_comp == c
        n2 = int((members & two_chain).sum())
        aggs.append(dict(n=int(sizes[c]), lipid=n2, detergent=int(sizes[c]) - n2, axes_nm=[float(x) for x in ev], shape=shape(ev)))
    n_free = int(len(lip_mol) - sum(a["n"] for a in aggs))
    # local shape: chain beads within FLAT_R nm of a chain bead, second over largest eigenvalue of their
    # scatter (1 inside a sheet, about 0.4 in a band 5 nm wide, 0.2 in a cylinder 4 nm thick)
    rng = np.random.default_rng(1)
    pick = rng.choice(nb, min(nb, 1500), replace=False)
    flat = []
    for i, nbrs in zip(pick, tree.query_ball_point(p[pick], FLAT_R / rc)):
        if len(nbrs) < 30:
            continue
        q = wrap(p[nbrs] - p[i], box)
        ev = np.sort(np.linalg.eigvalsh(np.cov(q.T, bias=True)))
        flat.append(ev[1] / ev[2])
    return aggs, n_free, int(two_chain.sum()), len(lip_mol), float(np.mean(flat)) if flat else float("nan")


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    tr = open_traj(os.path.join(run, "traj.bin"))
    frames = sorted(set(list(range(0, tr["nf"], 5)) + [tr["nf"] - 1]))
    rows = ma.analyse(run, frames)
    aggs, n_free, n_lipid, n_mol, flat = last_frame(run, meta, tr)
    big = aggs[0]
    out = dict(title=meta["title"], rc_A=meta["rc_angstrom"], n_molecules=n_mol, n_lipid=n_lipid, n_detergent=n_mol - n_lipid,
               n_agg=len(aggs), free=n_free, aggregates=aggs, largest=big["n"], largest_shape=big["shape"], largest_axes_nm=big["axes_nm"],
               largest_lipid_fraction=big["lipid"] / big["n"], lipid_in_largest=big["lipid"] / max(n_lipid, 1),
               mean_size=float(np.mean([a["n"] for a in aggs])), flatness=flat, cavity=rows[-1]["cavity"], largest_kind=rows[-1]["largest_kind"],
               series=[dict(t_us=r["time_us"], n_agg=r["n_agg"], largest=r["largest"], kind=r["largest_kind"]) for r in rows])
    json.dump(out, open(os.path.join(run, "x.json"), "w"), indent=1, default=float)
    print("%s: %d aggregates (%d free), largest %d = %.0f %% of all (%s %s, axes %.1f/%.1f/%.1f nm, cavity %d), holds %.0f %% of the lipid, flatness %.2f; sizes %s" % (
        run, len(aggs), n_free, big["n"], 100 * big["n"] / n_mol, big["shape"], rows[-1]["largest_kind"], *big["axes_nm"], rows[-1]["cavity"],
        100 * out["lipid_in_largest"], flat, " ".join("%d(%d)" % (a["n"], a["lipid"]) for a in aggs[:14])))


if __name__ == "__main__":
    for r in sys.argv[1:]:
        analyse(r.rstrip("/\\"))
