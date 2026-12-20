"""Analysis of the ion-pair runs of thesis ch. 5 (methylammonium acetate, c_eff scan).

usage: python tools/ions_analysis.py <out json> <run dir> [<run dir> ...]

Per run and stored frame:
  rg_A        "fragment-based radius of gyration" of the MeNH2P/HAcN pairs as the thesis
              computes it: per original pair, molar-mass weighted, from the stored (wrapped)
              coordinates without minimum image, averaged over all pairs [A]
  paired      fraction of cations with an anion closer than 1 r_c (minimum image)
  partner_A   mean minimum-image distance of every cation to its original anion [A]
  cluster     mean number of ions in the ion cluster of an ion (ions closer than 1 r_c,
              minimum image)
"""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap  # noqa: E402

M_CAT, M_AN = 31.06, 60.05  # g/mol (AA_V01)


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    rc, step_ns = meta["rc_angstrom"], meta["step_ns"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    ion = np.nonzero(tr["tags"] == 10)[0]
    cat = ion[tn[ion] == "MeNH2P"]
    an = ion[tn[ion] == "HAcN"]
    assert np.all(tr["mols"][cat] == tr["mols"][an]), "pairs not in molecule order"
    w = np.sqrt(M_CAT * M_AN) / (M_CAT + M_AN)
    out = dict(t_ns=[], rg_A=[], paired=[], partner_A=[], cluster=[])
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        box = frame_box(tr, f)
        P = np.asarray(fr["pos"], np.float64)
        pc, pa = P[cat], P[an]
        rg = w * np.linalg.norm(pc - pa, axis=1)
        dmin = np.linalg.norm(wrap(pc - pa, box), axis=1)
        allp = np.mod(np.concatenate([pc, pa]), box)
        allp = np.minimum(allp, np.nextafter(box, 0))
        tree = cKDTree(allp, boxsize=box)
        n = len(pc)
        pairs = tree.query_pairs(1.0, output_type="ndarray")
        # cation-anion contacts
        ca = pairs[(pairs[:, 0] < n) != (pairs[:, 1] < n)]
        has = np.zeros(n, bool)
        has[np.where(ca[:, 0] < n, ca[:, 0], ca[:, 1])] = True
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(2 * n, 2 * n))
        _, lab = connected_components(g, directed=False)
        size = np.bincount(lab)
        out["t_ns"].append(float(fr["step"]) * step_ns)
        out["rg_A"].append(float(rg.mean() * rc))
        out["paired"].append(float(has.mean()))
        out["partner_A"].append(float(dmin.mean() * rc))
        out["cluster"].append(float(size[lab].mean()))
    return dict(c_eff=float(meta["title"].split("c_eff = ")[1]), rc=rc, step_ns=step_ns, box_A=float(tr["lbox"][0] * rc),
                **{k: [round(x, 4) for x in v] for k, v in out.items()})


if __name__ == "__main__":
    res = [analyse(r) for r in sys.argv[2:]]
    json.dump(res, open(sys.argv[1], "w"))
    for r in res:
        k = len(r["t_ns"]) // 2
        print(f"c_eff {r['c_eff']:4.1f}: Rg end {r['rg_A'][-1]:5.1f} A (mean 2nd half {np.mean(r['rg_A'][k:]):5.1f}), paired {np.mean(r['paired'][k:]):.3f}, "
              f"partner {np.mean(r['partner_A'][k:]):5.1f} A, cluster {np.mean(r['cluster'][k:]):.2f}, box {r['box_A']:.1f} A, step {r['step_ns']*1e3:.2f} ps")
