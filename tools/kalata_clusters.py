"""Aggregation of the Kalata B1 peptides (thesis 7.4): peptides whose beads come closer than 7.5 A
form one aggregate. For the last frame: size of the largest aggregate and the distance of the
peptide centres from the middle of the membrane. Writes clusters.json into each run directory.

usage: python tools/kalata_clusters.py <run> ...
"""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kalata_analysis as ka

CONTACT_A = 7.5


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    rc = meta["rc_angstrom"]
    tr = ka.open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    tags, mols = tr["tags"], tr["mols"]
    pep = np.nonzero(tags == 8)[0]
    nk = len(np.unique(mols[pep]))
    nb = len(pep) // nk
    tail = np.nonzero(np.isin(tags, (1, 2)) & np.isin(tn, ka.TAILS))[0]
    states = []
    for f in sorted({0, tr["nf"] // 4, tr["nf"] // 2, 3 * tr["nf"] // 4, tr["nf"] - 1}):
        fr = tr["frames"][f]
        box = ka.frame_box(tr, f)
        P = np.asarray(fr["pos"], dtype=np.float64)
        zc = ka.circ_mean(P[tail, 2], box[2])
        Q = np.minimum(np.mod(P[pep], box), np.nextafter(box, 0))
        pr = cKDTree(Q, boxsize=box).query_pairs(CONTACT_A / rc, output_type="ndarray")
        a, b = pr[:, 0] // nb, pr[:, 1] // nb
        k = a != b
        n, lab = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(nk, nk)), directed=False)
        sizes = np.sort(np.bincount(lab))[::-1]
        c = P[pep].reshape(nk, nb, 3)
        dz = np.abs(ka.wrap(c[:, :, 2].mean(1) - zc, box[2])) * rc
        states.append(dict(frame=int(f), step=int(fr["step"]), aggregates=int(n), largest=int(sizes[0]), single=int((sizes == 1).sum()),
                           dz_med_A=float(np.median(dz)), dz_p10_A=float(np.percentile(dz, 10)), dz_p90_A=float(np.percentile(dz, 90)), half_box_A=float(0.5 * box[2] * rc)))
    out = dict(n_kb1=int(nk), contact_A=CONTACT_A, states=states)
    json.dump(out, open(os.path.join(run, "clusters.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    for run in sys.argv[1:]:
        s = analyse(run)["states"][-1]
        print(run, s)
