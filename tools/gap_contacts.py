"""How far the head groups of two facing bilayers reach towards each other (runs/run_q.sh).

usage: python tools/gap_contacts.py <run dir> [<run dir> ...]

Per run, in ranges of the water content of the gap (water molecules per lipid):
  contact r_c / 2 r_c   share of the charged head-group beads (choline, phosphate) of the two facing
                        leaflets with a lipid bead of the other bilayer within r_c / 2 r_c.
                        The 2 r_c contact includes both Born shells.
  sd N, sd P            standard deviation of the height of the choline and phosphate beads of a
                        facing leaflet (Angstrom; includes the undulation of the bilayer)
  P-N                   distance between the bonded phosphate and choline bead, mean and sd (Angstrom)
  reach                 height of the outermost 5 % of the choline beads above the mean phosphate
                        plane of their leaflet (Angstrom)
Writes nothing; prints a table and returns the rows.
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, circ_mean  # noqa: E402

CHAIN = ("Me", "Et", "Pr", "Bu", "CisButene")


def analyse(run, every=10, skip=0.05, edges=(11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27)):
    meta = json.load(open(os.path.join(run, "meta.json")))
    if meta.get("water_stride", 1) != 1:
        raise ValueError(f"{run}: gap contacts require a trajectory saved with --water-stride 1")
    rc, names = meta["rc_angstrom"], meta["types"]
    waters_per_bead = rc ** 3 / (3.0 * 30.0)
    tr = open_traj(os.path.join(run, "traj.bin"))
    ty, mol = tr["types"], tr["mols"]
    w = ty == names.index("H2O")
    chain = np.isin(ty, [names.index(c) for c in CHAIN if c in names])
    lip_mols = np.unique(mol[chain])
    n_lip = len(lip_mols) // 2
    lipid = np.isin(mol, lip_mols)
    first = np.isin(mol, lip_mols[:n_lip])
    c1, c2 = chain & first, chain & ~first
    isn, isp = ty == names.index("TriMeNP"), ty == names.index("DMPN")
    ion = (isn | isp) & lipid
    # the bonded pair phosphate - choline of each lipid: one of each per molecule, in molecule order
    n_idx, p_idx = np.flatnonzero(isn & lipid), np.flatnonzero(isp & lipid)
    assert len(n_idx) == len(p_idx) == 2 * n_lip and np.all(mol[n_idx] == mol[p_idx])
    acc = {}
    for f in range(int(skip * tr["nf"]), tr["nf"], every):
        fr = tr["frames"][f]
        box = np.asarray(frame_box(tr, f), dtype=np.float64)
        pos = np.asarray(fr["pos"], dtype=np.float64) % box
        z, lz = pos[:, 2], box[2]
        z1, z2 = circ_mean(z[c1], lz), circ_mean(z[c2], lz)
        d = (z2 - z1) % lz
        rel = (z - z1) % lz
        n_w = float(((rel < d) & w).sum()) * waters_per_bead / n_lip
        k = int(np.searchsorted(edges, n_w, side="right")) - 1
        if k < 0 or k >= len(edges) - 1:
            continue
        r1 = np.where(rel > 0.5 * lz, rel - lz, rel)      # around bilayer 1 (mid-plane at 0)
        r2 = rel - d                                      # around bilayer 2 (mid-plane at 0), gap side negative
        r2 = np.where(r2 > 0.5 * lz, r2 - lz, np.where(r2 < -0.5 * lz, r2 + lz, r2))
        # the two facing leaflets: bilayer 1 above its mid-plane, bilayer 2 below its own
        face1 = ion & first & (r1 > 0)
        face2 = ion & ~first & (r2 < 0)
        t1, t2 = cKDTree(pos[lipid & first], boxsize=box), cKDTree(pos[lipid & ~first], boxsize=box)
        a = acc.setdefault(k, dict(n=0, c1=0, c2=0, ions=0, nw=[], sdn=[], sdp=[], pn=[], reach=[]))
        for face, other, h in ((face1, t2, r1), (face2, t1, -r2)):
            q = pos[face]
            a["c1"] += int((other.query(q, k=1, distance_upper_bound=1.0)[0] < np.inf).sum())
            a["c2"] += int((other.query(q, k=1, distance_upper_bound=2.0)[0] < np.inf).sum())
            a["ions"] += len(q)
            hn, hp = h[face & isn], h[face & isp]
            a["sdn"].append(hn.std() * rc)
            a["sdp"].append(hp.std() * rc)
            a["reach"].append((np.percentile(hn, 95) - hp.mean()) * rc)
        dv = pos[n_idx] - pos[p_idx]
        dv -= box * np.round(dv / box)
        a["pn"].append(np.linalg.norm(dv, axis=1) * rc)
        a["nw"].append(n_w)
        a["n"] += 1
    rows = []
    for k in sorted(acc):
        a = acc[k]
        pn = np.concatenate(a["pn"])
        rows.append(dict(n_w=float(np.mean(a["nw"])), frames=a["n"], contact1=a["c1"] / a["ions"], contact2=a["c2"] / a["ions"],
                         sd_n=float(np.mean(a["sdn"])), sd_p=float(np.mean(a["sdp"])), pn=float(pn.mean()), pn_sd=float(pn.std()), reach=float(np.mean(a["reach"]))))
    return rows


def main():
    for run in sys.argv[1:]:
        print(run)
        print("   water  frames  contact r_c  contact 2 r_c   sd N   sd P    P-N          reach")
        for r in analyse(run):
            print("   %5.1f  %5d    %7.4f      %7.4f      %5.2f  %5.2f  %5.2f +- %4.2f  %5.2f" % (
                r["n_w"], r["frames"], r["contact1"], r["contact2"], r["sd_n"], r["sd_p"], r["pn"], r["pn_sd"], r["reach"]))


if __name__ == "__main__":
    main()
