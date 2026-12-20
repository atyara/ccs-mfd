"""Analysis of the Kalata B1 / plasma membrane runs (thesis 7.4).

usage: python tools/kalata_analysis.py <run dir> [<run dir> ...]

Writes <run>/kalata.csv (one row per stored frame) and <run>/kalata.json (means over the
second half of the run):

  amp_A, max_A, min_A  curvature measure of the thesis (Fig. 7.34): z of the charged lipid
                       head fragments; Max / Min = mean of the highest / lowest 5 % minus the
                       mean of all of them, amplitude = Max - Min
  adsorbed             fraction of KB1 whose centroid is less than ADS r_c above the local
                       head plane (heads within LAT r_c laterally, same side of the membrane)
  depth_A              mean height of the adsorbed KB1 centroids above the local head plane
  hp_A, loop_A, chg_A  orientation of the adsorbed KB1: mean height of the hydrophobic patch
                       (W19 P20 V21 L27 P28 V29, PDB numbering), of the hydrophilic loops 2/3
                       (V6-T9, N11-G14) and of the charged side-chain fragments (E3, R24)
                       relative to the KB1 centroid, along the membrane normal pointing to the
                       water (negative = towards the membrane)
  chg_head_A           height of the charged side-chain fragments above the local head plane
  extracted            lipids that do not belong to the membrane (largest tail-contact
                       cluster)
  far                  lipids whose centre is more than FAR r_c from the local mid-surface
  pore_nm              equivalent diameter of the largest lipid-free area of the membrane seen
                       along z (tails of the membrane lipids, grid PORE_GRID r_c)
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap, circ_mean  # noqa: E402

HEADS = ("TriMeNP", "TriMeNH2P", "MeNH2P", "DMPN", "HAcN")
TAILS = ("Et", "Pr", "CisButene", "MeAc")
LAT = 3.0          # lateral radius of the local head plane [r_c]
ADS = 2.5          # adsorption: centroid height above the local head plane [r_c]
FAR = 5.0          # extracted: distance from the local mid-surface [r_c]
CONTACT = 1.0      # tail contact distance for the membrane cluster [r_c]
PORE_GRID = 1.0    # grid of the lipid-free area [r_c]
MID_GRID = 4.0     # grid of the local mid-surface [r_c]
HP = (19, 20, 21, 27, 28, 29)          # PDB numbering (1NB1)
LOOPS = (6, 7, 8, 9, 11, 12, 13, 14)
CHARGED = (3, 24)


def is_backbone(name):
    if name.startswith("HAc"):
        return False
    if name.endswith("BB"):
        return True
    k = name.rfind("PD")
    return k >= 0 and name[k + 2:].isdigit() and len(name) > k + 2


def largest_cluster(tail_pos, tail_lip, n_lip, box):
    """Union-find over lipids connected by tail beads closer than CONTACT (periodic)."""
    p = np.mod(tail_pos, box)
    p = np.minimum(p, np.nextafter(box, 0))
    tree = cKDTree(p, boxsize=box)
    pairs = tree.query_pairs(CONTACT, output_type="ndarray")
    a, b = tail_lip[pairs[:, 0]], tail_lip[pairs[:, 1]]
    keep = a != b
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(n_lip, n_lip))
    _, lab = connected_components(g, directed=False)
    big = np.bincount(lab).argmax()
    return lab == big


def pore_diameter(xy, box, rc):
    """Largest connected empty area of the xy occupancy grid (periodic) -> diameter [nm]."""
    g = np.maximum(1, np.floor(box[:2] / PORE_GRID).astype(int))
    ix = np.minimum((np.mod(xy[:, 0], box[0]) / box[0] * g[0]).astype(int), g[0] - 1)
    iy = np.minimum((np.mod(xy[:, 1], box[1]) / box[1] * g[1]).astype(int), g[1] - 1)
    occ = np.zeros((g[0], g[1]), bool)
    occ[ix, iy] = True
    lab, nlab = ndimage.label(~occ)
    if nlab == 0:
        return 0.0
    # merge labels across the periodic edges
    parent = np.arange(nlab + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u, v in list(zip(lab[0, :], lab[-1, :])) + list(zip(lab[:, 0], lab[:, -1])):
        if u and v:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    roots = np.array([find(x) for x in range(nlab + 1)])
    area = np.bincount(roots[lab[lab > 0]], minlength=nlab + 1)
    cell = (box[0] / g[0]) * (box[1] / g[1])
    a = area.max() * cell
    return 2.0 * np.sqrt(a / np.pi) * rc / 10.0


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    rc, step_ns = meta["rc_angstrom"], meta["step_ns"]
    # MFD_KB1_A=<A per r_c of the reference run>: keep the distance criteria at the physical lengths
    # they had there (results go to kalata_A.*), so that runs with another r_c can be compared
    global ADS, FAR
    ref = float(os.environ.get("MFD_KB1_A", 0) or 0)
    out = "kalata_A" if ref > 0 else "kalata"
    if ref > 0:
        ADS, FAR = 2.5 * ref / rc, 5.0 * ref / rc
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    tags, mols = tr["tags"], tr["mols"]
    lip = np.isin(tags, (1, 2))
    head = lip & np.isin(tn, HEADS)
    tail = lip & np.isin(tn, TAILS)
    pep = np.nonzero(tags == 8)[0]
    # lipid molecules
    lip_idx = np.nonzero(lip)[0]
    lip_mol, lip_of = np.unique(mols[lip_idx], return_inverse=True)
    n_lip = len(lip_mol)
    first_of = np.zeros(n_lip, int)
    first_of[lip_of[::-1]] = lip_idx[::-1]
    tail_idx = np.nonzero(tail)[0]
    tail_lip = np.searchsorted(lip_mol, mols[tail_idx])
    head_idx = np.nonzero(head)[0]
    # peptides: residues and groups from the bead names of one molecule
    nk = 0
    if len(pep):
        pm = mols[pep]
        nk = len(np.unique(pm))
        nb = len(pep) // nk
        bead_names = tn[pep[:nb]]
        res, r = np.zeros(nb, int), 0
        for k, nm in enumerate(bead_names):
            if is_backbone(nm):
                r += 1
            res[k] = r
        g_hp = np.isin(res, HP)
        g_loop = np.isin(res, LOOPS)
        g_chg = np.isin(bead_names, ("HAcN", "GuanidineP"))
        pep = pep.reshape(nk, nb)
    rows = []
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        box = frame_box(tr, f)
        P = np.asarray(fr["pos"], dtype=np.float64)
        lz = box[2]
        zt = P[tail_idx, 2]
        zc = circ_mean(zt, lz)
        d = wrap(zt - zc, lz)
        zc = zc + d[np.abs(d) < 8.0].mean()
        hz = wrap(P[head_idx, 2] - zc, lz)
        s = np.sort(hz)
        k5 = max(1, int(round(0.05 * len(s))))
        mean = hz.mean()
        zmax, zmin = s[-k5:].mean() - mean, s[:k5].mean() - mean
        # membrane cluster and extracted lipids
        in_big = largest_cluster(P[tail_idx], tail_lip, n_lip, box)
        extracted = int((~in_big).sum())
        # lipid centres (unwrapped around their first bead)
        rel = wrap(P[lip_idx] - P[first_of[lip_of]], box)
        cnt = np.bincount(lip_of, minlength=n_lip)
        com = P[first_of] + np.stack([np.bincount(lip_of, rel[:, k], n_lip) / cnt for k in range(3)], 1)
        comz = wrap(com[:, 2] - zc, lz)
        # local mid-surface from the tails of the membrane lipids
        gm = np.maximum(1, np.floor(box[:2] / MID_GRID).astype(int))
        cell = lambda xy: (np.minimum((np.mod(xy[:, 0], box[0]) / box[0] * gm[0]).astype(int), gm[0] - 1) * gm[1]
                           + np.minimum((np.mod(xy[:, 1], box[1]) / box[1] * gm[1]).astype(int), gm[1] - 1))
        tb = in_big[tail_lip]
        tc = cell(P[tail_idx[tb], :2])
        tzz = wrap(P[tail_idx[tb], 2] - zc, lz)
        msum = np.bincount(tc, tzz, gm[0] * gm[1])
        mcnt = np.bincount(tc, minlength=gm[0] * gm[1])
        mid = np.where(mcnt > 0, msum / np.maximum(mcnt, 1), 0.0)
        far = int((np.abs(comz - mid[cell(com[:, :2])]) > FAR).sum())
        pore = pore_diameter(P[tail_idx[tb], :2], box, rc)
        row = dict(step=int(fr["step"]), time_us=fr["step"] * step_ns * 1e-3, amp_A=(zmax - zmin) * rc, max_A=zmax * rc,
                   min_A=zmin * rc, extracted=extracted, far=far, pore_nm=pore, zc=zc)
        if nk:
            Q = P[pep]
            Q = Q[:, :1] + wrap(Q - Q[:, :1], box)
            c = Q.mean(1)
            cz = wrap(c[:, 2] - zc, lz)
            side = np.where(cz >= 0, 1.0, -1.0)
            hxy = P[head_idx, :2]
            tree = cKDTree(np.minimum(np.mod(hxy, box[:2]), np.nextafter(box[:2], 0)), boxsize=box[:2])
            plane = np.empty(nk)
            glob = {1.0: hz[hz > 0].mean(), -1.0: hz[hz < 0].mean()}
            for k in range(nk):
                nb_ = tree.query_ball_point(np.mod(c[k, :2], box[:2]), LAT)
                hh = hz[nb_]
                hh = hh[np.sign(hh) == side[k]]
                plane[k] = hh.mean() if len(hh) >= 3 else glob[side[k]]
            depth = (cz - plane) * side
            ads = depth < ADS
            row["adsorbed"] = ads.mean()
            if ads.any():
                bz = (wrap(Q[ads, :, 2] - zc, lz) - plane[ads, None]) * side[ads, None]
                cen = depth[ads, None]
                row["depth_A"] = depth[ads].mean() * rc
                row["hp_A"] = (bz[:, g_hp] - cen).mean() * rc
                row["loop_A"] = (bz[:, g_loop] - cen).mean() * rc
                row["chg_A"] = (bz[:, g_chg] - cen).mean() * rc
                row["chg_head_A"] = bz[:, g_chg].mean() * rc
            else:
                for key in ("depth_A", "hp_A", "loop_A", "chg_A", "chg_head_A"):
                    row[key] = np.nan
        rows.append(row)
    keys = list(rows[0].keys())
    with open(os.path.join(run, out + ".csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.6g}" for k in keys) + "\n")
    half = rows[len(rows) // 2:]
    summ = {k: float(np.nanmean([r[k] for r in half])) for k in keys if k not in ("step", "time_us", "zc")}
    summ.update({k + "_sd": float(np.nanstd([r[k] for r in half])) for k in ("amp_A", "max_A", "min_A")})
    summ.update(n_kb1=int(nk), n_lipids=int(n_lip), frames=len(rows), t_end_us=rows[-1]["time_us"], rc=rc, ads_rc=ADS, far_rc=FAR)
    json.dump(summ, open(os.path.join(run, out + ".json"), "w"), indent=1)
    return summ


if __name__ == "__main__":
    for run in sys.argv[1:]:
        s = analyse(run)
        print(run, " ".join(f"{k}={v:.3g}" for k, v in s.items()))
