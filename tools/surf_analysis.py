"""Analysis of the CxE6 water-air runs (thesis ch. 4, periodic double slab).

usage: python tools/surf_analysis.py <run dir> [<run dir> ...]

Writes <run>/surf.json:
  gamma_raw, gamma_sem   surface tension per interface [kT/r_c^2] from the virial pressure
                         tensor, gamma = Lz/2 (P_zz - (P_xx + P_yy)/2), mean over the second half
  coverage               surfactants per nm^2 and interface that sit at an interface (centre
                         within IFACE r_c of a Gibbs dividing surface and not in a micelle)
  micelles, in_micelles  micelles under the layer, attached to it or not: compact clusters of
                         >= MIC_MIN molecules whose tail centres (mean of the Me beads) lie more
                         than DEEP r_c below the nearer dividing surface, clustered by Me-Me
                         contacts < 1 r_c among themselves; a cluster reaching across more than
                         half the box edge is a fold of the layer or a tube and does not count
                         (mean over the frames of the second half; persistent = in all of them)
  detached               of these, the micelles of which no molecule of the whole Me-contact
                         cluster comes closer than DETACH r_c to the dividing surface
  tails_in_water         fraction of the molecules whose tail centre (mean of the Me beads) lies
                         more than DEEP r_c below the nearer dividing surface (micelles, attached
                         or not, and folds of the layer into the water)
  tail_reach_nm          how far the outermost 5 % of the tail centres reach into the air (nm
                         above the dividing surface)
  tail_fwhm_nm           full width at half maximum of the Me profile of the interface molecules
  gibbs                  positions of the two dividing surfaces (water at half its bulk density)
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

IFACE = 3.0
DEEP = 2.0
DETACH = 1.0
MIC_MIN = 10
BIN = 0.5


def read_csv(path):
    head = open(path).readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {h: a[:, k] for k, h in enumerate(head)}


def gibbs(zw, lz, area, weight):
    """Dividing surfaces of the water slab (half bulk density), slab centre."""
    nb = int(np.ceil(lz / BIN))
    h, e = np.histogram(np.mod(zw, lz), bins=nb, range=(0, lz))
    rho = h * weight / (area * lz / nb)
    zc = np.arctan2(np.sin(zw / lz * 2 * np.pi).mean(), np.cos(zw / lz * 2 * np.pi).mean()) / (2 * np.pi) * lz % lz
    # profile centred on the slab
    z = (e[:-1] + e[1:]) / 2
    d = wrap(z - zc, lz)
    o = np.argsort(d)
    d, rho = d[o], rho[o]
    bulk = np.median(rho[np.abs(d) < 0.25 * lz])
    half = 0.5 * bulk
    # Only every `weight`-th water bead is stored, so single bins inside the slab can drop below half
    # the bulk density by chance. Smooth over 2.5 r_c and take the outermost crossing on each side
    # (seen from the slab centre), interpolated between the last wet and the first dry bin.
    k = max(1, int(round(2.5 / BIN)))
    rs = np.convolve(rho, np.ones(k) / k, mode="same")
    wet = np.nonzero(rs >= half)[0]
    if not len(wet):
        return zc, -0.5 * lz, 0.5 * lz, bulk

    def cross(i, j):
        if j < 0 or j >= len(d) or rs[i] == rs[j]:
            return float(d[i])
        return float(d[i] + (rs[i] - half) / (rs[i] - rs[j]) * (d[j] - d[i]))

    up = cross(wet.max(), wet.max() + 1)
    dn = cross(wet.min(), wet.min() - 1)
    return zc, dn, up, bulk



def mix_width(zw, lz, area, weight, zc):
    """10-90 % width of the water density profile (r_c), mean of both sides of the slab: about
    the smoothing length for a sharp interface, large where water, surfactant and air mix."""
    nb = int(np.ceil(lz / BIN))
    h, e = np.histogram(np.mod(zw, lz), bins=nb, range=(0, lz))
    rho = h * weight / (area * lz / nb)
    d = wrap((e[:-1] + e[1:]) / 2 - zc, lz)
    o = np.argsort(d)
    d, rho = d[o], rho[o]
    bulk = np.median(rho[np.abs(d) < 0.25 * lz])
    k = max(1, int(round(5.0 / BIN)))  # sparse water sample: smooth over 5 r_c
    rs = np.convolve(rho, np.ones(k) / k, mode="same")
    out = []
    for side in (d > 0, d < 0):
        idx = np.nonzero(side)[0]
        dd, rr = np.abs(d[idx]), rs[idx]
        hi, lo = dd[rr >= 0.9 * bulk], dd[rr >= 0.1 * bulk]
        if len(hi) and len(lo):
            out.append(lo.max() - hi.max())
    return float(np.mean(out)) if out else float("nan")

def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    rc, step_ns = meta["rc_angstrom"], meta["step_ns"]
    stride = meta["water_stride"]
    obs = read_csv(os.path.join(run, "observables.csv"))
    steps = obs["step"]
    half = steps > steps.max() / 2
    g = 0.5 * obs["lz"] * (obs["p_zz"] - obs["p_lat"])
    gam, sem = g[half].mean(), g[half].std() / np.sqrt(half.sum())
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    water = np.nonzero(tn == "H2O")[0]
    surf = np.nonzero(tr["tags"] == 9)[0]
    res = dict(run=run, gamma_raw=float(gam), gamma_sem=float(sem), rc=rc, step_ns=step_ns)
    box0 = tr["lbox"]
    area_nm2 = box0[0] * box0[1] * (rc / 10) ** 2
    res["area_nm2"] = float(area_nm2)
    if len(surf) == 0:
        res.update(n_per_interface=0, coverage=0.0, micelles=0.0, in_micelles=0.0, persistent_micelles=0, tail_fwhm_nm=np.nan)
        json.dump(res, open(os.path.join(run, "surf.json"), "w"), indent=1)
        return res
    mol = tr["mols"][surf]
    um, inv = np.unique(mol, return_inverse=True)
    nm = len(um)
    nbm = len(surf) // nm
    me = tn[surf] == "Me"
    frames = [f for f in range(tr["nf"]) if tr["frames"][f]["step"] > steps.max() / 2]
    cov, mic, inmic, fw, mic_sets, twat, reach, detn = [], [], [], [], [], [], [], []
    for f in frames:
        box = frame_box(tr, f)
        P = np.asarray(tr["frames"][f]["pos"], np.float64)
        zc, dn, up, bulk = gibbs(P[water, 2], box[2], box[0] * box[1], stride)
        S = P[surf].reshape(nm, nbm, 3)
        S = S[:, :1] + wrap(S - S[:, :1], box)
        com = np.mod(S.mean(1), box)
        dz = wrap(com[:, 2] - zc, box[2])
        # clusters by Me contacts
        mp = np.minimum(np.mod(P[surf[me]], box), np.nextafter(box, 0))
        mm = inv[me]
        pr = cKDTree(mp, boxsize=box).query_pairs(1.0, output_type="ndarray")
        a, b = mm[pr[:, 0]], mm[pr[:, 1]]
        k = a != b
        gph = coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(nm, nm))
        _, lab = connected_components(gph, directed=False)
        depth = np.minimum(up - dz, dz - dn)  # positive = inside the water slab
        # tail centres inside the water (micelles or folds) and out in the air
        T = S[:, me[:nbm]].mean(1)
        tz = wrap(T[:, 2] - zc, box[2])
        tdepth = np.minimum(up - tz, tz - dn)
        twat.append(np.mean(tdepth > DEEP))
        reach.append(-np.percentile(tdepth, 5) * rc / 10)
        # micelles under the layer: compact clusters of molecules with their tails in the water
        wet = tdepth > DEEP
        k2 = k & wet[a] & wet[b]
        _, lab2 = connected_components(coo_matrix((np.ones(k2.sum()), (a[k2], b[k2])), shape=(nm, nm)), directed=False)
        inm = np.zeros(nm, bool)
        sz = np.bincount(lab)
        shallow = np.full(sz.size, np.inf)
        np.minimum.at(shallow, lab, depth)
        nmic = ndet = 0
        for c in np.unique(lab2[wet]):
            memb = np.nonzero(wet & (lab2 == c))[0]
            if len(memb) < MIC_MIN:
                continue
            dxy = wrap(T[memb, :2] - T[memb[0], :2], box[:2])
            if (dxy.max(0) - dxy.min(0)).max() > 0.5 * box[0]:
                continue
            nmic += 1
            inm[memb] = True
            ndet += int(np.all(shallow[lab[memb]] > DETACH))
        at_if = (~inm) & ((np.abs(dz - up) < IFACE) | (np.abs(dz - dn) < IFACE))
        cov.append(at_if.sum() / 2 / area_nm2)
        mic.append(nmic)
        detn.append(ndet)
        inmic.append(inm.sum())
        mic_sets.append(inm)
        # Me profile of interface molecules, folded onto the upper interface
        zme = wrap(S[:, me[:nbm], 2] - zc, box[2])[at_if].ravel()
        zme = np.where(zme > 0, zme - up, dn - zme)
        h, e = np.histogram(zme, bins=60, range=(-5, 10))
        if h.max() > 0:
            above = e[:-1][h >= 0.5 * h.max()]
            fw.append((above.max() - above.min() + (e[1] - e[0])) * rc / 10)
    persistent = int(np.logical_and.reduce(mic_sets).sum()) if mic_sets else 0
    res.update(n_per_interface=nm // 2, coverage=float(np.mean(cov)), micelles=float(np.mean(mic)), in_micelles=float(np.mean(inmic)),
               persistent_in_micelles=persistent, tail_fwhm_nm=float(np.mean(fw)) if fw else np.nan, frames=len(frames),
               tails_in_water=float(np.mean(twat)), tail_reach_nm=float(np.mean(reach)), detached=float(np.mean(detn)),
               gibbs=[float(dn), float(up)], slab_nm=float((up - dn) * rc / 10))
    json.dump(res, open(os.path.join(run, "surf.json"), "w"), indent=1)
    return res


def detached_series(run):
    """Detached micelles in every stored frame (for the long runs): list of (time_us, micelles,
    molecules in them, 10-90 width of the water profile in nm); same cluster rule as in analyse()."""
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    water = np.nonzero(tn == "H2O")[0]
    surf = np.nonzero(tr["tags"] == 9)[0]
    um, inv = np.unique(tr["mols"][surf], return_inverse=True)
    nm, me = len(um), tn[surf] == "Me"
    nbm = len(surf) // nm
    out = []
    for f in range(tr["nf"]):
        box = frame_box(tr, f)
        P = np.asarray(tr["frames"][f]["pos"], np.float64)
        zc, dn, up, _ = gibbs(P[water, 2], box[2], box[0] * box[1], meta["water_stride"])
        S = P[surf].reshape(nm, nbm, 3)
        S = S[:, :1] + wrap(S - S[:, :1], box)
        dz = wrap(np.mod(S.mean(1), box)[:, 2] - zc, box[2])
        depth = np.minimum(up - dz, dz - dn)
        mp = np.minimum(np.mod(P[surf[me]], box), np.nextafter(box, 0))
        mm = inv[me]
        pr = cKDTree(mp, boxsize=box).query_pairs(1.0, output_type="ndarray")
        a, b = mm[pr[:, 0]], mm[pr[:, 1]]
        k = a != b
        _, lab = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(nm, nm)), directed=False)
        sz = np.bincount(lab)
        shallow = np.full(sz.size, np.inf)
        np.minimum.at(shallow, lab, depth)
        det = (sz >= MIC_MIN) & (shallow > DETACH)
        wid = mix_width(P[water, 2], box[2], box[0] * box[1], meta["water_stride"], zc) * meta["rc_angstrom"] / 10
        out.append((tr["frames"][f]["step"] * meta["step_ns"] / 1e3, int(det.sum()), int(sz[det].sum()), wid))
    return out


if __name__ == "__main__":
    for run in sys.argv[1:]:
        r = analyse(run)
        print(f"{run}: gamma {r['gamma_raw']:.3f} +- {r['gamma_sem']:.3f}, coverage {r['coverage']:.3f}/nm2, micelles {r['micelles']:.1f} "
              f"({r['in_micelles']:.0f} mol., persistent {r.get('persistent_in_micelles', 0)}), Me FWHM {r['tail_fwhm_nm']:.2f} nm, "
              f"tails in water {r.get('tails_in_water', 0):.2f}, reach into air {r.get('tail_reach_nm', 0):.1f} nm, detached {r.get('detached', 0):.1f}")
