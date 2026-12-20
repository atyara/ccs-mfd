"""Geometry and order of the lipid chains of a membrane run, for any decomposition of the chains.

usage: python tools/chain_order.py <run dir> [...] [--table]     (reads traj.bin, last half of the frames)

A chain is the ester bead MeAc and the alkyl beads (Et, Pr, Bu) that follow it in the molecule.
Written to <run>/chain_order.json:
  r12, r13, r14     distances of alkyl beads of the main type along a chain (mean, sd) in A, next to
                    the real chain (data/ris_ref_310.json from tools/ris_chain.py)
  area              box area per lipid of a leaflet, A^2 (mean and sd over the frames)
  d_chain           full width at half maximum of the density of the chain beads along z, A
  d_pp              distance of the mean phosphate planes (DMPN beads), A
  s_bond, s_13, s_ee   order (3 cos^2 - 1) / 2 against z of the vectors between bonded alkyl beads,
                    next-but-one alkyl beads (the measure of sec:t-chain) and first to last alkyl bead
  tilt, tilt_coll   mean angle of the first-to-last vector to z, and the angle of the mean
                    direction of a leaflet to z (collective tilt), degrees
  psi6              |mean exp(6 i phi)| over the six nearest chains of a chain in its leaflet
                    (chain centres in the plane); psi6_global: modulus of its mean over a leaflet
  d_lat             lateral diffusion of the lipids (DMPN bead, drift of the leaflet removed) in
                    A^2 per ns of the time convention of the run
  v_carbon          volume per chain carbon in the middle of the membrane (|z| < 3 A), A^3
  undul             sd of the height of the midplane over cells of about 25 A (all heights are taken
                    relative to this local midplane); area_factor: true over projected area from
                    the slopes of that grid; water_mid: water beads per 1000 A^3 within 4 A of the
                    midplane (runs with --water-stride 1)
  kT (mean, max of observables.csv, last half), exchange between the leaflets (summary.json)
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

CARBONS = {"Et": 2, "Pr": 3, "Bu": 4}


def p2(v):
    return 1.5 * v[:, 2] ** 2 / (v ** 2).sum(1) - 0.5


def fwhm(z, h):
    half = 0.5 * h.max()
    above = np.flatnonzero(h >= half)
    lo, hi = above[0], above[-1]

    def edge(i, j):                      # crossing between bins i (below half) and j (above)
        if i < 0 or i >= len(h):
            return z[j]
        return z[i] + (half - h[i]) / (h[j] - h[i]) * (z[j] - z[i])
    return edge(hi + 1, hi) - edge(lo - 1, lo)


def analyse(run, ref):
    with open(os.path.join(run, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    summ = {}
    if os.path.exists(os.path.join(run, "summary.json")):
        with open(os.path.join(run, "summary.json"), encoding="utf-8") as fh:
            summ = json.load(fh)
    rc, names = meta["rc_angstrom"], meta["types"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    ty, mol, ids = tr["types"].astype(int), tr["mols"].astype(np.int64), tr["ids"].astype(np.int64)
    alk_types = {names.index(x): x for x in CARBONS if x in names}
    is_alk = np.isin(ty, list(alk_types))
    meac = names.index("MeAc")
    head = names.index("DMPN")
    idx = np.flatnonzero(is_alk)
    brk = np.flatnonzero((np.diff(ids[idx]) != 1) | (np.diff(mol[idx]) != 0)) + 1
    chains = [c for c in np.split(idx, brk) if len(c) >= 3 and c[0] > 0 and ty[c[0] - 1] == meac and mol[c[0] - 1] == mol[c[0]]]
    if not chains or tr["nf"] < 4:
        raise ValueError("%s: no chains or too few frames" % run)
    nc = len(chains)
    first = np.array([c[0] for c in chains])
    last = np.array([c[-1] for c in chains])
    cmol = mol[first]
    lip_ids, lip_of_chain = np.unique(cmol, return_inverse=True)
    nlip = len(lip_ids)
    hidx = np.flatnonzero(ty == head)
    hidx = hidx[np.argsort(mol[hidx])]
    hidx = hidx[np.isin(mol[hidx], lip_ids)]
    assert len(hidx) == nlip and (mol[hidx] == lip_ids).all(), "one DMPN bead per lipid expected"
    # main alkyl type and pairs of it at separations 1, 2, 3 (all beads between of the same type)
    main = max(alk_types, key=lambda t: int((ty[idx] == t).sum()))
    unit = alk_types[main]
    pairs = {}
    for sep in (1, 2, 3):
        pr = [np.column_stack((c[:-sep], c[sep:])) for c in chains if len(c) > sep]
        pr = np.concatenate(pr) if pr else np.zeros((0, 2), dtype=int)
        ok = np.ones(len(pr), dtype=bool)
        for s in range(sep + 1):
            ok &= ty[pr[:, 0] + s] == main
        pairs[sep] = pr[ok]
    bonds = np.concatenate([np.column_stack((c[:-1], c[1:])) for c in chains])
    nb13 = np.concatenate([np.column_stack((c[:-2], c[2:])) for c in chains])
    all_chain = np.concatenate([np.concatenate(([c[0] - 1], c)) for c in chains])
    carbons = np.array([CARBONS[alk_types[t]] for t in ty[idx]], dtype=float)
    nf = tr["nf"]
    frames = list(range(nf // 2, nf))
    acc = {k: [] for k in ("r12", "r13", "r14", "s_bond", "s_13", "s_ee", "tilt", "tilt_coll", "psi6", "psi6_global", "area", "d_pp", "nn", "undul", "area_factor", "water_mid")}
    wat = np.flatnonzero(ty == names.index("H2O")) if "H2O" in names and meta.get("water_stride", 1) == 1 else None
    zbin = np.arange(-40.0, 40.0001, 1.0)
    zc = 0.5 * (zbin[1:] + zbin[:-1])
    prof_chain, prof_carbon = np.zeros(len(zc)), np.zeros(len(zc))
    area_sum = 0.0
    frac_prev, unw, disp = None, None, []
    for f in frames:
        P = np.asarray(tr["frames"][f]["pos"], dtype=np.float64)
        box = frame_box(tr, f)

        def mi(v):
            return v - box * np.round(v / box)
        for sep in (1, 2, 3):
            if len(pairs[sep]):
                v = mi(P[pairs[sep][:, 1]] - P[pairs[sep][:, 0]])
                acc["r1%d" % (sep + 1)].append(np.sqrt((v ** 2).sum(1)) * rc)
        acc["s_bond"].append(p2(mi(P[bonds[:, 1]] - P[bonds[:, 0]])).mean())
        acc["s_13"].append(p2(mi(P[nb13[:, 1]] - P[nb13[:, 0]])).mean())
        ee = mi(P[first] - P[last])                       # from the chain end towards the head
        acc["s_ee"].append(p2(ee).mean())
        eu = ee / np.linalg.norm(ee, axis=1)[:, None]
        # membrane centre along z: circular mean of the chain beads, then the local midplane on a
        # grid of cells of about 25 A (the membrane undulates): heights relative to it
        ang = P[all_chain, 2] / box[2] * 2 * np.pi
        z0 = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) * box[2]) % box[2]
        g = max(2, int(round(box[0] * rc / 25.0)))

        def cell(q):
            ix = np.minimum((np.mod(q[:, 0], box[0]) / box[0] * g).astype(int), g - 1)
            iy = np.minimum((np.mod(q[:, 1], box[1]) / box[1] * g).astype(int), g - 1)
            return ix * g + iy
        zc_all = P[all_chain, 2] - z0
        zc_all -= box[2] * np.round(zc_all / box[2])
        cc = cell(P[all_chain])
        cnt = np.bincount(cc, minlength=g * g)
        mid = np.bincount(cc, weights=zc_all, minlength=g * g) / np.maximum(cnt, 1)
        mid[cnt == 0] = mid[cnt > 0].mean()
        hgrid = mid.reshape(g, g) * rc
        acc["undul"].append(hgrid.std())
        dx = box[0] * rc / g
        gx = (np.roll(hgrid, -1, 0) - hgrid) / dx
        gy = (np.roll(hgrid, -1, 1) - hgrid) / dx
        acc["area_factor"].append(np.sqrt(1.0 + gx ** 2 + gy ** 2).mean())

        def height(sel):                      # A, relative to the local midplane
            d = P[sel, 2] - z0
            d -= box[2] * np.round(d / box[2])
            return (d - mid[cell(P[sel])]) * rc
        zh = height(hidx) / rc
        up_l = zh > 0
        up = up_l[lip_of_chain]
        acc["tilt"].append(np.degrees(np.arccos(np.clip(np.abs(eu[:, 2]), 0, 1))).mean())
        acc["d_pp"].append((zh[up_l].mean() - zh[~up_l].mean()) * rc)
        area = box[0] * box[1] * rc * rc
        acc["area"].append(area / (0.5 * nlip))
        area_sum += area
        # chain centres in the plane
        cen = np.empty((nc, 2))
        for i, c in enumerate(chains):
            d = P[c] - P[c[0]]
            d -= box * np.round(d / box)
            cen[i] = (P[c[0]] + d.mean(0))[:2]
        tc, p6, p6g, nn = [], [], [], []
        for side in (up, ~up):
            if side.sum() < 8:
                continue
            m = eu[side].mean(0)
            tc.append(np.degrees(np.arctan2(np.hypot(m[0], m[1]), abs(m[2]))))
            xy = np.mod(cen[side], box[:2])
            xy[xy >= box[:2]] = 0.0
            tree = cKDTree(xy, boxsize=box[:2])
            dist, nb = tree.query(xy, k=7)
            d = xy[nb[:, 1:]] - xy[:, None, :]
            d -= box[:2] * np.round(d / box[:2])
            loc = np.exp(6j * np.arctan2(d[..., 1], d[..., 0])).mean(1)
            p6.append(np.abs(loc).mean())
            p6g.append(abs(loc.mean()))
            nn.append(dist[:, 1].mean() * rc)
        acc["tilt_coll"].append(np.mean(tc))
        acc["psi6"].append(np.mean(p6))
        acc["psi6_global"].append(np.mean(p6g))
        acc["nn"].append(np.mean(nn))
        # profiles relative to the centre
        prof_chain += np.histogram(height(all_chain), zbin)[0]
        prof_carbon += np.histogram(height(idx), zbin, weights=carbons)[0]
        if wat is not None:
            acc["water_mid"].append((np.abs(height(wat)) < 4.0).sum() / (8.0 * area) * 1000.0)
        # lateral displacement of the heads in fractional coordinates
        frac = P[hidx, :2] / box[:2]
        if frac_prev is not None:
            dfr = frac - frac_prev
            dfr -= np.round(dfr)
            step = dfr * box[:2] * rc
            for side in (up_l, ~up_l):
                step[side] -= step[side].mean(0)
            unw = unw + step
            disp.append(unw.copy())
        else:
            unw = np.zeros((nlip, 2))
            disp.append(unw.copy())
        frac_prev = frac
    res = {"run": run, "unit": unit, "lipids": int(nlip), "chains": int(nc), "frames": len(frames)}
    for k in ("r12", "r13", "r14"):
        if acc[k]:
            x = np.concatenate(acc[k])
            res[k] = [float(x.mean()), float(x.std())]
            if ref and unit in ref.get("r14", {}):
                res[k + "_real"] = ref["r14"][unit][k]
    for k in ("s_bond", "s_13", "s_ee", "tilt", "tilt_coll", "psi6", "psi6_global", "d_pp", "nn", "undul", "area_factor", "water_mid"):
        res[k] = float(np.mean(acc[k])) if acc[k] else float("nan")
    res["area"] = [float(np.mean(acc["area"])), float(np.std(acc["area"]))]
    half = len(acc["area"]) // 2
    res["area_drift"] = float(np.mean(acc["area"][half:]) - np.mean(acc["area"][:half]))
    res["d_chain"] = float(fwhm(zc, prof_chain))
    mid = np.abs(zc) < 3.0
    dens = prof_carbon[mid].sum() / (area_sum * 6.0)          # carbons per A^3 (bins of 1 A, 6 bins)
    res["v_carbon"] = float(1.0 / dens) if dens > 0 else float("nan")
    res["v_carbon_min"] = float(area_sum / prof_carbon.max())
    # diffusion: mean squared displacement over lags up to a third of the window
    disp = np.array(disp)
    lags = np.arange(1, max(2, len(disp) // 3))
    msd = np.array([((disp[l:] - disp[:-l]) ** 2).sum(2).mean() for l in lags])
    t_ns = lags * meta["frame_every"] * meta["step_ns"]
    res["d_lat"] = float(np.polyfit(t_ns, msd, 1)[0] / 4.0) if len(lags) > 1 else float(msd[0] / (4 * t_ns[0]))
    res["msd_first_lag_A2"] = float(msd[0])
    obs = np.genfromtxt(os.path.join(run, "observables.csv"), delimiter=",", names=True)
    h = len(obs) // 2
    res["kT"] = [float(obs["kT"][h:].mean()), float(obs["kT"].max())]
    res["u_cons"] = float(obs["u_cons"][h:].mean())
    res["u_bond"] = float(obs["u_bond"][h:].mean())
    res["p_lat_minus_p_zz"] = float((obs["p_lat"][h:] - obs["p_zz"][h:]).mean())
    for k in ("hydrophobic_thickness_A", "head_head_A", "area_per_lipid_leaflet_A2", "flipflop_other_leaflet", "flipflop_transitions", "final_aggregates", "steps"):
        if k in summ:
            res[k] = summ[k]
    with open(os.path.join(run, "chain_order.json"), "w", encoding="ascii") as fh:
        json.dump(res, fh, indent=1)
    return res


def row(r):
    def d(k):
        return "%5.2f" % r[k][0] if k in r else "    -"
    return "%-26s %-2s %s %s %s | %6.1f %5.1f %5.1f %5.1f | %6.3f %6.3f %6.3f | %4.1f %4.1f %5.3f %5.3f | %7.2f %5.1f %3s %5.3f | %4.1f %5.3f %5.2f" % (
        os.path.basename(os.path.normpath(r["run"])), r["unit"], d("r12"), d("r13"), d("r14"), r["area"][0], r["d_chain"], r.get("head_head_A") or float("nan"), r["d_pp"],
        r["s_bond"], r["s_13"], r["s_ee"], r["tilt"], r["tilt_coll"], r["psi6"], r["psi6_global"], r["d_lat"], r["v_carbon"], r.get("flipflop_other_leaflet", "-"), r["kT"][0], r["undul"], r["area_factor"], r["water_mid"])


HEAD = "%-26s %-2s %5s %5s %5s | %6s %5s %5s %5s | %6s %6s %6s | %4s %4s %5s %5s | %7s %5s %3s %5s | %4s %5s %5s" % (
    "run", "", "r12", "r13", "r14", "area", "d_ch", "d_HH", "d_PP", "S_bond", "S_13", "S_ee", "tilt", "coll", "psi6", "glob", "D_lat", "v_C", "ex", "kT", "und", "A_f", "w_mid")

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    refp = os.path.join(here, "..", "data", "ris_ref_310.json")
    ref = json.load(open(refp, encoding="ascii")) if os.path.exists(refp) else None
    print(HEAD)
    for run in [a for a in sys.argv[1:] if not a.startswith("--")]:
        try:
            print(row(analyse(run, ref)))
        except Exception as e:                                # a run that did not finish
            print("%-26s failed: %s" % (run, e))
