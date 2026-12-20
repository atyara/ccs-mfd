"""Analysis of the experiments of 2026-12-10 (runs/x1 ... runs/x6); one subcommand per experiment.

usage: python tools/x_analysis.py soap      <run dir> ...   fatty acid at a fixed charge fraction (x1)
       python tools/x_analysis.py imbalance <run dir> ...   membrane with a charge imbalance (x2)
       python tools/x_analysis.py drop      <run dir> ...   oil drop on a surface (x5)
       python tools/x_analysis.py sheet     <run dir> ...   mixed bilayer lipid + detergent (x4)
       python tools/x_analysis.py peptide   <run dir> ...   peptides on a membrane (x3)
       python tools/x_analysis.py dock      <run dir> ...   vesicle below a membrane (x6)

Each writes <run>/x.json and prints one line. Lengths in r_c unless the key says A or nm.
"""
import json
import os
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap, circ_mean  # noqa: E402
from result_json import json_values  # noqa: E402

TAILS = ("Et", "Pr", "CisButene", "MeAc", "Me", "Bu")


def read_final(path):
    b = open(path, "rb").read()
    assert b[:8] == b"MFDFIN01", path
    n = struct.unpack_from("<I", b, 8)[0]
    lbox = np.frombuffer(b, "<f4", 3, 20).astype(np.float64)
    off = 32
    types = np.frombuffer(b, "u1", n, off)
    tags = np.frombuffer(b, "u1", n, off + n)
    pos = np.frombuffer(b, "<f4", 3 * n, off + 2 * n).reshape(n, 3).astype(np.float64)
    return dict(n=n, lbox=lbox, types=types, tags=tags, pos=pos)


def meta_of(run):
    return json.load(open(os.path.join(run, "meta.json")))


def csv_cols(path):
    head = open(path).readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {h: a[:, k] for k, h in enumerate(head)}


def neighbours(pos, lbox, a_idx, b_idx, r):
    """Number of beads of b within r of every bead of a (periodic)."""
    if len(a_idx) == 0 or len(b_idx) == 0:
        return np.zeros(len(a_idx), int)
    box = lbox.copy()
    tb = cKDTree(np.mod(pos[b_idx], np.nextafter(box, 0)), boxsize=box)
    return np.array([len(x) for x in tb.query_ball_point(np.mod(pos[a_idx], np.nextafter(box, 0)), r)])


def save(run, d):
    with open(os.path.join(run, "x.json"), "w", encoding="utf-8") as fh:
        json.dump(json_values(d), fh, indent=1, default=float, allow_nan=False)


# ------------------------------------------------------------------------------- x1: fatty acid
def soap(run):
    import morph_analysis as ma
    meta = meta_of(run)
    names = list(meta["types"])
    tr = open_traj(os.path.join(run, "traj.bin"))
    frames = sorted(set(list(range(0, tr["nf"], 10)) + [tr["nf"] - 1]))
    rows = ma.analyse(run, frames)
    last = rows[-1]
    fin = read_final(os.path.join(run, "final.bin"))
    tn = np.array(names)[fin["types"]]
    water = np.nonzero(tn == "H2O")[0]
    out = dict(title=meta["title"], rc_A=meta["rc_angstrom"], n_agg=last["n_agg"], largest=last["largest"], largest_kind=last["largest_kind"],
               cavity=last["cavity"], n_micelle=last["n_micelle"], n_liposome=last["n_liposome"], asph=last["asph"], rg_A=last["rg_A"],
               kinds=last["kinds"], series=[dict(t_us=r["time_us"], n_agg=r["n_agg"], largest=r["largest"], kind=r["largest_kind"]) for r in rows])
    sizes = sorted((int(k.split(":")[1]) for k in last["kinds"].split(";") if k), reverse=True)
    n_mol = len(np.unique(tr["mols"][np.isin(tr["tags"], ma.LIPID_TAGS)]))
    out["n_molecules"] = n_mol
    out["sizes"] = sizes
    out["free_fraction"] = 1.0 - sum(sizes) / n_mol
    out["mean_size"] = float(np.mean(sizes)) if sizes else 0.0
    bulk = 4.0 / 3.0 * np.pi * 3.0
    for head in ("HAc", "HAcN"):
        idx = np.nonzero(tn == head)[0]
        if len(idx):
            nw = neighbours(fin["pos"], fin["lbox"], idx, water, 1.0)
            out[head + "_water"] = float(nw.mean() / bulk)
            out[head + "_buried"] = float((nw < 0.15 * bulk).mean())
    an = np.nonzero(tn == "HAcN")[0]
    na = np.nonzero(tn == "NaW")[0]
    if len(an) and len(na):
        out["na_bound"] = float((neighbours(fin["pos"], fin["lbox"], na, an, 1.5) > 0).mean())
    save(run, out)
    print("%s: %d aggregates, largest %d (%s, cavity %d), mean size %.0f, free %.2f; water around HAc %.2f (buried %.2f), around HAcN %.2f; Na bound %.2f" % (
        run, out["n_agg"], out["largest"], out["largest_kind"], out["cavity"], out["mean_size"], out["free_fraction"],
        out.get("HAc_water", np.nan), out.get("HAc_buried", np.nan), out.get("HAcN_water", np.nan), out.get("na_bound", np.nan)))


# --------------------------------------------------------------------------- x2: charge imbalance
def imbalance(run):
    meta = meta_of(run)
    names = np.array(meta["types"])
    rc = meta["rc_angstrom"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    lbox = tr["lbox"]
    cat, an = tn == "NaW", tn == "ClW"
    tails = np.isin(tn, TAILS)
    wat = tn == "H2O"
    series = []
    ion_idx = np.nonzero(cat | an)[0]
    committed = None          # side of every ion, changed only once it is 2.5 r_c beyond the mid-plane
    crossings = []
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        p = np.asarray(fr["pos"], np.float64)
        zc = p[tails, 2].mean()
        # local mid-plane: mean height of the tail beads on a lateral grid (the membrane undulates)
        ng = 10
        ix = np.clip((p[:, 0] / lbox[0] * ng).astype(int), 0, ng - 1) * ng + np.clip((p[:, 1] / lbox[1] * ng).astype(int), 0, ng - 1)
        cnt = np.bincount(ix[tails], minlength=ng * ng)
        zloc = np.where(cnt > 5, np.bincount(ix[tails], weights=p[tails, 2], minlength=ng * ng) / np.maximum(cnt, 1), zc)
        dzl = p[:, 2] - zloc[ix]
        di = dzl[ion_idx]
        if committed is None:
            committed = np.sign(di)
        flip = (np.abs(di) > 2.5) & (np.sign(di) != committed)
        for k in np.nonzero(flip)[0]:
            crossings.append(dict(frame=f, t_us=float(fr["step"]) * meta["step_ns"] * 1e-3, x=float(p[ion_idx[k], 0]), y=float(p[ion_idx[k], 1]),
                                  ion=str(tn[ion_idx[k]]), up=bool(di[k] > 0)))
        committed[flip] = np.sign(di[flip])
        up_c, lo_c = int((dzl[cat] > 0).sum()), int((dzl[cat] < 0).sum())
        up_a, lo_a = int((dzl[an] > 0).sum()), int((dzl[an] < 0).sum())
        # ions and stored water beads inside the hydrophobic core (within 1 r_c of the local mid-plane)
        core = lambda m: int((np.abs(dzl[m]) < 1.0).sum())
        series.append(dict(step=int(fr["step"]), t_us=float(fr["step"]) * meta["step_ns"] * 1e-3, q_up=up_c - up_a, q_lo=lo_c - lo_a,
                           cat_up=up_c, an_up=up_a, ions_core=core(cat | an), water_core=core(wat), z_mid=float(zc), tail_sd=float(p[tails, 2].std()),
                           rough=float(zloc.std())))
    # charge profile of the last third and the potential it gives in a medium of uniform permittivity
    nb = 200
    dz = lbox[2] / nb
    q_of_type = {"NaW": 1, "ClW": -1, "TriMeNP": 1, "TriMeNH2P": 1, "DMPN": -1}
    q = np.array([q_of_type.get(n, 0) for n in names])[tr["types"]]
    rho = np.zeros(nb)
    f0 = 2 * tr["nf"] // 3
    for f in range(f0, tr["nf"]):
        p = np.asarray(tr["frames"][f]["pos"], np.float64)
        sel = q != 0
        rho += np.bincount(np.clip((p[sel, 2] / dz).astype(int), 0, nb - 1), weights=q[sel], minlength=nb)
    area = lbox[0] * lbox[1]
    rho /= (tr["nf"] - f0) * area * dz                      # e per r_c^3
    # d2(phi)/dz2 = -4 pi l_B rho  (phi in kT/e, lengths in r_c), E = 0 at the lower wall
    t_k = 310.0
    eps_w = 87.740 - 0.40008 * (t_k - 273.15) + 9.398e-4 * (t_k - 273.15) ** 2 - 1.410e-6 * (t_k - 273.15) ** 3
    lb = 167100.2 / (t_k * eps_w) / rc
    e_field = 4 * np.pi * lb * np.cumsum(rho) * dz
    phi = -np.cumsum(e_field) * dz
    z = (np.arange(nb) + 0.5) * dz
    zc = series[-1]["z_mid"]
    dv = float(phi[z > zc + 8].mean() - phi[z < zc - 8].mean()) if (z > zc + 8).any() else float("nan")
    mem = csv_cols(os.path.join(run, "membrane.csv"))
    # charge carried across: a cation going down or an anion going up lowers the imbalance
    carried = sum(1 if (c["ion"] == "NaW") != c["up"] else -1 for c in crossings)
    # events: crossings no more than 5 frames apart; the pore position is that of the largest event
    events, pore = [], None
    for c in crossings:
        if events and c["frame"] - events[-1][-1]["frame"] <= 5:
            events[-1].append(c)
        else:
            events.append([c])
    ev_out = []
    for ev in events:
        xy = []
        for k, key in enumerate("xy"):
            ang = np.array([c[key] for c in ev]) / lbox[k] * 2 * np.pi
            xy.append(float(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) * lbox[k] % lbox[k]))
        ev_out.append(dict(n=len(ev), t0_us=ev[0]["t_us"], t1_us=ev[-1]["t_us"], frame0=ev[0]["frame"], frame1=ev[-1]["frame"], xy=xy))
    big = [e for e in ev_out if e["n"] >= 5]
    if big:
        pore = max(big, key=lambda e: e["n"])["xy"]
    out = dict(title=meta["title"], rc_A=rc, area_nm2=area * rc * rc / 100, series=series, crossings=crossings, carried=carried, events=ev_out, pore_xy=pore, lbox=[float(v) for v in lbox], q_up_start=series[0]["q_up"], q_up_end=series[-1]["q_up"],
               hole_max=float(mem["hole_fraction"].max()), hole_end=float(mem["hole_fraction"][-1]), dv_model_kT=dv, dv_model_V=dv * 0.02671,
               ions_core_mean=float(np.mean([s["ions_core"] for s in series[len(series) // 2:]])),
               profile=dict(z_A=(z * rc).round(2).tolist(), rho=rho.round(6).tolist(), phi_kT=phi.round(4).tolist()))
    save(run, out)
    print("   %d crossings (net charge carried %d); events: %s" % (len(crossings), carried, "; ".join(
        "%d ions at %.2f-%.2f us near (%.0f, %.0f)" % (e["n"], e["t0_us"], e["t1_us"], e["xy"][0], e["xy"][1]) for e in ev_out if e["n"] >= 3) or "none"))
    print("%s: net charge above the membrane %+d -> %+d, largest hole fraction %.3f (end %.3f), ions in the core %.2f per frame, potential step %.2f kT/e = %.3f V (uniform permittivity of water)" % (
        run, out["q_up_start"], out["q_up_end"], out["hole_max"], out["hole_end"], out["ions_core_mean"], dv, dv * 0.02671))


# ------------------------------------------------------------------------------- x5: oil drop
def cap_fit(r, z, z0):
    """Spherical cap through the half-density contour points (r, z): centre height and radius."""
    # (r^2 + (z - zc)^2 = R^2) -> linear least squares in (zc, R^2 - zc^2)
    a = np.stack([2 * z, np.ones_like(z)], 1)
    b = r * r + z * z
    (zc, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    rad = np.sqrt(max(c + zc * zc, 1e-9))
    cos_t = np.clip((z0 - zc) / rad, -1, 1)
    # contact angle through the oil: angle between the surface and the cap at the contact line
    return float(zc), float(rad), float(np.degrees(np.arccos(cos_t)))


def drop(run):
    meta = meta_of(run)
    names = np.array(meta["types"])
    rc = meta["rc_angstrom"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    lbox = tr["lbox"]
    oil = tr["tags"] == 7
    soap_b = tr["tags"] == 9
    z0 = 0.2 + 0.6934 + 0.4
    series = []
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        p = np.asarray(fr["pos"], np.float64)
        po = p[oil]
        # drop axis: circular mean of the oil in x and y
        c = []
        for k in range(2):
            a = po[:, k] / lbox[k] * 2 * np.pi
            c.append(np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi) * lbox[k] % lbox[k])
        d = wrap(po[:, :2] - np.array(c), lbox[:2])
        r = np.hypot(d[:, 0], d[:, 1])
        # density on an (r, z) grid, half-density contour
        nr, nz, dr = 30, 40, 0.75
        h, _, _ = np.histogram2d(r, po[:, 2], bins=[nr, nz], range=[[0, nr * dr], [0, nz * dr]])
        vol = np.pi * ((np.arange(nr) + 1) ** 2 - np.arange(nr) ** 2) * dr * dr * dr
        dens = h / vol[:, None]
        pts = []
        zz = (np.arange(nz) + 0.5) * dr
        rr = (np.arange(nr) + 0.5) * dr
        for i in range(nr):          # upper edge along z in every radial bin
            col = dens[i]
            if col.max() > 1.5:
                j = np.nonzero(col > 1.5)[0].max()
                if zz[j] > z0 + 1.0:
                    pts.append((rr[i], zz[j] + 0.5 * dr))
        height = float(np.percentile(po[:, 2], 99.5) - z0)
        base = float(np.sqrt(((r[po[:, 2] < z0 + 1.0]) ** 2).mean() * 2)) if (po[:, 2] < z0 + 1.0).sum() > 20 else 0.0
        theta = float("nan")
        if len(pts) >= 5:
            pr, pz = np.array(pts).T
            _, _, theta = cap_fit(pr, pz, z0)
        wall_contact = float((po[:, 2] < z0 + 1.0).mean())
        series.append(dict(step=int(fr["step"]), t_us=float(fr["step"]) * meta["step_ns"] * 1e-3, height=height, base=base, theta=theta,
                           z_com=float(po[:, 2].mean() - z0), wall_contact=wall_contact))
    fin = read_final(os.path.join(run, "final.bin"))
    out = dict(title=meta["title"], rc_A=rc, series=series)
    half = series[len(series) // 2:]
    for k in ("height", "base", "theta", "z_com", "wall_contact"):
        out[k] = float(np.nanmean([s[k] for s in half]))
    # where the amphiphile ends up (final frame): head beads near the wall, at the drop, free in the water
    if soap_b.any():
        p = np.asarray(tr["frames"][tr["nf"] - 1]["pos"], np.float64)
        heads = soap_b & np.isin(tn, ("HAc", "HAcN"))
        tails_s = soap_b & np.isin(tn, TAILS)
        n_oil = neighbours(p, lbox, np.nonzero(tails_s)[0], np.nonzero(oil)[0], 1.0)
        mol = tr["mols"][tails_s]
        um, inv = np.unique(mol, return_inverse=True)
        oil_c = np.bincount(inv, weights=n_oil) / np.bincount(inv)
        zt = np.bincount(inv, weights=p[tails_s, 2]) / np.bincount(inv)
        at_drop = oil_c > 2.0
        at_wall = (~at_drop) & (zt < z0 + 2.0)
        out.update(soap_at_drop=float(at_drop.mean()), soap_at_wall=float(at_wall.mean()), soap_free=float((~at_drop & ~at_wall).mean()), n_soap=int(len(um)),
                   head_z_mean=float(p[heads, 2].mean()))
    save(run, out)
    print("%s: contact angle through the oil %.0f deg, height %.1f, base radius %.1f, share of oil beads at the surface %.3f%s" % (
        run, out["theta"], out["height"], out["base"], out["wall_contact"],
        "; amphiphile at the drop %.2f, at the bare surface %.2f, in the water %.2f" % (out["soap_at_drop"], out["soap_at_wall"], out["soap_free"]) if "n_soap" in out else ""))


# --------------------------------------------------------------------- x4: lipid + detergent sheet
def sheet(run):
    import morph_analysis as ma
    ma.LIPID_TAGS = (1, 2, 3, 4, 5, 7, 9)      # the detergent that comes from the water counts as well
    meta = meta_of(run)
    tr = open_traj(os.path.join(run, "traj.bin"))
    frames = sorted(set(list(range(0, tr["nf"], 10)) + [tr["nf"] - 1]))
    rows = ma.analyse(run, frames)
    last = rows[-1]
    mem = csv_cols(os.path.join(run, "membrane.csv"))
    obs = csv_cols(os.path.join(run, "observables.csv"))
    out = dict(title=meta["title"], rc_A=meta["rc_angstrom"], n_agg=last["n_agg"], largest=last["largest"], largest_kind=last["largest_kind"], hole=last["hole"],
               kinds=last["kinds"], hole_max=float(mem["hole_fraction"].max()), hole_end=float(mem["hole_fraction"][-1]),
               lx_start=float(obs["lx"][0]), lx_end=float(obs["lx"][-1]), lz_end=float(obs["lz"][-1]),
               series=[dict(t_us=r["time_us"], n_agg=r["n_agg"], largest=r["largest"], kind=r["largest_kind"], hole=r["hole"]) for r in rows])
    n_mol = len(np.unique(tr["mols"][np.isin(tr["tags"], ma.LIPID_TAGS)]))
    out["n_molecules"] = n_mol
    out["area_per_molecule_A2"] = 2 * out["lx_end"] ** 2 * meta["rc_angstrom"] ** 2 / n_mol
    save(run, out)
    print("%s: %d aggregates, largest %d (%s, hole fraction %.3f), box %.1f -> %.1f r_c wide, %.1f A^2 per molecule and leaflet | %s" % (
        run, out["n_agg"], out["largest"], out["largest_kind"], out["hole"], out["lx_start"], out["lx_end"], out["area_per_molecule_A2"], out["kinds"][:120]))


# ------------------------------------------------------------------------- x3: peptides on a membrane
def peptide(run):
    meta = meta_of(run)
    names = np.array(meta["types"])
    rc = meta["rc_angstrom"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    pep = tr["tags"] == 8
    lip = np.isin(tr["tags"], (1, 2))
    tails = lip & np.isin(tn, TAILS)
    phos = lip & (tn == "DMPN")
    wat = tn == "H2O"
    mols = tr["mols"]
    pm, inv = np.unique(mols[pep], return_inverse=True)
    series = []
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        lbox = frame_box(tr, f)
        p = np.asarray(fr["pos"], np.float64)
        # membrane mid-plane (circular mean in z of the tail beads)
        a = p[tails, 2] / lbox[2] * 2 * np.pi
        zc = np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi) * lbox[2] % lbox[2]
        dz = wrap(p[:, 2] - zc, lbox[2])
        # heights relative to the local mid-plane (the membrane undulates): mean tail height on a lateral grid
        ng = 10
        ix = np.clip((p[:, 0] % lbox[0] / lbox[0] * ng).astype(int), 0, ng - 1) * ng + np.clip((p[:, 1] % lbox[1] / lbox[1] * ng).astype(int), 0, ng - 1)
        cnt = np.bincount(ix[tails], minlength=ng * ng)
        zloc = np.where(cnt > 5, np.bincount(ix[tails], weights=dz[tails], minlength=ng * ng) / np.maximum(cnt, 1), 0.0)
        dz = dz - zloc[ix]
        zp = np.abs(dz[phos]).mean()                       # phosphate plane
        com = np.bincount(inv, weights=dz[pep]) / np.bincount(inv)
        dmin = np.minimum.reduceat(np.abs(dz[pep])[np.argsort(inv, kind="stable")], np.searchsorted(np.sort(inv), np.arange(len(pm))))
        bound = np.abs(com) < zp + 2.0
        inserted = np.abs(com) < zp                         # centre of mass at or below the phosphate plane
        deep = dmin < 1.0                                   # a bead within 1 r_c of the mid-plane
        series.append(dict(step=int(fr["step"]), t_us=float(fr["step"]) * meta["step_ns"] * 1e-3, bound=int(bound.sum()), inserted=int(inserted.sum()),
                           spanning=int(deep.sum()), water_core=int((np.abs(dz[wat]) < 1.0).sum()), z_phos=float(zp),
                           upper=int((bound & (com > 0)).sum()), lower=int((bound & (com < 0)).sum())))
    mem = csv_cols(os.path.join(run, "membrane.csv"))
    half = series[len(series) // 2:]
    out = dict(title=meta["title"], rc_A=rc, n_pep=int(len(pm)), series=series, hole_max=float(mem["hole_fraction"].max()), hole_end=float(mem["hole_fraction"][-1]))
    for k in ("bound", "inserted", "spanning", "water_core", "upper", "lower"):
        out[k] = float(np.mean([s[k] for s in half]))
    # time until half of the peptides are bound
    t_half = next((s["t_us"] for s in series if s["bound"] >= 0.5 * len(pm)), None)
    out["t_half_bound_us"] = t_half
    save(run, out)
    half_time = "half binding not reached" if t_half is None else f"half bound after {t_half:.2f} us"
    print("%s: of %d peptides bound %.1f (above %.1f, below %.1f), below the phosphates %.1f, reaching the mid-plane %.1f; %s; hole fraction max %.3f, water beads at the mid-plane %.1f (stored subset)" % (
        run, len(pm), out["bound"], out["upper"], out["lower"], out["inserted"], out["spanning"], half_time, out["hole_max"], out["water_core"]))


# --------------------------------------------------------------------- x6: vesicle below a membrane
def dock(run):
    meta = meta_of(run)
    names = np.array(meta["types"])
    rc = meta["rc_angstrom"]
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    tags = tr["tags"]
    tails = np.isin(tn, TAILS)
    mem_t = tails & np.isin(tags, (1, 2))
    ves_t = tails & np.isin(tags, (4, 5))
    head = np.isin(tn, ("HAcN", "DMPN"))
    mem_h, ves_h = head & (tags == 1), head & (tags == 4)   # lower leaflet of the membrane, outer leaflet of the vesicle
    mem_h_all = head & np.isin(tags, (1, 2))
    cat = np.isin(tn, ("NaW", "CaW"))
    cargo = tags == 6
    series = []
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        lbox = frame_box(tr, f)
        p = np.asarray(fr["pos"], np.float64) % lbox
        tm = cKDTree(p[mem_t], boxsize=lbox)
        d, _ = tm.query(p[ves_t], k=1, distance_upper_bound=1.0)
        tail_contact = int(np.isfinite(d).sum())
        th = cKDTree(p[mem_h], boxsize=lbox)
        dh, _ = th.query(p[ves_h], k=1, distance_upper_bound=1.5)
        head_contact = int(np.isfinite(dh).sum())
        # centres as circular means: the vesicle may lie across the edge of the periodic box
        zm = circ_mean(p[mem_t, 2], lbox[2])
        cv = np.array([circ_mean(p[ves_t, k], lbox[k]) for k in range(3)])
        zv = cv[2]
        # shape of the vesicle: shortest over longest principal axis of its chain beads (1 = sphere)
        ev = np.sqrt(np.linalg.eigvalsh(np.cov(wrap(p[ves_t] - cv, lbox).T)))
        aspect = float(ev[0] / ev[2])
        # gap between the surfaces: the 20 closest pairs of a vesicle head and a membrane head (either leaflet, either periodic side)
        ta = cKDTree(p[mem_h_all], boxsize=lbox)
        da, _ = ta.query(p[ves_h], k=1)
        gap = float(np.sort(da)[:20].mean())
        # counter-ions at the surfaces: cations within 1 r_c of an anionic head bead
        tall = cKDTree(p[head], boxsize=lbox)
        dc, _ = tall.query(p[cat], k=1, distance_upper_bound=1.0)
        cat_bound = float(np.isfinite(dc).mean()) if cat.any() else float("nan")
        # cations that sit between the two membranes: within 1.5 r_c of a head of each
        tc = cKDTree(p[cat], boxsize=lbox) if cat.any() else None
        bridge = 0
        if tc is not None and cat.sum():
            n1 = np.array([len(x) for x in th.query_ball_point(p[cat], 1.5)])
            tv = cKDTree(p[ves_h], boxsize=lbox)
            n2 = np.array([len(x) for x in tv.query_ball_point(p[cat], 1.5)])
            bridge = int(((n1 > 0) & (n2 > 0)).sum())
        # cargo that left the vesicle: farther from its centre than the outer heads
        rv = np.linalg.norm(wrap(p[ves_h] - cv, lbox), axis=1).mean()
        cargo_out = int((np.linalg.norm(wrap(p[cargo] - cv, lbox), axis=1) > rv + 1.0).sum()) if cargo.any() else 0
        series.append(dict(step=int(fr["step"]), t_us=float(fr["step"]) * meta["step_ns"] * 1e-3, tail_contact=tail_contact, head_contact=head_contact,
                           dz=float(abs(wrap(zm - zv, lbox[2]))), bridge=bridge, cargo_across=cargo_out, gap=gap, cat_bound=cat_bound, aspect=aspect))
    out = dict(title=meta["title"], rc_A=rc, series=series)
    half = series[len(series) // 2:]
    for k in ("tail_contact", "head_contact", "dz", "bridge", "cargo_across", "gap", "cat_bound", "aspect"):
        out[k] = float(np.mean([s[k] for s in half]))
    out["dz_start"] = series[0]["dz"]
    out["gap_start"] = series[0]["gap"]
    out["n_cat"] = int(cat.sum())
    out["n_cargo"] = int(cargo.sum())
    out["aspect_end"] = series[-1]["aspect"]
    out["cargo_out_end"] = series[-1]["cargo_across"]
    save(run, out)
    print("%s: distance of the centres %.1f -> %.1f r_c, head contacts %.0f, tail contacts %.0f, bridging cations %.0f, cargo beads outside the vesicle %.0f; gap of the surfaces %.1f -> %.1f r_c, cations at a head %.2f" % (
        run, out["dz_start"], out["dz"], out["head_contact"], out["tail_contact"], out["bridge"], out["cargo_across"], out["gap_start"], out["gap"], out["cat_bound"]))


if __name__ == "__main__":
    cmds = dict(soap=soap, imbalance=imbalance, drop=drop, sheet=sheet, peptide=peptide, dock=dock)
    if len(sys.argv) < 3 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    for r in sys.argv[2:]:
        cmds[sys.argv[1]](r.rstrip("/\\"))
