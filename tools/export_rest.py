"""Export the remaining thesis experiments (ch. 4, ch. 5, 6.1.3, 6.1.4, 7.3, 7.4) for the web page.

usage: python tools/export_rest.py <out dir> <part> [<part> ...]     parts: ch4 ch5 mic ves kb1 zn prot

Writes <out>/<part>.json (series, tables, thesis values) and, for the 3D views, one file per run in
<out>/<part>/<key>.json that the page loads on demand.

3D snapshot ("snap"): coordinates of the shown beads, unwrapped around a centre, quantised to one
byte per axis inside the window lo..lo+size [r_c]:
  b64 = base64 of n*3 bytes (x, y, z) followed by n code bytes; the page maps codes to colours.
  view: initial viewing direction ("side" looks along y, "top" along -z).
Codes (group = code >> 3, the page hides whole groups):
  lipids   1 tail, 2 phosphate (DMPN) | 9 PC, 10 PE, 11 PS, 12 PIP2, 13 CL, 14 SM head beads
  KB1      17 hydrophobic patch, 18 loops 2/3, 19 charged side chains, 20 rest
  CxE6     1 Me tail, 2 DME, 3 MeOH head | 8 Gibbs dividing surface (marker grid)
  ions     1 methylammonium, 2 acetate
  Zn(Ri)2  1 tail (Et, CisButene), 2 chain MeOH, 3 ZnAc | 9 imidazole, 10 other His / His_n beads | 17 partner
  proteins 1 alpha-C (backbone), 2-5 alpha-C of haemoglobin subunits A-D | 9-12 probes 1-4 | 17 side chains
  insulin  Zn(Ri)2 as above | 9 imidazole, 10 other beads of the (His-tag) insulin | 17 wild type in the 5 + 5 run
"""
import base64
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap, circ_mean  # noqa: E402

R = "runs"
TAILS = ("Et", "Pr", "CisButene", "MeAc")


def rd(path):
    lines = open(path).read().strip().splitlines()
    head = lines[0].split(",")
    rows = [l.split(",") for l in lines[1:]]
    out = {}
    for k, h in enumerate(head):
        col = [r[k] for r in rows]
        try:
            out[h] = np.array([float(x) for x in col])
        except ValueError:
            out[h] = col
    return out


def r4(v, d=4):
    return [None if (x is None or not np.isfinite(x)) else round(float(x), d) for x in v]


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), separators=(",", ":"))
    return os.path.getsize(path)


class Run:
    def __init__(self, run):
        self.dir = run
        self.meta = json.load(open(os.path.join(run, "meta.json")))
        self.tr = open_traj(os.path.join(run, "traj.bin"))
        self.tn = np.array(self.meta["types"])[self.tr["types"]]
        self.tags = self.tr["tags"]
        self.mols = self.tr["mols"]
        self.steps = np.array(self.tr["frames"]["step"], dtype=np.int64)
        self.rc = round(float(self.meta["rc_angstrom"]), 4)

    @property
    def nf(self):
        return self.tr["nf"]

    def frame(self, f):
        return np.asarray(self.tr["frames"][f]["pos"], np.float64), frame_box(self.tr, f)

    def at_step(self, step):
        return int(np.argmin(np.abs(self.steps - step)))

    def at_us(self, t):
        return int(np.argmin(np.abs(self.steps * self.meta["step_ns"] * 1e-3 - t)))

    def t_us(self, f):
        return round(float(self.steps[f]) * self.meta["step_ns"] * 1e-3, 3)


def snap3(D, code, lo, size, view="side", **extra):
    """D: coordinates [r_c] already unwrapped around the window; beads outside are dropped."""
    lo, size = np.asarray(lo, float), np.asarray(size, float)
    q = np.floor((D - lo) / size * 256)
    ok = np.all((q >= 0) & (q <= 255), axis=1)
    q = q[ok].astype(np.uint8)
    c = np.asarray(code)[ok].astype(np.uint8)
    s = dict(n=int(len(q)), lo=[round(float(x), 3) for x in lo], size=[round(float(x), 3) for x in size], view=view,
             b64=base64.b64encode(q.tobytes() + c.tobytes()).decode())
    s.update(extra)
    return s


def centred(P, box, centre):
    """Coordinates unwrapped into the box around `centre`."""
    return wrap(P - centre, box)


# ---------------------------------------------------------------- lipid colouring
def lipid_class(tn, mols, sel):
    """Head-group class of every bead of the selected lipid molecules: 1 PC, 2 PE, 3 PS, 4 PIP2, 5 CL, 6 SM."""
    cls = np.zeros(len(tn), np.uint8)
    idx = np.nonzero(sel)[0]
    if not len(idx):
        return cls
    um, inv = np.unique(mols[idx], return_inverse=True)
    names = tn[idx]
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(um) + 1))
    for k in range(len(um)):
        j = order[bounds[k]:bounds[k + 1]]
        nm = list(names[j])
        if "MeAcNH" in nm or "MeAcNH2" in nm:
            c = 6
        elif "HAcN" in nm:
            c = 3
        elif nm.count("DMPN") == 3:
            c = 4
        elif nm.count("DMPN") == 2:
            c = 5
        elif "MeNH2P" in nm:
            c = 2
        else:
            c = 1
        cls[idx[j]] = c
    return cls


def lipid_codes(tn, tags, mols, lipid_tags=(1, 2, 3, 4, 5, 7)):
    """255 hidden, 1 tail, 2 phosphate (DMPN), 8 + class for the other head beads."""
    lip = np.isin(tags, lipid_tags)
    cls = lipid_class(tn, mols, lip)
    code = np.full(len(tn), 255, np.uint8)
    code[lip & np.isin(tn, TAILS)] = 1
    hd = lip & ~np.isin(tn, TAILS)
    code[hd] = 8 + cls[hd]
    code[lip & (tn == "DMPN")] = 2
    return code


def largest_centre(P, box, tail_idx):
    """Periodic centre of the largest tail-contact cluster."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p = np.minimum(np.mod(P[tail_idx], box), np.nextafter(box, 0))
    pr = cKDTree(p, boxsize=box).query_pairs(1.0, output_type="ndarray")
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(tail_idx), len(tail_idx)))
    _, lab = connected_components(g, directed=False)
    q = p[lab == np.bincount(lab).argmax()]
    return np.array([circ_mean(q[:, k], box[k]) for k in range(3)])


def lipid_snap(r, f, code, view="side"):
    P, box = r.frame(f)
    tail = np.nonzero(code == 1)[0]
    c = largest_centre(P, box, tail)
    sel = code != 255
    return snap3(centred(P[sel], box, c), code[sel], -box / 2, box, view, t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc)


# ---------------------------------------------------------------- ch. 4
THESIS_G = {  # Fig. 4.6 digitised, N = 100..1500 per interface
    6: [69.05, 65.81, 61.97, 58.09, 53.75, 50.97, 46.74, 42.90, 37.02, 32.12, 31.17, 28.52, 27.57, 26.23, 29.90],
    10: [68.34, 63.69, 58.41, 54.25, 50.05, 43.96, 39.52, 34.62, 34.48, 34.13, 36.42, 34.48, 37.83, 39.10, 41.07],
    12: [67.43, 61.86, 56.64, 51.39, 46.60, 41.25, 40.89, 35.15, 35.68, 36.95, 37.65, 39.84, 38.95, 42.80, 44.38],
    16: [65.17, 59.57, 53.12, 47.24, 42.41, 42.27, 38.78, 37.30, 40.58, 42.73, 39.38, 46.18, 46.81, 41.70, 49.53]}
THESIS_COV = {  # Fig. 4.8 digitised, molecules per nm^2
    6: [0.10, 0.20, 0.29, 0.39, 0.48, 0.56, 0.64, 0.74, 0.84, 0.93, 0.95, 0.99, 1.00, 1.02, 0.98],
    10: [0.10, 0.20, 0.30, 0.38, 0.45, 0.58, 0.66, 0.73, 0.74, 0.75, 0.70, 0.73, 0.67, 0.65, 0.62],
    12: [0.09, 0.20, 0.30, 0.38, 0.48, 0.56, 0.57, 0.67, 0.66, 0.64, 0.62, 0.57, 0.59, 0.52, 0.49],
    16: [0.10, 0.20, 0.29, 0.40, 0.49, 0.47, 0.52, 0.54, 0.48, 0.44, 0.51, 0.37, 0.36, 0.46, 0.31]}
THESIS_ONSET = {6: 1100, 10: 900, 12: 700, 16: 600}
SURF_SNAPS = [(16, 300), (16, 600), (16, 1500), (6, 1100), (6, 1500), (10, 1500), (12, 1500)]


def surf_snap(run):
    from surf_analysis import gibbs
    r = Run(run)
    f = r.nf - 1
    P, box = r.frame(f)
    zc, dn, up, _ = gibbs(P[r.tn == "H2O", 2], box[2], box[0] * box[1], r.meta["water_stride"])
    surf = np.nonzero(r.tags == 9)[0]
    # molecules whose head (MeOH) lies in the upper half of the box relative to the slab centre
    head = surf[r.tn[surf] == "MeOH"]
    up_mol = r.mols[head][wrap(P[head, 2] - zc, box[2]) > 0]
    sel = surf[np.isin(r.mols[surf], up_mol)]
    c = np.array([box[0] / 2, box[1] / 2, zc + up])
    D = centred(P[sel], box, c)
    code = np.select([r.tn[sel] == "Me", r.tn[sel] == "DME", r.tn[sel] == "MeOH"], [1, 2, 3], 4)
    # the Gibbs dividing surface as a sparse grid of marker points (code 8)
    g = np.arange(0.5, box[0], 2.0)
    gx, gy = np.meshgrid(g - box[0] / 2, g - box[1] / 2)
    grid = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
    D = np.concatenate([grid, D])
    code = np.concatenate([np.full(len(grid), 8), code])
    # 40 r_c into the water (folds and micelles below the layer) and 26 r_c into the air
    lo = np.array([-box[0] / 2, -box[1] / 2, -40.0])
    size = np.array([box[0], box[1], 66.0])
    return snap3(D, code, lo, size, "side", t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc)


def part_ch4(out):
    ref = json.load(open(f"{R}/surf_ref/surf.json"))
    cal = json.load(open(f"{R}/surf_c6_1000/surf.json"))
    g0, g1 = ref["gamma_raw"], cal["gamma_raw"]
    slope = (32.0 - 72.0) / (g1 - g0)
    res = dict(g0=round(g0, 4), g0_sem=round(ref["gamma_sem"], 4), g1=round(g1, 4), slope=round(slope, 3), rc=round(ref["rc"], 4),
               kt_mN=round(1.380649e-23 * 298 / (ref["rc"] * 1e-10) ** 2 * 1e3, 3),
               chains={}, thesis_g=THESIS_G, thesis_cov=THESIS_COV, thesis_onset=THESIS_ONSET, snaps=[], extra={})

    def row(s):
        return dict(g_raw=round(s["gamma_raw"], 4), sem=round(s["gamma_sem"], 4), g=round(72.0 + (s["gamma_raw"] - g0) * slope, 2),
                    g_sem=round(abs(s["gamma_sem"] * slope), 2), cov=round(s["coverage"], 4), mic=round(s["micelles"], 2),
                    in_mic=round(s["in_micelles"], 1), persist=s.get("persistent_in_micelles", 0),
                    tw=round(s.get("tails_in_water", 0.0), 3), reach=round(s.get("tail_reach_nm", 0.0), 2), det=round(s.get("detached", 0.0), 2),
                    fwhm=None if s["tail_fwhm_nm"] is None else round(s["tail_fwhm_nm"], 3))

    for x in (6, 10, 12, 16):
        rows = []
        for n in range(100, 1600, 100):
            p = f"{R}/surf_c{x}_{n}/surf.json"
            if os.path.exists(p):
                rows.append(dict(n=n, **row(json.load(open(p)))))
        res["chains"][x] = rows
    for x, n in SURF_SNAPS:
        run = f"{R}/surf_c{x}_{n}"
        if os.path.exists(os.path.join(run, "surf.json")):
            key = f"c{x}_{n}"
            dump(dict(snap=surf_snap(run)), os.path.join(out, "ch4", key + ".json"))
            res["snaps"].append(key)
    # variant: chains and air repel each other (Me-air a = 30 instead of ideal mixing; the thesis
    # gives no value), calibrated like the thesis with its own C6E6 point at 1000
    vcal = f"{R}/surfma30_c6_1000/surf.json"
    if os.path.exists(vcal):
        vslope = (32.0 - 72.0) / (json.load(open(vcal))["gamma_raw"] - g0)
        res["variant"] = dict(me_air=30, slope=round(vslope, 3), chains={})
        for x in (6, 10, 12, 16):
            rows = []
            for n in range(100, 1600, 100):
                p = f"{R}/surfma30_c{x}_{n}/surf.json"
                if os.path.exists(p):
                    r = row(json.load(open(p)))
                    r["g"] = round(72.0 + (r["g_raw"] - g0) * vslope, 2)
                    r["g_sem"] = round(abs(r["sem"] * vslope), 2)
                    rows.append(dict(n=n, **r))
            res["variant"]["chains"][x] = rows
        for x, n in SURF_SNAPS:
            run = f"{R}/surfma30_c{x}_{n}"
            if os.path.exists(os.path.join(run, "surf.json")):
                dump(dict(snap=surf_snap(run)), os.path.join(out, "ch4", f"ma30_c{x}_{n}.json"))
                res["variant"].setdefault("snaps", []).append(f"ma30_c{x}_{n}")
    def rowc(s, sl):  # row calibrated with the slope of another model version
        r = row(s)
        r["g"] = round(72.0 + (r["g_raw"] - g0) * sl, 2)
        r["g_sem"] = round(abs(r["sem"] * sl), 2)
        return r

    # repeats at 1500 with other random seeds (seed 1 is the series run)
    res["seeds"] = {}
    for model, pre, sl in (("ideal", "surf", slope), ("ma30", "surfma30", res.get("variant", {}).get("slope"))):
        for x in (6, 10, 12, 16):
            runs = [f"{R}/{pre}_c{x}_1500"] + [f"{R}/{pre}_c{x}_1500_s{k}" for k in (2, 3)]
            if sl is not None and all(os.path.exists(os.path.join(r, "surf.json")) for r in runs):
                res["seeds"].setdefault(model, {})[x] = [rowc(json.load(open(os.path.join(r, "surf.json"))), sl) for r in runs]
    # probes: other Me-air values at a few loadings per chain, each calibrated with its own C6E6 point
    res["probes"] = []
    for a_ma, pre, tag in ((26.5, "surfma26", "ma26"), (36.8, "surfma37", "ma37")):
        pcal = f"{R}/{pre}_c6_1000/surf.json"
        if not os.path.exists(pcal):
            continue
        g1p = json.load(open(pcal))["gamma_raw"]
        psl = (32.0 - 72.0) / (g1p - g0)
        # the thesis calibration needs C6E6 at 1000 to lower the tension clearly; if the surfactant
        # leaves the interface instead, there is no calibrated tension for this version
        cal_ok = g0 - g1p >= 0.3
        pr = dict(me_air=a_ma, tag=tag, g1_raw=round(g1p, 4), cal_ok=cal_ok, slope=round(psl, 3) if cal_ok else None, chains={}, snaps=[])
        for x in (6, 10, 12, 16):
            rows = [dict(n=n, **rowc(json.load(open(f"{R}/{pre}_c{x}_{n}/surf.json")), psl))
                    for n in range(100, 1600, 100) if os.path.exists(f"{R}/{pre}_c{x}_{n}/surf.json")]
            if not cal_ok:
                for r in rows:
                    r["g"] = r["g_sem"] = None
            pr["chains"][x] = rows
        for x, n in ((10, 1500), (16, 1500)):
            run = f"{R}/{pre}_c{x}_{n}"
            if os.path.exists(os.path.join(run, "surf.json")):
                dump(dict(snap=surf_snap(run)), os.path.join(out, "ch4", f"{tag}_c{x}_{n}.json"))
                pr["snaps"].append(f"{tag}_c{x}_{n}")
        res["probes"].append(pr)
    # runs at 1500 five times as long (ideal mixing), calibrated like the series, with the time
    # at which the first micelle detaches
    from surf_analysis import detached_series
    for x in (6, 16):
        key = f"c{x}_1500_long"
        run = f"{R}/surf_{key}"
        p = os.path.join(run, "surf.json")
        if os.path.exists(p):
            s = json.load(open(p))
            ser = detached_series(run)
            first = next((t for t, m, _, _ in ser if m > 0), None)
            t_ser = 20000 * s["step_ns"] / 1e3  # where the series runs end
            at_ser = min(ser, key=lambda q: abs(q[0] - t_ser))
            res["extra"][key] = dict(x=x, n=1500, steps=100000, **row(s), t_us=round(100000 * s["step_ns"] / 1e3, 2),
                                     t_first_mic=None if first is None else round(first, 2),
                                     mix_nm=round(float(np.mean([q[3] for q in ser[-5:]])), 1), mix_nm_ser=round(at_ser[3], 1),
                                     series=[[round(t, 2), m, n, round(w, 2)] for t, m, n, w in ser])
            dump(dict(snap=surf_snap(run)), os.path.join(out, "ch4", key + ".json"))
    return dump(res, os.path.join(out, "ch4.json"))


# ---------------------------------------------------------------- ch. 5
THESIS_RG = {"t": [2, 10, 25, 50, 75, 100, 150, 200, 250, 300, 350, 380],
             "0.0": [4.5, 20.1, 39.1, 50.7, 59.2, 64.7, 68.9, 72.0, 72.3, 72.5, 71.8, 73.3],
             "0.1": [10.8, 26.1, 41.0, 53.9, 59.8, 63.9, 68.0, 70.8, 71.0, 70.6, 71.3, 71.5],
             "1.0": [8.1, 23.4, 38.0, 51.2, 58.1, 63.8, 67.4, 71.4, 72.1, 72.1, 72.4, 72.3],
             "2.0": [5.7, 15.2, 28.1, 44.1, 52.7, 56.4, 64.7, 67.2, 70.4, 70.8, 72.0, 69.6],
             "3.0": [2.3, 3.7, 6.7, 13.2, 20.8, 29.1, 41.5, 49.9, 56.4, 62.0, 64.6, 67.6],
             "4.0": [2.3, 1.5, 2.8, 4.4, 6.5, 9.5, 14.9, 19.2, 24.2, 29.2, 31.7, 33.3],
             "5.0": [1.6, 1.8, 2.0, 3.0, 3.6, 4.8, 6.7, 9.5, 10.5, 12.3, 14.7, 14.9]}


def ion_snap(run):
    r = Run(run)
    f = r.nf - 1
    P, box = r.frame(f)
    sel = np.nonzero(r.tags == 10)[0]
    code = np.where(r.tn[sel] == "MeNH2P", 1, 2)
    return snap3(centred(P[sel], box, box / 2), code, -box / 2, box, "side", t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc)


def part_ch5(out):
    J = json.load(open(f"{R}/ions.json"))
    res = dict(thesis=THESIS_RG, runs=[], snaps={})
    for r in J:
        k = len(r["t_ns"]) // 2
        res["runs"].append(dict(c=r["c_eff"], t=r4(r["t_ns"], 2), rg=r4(r["rg_A"], 2), paired=r4(r["paired"], 3), cluster=r4(r["cluster"], 3),
                                rg_end=round(float(np.mean(r["rg_A"][-5:])), 1),
                                paired_2=round(float(np.mean(r["paired"][k:])), 3), cluster_2=round(float(np.mean(r["cluster"][k:])), 2)))
        res["box_A"], res["step_ps"] = round(r["box_A"], 2), round(r["step_ns"] * 1e3, 3)
    mol = f"{R}/ions_molar.json"
    if os.path.exists(mol):
        res["molar"] = [dict(c=r["c_eff"], t=r4(r["t_ns"], 2), rg=r4(r["rg_A"], 2)) for r in json.load(open(mol))]
    for c in ("0.0", "3.0", "5.0"):
        if os.path.exists(f"{R}/ions_c{c}/traj.bin"):
            res["snaps"][c] = ion_snap(f"{R}/ions_c{c}")
    return dump(res, os.path.join(out, "ch5.json"))


# ---------------------------------------------------------------- 6.1.3 / 6.1.4
MIC_THESIS = {
    "dmpc": ["verzweigte Röhren", "verzweigte Röhren, dünner", "verzweigte Röhren, dünner", "3 Mizellen ohne Wasser", "Liposom mit Wasser"],
    "plasma": ["intakte Membran", "verzweigtes Röhrensystem", "verzweigtes Röhrensystem", "einzelne Röhre", "Liposom mit wenig Wasser"],
    "mito": ["intakte Doppelschicht", "großes rundes Loch", "großes rundes Loch", "einzelne Lipidröhre", "2 kleine Mizellen + 1 Liposom"],
    "er": ["Doppelschicht mit rundem Loch", "verzweigte Röhren", "verzweigte Röhren", "einzelne Röhre", "1 Mizelle + 1 Liposom"]}
KINDS = ("dmpc", "er", "mito", "plasma")
NS = (1200, 1000, 800, 600, 400)


def morph_row(mo, i):
    return dict(kinds=mo["kinds"][i], largest_kind=mo["largest_kind"][i], hole=r4([mo["hole"][i]], 3)[0], n_agg=int(mo["n_agg"][i]),
                largest=int(mo["largest"][i]), cavity=int(mo["cavity"][i]), asph=r4([mo["asph"][i]], 3)[0])


def part_mic(out):
    res = dict(thesis=MIC_THESIS, ns=NS, runs={})
    for k in KINDS:
        for n in NS:
            run = f"{R}/mic_{k}_{n}"
            if not os.path.exists(os.path.join(run, "morph.csv")):
                continue
            mo = rd(os.path.join(run, "morph.csv"))
            r = Run(run)
            code = lipid_codes(r.tn, r.tags, r.mols)
            f = r.nf - 1
            key = f"{k}_{n}"
            dump(dict(snap=lipid_snap(r, f, code)), os.path.join(out, "mic", key + ".json"))
            row = morph_row(mo, -1)
            row.update(t_us=r.t_us(f), series=dict(t=r4(mo["time_us"], 3), n_agg=r4(mo["n_agg"], 0), largest=r4(mo["largest"], 0),
                                                    hole=r4(mo["hole"], 3), kind=mo["largest_kind"]))
            res["runs"][key] = row
    # kinetics test outside the thesis grid: DMPC with 400 lipids, five times as long
    run = f"{R}/mic_dmpc_400_long"
    if os.path.exists(os.path.join(run, "morph.csv")):
        mo = rd(os.path.join(run, "morph.csv"))
        r = Run(run)
        f = r.nf - 1
        dump(dict(snap=lipid_snap(r, f, lipid_codes(r.tn, r.tags, r.mols))), os.path.join(out, "mic", "dmpc_400_long.json"))
        kinds = np.array(mo["largest_kind"])
        brk = np.nonzero((kinds == "micelle") | (kinds == "liposome"))[0]
        row = morph_row(mo, -1)
        row.update(t_us=r.t_us(f), t_break=None if not len(brk) else round(float(mo["time_us"][brk[0]]), 2))
        res["extra"] = {"dmpc_400_long": row}
    return dump(res, os.path.join(out, "mic.json"))


VES_T = [0.08, 0.42, 2.40, 16.40]


def part_ves(out):
    res = dict(snap_t=VES_T, runs={})
    for k in KINDS:
        for start in ("random", "brick"):
            run = f"{R}/ves_{k}_{start}"
            if not os.path.exists(os.path.join(run, "morph.csv")):
                continue
            mo = rd(os.path.join(run, "morph.csv"))
            r = Run(run)
            code = lipid_codes(r.tn, r.tags, r.mols)
            key = f"{k}_{start}"
            fs = [r.at_us(t) for t in VES_T]
            dump(dict(snaps=[lipid_snap(r, f, code) for f in fs]), os.path.join(out, "ves", key + ".json"))
            i_t = [int(np.argmin(np.abs(mo["time_us"] - r.t_us(f)))) for f in fs]
            res["runs"][key] = dict(at=[morph_row(mo, i) for i in i_t], final=morph_row(mo, -1), series=dict(
                t=r4(mo["time_us"], 3), n_agg=r4(mo["n_agg"], 0), largest=r4(mo["largest"], 0), cavity=r4(mo["cavity"], 0),
                asph=r4(mo["asph"], 3), kind=mo["largest_kind"]))
    return dump(res, os.path.join(out, "ves.json"))


# ---------------------------------------------------------------- 7.4
KB1_THESIS = {"n": [24, 48, 72, 96, 120, 144, 168, 192, 216, 240, 264, 288, 312, 336, 350],
              "max": [34.3, 34.9, 36.1, 37.3, 37.9, 39.1, 40.4, 39.8, 44.0, 42.8, 46.4, 47.7, 50.1, 52.5, 51.9],
              "min": [-32.0, -32.0, -31.4, -31.4, -32.0, -32.6, -32.6, -32.6, -36.3, -36.3, -39.3, -41.7, -47.8, -44.2, -46.0],
              "amp": [66.3, 67.6, 67.6, 68.6, 70.1, 72.1, 73.0, 72.4, 80.9, 79.9, 86.0, 88.9, 98.6, 98.3, 99.3]}
HP = (19, 20, 21, 27, 28, 29)
LOOPS = (6, 7, 8, 9, 11, 12, 13, 14)


def kb1_codes(r):
    """Lipids as in lipid_codes; KB1: 17 hydrophobic patch, 18 loops 2/3, 19 charged, 20 rest."""
    import kalata_analysis as ka
    code = lipid_codes(r.tn, r.tags, r.mols, (1, 2))
    pep = np.nonzero(r.tags == 8)[0]
    if len(pep):
        nk = len(np.unique(r.mols[pep]))
        nb = len(pep) // nk
        names = r.tn[pep[:nb]]
        res, k = np.zeros(nb, int), 0
        for i, nm in enumerate(names):
            if ka.is_backbone(nm):
                k += 1
            res[i] = k
        c1 = np.full(nb, 20)
        c1[np.isin(res, LOOPS)] = 18
        c1[np.isin(res, HP)] = 17
        c1[np.isin(names, ("HAcN", "GuanidineP"))] = 19
        code[pep] = np.tile(c1, nk)
    return code


def kb1_snap(r, f, code, view="side"):
    P, box = r.frame(f)
    zc = circ_mean(P[code == 1, 2], box[2])
    c = np.array([box[0] / 2, box[1] / 2, zc])
    sel = code != 255
    return snap3(centred(P[sel], box, c), code[sel], -box / 2, box, view, t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc)


def pore_detail(r, f):
    """Last frame of the pore run: the largest lipid-free area of the membrane (tails within 6 r_c
    of the mid-plane, 1 r_c grid, periodic), the peptides whose centroid lies over it and the
    lipid head beads over it that reach the mid-plane (within 1.5 r_c; a toroidal pore is lined
    with head groups)."""
    from scipy import ndimage
    from kalata_analysis import TAILS, HEADS
    P, box = r.frame(f)
    lip = np.isin(r.tags, (1, 2))
    ti = np.nonzero(lip & np.isin(r.tn, TAILS))[0]
    zc = circ_mean(P[ti, 2], box[2])
    d = wrap(P[ti, 2] - zc, box[2])
    zc += d[np.abs(d) < 8].mean()
    sel = ti[np.abs(wrap(P[ti, 2] - zc, box[2])) < 6]
    g = np.floor(box[:2]).astype(int)
    cellof = lambda X: (np.minimum((np.mod(X[:, 0], box[0]) / box[0] * g[0]).astype(int), g[0] - 1),
                        np.minimum((np.mod(X[:, 1], box[1]) / box[1] * g[1]).astype(int), g[1] - 1))
    occ = np.zeros(g, bool)
    occ[cellof(P[sel])] = True
    lab, n = ndimage.label(~occ)
    if n == 0:
        return None
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for u, v in list(zip(lab[0, :], lab[-1, :])) + list(zip(lab[:, 0], lab[:, -1])):
        if u and v and find(u) != find(v):
            parent[find(u)] = find(v)
    roots = np.array([find(x) for x in range(n + 1)])
    R_ = np.where(lab > 0, roots[lab], 0)
    mask = R_ == np.bincount(R_.ravel())[1:].argmax() + 1
    cell_nm2 = box[0] / g[0] * box[1] / g[1] * (r.rc / 10) ** 2
    pep = np.nonzero(r.tags == 8)[0]
    over, mid = 0, 0
    for m in np.unique(r.mols[pep]):
        X = P[pep[r.mols[pep] == m]]
        c = np.mod((X[0] + wrap(X - X[0], box)).mean(0), box)
        if mask[cellof(c[None])][0]:
            over += 1
            mid += int(abs(wrap(c[2] - zc, box[2])) < 3)
    hi = np.nonzero(lip & np.isin(r.tn, HEADS))[0]
    hin = mask[cellof(P[hi])] & (np.abs(wrap(P[hi, 2] - zc, box[2])) < 1.5)
    return dict(diam_nm=round(float(2 * np.sqrt(mask.sum() * cell_nm2 / np.pi)), 2), kb1_over=over, kb1_mid=mid, heads_mid=int(hin.sum()),
                t_us=round(r.t_us(f), 2))


def part_kb1(out):
    res = dict(thesis=KB1_THESIS, runs={}, snaps=[])
    for p in sorted(glob.glob(f"{R}/kalata_*/kalata.json")):
        run = os.path.dirname(p)
        key = run.split("_")[-1]
        s = json.load(open(p))
        k = rd(os.path.join(run, "kalata.csv"))
        meta = json.load(open(os.path.join(run, "meta.json")))
        res["runs"][key] = dict(summary={a: (round(b, 4) if isinstance(b, float) else b) for a, b in s.items()}, step_ns=round(meta["step_ns"], 5),
                                series={c: r4(k[c], 3) for c in ("time_us", "amp_A", "max_A", "min_A", "adsorbed", "extracted", "far",
                                                                  "pore_nm", "depth_A", "hp_A", "loop_A", "chg_A")})
    for key in ("24", "144", "264", "350"):
        run = f"{R}/kalata_{key}"
        if not os.path.exists(os.path.join(run, "kalata.json")):
            continue
        r = Run(run)
        code = kb1_codes(r)
        dump(dict(snaps=[kb1_snap(r, r.at_step(st), code) for st in (1000, 40000, 400000)]), os.path.join(out, "kb1", key + ".json"))
        res["snaps"].append(key)
    run = f"{R}/kalata_pore"
    if os.path.exists(os.path.join(run, "kalata.json")):
        r = Run(run)
        code = kb1_codes(r)
        f = r.nf - 1
        dump(dict(snaps=[kb1_snap(r, f, code, "top"), kb1_snap(r, f, code, "side")]), os.path.join(out, "kb1", "pore.json"))
        res["snaps"].append("pore")
        res["runs"]["pore"]["detail"] = pore_detail(r, f)
    return dump(res, os.path.join(out, "kb1.json"))


# ---------------------------------------------------------------- 7.3
ZN_THESIS = {"his6": 0.58, "his8": 0.50, "his10": 0.55}
ZN_PARTNERS = ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp")  # run directories runs/zn_mix_<Partner>


def zn_codes(r):
    code = np.full(len(r.tn), 255, np.uint8)
    zl = r.tags != 8
    code[zl & np.isin(r.tn, ("Et", "CisButene"))] = 1
    code[zl & (r.tn == "MeOH")] = 2
    code[r.tn == "ZnAc"] = 3
    g = np.nonzero(r.tags == 8)[0]
    if len(g):
        his_mol = np.unique(r.mols[g][r.tn[g] == "Imidazole"])
        is_his = np.isin(r.mols[g], his_mol)
        code[g] = np.where(is_his, np.where(r.tn[g] == "Imidazole", 9, 10), 17)
    return code


def zn_snap(r, f, code):
    P, box = r.frame(f)
    sel = code != 255
    return snap3(centred(P[sel], box, box / 2), code[sel], -box / 2, box, "side", t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc)


def part_zn(out):
    res = dict(thesis=ZN_THESIS, runs={}, snaps=[])
    runs = [("single", "zn_single")] + [(f"mix_{p.lower()}", f"zn_mix_{p}") for p in ZN_PARTNERS] + [(f"his{n}", f"zn_his{n}") for n in (6, 8, 10)]
    for key, name in runs:
        run = f"{R}/{name}"
        if not os.path.exists(os.path.join(run, "zn.json")):
            continue
        s = json.load(open(os.path.join(run, "zn.json")))
        z = rd(os.path.join(run, "zn.csv"))
        meta = json.load(open(os.path.join(run, "meta.json")))
        cols = [c for c in z if c not in ("step",)]
        res["runs"][key] = dict(end={a: round(b, 4) for a, b in s["end"].items()}, species=s["species"], walls=s["walls"],
                                rc=round(meta["rc_angstrom"], 4), step_ns=round(meta["step_ns"], 5), box=[round(x, 3) for x in meta["box"]],
                                series={c: r4(z[c], 4) for c in cols})
        r = Run(run)
        code = zn_codes(r)
        fs = sorted(set([0, r.nf // 2, r.nf - 1])) if key.startswith("his") or key == "single" else [0, r.nf - 1]
        dump(dict(snaps=[zn_snap(r, f, code) for f in fs]), os.path.join(out, "zn", key + ".json"))
        res["snaps"].append(key)
    return dump(res, os.path.join(out, "zn.json"))


# ---------------------------------------------------------------- 7.1, 7.2, 7.3.3 proteins
P = "runs/prot"
CAM_K = [0, 0.01, 0.1, 1, 2, 3, 4, 5, 10]
CAM_S = [10, 20, 31, 43, 56, 72, 93]                     # short: sequence distance 1..s
CAM_L = [93, 72, 56, 43, 31, 20, 10]                     # long: l..143
CAM_C = [(5, 108), (10, 93), (15, 82), (20, 72), (25, 64), (31, 56), (36, 49)]
# thesis table 7.2 labels of the same windows (the combined labels list one fewer short window than the counts imply)
LAB_S = ["2-11", "2-21", "2-32", "2-44", "2-57", "2-73", "2-94"]
LAB_L = ["144-94", "144-73", "144-57", "144-44", "144-32", "144-21", "144-11"]
LAB_C = ["2-4, 144-109", "2-9, 144-94", "2-14, 144-83", "2-19, 144-73", "2-24, 144-65", "2-30, 144-57", "2-35, 144-50"]
PROT_KEYS = ("rg", "rg_bb", "d12", "d13", "d14", "d23", "d24", "d34", "a134", "a243", "a234", "a143")


# Box plots of the thesis as [min, q1, median, q3, max] in A: Fig. 7.6 (k_rg) and 7.9/7.10 (rg/d13 per window group:
# none, the 7 windows, all 10296) measured from a 200 dpi render of the PDF, Fig. 7.8 (k_d13) read by eye (+-0.3 A)
TH_CAM = {"rg":{"s":[[20.09,20.95,21.39,21.84,23.46],[18.49,19.28,19.6,19.93,21.58],[19.45,20.41,20.9,21.38,22.7],[21.55,22.58,23.4,24.21,25.78],[21.64,22.63,22.95,23.26,24.09],[22.11,22.66,22.87,23.09,23.78],[22.12,22.74,22.93,23.13,23.55],[22.34,22.79,22.95,23.12,23.61],[22.28,22.66,22.86,23.05,23.8]],"l":[[20.09,20.96,21.39,21.84,23.46],[21.71,22.22,22.61,23.01,23.83],[22.61,23.01,23.2,23.41,24.07],[22.33,22.87,23.01,23.17,23.66],[22.36,22.7,22.9,23.11,23.5],[22.28,22.74,22.92,23.11,23.71],[22.32,22.7,22.86,23.03,23.8],[22.14,22.71,22.88,23.05,23.91],[22.28,22.66,22.86,23.05,23.8]],"c":[[20.09,20.95,21.39,21.84,23.46],[20.16,20.76,21.02,21.28,22.41],[21.0,21.59,21.89,22.2,23.45],[22.01,22.67,22.84,23.0,23.78],[22.11,22.68,22.85,23.01,23.45],[22.43,22.79,22.96,23.13,23.63],[21.91,22.66,22.86,23.07,23.96],[22.17,22.68,22.85,23.01,23.5],[22.28,22.66,22.86,23.05,23.8]]},"d13":{"s":[[4.91,19.07,26.11,33.16,46.6],[16.13,25.68,31.17,36.66,47.0],[27.75,35.38,37.65,39.92,45.09],[30.93,35.78,37.53,39.28,46.84],[33.24,35.86,36.62,37.37,41.35],[33.95,35.94,36.54,37.14,38.97],[33.95,35.78,36.34,36.98,39.12],[33.71,35.78,36.3,36.9,37.93],[33.87,35.94,36.38,36.9,38.81]],"l":[[4.91,18.99,26.11,33.16,46.6],[7.69,20.66,27.63,34.59,46.45],[31.17,36.34,38.05,39.68,45.57],[32.6,36.34,37.57,38.73,43.42],[33.63,35.94,36.74,37.61,40.8],[33.95,35.78,36.26,36.74,38.89],[33.63,35.7,36.3,36.98,38.81],[34.67,35.94,36.42,36.98,38.57],[33.87,35.94,36.38,36.9,38.81]],"c":[[4.91,19.07,26.12,33.16,46.6],[6.26,15.73,21.46,27.19,38.89],[16.13,31.64,35.54,39.44,49.47],[33.32,37.21,38.69,40.16,43.58],[33.16,36.1,37.1,38.09,40.8],[33.47,35.94,36.74,37.45,39.44],[34.35,35.94,36.51,37.06,38.97],[33.87,35.94,36.37,36.9,39.44],[33.87,35.94,36.37,36.9,38.81]]},"k_rg":[[19.62,20.41,20.91,21.32,24.46],[22.03,23.28,23.59,23.91,25.05],[22.86,23.31,23.46,23.67,24.51],[22.56,23.16,23.36,23.54,24.12],[22.51,23.11,23.28,23.48,24.17],[22.28,23.06,23.24,23.43,23.95],[22.46,23.13,23.31,23.48,23.97],[22.63,23.1,23.3,23.49,24.27],[22.34,23.02,23.18,23.36,23.84]],"k_d13":[[2.9,16.6,22.3,30.3,56.5],[9.9,31.5,37.0,41.9,56.2],[27.0,36.0,38.1,40.3,47.0],[33.9,37.0,37.7,38.6,41.8],[34.9,37.3,37.8,38.4,40.2],[35.5,37.3,37.8,38.3,40.3],[35.3,37.5,37.9,38.3,39.5],[36.4,37.6,38.0,38.4,39.5],[36.9,37.7,38.0,38.4,39.5]]}


def read_model(path):
    ca, probe, chain = [], [], []
    for ln in open(path):
        if ln.startswith("res "):
            t = ln.split()
            chain.append(t[2]); probe.append(int(t[6])); ca.append([float(x) for x in t[7:10]])
    return np.array(ca), np.array(probe), np.array(chain)


def crystal(path):
    """Probe distances and angles (vertex = middle probe) and the alpha-C radius of gyration [A]."""
    ca, probe, _ = read_model(path)
    pp = {int(k): ca[probe == k].mean(0) for k in np.unique(probe) if k}
    out = dict(rg_ca=round(float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean())), 3))
    for i in pp:
        for j in pp:
            if i < j:
                out[f"d{i}{j}"] = round(float(np.linalg.norm(pp[i] - pp[j])), 3)
    for a, b, c in ((1, 3, 4), (2, 4, 3), (2, 3, 4), (1, 4, 3)):
        if all(x in pp for x in (a, b, c)):
            u, v = pp[a] - pp[b], pp[c] - pp[b]
            out[f"a{a}{b}{c}"] = round(float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))), 2)
    return out


def pstats(run):
    j = json.load(open(os.path.join(run, "protein.json")))
    st = {k: {a: round(float(b), 3) for a, b in v.items()} for k, v in j["stats"].items() if k in PROT_KEYS}
    log = open(os.path.join(os.path.dirname(run), "log_" + os.path.basename(run) + ".txt")).read()
    n = int(log.split("potentials per molecule [")[1].split("]")[0])
    return dict(stats=st, n_pots=n), j


def kabsch(Pm, Qm):
    """Rotation that maps the centred point set Pm onto Qm (apply as Pm @ R.T)."""
    H = Pm.T @ Qm
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def prot_codes(r, sel):
    tn = r.tn[sel]
    code = np.full(len(sel), 17, np.uint8)
    bb = np.array([(n.endswith("BB") or bool(re.search(r"PD\d$", n))) and not n.startswith("HAc") for n in tn])
    code[bb] = 1
    for k in range(1, 5):
        code[np.array([n.endswith(f"PD{k}") and not n.startswith("HAc") for n in tn])] = 8 + k
    return code, bb


def prot_snap(r, f, model, window, chain_codes=False, **extra):
    """Protein beads of frame f, made whole and superimposed (alpha-C) on the structure of the model."""
    from protein_analysis import unwrap
    sel = np.nonzero(r.tags == 8)[0]
    code, bb = prot_codes(r, sel)
    ca, _, chain = read_model(model)
    if chain_codes:
        cc = {c: 2 + i for i, c in enumerate(sorted(set(chain)))}
        bi = np.nonzero(bb)[0]  # backbone beads in residue order; probes keep their colour
        sub = np.array([cc[c] for c in chain], np.uint8)
        keep = code[bi] == 1
        code[bi[keep]] = sub[keep]
    Pf, box = r.frame(f)
    x = unwrap(Pf[sel], box)
    ref = ca / r.rc
    xb = x[bb]
    R = kabsch(xb - xb.mean(0), ref - ref.mean(0))
    y = (x - xb.mean(0)) @ R.T
    return snap3(y, code, [-window / 2] * 3, [window] * 3, "side", t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc, **extra)


def ins_codes(r):
    code = np.full(len(r.tn), 255, np.uint8)
    zl = r.tags != 8
    code[zl & np.isin(r.tn, ("Et", "CisButene"))] = 1
    code[zl & (r.tn == "MeOH")] = 2
    code[r.tn == "ZnAc"] = 24  # own group in the viewer: heads can be shown without the chains
    g = np.nonzero(r.tags == 8)[0]
    kinds = {}
    for m in np.unique(r.mols[g]):
        idx = g[r.mols[g] == m]
        his = (r.tn[idx] == "Imidazole").sum() > 2
        kinds[int(m)] = "his" if his else "wt"
        code[idx] = np.where(r.tn[idx] == "Imidazole", 9, 10)
    return code, kinds


def last_vals(run):
    j = json.load(open(os.path.join(run, "protein.json")))
    return {k: round(float(j["series"][k][-1]), 2) for k in ("rg", "d13", "a243")}


def part_prot(out):
    res = dict(models={}, cam={}, snaps={}, thesis=TH_CAM)
    # 7.1 calmodulin
    cm = "models/cam.txt"
    res["models"]["cam"] = crystal(cm)
    C = res["cam"]
    C["k"], C["s"], C["l"], C["c"] = [], [], [], []
    for k in CAM_K:
        run = f"{P}/cam_k{k}"
        if not os.path.exists(os.path.join(run, "protein.json")):
            continue
        row, j = pstats(run)
        row["k"] = k
        row["seeds"] = []
        for sd in (2, 3):
            rs = f"{P}/cam_k{k}_s{sd}"
            if os.path.exists(os.path.join(rs, "protein.json")):
                js = json.load(open(os.path.join(rs, "protein.json")))
                row["seeds"].append({a: round(js["stats"][a]["mean"], 3) for a in ("rg", "d13", "a243", "a134")} | dict(seed=sd))
        C["k"].append(row)
        C["rc"], C["step_ns"], C["t_end_us"] = round(j["rc_angstrom"], 4), round(j["step_ns"], 5), j["t_us"][-1]
        meta = json.load(open(os.path.join(run, "meta.json")))
        C["box_nm"] = round(meta["box"][0] * meta["rc_angstrom"] / 10, 2)
    for key, vals, labs in (("s", CAM_S, LAB_S), ("l", CAM_L, LAB_L), ("c", CAM_C, LAB_C)):
        for v, lab in zip(vals, labs):
            name = f"cam_s{v}" if key == "s" else f"cam_l{v}" if key == "l" else f"cam_c{v[0]}_{v[1]}"
            run = f"{P}/{name}"
            if os.path.exists(os.path.join(run, "protein.json")):
                row, _ = pstats(run)
                row["label"] = lab
                row["window"] = v if key != "c" else list(v)
                C[key].append(row)
    # 3D: last frames of the k series and of the three window series, superimposed on the crystal
    win = 2 * float(np.max(np.linalg.norm(read_model(cm)[0] - read_model(cm)[0].mean(0), axis=1))) / C.get("rc", 7.1) + 7
    snaps = []
    for row in C["k"]:
        r = Run(f"{P}/cam_k{row['k']}")
        snaps.append(prot_snap(r, r.nf - 1, cm, win, k=row["k"], n_pots=row["n_pots"], **last_vals(r.dir)))
    if snaps:
        dump(dict(snaps=snaps), os.path.join(out, "prot", "cam_k.json"))
        res["snaps"]["cam_k"] = len(snaps)
    for key in ("s", "l", "c"):
        snaps = []
        seq = [("cam_k0", "aus", 0)] + [(None, row["label"], row["n_pots"]) for row in C[key]] + [("cam_k2", "alle", 10296)]
        for name, lab, n in seq:
            if name is None:
                row = next(r_ for r_ in C[key] if r_["label"] == lab)
                v = row["window"]
                name = f"cam_s{v}" if key == "s" else f"cam_l{v}" if key == "l" else f"cam_c{v[0]}_{v[1]}"
            r = Run(f"{P}/{name}")
            snaps.append(prot_snap(r, r.nf - 1, cm, win, label=lab, n_pots=n, **last_vals(r.dir)))
        if len(snaps) > 2:
            dump(dict(snaps=snaps), os.path.join(out, "prot", f"cam_{key}.json"))
            res["snaps"][f"cam_{key}"] = len(snaps)
    # 7.2 haemoglobin
    hm = "models/hb.txt"
    res["models"]["hb"] = crystal(hm)
    if os.path.exists(f"{P}/hb/protein.json"):
        j = json.load(open(f"{P}/hb/protein.json"))
        n = len(j["t_us"])
        stride = max(1, n // 1000)
        H = dict(t_us=j["t_us"][::stride], stats={k: {a: round(float(b), 3) for a, b in v.items()} for k, v in j["stats"].items() if k in PROT_KEYS},
                 rc=round(j["rc_angstrom"], 4), step_ns=round(j["step_ns"], 5), from_step=j["from_step"])
        for k in ("rg", "d12", "d13", "a234", "a143"):
            H[k] = r4(j["series"][k][::stride], 2)
        meta = json.load(open(f"{P}/hb/meta.json"))
        H["box_nm"] = round(meta["box"][0] * meta["rc_angstrom"] / 10, 2)
        H["t_end_us"] = j["t_us"][-1]
        H["n_pots"] = int(open(f"{P}/log_hb.txt").read().split("potentials per molecule [")[1].split("]")[0])
        H["max"] = {k: dict(v=round(float(np.max(j["series"][k])), 2), t=j["t_us"][int(np.argmax(j["series"][k]))]) for k in ("rg", "d12", "d13", "a234", "a143")}
        res["hb"] = H
        r = Run(f"{P}/hb")
        hw = 2 * float(np.max(np.linalg.norm(read_model(hm)[0] - read_model(hm)[0].mean(0), axis=1))) / r.rc + 8
        d13 = np.array(j["series"]["d13"])
        fs = sorted(set(list(np.linspace(0, r.nf - 1, 9).astype(int)) + [int(np.argmax(d13)), int(np.argmin(np.array(j["series"]["rg"])))]))
        snaps = [prot_snap(r, f, hm, hw, chain_codes=True, rg=round(j["series"]["rg"][f], 2), d13=round(float(d13[f]), 2),
                           a143=round(j["series"]["a143"][f], 1)) for f in fs]
        dump(dict(snaps=snaps), os.path.join(out, "prot", "hb.json"))
        res["snaps"]["hb"] = len(snaps)
    # 7.3.3 insulin on Zn(Ri)2
    res["ins"] = {}
    for key in ("wt", "his6", "his8", "mix"):
        run = f"{P}/ins_{key}"
        if not os.path.exists(os.path.join(run, "protein.json")):
            continue
        j = json.load(open(os.path.join(run, "protein.json")))
        fr = j["frames"]
        I = dict(t_us=j["t_us"], kinds=j["kinds"], rc=round(j["rc_angstrom"], 4),
                 dmin=[[m["dmin"] for m in f_["mol"]] for f_ in fr], im=[[m["im"] for m in f_["mol"]] for f_ in fr],
                 h=[[m["h"] for m in f_["mol"]] for f_ in fr], pulled=[f_["pulled"] for f_ in fr],
                 contact=[[int(m["contact"]) for m in f_["mol"]] for f_ in fr])
        I.update({k: v for k, v in j.items() if k.endswith(("_last", "_us")) and k != "t_us"})
        res["ins"][key] = I
        r = Run(run)
        code, kinds = ins_codes(r)
        if key == "mix":
            g = np.nonzero(r.tags == 8)[0]
            for m, kd in kinds.items():
                if kd == "wt":
                    code[g[r.mols[g] == m]] = 17
        fs = sorted(set([0, r.at_us(2.2), r.nf - 1]))
        sel = code != 255
        snaps = []
        for f in fs:
            Pf, box = r.frame(f)
            c = np.array(box, float) / 2
            if key != "mix":  # single insulin: put it in the middle of x and y (periodic mean), so the cross-section cuts through it
                th = np.pi * Pf[r.tags == 8, :2] / c[:2]
                c[:2] = (np.arctan2(np.sin(th).mean(0), np.cos(th).mean(0)) % (2 * np.pi)) * c[:2] / np.pi
            snaps.append(snap3(centred(Pf[sel], box, c), code[sel], -box / 2, box, "side", t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc))
        dump(dict(snaps=snaps), os.path.join(out, "prot", f"ins_{key}.json"))
        res["snaps"][f"ins_{key}"] = len(snaps)
    # 7.3.3 summary over all repeats: per insulin kind (single runs; the 5 + 5 mixture per molecule)
    def adsorbed_from(c, t):
        """first time from which the molecule is in contact in at least 90 % of the remaining frames"""
        c = np.asarray(c, float)
        tail = np.cumsum(c[::-1])[::-1] / np.arange(len(c), 0, -1)
        ok = np.nonzero((tail >= 0.9) & (np.arange(len(c)) < len(c) - 10))[0]
        return float(t[ok[0]]) if len(ok) else None

    summ = {}
    for key in ("wt", "his6", "his8", "mix"):
        runs = [f"{P}/ins_{key}"] + sorted(glob.glob(f"{P}/ins_{key}_s*"))
        for run in runs:
            if not os.path.exists(os.path.join(run, "protein.json")):
                continue
            j = json.load(open(os.path.join(run, "protein.json")))
            fr, t = j["frames"], np.array(j["t_us"])
            f22 = int(np.argmin(np.abs(t - 2.2)))
            for i, kind in enumerate(j["kinds"]):
                name = key if key != "mix" else "mix_" + kind
                c = [f_["mol"][i]["contact"] for f_ in fr]
                im = [f_["mol"][i]["im"] for f_ in fr]
                h = [f_["mol"][i]["h"] for f_ in fr]
                ta = adsorbed_from(c, t)
                e = summ.setdefault(name, dict(mol=0, runs=set(), ads=0, t_ads=[], frac=[], im=[], h_end=[], at22=0, at_end=0))
                e["mol"] += 1
                e["runs"].add(run)
                e["ads"] += ta is not None
                if ta is not None:
                    e["t_ads"].append(round(ta, 3))
                e["frac"].append(float(np.mean(c)))
                cc = np.array(c, bool)
                if cc.any():
                    e["im"].append(float(np.mean(np.array(im)[cc])))
                n10 = max(1, len(h) // 10)
                e["h_end"].append(float(np.mean(h[-n10:])))
                e["at22"] += bool(np.mean(c[max(0, f22 - 2):f22 + 3]) >= 0.5)
                e["at_end"] += bool(np.mean(c[-n10:]) >= 0.5)
    reps = {}
    for key in ("wt", "his6", "his8", "mix"):
        for run in [f"{P}/ins_{key}"] + sorted(glob.glob(f"{P}/ins_{key}_s*")):
            if not os.path.exists(os.path.join(run, "protein.json")):
                continue
            j = json.load(open(os.path.join(run, "protein.json")))
            fr = j["frames"]
            e = dict(run=os.path.basename(run), t_us=r4(j["t_us"], 3))
            if key == "mix":
                for kd in ("his", "wt"):
                    e[kd] = [sum(int(m["contact"]) for m, k_ in zip(f_["mol"], j["kinds"]) if k_ == kd) for f_ in fr]
            else:
                e["dmin"] = r4([f_["mol"][0]["dmin"] for f_ in fr], 2)
                e["im"] = [f_["mol"][0]["im"] for f_ in fr]
            reps.setdefault(key, []).append(e)
    res["ins_runs"] = reps
    res["ins_sum"] = {k: dict(mol=v["mol"], runs=len(v["runs"]), ads=v["ads"], t_ads=v["t_ads"], frac=round(float(np.mean(v["frac"])), 3),
                              im=round(float(np.mean(v["im"])), 2) if v["im"] else None, h_end=round(float(np.mean(v["h_end"])), 2),
                              h_end_all=[round(x, 2) for x in v["h_end"]], at22=v["at22"], at_end=v["at_end"]) for k, v in summ.items()}
    return dump(res, os.path.join(out, "prot.json"))


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for part in sys.argv[2:]:
        size = globals()["part_" + part](out)
        extra = sum(os.path.getsize(p) for p in glob.glob(os.path.join(out, part, "*.json")))
        print(f"{part}: {size // 1024} KB + {extra // 1024} KB on demand")
