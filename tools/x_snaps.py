"""3D snapshots of the experiments of 2026-12-10 for the result page: viz_x/data/<exp>/<run>.json.

usage: python tools/x_snaps.py [name prefix ...]      e.g. x1 x2/imb_200

Same format as tools/export_rest.py (snap3): per time point the coordinates of the shown beads,
one byte per axis inside the window, then one code byte per bead. A file is {"snaps": [...]}.
Codes (group = code >> 3, the page hides whole groups):
  0  1 chain bead of a lipid or fatty acid, 2 oil, 3 chain bead of the detergent / soap, 4 chain bead of the vesicle
  1  8 uncharged polar bead, 9 anionic bead, 10 cationic bead
  2  16 hydrated cation (NaW, CaW), 17 hydrated anion (ClW), 20 surface (marker grid)
  3  24 peptide: backbone and other, 25 hydrophobic side chain, 26 cationic side chain
A run that is not finished (no summary.json) is left out; a file newer than the trajectory is kept.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from export_rest import Run, snap3, centred, largest_centre, dump  # noqa: E402
from snap import HYDROPHOBIC, CATIONS, ANIONS, charge_of  # noqa: E402
from vesicle_analysis import circ_mean  # noqa: E402

OUT = os.environ.get("X_OUT", "viz_x/data")
WALL_Z = 1.29


def codes(r, detergent=False, vesicle=False):
    tn, tags = r.tn, r.tags
    q = np.array([charge_of(n) for n in r.meta["types"]])[r.tr["types"]]
    hyd = np.isin(tn, HYDROPHOBIC)
    code = np.full(len(tn), 255, np.uint8)
    sol = tn != "H2O"
    code[sol & hyd] = 1
    code[sol & ~hyd] = 8
    code[q < 0] = 9
    code[q > 0] = 10
    code[np.isin(tn, CATIONS)] = 16
    code[np.isin(tn, ANIONS)] = 17
    code[(tags == 7) & hyd] = 2
    code[(tags == 9) & hyd] = 3
    if detergent:       # in a mixed bilayer: every molecule with fewer than two ester beads is the detergent
        lip = np.isin(tags, (1, 2))
        n_ester = np.bincount(r.mols[lip & (tn == "MeAc")], minlength=r.mols.max() + 1)
        code[lip & hyd & (n_ester[r.mols] < 2)] = 3
    if vesicle:
        code[np.isin(tags, (4, 5)) & hyd] = 4
    pep = tags == 8
    code[pep] = 24
    code[pep & hyd & ~np.char.endswith(tn.astype(str), "BB")] = 25
    code[pep & (q > 0)] = 26
    return code


def frames_at(r, times):
    return sorted(set(r.at_us(t) for t in times))


def tails_centre(P, box, code, axes):
    c = box / 2.0
    t = np.isin(code, (1, 2, 3, 4))
    for k in axes:
        c[k] = circ_mean(P[t, k], box[k])
    return c


def snap(r, f, code, centre, lo=None, size=None, extra_pts=None, extra_code=None, keep=None, **kw):
    P, box = r.frame(f)
    sel = code != 255 if keep is None else keep
    D = centred(P[sel], box, centre)
    c = code[sel]
    if extra_pts is not None:
        D = np.concatenate([extra_pts, D])
        c = np.concatenate([np.full(len(extra_pts), extra_code, np.uint8), c])
    lo = -box / 2 if lo is None else lo
    size = box if size is None else size
    return snap3(D, c, lo, size, "side", t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc, **kw)


# ------------------------------------------------------------------------------------------
def x1(run):
    r = Run(run)
    code = codes(r)
    out = []
    for f in frames_at(r, (0.0, 0.3, 1.0, 3.0, 10.0, 99.0)):
        P, box = r.frame(f)
        out.append(snap(r, f, code, largest_centre(P, box, np.nonzero(code == 1)[0])))
    return {"snaps": out}


def x2(run):
    r = Run(run)
    code = codes(r)
    xj = json.load(open(os.path.join(run, "x.json")))
    pore = xj.get("pore_xy")
    out = {"snaps": []}
    for f in frames_at(r, (0.0, 2.5, 5.0, 7.5, 99.0)):
        P, box = r.frame(f)
        c = box / 2.0
        if pore:
            c[0], c[1] = pore
        out["snaps"].append(snap(r, f, code, c))
    # every stored time point of the largest discharge, in a window of 26 r_c around the pore
    # (a steady leak, as without the Born term, has no place and no time of its own: no such view)
    ev = [e for e in xj.get("events", []) if e["n"] >= 5 and e["frame1"] - e["frame0"] <= 30]
    if ev:
        e = max(ev, key=lambda e: e["n"])
        P, box = r.frame(0)
        c = box / 2.0
        c[0], c[1] = e["xy"]
        w = np.array([26.0, 26.0, 26.0])
        fs = list(range(max(e["frame0"] - 3, 0), min(e["frame1"] + 3, r.nf - 1) + 1))
        if len(fs) > 16:
            fs = fs[::2]
        out["pore"] = [snap(r, f, code, c, lo=-w / 2, size=w) for f in fs]
    return out


def x3(run):
    r = Run(run)
    code = codes(r)
    keep = (code != 255) & (code != 16) & (code != 17)
    out = []
    for f in frames_at(r, (0.0, 1.0, 3.0, 7.0, 13.0, 99.0)):
        P, box = r.frame(f)
        out.append(snap(r, f, code, tails_centre(P, box, code, (2,)), keep=keep))
    return {"snaps": out}


def x4(run):
    r = Run(run)
    code = codes(r, detergent=True)
    keep = (code != 255) & (code != 16) & (code != 17)
    many = run.endswith("_water")
    times = (0.0, 0.5, 1.5, 3.0, 6.0, 10.0, 15.0, 99.0) if many else (0.0, 1.0, 4.0, 99.0)
    out = []
    for f in frames_at(r, times):
        P, box = r.frame(f)
        c = largest_centre(P, box, np.nonzero(np.isin(code, (1, 3)))[0]) if run.endswith("c12eo6_water") else tails_centre(P, box, code, (2,))
        # the tension-free box of a mixed bilayer can become much taller than wide: show 44 r_c of it around the layer
        zs = box[2] if many else min(box[2], 44.0)
        out.append(snap(r, f, code, c, keep=keep, lo=np.array([-box[0] / 2, -box[1] / 2, -zs / 2]), size=np.array([box[0], box[1], zs])))
    return {"snaps": out}


def g4(run):
    """Counter-test of the detergent experiment (runs/f7): a patch with free edges or a random start,
    centred on the largest aggregate; every molecule with fewer than two ester beads is the detergent."""
    r = Run(run)
    code = codes(r)
    tn, hyd = r.tn, np.isin(r.tn, HYDROPHOBIC)
    lip = np.isin(r.tags, (1, 2, 3, 4, 5, 7))
    n_ester = np.bincount(r.mols[lip & (tn == "MeAc")], minlength=r.mols.max() + 1)
    code[lip & hyd] = 1
    code[lip & hyd & (n_ester[r.mols] < 2)] = 3
    keep = (code != 255) & (code != 16) & (code != 17)
    out = []
    for f in frames_at(r, (0.0, 0.5, 2.0, 5.0, 10.0, 99.0)):
        P, box = r.frame(f)
        out.append(snap(r, f, code, largest_centre(P, box, np.nonzero(np.isin(code, (1, 3)))[0]), keep=keep))
    return {"snaps": out}


def x5(run):
    r = Run(run)
    code = codes(r)
    out = []
    for f in frames_at(r, (0.0, 0.3, 1.0, 2.5, 5.0, 7.5, 10.0, 99.0) if run.endswith("in") else (0.0, 1.0, 2.5, 5.0, 7.5, 99.0)):
        P, box = r.frame(f)
        c = box / 2.0
        oil = code == 2
        for k in (0, 1):
            c[k] = circ_mean(P[oil, k], box[k])
        c[2] = 0.0
        # the surface as a grid of marker points
        g = np.arange(0.5, box[0], 1.5)
        gx, gy = np.meshgrid(g - box[0] / 2, g - box[1] / 2)
        grid = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, WALL_Z - 0.4)], 1)
        P2 = P.copy()
        sel = code != 255
        D = np.stack([centred(P2[sel], box, c)[:, 0], centred(P2[sel], box, c)[:, 1], P2[sel, 2]], 1)   # z is not periodic
        D = np.concatenate([grid, D])
        cc = np.concatenate([np.full(len(grid), 20, np.uint8), code[sel]])
        size = np.array([box[0], box[1], 40.0])
        from export_rest import snap3 as s3
        out.append(s3(D, cc, np.array([-box[0] / 2, -box[1] / 2, 0.0]), size, "side", t_us=r.t_us(f), step=int(r.steps[f]), rc=r.rc))
    return {"snaps": out}


def x6(run):
    r = Run(run)
    code = codes(r, vesicle=True)
    # every third bead of the filling, so that a leak can be seen (code 28: the group of the peptides, of which this experiment has none)
    cargo = np.where(r.tags == 6)[0][::3]
    code[cargo] = 28
    out = []
    for f in frames_at(r, (0.0, 1.0, 3.0, 6.0, 99.0)):
        P, box = r.frame(f)
        ves = code == 4
        c = np.array([circ_mean(P[ves, k], box[k]) for k in range(3)])
        # a slab of 16 r_c through the vesicle centre is enough for the view and keeps the file small
        sel = (code != 255) & (np.abs(centred(P, box, c)[:, 1]) < 8.0)
        out.append(snap(r, f, code, c, keep=sel))
    return {"snaps": out}


JOBS = []
for s in ("random", "brick"):
    for f in ("000", "025", "050", "075", "100"):
        JOBS.append((f"x1/{s}_{f}", f"runs/x1/ol_{s}_f{f}", x1))
for k in ("imb_0", "imb_25", "imb_75", "imb_200", "imb_400", "imb_600", "noborn_0", "noborn_200"):
    JOBS.append((f"x2/{k}", f"runs/x2/{k}", x2))
for k in ("pcpg_s1", "pcpg_s2", "pc_s1", "pc_s2"):
    JOBS.append((f"x3/{k}", f"runs/x3/pex_{k}", x3))
for k in ("lmpc_r05", "lmpc_r1", "lmpc_r2", "lmpc_r4", "oln_r1", "oln_r2", "oln_r4", "c12e6_r2", "c12eo6_r1", "c12eo6_r2", "lmpc_water", "c12eo6_water"):
    JOBS.append((f"x4/{k}", f"runs/x4/{k}", x4))
for w in ("EtOH", "MeAc", "Et"):
    for s in ("none", "OLN", "OLA"):
        JOBS.append((f"x5/{w}_{s}", f"runs/x5/drop_{w}_{s}", x5))
for w in ("EtOH", "MeAc"):
    for s in ("OLNin", "OLAin"):
        JOBS.append((f"x5/{w}_{s}", f"runs/x5/drop_{w}_{s}", x5))
for k in ("CaW", "NaW"):
    JOBS.append((f"x6/{k}", f"runs/x6/fus_{k}", x6))
    JOBS.append((f"x6/b_{k}", f"runs/x6/fus2_{k}", x6))

# addendum (the three gaps of the particle set): the tell-tale runs again with AA_C07
JOBS.append(("x7/ol_brick", "runs/x7/c07_ol_f050", x1))
JOBS.append(("x7/ol_random", "runs/x7/c07_ol_random_f050", x1))
for k in ("c12eo6_r1", "c12eo6_r2", "c12eo6_water"):
    JOBS.append((f"x7/{k}", f"runs/x7/c07_{k}", x4))
for k in ("CaW", "NaW"):
    JOBS.append((f"x7/fusz_{k}", f"runs/x7/c07_fusz_{k}", x6))
# second look: periodic fatty-acid bilayers, vesicle runs with the lipids held until the ions have settled
for k in ("000", "050", "100"):
    JOBS.append((f"x7/t_ol_{k}", f"runs/x7/t_ol_{k}", x4))
for k in ("CaW", "NaW", "Ca50"):
    JOBS.append((f"x7/t_fus_{k}", f"runs/x7/t_fus_{k}", x6))

# final pass (runs/f0 ... runs/f6, one particle set for everything): X_PASS=f X_OUT=viz_f/data
FJOBS = []
for f in ("000", "025", "050", "075", "100"):
    FJOBS.append((f"x1/random_{f}", f"runs/f1/ol_random_f{f}", x1))
    FJOBS.append((f"x1/sheet_{f}", f"runs/f1/ol_sheet_f{f}", x4))
for k in ("imb_0", "imb_25", "imb_75", "imb_200", "imb_400", "imb_600", "noborn_0", "noborn_200"):
    FJOBS.append((f"x2/{k}", f"runs/f2/{k}", x2))
for k in ("pcpg_s1", "pcpg_s2", "pc_s1", "pc_s2"):
    FJOBS.append((f"x3/{k}", f"runs/f3/pex_{k}", x3))
for k in ("lmpc_r05", "lmpc_r1", "lmpc_r2", "lmpc_r4", "oln_r1", "oln_r2", "oln_r4", "c12eo6_r1", "c12eo6_r2", "c12eo6_r4", "lmpc_water", "c12eo6_water"):
    FJOBS.append((f"x4/{k}", f"runs/f4/{k}", x4))
for w in ("EtOH", "MeAc", "Et"):
    for s in ("none", "OLN", "OLA", "OLNin", "OLAin"):
        FJOBS.append((f"x5/{w}_{s}", f"runs/f5/drop_{w}_{s}", x5))
for k in ("CaW", "NaW", "Ca50"):
    FJOBS.append((f"x6/{k}", f"runs/f6/fus_{k}", x6))
for k in ("dmpc", "dmpc_dmpg", "dmpe"):
    FJOBS.append((f"x0/{k}", f"runs/f0/{k}", x4))
# counter-test of experiment 4 (runs/f7): patches with free edges, random starts, the detergent alone
for d in ("lmpc", "c12eo6", "oln"):
    for q in ("r05", "r1", "r2", "r4", "only"):
        FJOBS.append((f"x4/patch_{d}_{q}", f"runs/f7/patch_{d}_{q}", g4))
        FJOBS.append((f"x4/rand_{d}_{q}", f"runs/f7/rand_{d}_{q}", g4))
FJOBS.append(("x4/patch_dmpc", "runs/f7/patch_dmpc", g4))
if os.environ.get("X_PASS") == "f":
    JOBS = FJOBS


def main():
    pre = sys.argv[1:]
    for name, run, fn in JOBS:
        if pre and not any(name.startswith(p) for p in pre):
            continue
        dst = os.path.join(OUT, name + ".json")
        if not os.path.exists(os.path.join(run, "summary.json")):
            continue
        if fn is x2 and not os.path.exists(os.path.join(run, "x.json")):
            continue
        newest = max(os.path.getmtime(os.path.join(run, "traj.bin")), os.path.getmtime(os.path.join(run, "x.json")) if fn is x2 else 0)
        if os.path.exists(dst) and os.path.getmtime(dst) > newest:
            continue
        d = fn(run)
        size = dump(d, dst)
        print("%-18s %2d time points%s, %5d kB" % (name, len(d["snaps"]), " + %d of the pore" % len(d["pore"]) if d.get("pore") else "", size // 1024))


if __name__ == "__main__":
    main()
