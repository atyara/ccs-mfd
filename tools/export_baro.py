"""Export the barostat / membrane-tension comparison of the vesicle fusion (6.1.5) for the
fusion page.

usage: python tools/export_baro.py <out dir> <label>=<run dir> ...
       (the snapshot rows are the runs given with a trailing '*', e.g. g2*=runs/vesicle_g2)

Writes <out>/baro.json:
  runs      per label: time series of the run (vesicle.csv: cargo transfer, pore, vesicle lipids in
            the membrane; observables.csv: box edges, tension L_z (P_zz - P_lat); dent.csv: depth
            and flatness of the membrane), the setting (barostat string of meta.json) and n_cargo
  snaps     cross-sections through the vesicle centre (slab |dy| < SLAB) at SNAP_T for the starred
            runs: base64 of n*2 bytes (x, z quantised in the common window `win`) + n code bytes,
            code = fragment type + 8 * group (0 membrane, 1 vesicle outer, 2 vesicle inner, 3 cargo);
            box = the run's box at that time (drawn as outline)
"""
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap, circ_mean  # noqa: E402

SLAB = 1.6
ZOFF = 13.0
ZWIN = 72.0         # height of the cross-section window [r_c] (the box may be much taller)
SNAP_T = [0.0, 0.6, 1.2, 3.4]
TAIL = (1, 2)


def read_csv(path):
    head = open(path).readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {h: a[:, k] for k, h in enumerate(head)}


def at_steps(o, steps, key):
    k = np.clip(np.searchsorted(o["step"], steps), 0, len(o["step"]) - 1)
    return o[key][k]


def series(run):
    s = read_csv(os.path.join(run, "vesicle.csv"))
    meta = json.load(open(os.path.join(run, "meta.json")))
    st = s["step"].astype(np.int64)
    res = {"time_us": s["time_us"], "cargo_trans": s["cargo_trans"], "pore": s["pore"],
           "out_mem": s["out_mem"], "in_mem": s["in_mem"], "out_up": s["out_up"], "in_up": s["in_up"]}
    o = read_csv(os.path.join(run, "observables.csv"))
    rc_nm = meta["rc_angstrom"] / 10.0
    if "lx" in o:
        res["lx_nm"] = at_steps(o, st, "lx") * rc_nm
        res["lz_nm"] = at_steps(o, st, "lz") * rc_nm
        g = o["lz"] * (o["p_zz"] - o["p_lat"])
        g[(o["p_zz"] == 0) & (o["p_lat"] == 0)] = np.nan  # barostat not yet sampling
        # running mean over 10 samples (1000 steps) against the noise of single windows
        ok = np.isfinite(g)
        gs = np.convolve(np.where(ok, g, 0.0), np.ones(10), mode="same") / np.maximum(np.convolve(ok * 1.0, np.ones(10), mode="same"), 1)
        gs[~ok] = np.nan
        res["gamma"] = at_steps({"step": o["step"], "g": gs}, st, "g")
    else:
        lb = meta.get("box") or meta.get("lbox")
        res["lx_nm"] = np.full(len(st), float(lb[0]) * rc_nm if lb else np.nan)
    dpath = os.path.join(run, "dent.csv")
    if os.path.exists(dpath):
        d = read_csv(dpath)
        res["depth_nm"] = at_steps(d, st, "depth") * rc_nm
        res["flat"] = at_steps(d, st, "flat")
    out = {k: [None if not np.isfinite(x) else round(float(x), 4) for x in v] for k, v in res.items()}
    return out, meta


def snapshots(run, times):
    tr = open_traj(os.path.join(run, "traj.bin"))
    meta = json.load(open(os.path.join(run, "meta.json")))
    types, tags, fr = tr["types"], tr["tags"], tr["frames"]
    group = np.select([np.isin(tags, (1, 2)), tags == 4, tags == 5, tags == 6], [0, 1, 2, 3], 255)
    show = group != 255
    code = (types + 8 * np.where(show, group, 0)).astype(np.uint8)
    mem_tail = np.nonzero(np.isin(tags, (1, 2)) & np.isin(types, TAIL))[0]
    ves = np.nonzero(np.isin(tags, (4, 5)))[0]
    steps = np.array(fr["step"], dtype=np.int64)
    t_us = steps * meta["step_ns"] * 1e-3
    want = [int(np.argmin(np.abs(t_us - t))) for t in times]
    res = []
    cen = None
    prev_box = None
    for f in range(max(want) + 1):
        lbox = frame_box(tr, f)
        if prev_box is not None and cen is not None:
            cen = cen * (lbox / prev_box)
        prev_box = lbox
        if f % 5 and f not in want:
            continue
        p = np.asarray(fr[f]["pos"], dtype=np.float64)
        pv = p[ves]
        if cen is None:
            cen = np.array([circ_mean(pv[:, k], lbox[k]) for k in range(3)])
        for _ in range(2):
            d = wrap(pv - cen, lbox)
            near = (np.abs(d[:, 0]) < 0.3 * lbox[0]) & (np.abs(d[:, 1]) < 0.3 * lbox[1])
            if near.sum() > 50:
                cen[:2] = cen[:2] + d[near, :2].mean(0)
        if f not in want:
            continue
        zc = circ_mean(p[mem_tail, 2], lbox[2])
        c = np.array([cen[0], cen[1], zc - ZOFF])
        d = wrap(p - c, lbox)
        inside = show & (np.abs(d[:, 1]) < SLAB)
        res.append(dict(t_us=round(float(t_us[f]), 3), box=[round(float(lbox[0]), 3), round(float(lbox[2]), 3)],
                        d=d[inside][:, [0, 2]], code=code[inside]))
    return res


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    runs, snaps, rc = {}, {}, None
    for arg in sys.argv[2:]:
        lab, run = arg.split("=", 1)
        star = lab.endswith("*")
        lab = lab.rstrip("*")
        s, meta = series(run)
        rc = meta["rc_angstrom"]
        runs[lab] = dict(series=s, barostat=meta.get("barostat", "off"), step_ns=meta["step_ns"])
        if star:
            snaps[lab] = snapshots(run, SNAP_T)
        print(lab, run, "frames", len(s["time_us"]), "snapshots" if star else "")
    allb = np.array([sn["box"] for v in snaps.values() for sn in v])
    win = allb.max(0) if len(allb) else np.array([70.0, ZWIN])
    win[1] = min(win[1], ZWIN)
    for lab, v in snaps.items():
        for sn in v:
            d, code = sn.pop("d"), sn.pop("code")
            keep = (np.abs(d[:, 0]) < 0.5 * win[0]) & (np.abs(d[:, 1]) < 0.5 * win[1])
            q = np.clip(np.floor((d[keep] / win + 0.5) * 256), 0, 255).astype(np.uint8)
            sn["n"] = int(len(q))
            sn["b64"] = base64.b64encode(q.tobytes() + code[keep].tobytes()).decode()
    res = dict(rc=rc, win=[round(float(x), 3) for x in win], slab=SLAB, zoff=ZOFF, snap_t=SNAP_T, runs=runs, snaps=snaps)
    path = os.path.join(out, "baro.json")
    json.dump(res, open(path, "w"), separators=(",", ":"))
    print(path, os.path.getsize(path) // 1024, "KB, window", win)


if __name__ == "__main__":
    main()
