"""Export the micelle + membrane run (runs/micelle) for the web visualisation.

usage: python tools/export_fusion.py <run dir> <out dir> [<second-seed run dir>]

Writes fusion.json:
  win        window size [r_c] (x, y, z) around the micelle used for the animation
  frames     per frame: step, t_us, n, xyz (uint8 b64, window coords), code (uint8 b64)
             code = type + 8 * group (group 0 membrane lower, 1 membrane upper, 2 micelle)
  keys       key frames (full box, uint8, centred on the micelle / mid-plane - 6.5 r_c)
  series     fusion.csv columns (contact, in_micelle, proximal, distal, com_dz, spread)
  seed2      the same series of a second run, if given
"""
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from export_viz import read_traj  # noqa: E402
from fusion_analysis import circ_mean, wrap  # noqa: E402


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def read_csv(path):
    head = open(path).readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {h: a[:, k] for k, h in enumerate(head)}


def series_of(run):
    s = read_csv(os.path.join(run, "fusion.csv"))
    return {k: [round(float(x), 4) for x in s[k]] for k in ("time_us", "contact", "in_micelle", "proximal", "distal", "com_dz", "spread")}


def main():
    run, out = sys.argv[1], sys.argv[2]
    run2 = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(out, exist_ok=True)
    tr = read_traj(os.path.join(run, "traj.bin"))
    meta = json.load(open(os.path.join(run, "meta.json")))
    lbox = tr["lbox"].astype(np.float64)
    types, tags = tr["types"], tr["tags"]
    lip = tags != 0
    group = np.where(tags == 7, 2, np.where(tags == 2, 1, 0)).astype(np.uint8)
    code_all = (types + 8 * group).astype(np.uint8)
    mem_tail = np.isin(types, (1, 2)) & np.isin(tags, (1, 2))
    mic = tags == 7
    mic_head = mic & (types == 4)
    W = np.array([24.0, 24.0, 26.0])
    ZOFF = 6.5  # window centre below the membrane mid-plane [r_c]

    steps = tr["steps"]
    t_us = steps * meta["step_ns"] * 1e-3
    # frame selection: dense while the micelle merges, sparser afterwards
    ser = read_csv(os.path.join(run, "fusion.csv"))
    st_ser = ser["step"]
    k_on = int(np.argmax(ser["contact"] > 20))
    k_done = int(np.argmax(ser["in_micelle"] == 0)) if (ser["in_micelle"] == 0).any() else len(st_ser) - 1
    s_on, s_done = st_ser[max(0, k_on - 5)], st_ser[min(len(st_ser) - 1, k_done + 5)]
    sel = [f for f in range(len(steps)) if (s_on <= steps[f] <= s_done and f % 2 == 0) or (steps[f] < s_on and f % 4 == 0) or (steps[f] > s_done and f % 6 == 0)]
    if sel[-1] != len(steps) - 1:
        sel.append(len(steps) - 1)

    # window centre: micelle heads (x, y) of the first frame, mid-plane - 6 r_c (z); fixed in time
    p0 = tr["pos"][0].astype(np.float64)
    cx, cy = circ_mean(p0[mic_head, 0], lbox[0]), circ_mean(p0[mic_head, 1], lbox[1])
    frames, keys = [], []
    for f in sel:
        p = tr["pos"][f].astype(np.float64)
        zc = circ_mean(p[mem_tail, 2], lbox[2])
        c = np.array([cx, cy, zc - ZOFF])
        d = wrap(p - c, lbox)  # window coordinates, centred
        inside = lip & np.all(np.abs(d) < W / 2, axis=1)
        q = np.clip(np.floor((d[inside] / W + 0.5) * 256), 0, 255).astype(np.uint8)
        frames.append(dict(step=int(steps[f]), t_us=round(float(t_us[f]), 4), n=int(inside.sum()),
                           xyz=b64(q), code=b64(code_all[inside])))
    # key frames: full-box positions relative to the same centre (uint16), lipids only
    series = series_of(run)
    tt = np.array(series["time_us"])
    prox = np.array(series["proximal"]) + np.array(series["distal"])
    n_mic = int(mic_head.sum())
    contact = np.array(series["contact"])

    def first(cond):
        k = np.nonzero(cond)[0]
        return int(k[0]) if len(k) else len(tt) - 1

    picks = [0, first(contact > 20), first(prox >= 0.1 * n_mic), first(prox >= 0.5 * n_mic), first(prox >= 0.9 * n_mic), len(tt) - 1]
    for k in picks:
        f = int(np.argmin(np.abs(steps - series_step(run, k))))
        p = tr["pos"][f].astype(np.float64)
        zc = circ_mean(p[mem_tail, 2], lbox[2])
        c = np.array([cx, cy, zc - ZOFF])
        d = wrap(p[lip] - c, lbox)
        q = np.clip(np.floor((d / lbox + 0.5) * 256), 0, 255).astype(np.uint8)
        keys.append(dict(step=int(steps[f]), t_us=round(float(t_us[f]), 4), xyz=b64(q)))
    res = dict(box=[float(x) for x in lbox], win=[float(x) for x in W], rc=meta["rc_angstrom"], step_ns=meta["step_ns"],
               n_micelle=n_mic, n_lip_beads=int(lip.sum()), key_code=b64(code_all[lip]), frames=frames, keys=keys,
               series=series, summary=json.load(open(os.path.join(run, "summary.json"))))
    if run2:
        res["seed2"] = series_of(run2)
    path = os.path.join(out, "fusion.json")
    json.dump(res, open(path, "w"), separators=(",", ":"))
    print(path, os.path.getsize(path) // 1024, "KB,", len(frames), "frames, keys at", [k["t_us"] for k in keys])


_csv_cache = {}


def series_step(run, k):
    if run not in _csv_cache:
        _csv_cache[run] = read_csv(os.path.join(run, "fusion.csv"))["step"]
    return _csv_cache[run][k]


if __name__ == "__main__":
    main()
