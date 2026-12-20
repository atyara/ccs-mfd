"""Export the water-filled vesicle + membrane run (thesis 6.1.5) for the web visualisation.

usage: python tools/export_vesicle.py <run dir> <out dir> [<label>=<run dir> ...]

Writes <out>/vesicle.json and <out>/vesicle.b64.txt (the binary blob below, base64-encoded):
  vesicle.json  box, rc, step_ns, series (vesicle.csv of the main run), other runs' series,
                frames: per animation frame step, t_us, n and the byte offset of its block in
                the blob; keys: thesis time points with the offset of a top-view image
  blob          per frame: n * 3 bytes xyz (uint8 window coordinates: whole box around the
                vesicle centre, slab |y| < SLAB) followed by n bytes code;
                per key: TOP x TOP bytes code image of the lipids seen from above (0 = empty), then
                TOP x TOP bytes: number of cargo beads above that lipid surface (clipped at 255)
  code = fragment type + 8 * group, group 0 membrane, 1 vesicle outer, 2 vesicle inner, 3 cargo
"""
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, wrap, circ_mean, midplane_grid, cells  # noqa: E402

SLAB = 1.6          # half thickness of the cross-section slab [r_c]
ZOFF = 13.0         # window centre below the membrane mid-plane [r_c]
TOP = 256           # top-view image size [px]
THESIS_T = [0.01, 0.08, 0.47, 0.60, 0.94, 3.40]


def read_csv(path):
    head = open(path).readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {h: a[:, k] for k, h in enumerate(head)}


def series_of(run):
    s = read_csv(os.path.join(run, "vesicle.csv"))
    keep = ("time_us", "head_contact", "contact", "out_mem", "in_mem", "out_up", "in_up", "mem_down",
            "cargo_trans", "cargo_lumen", "cargo_out", "water_cross", "pore", "com_dz", "bulge")
    res = {k: [round(float(x), 4) for x in s[k]] for k in keep}
    # box edge lengths under a barostat (observables.csv, matched by step)
    obs = os.path.join(run, "observables.csv")
    if os.path.exists(obs):
        o = read_csv(obs)
        if "lx" in o:
            st = s["step"].astype(np.int64)
            k = np.clip(np.searchsorted(o["step"], st), 0, len(o["step"]) - 1)
            res["lx"] = [round(float(x), 3) for x in o["lx"][k]]
            res["lz"] = [round(float(x), 3) for x in o["lz"][k]]
            res["gamma"] = [round(float(x), 4) for x in (o["lz"] * (o["p_zz"] - o["p_lat"]))[k]]
    return res


def top_view(p, code, zkey, lbox, c, haze=None, win=None):
    """Opaque view from above: code of the highest lipid bead per pixel (discs of radius 0.5 r_c);
    with haze = (positions, heights) also the number of those beads above the lipid surface per pixel.
    The image covers the window `win` (default: the box) around c."""
    win = lbox if win is None else win
    d = wrap(p - c, lbox)
    px = (d[:, 0] / win[0] + 0.5) * TOP
    py = (0.5 - d[:, 1] / win[1]) * TOP  # y up in the image
    r = 0.5 / win[0] * TOP
    rr = int(np.ceil(r))
    depth = np.full(TOP * TOP, -np.inf)
    img = np.zeros(TOP * TOP, np.uint8)
    offs = [(i, j) for i in range(-rr, rr + 1) for j in range(-rr, rr + 1) if i * i + j * j <= r * r + 0.5]
    flats = []
    for i, j in offs:
        fx = np.clip(np.floor(px).astype(int) + i, 0, TOP - 1)
        fy = np.clip(np.floor(py).astype(int) + j, 0, TOP - 1)
        f = fy * TOP + fx
        np.maximum.at(depth, f, zkey)
        flats.append(f)
    for f in flats:
        m = zkey >= depth[f]
        img[f[m]] = code[m]
    if haze is None:
        return img, None
    hp, hz = haze
    d = wrap(hp - c, lbox)
    fx = np.clip(np.floor((d[:, 0] / win[0] + 0.5) * TOP).astype(int), 0, TOP - 1)
    fy = np.clip(np.floor((0.5 - d[:, 1] / win[1]) * TOP).astype(int), 0, TOP - 1)
    f = fy * TOP + fx
    above = hz > depth[f]
    cnt = np.bincount(f[above], minlength=TOP * TOP)
    return img, np.minimum(cnt, 255).astype(np.uint8)


def main():
    run, out = sys.argv[1], sys.argv[2]
    others = [a.split("=", 1) for a in sys.argv[3:]]
    os.makedirs(out, exist_ok=True)
    tr = open_traj(os.path.join(run, "traj.bin"))
    meta = json.load(open(os.path.join(run, "meta.json")))
    boxes = np.array([frame_box(tr, f) for f in range(tr["nf"])])
    win = boxes.max(0)  # fixed window (the box changes under a barostat)
    types, tags, fr = tr["types"], tr["tags"], tr["frames"]
    group = np.select([np.isin(tags, (1, 2)), tags == 4, tags == 5, tags == 6], [0, 1, 2, 3], 255)
    show = group != 255
    code = (types + 8 * np.where(show, group, 0)).astype(np.uint8)
    mem_tail = np.nonzero(np.isin(tags, (1, 2)) & np.isin(types, (1, 2)))[0]
    ves = np.nonzero(np.isin(tags, (4, 5)))[0]
    cargo = np.nonzero(tags == 6)[0]
    steps = np.array(fr["step"], dtype=np.int64)
    t_us = steps * meta["step_ns"] * 1e-3
    ser = read_csv(os.path.join(run, "vesicle.csv"))
    # frame selection: dense around pore formation and opening, sparse elsewhere, thesis times exact
    k_pore = int(np.argmax(ser["pore"] > 4)) if (ser["pore"] > 4).any() else len(ser["pore"]) // 4
    t_p = ser["time_us"][k_pore]
    sel = set()
    for f in range(len(steps)):
        t = t_us[f]
        if t_p - 0.25 <= t <= t_p + 0.75:
            if f % 3 == 0:
                sel.add(f)
        elif f % 12 == 0:
            sel.add(f)
    key_f = [int(np.argmin(np.abs(t_us - t))) for t in THESIS_T]
    sel |= set(key_f) | {0, len(steps) - 1}
    sel = sorted(sel)

    blob = bytearray()
    frames, keys = [], []
    cen = None
    zc_u = None
    cz_u = None
    prev = None
    for f in range(len(steps)):
        p = np.asarray(fr[f]["pos"], dtype=np.float64)
        lbox = boxes[f]
        sc = lbox / boxes[f - 1] if f > 0 else np.ones(3)
        zc = circ_mean(p[mem_tail, 2], lbox[2])
        # unwrapped cargo heights (to keep wrapped-around cargo out of the view from above)
        if prev is None:
            zc_u, cz_u = zc, p[cargo, 2].copy()
        else:
            zc_u = zc_u * sc[2] + wrap(zc - prev[0] * sc[2], lbox[2])
            cz_u = cz_u * sc[2] + wrap(p[cargo, 2] - prev[1] * sc[2], lbox[2])
        prev = (zc, p[cargo, 2].copy())
        if cen is not None:
            cen = cen * sc
        if f not in sel:
            continue
        pv = p[ves]
        if cen is None:
            cen = np.array([circ_mean(pv[:, k], lbox[k]) for k in range(3)])
        for _ in range(2):
            cen = cen + wrap(pv - cen, lbox).mean(0)
        c = np.array([cen[0], cen[1], zc - ZOFF])
        d = wrap(p - c, lbox)
        inside = show & (np.abs(d[:, 1]) < SLAB)
        q = np.clip(np.floor((d[inside] / win + 0.5) * 256), 0, 255).astype(np.uint8)
        off = len(blob)
        blob += q.tobytes() + code[inside].tobytes()
        frames.append(dict(step=int(steps[f]), t_us=round(float(t_us[f]), 4), n=int(inside.sum()), off=off,
                           box=[round(float(x), 3) for x in lbox]))
        if f in key_f:
            dzg, nx, ny = midplane_grid(p[mem_tail], zc, lbox)
            h_c = (cz_u - zc_u)
            lipv = show.copy()
            lipv[cargo] = False
            # cargo that reached the top only via the periodic boundary (unwrapped far below) stays out
            ok = h_c > -0.6 * lbox[2]
            img, haze = top_view(p[lipv], code[lipv], d[lipv, 2], lbox, c, haze=(p[cargo][ok], d[cargo][ok, 2]), win=win)
            off = len(blob)
            blob += img.tobytes() + haze.tobytes()
            keys.append(dict(step=int(steps[f]), t_us=round(float(t_us[f]), 4), thesis=THESIS_T[key_f.index(f)], frame=len(frames) - 1, top=off))
    res = dict(box=[float(x) for x in win], rc=meta["rc_angstrom"], step_ns=meta["step_ns"], slab=SLAB, zoff=ZOFF, top=TOP,
               n_out=int((tags[ves] == 4).sum() // 16), n_in=int((tags[ves] == 5).sum() // 16), n_cargo=int(len(cargo)),
               frames=frames, keys=keys, series=series_of(run), runs={lab: series_of(r) for lab, r in others},
               summary=json.load(open(os.path.join(run, "summary.json"))))
    json.dump(res, open(os.path.join(out, "vesicle.json"), "w"), separators=(",", ":"))
    open(os.path.join(out, "vesicle.b64.txt"), "wb").write(base64.b64encode(bytes(blob)))
    print(os.path.join(out, "vesicle.json"), os.path.getsize(os.path.join(out, "vesicle.json")) // 1024, "KB;",
          "vesicle.b64.txt", len(blob) // 1024, "KB raw,", len(frames), "frames, keys at", [k["t_us"] for k in keys])


if __name__ == "__main__":
    main()
