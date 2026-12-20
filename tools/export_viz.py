"""Export simulation output (runs/*) into compact JSON for the web visualisation.

usage: python tools/export_viz.py <runs dir> <out dir>

Writes
  membrane.json  – DMPC 1600: time frames (lipids + water subset, uint8 coords),
                   final frame with all beads (uint16 coords), density profiles
  series.json    – lipid series 1400..2400: thickness, area per lipid, cross-section
                   slices of the final frames (uint8), profiles
  flipflop.json  – leaflet exchange over 4.2 us
"""
import base64
import csv
import json
import os
import struct
import sys

import numpy as np

# fragment type order of mfd_params::MEMBRANE_FRAGMENTS
TYPES = ["H2O", "Et", "MeAc", "DMPN", "TriMeNH2P"]


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def read_traj(path):
    b = open(path, "rb").read()
    assert b[:8] == b"MFDTRJ02", path
    n = struct.unpack_from("<I", b, 8)[0]
    lbox = np.frombuffer(b, "<f4", 3, 12).copy()
    off = 24
    ids = np.frombuffer(b, "<u4", n, off); off += 4 * n
    types = np.frombuffer(b, "u1", n, off); off += n
    tags = np.frombuffer(b, "u1", n, off); off += n
    mols = np.frombuffer(b, "<u4", n, off); off += 4 * n
    fsize = 8 + 12 * n
    nf = (len(b) - off) // fsize
    steps = np.empty(nf, np.int64)
    pos = np.empty((nf, n, 3), np.float32)
    for f in range(nf):
        o = off + f * fsize
        steps[f] = struct.unpack_from("<Q", b, o)[0]
        pos[f] = np.frombuffer(b, "<f4", 3 * n, o + 8).reshape(n, 3)
    return dict(n=n, lbox=lbox, ids=ids, types=types, tags=tags, mols=mols, steps=steps, pos=pos)


def read_final(path):
    b = open(path, "rb").read()
    assert b[:8] == b"MFDFIN01", path
    n = struct.unpack_from("<I", b, 8)[0]
    step = struct.unpack_from("<Q", b, 12)[0]
    lbox = np.frombuffer(b, "<f4", 3, 20).copy()
    off = 32
    types = np.frombuffer(b, "u1", n, off); off += n
    tags = np.frombuffer(b, "u1", n, off); off += n
    pos = np.frombuffer(b, "<f4", 3 * n, off).reshape(n, 3)
    return dict(n=n, step=step, lbox=lbox, types=types, tags=tags, pos=pos)


def read_csv(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        rows = [[float(x) for x in row] for row in r]
    return head, np.array(rows)


def mid_z(pos, types, lz):
    """Bilayer mid-plane: circular mean of the hydrophobic beads' z."""
    hyd = (types == 1) | (types == 2)
    ang = pos[hyd, 2] / lz * 2 * np.pi
    a = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return (a / (2 * np.pi) * lz) % lz


def centred(pos, types, lbox):
    """Shift z so that the bilayer mid-plane sits in the middle of the box."""
    zc = mid_z(pos, types, lbox[2])
    p = pos.copy()
    p[:, 2] = (p[:, 2] - zc + 0.5 * lbox[2]) % lbox[2]
    return p


def q8(p, lbox):
    return np.clip(np.floor(p / lbox * 256.0), 0, 255).astype(np.uint8)


def q16(p, lbox):
    return np.clip(np.floor(p / lbox * 65536.0), 0, 65535).astype(np.uint16)


def slice_xz(final, half_width=1.6):
    """Thesis-style cross-section: beads with |y - L/2| < half_width, as (x, z) uint8 + code."""
    lbox = final["lbox"]
    p = centred(final["pos"], final["types"], lbox)
    sel = np.abs(p[:, 1] - 0.5 * lbox[1]) < half_width
    # back-to-front order (painter): far side (small y) first
    idx = np.nonzero(sel)[0]
    idx = idx[np.argsort(p[idx, 1])]
    xz = q8(p[idx][:, [0, 2]], lbox[[0, 2]])
    depth = np.clip((p[idx, 1] - (0.5 * lbox[1] - half_width)) / (2 * half_width) * 255, 0, 255).astype(np.uint8)
    code = (final["types"][idx] + 8 * final["tags"][idx]).astype(np.uint8)
    return dict(n=int(len(idx)), xz=b64(xz), depth=b64(depth), code=b64(code))


def head_edges(z, y, f, inner):
    """Distance between the two points where y crosses f * max: inner = head-free core
    (scanning from the mid-plane outwards), outer = outer flanks of the head layers."""
    out = []
    for side in (-1, 1):
        m = (z * side) >= 0
        zz, yy = np.abs(z[m]), y[m]
        o = np.argsort(zz)
        zz, yy = zz[o], yy[o]
        thr, ip = f * yy.max(), int(np.argmax(yy))
        if inner:
            k = int(np.argmax(yy >= thr))
            out.append(np.interp(thr, [yy[k - 1], yy[k]], [zz[k - 1], zz[k]]) if k > 0 else zz[k])
        else:
            k = ip + int(np.argmax(yy[ip:] < thr))
            out.append(np.interp(thr, [yy[k], yy[k - 1]], [zz[k], zz[k - 1]]))
    return float(out[0] + out[1])


def thickness_defs(run):
    """Alternative thickness definitions from profiles.csv [A]."""
    head, a = read_csv(os.path.join(run, "profiles.csv"))
    col = {h: a[:, k] for k, h in enumerate(head)}
    z, heads = col["z_A"], col["DMPN"] + col["TriMeNH2P"]
    peaks = [z[(z * sd) > 0][np.argmax(heads[(z * sd) > 0])] for sd in (-1, 1)]
    return dict(core10=round(head_edges(z, heads, 0.1, True), 2), core20=round(head_edges(z, heads, 0.2, True), 2),
                head_peaks=round(float(abs(peaks[1] - peaks[0])), 2))


SENS = [  # (run dir, label as HTML) of the sensitivity study (1600 DMPC, protocol of 6.1.2)
    ("flipflop_1600", "Referenz (Seed 1)"),
    ("pv_seed2", "Seed 2"),
    ("pv_seed3", "Seed 3"),
    ("flipflop_1600_noelec", "ohne Elektrostatik"),
    ("pv_kt1", "k<sub>B</sub>T* = 1,0 statt 1,04"),
    ("pv_T298", "alles bei 298 K (a<sub>ij</sub> und k<sub>B</sub>T*)"),
    ("pv_lambda05", "λ = 0,5 statt 0,65"),
    ("pv_masses", "Massen nach Molmasse"),
    ("pv_kt12", "k<sub>B</sub>T* = 1,2 (Empfindlichkeit)"),
    ("pv_r0_075", "Bindungslänge r<sub>0</sub> = 0,75"),
    ("pv_r0_05", "Bindungslänge r<sub>0</sub> = 0,5"),
    ("pv_r0_04", "Bindungslänge r<sub>0</sub> = 0,4"),
    ("pv_r0_025", "Bindungslänge r<sub>0</sub> = 0,25"),
    ("pv_r0zero", "Bindungslänge r<sub>0</sub> = 0"),
]

R0_SCAN = [("flipflop_1600", "MFsim"), ("pv_r0_075", "0,75"), ("pv_r0_05", "0,5"), ("pv_r0_04", "0,4"), ("pv_r0_025", "0,25"), ("pv_r0zero", "0")]


def r0_scan(runs):
    out = []
    for d, label in R0_SCAN:
        path = os.path.join(runs, d, "membrane.csv")
        if os.path.exists(path):
            _, m = read_csv(path)
            k = sorted(set(range(0, len(m), 5)) | {len(m) - 1})  # every 5th row plus the final one
            out.append(dict(label=label, t_us=[round(x, 3) for x in m[k, 1]], other=[int(x) for x in m[k, 3]]))
    return out


def series_alt(runs, prefix):
    out = []
    for n in [1400, 1600, 1700, 1800, 2000, 2200, 2400]:
        r = os.path.join(runs, f"{prefix}_{n}")
        if not os.path.exists(os.path.join(r, "summary.json")):
            continue
        s = json.load(open(os.path.join(r, "summary.json")))
        e = dict(lipids=n, area_thesis=s["area_per_lipid_thesis_A2"], hydrophobic=s["hydrophobic_thickness_A"], total=s["total_thickness_A"],
                 other=int(s["flipflop_other_leaflet"]))
        e.update(thickness_defs(r))
        out.append(e)
    return out


def sensitivity(runs):
    out = []
    for d, label in SENS:
        r = os.path.join(runs, d)
        if not os.path.exists(os.path.join(r, "summary.json")):
            continue
        s = json.load(open(os.path.join(r, "summary.json")))
        e = dict(run=d, label=label, hyd=round(s["hydrophobic_thickness_A"], 2), total=round(s["total_thickness_A"], 2),
                 other=int(s["flipflop_other_leaflet"]), transitions=int(s["flipflop_transitions"]))
        e.update(thickness_defs(r))
        out.append(e)
    return out


def profiles(run):
    head, a = read_csv(os.path.join(run, "profiles.csv"))
    return {h: [round(float(v), 4) for v in a[:, k]] for k, h in enumerate(head)}


def rate(log, key):
    import re
    txt = open(log, encoding="utf-8", errors="replace").read()
    m = re.search(key, txt)
    return float(m.group(1)) if m else None


def bench(runs):
    """Steps per second, 225 600 beads, from the benchmark logs."""
    items = [
        ("DMPC-Membran, CPU", "log_bench_cpu.txt", r"\(([0-9.]+) steps/s", False),
        ("DMPC-Membran, GPU", "log_bench_gpu.txt", r"\(([0-9.]+) steps/s", True),
        ("DPD-Fluid (a = 25), CPU", "log_eos_cpu.txt", r"timing run: .*-> ([0-9.]+) steps/s", False),
        ("DPD-Fluid (a = 25), GPU", "log_eos_gpu.txt", r"timing run: .*-> ([0-9.]+) steps/s", True),
    ]
    out = []
    for label, f, key, gpu in items:
        path = os.path.join(runs, f)
        if os.path.exists(path):
            v = rate(path, key)
            if v:
                out.append(dict(label=label, v=v, gpu=gpu))
    return out


def main():
    runs, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)

    # ---------------------------------------------------------------- DMPC 1600
    r = os.path.join(runs, "dmpc_1600")
    tr = read_traj(os.path.join(r, "traj.bin"))
    fin = read_final(os.path.join(r, "final.bin"))
    summ = json.load(open(os.path.join(r, "summary.json")))
    meta = json.load(open(os.path.join(r, "meta.json")))
    lbox = tr["lbox"]
    lip = tr["tags"] != 0
    wat = ~lip
    want = [0, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
    frames = []
    for s in want:
        f = int(np.argmin(np.abs(tr["steps"] - s)))
        p = centred(tr["pos"][f], tr["types"], lbox)
        frames.append(dict(step=int(tr["steps"][f]), t_us=round(float(tr["steps"][f]) * meta["step_ns"] * 1e-3, 4),
                           lip=b64(q8(p[lip], lbox)), wat=b64(q8(p[wat], lbox))))
    pf = centred(fin["pos"], fin["types"], fin["lbox"])
    code = (fin["types"] + 8 * fin["tags"]).astype(np.uint8)
    obs_h, obs = read_csv(os.path.join(r, "observables.csv"))
    mem = dict(
        box=[float(x) for x in lbox], rc=meta["rc_angstrom"], step_ns=meta["step_ns"], types=TYPES,
        n_lip_beads=int(lip.sum()), n_wat=int(wat.sum()), water_stride=meta["water_stride"],
        lip_code=b64((tr["types"][lip] + 8 * tr["tags"][lip]).astype(np.uint8)),
        frames=frames,
        final=dict(n=int(fin["n"]), pos=b64(q16(pf, fin["lbox"])), code=b64(code)),
        summary=summ, profiles=profiles(r),
        obs=dict(t_us=[round(x, 4) for x in obs[:, 1]], kT=[round(x, 5) for x in obs[:, 2]], p=[round(x, 4) for x in obs[:, 3]]),
    )
    mem["bench"] = bench(runs)
    json.dump(mem, open(os.path.join(out, "membrane.json"), "w"), separators=(",", ":"))

    # ---------------------------------------------------------------- lipid series
    series = []
    for n in [1400, 1600, 1700, 1800, 2000, 2200, 2400]:
        r = os.path.join(runs, f"dmpc_{n}")
        s = json.load(open(os.path.join(r, "summary.json")))
        fin = read_final(os.path.join(r, "final.bin"))
        _, m = read_csv(os.path.join(r, "membrane.csv"))
        series.append(dict(
            lipids=n, box=[float(x) for x in fin["lbox"]], rc=s["rc_angstrom"],
            area_thesis=s["area_per_lipid_thesis_A2"], area_leaflet=s["area_per_lipid_leaflet_A2"],
            hydrophobic=s["hydrophobic_thickness_A"], total=s["total_thickness_A"],
            head_head=s["head_head_A"], water_half=s["water_half_A"],
            holes=float(m[-1, 5]), aggregates=int(m[-1, 6]), steps_per_s=s["steps_per_second"],
            slice=slice_xz(fin), profiles=profiles(r), **thickness_defs(r),
        ))
    json.dump(dict(series=series, r05=series_alt(runs, "r0half_dmpc"), r00=series_alt(runs, "r0zero_dmpc")), open(os.path.join(out, "series.json"), "w"), separators=(",", ":"))

    # ---------------------------------------------------------------- flip-flop
    r = os.path.join(runs, "flipflop_1600")
    s = json.load(open(os.path.join(r, "summary.json")))
    h, m = read_csv(os.path.join(r, "membrane.csv"))
    ff = dict(t_us=[round(x, 4) for x in m[:, 1]], other=[int(x) for x in m[:, 3]], transitions=[int(x) for x in m[:, 4]],
              holes=[round(x, 4) for x in m[:, 5]], summary=s)
    r2 = os.path.join(runs, "flipflop_1600_noelec")
    if os.path.exists(r2):
        _, m2 = read_csv(os.path.join(r2, "membrane.csv"))
        ff["noelec"] = dict(t_us=[round(x, 4) for x in m2[:, 1]], other=[int(x) for x in m2[:, 3]], transitions=[int(x) for x in m2[:, 4]])
    ff["sens"] = sensitivity(runs)
    ff["r0"] = r0_scan(runs)
    json.dump(ff, open(os.path.join(out, "flipflop.json"), "w"), separators=(",", ":"))
    for f in ["membrane.json", "series.json", "flipflop.json"]:
        print(f, os.path.getsize(os.path.join(out, f)) // 1024, "KB")


if __name__ == "__main__":
    main()
