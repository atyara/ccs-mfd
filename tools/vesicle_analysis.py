"""Water-filled vesicle + membrane fusion analysis (thesis 6.1.5) on a traj.bin (MFDTRJ02/03).

usage: python tools/vesicle_analysis.py <run dir> [--every k]

Per frame (written to <run>/vesicle.csv):
  head_contact   vesicle head beads within 1 r_c of a membrane head bead
  contact        vesicle tail beads within 1 r_c of a membrane tail bead (hydrophobic contact)
  out_mem/in_mem vesicle outer/inner leaflet lipids in the membrane plane
                 (tail centre within 2.5 r_c of the local mid-plane)
  out_up/in_up   vesicle outer/inner leaflet lipids with the head above the mid-plane (trans side)
  mem_down       membrane lipids that left the membrane towards the vesicle (tail centre > 3 r_c below)
  cargo_trans    cargo water that crossed the membrane upwards (unwrapped height > 2.5 r_c above
                 the local mid-plane: only crossings through the membrane, not around the box)
  cargo_lumen    cargo water below the membrane inside the vesicle's outer head surface
  cargo_out      cargo water below the membrane beyond the vesicle's outer head surface + 1 r_c
                 (leaked to the surroundings)
  water_cross    outer water (sampled beads, scaled to all) that crossed the membrane since t = 0
  pore           largest open area in the membrane core [r_c^2]: 1x1 r_c columns without any
                 hydrophobic bead within 1.5 r_c of the local mid-plane, periodic clusters
  com_dz         vesicle centre of mass relative to the membrane mid-plane [r_c]
  bulge          largest upward displacement of the local mid-plane [r_c]
"""
import json
import os
import struct
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

TAIL = (1, 2)       # Et, MeAc
HEAD = 4            # TriMeNH2P (START fragment)
LOWER, UPPER, V_OUT, V_IN, CARGO, SOLVENT = 1, 2, 4, 5, 6, 0


def open_traj(path):
    """Memory-mapped MFDTRJ02/03 reader (frames are not loaded until accessed).

    Version 03 stores the box of every frame (it changes under a barostat): use
    frame_box(tr, f). tr["lbox"] is the initial box."""
    with open(path, "rb") as fh:
        head = fh.read(24)
        assert head[:8] in (b"MFDTRJ02", b"MFDTRJ03"), path
        ver = int(head[6:8])
        n = struct.unpack_from("<I", head, 8)[0]
        lbox = np.frombuffer(head, "<f4", 3, 12).astype(np.float64)
        ids = np.fromfile(fh, "<u4", n)
        types = np.fromfile(fh, "u1", n)
        tags = np.fromfile(fh, "u1", n)
        mols = np.fromfile(fh, "<u4", n)
    off = 24 + 10 * n
    if ver >= 3:
        dt = np.dtype([("step", "<u8"), ("box", "<f4", (3,)), ("pos", "<f4", (n, 3))])
    else:
        dt = np.dtype([("step", "<u8"), ("pos", "<f4", (n, 3))])
    nf = (os.path.getsize(path) - off) // dt.itemsize
    fr = np.memmap(path, dtype=dt, mode="r", offset=off, shape=(nf,))
    return dict(n=n, lbox=lbox, ids=ids, types=types, tags=tags, mols=mols, frames=fr, nf=nf, version=ver)


def frame_box(tr, f):
    """Box of frame f (initial box for version 02 files)."""
    if tr.get("version", 2) >= 3:
        return np.asarray(tr["frames"][f]["box"], dtype=np.float64)
    return tr["lbox"]


def wrap(d, l):
    return d - l * np.round(d / l)


def circ_mean(z, l):
    a = z / l * 2 * np.pi
    return (np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi) * l) % l


def cells(p, lbox, nx, ny):
    ix = np.minimum((np.mod(p[:, 0], lbox[0]) / lbox[0] * nx).astype(int), nx - 1)
    iy = np.minimum((np.mod(p[:, 1], lbox[1]) / lbox[1] * ny).astype(int), ny - 1)
    return ix, iy


def midplane_grid(p_tail, zc, lbox, cell=6.0):
    """Local mid-plane height (relative to zc) on an xy grid: median of membrane tail z per cell."""
    nx, ny = max(1, int(lbox[0] // cell)), max(1, int(lbox[1] // cell))
    ix, iy = cells(p_tail, lbox, nx, ny)
    k = ix * ny + iy
    dz = wrap(p_tail[:, 2] - zc, lbox[2])
    o = np.lexsort((dz, k))
    ks, dzs = k[o], dz[o]
    b = np.searchsorted(ks, np.arange(nx * ny + 1))
    cnt = np.diff(b)
    med = np.where(cnt > 0, dzs[np.minimum(b[:-1] + cnt // 2, len(dzs) - 1)], 0.0)
    return med.reshape(nx, ny), nx, ny


def pore_area(p_hyd, zc, dzg, lbox, nx, ny, band=1.5):
    """Largest periodic cluster of 1x1 r_c columns with no hydrophobic bead near the mid-plane."""
    gx, gy = cells(p_hyd, lbox, nx, ny)
    h = wrap(p_hyd[:, 2] - zc, lbox[2]) - dzg[gx, gy]
    near = np.abs(h) < band
    mx, my = int(lbox[0]), int(lbox[1])
    fx, fy = cells(p_hyd[near], lbox, mx, my)
    occ = np.zeros((mx, my), bool)
    occ[fx, fy] = True
    lab, nlab = ndimage.label(~occ)
    if nlab == 0:
        return 0.0, 0
    # periodic: merge labels across the edges
    parent = np.arange(nlab + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in list(zip(lab[0, :], lab[-1, :])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(nlab + 1)])
    sizes = np.bincount(roots[lab[lab > 0]], minlength=nlab + 1)
    cell_area = (lbox[0] / mx) * (lbox[1] / my)
    return float(sizes.max() * cell_area), int((sizes > 0).sum())


def analyse(run, every=1):
    tr = open_traj(os.path.join(run, "traj.bin"))
    lbox = tr["lbox"]
    types, tags, mols, fr = tr["types"], tr["tags"], tr["mols"], tr["frames"]
    lip = np.isin(tags, (LOWER, UPPER, V_OUT, V_IN))
    tail = np.isin(types, TAIL)
    mem, ves = np.isin(tags, (LOWER, UPPER)), np.isin(tags, (V_OUT, V_IN))
    mem_tail_idx = np.nonzero(mem & tail)[0]
    ves_tail_idx = np.nonzero(ves & tail)[0]
    mem_head_idx = np.nonzero(mem & (types == HEAD))[0]
    ves_head_idx = np.nonzero(ves & (types == HEAD))[0]
    hyd_idx = np.nonzero(lip & tail)[0]
    cargo_idx = np.nonzero(tags == CARGO)[0]
    water_idx = np.nonzero(tags == SOLVENT)[0]
    # lipids: index, head bead, leaflet tag
    lip_idx = np.nonzero(lip)[0]
    umols, inv = np.unique(mols[lip_idx], return_inverse=True)
    nlip = len(umols)
    head_of = np.full(nlip, -1)
    hb = lip_idx[types[lip_idx] == HEAD]
    head_of[np.searchsorted(umols, mols[hb])] = hb
    lip_tag = np.zeros(nlip, np.uint8)
    lip_tag[inv] = tags[lip_idx]
    tail_beads = lip_idx[tail[lip_idx]]
    tail_lip = np.searchsorted(umols, mols[tail_beads])
    tail_cnt = np.bincount(tail_lip, minlength=nlip).astype(np.float64)
    is_out, is_in = lip_tag == V_OUT, lip_tag == V_IN
    is_mem = np.isin(lip_tag, (LOWER, UPPER))
    inner_heads = np.nonzero(is_in)[0]
    outer_heads = np.nonzero(is_out)[0]
    cen = None
    meta = json.load(open(os.path.join(run, "meta.json")))
    stride = meta.get("water_stride", 25)

    rows = []
    prev = None
    box_prev = None
    for f in range(tr["nf"]):
        p = np.asarray(fr[f]["pos"], dtype=np.float64)
        lbox = frame_box(tr, f)
        sc = np.ones(3) if box_prev is None else lbox / box_prev  # affine box scaling since the last frame
        box_prev = lbox
        zc_now = circ_mean(p[mem_tail_idx, 2], lbox[2])
        # unwrapped bookkeeping (every frame, also the skipped ones); under a barostat the
        # positions were scaled with the box, so the displacement is taken from the scaled
        # previous position
        if prev is None:
            zc_u = zc_now
            cz_u = p[cargo_idx, 2].copy()
            wz_u = p[water_idx, 2].copy()
        else:
            s2 = sc[2]
            zc_u = zc_u * s2 + wrap(zc_now - prev["zc"] * s2, lbox[2])
            cz_u = cz_u * s2 + wrap(p[cargo_idx, 2] - prev["cz"] * s2, lbox[2])
            wz_u = wz_u * s2 + wrap(p[water_idx, 2] - prev["wz"] * s2, lbox[2])
        prev = dict(zc=zc_now, cz=p[cargo_idx, 2].copy(), wz=p[water_idx, 2].copy())
        if cen is not None:
            cen = cen * sc
        if f == 0:
            w_h0 = None
        if f % every and f != tr["nf"] - 1:
            continue
        dzg, nx, ny = midplane_grid(p[mem_tail_idx], zc_now, lbox)
        # --- lipids: tail centre and head height relative to the local mid-plane
        ph = p[head_of]
        d = wrap(p[tail_beads] - ph[tail_lip], lbox)
        tcom = ph + np.stack([np.bincount(tail_lip, d[:, k], nlip) for k in range(3)], 1) / tail_cnt[:, None]
        tx, ty = cells(tcom, lbox, nx, ny)
        h_tail = wrap(tcom[:, 2] - zc_now - dzg[tx, ty], lbox[2])
        hx, hy = cells(ph, lbox, nx, ny)
        h_head = wrap(ph[:, 2] - zc_now - dzg[hx, hy], lbox[2])
        in_mem = np.abs(h_tail) < 2.5
        up = h_head > 0.5
        out_mem, in_mem_n = int((is_out & in_mem).sum()), int((is_in & in_mem).sum())
        out_up, in_up = int((is_out & in_mem & up).sum()), int((is_in & in_mem & up).sum())
        mem_down = int((is_mem & (h_tail < -3.0)).sum())
        # --- contacts
        t_mem = cKDTree(np.mod(p[mem_tail_idx], lbox), boxsize=lbox)
        dmin, _ = t_mem.query(np.mod(p[ves_tail_idx], lbox), k=1, distance_upper_bound=1.0)
        contact = int(np.isfinite(dmin).sum())
        h_mem = cKDTree(np.mod(p[mem_head_idx], lbox), boxsize=lbox)
        dmin, _ = h_mem.query(np.mod(p[ves_head_idx], lbox), k=1, distance_upper_bound=1.0)
        head_contact = int(np.isfinite(dmin).sum())
        # --- vesicle centre (inner leaflet heads still away from the membrane define the lumen)
        pv = p[ves_head_idx]
        if cen is None:
            cen = np.array([circ_mean(pv[:, k], lbox[k]) for k in range(3)])
        for _ in range(2):
            cen = cen + wrap(pv - cen, lbox).mean(0)
        com_dz = float(wrap(cen[2] - zc_now, lbox[2]))
        r_med = float(np.median(np.linalg.norm(wrap(ph[inner_heads] - cen, lbox), axis=1)))
        # vesicle surface: angular map of the outer-leaflet head radii around the centre
        rv = wrap(ph[outer_heads] - cen, lbox)
        rr = np.linalg.norm(rv, axis=1)
        ok = rr < 1.6 * np.median(rr)
        nth, nph = 8, 16
        def ang_bin(v):
            r = np.linalg.norm(v, axis=1) + 1e-9
            th = np.minimum((np.arccos(np.clip(v[:, 2] / r, -1, 1)) / np.pi * nth).astype(int), nth - 1)
            ph_ = np.minimum(((np.arctan2(v[:, 1], v[:, 0]) + np.pi) / (2 * np.pi) * nph).astype(int), nph - 1)
            return th * nph + ph_, r
        kb, _ = ang_bin(rv[ok])
        rad = np.full(nth * nph, np.nan)
        for kk in np.unique(kb):
            rad[kk] = np.median(rr[ok][kb == kk])
        # --- cargo
        pc = p[cargo_idx]
        cx, cy = cells(pc, lbox, nx, ny)
        h_c = (cz_u - zc_u) - dzg[cx, cy]
        trans = h_c > 2.5
        below = h_c < -2.5
        kc, rc_ = ang_bin(wrap(pc - cen, lbox))
        lim = rad[kc]
        enclosed = np.isfinite(lim) & (rc_ < lim + 1.0)
        cargo_trans = int(trans.sum())
        cargo_lumen = int((below & enclosed).sum())
        cargo_out = int((below & ~enclosed).sum())
        # outer water crossing the membrane (sign change of the unwrapped height, beyond 2.5 r_c)
        pw = p[water_idx]
        wx, wy = cells(pw, lbox, nx, ny)
        h_w = (wz_u - zc_u) - dzg[wx, wy]
        if w_h0 is None:
            w_h0 = h_w.copy()
        crossed = ((w_h0 < 0) & (h_w > 2.5)) | ((w_h0 > 0) & (h_w < -2.5))
        water_cross = int(crossed.sum()) * stride
        # --- pore
        pore, nclus = pore_area(p[hyd_idx], zc_now, dzg, lbox, nx, ny)
        bulge = float(dzg.max() - np.median(dzg))
        rows.append((int(fr[f]["step"]), head_contact, contact, out_mem, in_mem_n, out_up, in_up, mem_down,
                     cargo_trans, cargo_lumen, cargo_out, water_cross, pore, com_dz, bulge, float(r_med)))
    return np.array(rows, dtype=np.float64), dict(n_out=int(is_out.sum()), n_in=int(is_in.sum()), n_mem=int(is_mem.sum()),
                                                  n_cargo=len(cargo_idx), stride=stride)


COLS = "step,time_us,head_contact,contact,out_mem,in_mem,out_up,in_up,mem_down,cargo_trans,cargo_lumen,cargo_out,water_cross,pore,com_dz,bulge,r_inner"


def main():
    run = sys.argv[1]
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    rows, info = analyse(run, every)
    meta = json.load(open(os.path.join(run, "meta.json")))
    t = rows[:, 0] * meta["step_ns"] * 1e-3
    out = np.column_stack([rows[:, 0], t, rows[:, 1:]])
    np.savetxt(os.path.join(run, "vesicle.csv"), out, delimiter=",", header=COLS, comments="", fmt="%.6g")
    print(info)
    for r, tt in zip(rows, t):
        print(f"{int(r[0]):>6} {tt:5.3f}us hc {int(r[1]):>4} c {int(r[2]):>5} out_mem {int(r[3]):>4} in_mem {int(r[4]):>4} "
              f"out_up {int(r[5]):>4} in_up {int(r[6]):>4} mem_down {int(r[7]):>4} | cargo trans {int(r[8]):>5} lumen {int(r[9]):>5} "
              f"out {int(r[10]):>5} | water {int(r[11]):>6} | pore {r[12]:6.1f} | com {r[13]:6.2f} bulge {r[14]:5.2f} rin {r[15]:5.2f}")


if __name__ == "__main__":
    main()
