"""Osmotic stress on two bilayers (mfd osmotic, runs/run_q.sh): how much water stays between them.

usage: python tools/osmotic_analysis.py <run dir> [<run dir> ...]     (writes <run>/osmotic.csv, osmotic.json)

Per stored frame:
  gap       water beads between the mid-planes of the two bilayers (the water of one repeat unit of
            a multilayer: n_W = gap * WATERS_PER_BEAD / lipids of one bilayer)
  marked    marked water beads between the mid-planes (must stay 0: the bilayers are tight for it)
  x         mole fraction of marked water in the middle 40 % of the outer water layer, rho its
            bead density there; osmotic pressure Pi = -rho kT ln(1 - x) (ideal: marked water is
            water except against the chains)
  area      box area per lipid of one leaflet
  out, in   water beads that left / entered the gap since the previous frame
  mixed     lipids whose chains lie nearer to the mid-plane of the other bilayer than to their own
            (0 while the bilayers are separate; they rise when the bilayers merge)
  bridge    chain beads in the middle fifth between the two mid-planes (a few without a bridge)
  f_out, f_in  changes of the committed state of the water beads in this frame (see below)
Summary over the last third of the run, and the drift of the gap there (beads per 1000 steps).

Pressure between the bilayers from the water flux. A water bead counts as "between" once it is
between the two phosphate planes that face each other and as "outside" once it is beyond the two
outer phosphate planes; inside a bilayer it keeps its last state. n_out and n_in are the changes
of state after the first SKIP of the run. Water crosses a bilayer bead by bead, so the two fluxes
stand in the ratio of the activities, and with the osmotic pressure Pi outside
    P = Pi + rho kT ln(n_in / n_out)
is the pressure with which the bilayers repel each other at the mean water content of that time
(error from the counts: rho kT sqrt(1 / n_in + 1 / n_out)).
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box, circ_mean  # noqa: E402

KB = 1.380649e-23
CHAIN = ("Me", "Et", "Pr", "Bu", "CisButene")
PHOSPHATE = ("DMPN",)
SKIP = 0.1          # share of the run left out of the flux count (the bilayers take their thickness)


def flux_intervals(rows, start, end):
    """Whole sampling intervals within (start, end], from raw frames or osmotic.csv.

    The counts on a row describe the interval since the preceding frame. Assign them
    symmetrically to the mean of the two states. Using the final gap alone preferentially
    puts net arrivals into higher hydration bins and net departures into lower bins.
    """
    for prev, cur in zip(rows, rows[1:]):
        if int(prev["step"]) < start or int(cur["step"]) > end:
            continue
        interval = {k: 0.5 * (float(prev[k]) + float(cur[k])) for k in ("gap", "rho", "x")}
        interval.update(step=int(cur["step"]), f_in=int(cur["f_in"]), f_out=int(cur["f_out"]))
        yield interval


def flux_stats(intervals, unit_atm, waters_per_bead, lipids):
    """Pressure and count error in atm for a selection of equally spaced intervals."""
    intervals = list(intervals)
    if not intervals:
        raise ValueError("no complete sampling interval in the selected time window")
    n_in = sum(r["f_in"] for r in intervals)
    n_out = sum(r["f_out"] for r in intervals)
    u = unit_atm * float(np.mean([r["rho"] for r in intervals]))
    x = float(np.mean([r["x"] for r in intervals]))
    pi = -u * float(np.log1p(-x))
    nw = np.array([r["gap"] for r in intervals]) * waters_per_bead / lipids
    p = pi + u * float(np.log(n_in / n_out)) if n_in and n_out else None
    err = u * float(np.sqrt(1 / n_in + 1 / n_out)) if n_in and n_out else None
    return dict(p=p, err=err, n_w=float(nw.mean()), n_w_sd=float(nw.std()), n_in=n_in, n_out=n_out, pi=pi)


def flux_fields(rows, unit_atm, waters_per_bead, lipids):
    """Flux part of osmotic.json, also used to update summaries from older CSVs in memory."""
    end = int(rows[-1]["step"])
    stat = flux_stats(flux_intervals(rows, SKIP * end, end), unit_atm, waters_per_bead, lipids)
    return dict(n_in=stat["n_in"], n_out=stat["n_out"], pi_flux_atm=stat["pi"],
                p_atm=stat["p"], p_err_atm=stat["err"], n_w_flux=stat["n_w"])


def phosphate_plane(heights):
    # A leaflet can disappear after fusion. A missing plane cannot certify a
    # crossing, so the comparisons below remain false for that side.
    return heights.mean() if heights.size else np.nan


def analyse(run, *, output_dir=None):
    """Read the input trajectory in place, optionally writing the analysis elsewhere."""
    dest = run if output_dir is None else output_dir
    with open(os.path.join(run, "meta.json")) as fh:
        meta = json.load(fh)
    if meta.get("water_stride", 1) != 1:
        raise ValueError(f"{run}: osmotic analysis requires a trajectory saved with --water-stride 1")
    rc, names = meta["rc_angstrom"], meta["types"]
    t_k = meta.get("temperature_k", 310.0)
    tr = open_traj(os.path.join(run, "traj.bin"))
    ty, mol = tr["types"], tr["mols"]
    w, wm = ty == names.index("H2O"), ty == names.index("H2Om")
    chain = np.isin(ty, [names.index(c) for c in CHAIN if c in names])
    lip_mols = np.unique(mol[chain])
    n_lip = len(lip_mols) // 2
    first = np.isin(mol, lip_mols[:n_lip])
    c1, c2 = chain & first, chain & ~first
    wid = np.flatnonzero(w)
    lip_index = np.searchsorted(lip_mols, mol)           # 0 .. 2 n_lip - 1 for lipid beads (bilayer 1 first)
    lip_index[~np.isin(mol, lip_mols)] = 0
    per_lipid = np.bincount(lip_index[chain], minlength=2 * n_lip)
    ph = np.isin(ty, [names.index(c) for c in PHOSPHATE if c in names])
    p1, p2 = ph & first, ph & ~first
    state = None                                         # True: between the bilayers
    if tr["nf"] < 3:
        raise ValueError(f"{run}: at least three frames are needed to measure the flux")
    if not n_lip or len(lip_mols) != 2 * n_lip or not p1.any() or not p2.any():
        raise ValueError(f"{run}: expected two equally sized bilayers with phosphate beads")
    rows, prev = [], None
    for f in range(tr["nf"]):
        fr = tr["frames"][f]
        box = frame_box(tr, f)
        z = np.asarray(fr["pos"][:, 2], dtype=np.float64)
        lz = box[2]
        z1, z2 = circ_mean(z[c1], lz), circ_mean(z[c2], lz)
        d = (z2 - z1) % lz                               # from the mid-plane of bilayer 1 up to that of bilayer 2
        res = lz - d                                     # thickness of the outer layer between the mid-planes
        rel = (z - z1) % lz
        in_gap = rel < d
        gap = in_gap[wid]
        n_gap, n_mark = int(gap.sum()), int((in_gap & wm).sum())
        out_ = in_ = 0
        if prev is not None:
            out_, in_ = int((prev & ~gap).sum()), int((~prev & gap).sum())
        prev = gap
        # committed state of every water bead: phosphate planes of the four leaflets, relative to the mid-plane of bilayer 1
        r1, r2 = rel[p1], rel[p2]
        r1 = np.where(r1 > 0.5 * lz, r1 - lz, r1)        # bilayer 1 lies around 0
        a_in, a_out = phosphate_plane(r1[r1 > 0]), phosphate_plane(r1[r1 < 0])
        b_in, b_out = phosphate_plane(r2[r2 < d]), phosphate_plane(r2[r2 > d])
        rw = rel[wid]
        between = (rw > a_in) & (rw < b_in)
        outside = (rw > b_out) & (rw < lz + a_out)
        if state is None:
            state = np.where(between, True, np.where(outside, False, gap))
        new = np.where(between, True, np.where(outside, False, state))
        f_out, f_in = int((state & ~new).sum()), int((~state & new).sum())
        state = new
        mid = (rel > d + 0.3 * res) & (rel < d + 0.7 * res)
        n_w_mid, n_m_mid = int((mid & w).sum()), int((mid & wm).sum())
        x = n_m_mid / max(1, n_w_mid + n_m_mid)
        rho = (n_w_mid + n_m_mid) / (0.4 * res * box[0] * box[1])
        # lipids on the wrong side: mean chain position of every lipid against the two mid-planes
        zc_l = np.bincount(lip_index[chain], weights=np.where(rel[chain] > d + 0.5 * res, rel[chain] - lz, rel[chain]), minlength=2 * n_lip) / per_lipid
        near2 = np.abs(zc_l - d) < np.abs(zc_l)
        mixed = int(near2[:n_lip].sum() + (~near2[n_lip:]).sum())
        bridge = int((chain & (rel > 0.4 * d) & (rel < 0.6 * d)).sum())
        rows.append(dict(step=int(fr["step"]), gap=n_gap, marked=n_mark, mixed=mixed, bridge=bridge, f_out=f_out, f_in=f_in, x=x, rho=rho, area_A2=box[0] * box[1] * rc * rc / (n_lip / 2),
                         d_mid_nm=d * rc / 10, out=out_, **{"in": in_}))
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "osmotic.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    per_bead = rc ** 3 / 3.0
    waters = per_bead / 30.0                             # water molecules per bead (30.0 A^3 per molecule)
    late = rows[2 * len(rows) // 3:]
    g = np.array([r["gap"] for r in late], float)
    st = np.array([r["step"] for r in late], float)
    x = float(np.mean([r["x"] for r in late]))
    rho = float(np.mean([r["rho"] for r in late]))
    area = float(np.mean([r["area_A2"] for r in late]))
    unit = KB * t_k / (rc * 1e-10) ** 3 / 101325.0       # kT / r_c^3 in atm
    pi = -rho * np.log(1.0 - x)
    steps = rows[-1]["step"] - rows[0]["step"]
    flux = sum(r["out"] + r["in"] for r in rows[1:]) / 2 / steps
    out = dict(run=os.fspath(run), steps=rows[-1]["step"], lipids=n_lip, gap_start=rows[0]["gap"], gap=float(g.mean()), gap_sd=float(g.std()),
               drift_per_1000=float(np.polyfit(st, g, 1)[0] * 1000) if len(st) > 1 else None, mixed_end=rows[-1]["mixed"],
               t_mixed=next((r["step"] for r in rows if r["mixed"] > 0.02 * 2 * n_lip), None), marked_max=max(r["marked"] for r in rows), x=x, rho=rho,
               pi_kT_rc3=float(pi), pi_atm=float(pi * unit), area_A2=area, n_w=float(g.mean() * waters / n_lip),
               n_w_start=rows[0]["gap"] * waters / n_lip, d_w_A=float(g.mean() * per_bead / (area * n_lip / 2)),
               flux_per_step=flux, waters_per_bead=waters, unit_atm=float(unit), **flux_fields(rows, unit, waters, n_lip))
    with open(os.path.join(dest, "osmotic.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main():
    for run in sys.argv[1:]:
        o = analyse(run)
        drift = "unknown" if o["drift_per_1000"] is None else f"{o['drift_per_1000']:+.1f}"
        print(f"{run}: {o['steps']} steps, Pi = {o['pi_atm']:.0f} atm (x = {o['x']:.3f}), water per lipid {o['n_w_start']:.1f} -> {o['n_w']:.1f} "
              f"(gap {o['gap_start']} -> {o['gap']:.0f} +- {o['gap_sd']:.0f} beads, drift {drift} per 1000 steps), D_W = {o['d_w_A']:.1f} A, "
              f"area {o['area_A2']:.1f} A2, lipids in the other bilayer {o['mixed_end']} of {2 * o['lipids']} (more than 2 % from step {o['t_mixed']}), marked water in the gap at most {o['marked_max']}, exchange {o['flux_per_step'] * 1000:.1f} beads per 1000 steps")
        if o["p_atm"] is not None:
            print(f"    flux: {o['n_in']} in, {o['n_out']} out at {o['n_w_flux']:.1f} water per lipid -> pressure between the bilayers {o['p_atm']:.0f} +- {o['p_err_atm']:.0f} atm")


if __name__ == "__main__":
    main()
