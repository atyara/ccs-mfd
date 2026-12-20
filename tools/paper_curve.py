"""Pressure between two DMPC bilayers against the water between them: the model (runs/run_q.sh, the
runs of AA_C08 without a lasting bridge, flux binned by the water content of the gap) against a
reconstructed curve. Writes paper/fig/p_curve.pdf|png and thesis2/p_curve.json.

usage: MFD_LANG=en python tools/paper_curve.py

Reconstruction: DMPC at 30 C, P = P_h exp(-a / lambda) - (H / 6 pi) [1/a^3 - 2/(a+b)^3 + 1/(a+2b)^3] + P_fl,
a the steric water spacing D_W', b the steric bilayer thickness D_B' (Nagle and Tristram-Nagle,
Biochim. Biophys. Acta 1469 (2000) 159, section 6: P_h = 1.32e9 dyn/cm^2, lambda = 1.91 A, H = 7.13e-14 erg).
The fluctuation pressure P_fl = P_0 exp(-a / 5.9 A) uses the decay length in their Fig. 8.
We set P_0 by imposing zero total pressure at 25.7 water molecules per lipid.
Water per lipid to spacing: D_W = 2 n_W V_W / A, V_W = 30.0 A^3, A between 57.9 A^2 (13.0 waters) and
59.7 A^2 (25.7 waters), a = D_W - 7.15 A (Petrache, Tristram-Nagle, Nagle 1998, table 2).
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_figs as F  # noqa: E402
from f_figs import plt, K, CM  # noqa: E402
import paper_osmotic as PO  # noqa: E402

ATM = 1.01325e6          # dyn/cm^2
P_H, LAM, HAM, LAM_FL, D_B = 1.32e9 / ATM, 1.91, 7.13e-14, 5.9, 44.5
FULL = 25.7  # waters per lipid at zero net pressure
RANGES = ((11, 13), (13, 15), (16, 18), (18, 21), (21, 25))


def spacing(n_w):
    area = 57.9 + (59.7 - 57.9) * (min(max(n_w, 13.0), FULL) - 13.0) / (FULL - 13.0)
    return 2.0 * n_w * 30.0 / area - 7.15


def bare(a):
    x, b = a * 1e-8, D_B * 1e-8
    vdw = HAM / (6.0 * math.pi) * (1.0 / x ** 3 - 2.0 / (x + b) ** 3 + 1.0 / (x + 2.0 * b) ** 3) / ATM
    return P_H * math.exp(-a / LAM), vdw


def measured(n_w):
    a = spacing(n_w)
    h, v = bare(a)
    a0 = spacing(FULL)
    h0, v0 = bare(a0)
    return h - v + (v0 - h0) * math.exp(-(a - a0) / LAM_FL)


def binned(j, width=1.0, skip=0.05):
    """Bin the flux by the gap averaged over the two ends of each sampling interval."""
    bins = {}
    for r in PO.flux_intervals(j["rows"], skip * j["steps"], j["steps"]):
        nw = r["gap"] * j["waters_per_bead"] / j["lipids"]
        bins.setdefault(math.floor(nw / width), []).append(r)
    out = []
    for k in sorted(bins):
        q = PO.flux_stats(bins[k], j["unit_atm"], j["waters_per_bead"], j["lipids"])
        if min(q["n_in"], q["n_out"]) < 400:
            continue
        out.append((q["n_w"], q["p"], q["err"], q["n_in"] + q["n_out"], q["pi"]))
    return out


def pooled(points, ranges):
    """Combine the single-run bins by inverse variance; compare at the weighted water content."""
    result = []
    for lo, hi in ranges:
        sel = [q for q in points if lo <= q["n_w"] < hi]
        if not sel:
            continue
        w = [1.0 / q["err"] ** 2 for q in sel]
        nw = float(np.average([q["n_w"] for q in sel], weights=w))
        p = float(np.average([q["p"] for q in sel], weights=w))
        result.append(dict(lo=lo, hi=hi, n_w=nw, p=p, err=1.0 / math.sqrt(sum(w)),
                           runs=len({q["run"] for q in sel}), measured=measured(nw)))
    return result


def main():
    runs = [j for j in PO.runs("c08") if not PO.bridged(j)]
    pts = []
    for j in runs:
        late = j["steps"] > 500000
        for q in binned(j, skip=0.3 if abs(j["n_w_start"] - 13.0) < 0.1 and late else 0.05):
            pts.append(dict(run=os.path.basename(j["dir"]), n_w=q[0], p=q[1], err=q[2], events=q[3], pi=q[4], measured=measured(q[0])))
    pool = pooled(pts, [(lo, lo + 1) for lo in range(11, 28)])
    ranges = pooled(pts, RANGES)
    print("water per lipid   model P / atm    reconstructed curve   runs")
    for q in pool:
        print("   %5.1f          %6.1f +- %4.1f      %6.1f        %d" % (q["n_w"], q["p"], q["err"], q["measured"], q["runs"]))
    # Exponential through the pooled model points more than two count errors above zero.
    fit = None
    sel = [q for q in pool if q["p"] > 2.0 * q["err"]]
    if len(sel) >= 3:
        a = np.array([spacing(q["n_w"]) for q in sel])
        y = np.log([q["p"] for q in sel])
        w = np.array([q["p"] / q["err"] for q in sel])
        b, c = np.polyfit(a, y, 1, w=w)
        fit = dict(decay_A=float(-1.0 / b), p_at_6p5=float(math.exp(c + b * 6.5)), points=len(sel))
        print("exponential through the %d pooled points more than two errors above zero: decay length %.1f A (measured hydration repulsion %.2f A)" % (len(sel), fit["decay_A"], LAM))
    params = dict(p_h_atm=P_H, lambda_A=LAM, hamaker_erg=HAM, lambda_fl_A=LAM_FL,
                  thickness_A=D_B, full_hydration=FULL, full_spacing_A=spacing(FULL))
    with open("thesis2/p_curve.json", "w") as fh:
        json.dump(dict(points=pts, pooled=pool, ranges=ranges, fit=fit, curve=params), fh, indent=1, allow_nan=False)

    fig, ax = plt.subplots(figsize=(8.6 * CM, 6.2 * CM))
    x = np.linspace(11.0, 27.0, 200)
    ax.plot(x, [measured(v) for v in x], color=K["ink"], lw=1.0, label="reconstructed curve")
    ax.plot([13.0, FULL], [27.0, 0.0], "s", ms=4.5, color=K["ink"], label="measured points")
    ax.errorbar([q["n_w"] for q in pts], [q["p"] for q in pts], yerr=[q["err"] for q in pts], fmt="o", ms=2.5, color=K["cyan"], capsize=0, lw=0.6, alpha=0.7, label="model, single runs")
    ax.errorbar([q["n_w"] for q in pool], [q["p"] for q in pool], yerr=[q["err"] for q in pool], fmt="o", ms=4.5, color=K["blue"], capsize=2, lw=1.0, label="model, pooled")
    ax.axhline(0, color=K["grey"], lw=0.6)
    ax.set_ylim(-45, 110)
    ax.set_xlim(10.5, 27.5)
    ax.legend(loc="upper right", fontsize=6.5)
    F.axes(ax, "water per lipid", "pressure in the gap / atm", None)
    F.save(fig, "p_curve")


if __name__ == "__main__":
    main()
