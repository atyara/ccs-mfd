"""Two DMPC bilayers under osmotic stress (runs/run_q.sh, tools/osmotic_analysis.py) for the paper:
table paper/tables/p_osmotic.tex, diagram paper/fig/p_osmotic.pdf|png, numbers thesis2/p_osmotic.json.

usage: MFD_LANG=en python tools/paper_osmotic.py
Set MFD_Q_ANALYSIS=runs/recheck/q to read separately regenerated analysis files
for this script, paper_range.py and paper_curve.py. Run identifiers stay in runs/q.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_figs as F  # noqa: E402
from f_figs import plt, K, CM  # noqa: E402
from osmotic_analysis import SKIP, flux_fields, flux_intervals, flux_stats  # noqa: E402

Q = "runs/q"
MODELS = (("c08", "\\set{AA\\_C08}, complete", "AA_C08", K["blue"]), ("noborn", "\\set{AA\\_C08}, no Born term", "AA_C08, no Born term", K["cyan"]),
          ("v01", "\\set{AA\\_V01}", "AA_V01", K["orange"]))
MEASURED = ((13.0, 27.0), (25.7, 0.0))          # water per lipid, osmotic pressure in atm (DMPC, 30 C; Petrache, Tristram-Nagle, Nagle 1998)
DASH = (0, (3, 2))


def runs(model):
    out = []
    analysis = os.environ.get("MFD_Q_ANALYSIS")
    for source in sorted(glob.glob("%s/q_%s_w*" % (Q, model))):
        if not os.path.isfile(os.path.join(source, "q_done")):
            continue
        d = os.path.join(analysis, os.path.basename(source)) if analysis else source
        if analysis and not os.path.isfile(os.path.join(d, "q_done")):
            raise FileNotFoundError(f"{d}: incomplete reanalysis, run tools/recheck_osmotic.py first")
        if analysis or os.path.isfile(os.path.join(d, "osmotic.json")):
            with open(os.path.join(d, "osmotic.json")) as fh:
                j = json.load(fh)
            j["dir"] = source
            with open(os.path.join(d, "meta.json")) as fh:
                meta = json.load(fh)
            if meta.get("water_stride", 1) != 1:
                raise ValueError(f"{d}: osmotic analysis requires --water-stride 1")
            j["step_ns"] = meta["step_ns"]
            with open(os.path.join(d, "osmotic.csv"), newline="") as fh:
                j["rows"] = list(csv.DictReader(fh))
            if not j["rows"] or int(j["rows"][-1]["step"]) != j["steps"]:
                raise ValueError(f"{d}: osmotic.csv and osmotic.json cover different time spans")
            j.update(flux_fields(j["rows"], j["unit_atm"], j["waters_per_bead"], j["lipids"]))
            out.append(j)
    return sorted(out, key=lambda j: (-j["n_w_start"], -j["steps"], j["dir"]))


def flux(js, lo=SKIP, hi=1.0, steps=None):
    """Pressure between the bilayers from the committed flux of the runs js between the shares lo
    and hi of each run (or between the steps given): atm, error, water per lipid of that time."""
    intervals = []
    for j in js:
        a, b = steps or (lo * j["steps"], hi * j["steps"])
        intervals.extend(flux_intervals(j["rows"], a, b))
    if not js:
        raise ValueError("no runs selected for osmotic pressure")
    j = js[0]
    return flux_stats(intervals, j["unit_atm"], j["waters_per_bead"], j["lipids"])


def bridged(j):
    late = j["rows"][2 * len(j["rows"]) // 3:]
    return np.mean([int(r["bridge"]) for r in late]) > 100 or j["mixed_end"] > 0.26 * 2 * j["lipids"]      # a lasting bridge, or more than the facing leaflets


def main():
    X = {m[0]: runs(m[0]) for m in MODELS}
    rows = []
    for key, tex, _, _ in MODELS:
        for j in X[key]:
            p = "--" if bridged(j) or j["p_atm"] is None else "$%.0f\\pm%.0f$" % (j["p_atm"], j["p_err_atm"])
            across = 100 * j["mixed_end"] / (2 * j["lipids"])
            rows.append((tex, "%.1f" % j["n_w_start"], "%.0f" % abs(j["pi_flux_atm"]), "\\num{%d}" % j["steps"],
                         "never" if j["t_mixed"] is None else "\\num{%d}" % j["t_mixed"], "%.0f" % across, "%.1f" % j["n_w"], p))
            print("  %-8s start %5.1f  Pi %4.0f atm  %8d steps  lipids cross from %-8s  %3.0f %% across  end %5.1f  P %s  (%d in, %d out, marked in the gap %d)" % (
                key, j["n_w_start"], j["pi_flux_atm"], j["steps"], j["t_mixed"], across, j["n_w"], p, j["n_in"], j["n_out"], j["marked_max"]))
    s = ["\\begin{tabular}{@{}l r r r r r r r@{}}", "\\toprule",
         " & initial & outer & & \\multicolumn{2}{c}{lipids cross} & final & gap \\\\",
         "\\cmidrule(lr){5-6}",
         "model & water & $\\Pi$ / atm & steps & from step & share / \\% & water & $P$ / atm \\\\", "\\midrule"]
    last = None
    for r in rows:
        if last not in (None, r[0]):
            s.append("\\addlinespace")
        s.append(" & ".join((r[0] if r[0] != last else "",) + r[1:]) + " \\\\")
        last = r[0]
    s += ["\\bottomrule", "\\end{tabular}", ""]
    open("paper/tables/p_osmotic.tex", "w", encoding="utf-8", newline="\n").write("\n".join(s))

    c13 = [j for j in X["c08"] if abs(j["n_w_start"] - 13.0) < 0.1 and not bridged(j)]
    short, long_ = [j for j in c13 if j["steps"] <= 500000], [j for j in c13 if j["steps"] > 500000]
    S = dict(short=flux(short), short_runs=len(short), short_t_mixed=[j["t_mixed"] for j in short])
    if long_:
        S["long_late"] = flux(long_, steps=(1250000, 4000000))          # after the last lipids crossed
        S["long_equil"] = flux(long_, steps=(1750000, 4000000))
        S["long_early"] = flux(long_, steps=(400000, 1250000))
        late = [r for r in long_[0]["rows"] if float(r["step"]) >= 1750000]
        S["long_area"] = float(np.mean([float(r["area_A2"]) for r in late]))
        S["long_bridge_late"] = float(np.mean([int(r["bridge"]) for r in late]))
    for k in ("short", "long_early", "long_late", "long_equil"):
        if k in S:
            print("  %-10s P = %.0f +- %.0f atm at %.1f +- %.1f water per lipid (Pi %.0f; %d in, %d out)" % (k, S[k]["p"], S[k]["err"], S[k]["n_w"], S[k]["n_w_sd"], S[k]["pi"], S[k]["n_in"], S[k]["n_out"]))
    print("  short runs: lipids cross from", S["short_t_mixed"], " long run: area %.1f A2, bridge beads late %.1f" % (S.get("long_area", 0), S.get("long_bridge_late", 0)))
    json.dump(dict(runs={k: [{a: b for a, b in j.items() if a != "rows"} for j in v] for k, v in X.items()}, summary=S), open("thesis2/p_osmotic.json", "w"), indent=1)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17 * CM, 5.4 * CM), gridspec_kw=dict(wspace=0.45))
    for key, _, lab, col in MODELS:
        first = True
        for j in X[key]:
            if abs(j["n_w_start"] - 13.0) > 0.1:
                continue
            t = np.array([float(r["step"]) for r in j["rows"]]) * j["step_ns"] / 1000.0
            lw = 1.1 if first or j["steps"] > 500000 else 0.6
            a.plot(t, np.array([float(r["gap"]) for r in j["rows"]]) * j["waters_per_bead"] / j["lipids"], color=col, lw=lw, label=lab if first else None)
            b.plot(t, 100 * np.array([float(r["mixed"]) for r in j["rows"]]) / (2 * j["lipids"]), color=col, lw=lw)
            first = False
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlim(0.3, None)
    a.axhline(13.0, color=K["ink"], lw=0.7, ls=(0, (1, 2)))
    a.text(0.35, 13.4, "measured", fontsize=6.5, color=K["ink"])
    hs, ls = a.get_legend_handles_labels()
    b.set_ylim(-1.5, 70)
    b.set_yticks([0, 10, 20, 30, 40, 50])
    b.legend(hs, ls, loc="upper left", fontsize=6.2, handlelength=1.4, borderaxespad=0.2, labelspacing=0.25)
    b.axhline(25, color=K["grey"], lw=0.6, ls=DASH)
    b.axhline(50, color=K["grey"], lw=0.6, ls=DASH)
    F.axes(a, "time / µs", "water per lipid in the gap", "a")
    F.axes(b, "time / µs", "lipids across / %", "b")
    pts = [(j["n_w_flux"], j["p_atm"], j["p_err_atm"]) for j in X["c08"]
           if not bridged(j) and j["p_atm"] is not None and (j["steps"] > 500000 or j["n_w_start"] > 20)]
    pts.append((S["short"]["n_w"], S["short"]["p"], S["short"]["err"]))
    c.errorbar([q[0] for q in pts], [q[1] for q in pts], yerr=[q[2] for q in pts], fmt="o", ms=4, color=K["blue"], capsize=2, lw=0.9, label="AA_C08")
    c.plot([m[0] for m in MEASURED], [m[1] for m in MEASURED], "s", ms=4.5, color=K["ink"], label="measured")
    c.axhline(0, color=K["grey"], lw=0.6)
    c.legend(loc="upper right", fontsize=6.5)
    F.axes(c, "water per lipid", "pressure in the gap / atm", "c")
    F.save(fig, "p_osmotic")


if __name__ == "__main__":
    main()
