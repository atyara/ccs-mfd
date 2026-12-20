"""Control runs on the range of the repulsion between two DMPC bilayers (runs/run_q.sh, start at 16
water molecules per lipid, no osmotic stress): the complete Born term against one shell alone,
no pair term, and no Born term. Pressure from the water flux in ranges of the water content of the
gap, and the water the gap has taken up. Writes paper/tables/p_range.tex and thesis2/p_range.json.

usage: MFD_LANG=en python tools/paper_range.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_osmotic as PO  # noqa: E402

MODELS = (("c08", "complete model"), ("nopair", "no pair term"),
          ("innerall", "whole energy in the inner shell, no pair term"),
          ("outerall", "whole energy in the outer shell, no pair term"),
          ("innernopair", "inner shell only, no pair term"), ("noborn", "no Born term"),
          ("pnstiff", "complete, stiff phosphate--choline bond"),
          ("inner", "inner shell only, with pair term$^{*}$"), ("outer", "outer shell only, with pair term$^{*}$"))
RANGES = ((16.0, 18.0), (18.0, 21.0))
SKIP = 0.05


def n_w(j, r):
    return float(r["gap"]) * j["waters_per_bead"] / j["lipids"]


def in_range(js, lo, hi, last=None):
    """Pressure from the flux of the runs js while the gap holds lo to hi water molecules per lipid,
    up to the step `last` if given and in any case only before lipids cross in a run (the two
    bilayers then are no longer two)."""
    selected = []
    for j in js:
        end = j["steps"] if last is None else min(j["steps"], last)
        if j["t_mixed"] is not None:
            end = min(end, j["t_mixed"] - 1)
        intervals = PO.flux_intervals(j["rows"], SKIP * j["steps"], end)
        selected.extend(r for r in intervals if lo <= n_w(j, r) < hi)
    if not selected:
        return None
    j = js[0]
    q = PO.flux_stats(selected, j["unit_atm"], j["waters_per_bead"], j["lipids"])
    return q if min(q["n_in"], q["n_out"]) >= 400 else None


def water_at(j, step, width=100000):
    if step > j["steps"] or (j["t_mixed"] is not None and j["t_mixed"] <= step):
        return None
    sel = [n_w(j, r) for r in j["rows"] if step - width < int(r["step"]) <= step]
    return float(np.mean(sel)) if sel else None


def main():
    out, rows = {}, []
    for key, name in MODELS:
        js = [j for j in PO.runs(key) if abs(j["n_w_start"] - 16.0) < 0.1 and abs(j["pi_flux_atm"]) < 0.5]
        if not js:
            print("%-12s no run" % key)
            continue
        short = min(j["steps"] for j in js)
        last = [j["t_mixed"] for j in js]
        res = dict(name=name, runs=[os.path.basename(j["dir"]) for j in js], steps=[j["steps"] for j in js], t_mixed=last,
                   mixed_end=[100.0 * j["mixed_end"] / (2 * j["lipids"]) for j in js],
                   water=[[water_at(j, s) for s in (1000000, 2000000, 4000000)] for j in js], ranges=[])
        for lo, hi in RANGES:
            res["ranges"].append(in_range(js, lo, hi))
        # the whole run up to four million steps, whatever the water content
        res["all"] = in_range(js, 0.0, 99.0, last=4000000)
        # Compare the same two million steps even when a run continued for longer.
        eligible = [j for j, w in zip(js, res["water"]) if w[2] is not None]
        w4 = [w[2] for w in res["water"] if w[2] is not None]
        res["water_4M"] = float(np.mean(w4)) if w4 else None
        if eligible and key in ("c08", "pnstiff"):
            res["flux_2M_to_4M"] = PO.flux(eligible, steps=(2000000, 4000000))
            res["flux_2M_to_4M"]["runs"] = [os.path.basename(j["dir"]) for j in eligible]
        out[key] = res
        f = lambda q: "      --     " if q is None else "%5.1f +- %4.1f at %4.1f" % (q["p"], q["err"], q["n_w"])
        print("%-12s %d run(s), shortest %d steps; lipids cross from %s (%s %% at the end); water after 1, 2, 4 M steps %s" % (
            key, len(js), short, last, ", ".join("%.0f" % v for v in res["mixed_end"]),
            "; ".join(", ".join("--" if v is None else "%.1f" % v for v in w) for w in res["water"])))
        print("             P / atm at 16-18: %s   18-21: %s   whole run to 4 M: %s" % (f(res["ranges"][0]), f(res["ranges"][1]), f(res["all"])))
        t = lambda q: "--" if q is None else "$%.0f\\pm%.0f$" % (q["p"], q["err"])
        cross = "never" if all(v is None for v in last) else ", ".join("never" if v is None else "\\num{%d}" % v for v in last)
        rows.append("%s & %d & %s & %s & %s & %s \\\\" % (name, len(js), cross, "--" if not w4 else "%.1f" % np.mean(w4), t(res["ranges"][0]), t(res["ranges"][1])))
    s = ["\\begin{tabular}{@{}l r r r r r@{}}", "\\toprule",
         " & & lipids cross & water after & \\multicolumn{2}{c}{$P$ / atm at a water content of} \\\\",
         "variant & runs & from step & $4\\times10^{6}$ steps & 16 to 18 & 18 to 21 \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
    os.makedirs("paper/tables", exist_ok=True)
    open("paper/tables/p_range.tex", "w", encoding="utf-8", newline="\n").write("\n".join(s) + "\n")
    json.dump(out, open("thesis2/p_range.json", "w"), indent=1)


if __name__ == "__main__":
    main()
