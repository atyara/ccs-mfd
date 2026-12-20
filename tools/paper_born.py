"""What the Born term does to fusion (paper, sec:thesis-new): the fusion runs at 55 % strain with
parts of the term (runs/run_p3.sh, run_p2.sh) and the edge tension of a torn DMPC bilayer
(runs/run_p4.sh, tools/edge_tension.py).

usage: python tools/paper_born.py
writes thesis2/p_born.json, paper/tables/p_born.tex and paper/tables/p_edge.tex
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import export_method2 as M  # noqa: E402

OUT = "paper/tables"
MIX = 20        # lipids of the outer vesicle leaflet in the flat membrane: the leaflets have merged
FUS = (("complete (the model)", "runs/p/fus_stretch_s%d"),
       ("Born energy, no pair term", "runs/p/fus_nopair_s%d"),
       ("Born energy of shell 1, no pair term", "runs/p/fus_nopair_inner_s%d"),
       ("Born energy of shell 2, no pair term", "runs/p/fus_nopair_outer_s%d"),
       ("Born energy of shell 1, pair term", "runs/p/fus_inner_s%d"),
       ("Born energy of shell 2, pair term", "runs/p/fus_outer_s%d"),
       ("none", "runs/p/fus_noborn_s%d"),
       ("none, original repulsions", "runs/m3/fus_stretch_s%d"))
EDGE = (("\\set{AA\\_C08}, complete", "c08"), ("\\set{AA\\_C08}, no Born term", "noborn"), ("\\set{AA\\_V01}", "v01"))


def fusion(run):
    r = M.fusion(run)
    if not r or not os.path.exists(os.path.join(run, "vesicle.csv")):
        return None
    rows = list(csv.DictReader(open(os.path.join(run, "vesicle.csv"))))
    total = float(rows[0]["cargo_lumen"])
    r["t_mix"] = next((int(float(x["step"])) for x in rows if float(x["out_mem"]) > MIX), None)
    r["mixed"] = int(float(rows[-1]["out_mem"]))
    r["inner_up"] = int(float(rows[-1]["in_up"]))
    r["lumen"] = float(rows[-1]["cargo_lumen"]) / total
    r["cis"] = float(rows[-1]["cargo_out"]) / total
    r["run"] = run
    return r


def pair(v, fmt, none="--"):
    return ", ".join(none if x is None else fmt % x for x in v)


def main():
    X = dict(fusion={}, edge={})
    rows = []
    for lab, pat in FUS:
        r = [fusion(pat % s) for s in (1, 2)]
        if not all(r):
            print("  missing:", pat)
            continue
        X["fusion"][lab] = r
        rows.append((lab, pair([x["t_mix"] for x in r], "\\num{%d}", "never"), pair([x["t_pore"] for x in r], "\\num{%d}", "never"),
                     pair([100 * x["trans"] for x in r], "%.0f"), pair([100 * x["cis"] for x in r], "%.0f"), pair([100 * x["lumen"] for x in r], "%.0f")))
        print("  %-40s merge %-14s hole %-12s across %-8s near side %-8s inside %-8s inner leaflet beyond %s" % (
            lab, pair([x["t_mix"] for x in r], "%d", "never"), pair([x["t_pore"] for x in r], "%d", "never"), rows[-1][3], rows[-1][4], rows[-1][5],
            pair([x["inner_up"] for x in r], "%d")))
    s = ["\\begin{tabular}{@{}l r r r r r@{}}", "\\toprule",
         "Born term & leaflets merge & membrane opens & \\multicolumn{3}{c}{cargo at the end / \\%} \\\\",
         " & after / steps & after / steps & beyond & near side & inside \\\\", "\\midrule"]
    s += [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}", ""]
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "p_born.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(s))
    rows = []
    for lab, key in EDGE:
        cells = []
        for n in (1000, 800):
            e = [json.load(open(f)) for f in sorted(glob.glob("runs/p/edge_%s_%d_s*/edge.json" % (key, n)))]
            X["edge"]["%s_%d" % (key, n)] = e
            cells.append(", ".join("%.0f%s" % (x["lambda_pN"], "$^{\\mathrm r}$" if x["shape"] == "ribbon" else "") for x in e) if e else "--")
            print("  edge %-8s %4d  %s" % (key, n, ", ".join("%s %.1f +- %.1f pN (tension %.2f mN/m)" % (x["shape"], x["lambda_pN"], x["lambda_sem"], x["gamma_mN_m"]) for x in e)))
        m = [x["lambda_pN"] for x in X["edge"]["%s_1000" % key]]
        X["edge"][key + "_mean_1000"] = float(np.mean(m)) if m else None
        rows.append((lab, cells[0], cells[1]))
    s = ["\\begin{tabular}{@{}l r r@{}}", "\\toprule", " & \\multicolumn{2}{c}{edge tension / \\si{\\pico\\newton}} \\\\",
         "model & 1000 lipids & 800 lipids \\\\", "\\midrule"]
    s += [" & ".join(r) + " \\\\" for r in rows]
    s += ["\\midrule", "measured: egg PC, DOPC~\\cite{portet2010} & \\multicolumn{2}{r}{$14.2\\pm0.7$, $27.7\\pm2.5$} \\\\", "\\bottomrule", "\\end{tabular}", ""]
    open(os.path.join(OUT, "p_edge.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(s))
    json.dump(X, open("thesis2/p_born.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
