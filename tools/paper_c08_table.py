"""LaTeX tables of the thesis experiments with the revised model, AA_V01 beside AA_C08, from
thesis2/p_results.json: paper/tables/p_compare.tex, p_controls.tex (whole tabularx environments).

usage: python tools/paper_c08_table.py      (after tools/paper_c08.py)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_rest import crystal  # noqa: E402

X = json.load(open("thesis2/p_results.json", encoding="utf-8"))
V, C = X["v01"], X["c08"]
OUT = "paper/tables"
KINDS = ("dmpc", "er", "mito", "plasma")
A2, AA, MN, PCT = "\\,\\si{\\angstrom\\squared}", "\\,\\si{\\angstrom}", "\\,\\si{\\milli\\newton\\per\\metre}", "\\,\\%"


def rng(v, d=0, unit=""):
    v = [x for x in v if x is not None]
    if not v:
        return "--"
    lo, hi = ("%.*f" % (d, min(v))), ("%.*f" % (d, max(v)))
    return (lo if lo == hi else lo + "--" + hi) + unit


def lst(v, d=0):
    return ", ".join("%.*f" % (d, x) for x in v)


def dmpc(D):
    s = D["series"]["2000"]
    return "%.1f%s; $D_{\\mathrm{HH}}$ %.1f%s; chain core %.1f%s" % (s["area"], A2, s["hh"], AA, s["hyd"], AA)


def flips(D):
    return lst([D["series"][k]["flips"] for k in sorted(D["series"], key=int)])


def mic(D):
    k = [D["mic"][m + "_400"] for m in KINDS]
    one = sum(1 for m in k if m["n_agg"] == 1)
    kinds = sorted(set(m["largest_kind"] for m in k if m["n_agg"] == 1))
    s = []
    if one:
        s.append("one aggregate in %d of 4 membranes (%s)" % (one, ", ".join(kinds)))
    if one < 4:
        s.append("%s aggregates in %d" % (rng([m["n_agg"] for m in k if m["n_agg"] > 1]), 4 - one))
    return "; ".join(s)


def ves_brick(D):
    k = [D["ves"][m + "_brick"] for m in KINDS]
    # the cavity is counted in lipid-free voxels of one cut-off radius cubed (tools/morph_analysis.py); r_c = 5.91 A in these runs
    nm3 = [int(round(m["cav_total"] * 0.5910**3 / 10.0) * 10) for m in k if m["n_liposome"] >= 1]
    return "%d of 4; lipid-free core of %s\\,\\si{\\nano\\metre\\cubed}" % (sum(1 for m in k if m["n_liposome"] >= 1), rng(nm3))


def ves_random(D):
    k = {m: D["ves"][m + "_random"] for m in KINDS}
    yes = [m for m in KINDS if k[m]["n_liposome"] >= 1]
    no = [m for m in KINDS if k[m]["n_liposome"] < 1]
    s = []
    for m in yes:
        s.append("%s: one vesicle of %d lipids" % ("DMPC" if m == "dmpc" else m, k[m]["largest"]))
    if no:
        s.append("%s: %s micelles, largest %s lipids" % ("all four membranes" if len(no) == 4 else "mixed membranes" if "dmpc" not in no else "%d membranes" % len(no),
                                                         rng([k[m]["n_agg"] for m in no]), rng([k[m]["largest"] for m in no])))
    return "; ".join(s)


def fus_box(D):
    f = D["fus"]
    por = [k for k in ("fixed", "fixed_s2", "long") if f[k] and f[k]["t_pore"] is not None]
    return "%s; tension %.0f%s; %s of the cargo still inside after \\num{120000} steps" % ("no pore in 3 runs" if not por else "pore in %d of 3 runs" % len(por), f["long"]["gamma"], MN,
                                                                                         "%.0f%s" % (100 * f["long"]["lumen"], PCT))


def fus_stretch(D, keys=("stretch_s1", "stretch_s2")):
    r = [D["fus"][k] for k in keys if D["fus"].get(k)]
    if not r:
        return "--"
    return "strain %.0f%s, %.0f%s: hole after %s steps; %s of the cargo across, %s still in the vesicle" % (
        r[0]["strain"], PCT, sum(x["gamma"] for x in r) / len(r), MN, " and ".join("\\num{%d}" % x["t_pore"] if x["t_pore"] is not None else "none" for x in r),
        rng([100 * x["trans"] for x in r], 0, PCT), rng([100 * x["lumen"] for x in r], 0, PCT))


def fus_mid(D):
    out = []
    for k in ("mid3750", "mid3650"):
        r = [D["fus"][k + "_" + s] for s in ("s1", "s2") if D["fus"].get(k + "_" + s)]
        if r:
            hol = [x for x in r if x["t_pore"] is not None]
            out.append("strain %.0f%s, %.0f%s: %s; %s of the cargo across" % (r[0]["strain"], PCT, sum(x["gamma"] for x in r) / len(r), MN,
                       "no hole in %d runs" % len(r) if not hol else "hole in %d of %d runs after %s steps" % (len(hol), len(r), " and ".join("\\num{%d}" % x["t_pore"] for x in hol)),
                       rng([100 * x["trans"] for x in r], 0, PCT)))
    return "; ".join(out) if out else "--"


def kb1(D):
    n = [k for k in ("24", "144", "264", "350") if D["kb1"].get(k)]
    return "%s at the membrane for %s peptides; amplitude %s%s" % (", ".join("%.0f" % (100 * D["kb1"][k]["ads_end"]) for k in n) + PCT, ", ".join(n),
                                                                  lst([D["kb1"][k]["amp_end"] for k in n]), AA)


def cam(D):
    r = {x["k"]: x for x in D["cam"]}
    return "%.1f%s at $k_{\\mathrm{BB}}=2$; %.1f%s without springs" % (r[2]["bb"], AA, r[0]["bb"], AA)


def hb(D):
    a, b = D["hb"]["free"], D["hb"]["inter8"]
    if not a or not b:
        return "--"
    return "%.1f%s; with contact springs %.1f%s" % (a["bb"], AA, b["bb"], AA)


def his(D):
    return "anchored film %s%s; free film %s%s" % (lst([100 * D["zn_anch"]["his%d" % n]["contact"] for n in (6, 8, 10)]), PCT, lst([100 * D["zn_film"]["his%d" % n]["contact"] for n in (6, 8, 10)]), PCT)


def mix(D):
    m = [D["zn_anch"]["mix_" + p] for p in ("Ala", "Pro", "Leu", "Ile", "Phe", "Trp")]
    more = sum(1 for x in m if x["partner"] > x["his"])
    return "histidine %s; partner more often in %d of 6 mixtures" % (rng([100 * x["his"] for x in m], 0, PCT), more)


def ins(D):
    i = D["ins"]
    return "; ".join("%s %d of %d (%.1f)" % (lab, i[k]["stay"], i[k]["n"], i[k]["im"]) for k, lab in (("wt", "wild type"), ("his6", "His$_6$"), ("his8", "His$_8$")) if k in i)


def surf(D):
    r = [q for q in D["surf"]["rows"] if q["x"] == 12]
    free = [q for q in r if q["in_micelles"] < 1]
    mic_ = [q for q in r if q["in_micelles"] >= 1]
    top = max(free, key=lambda q: q["coverage"])
    s = "%.1f%s at \\qty{%.1f}{\\pernmsq} without micelles" % (top["gamma"], MN, top["coverage"])
    if mic_:
        s += "; with micelles %s\\,\\si{\\pernmsq}, %s%s" % (rng([q["coverage"] for q in mic_], 1), rng([q["gamma"] for q in mic_], 0), MN)
    return s


def ions(tag):
    I = X["ions"]
    return "%.1f%s; without charge %.1f%s" % (100 * I[tag + ":dt 0.04"]["paired"], PCT, 100 * I[tag + ":no charge"]["paired"], PCT)


ROWS = [
    ("DMPC, 2000 lipids in the box", dmpc(V), dmpc(C), "\\qty{60.6}{\\angstrom\\squared}; 35.3; 25.4~\\cite{kucerka2005}"),
    ("lipids in the other leaflet, 1600--2400 lipids", flips(V), flips(C), "none expected~\\cite{marquardt2017}"),
    ("400 lipids in the periodic box", mic(V), mic(C), "thesis: micelles, tubes"),
    ("vesicle from a bilayer patch", ves_brick(V), ves_brick(C), "thesis: vesicle"),
    ("vesicle from a dispersed start", ves_random(V), ves_random(C), "thesis: vesicle"),
    ("fusion, box of the thesis", fus_box(V), fus_box(C), "thesis: fusion"),
    ("fusion, stretched membrane", fus_stretch(V), fus_stretch(C), ""),
    ("fusion, smaller strain", fus_mid(V), fus_mid(C), ""),
    ("fusion, stretched, without Born term", "--", fus_stretch(C, ("noborn_s1", "noborn_s2")), ""),
    ("calmodulin, backbone $R_{\\mathrm g}$", cam(V), cam(C), "crystal %.1f" % crystal("models/cam.txt")["rg_ca"]),
    ("haemoglobin, backbone $R_{\\mathrm g}$", hb(V), hb(C), "crystal %.1f" % crystal("models/hb.txt")["rg_ca"]),
    ("His$_6$, His$_8$, His$_{10}$ at the film", his(V), his(C), "thesis 58, 50, 55\\,\\%"),
    ("histidine in mixtures, anchored film", mix(V), mix(C), "thesis: histidine binds"),
    ("insulin staying at the film (imidazole beads at zinc)", ins(V), ins(C), "thesis: only with tag"),
    ("kalata B1", kb1(V), kb1(C), "binds to membranes~\\cite{huang2009}"),
    ("C$_{12}$E$_6$ at the water surface", surf(V), surf(C), "\\qty{1.8}{\\pernmsq}~\\cite{lu1994}"),
    ("cations with an anion in contact", ions("v01"), ions("c08"), "\\qty{11.6}{\\percent} for an ideal solution"),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    s = ["\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth} >{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}p{0.16\\textwidth}@{}}",
         "\\toprule", "quantity & revised model, \\set{AA\\_V01} & revised model, \\set{AA\\_C08} & reference \\\\", "\\midrule"]
    for r in ROWS:
        s.append(" & ".join(r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabularx}", ""]
    open(os.path.join(OUT, "p_compare.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(s))
    for r in ROWS:
        print("  %-48s | %s | %s" % r[:3])
    ctl, base = X.get("ctl", {}), C["zn_anch"]["his8"]
    cam_base = {x["k"]: x for x in C["cam"]}[2]
    rows = [("stand-ins of this work (guanidine 11.5, imidazole 39.8, zinc acetate 6.2)", "%.2f" % cam_base["rg"], "%.1f" % (100 * base["contact"]))]
    for k, lab in (("eps8", "guanidine and imidazole 8.0"), ("eps78", "guanidine and imidazole 78.4")):
        a, b = ctl.get("cam_" + k), ctl.get("zn_his8_" + k)
        rows.append((lab, "%.2f" % a["rg"] if a else "--", "%.1f" % (100 * b["contact"]) if b else "--"))
    b = ctl.get("zn_his8_znw")
    rows.append(("zinc acetate 74.2", "--", "%.1f" % (100 * b["contact"]) if b else "--"))
    s = ["\\begin{tabular}{@{}l r r@{}}", "\\toprule", "permittivities & calmodulin, $R_{\\mathrm g}$ / \\si{\\angstrom} & His$_8$ at the film / \\% \\\\", "\\midrule"]
    s += [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}", ""]
    open(os.path.join(OUT, "p_controls.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(s))
    for r in rows:
        print("  ctl %-70s %s %s" % r)


if __name__ == "__main__":
    main()
