"""LaTeX tables of the paper from thesis2/results.json: paper/tables/*.tex (bodies only, the paper supplies caption and label).

usage: python tools/paper_tables.py
"""
import json
import re
import os

R = json.load(open("thesis2/results.json", encoding="utf-8"))
OUT = "paper/tables"


def n(v, d=1):
    return ("%.*f" % (d, v)) if v is not None else "--"


MINUS = re.compile(r"^-(\d)")      # a minus sign, not a hyphen, in front of a negative number


def write(name, spec, head, rows):
    os.makedirs(OUT, exist_ok=True)
    s = ["\\begin{tabular}{%s}" % spec, "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for r in rows:
        s.append(r if isinstance(r, str) else " & ".join(MINUS.sub(r"$-$\1", str(c)) for c in r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}", ""]
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write("\n".join(s))
    print("  " + name)


def anchors():
    frag = {"n-hexane": "Me, Et, Pr, Bu", "1-hexene": "CisButene", "benzene": "Ph", "methanol": "MeOH", "ethanol": "EtOH", "1-propanol": "PrOH", "methyl acetate": "MeAc",
            "N-methylacetamide": "MeAcNH", "1,2-dimethoxyethane": "EO"}
    cite = {"n-hexane": "hefter1989", "1-hexene": "hefter1989", "benzene": "hefter1989", "methanol": "vrbka2005", "ethanol": "vrbka2005,dohnal2006", "1-propanol": "vrbka2005",
            "methyl acetate": "atik2004", "N-methylacetamide": "bernauer2008", "1,2-dimethoxyethane": "ondo2007,ofarrell2010"}
    rows = []
    for a in R["anchors"]:
        x = a["298"]
        rows.append([a["molecule"], "\\frag{%s}" % frag[a["molecule"]].replace(", ", "}, \\frag{"), n(x["meas"], 2), n(x["model"], 2), "%+.3f" % ((x["meas"] - x["model"]) / a["segments"]),
                     "%+.2f" % x["dchi"], n(x["a0"], 2), n(x["a1"], 2), "\\cite{%s}" % cite[a["molecule"]]])
    rows.append("\\midrule")
    cc = {"toluene": "hefter1989,atik2004", "1,4-dioxane": "ondo2007", "dimethyl ether": "--"}
    for c in R["checks"]:
        rows.append([c["molecule"], "(check)", n(c["meas"], 2), n(c["model"], 2), "%+.3f" % c["per_seg"], "", "", "", ("\\cite{%s}" % cc[c["molecule"]]) if cc[c["molecule"]] != "--" else "see text"])
    write("anchors", "llSSSScSl" .replace("S", "r").replace("c", "r"),
          ["molecule", "fragments", "$\\ln\\ginf_{\\mathrm{meas}}$", "$\\ln\\ginf_{\\mathrm{model}}$", "per segment", "$\\Delta\\chi$", "$a$ before", "$a$ after", "source"], rows)


def base():
    meas = {"base_DMPC": "60.6 (30\\,\\si{\\celsius}) \\cite{kucerka2005}", "base_PCPG": "--", "base_DMPE": "gel at 37\\,\\si{\\celsius} \\cite{silvius1982}",
            "base_DMPS": "DOPS 65.3 \\cite{petrache2004}, POPS 62.7 \\cite{pan2014}", "base_DMPSCa": "--", "base_DMPSCa50": "--"}
    lab = {"base_DMPC": "DMPC", "base_PCPG": "DMPC/DMPG 3:1, Na$^+$", "base_DMPE": "DMPE", "base_DMPS": "DMPS, Na$^+$", "base_DMPSCa": "DMPS, Ca$^{2+}$",
           "base_DMPSCa50": "DMPS, Ca$^{2+}$ + \\qty{50}{\\milli\\molar} CaCl$_2$"}
    rows = []
    for k in lab:
        b = R[k]
        hh = n(b["head_head_A"], 1) if k in ("base_DMPC", "base_PCPG") and b.get("head_head_A") is not None else "--"
        rows.append([lab[k], n(b["area_A2"], 1), n(b["hydrophobic_A"], 1), hh, b["flip"], meas[k]])
    write("base", "lrrrrl", ["membrane", "area / \\AAsq", "chain layer / \\si{\\angstrom}", "$D_{\\mathrm{HH}}$ / \\si{\\angstrom}", "flips", "measured area / \\AAsq"], rows)


FORM = {"Vesikel": "vesicle", "offene Scheibe": "open disc", "drei verbundene Bänder": "three joined ribbons", "Ring": "ring", "getrennte Mizellen": "separate micelles",
        "getrennte Scheiben": "separate discs", "gebogene Scheibe": "bent disc", "verzweigter Strang": "branched strand", "vier verbundene Stränge": "four joined strands"}
EDGE = [("patch_dmpc", "none", "0"), ("patch_lmpc_r05", "lyso-PC", "0.5"), ("patch_lmpc_r1", "lyso-PC", "1"), ("patch_lmpc_r2", "lyso-PC", "2"), ("patch_lmpc_r4", "lyso-PC", "4"),
        ("patch_lmpc_only", "lyso-PC", "$\\infty$"), ("patch_c12eo6_r1", "C12E6", "1"), ("patch_c12eo6_r2", "C12E6", "2"), ("patch_c12eo6_r4", "C12E6", "4"),
        ("patch_c12eo6_only", "C12E6", "$\\infty$"), ("patch_oln_r1", "oleate", "1"), ("patch_oln_r2", "oleate", "2"), ("patch_oln_r4", "oleate", "4")]
RAND = [("rand_lmpc_r05", "lyso-PC", "0.5"), ("rand_lmpc_r4", "lyso-PC", "4"), ("rand_c12eo6_r05", "C12E6", "0.5"), ("rand_c12eo6_r4", "C12E6", "4")]


def edge():
    e = R["x4_edge"]
    rows = []
    last = None
    for k, det, r in EDGE:
        d = e[k]
        if last is not None and det != last:
            rows.append("\\addlinespace")
        last = det
        ax = d["largest_axes_nm"]
        rows.append([det, r, FORM[d["form"]], "%.1f $\\times$ %.1f $\\times$ %.1f" % tuple(ax), n(d["flatness"], 2)])
    write("edge", "lclcr", ["detergent", "$\\Rdet$", "shape after \\qty{13}{\\micro\\second}", "gyration axes / \\si{\\nano\\metre}", "flatness"], rows)
    rows = []
    for k, det, r in RAND:
        d = e[k]
        sizes = [s[0] for s in d["sizes"]]
        rows.append([det, r, d["n_agg"], "%d--%d" % (min(sizes), max(sizes)), "%.0f" % d["mean_size"], FORM[d["form"]]])
    write("edge_random", "lcrrrl", ["detergent", "$\\Rdet$", "aggregates", "size range", "mean size", "shape"], rows)


def binding():
    b = R["x6_binding"]
    rows = []
    for k, lab in (("NaW", "Na$^+$"), ("CaW", "Ca$^{2+}$")):
        x = b[k]
        pl = {round(p["d_nm"], 1): p for p in x["planes"]}
        rows.append([lab, n(x["area_A2"], 1), "%.0f" % (100 * x["contact"]), n(x["phosphates"], 2), n(1000 * x["c_mid_M"], 1), n(x["gouy_chapman_nm"], 3),
                     n(pl[0.0]["sigma_per_lipid"], 2), n(pl[0.3]["sigma_per_lipid"], 2), n(pl[0.8]["sigma_per_lipid"], 2), n(x["stern_rest"], 2), n(x["model_reaches_stern_rest_nm"], 2),
                     "%.1f--%.1f" % (pl[0.3]["K_per_M"], pl[0.8]["K_per_M"]), n(x["K_measured"], 1)])
    write("binding", "lrrrrrrrrrrrr",
          ["ion", "$A$", "contact", "$n_{\\mathrm{P}}$", "$c_{\\mathrm{mid}}$", "$b$", "$\\sigma(0)$", "$\\sigma(0.3)$", "$\\sigma(0.8)$", "$\\sigma_{\\mathrm{Stern}}$", "$d^{*}$",
           "$K_{\\mathrm{app}}$", "$K_{\\mathrm{meas}}$"], rows)


def drop():
    x = R["x5"]
    lab = {"none": "water only", "OLN": "oleate in the water", "OLA": "oleic acid in the water", "OLNin": "oleate in the oil", "OLAin": "oleic acid in the oil"}
    rows = []
    for s in ("none", "OLN", "OLA", "OLNin", "OLAin"):
        r = [lab[s]]
        for w in ("EtOH", "MeAc", "Et"):
            d = x.get("%s_%s" % (w, s))
            r.append("--" if d is None else ("lifted off" if d["off"] else "%.0f" % d["theta"]))
        d = x.get("EtOH_%s" % s)
        r.append("--" if d["soap_at_drop"] is None else "%.0f" % (100 * d["soap_at_drop"]))
        rows.append(r)
    write("drop", "lrrrr", ["liquid", "polar wall", "ester wall", "non-polar wall", "at the drop / \\%"], rows)


def soap():
    s, r = R["x1_sheet"], R["x1_random"]
    state = {"000": "thick oil slab", "025": "continuous oil film", "050": "closed bilayer", "075": "closed bilayer", "100": f"{s['100']['n_agg']} compact aggregates"}
    rows = []
    for k in ("000", "025", "050", "075", "100"):
        a, b = s[k], r[k]
        area = n(a["area_A2"], 1) if a["whole"] else "--"
        thickness = n(a["thick_A"] / 10, 1) if a["whole"] else "--"
        rows.append(["%d" % int(k), state[k], area, thickness, "--" if a["HAc_buried"] is None else "%.0f" % (100 * a["HAc_buried"]),
                     b["n_agg"], b["largest"], "%.0f" % b["mean_size"]])
    write("soap", "rlrrrrrr", ["charged / \\%", "sheet start: end state", "area / \\AAsq", "chain layer / \\si{\\nano\\metre}", "COOH buried / \\%", "aggregates", "largest", "mean size"], rows)


def pores():
    x = R["x2"]
    rows = []
    for k, lab in (("imb_0", "0"), ("imb_25", "25"), ("imb_75", "75"), ("imb_200", "200"), ("imb_400", "400"), ("imb_600", "600"), ("noborn_0", "0, no Born term"),
                   ("noborn_200", "200, no Born term")):
        d = x[k]
        ev = d["events"]
        t0 = ("%.2f" % ev[0]["t0_us"]) if ev and "noborn" not in k else "--"
        rows.append([lab, d["q0"], d["q1"], d["crossings"], t0, ("%.2f" % d["dv_model_V"]).replace("-0.00", "0.00")])
    write("pores", "lrrrrr", ["$N$", "$Q_{\\mathrm{start}}$ / $e$", "$Q_{\\mathrm{end}}$ / $e$", "crossings", "first burst / \\si{\\micro\\second}", "$\\Delta V_{\\mathrm{end}}$ / \\si{\\volt}"], rows)


def peptide():
    x = R["x3"]
    rows = []
    for k, lab in (("pcpg_s1", "DMPC/DMPG 3:1, run 1"), ("pcpg_s2", "DMPC/DMPG 3:1, run 2"), ("pc_s1", "DMPC, run 1"), ("pc_s2", "DMPC, run 2")):
        d = x[k]
        t = d["t_half_bound_us"]
        rows.append([lab, n(d["bound"], 1), n(d["inserted"], 1), n(d["spanning"], 1), "--" if t != t else n(t, 2), "%.0f" % (100 * d["hole_max"])])
    write("peptide", "lrrrrr", ["membrane", "bound", "in the head-group layer", "reaching the mid-plane", "$t_{1/2}$ / \\si{\\micro\\second}", "hole / \\%"], rows)


def calcium():
    x = R["x6"]
    rows = []
    for k, lab in (("CaW", "Ca$^{2+}$ (counter-ions only)"), ("Ca50", "Ca$^{2+}$ + \\qty{50}{\\milli\\molar} CaCl$_2$"), ("NaW", "Na$^+$ (counter-ions only)")):
        d = x[k]
        f = d["rc_A"] / 10
        rows.append([lab, n(d["gap_start"] * f, 1), n(d["gap"] * f, 1), "%.0f" % (100 * d["cat_bound"]), d["tail_contact"], n(d["aspect_end"], 2), n(100 * d["cargo_out_end"] / d["n_cargo"], 1)])
    write("calcium", "lrrrrrr", ["counter-ion", "gap start / \\si{\\nano\\metre}", "gap end / \\si{\\nano\\metre}", "at a head / \\%", "contacts", "aspect ratio", "cargo out / \\%"], rows)


def detergent():
    x = R["x4"]
    rows = []
    for d, lab in (("lmpc", "lyso-PC"), ("c12eo6", "C12E6"), ("oln", "oleate")):
        for r in ("05", "1", "2", "4"):
            k = "%s_r%s" % (d, r)
            if k not in x:
                continue
            v = x[k]
            rows.append([lab, {"05": "0.5"}.get(r, r), "network" if v["kind"] == "network" else "closed sheet", "%.0f" % (100 * v["hole_end"]), n(v["area_A2"], 1), n(v["thick_A"] / 10, 1)])
        rows.append("\\addlinespace")
    write("detergent", "lclrrr", ["detergent", "$\\Rdet$", "state after \\qty{10}{\\micro\\second}", "holes / \\%", "area / \\AAsq", "chain layer / \\si{\\nano\\metre}"], rows[:-1])


if __name__ == "__main__":
    for f in (anchors, base, edge, binding, drop, soap, pores, peptide, calcium, detergent):
        f()
