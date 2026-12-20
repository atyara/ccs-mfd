"""Diagrams of the thesis experiments with the revised model: original repulsions AA_V01 beside the
particle set AA_C08, for the paper: paper/fig/p_*.pdf|png.

usage: MFD_LANG=en python tools/paper_c08_figs.py [name ...]      (after tools/paper_c08.py)

Data: thesis2/p_results.json; the time courses of the fusion runs from the analysis.txt of each run.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_figs as F  # noqa: E402
from export_rest import crystal  # noqa: E402
from f_figs import plt, K, CM, Line2D  # noqa: E402

X = json.load(open("thesis2/p_results.json", encoding="utf-8"))
V, C = X["v01"], X["c08"]
CV, CC, GREY = K["orange"], K["blue"], K["grey"]
LV, LC = "AA_V01", "AA_C08"
DASH = (0, (3, 2))


def fus_series(run):
    rows = []
    for ln in open(os.path.join(run, "analysis.txt")):
        m = re.match(r"\s*(\d+) ([\d.]+)us hc\s+(\d+) c\s+(\d+).*cargo trans\s+(\d+) lumen\s+(\d+) out\s+(\d+).*pore\s+([\d.]+)", ln)
        if m:
            rows.append([float(m.group(k)) for k in (2, 5, 6, 8)])
    a = np.array(rows)
    rc = json.load(open(os.path.join(run, "meta.json")))["rc_angstrom"]
    return dict(t=a[:, 0], trans=100 * a[:, 1] / 45000, lumen=100 * a[:, 2] / 45000, pore=a[:, 3] * (rc / 10) ** 2)


def membrane():
    """a thickness of the DMPC bilayer against the area per lipid, b cargo across the flat membrane, c open area of the flat membrane."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17 * CM, 5.6 * CM), gridspec_kw=dict(wspace=0.42))
    for D, col, lab in ((V, CV, LV), (C, CC, LC)):
        s = [D["series"][k] for k in sorted(D["series"], key=int) if D["series"][k]]
        a.plot([x["area"] for x in s], [x["hh"] for x in s], color=col, marker="o", ms=3.5, label=lab)
        a.plot([x["area"] for x in s], [x["hyd"] for x in s], color=col, marker="o", mfc="white", ms=3.5, ls=DASH)
    a.plot([60.6], [35.3], color=K["ink"], marker="s", ms=4.5, ls="")
    a.plot([60.6], [25.4], color=K["ink"], marker="s", mfc="white", ms=4.5, ls="")
    F.axes(a, "area per lipid / Å²", "thickness / Å", "a")
    a.legend(handles=[Line2D([], [], color=CV, lw=1.3, label=LV), Line2D([], [], color=CC, lw=1.3, label=LC), Line2D([], [], color=K["ink"], marker="s", ms=4, ls="", label="measured"),
                      Line2D([], [], color=GREY, marker="o", ms=3.5, label="head to head"), Line2D([], [], color=GREY, marker="o", mfc="white", ms=3.5, ls=DASH, label="hydrophobic")],
             loc="lower left", ncol=2, bbox_to_anchor=(-0.3, 1.0), fontsize=5.8, columnspacing=0.7, handlelength=1.4, handletextpad=0.4)
    a.set_title("a", y=1.3, x=-0.3)
    runs = [("runs/m3/fus_stretch_s1", CV, "-", LV + ", strain %.0f %%" % V["fus"]["stretch_s1"]["strain"]), ("runs/m3/fus_stretch_s2", CV, DASH, None),
            ("runs/p/fus_stretch_s1", CC, "-", LC + ", strain %.0f %%" % C["fus"]["stretch_s1"]["strain"]), ("runs/p/fus_stretch_s2", CC, DASH, None)]
    for k, col in (("mid3650", K["purple"]), ("mid3750", K["green"])):
        for s, ls in (("s1", "-"), ("s2", DASH)):
            run = "runs/p/fus_%s_%s" % (k, s)
            if os.path.exists(os.path.join(run, "analysis.txt")):
                strain = (C["fus"].get(k + "_" + s) or {}).get("strain")
                runs.append((run, col, ls, (LC + ", strain %.0f %%" % strain) if s == "s1" and strain else None))
    for s, ls in (("s1", "-"), ("s2", DASH)):
        run = "runs/p/fus_noborn_" + s
        if os.path.exists(os.path.join(run, "analysis.txt")):
            runs.append((run, K["cyan"], ls, (LC + ", no Born term, %.0f %%" % C["fus"]["stretch_s1"]["strain"]) if s == "s1" else None))
    for run, col, ls, lab in runs:
        s = fus_series(run)
        b.plot(s["t"], s["trans"], color=col, ls=ls, label=lab, lw=1.1)
        c.plot(s["t"], s["pore"], color=col, ls=ls, lw=1.1)
    F.axes(b, "time / µs", "cargo across the membrane / %", "b")
    b.set_ylim(0, 100)
    b.legend(loc="lower left", ncol=3, bbox_to_anchor=(-0.3, 1.04), fontsize=5.8, columnspacing=0.8, handlelength=1.3, handletextpad=0.4)
    b.set_title("b", y=1.3, x=-0.3)
    F.axes(c, "time / µs", "hole in the flat membrane / nm²", "c")
    c.set_title("c", y=1.3, x=-0.3)
    F.save(fig, "p_membrane")


def proteins():
    """a calmodulin: radius of gyration against the backbone force constant, b haemoglobin, c kalata B1 at the membrane."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17 * CM, 5.4 * CM), gridspec_kw=dict(wspace=0.45))
    ks = [0, 0.01, 0.1, 1, 2, 3, 4, 5, 10]
    for D, col, lab in ((V, CV, LV), (C, CC, LC)):
        r = {x["k"]: x for x in D["cam"]}
        xs = [i for i, k in enumerate(ks) if k in r]
        a.plot(xs, [r[ks[i]]["bb"] for i in xs], color=col, marker="o", ms=3.5, lw=1.1, label=lab)
    # Frame zero already contains displacement during minimisation.
    ref = crystal("models/cam.txt")["rg_ca"]
    a.axhline(ref, color=K["ink"], lw=0.8, ls=DASH)
    a.text(8.1, ref + 0.3, "crystal", ha="right", va="bottom", fontsize=6.5, color=K["ink"])
    a.set_xticks(range(len(ks)))
    a.set_xticklabels(["%g" % k for k in ks], fontsize=6, rotation=45)
    a.set_xlabel("$k_\\mathrm{BB}$")
    a.set_ylabel("calmodulin, backbone $R_\\mathrm{g}$ / Å")
    a.set_title("a")
    a.legend(loc="upper right", fontsize=7)
    labs, xs = ["free", "contact\nsprings"], np.arange(2)
    for D, col, lab, dx in ((V, CV, LV, -0.19), (C, CC, LC, 0.19)):
        h = [D["hb"][k] for k in ("free", "inter8")]
        b.bar([x + dx for x in xs], [r["bb"] if r else 0.0 for r in h], width=0.36, color=col, label=lab)
        for x, r in zip(xs, h):       # a bar beyond the axis: its value is written at its top
            if r and r["bb"] > 30:
                b.text(x + dx, 29.5, "%.0f" % r["bb"], ha="center", va="top", fontsize=6.5, color="white", fontweight="bold")
    ref = crystal("models/hb.txt")["rg_ca"]
    b.axhline(ref, color=K["ink"], lw=0.8, ls=DASH)
    b.text(0.96, ref + 0.15, "crystal", transform=b.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5, color=K["ink"])
    b.set_xticks(xs)
    b.set_xticklabels(labs)
    b.set_ylabel("haemoglobin, backbone $R_\\mathrm{g}$ / Å")
    b.set_ylim(18, 30)
    b.set_title("b")
    b.grid(axis="x", visible=False)
    b.legend(loc="upper right", fontsize=7)
    b.set_xlim(-0.5, 2.1)
    ns = ["24", "144", "264", "350"]
    for D, col, lab in ((V, CV, LV), (C, CC, LC)):
        pts = [(int(n), 100 * D["kb1"][n]["ads_end"]) for n in ns if D["kb1"].get(n)]
        c.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker="o", ms=3.5, label=lab)
    F.axes(c, "kalata B1 peptides", "peptides at the membrane / %", "c")
    c.set_ylim(0, 100)
    c.legend(loc="upper center", ncol=2, fontsize=7, columnspacing=0.8, handlelength=1.2)
    F.save(fig, "p_proteins")


def zinc():
    """a histidine peptides at the zinc ricinoleate film, b histidine against the partner in mixtures, c insulin."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17 * CM, 5.6 * CM), gridspec_kw=dict(wspace=0.42, width_ratios=(1, 1.25, 0.9)))
    th = dict(his6=58, his8=50, his10=55)       # thesis fig. 7.26, as stored in viz_rest/data/zn.json
    hs = ["his6", "his8", "his10"]
    sets = [("thesis", GREY, None, [th[h] for h in hs]), (LV + ", anchored", CV, None, [100 * V["zn_anch"][h]["contact"] for h in hs]), (LC + ", anchored", CC, None, [100 * C["zn_anch"][h]["contact"] for h in hs]),
            (LV + ", free film", CV, "///", [100 * V["zn_film"][h]["contact"] for h in hs]), (LC + ", free film", CC, "///", [100 * C["zn_film"][h]["contact"] for h in hs])]
    w = 0.16
    for i, (lab, col, hatch, vals) in enumerate(sets):
        a.bar([x + (i - 2) * w for x in range(3)], vals, width=w, color=col if not hatch else "white", edgecolor=col, hatch=hatch, lw=0.6, label=lab)
    ctl = X.get("ctl", {})
    pts = [100 * ctl[k]["contact"] for k in ("zn_his8_eps8", "zn_his8_eps78", "zn_his8_znw") if k in ctl]
    if pts:
        a.plot([1.0] * len(pts), pts, color=K["ink"], marker="_", ms=7, ls="", label="controls")
    a.set_xticks(range(3))
    a.set_xticklabels(["His$_6$", "His$_8$", "His$_{10}$"])
    a.set_ylabel("peptides at the film / %")
    a.set_ylim(0, 70)
    a.grid(axis="x", visible=False)
    a.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.5), fontsize=6, columnspacing=0.8, handlelength=1.2, handletextpad=0.4)
    a.set_title("a", y=1.42)
    ps = ["Ala", "Pro", "Leu", "Ile", "Phe", "Trp"]
    for i, (D, col, lab) in enumerate(((V, CV, LV), (C, CC, LC))):
        m = D["zn_anch"]
        b.bar([x + (2 * i - 1.5) * 0.2 for x in range(6)], [100 * m["mix_" + p]["his"] for p in ps], width=0.2, color=col, label=lab + ", histidine")
        b.bar([x + (2 * i - 0.5) * 0.2 for x in range(6)], [100 * m["mix_" + p]["partner"] for p in ps], width=0.2, color="white", edgecolor=col, hatch="///", lw=0.6, label=lab + ", partner")
    b.set_xticks(range(6))
    b.set_xticklabels(ps)
    b.set_xlabel("partner amino acid")
    b.set_ylabel("amino acids at the film / %")
    b.grid(axis="x", visible=False)
    b.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.5), fontsize=6, columnspacing=0.8, handlelength=1.2, handletextpad=0.4)
    b.set_title("b", y=1.42)
    ks = [("wt", "wild\ntype"), ("his6", "His$_6$"), ("his8", "His$_8$")]
    for D, col, lab, dx in ((V, CV, LV, -0.19), (C, CC, LC, 0.19)):
        c.bar([x + dx for x in range(3)], [100 * D["ins"][k]["frac"] for k, _ in ks], width=0.36, color=col, label=lab)
        for x, (k, _) in enumerate(ks):
            c.text(x + dx, 100 * D["ins"][k]["frac"] + 2, "%.1f" % D["ins"][k]["im"], ha="center", va="bottom", fontsize=6, color=K["ink"])
    c.set_xticks(range(3))
    c.set_xticklabels([l for _, l in ks], fontsize=7)
    c.set_ylabel("insulin at the film / % of the frames")
    c.set_ylim(0, 118)
    c.set_yticks([0, 25, 50, 75, 100])
    c.grid(axis="x", visible=False)
    c.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.5), fontsize=6, handlelength=1.2)
    c.set_title("c", y=1.42)
    F.save(fig, "p_zinc")


def surf():
    """a surface tension against the surface coverage of C_xE_6, b ion pairs."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(15 * CM, 5.6 * CM), gridspec_kw=dict(wspace=0.35, width_ratios=(1.3, 1)))
    mk = {6: "v", 12: "o", 16: "s"}
    for D, col, fill in ((V, CV, False), (C, CC, True)):
        for x in (6, 12, 16):
            r = sorted((q["coverage"], q["gamma"]) for q in D["surf"]["rows"] if q["x"] == x and q["in_micelles"] < 1)
            a.plot([0.0] + [p[0] for p in r], [D["surf"]["water"]] + [p[1] for p in r], color=col, marker=mk[x], ms=3.8, mfc=col if fill else "white", lw=1.0 if x == 12 else 0.6)
            m = [(q["coverage"], q["gamma"]) for q in D["surf"]["rows"] if q["x"] == x and q["in_micelles"] >= 1]
            a.plot([p[0] for p in m], [p[1] for p in m], color=col, marker="*", ms=6, ls="", mfc=col if fill else "white")
    a.axvline(1.8, color=K["ink"], lw=0.8, ls=DASH)
    a.text(1.84, 76, "measured saturation\nof C$_{12}$E$_6$", ha="left", va="top", fontsize=6.3, color=K["ink"])
    F.axes(a, "surfactants per nm² of surface", "surface tension / mN m$^{-1}$", "a")
    a.set_ylim(0, 78)
    a.legend(handles=[Line2D([], [], color=CV, marker="o", mfc="white", ms=3.8, label=LV), Line2D([], [], color=CC, marker="o", ms=3.8, label=LC),
                      Line2D([], [], color=GREY, marker="v", ms=3.8, ls="", label="C$_6$E$_6$"), Line2D([], [], color=GREY, marker="o", ms=3.8, ls="", label="C$_{12}$E$_6$"),
                      Line2D([], [], color=GREY, marker="s", ms=3.8, ls="", label="C$_{16}$E$_6$"), Line2D([], [], color=GREY, marker="*", ms=6, ls="", label="with micelles")],
             loc="lower left", ncol=2, fontsize=6.3, columnspacing=0.8, handletextpad=0.4)
    I = X["ions"]
    bars = [("v01:dt 0.04", CV, None, "with\ncharge"), ("c08:dt 0.04", CC, None, ""), ("c08:dt 0.01", CC, "...", ""), ("v01:no charge", CV, "///", "without\ncharge"), ("c08:no charge", CC, "///", "")]
    xs = [0, 0.42, 0.84, 1.7, 2.12]
    for x, (k, col, hatch, _) in zip(xs, bars):
        if k in I:
            b.bar([x], [100 * I[k]["paired"]], width=0.38, color=col if hatch is None else "white", edgecolor=col, hatch=hatch, lw=0.6)
            b.text(x, 100 * I[k]["paired"] + 0.3, "%.1f" % (100 * I[k]["paired"]), ha="center", va="bottom", fontsize=6, color=K["ink"])
    b.set_xticks([0.42, 1.91])
    b.set_xticklabels(["with charge", "without charge"])
    b.set_ylabel("cations with an anion in contact / %")
    b.set_ylim(0, 22)
    b.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color=CV, label=LV), Patch(color=CC, label=LC), Patch(facecolor="white", edgecolor=CC, hatch="...", lw=0.6, label=LC + ", $\\Delta t$ = 0.01")],
             loc="upper right", fontsize=6.5, handlelength=1.2)
    b.set_title("b")
    F.save(fig, "p_surf")


FIGS = dict(p_membrane=membrane, p_proteins=proteins, p_zinc=zinc, p_surf=surf)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
