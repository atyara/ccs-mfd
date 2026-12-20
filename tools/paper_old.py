"""Print diagrams of the runs with the original thesis parameters (set AA_V01, thesis method) for the paper: paper/fig/old_*.pdf|png.

usage: MFD_LANG=en python tools/paper_old.py [name ...]

Data: viz/data, viz_fusion/data, viz_rest/data (written by the export scripts of the three result pages).
Thesis values are those stored in these files (read from the thesis tables and figures) or given below with their source.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_figs as F  # noqa: E402
from f_figs import plt, K, ORDER, CM, Line2D  # noqa: E402

GREY = K["grey"]


def J(p):
    return json.load(open(p, encoding="utf-8"))


def dmpc():
    """a density profile of the 1600-lipid bilayer, b thickness against the lipid number, c lipids in the other leaflet against the bond length."""
    s = J("viz/data/series.json")["series"]
    f = J("viz/data/flipflop.json")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17 * CM, 5.6 * CM), gridspec_kw=dict(wspace=0.42))
    p = next(x for x in s if x["lipids"] == 1600)["profiles"]
    z = [v / 10 for v in p["z_A"]]
    for k, lab, col in (("water", "water", K["cyan"]), ("tails", "chains", K["green"]), ("MeAc", "ester", K["orange"]), ("DMPN", "phosphate", K["red"]), ("TriMeNH2P", "choline", K["blue"])):
        a.plot(z, p[k], color=col, label=lab)
    a.set_xlim(-5, 5)
    F.axes(a, "distance from the mid-plane / nm", "beads per $r_\\mathrm{c}^3$", "a")
    a.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.32), fontsize=6.5, columnspacing=0.8, handlelength=1.0, handletextpad=0.4)
    a.set_title("a", y=1.26)
    # thesis values read from thesis Figs. 6.4 and 6.5 (hydrophobic, total)
    th = {1400: (17, 33), 1600: (20, 46), 1700: (23, 47), 1800: (23, 49), 2000: (26, 49), 2200: (33, 53), 2400: (37, 58)}
    n = [x["lipids"] for x in s]
    b.plot(n, [x["total"] for x in s], color=K["blue"], marker="o", ms=3.5, label="total, this work")
    b.plot(n, [x["core10"] for x in s], color=K["green"], marker="o", ms=3.5, label="core, this work")
    b.plot(list(th), [v[1] for v in th.values()], color=K["blue"], ls="", marker="s", mfc="white", ms=4.5, label="total, thesis")
    b.plot(list(th), [v[0] for v in th.values()], color=K["green"], ls="", marker="s", mfc="white", ms=4.5, label="hydrophobic, thesis")
    F.axes(b, "lipids in the box", "thickness / Å", "b")
    b.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.32), fontsize=6.5, handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
    b.set_title("b", y=1.26)
    b.set_ylim(10, 70)
    r0 = {"MFsim": 1.05, "0,75": 0.75, "0,5": 0.5, "0,4": 0.4, "0,25": 0.25, "0": 0.0}
    pts = sorted((r0[x["label"]], x["other"][-1]) for x in f["r0"])
    c.plot([p_[0] for p_ in pts[:-1]], [p_[1] for p_ in pts[:-1]], color=K["blue"], marker="o", ms=3.5)
    c.plot([pts[-1][0]], [pts[-1][1]], color=K["blue"], marker="D", ms=4.5, ls="")
    c.annotate("volume-based\nbond lengths", (pts[-1][0], pts[-1][1]), xytext=(1.08, 300), fontsize=6.5, ha="right", color=K["ink"], arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
    c.axhline(156, color=GREY, lw=0.8, ls=(0, (3, 2)))
    c.text(1.05, 165, "thesis: 156", ha="right", va="bottom", fontsize=7, color=GREY)
    F.axes(c, "bond length $r_0$ / $r_\\mathrm{c}$", "lipids in the other leaflet", "c")
    c.set_title("c", y=1.26)
    F.save(fig, "old_dmpc")


def surf():
    """Surface tension against the number of surfactants per interface: thesis, ideal air (23.03), Me-air 30."""
    c = J("viz_rest/data/ch4.json")
    fig, axs = plt.subplots(1, 4, figsize=(17 * CM, 5.2 * CM), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, x in zip(axs, ("6", "10", "12", "16")):
        n = [r["n"] for r in c["chains"][x]]
        ax.plot(n, c["thesis_g"][x], color=K["ink"], ls="", marker="s", mfc="white", ms=3.6, label="thesis")
        ax.plot(n, [r["g"] for r in c["chains"][x]], color=K["blue"], marker="o", ms=2.8, label="this work, $a$(Me, air) = 23.03")
        ax.plot([r["n"] for r in c["variant"]["chains"][x]], [r["g"] for r in c["variant"]["chains"][x]], color=K["orange"], marker="o", ms=2.8, label="this work, $a$(Me, air) = 30")
        ax.axvline(c["thesis_onset"][x], color=GREY, lw=0.7, ls=(0, (2, 2)))
        F.axes(ax, "", "surface tension / mN m$^{-1}$" if ax is axs[0] else "", "C$_{%s}$E$_6$" % x)
        ax.set_xticks([0, 500, 1000])
        ax.set_xlim(0, 1600)
        ax.set_ylim(0, 75)
    fig.supxlabel("surfactant molecules per interface", fontsize=8.5, y=-0.06)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98), fontsize=7.5)
    F.save(fig, "old_surf")


def ions():
    """Radius of gyration of the original ion pairs against time for the effective charges of thesis table 5.2."""
    c = J("viz_rest/data/ch5.json")
    fig, ax = plt.subplots(figsize=(8.6 * CM, 6.0 * CM))
    for i, r in enumerate(c["runs"]):
        key = "%.1f" % r["c"]
        ax.plot(r["t"], r["rg"], color=ORDER[i % len(ORDER)], lw=1.0)
        ax.plot(c["thesis"]["t"], c["thesis"][key], color=ORDER[i % len(ORDER)], ls="", marker="s", mfc="white", ms=3.2)
        F.end_label(ax, r["t"][-1], r["rg"][-1], "%g" % r["c"], ORDER[i % len(ORDER)])
    F.axes(ax, "time / ns", "$R_\\mathrm{g}$ of the original pairs / Å")
    ax.text(1.02, 1.1, "$c_\\mathrm{eff}$", transform=ax.transAxes, fontsize=7.5, color=K["ink"])
    ax.legend(handles=[Line2D([], [], color=K["ink"], lw=1.0, label="this work"), Line2D([], [], color=K["ink"], ls="", marker="s", mfc="white", ms=3.2, label="thesis, Table 5.2")],
              loc="lower right", fontsize=7)
    ax.set_xlim(0, 400)
    F.save(fig, "old_ions")


def fusion():
    """a pore area, b cargo that has crossed, both runs in the thesis box; c cargo across after 3.4 us against the membrane tension."""
    v = J("viz_fusion/data/vesicle.json")
    b = J("viz_fusion/data/baro.json")
    nm2 = (v["rc"] / 10) ** 2
    fig, (a, bx, c) = plt.subplots(1, 3, figsize=(17 * CM, 5.4 * CM), gridspec_kw=dict(wspace=0.42))
    for i, (s, lab) in enumerate(((v["series"], "run 1"), (v["runs"]["s2"], "run 2"))):
        a.plot(s["time_us"], [p * nm2 for p in s["pore"]], color=ORDER[i], label=lab)
        bx.plot(s["time_us"], [100 * x / v["n_cargo"] for x in s["cargo_trans"]], color=ORDER[i], label=lab)
    for ax in (a, bx):
        ax.axvline(0.60, color=GREY, lw=0.7, ls=(0, (2, 2)))
    a.text(0.66, 0.97, "thesis:\npore at 0.60 µs", transform=a.get_xaxis_transform(), fontsize=6.5, color=GREY, va="top")
    F.axes(a, "time / µs", "pore area / nm²", "a")
    a.legend(loc="center right", fontsize=7)
    F.axes(bx, "time / µs", "cargo across the membrane / %", "b")
    bx.set_ylim(0, 100)
    tens = {"fest": 24, "g2": 15, "g2s2": 15, "g15": 11, "g1": 7.5, "g0": 0}
    pts = sorted((t, 100 * b["runs"][k]["series"]["cargo_trans"][-1] / v["n_cargo"]) for k, t in tens.items() if k in b["runs"])
    c.plot([p[0] for p in pts], [p[1] for p in pts], color=K["blue"], ls="", marker="o", ms=4.5)
    c.axvspan(7.5, 11, color=K["orange"], alpha=0.18, lw=0)
    c.text(9.25, 50, "threshold", rotation=90, ha="center", va="center", fontsize=6.5, color=K["orange"])
    c.text(24, 86, "thesis box", ha="right", va="top", fontsize=6.5, color=GREY)
    F.axes(c, "tension / mN m$^{-1}$", "cargo across after 3.4 µs / %", "c")
    c.set_ylim(0, 100)
    c.set_xlim(-1.5, 26)
    F.save(fig, "old_fusion")


def kalata():
    """Deflection amplitude of the membrane against the number of kalata B1 peptides."""
    k = J("viz_rest/data/kb1.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(17 * CM, 5.6 * CM), gridspec_kw=dict(wspace=0.3))
    n = k["thesis"]["n"]
    a.plot(n, k["thesis"]["amp"], color=K["ink"], ls="", marker="s", mfc="white", ms=4, label="thesis, Table 7.9")
    a.plot(n, [k["runs"][str(x)]["summary"]["amp_A"] for x in n], color=K["blue"], marker="o", ms=3.5, label="this work")
    F.axes(a, "kalata B1 peptides", "deflection amplitude / Å", "a")
    a.legend(loc="upper left", fontsize=7)
    s = k["runs"]["pore"]["series"]
    b.plot(s["time_us"], s["pore_nm"], color=K["red"])
    b.axhline(8.0, color=GREY, lw=0.8, ls=(0, (3, 2)))
    b.text(0.5, 8.4, "thesis: 8.0 nm", fontsize=7, color=GREY, va="bottom")
    F.axes(b, "time / µs", "pore width / nm", "b")
    F.save(fig, "old_kalata")


def proteins():
    """a calmodulin R_g against the force constant of the backbone potentials, b haemoglobin R_g and a probe distance over 76 us."""
    p = J("viz_rest/data/prot.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(17 * CM, 5.6 * CM), gridspec_kw=dict(wspace=0.3, width_ratios=(1, 1.25)))
    ks = [x["k"] for x in p["cam"]["k"]]
    xs = list(range(len(ks)))
    for i, x in enumerate(p["cam"]["k"]):
        st = x["stats"]["rg"]
        a.plot([i - 0.14] * 2, [st["q1"], st["q3"]], color=K["blue"], lw=3.2, solid_capstyle="butt")
        a.plot([i - 0.14] * 2, [st["min"], st["max"]], color=K["blue"], lw=0.8)
        a.plot([i - 0.14], [st["med"]], color="white", marker="_", ms=4, mew=1.2)
        t = p["thesis"]["k_rg"][i]
        a.plot([i + 0.14] * 2, [t[1], t[3]], color=GREY, lw=3.2, solid_capstyle="butt")
        a.plot([i + 0.14] * 2, [t[0], t[4]], color=GREY, lw=0.8)
        a.plot([i + 0.14], [t[2]], color="white", marker="_", ms=4, mew=1.2)
    a.axhline(p["models"]["cam"]["rg_ca"], color=K["green"], lw=0.8, ls=(0, (3, 2)))
    a.text(len(ks) - 0.6, p["models"]["cam"]["rg_ca"] - 0.12, "crystal, α-carbons", fontsize=6.5, color=K["green"], ha="right", va="top")
    a.set_xticks(xs)
    a.set_xticklabels(["%g" % k_ for k_ in ks], fontsize=7)
    a.set_xlabel("force constant $k_\\mathrm{BB}$")
    a.set_ylabel("$R_\\mathrm{g}$ of calmodulin / Å")
    a.set_title("a")
    a.grid(axis="x", visible=False)
    a.legend(handles=[Line2D([], [], color=K["blue"], lw=3.2, label="this work"), Line2D([], [], color=GREY, lw=3.2, label="thesis, Fig. 7.6")], loc="lower right", fontsize=7)
    h = p["hb"]
    b.plot(h["t_us"], h["rg"], color=K["blue"], lw=0.8, label="$R_\\mathrm{g}$")
    b.plot(h["t_us"], h["d13"], color=K["orange"], lw=0.8, label="$d_{13}$")
    b.axhline(28.5, color=K["blue"], lw=0.7, ls=(0, (3, 2)))
    b.axhline(44.8, color=K["orange"], lw=0.7, ls=(0, (3, 2)))
    b.set_xlim(0, 92)
    b.text(78, 28.5, "thesis\nmean", fontsize=6.5, color=K["blue"], ha="left", va="center")
    b.text(78, 44.8, "thesis\nmean", fontsize=6.5, color=K["orange"], ha="left", va="center")
    F.axes(b, "time / µs", "haemoglobin: distance / Å", "b")
    b.legend(loc="upper left", ncol=2, fontsize=7)
    F.save(fig, "old_proteins")


def vesicles():
    """Number of aggregates and size of the largest against time for the random starts of the four membranes."""
    v = J("viz_rest/data/ves.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(17 * CM, 5.4 * CM), gridspec_kw=dict(wspace=0.3))
    for i, (key, lab) in enumerate((("dmpc", "DMPC"), ("er", "ER"), ("mito", "mitochondrial"), ("plasma", "plasma"))):
        s = v["runs"][key + "_random"]["series"]
        a.plot(s["t"][1:], s["n_agg"][1:], color=ORDER[i], label=lab)
        b.plot(s["t"][1:], s["largest"][1:], color=ORDER[i], label=lab)
    a.set_yscale("log")
    a.set_xscale("log")
    b.set_xscale("log")
    F.axes(a, "time / µs", "aggregates", "a")
    a.set_yticks([2, 5, 10, 20, 50])
    a.set_xticks([0.1, 1, 10])
    b.set_xticks([0.1, 1, 10])
    a.minorticks_off()
    F.axes(b, "time / µs", "lipids in the largest aggregate", "b")
    b.axhline(1800, color=GREY, lw=0.7, ls=(0, (3, 2)))
    b.text(0.09, 1760, "all 1800 lipids", fontsize=6.5, color=GREY, va="top")
    a.legend(loc="lower left", fontsize=7)
    F.save(fig, "old_vesicles")


def zinc():
    """a histidine peptides bound to the zinc ricinoleate layer, b insulin molecules at the layer."""
    z = J("viz_rest/data/zn.json")
    p = J("viz_rest/data/prot.json")["ins_sum"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15 * CM, 5.2 * CM), gridspec_kw=dict(wspace=0.35))
    labs = ["His$_6$", "His$_8$", "His$_{10}$"]
    th = [100 * z["thesis"][k] for k in ("his6", "his8", "his10")]
    our = [100 * z["runs"][k]["end"]["zone_His%s" % k[3:]] for k in ("his6", "his8", "his10")]
    x = range(3)
    a.bar([i - 0.19 for i in x], th, width=0.36, color=GREY, label="thesis, Fig. 7.26")
    a.bar([i + 0.19 for i in x], our, width=0.36, color=K["blue"], label="this work")
    a.set_xticks(list(x))
    a.set_xticklabels(labs)
    a.set_ylabel("peptides bound / %")
    a.set_title("a")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right", fontsize=7)
    a.set_ylim(0, 80)
    keys = [("wt", "wild type"), ("his6", "His$_6$"), ("his8", "His$_8$"), ("mix_wt", "wild type\n(mixture)"), ("mix_his", "His$_8$\n(mixture)")]
    b.bar([i - 0.19 for i in range(5)], [100 * p[k]["at_end"] / p[k]["mol"] for k, _ in keys], width=0.36, color=K["blue"], label="at the layer / %")
    b2 = b.twinx()
    b2.bar([i + 0.19 for i in range(5)], [p[k]["im"] for k, _ in keys], width=0.36, color=K["orange"], label="imidazoles at ZnAc")
    b2.spines["right"].set_visible(True)
    b2.grid(False)
    b2.set_ylabel("imidazole beads at ZnAc")
    b2.set_ylim(0, 5.6)
    b2.set_yticks([0, 1, 2, 3, 4])
    b.set_xticks(range(5))
    b.set_xticklabels([l for _, l in keys], fontsize=5.8)
    b.set_ylabel("insulin at the layer / %")
    b.set_ylim(0, 140)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_title("b")
    b.grid(axis="x", visible=False)
    b.legend(handles=[Line2D([], [], color=K["blue"], lw=4, label="at the layer"), Line2D([], [], color=K["orange"], lw=4, label="imidazoles at ZnAc")], loc="upper left", ncol=2, fontsize=6, handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)
    F.save(fig, "old_zinc")


def rev_steps():
    """The revision step by step (values of the method page, viz_method): DMPC area and head-head distance, ion pairing."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17 * CM, 5.4 * CM), gridspec_kw=dict(wspace=0.45))
    labs = ["original", "unit,\nbonds", "Ewald\nsum", "fragment\nvolumes"]
    cols = [GREY, K["cyan"], K["blue"], K["green"]]
    for ax, vals, ref, yl, t, lim in ((a, [77.4, 56.8, 61.6, 59.5], 60.6, "area per lipid / Å²", "a", (40, 82)), (b, [53.1, 37.8, 36.6, 35.1], 35.3, "$D_\\mathrm{HH}$ / Å", "b", (25, 57))):
        ax.bar(range(4), vals, color=cols, width=0.62)
        ax.axhline(ref, color=K["ink"], lw=0.8, ls=(0, (3, 2)))
        for i, v in enumerate(vals):
            ax.text(i, v + 0.6, "%.1f" % v, ha="center", va="bottom", fontsize=6.5, color=K["ink"])
        ax.set_xticks(range(4))
        ax.set_xticklabels(labs, fontsize=5.8)
        ax.set_ylabel(yl)
        ax.set_ylim(*lim)
        ax.set_title(t)
        ax.grid(axis="x", visible=False)
    x = [0, 1]
    c.bar([i - 0.19 for i in x], [29, 17], width=0.36, color=K["orange"], label="$\\Delta t$ = 0.04")
    c.bar([i + 0.19 for i in x], [94, 17], width=0.36, color=K["red"], label="$\\Delta t$ = 0.01")
    c.axhline(11.6, color=K["ink"], lw=0.8, ls=(0, (3, 2)))
    c.set_xticks(x)
    c.set_xticklabels(["point\ncharges", "charge\nclouds"], fontsize=6.5)
    c.set_ylabel("cations with an anion in contact / %")
    c.set_ylim(0, 100)
    c.set_xlim(-0.6, 1.9)
    c.set_title("c")
    c.grid(axis="x", visible=False)
    c.legend(loc="upper right", fontsize=7)
    F.save(fig, "rev_steps")


FIGS = dict(rev_steps=rev_steps, old_dmpc=dmpc, old_surf=surf, old_ions=ions, old_fusion=fusion, old_kalata=kalata, old_proteins=proteins, old_vesicles=vesicles, old_zinc=zinc)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
