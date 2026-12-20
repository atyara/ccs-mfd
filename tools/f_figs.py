"""Diagrams of the final pass for print: thesis2/fig/<name>.pdf and .png (300 dpi).

usage: python tools/f_figs.py [name ...]      (after tools/export_f.py, which writes thesis2/results.json)

One function per figure; a figure whose runs are missing is skipped. German labels, decimal comma.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_en  # noqa: E402

OUT = f_en.OUT
K = dict(blue="#3563d6", orange="#ef8a1f", green="#3aa548", red="#d7263d", purple="#8e5bd6", cyan="#2fb9dc", grey="#7d8790", ink="#1d2227", brown="#9a6b3f")
ORDER = [K["blue"], K["orange"], K["green"], K["red"], K["purple"], K["cyan"], K["grey"], K["brown"]]
CM = 1 / 2.54
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "axes.edgecolor": K["ink"], "axes.labelcolor": K["ink"], "xtick.color": K["ink"], "ytick.color": K["ink"], "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "lines.linewidth": 1.3, "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "axes.grid": True, "grid.color": "#e3e6e9",
                     "grid.linewidth": 0.5, "axes.axisbelow": True})
COMMA = FuncFormatter(lambda v, _: ("%g" % v).replace(".", "." if f_en.EN else ",").replace("-", "\u2212"))
RES = json.load(open("thesis2/results.json", encoding="utf-8")) if os.path.exists("thesis2/results.json") else {}
GER = {"n-hexane": "n-Hexan", "1-hexene": "1-Hexen", "benzene": "Benzol", "methanol": "Methanol", "ethanol": "Ethanol", "1-propanol": "1-Propanol", "methyl acetate": "Methylacetat",
       "N-methylacetamide": "N-Methylacetamid", "1,2-dimethoxyethane": "1,2-Dimethoxyethan", "toluene": "Toluol", "1,4-dioxane": "1,4-Dioxan", "dimethyl ether": "Dimethylether"}

if f_en.EN:
    GER = {k: k for k in GER}


def X(run):
    p = os.path.join(run, "x.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cols(path):
    r = list(csv.reader(open(path)))
    return {h: [float(x[i]) for x in r[1:]] for i, h in enumerate(r[0])}


def axes(ax, xl, yl, title=None):
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    if title:
        ax.set_title(title)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ax in fig.axes:
        place_ends(ax)
    if f_en.EN:
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                fmt = axis.get_major_formatter()
                if isinstance(fmt, matplotlib.ticker.FixedFormatter):
                    fmt.seq = [f_en.tr(x) for x in fmt.seq]
                elif isinstance(fmt, matplotlib.ticker.FuncFormatter) and not getattr(fmt, "_en", False):
                    # set_ticklabels on fixed ticks stores the labels in a FuncFormatter
                    fmt.func = (lambda f: lambda x, pos=None: f_en.tr(f(x, pos)))(fmt.func)
                    fmt._en = True
        for t in fig.findobj(matplotlib.text.Text):
            a, b = t.get_text(), f_en.tr(t.get_text())
            if a != b:
                t.set_text(b)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("  " + name)


def end_label(ax, x, y, text, c, dy=0.0):
    ax._ends = getattr(ax, "_ends", []) + [(x, y, text, c)]


def place_ends(ax, gap=9.5):
    """Write the collected end labels right of the last point, pushed apart to at least `gap` points."""
    items = sorted(getattr(ax, "_ends", []), key=lambda e: e[1])
    if not items:
        return
    ax.figure.canvas.draw()
    tr = ax.transData
    px = [tr.transform((e[0], e[1]))[1] * 72 / ax.figure.dpi for e in items]
    pos = px[:]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = (sum(pos) - sum(px)) / len(pos)
    pos = [q - shift for q in pos]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for (x, y, text, c), q, q0 in zip(items, pos, px):
        ax.annotate(text, (x, y), xytext=(5, q - q0), textcoords="offset points", color=c, va="center", fontsize=8, annotation_clip=False)


def smooth(v, k=7):
    h = k // 2
    return [sum(v[max(0, i - h):i + h + 1]) / len(v[max(0, i - h):i + h + 1]) for i in range(len(v))]


# ------------------------------------------------------------------------------------------
def anker():
    if "anchors" not in RES:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(16 * CM, 7.6 * CM), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.75))
    pa = [(r["298"]["meas"], r["298"]["model"], GER[r["molecule"]]) for r in RES["anchors"]]
    pc = [(c["meas"], c["model"], GER[c["molecule"]]) for c in RES["checks"]]
    lo, hi = -1.0, 14.0
    a.plot([lo, hi], [lo, hi], color=K["grey"], lw=0.8)
    a.scatter([p[0] for p in pa], [p[1] for p in pa], s=22, color=K["blue"], zorder=3, label="Ankermolekül")
    a.scatter([p[0] for p in pc], [p[1] for p in pc], s=22, color=K["orange"], zorder=3, marker="s", label="Prüfmolekül")
    for x, y, t in pa + pc:
        if t in ("n-Hexan", "1-Hexen", "Benzol", "Toluol"):
            below = y < x
            a.annotate(t, (x, y), xytext=(5, -8 if below else 6), textcoords="offset points", fontsize=7, color=K["ink"])
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_aspect("equal")
    a.legend(loc="upper left")
    axes(a, "ln γ∞ in Wasser, gemessen", "ln γ∞ in Wasser, COSMO-SAC", "a")
    rows = sorted(RES["anchors"], key=lambda r: r["298"]["a1"])
    for i, r in enumerate(rows):
        v = r["298"]
        b.plot([v["a0"], v["a1"]], [i, i], color=K["grey"], lw=1.0, zorder=1)
        b.scatter([v["a0"]], [i], s=20, facecolor="white", edgecolor=K["blue"], zorder=3)
        b.scatter([v["a1"]], [i], s=20, color=K["blue"], zorder=3)
    b.scatter([], [], s=20, facecolor="white", edgecolor=K["blue"], label="Modell allein (AA_C07)")
    b.scatter([], [], s=20, color=K["blue"], label="verankert (AA_C08)")
    b.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.1)
    axes(b, "a(Bead, Wasser) bei 25 °C", "", "b")
    b.set_yticks(range(len(rows)))
    b.set_yticklabels(["Alkyl-Beads" if r["molecule"] == "n-hexane" else {"1-hexene": "cis-2-Buten", "1,2-dimethoxyethane": "Ethylenoxid"}.get(r["molecule"], GER[r["molecule"]]) for r in rows], fontsize=7.5)
    b.grid(axis="y", visible=False)
    b.set_ylim(-0.6, len(rows) + 1.4)
    save(fig, "anker")


def profil():
    p = "runs/f0/dmpc/profiles.csv"
    if not os.path.exists(p):
        return
    d = cols(p)
    z = [v / 10 for v in d["z_A"]]
    fig, ax = plt.subplots(figsize=(11 * CM, 6.6 * CM))
    names = [("water", "Wasser", K["cyan"]), ("tails", "Ketten", K["green"]), ("MeAc", "Ester", K["orange"]), ("DMPN", "Phosphat", K["red"])]
    names.append((next(k for k in d if k.startswith("TriMeN")), "Cholin", K["blue"]))
    for k, lab, c in names:
        ax.plot(z, d[k], color=c, label=lab)
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(0, None)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.16), columnspacing=1.0, handlelength=1.2)
    axes(ax, "Abstand von der Membranmitte in nm", "Beads je $r_\\mathrm{c}^3$")
    save(fig, "dmpc_profil")


def fettsaeure():
    fr = ("000", "025", "050", "075", "100")
    fig, (a, b) = plt.subplots(1, 2, figsize=(16 * CM, 6.6 * CM), gridspec_kw=dict(wspace=0.62))
    got = False
    for i, f in enumerate(fr):
        run = f"runs/f1/ol_sheet_f{f}"
        if not os.path.exists(run + "/summary.json"):
            continue
        o = cols(run + "/observables.csv")
        rc = json.load(open(run + "/meta.json"))["rc_angstrom"] / 10
        a.plot(o["time_us"], [x * rc for x in o["lx"]], color=ORDER[i])
        end_label(a, o["time_us"][-1], o["lx"][-1] * rc, "%d %%" % int(f), ORDER[i])
        got = True
    axes(a, "Zeit in µs", "Kantenlänge der Schicht in nm", "a")
    xs, ys, big = [], [], []
    for f in fr:
        d = X(f"runs/f1/ol_random_f{f}")
        if d:
            xs.append(int(f))
            ys.append(d["mean_size"])
            big.append(d["largest"])
    if xs:
        b.plot(xs, big, color=K["orange"], marker="s", ms=3.5)
        b.plot(xs, ys, color=K["blue"], marker="o", ms=4)
        end_label(b, xs[-1], big[-1], "größtes", K["orange"])
        end_label(b, xs[-1], ys[-1], "Mittel", K["blue"])
        b.set_yscale("log")
        b.set_xticks([0, 25, 50, 75, 100])
        b.set_yticks([10, 30, 100, 300, 1000, 3000])
        b.set_ylim(10, 3000)
        b.minorticks_off()
    axes(b, "Anteil geladener Köpfe in %", "Moleküle je Aggregat", "b")
    if got or xs:
        save(fig, "fettsaeure")
    plt.close(fig)


def elektroporation():
    keys = [("imb_0", "0"), ("imb_25", "25"), ("imb_75", "75"), ("imb_200", "200"), ("imb_400", "400"), ("imb_600", "600"), ("noborn_0", None), ("noborn_200", "200, ohne Born-Term")]
    fig, ax = plt.subplots(figsize=(12 * CM, 7 * CM))
    got = False
    for i, (k, lab) in enumerate(keys):
        d = X(f"runs/f2/{k}")
        if not d or lab is None:
            continue
        s = d["series"]
        ax.plot([x["t_us"] for x in s], [x["q_up"] for x in s], color=ORDER[i], ls="--" if "noborn" in k else "-")
        end_label(ax, s[-1]["t_us"], s[-1]["q_up"], "N = " + lab, ORDER[i])
        got = True
    axes(ax, "Zeit in µs", "Ladungsüberschuss oben in e")
    if got:
        save(fig, "elektroporation")
    plt.close(fig)


def peptid():
    fig, ax = plt.subplots(figsize=(11 * CM, 6.6 * CM))
    got = False
    for k, lab, c, ls in (("pcpg_s1", "DMPC/DMPG 3:1", K["red"], "-"), ("pcpg_s2", None, K["red"], "--"), ("pc_s1", "DMPC", K["blue"], "-"), ("pc_s2", None, K["blue"], "--")):
        d = X(f"runs/f3/pex_{k}")
        if not d:
            continue
        s = d["series"]
        ax.plot([x["t_us"] for x in s], [x["bound"] for x in s], color=c, ls=ls)
        if lab:
            end_label(ax, s[-1]["t_us"], s[-1]["bound"], lab, c)
        got = True
    ax.set_ylim(0, 33)
    axes(ax, "Zeit in µs", "gebundene Peptide (von 32)")
    if got:
        save(fig, "peptid")
    plt.close(fig)


def detergens():
    if not RES.get("x4"):
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(16 * CM, 6.4 * CM), gridspec_kw=dict(wspace=0.55))
    top = 0.0
    for i, (pre, lab) in enumerate((("lmpc", "Lyso-PC"), ("oln", "Oleat"), ("c12eo6", "C12E6"))):
        pts = sorted((float(k.split("_r")[1].replace("05", "0.5")), v) for k, v in RES["x4"].items() if k.startswith(pre + "_r"))
        if not pts:
            continue
        a.plot([p[0] for p in pts], [100 * p[1]["hole_end"] for p in pts], color=ORDER[i], marker="osD"[i], ms=4)
        end_label(a, pts[-1][0], 100 * pts[-1][1]["hole_end"], lab, ORDER[i])
        b.plot([p[0] for p in pts], [p[1]["area_A2"] for p in pts], color=ORDER[i], marker="osD"[i], ms=4)
        end_label(b, pts[-1][0], pts[-1][1]["area_A2"], lab, ORDER[i])
        top = max(top, max(100 * p[1]["hole_end"] for p in pts))
    a.set_ylim(-0.03 * max(top, 5), 1.08 * max(top, 5))
    for ax in (a, b):
        ax.set_xticks([0.5, 1, 2, 4])
    axes(a, "Detergens je Lipid (R)", "Lochanteil der Schicht nach 10 µs in %", "a")
    axes(b, "Detergens je Lipid (R)", "Fläche je Molekül in Å²", "b")
    save(fig, "detergens")


def tropfen():
    soaps = [("none", "nur Wasser"), ("OLN", "Oleat im Wasser"), ("OLA", "Ölsäure im Wasser"), ("OLNin", "Oleat im Öl"), ("OLAin", "Ölsäure im Öl")]
    walls = [("EtOH", "polar (Ethanol)"), ("MeAc", "Ester"), ("Et", "unpolar (Ethan)")]
    fig, (ax, b) = plt.subplots(1, 2, figsize=(17 * CM, 7.6 * CM), gridspec_kw=dict(wspace=0.75, width_ratios=[1.25, 1]))
    got = False
    hand = []
    for i, (s, lab) in enumerate(soaps):
        d = X(f"runs/f5/drop_EtOH_{s}")
        if d:
            off = d["series"][-1]["wall_contact"] < 0.002
            gone = next((j for j, x in enumerate(d["series"]) if x["wall_contact"] < 0.002), len(d["series"])) if off else len(d["series"])
            t = [x["t_us"] for x in d["series"]]
            th = [min(x["theta"], 180.0) for x in d["series"]]
            sm = smooth(th[:gone]) + [180.0] * (len(th) - gone)
            ax.plot(t, sm, color=ORDER[i])
            hand.append(Line2D([], [], color=ORDER[i], marker="osD^v"[i], markersize=4, label=lab + (" (auf polarer Fläche abgelöst)" if off else "")))
            got = True
        for j, (w, _) in enumerate(walls):
            d = X(f"runs/f5/drop_{w}_{s}")
            if d:
                off = d["series"][-1]["wall_contact"] < 0.002
                b.scatter([180.0 if off else d["theta"]], [j + 0.16 * (2 - i)], s=22, color=ORDER[i], marker="osD^v"[i], zorder=3)
    ax.set_ylim(0, 185)
    ax.set_yticks([0, 45, 90, 135, 180])
    axes(ax, "Zeit in µs", "Kontaktwinkel durch das Öl in Grad", "a")
    b.set_xlim(0, 185)
    b.set_xticks([0, 45, 90, 135, 180])
    axes(b, "Kontaktwinkel in Grad", "", "b")
    b.set_yticks(range(len(walls)))
    b.set_yticklabels([w[1] for w in walls], fontsize=7.5)
    b.set_ylim(-0.6, len(walls) - 0.4)
    b.grid(axis="y", visible=False)
    if got:
        fig.legend(handles=hand, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02), columnspacing=1.6, handlelength=1.8)
        fig.subplots_adjust(bottom=0.33)
        save(fig, "tropfen")
    plt.close(fig)


def calcium():
    fig, ax = plt.subplots(figsize=(11 * CM, 6.6 * CM))
    got = False
    for i, (k, lab) in enumerate((("CaW", "Ca²⁺"), ("NaW", "Na⁺"), ("Ca50", "Ca²⁺ + 50 mM CaCl₂"))):
        d = X(f"runs/f6/fus_{k}")
        if not d:
            continue
        s = d["series"]
        ax.plot([x["t_us"] for x in s], [x["gap"] * d["rc_A"] / 10 for x in s], color=ORDER[i])
        end_label(ax, s[-1]["t_us"], s[-1]["gap"] * d["rc_A"] / 10, lab, ORDER[i])
        got = True
    ax.set_ylim(0, None)
    axes(ax, "Zeit in µs", "Abstand der Oberflächen in nm")
    if got:
        save(fig, "calcium")
    plt.close(fig)


def bindung():
    """Charge of a DMPS membrane that is not yet compensated at the distance d from the phosphate plane:
    model against the diffuse layer of Gouy and Chapman, without and with the measured binding constant."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ca_binding as CB
    fig, axs = plt.subplots(1, 2, figsize=(16 * CM, 7.4 * CM), gridspec_kw=dict(wspace=0.35))
    got = False
    for ax, (k, z, kmeas, title, c) in zip(axs, (("NaW", 1, 0.6, "a) Natrium", K["blue"]), ("CaW", 2, 12.0, "b) Calcium", K["red"]))):
        f = f"runs/f6/dmps_{k}/binding.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        th, rest, b0 = CB.stern(d["area_per_lipid_A2"], d["bjerrum_nm"], z, kmeas, d["c_mid_cation_M"])
        xs = [i * 0.01 for i in range(0, 251)]
        r = d["residual"]
        ax.plot(xs, [CB.open_charge(1.0, b0, x) for x in xs], color=K["grey"], ls="--", lw=1.1)
        ax.plot(xs, [CB.open_charge(rest, b0, x) for x in xs], color=K["ink"], ls=":", lw=1.3)
        ax.plot(r["d_nm"], r["per_lipid"], color=c, lw=1.6)
        ax.set_xlim(0, 2.5)
        ax.set_ylim(0, 1)
        axes(ax, "Abstand von der Phosphat-Ebene in nm", "nicht ausgeglichene\nLadung je Lipid" if z == 1 else "", title)
        print("   %s: Stern with K = %g l/mol: %.3f bound per lipid, rest %.3f; Gouy-Chapman length %.3f nm" % (k, kmeas, th, rest, b0))
        got = True
    if got:
        h = [Line2D([], [], color=K["ink"], lw=1.6, label="Modell (Natrium blau, Calcium rot)"),
             Line2D([], [], color=K["grey"], ls="--", lw=1.1, label="diffuse Schicht ohne Bindung (Gouy-Chapman)"),
             Line2D([], [], color=K["ink"], ls=":", lw=1.3, label="mit gemessener Bindungskonstante (Na⁺ 0,6 l/mol, Ca²⁺ 12 l/mol)")]
        fig.legend(handles=h, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.02))
        fig.subplots_adjust(bottom=0.36)
        save(fig, "calcium_bindung")
    plt.close(fig)


def detergens_rand():
    """Counter-test of experiment 4: flatness of the patch with free edges at the end of the run against the detergent content."""
    e = RES.get("x4_edge")
    if not e:
        return
    cats = ["0", "0,5", "1", "2", "4", "nur\nDetergens"]
    pos = {"r05": 1, "r1": 2, "r2": 3, "r4": 4, "only": 5}
    fig, ax = plt.subplots(figsize=(11.5 * CM, 7 * CM))
    for i, (d, lab) in enumerate((("lmpc", "Lyso-PC"), ("c12eo6", "C12E6"), ("oln", "Oleat"))):
        pts = sorted((pos[k.split("_")[-1]], v["flatness"]) for k, v in e.items() if k.startswith("patch_" + d + "_"))
        if "patch_dmpc" in e:
            pts = [(0, e["patch_dmpc"]["flatness"])] + pts
        ax.plot([x for x, _ in pts], [y for _, y in pts], color=ORDER[i], marker="osD"[i], ms=4.5, label=lab)
    for y, t in ((0.93, "Schicht, Vesikel"), (0.4, "Band von 5 nm Breite"), (0.2, "Zylinder von 4 nm Dicke")):
        ax.axhline(y, color=K["grey"], lw=0.7, ls=(0, (2, 3)))
        ax.text(5.45 if y > 0.9 else -0.25, y + 0.015, t, ha="right" if y > 0.9 else "left", va="bottom", fontsize=7, color=K["grey"])
    ax.set_xticks(range(6))
    ax.set_xticklabels(cats)
    ax.set_xlim(-0.3, 5.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Detergens je Lipid (R)")
    ax.set_ylabel("Flächigkeit")
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handlelength=1.6, columnspacing=1.2)
    save(fig, "detergens_rand")
    plt.close(fig)


FIGS = dict(detergens_rand=detergens_rand, calcium_bindung=bindung, anker=anker, dmpc_profil=profil, fettsaeure=fettsaeure, elektroporation=elektroporation, peptid=peptid, detergens=detergens, tropfen=tropfen, calcium=calcium)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
    f_en.report()
