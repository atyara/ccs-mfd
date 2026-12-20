"""Three overview figures of the paper that are drawn from the particle sets and not from runs:

  fragments      how four molecules are divided into beads (paper/sections/02_method.tex)
  set_compare    sigma profiles of four fragments and the repulsions of AA_C08 against those of AA_V01 (05_set.tex)
  partition      water/cyclohexane distribution coefficients, model against measurement (06c_tests.tex)

usage: MFD_LANG=en python tools/paper_overview.py [name ...]      (from the project root)

Reads data/AA_V01.txt, data/AA_C08_v68.8.txt, data/cosmo_pyscf/*.sigma and thesis2/partition.json
(written by tools/paper_partition.py); writes paper/fig/<name>.pdf|png.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_figs as F  # noqa: E402
from f_figs import plt, K, CM  # noqa: E402

OLD, NEW = "data/AA_V01.txt", "data/AA_C08_v68.8.txt"
VARIANT = re.compile(r"(PD\d+|BB|SS)$")      # copies of a fragment for peptide ends, backbone and disulfide bridges
T = "310"


def read_set(path):
    """(charge of each type, {frozenset(pair): a_ij at 310 K})."""
    q, a, part = {}, {}, None
    col = None
    for ln in open(path, encoding="utf-8"):
        s = ln.strip()
        if s.startswith("[/"):
            part = None
        elif s.startswith("["):
            part = s
        elif not s or s.startswith("#"):
            continue
        elif part == "[Particle description]":
            t = s.split()
            q[t[0]] = int(float(t[3]))
        elif part == "[Particle interactions]":
            t = s.split()
            if t[0] == "Pair":
                col = t.index(T)
                continue
            i, j = t[0].split("_")
            a[frozenset((i, j))] = float(t[col])
    return q, a


# ---------------------------------------------------------------- fragments

GREEN, ORANGE, RED, BLUE, PURPLE, GREY = K["green"], K["orange"], K["red"], K["blue"], K["purple"], K["grey"]
KIND = {"Et": GREEN, "Me": GREEN, "Pr": GREEN, "CisButene": GREEN, "Ph": GREEN, "MeAc": ORANGE, "MeOH": ORANGE, "EO": ORANGE, "MeAcNH": GREY,
        "DMPN": RED, "HAcN": RED, "TriMeNP": BLUE, "MeNH2P": BLUE}
SHOWN = {"CisButene": "cis-\nButene", "MeAcNH": "MeAc-\nNH", "TriMeNP": "TriMe-\nNP", "MeNH2P": "Me-\nNH2P"}


def bead(ax, x, y, name, r=0.42):
    ax.add_patch(plt.Circle((x, y), r, fc=KIND[name], ec="white", lw=0.8, zorder=3))
    lab = SHOWN.get(name, name)
    ax.text(x, y, lab, ha="center", va="center", fontsize=5.2 if "\n" in lab or len(lab) > 5 else 6.0, color="white", zorder=4, linespacing=0.9)


def bond(ax, a, b):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=K["ink"], lw=1.1, zorder=1)


def chain(ax, x0, y, names, dx=1.0):
    pts = [(x0 + k * dx, y) for k in range(len(names))]
    for a, b in zip(pts, pts[1:]):
        bond(ax, a, b)
    for p, n in zip(pts, names):
        bead(ax, p[0], p[1], n)
    return pts


def fragments():
    fig, ax = plt.subplots(figsize=(15.5 * CM, 7.6 * CM))
    ax.set_aspect("equal")
    ax.axis("off")
    tx = -0.3
    # DMPC: TriMeNP-DMPN(MeAc-6Et)(MeAc-6Et)
    y = 6.6
    ax.text(tx, y + 1.05, "DMPC, 16 beads", fontsize=7.5, color=K["ink"], weight="bold")
    n, p = (0.6, y - 0.5), (1.6, y - 0.5)
    up = chain(ax, 2.6, y, ["MeAc"] + ["Et"] * 6)
    lo = chain(ax, 2.6, y - 1.0, ["MeAc"] + ["Et"] * 6)
    for a, b in ((n, p), (p, up[0]), (p, lo[0])):
        bond(ax, a, b)
    bead(ax, n[0], n[1], "TriMeNP")
    bead(ax, p[0], p[1], "DMPN")
    # oleate
    y = 3.6
    ax.text(tx, y + 0.65, "oleate, 8 beads", fontsize=7.5, color=K["ink"], weight="bold")
    chain(ax, 0.6, y, ["HAcN", "Et", "Pr", "CisButene", "Et", "Et", "Et", "Me"])
    # C12E6
    y = 1.6
    ax.text(tx, y + 0.65, "C$_{12}$E$_6$, 13 beads", fontsize=7.5, color=K["ink"], weight="bold")
    chain(ax, 0.6, y, ["MeOH"] + ["EO"] * 6 + ["Et"] * 5 + ["Me"])
    # a stretch of peptide: Lys-Phe-Leu
    x0, y = 10.6, 6.1
    ax.text(x0 - 0.6, y + 1.55, "peptide: Lys–Phe–Leu within a chain", fontsize=7.5, color=K["ink"], weight="bold")
    bb = chain(ax, x0, y, ["MeAcNH"] * 3, dx=1.5)
    for a in (bb[0], bb[-1]):       # the chain goes on
        ax.plot([a[0] - 0.9, a[0]] if a is bb[0] else [a[0], a[0] + 0.9], [a[1], a[1]], color=K["ink"], lw=1.1, ls=(0, (2, 2)), zorder=1)
    for k, side in enumerate((["Pr", "MeNH2P"], ["Me", "Ph"], ["Me", "Pr"])):
        pts = [(bb[k][0], y - 1.0 - j) for j in range(len(side))]
        bond(ax, bb[k], pts[0])
        for a, b in zip(pts, pts[1:]):
            bond(ax, a, b)
        for q, nm in zip(pts, side):
            bead(ax, q[0], q[1], nm)
    for k in range(3):
        bead(ax, bb[k][0], bb[k][1], "MeAcNH")
    # key
    key = [(GREEN, "hydrocarbon"), (ORANGE, "ester, ether, hydroxyl"), (RED, "anionic"), (BLUE, "cationic"), (GREY, "peptide backbone")]
    y = 0.1
    for (c, lab), x in zip(key, (0.4, 2.8, 6.6, 8.5, 10.5)):
        ax.add_patch(plt.Circle((x, y), 0.2, fc=c, ec="none"))
        ax.text(x + 0.4, y, lab, va="center", fontsize=6.5, color=K["ink"])
    ax.set_xlim(-0.6, 15.2)
    ax.set_ylim(-0.4, 8.0)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    F.save(fig, "fragments")


# ---------------------------------------------------------------- particle sets

def profile(name):
    """Sigma profile summed over the three surface types: (sigma in e/nm^2, area in A^2)."""
    rows = [ln.split() for ln in open("data/cosmo_pyscf/%s.sigma" % name, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
    d = np.array(rows, float)
    n = len(d) // 3
    return d[:n, 0] * 100.0, d[:n, 1] + d[n:2 * n, 1] + d[2 * n:, 1]


def set_compare():
    q0, a0 = read_set(OLD)
    q1, a1 = read_set(NEW)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15.5 * CM, 6.6 * CM), gridspec_kw=dict(width_ratios=[1.15, 1.0]))
    for name, lab, c in (("H2O", "water", K["blue"]), ("Et", "ethane", K["green"]), ("MeAc", "methyl acetate", K["orange"]), ("EtOH", "ethanol", K["red"])):
        s, p = profile(name)
        ax.plot(s, p, color=c, lw=1.2, label=lab)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(0, None)
    F.axes(ax, "screening charge density $\\sigma$ / e nm$^{-2}$", "surface area $p(\\sigma)$ / Å$^2$")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("a", loc="left", weight="bold")
    alkyl = {"Me", "Et", "Pr", "Bu", "CisButene"}
    xs, ys, kind = [], [], []
    for pair, v1 in a1.items():
        if len(pair) != 2 or pair not in a0:
            continue
        i, j = tuple(pair)
        if q0.get(i, 1) != 0 or q0.get(j, 1) != 0 or VARIANT.search(i) or VARIANT.search(j):
            continue
        xs.append(a0[pair])
        ys.append(v1)
        kind.append(2 if ("H2O" in pair and (pair & alkyl)) else 1 if "H2O" in pair else 0)
    xs, ys, kind = np.array(xs), np.array(ys), np.array(kind)
    lo, hi = 8, 60
    bx.plot([lo, hi], [lo, hi], color=K["grey"], lw=0.7, ls="--")
    bx.scatter(xs[kind == 0], ys[kind == 0], s=5, color=K["grey"], alpha=0.45, lw=0, label="pairs without water (%d)" % (kind == 0).sum())
    bx.scatter(xs[kind == 1], ys[kind == 1], s=13, color=K["blue"], lw=0, label="fragment and water (%d)" % (kind == 1).sum())
    bx.scatter(xs[kind == 2], ys[kind == 2], s=13, color=K["green"], lw=0, label="alkyl bead and water (%d)" % (kind == 2).sum())
    bx.set_xlim(lo, hi)
    bx.set_ylim(lo, hi)
    bx.set_aspect("equal")
    bx.set_xticks(range(10, 60, 10))
    bx.set_yticks(range(10, 60, 10))
    F.axes(bx, "repulsion in AA_V01", "repulsion in AA_C08")
    bx.legend(frameon=False, fontsize=6.0, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    bx.set_title("b", loc="left", weight="bold")
    fig.tight_layout()
    F.save(fig, "set_compare")
    r = float(np.corrcoef(xs, ys)[0, 1])
    print("    below the like-bead value 23.03: AA_V01 %d, AA_C08 %d of %d" % ((xs < 23.03).sum(), (ys < 23.03).sum(), len(xs)))
    print("    uncharged pairs %d, correlation %.2f, AA_V01 %.1f to %.1f, AA_C08 %.1f to %.1f, mean difference %+.2f, rms %.2f"
          % (len(xs), r, xs.min(), xs.max(), ys.min(), ys.max(), float((ys - xs).mean()), float(np.sqrt(((ys - xs) ** 2).mean()))))
    for k, lab in ((1, "water pairs"), (2, "alkyl-water")):
        m = kind >= k if k == 1 else kind == 2
        print("    %s: n %d, AA_V01 %.1f to %.1f, AA_C08 %.1f to %.1f" % (lab, m.sum(), xs[m].min(), xs[m].max(), ys[m].min(), ys[m].max()))


# ---------------------------------------------------------------- distribution coefficients

GROUPS = (("alkanes, thioether, thiol", K["green"]), ("alcohols, phenol, indole", K["red"]), ("amides, acids", K["orange"]), ("imidazole, amine, guanidine", K["blue"]), ("aromatic", K["purple"]))


def group_of(analog):
    a = analog.lower()
    if any(x in a for x in ("methanol", "ethanol", "phenol", "indole")):
        return 1
    if any(x in a for x in ("amide", "acid")):
        return 2
    if any(x in a for x in ("imidazole", "amine", "guanidine")):
        return 3
    if "toluene" in a or "benzene" in a:
        return 4
    return 0


def partition():
    d = json.load(open("thesis2/partition.json", encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(8.6 * CM, 7.6 * CM))
    lo, hi = -6.0, 5.5
    ax.plot([lo, hi], [lo, hi], color=K["grey"], lw=0.7, ls="--")
    seen = set()
    for r in d["rows"]:
        g = group_of(r["analog"])
        ax.scatter(r["logk_2015"], r["logk_model"], s=16, color=GROUPS[g][1], lw=0, zorder=3, label=GROUPS[g][0] if g not in seen else None)
        seen.add(g)
        if r.get("logk_1988") is not None:
            ax.scatter(r["logk_1988"], r["logk_model"], s=14, facecolors="none", edgecolors=GROUPS[g][1], lw=0.7, zorder=2)
    ax.scatter([], [], s=14, facecolors="none", edgecolors=K["ink"], lw=0.7, label="against the 1988 series")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xticks(range(-6, 6, 2))
    ax.set_yticks(range(-6, 6, 2))
    F.axes(ax, "log $K$ measured", "log $K$ model")
    ax.legend(frameon=False, fontsize=6.0, loc="upper left", handletextpad=0.2)
    fig.tight_layout()
    F.save(fig, "partition")
    print("    groups: " + "; ".join("%s: %s" % (GROUPS[g][0], ", ".join(r["analog"] for r in d["rows"] if group_of(r["analog"]) == g)) for g in range(len(GROUPS))))


FIGS = dict(fragments=fragments, set_compare=set_compare, partition=partition)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
