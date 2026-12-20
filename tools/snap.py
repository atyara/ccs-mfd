"""Snapshot of a run as a PNG: the beads of one trajectory frame, seen along one axis.

usage: python tools/snap.py <run dir> <out.png> [--frame -1] [--view xz|yz|xy] [--slab lo hi]
                            [--water] [--centre largest|none] [--title text]

Colours by fragment class: hydrophobic chain beads sand, oil (tag 7) brown, uncharged polar
beads orange, anionic beads red, cationic beads blue, hydrated cations green, hydrated anions
violet, peptides (tag 8) by the same classes with a dark edge, water (only with --water) pale blue.
--slab: only beads whose coordinate along the viewing axis lies in [lo, hi] r_c (after centring).
--centre largest (default): the box is shifted so that the centre of mass of the non-solvent
beads sits in the middle (circular mean), so aggregates are not cut by the periodic boundary.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

HYDROPHOBIC = ("Et", "MeAc", "Pr", "Bu", "CisButene", "Me", "Ph")
CATIONS = ("NaW", "CaW")
ANIONS = ("ClW",)


def charge_of(name):
    """+1 / -1 / 0 from the fragment name (set convention: ...P cation, ...N anion)."""
    base = name
    for suf in ("BB", "SS"):
        if base.endswith(suf):
            base = base[:-2]
    k = base.rfind("PD")
    if k > 0 and base[k + 2:].isdigit():
        base = base[:k]
    if base in ("TriMeNH2P", "TriMeNP", "MeNH2P", "GuanidineP", "ImidazoleP", "AzolidP"):
        return 1
    if base in ("HAcN", "DMPN", "PhOHN", "MeSHN"):
        return -1
    return 0


def classes(types, tags, names):
    """Class index per bead: 0 water, 1 chain, 2 oil, 3 polar, 4 anionic, 5 cationic, 6 cation, 7 anion."""
    cls_of_type = []
    for n in names:
        if n == "H2O":
            c = 0
        elif n in CATIONS:
            c = 6
        elif n in ANIONS:
            c = 7
        elif charge_of(n) > 0:
            c = 5
        elif charge_of(n) < 0:
            c = 4
        elif n in HYDROPHOBIC:
            c = 1
        else:
            c = 3
        cls_of_type.append(c)
    cls = np.asarray(cls_of_type)[types]
    cls[(tags == 7) & (cls == 1)] = 2
    return cls


COLOURS = ["#b9d6ee", "#d8c48a", "#8a5a2b", "#f0922e", "#d62f2f", "#2f55d6", "#27a35a", "#8e44ad"]
SIZES = [3, 9, 9, 11, 13, 13, 12, 12]


def circ_shift(p, lbox, sel):
    """Shift so that the circular mean of p[sel] is at the box centre."""
    out = p.copy()
    for k in range(3):
        a = p[sel, k] / lbox[k] * 2 * np.pi
        m = np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi) * lbox[k]
        out[:, k] = (p[:, k] - m + 0.5 * lbox[k]) % lbox[k]
    return out


def load(run, frame):
    tr = open_traj(os.path.join(run, "traj.bin"))
    mp = os.path.join(run, "meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    else:
        # a run that is still going has no meta.json yet: the type names from its log
        run = run.rstrip("/\\")
        log = os.path.join(os.path.dirname(run), "log_" + os.path.basename(run) + ".txt")
        line = next(l for l in open(log, encoding="utf-8", errors="replace") if l.strip().startswith("permittivities:"))
        meta = {"types": [x.split()[0] for x in line.split(":", 1)[1].split(",")]}
    f = frame if frame >= 0 else tr["nf"] + frame
    fr = tr["frames"][f]
    lbox = frame_box(tr, f)
    return np.asarray(fr["pos"], dtype=np.float64) % lbox, tr["types"], tr["tags"], tr["mols"], lbox, meta, int(fr["step"])


def draw(ax, p, cls, tags, lbox, view, slab, water, walls_z=False):
    axes = {"xz": (0, 2, 1), "yz": (1, 2, 0), "xy": (0, 1, 2)}[view]
    h, v, d = axes
    keep = np.ones(len(p), bool) if water else cls != 0
    if slab is not None:
        keep &= (p[:, d] >= slab[0]) & (p[:, d] <= slab[1])
    order = np.argsort(p[keep, d])
    q, c, t = p[keep][order], cls[keep][order], tags[keep][order]
    depth = (q[:, d] - q[:, d].min()) / max(np.ptp(q[:, d]), 1e-9)
    cols = np.array([[int(x[i:i + 2], 16) / 255 for i in (1, 3, 5)] for x in COLOURS])[c]
    cols = cols * (0.55 + 0.45 * depth[:, None])
    ax.scatter(q[:, h], q[:, v], s=np.asarray(SIZES)[c], c=cols, linewidths=np.where(t == 8, 0.5, 0.0), edgecolors="#222222")
    ax.set_xlim(0, lbox[h])
    ax.set_ylim(0, lbox[v])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    args = sys.argv[1:]

    def opt(name, default, n=1):
        if name in args:
            k = args.index(name)
            v = args[k + 1:k + 1 + n]
            del args[k:k + 1 + n]
            return v[0] if n == 1 else v
        return default
    frame = int(opt("--frame", -1))
    view = opt("--view", "xz")
    slab = opt("--slab", None, 2)
    centre = opt("--centre", "largest")
    title = opt("--title", None)
    water = "--water" in args
    if water:
        args.remove("--water")
    run, out = args[:2]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p, types, tags, mols, lbox, meta, step = load(run, frame)
    cls = classes(types, tags, meta["types"])
    if centre == "largest":
        p = circ_shift(p, lbox, (cls != 0) & (cls < 6))
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    draw(ax, p, cls, tags, lbox, view, None if slab is None else (float(slab[0]), float(slab[1])), water)
    ax.set_title(title or "%s, step %d" % (os.path.basename(run.rstrip("/")), step), fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
