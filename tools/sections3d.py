"""Sections through a membrane as shaded spheres (tools/render.py) inside matplotlib axes.

Shared by the water-bridge figures of the paper (tools/paper_bridges.py, paper_oleate.py,
paper_composition.py): one slab of beads per panel, seen along y, framed exactly by the window.
"""
import numpy as np
from matplotlib.lines import Line2D

import render as R

TAILS = ("Et", "MeAc", "Pr", "Bu", "CisButene", "Me")
SPECIES = {**{t: 1 for t in TAILS}, "H2O": 29, "NaW": 17, "HAcN": 8, "DMPN": 30, "TriMeNP": 10}
KEY = [(29, "water", "Wasser"), (1, "chains", "Ketten"), (17, "sodium", "Natrium"), (8, "oleate heads", "Oleatköpfe"),
       (30, "DMPC phosphates", "DMPC-Phosphate"), (10, "choline", "Cholin")]
RADII = {29: 0.30}       # water is drawn small, so that the chains and heads behind it stay visible
PX = 760                 # pixels per panel, drawn larger than printed
DPI = 300                # of the figure: the panels are resampled to this in the PDF


def codes(types):
    return np.array([SPECIES.get(t, 0) for t in types], np.uint8)


def show(ax, d, types, half, depth=2.0):
    """d: positions about the window centre in r_c; half: half width of the window in r_c; depth: slab along y in r_c."""
    d = np.asarray(d, float)
    code = codes(types)
    lo, hi = np.array([-half, -depth / 2, -half]), np.array([half, depth / 2, half])
    reach = np.array([0.5, 0.0, 0.5])          # beads centred just outside the window still reach into it
    keep = np.all((d >= lo - reach) & (d < hi + reach), axis=1) & (code > 0)
    im, _ = R.render(d[keep], code[keep], None, px=PX, box=(lo, hi), radii=RADII, margin=0.0, clip=True)
    ax.imshow(np.asarray(im), extent=(-half, half, -half, half), interpolation="lanczos")
    ax.set(xticks=[], yticks=[], xlim=(-half, half), ylim=(-half, half), aspect="equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)


def bar(ax, half, rc_nm, nm=2):
    """Scale bar in the lower left corner of a panel."""
    x0, y0, length = -0.9 * half, -0.86 * half, nm / rc_nm
    ax.plot([x0, x0 + length], [y0, y0], lw=2.2, color="black", solid_capstyle="butt", zorder=5)
    ax.text(x0 + length / 2, y0 + 0.05 * half, "%g nm" % nm, fontsize=7, ha="center", va="bottom", zorder=5,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.92))


def legend(fig, german=False, **kw):
    handles = [Line2D([], [], ls="", marker="o", ms=4.0 if cd == 29 else 5.6, mfc=R.COL[cd], mec="#00000055", mew=0.3) for cd, _, _ in KEY]
    labels = [g if german else e for _, e, g in KEY]
    fig.legend(handles, labels, loc="lower center", ncol=len(KEY), frameon=False, handletextpad=0.1, columnspacing=1.2, borderaxespad=0, **kw)
