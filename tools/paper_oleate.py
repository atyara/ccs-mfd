"""Publication table, trajectory plot and cross-sections of a DMPC/oleate opening."""
import os
from pathlib import Path

import numpy as np

os.environ["MFD_LANG"] = "en"
import f_figs as F
from f_figs import CM, K, plt
from oleate_analysis import OUTPUT, TAIL, load
from run_oleate import EVERY, HORIZON, SEEDS, STEPS
from vesicle_analysis import circ_mean, open_traj, wrap
import sections3d as S3


def sections(row):
    """Same fractional xy patch in the four frames, aligned in z on the sheet."""
    folder = Path(row["folder"])
    meta = load(folder / "meta.json")
    tr = open_traj(folder / "traj.bin")
    types = np.array(meta["types"])[tr["types"]]
    rc = meta["rc_angstrom"] / 10
    tail = np.isin(types, TAIL)
    half = 4 / rc
    fig, axes = plt.subplots(1, 4, figsize=(16.6 * CM, 4.9 * CM), dpi=S3.DPI)
    fig.subplots_adjust(left=0.005, right=0.995, wspace=0.03, top=0.915, bottom=0.115)
    origin = np.asarray(row["local"]["site_xy_fraction"])
    index = row["opening_start"] // EVERY
    for ax, i in zip(axes, (index - 3, index - 1, index, index + 5)):
        frame = tr["frames"][i]
        box = frame["box"].astype(float)
        pos = frame["pos"].astype(float)
        center = np.r_[origin * box[:2], circ_mean(pos[tail, 2], box[2])]
        d = wrap(pos - center, box)
        near = np.all(np.abs(d) < half + 1, axis=1)
        S3.show(ax, d[near], types[near], half)
        ax.set_title(f"{i * EVERY:,} steps".replace(",", " "), pad=4)
    S3.bar(axes[0], half, rc)
    S3.legend(fig)
    F.save(fig, "p_oleate_section")


def by_arm(data, arm):
    return {r["seed"]: r for r in data["runs"] if r["arm"] == arm}


def table(data):
    tension, fixed = [by_arm(data, name) for name in ("tension", "fixed")]
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrrrr@{}}",
             r"\toprule",
             r"& \multicolumn{4}{c}{zero target tension} & \multicolumn{3}{c}{fixed box} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-8}",
             r"seed & $B$ & onset & $H_{150}$ & $H_{500}$ & $B$ & onset & $H_{150}$ \\",
             r"\midrule"]
    for seed in SEEDS:
        cells = [str(seed)]
        for row in (tension[seed], fixed[seed]):
            start = row["opening_start"]
            prior = sum(start is None or t < start for t in row["water"]["steps"])
            onset = row["windows"][str(row["steps"])]["sustained_1pct"]
            cells += [str(prior), "--" if onset is None else str(onset // EVERY)]
            for step in sorted({HORIZON, row["steps"]}):
                cells.append(f'{row["windows"][str(step)]["last_H"] * 100:.1f}')
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", ""]
    Path("paper/tables/oleate.tex").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def plot(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(17.4 * CM, 5.85 * CM),
                               gridspec_kw={"wspace": 0.39})
    for arm, color, label in [("tension", K["blue"], "new runs"),
                              ("archive", K["orange"], "original")]:
        h_label = area_label = label
        for r in by_arm(data, arm).values():
            y = np.asarray(r["H"]) * 100
            width = 0.7 if arm == "tension" else 1.25
            a.plot(np.arange(1, len(y) + 1), y, lw=width, color=color, label=h_label)
            h_label = None
            if r["opening_start"] is None:
                continue
            x = np.arange(len(y) + 1) - r["opening_start"] // EVERY
            keep = (x >= -5) & (x <= 15)
            b.plot(x[keep], np.asarray(r["area_A2"])[keep], lw=width, color=color,
                   marker="o", ms=2, label=area_label)
            area_label = None
    a.axvline(HORIZON / EVERY, ls="--", color=K["grey"], lw=0.9)
    a.set(xlim=(0, STEPS / EVERY), ylim=(-1.5, max(52, a.get_ylim()[1] + 8)))
    F.axes(a, "steps / 1 000", "empty cells / %", "a")
    a.legend(loc="upper left", ncol=2, fontsize=7.6, columnspacing=1.1,
             frameon=True, edgecolor="none", framealpha=1.0, borderpad=0.25)
    b.axvline(0, color=K["grey"], lw=0.9, ls="--")
    b.axhline(by_arm(data, "tension")[4]["area_A2"][0], color=K["grey"], lw=1, ls=":",
              label="fixed box")
    b.set(xlim=(-5.4, 15.4), xticks=[-5, 0, 5, 10, 15])
    F.axes(b, "steps from first empty cell / 1 000", "box area per molecule / Å²", "b")
    b.legend(loc="upper left", fontsize=7.6, frameon=True, edgecolor="none", framealpha=1.0)
    F.save(fig, "p_oleate")


if __name__ == "__main__":
    data = load(OUTPUT)
    table(data)
    plot(data)
    sections(by_arm(data, "tension")[4])
