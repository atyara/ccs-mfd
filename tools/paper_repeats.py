"""Table and figure for the full-water controls after repeat_membranes.py --analyse."""
import json
import os
from pathlib import Path

import numpy as np

os.environ["MFD_LANG"] = "en"
import f_figs as F
from f_figs import CM, K, plt
from repeat_membranes import OUT, Q


def table(data):
    rows = [
        ("dmpc", "DMPC, 1600 lipids"),
        ("t_k4", "DMPC, 2000 lipids"),
        ("dmpe", "DMPE"),
        ("dmps_NaW", "DMPS, Na$^+$"),
        ("dmps_CaW", "DMPS, Ca$^{2+}$"),
        ("dmps_Ca50", r"DMPS, Ca$^{2+}$ + \qty{50}{\milli\molar} CaCl$_2$"),
        ("ol_sheet_f025", r"oleic acid, 25\,\% charged"),
        ("ol_sheet_f050", r"oleic acid, 50\,\% charged"),
        ("ol_sheet_f075", r"oleic acid, 75\,\% charged"),
    ]
    tab = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{area / \AAsq} & \multicolumn{2}{c}{width / \si{\angstrom}} & \multicolumn{2}{c}{opposite leaflet} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
           r"system & original & repeat & original & repeat & original & repeat \\", r"\midrule"]
    for key, label in rows:
        if key == "ol_sheet_f025":
            tab.append(r"\addlinespace")
        cells = [label]
        for field in ("area_per_lipid_leaflet_A2", "hydrophobic_thickness_A", "flipflop_other_leaflet"):
            for selection in ("archived", "repeat"):
                value = data[key][selection][field]
                cells.append("--" if value is None else str(value) if field.startswith("flip") else f"{value:.1f}")
        tab.append(" & ".join(cells) + r" \\")
    tab.extend([r"\bottomrule", r"\end{tabular}", ""])
    Path("paper/tables/repeats.tex").write_text("\n".join(tab), encoding="utf-8", newline="\n")


def plot(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(16.6 * CM, 5.7 * CM),
                               gridspec_kw={"wspace": 0.35})
    for i, key in enumerate(("dmpc", "t_k4")):
        c = data[key]["capacitance_uF_cm2"]
        shifts = np.asarray(c["offsets"])
        # A horizontal histogram of all systematic samples, stacked as points.
        rows = np.round(shifts / 0.009)
        x = np.empty(len(rows))
        for r in np.unique(rows):
            use = rows == r
            x[use] = i + (np.arange(use.sum()) - (use.sum() - 1) / 2) * 0.035
        a.scatter(x, shifts, s=8, color=K["cyan"], alpha=0.8, edgecolors="none",
                  label="weighted samples" if not i else None)
        a.plot([i - 0.28, i + 0.28], [c["full"]] * 2, color=K["blue"], lw=2,
               label="all water" if not i else None)
        a.text(i + 0.32, c["full"], f"{c['full']:.2f}", fontsize=8,
               color=K["blue"], ha="left", va="center")
    a.set_xlim(-0.49, 1.6)
    a.set_ylim(1.23, 1.61)
    F.axes(a, "length of run / steps", "capacitance / µF cm⁻²", "a")
    a.set_xticks([0, 1], ["100 000", "20 000"])
    a.xaxis.grid(False)
    a.legend(loc="upper left", fontsize=7.5)

    for path, label, color in [(OUT / "q" / Q, "original", K["orange"]),
                               (OUT / Q, "repeat", K["blue"])]:
        rows = np.genfromtxt(path / "osmotic.csv", delimiter=",", names=True)
        n = json.loads((path / "summary.json").read_text(encoding="utf-8"))["n_lipids"]
        b.plot(rows["step"] / 1000, 100 * rows["mixed"] / n, color=color, label=label)
    b.axhline(2, lw=0.9, color=K["grey"], ls="--", label="2% threshold")
    b.set(xlim=(0, 500), ylim=(-0.6, 21))
    F.axes(b, "steps / 1 000", "lipids across / %", "b")
    b.legend(loc="upper left", fontsize=7.5)
    F.save(fig, "p_repeats")


if __name__ == "__main__":
    results = json.loads(Path("thesis2/repeats.json").read_text(encoding="utf-8"))["runs"]
    table(results)
    plot(results)
