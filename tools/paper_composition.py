"""Create the composition panel and the per-start table from the 32 complete windows."""
import os
from pathlib import Path

import numpy as np

os.environ["MFD_LANG"] = "en"
import f_figs as F
from f_figs import CM, K, plt
from composition_analysis import OFFSETS, OUTPUT, RATIOS, SEEDS, TAIL, folder, load, summarize
import sections3d as S3


def table(rows, rates):
    results = [r for r in sorted(rows, key=lambda x: (x["ratio"], x["seed"]))]
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrrrrrrrrr@{}}",
             r"\toprule",
             r" & & & \multicolumn{8}{c}{seed} & \multicolumn{2}{c}{openings} \\",
             r"\cmidrule(lr){4-11}\cmidrule(l){12-13}",
             r"$R$ & DMPC & oleate & " + " & ".join(map(str, SEEDS)) + r" & $1\%$ & $10\%$ \\",
             r"\midrule"]
    for ratio in RATIOS:
        g = [r for r in results if r["ratio"] == ratio]
        stats = rates[str(ratio)]
        cells = [str(ratio), str(g[0]["dmpc"]), str(g[0]["oleate"])]
        cells += ["--" if r["sustained_1pct"] is None else str(r["sustained_1pct"]//1000) for r in g]
        cells += [str(stats[k]) for k in ("sustained_1pct", "sustained_10pct")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", ""]
    Path("paper/tables/composition.tex").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def plot(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(17.0*CM, 6.2*CM), gridspec_kw={"width_ratios": [1.32, 1]})
    fig.subplots_adjust(left=.07, right=.985, bottom=.30, top=.86, wspace=.34)
    for ratio, colour, marker, style in zip(RATIOS, ("ink", "blue", "orange", "purple"),
                                             ("o", "s", "^", "D"), (":", "--", "-.", "-")):
        group = [r for r in data["runs"] if r["ratio"] == ratio]
        stats = data["rates"][str(ratio)]
        events = sorted(r["sustained_1pct"]//1000 for r in group if r["sustained_1pct"])
        start, counts = np.unique(events, return_counts=True)
        a.step([.8, *start, 150], [0, *np.cumsum(counts), len(events)], where="post",
               color=K[colour], linestyle=style, label=f"R = {ratio}", marker=marker,
               markersize=4, markevery=list(range(1, len(start)+1)) or [2])
        y = 100 * len(events) / len(group)
        lo, hi = np.array(stats["ci95"]) * 100
        b.errorbar(ratio, y, yerr=[[y-lo], [hi-y]], color=K[colour], marker=marker, capsize=4, lw=1.5)
    a.set_xscale("log")
    F.axes(a, "steps (thousands, log scale)", "sheets opened", "a   Time of onset")
    a.set(xlim=(.8, 159), xticks=[1, 2, 5, 10, 20, 50, 150], ylim=(-.45, 8.5), yticks=range(0, 9, 2))
    F.axes(b, "oleates per DMPC", "opened (%)", "b   By 150 000 steps")
    b.set(xlim=(2.5, 6.5), xticks=RATIOS, ylim=(-5, 105), yticks=[0, 25, 50, 75, 100])
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4, borderaxespad=.1, handlelength=2.7)
    F.save(fig, "p_composition")


def examples(arrays, rc):
    """rc: cut-off radius in nm; the crops are stored in nm."""
    half = 4 / rc
    fig, grid = plt.subplots(2, 4, figsize=(17.2*CM, 9.05*CM), dpi=S3.DPI)
    fig.subplots_adjust(left=.045, bottom=.085, right=.995, top=.94, wspace=.03, hspace=.03)
    for y, seed in enumerate((6,7)):
        for j, offset in enumerate(OFFSETS):
            ax = grid[y, j]
            prefix = f"s{seed}_{offset}"
            xz = arrays[prefix+"_xz"]
            d = np.c_[xz[:, 0], arrays[prefix+"_y"], xz[:, 1]] / rc
            S3.show(ax, d, arrays[prefix+"_type"], half)
            if not j:
                ax.set_ylabel(f"seed {seed}", weight="bold", fontsize=9)
            if not y:
                ax.set_title(("1 000 before", "first path", "1 000 after", "4 000 after")[j], pad=4)
    S3.bar(grid[1, 0], half, rc)
    S3.legend(fig)
    F.save(fig, "p_composition_paths")


if __name__ == "__main__":
    data = load(OUTPUT)
    if summarize(data["runs"]) != (data["rates"], data["new_episodes"]):
        raise ValueError("Composition totals do not match the individual records.")
    table(data["runs"], data["rates"])
    plot(data)
    if data["example_crops"]:
        with np.load(data["example_crops"], allow_pickle=False) as arrays:
            examples(arrays, load(folder(5, 6) / "meta.json")["rc_angstrom"] / 10)
