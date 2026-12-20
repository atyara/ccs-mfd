"""Figures for the molecular analysis of water-bridge branches."""
import os
from pathlib import Path

import numpy as np

os.environ["MFD_LANG"] = "en"
import f_figs as F
from f_figs import CM, K, plt
from bridge_analysis import OUT, source_particles
from bridge_sites import ROOT, SITES, RC_NM, read
from oleate_water import HYDROPHOBIC
import sections3d as S3


def sections(german=False):
    """Two outcomes of the first episode, with identical labels and slab geometry."""
    site = next(s for s in read(SITES) if s["name"] == "r1_3")
    types, _ = source_particles(site["folder"])
    steps = (0, 500, 1000, 2500)
    half = 3.5 / RC_NM
    fig, grid = plt.subplots(2, 4, figsize=(16.6*CM, 8.75*CM), dpi=S3.DPI)
    fig.subplots_adjust(left=0.045, bottom=0.085, top=0.94, right=0.995, wspace=0.03, hspace=0.03)
    for row, rep in enumerate([1, 0]):
        path = ROOT / f"free_r1_3_{rep}"
        with np.load(path / "local.npz") as crop:
            for j, (ax, step) in enumerate(zip(grid[row], steps)):
                S3.show(ax, crop[f"d_{step}"], types[crop[f"ids_{step}"]], half)
                if row == 0:
                    initial, unit = ("gleicher Start", "Schritte") if german else ("same start", "steps")
                    ax.set_title(initial if not step else f"{step:,} {unit}".replace(",", " "), pad=4)
                if j == 0:
                    outcome = ("schließt sich", "öffnet sich") if german else ("reseals", "opens")
                    ax.set_ylabel(outcome[row], fontsize=9, weight="bold", labelpad=5)
    S3.bar(grid[1, 0], half, RC_NM)
    S3.legend(fig, german)
    if german:
        Path("viz_f").mkdir(exist_ok=True)
        fig.savefig("viz_f/bridges.png", dpi=250, facecolor="white")
        plt.close(fig)
    else:
        F.save(fig, "p_branches")


def branch_snapshots():
    """3D comparison in the viewer. Retain the same fractional centre in both runs."""
    from export_rest import dump, snap3
    site = next(s for s in read(SITES) if s["name"] == "r1_3")
    types, _ = source_particles(site["folder"])
    species = {**{t: 1 for t in HYDROPHOBIC}, "DMPN": 8, "HAcN": 9, "TriMeNP": 10,
               "NaW": 16, "ClW": 17, "H2O": 29}
    code = np.array([species[t] for t in types], np.uint8)
    starts = []
    for replica, name in ((1, "reseal"), (0, "open")):
        folder = ROOT / f"free_r1_3_{replica}"
        meta = read(folder / "meta.json")
        series = np.genfromtxt(folder/"membrane.csv", delimiter=",", names=True)
        if (series["hole_fraction"][-1] > .01) != (name == "open") or meta["branch_pulse"] != "off":
            raise ValueError(f"{folder}: expected the illustrated unforced split")
        frames = []
        with np.load(folder / "local.npz") as crop:
            for step in range(0, 3001, 100):
                points = crop[f"d_{step}"].astype(float)
                colours = code[crop[f"ids_{step}"]]
                frames.append(snap3(points, colours, [-6.]*3, [12.]*3,
                                    t_us=step*meta["step_ns"] / 1000, step=step, rc=meta["rc_angstrom"]))
        starts.append(frames[0])
        dump({"snaps": frames}, f"viz_f/data/x4/bridge_{name}.json")
    if starts[0] != starts[1]:
        raise ValueError("the illustrated branches no longer start at identical coordinates")


def paths(split):
    fig, axes = plt.subplots(1, 3, figsize=(18.0*CM, 4.3*CM), gridspec_kw={"wspace": 0.45})
    for ax, key, title in zip(axes, ("heads", "water", "tails"),
                              ("a   Polar heads", "b   Water", "c   Chains")):
        for label, colour, marker, name in (("opened", K["blue"], "o", "opens"),
                                             ("other", K["orange"], "s", "reseals")):
            ax.plot(np.arange(11) * 100, split[label][key], color=colour, marker=marker,
                    markersize=3, label=name)
        F.axes(ax, "steps after restart", "beads", title)
        ax.set(xticks=[0, 500, 1000], xlim=(-32, 1032), ylim=(0, ax.get_ylim()[1]*1.03))
    axes[2].legend(loc="lower left", ncol=2, fontsize=7, borderpad=0, columnspacing=.7,
                   handletextpad=.4, handlelength=1.6)
    F.save(fig, "p_split")


ARMS = (("repel", "repel", K["orange"], "s"), ("free", "no field", K["ink"], "o"),
        ("attract", "attract", K["blue"], "^"))


def pulses(data):
    fig, axes = plt.subplots(1, 3, figsize=(18.0*CM, 5.3*CM), gridspec_kw={"wspace": 0.43})
    for ax, key, title in zip(axes, ("oleate", "water", "tails"),
                              ("a   Carboxylates", "b   Water", "c   Chains")):
        ax.axvspan(0, 500, color="#e8edf2", lw=0, zorder=-5)
        for arm, name, colour, marker in ARMS:
            ax.plot(np.arange(16) * 100, data["profiles"][arm][key][:16], label=name, color=colour,
                    marker=marker, markersize=3, markevery=2, lw=1.3, markeredgewidth=0.25)
        F.axes(ax, "steps after restart", "mean bead count", title)
        ax.set(xticks=[0, 500, 1000, 1500], xlim=(-32, 1532), ylim=(0, ax.get_ylim()[1]*1.05))
    fig.subplots_adjust(bottom=.35)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, borderaxespad=0)
    F.save(fig, "p_headpulse")


def table(data):
    header = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}",
              r"\toprule",
              r"start & field & branches & path at 1000 & local openings & fraction / \% \\",
              r"\midrule"]
    for section, label in (("totals", "episode onset"), ("before", "1000 steps earlier")):
        entries = data[section]
        for arm, name, _, _ in ARMS:
            if arm not in entries:
                continue
            row = entries[arm]
            fraction = row["local"] / row["n"]
            cells = [label, name, str(row["n"]), str(row["bridge_at_1000"]), str(row["local"]), f"{fraction*100:.1f}"]
            header.append(" & ".join(cells) + r" \\")
            label = ""
        if section == "totals":
            header.append(r"\addlinespace")
    header.extend([r"\bottomrule", r"\end{tabular*}", ""])
    Path("paper/tables/headpulse.tex").write_text("\n".join(header), encoding="utf-8", newline="\n")


def local_energy(results, data):
    """Keep the repeated trajectories visibly grouped by the starting site."""
    fig, axes = plt.subplots(1, 3, figsize=(18.0*CM, 5.1*CM), gridspec_kw={"wspace": 0.53})
    ax = axes[0]
    grouped = {}
    for r in results["per_site"]:
        coord = r["heads"], r["free"]
        grouped[coord] = grouped.get(coord, 0) + 1
    for (x, y), count in grouped.items():
        ax.scatter(x, y, s=72, facecolor=K["ink"], linewidth=0)
        ax.text(x, y, str(count), color="white", ha="center", va="center", fontsize=6.4)
    F.axes(ax, "initial polar heads", "openings in four trials", "a   All 21 starts")
    ax.set(xticks=[5, 8, 10, 12, 14], yticks=range(5), ylim=(-0.46, 4.46), xlim=(4.3, 14.7))
    for ax, key, title, ylabel in zip(axes[1:], ("born_self_per_head_kT", "water_chain_per_water_kT"),
                                      ("b   Born self term", "c   Water–chain repulsion"),
                                      (r"$k_\mathrm{B}T$ per head", r"$k_\mathrm{B}T$ per water bead")):
        for label, colour, marker, name in (("opened", K["blue"], "o", "opens"),
                                             ("other", K["orange"], "s", "reseals")):
            ax.plot(data["steps"], [data["means"][label][str(s)][key] for s in data["steps"]],
                    color=colour, marker=marker, markersize=4, label=name)
        F.axes(ax, "steps after restart", ylabel, title)
        ax.set(xticks=[0, 100, 200, 300, 400], xlim=(-12, 412))
    axes[1].set(ylim=(.58, .92))
    axes[2].set(ylim=(.9, 2.7))
    fig.subplots_adjust(bottom=.35)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=2, borderaxespad=0)
    F.save(fig, "p_energy")
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}",
             r"\toprule",
             r"quantity & at restart & opens & reseals \\",
             r"\midrule"]
    for label, key, digits in (("polar heads", "heads", 1), ("water beads","water",1),
                               ("Born self term per head", "born_self_per_head_kT", 2),
                               ("Born self term, sum", "born_self_sum_kT", 2),
                               ("chain repulsion per water bead", "water_chain_per_water_kT", 2),
                               ("water--chain repulsion, sum", "water_chain_sum_kT", 2)):
        values = [data["means"][arm][s][key] for arm,s in
                  (("opened", "0"), ("opened", "200"), ("other", "200"))]
        lines.append(" & ".join([label] + [f"{v:.{digits}f}" for v in values]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", ""])
    Path("paper/tables/bridge_energy.tex").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    results = read(OUT)
    sections()
    sections(german=True)
    branch_snapshots()
    paths(results["split"])
    pulses(results)
    table(results)
    local_energy(results, read(Path("thesis2/bridge_energy.json")))
