"""Reanalyse archived two-bilayer trajectories without changing the simulation folders.

Run from the repository root with python tools/recheck_osmotic.py. For the paper
scripts set MFD_Q_ANALYSIS=runs/recheck/q after the reanalysis has completed.
"""
import json
from pathlib import Path

import numpy as np

from osmotic_analysis import analyse, open_traj


SOURCE = Path("runs/q")
OUTPUT = Path("runs/recheck/q")
REPORT = Path("thesis2/recheck_osmotic.json")
ATOL = 1e-10
SUMMARY_KEYS = (
    "title", "n_beads", "n_lipids", "box_dpd", "rc_angstrom", "step_ns", "steps", "dt",
    "lambda", "wall_seconds", "steps_per_second", "threads", "types", "born", "backend",
    "final_aggregates", "final_largest_aggregate", "box_final", "barostat",
)


def write_json(path, obj):
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, allow_nan=False)
        fh.write("\n")


def compare_frames(original, regenerated):
    """Compare all columns, including both flux directions and the instantaneous area."""
    with original.open() as a, regenerated.open() as b:
        columns = a.readline().strip().split(",")
        if columns != b.readline().strip().split(","):
            raise ValueError(f"{original}: column mismatch")
        old, new = (np.loadtxt(f, delimiter=",", ndmin=2) for f in (a, b))
    if old.shape != new.shape or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError(f"{original}: inconsistent lengths or non-finite frame data")
    delta = np.abs(old - new)
    return dict(frames=len(new), differing_frames=int(np.any(delta > ATOL, axis=1).sum()),
                max_abs_difference=dict(zip(columns, delta.max(axis=0).tolist())))


def born_shells(source, summary):
    """Older summaries recorded the pair term but reported the shell choice only in the log."""
    if "born_shells" in summary:
        return summary["born_shells"]
    if summary["born"] == "off":
        return "off"
    log = (source.parent / f"log_{source.name}.txt").read_text(encoding="utf-8")
    for label, option in (("only the inner shell", "inner"), ("only the outer shell", "outer"),
                          ("the whole Born energy in shell 1", "inner-all"),
                          ("the whole Born energy in shell 2", "outer-all")):
        if "diagnostic run: " + label in log:
            return option
    return "both"


def recheck(source):
    dest = OUTPUT / source.name
    dest.mkdir(parents=True, exist_ok=True)
    done = dest / "q_done"
    done.unlink(missing_ok=True)
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    old = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    # The archived run_q.sh commands used the default temperature and profile-from.
    meta.setdefault("temperature_k", 310.0)
    tr = open_traj(source / "traj.bin")
    frames, steps = tr["frames"], int(old["steps"])
    expected = np.append(np.arange(0, steps, int(meta["frame_every"])), steps)
    if tr["version"] != 3 or tr["n"] != old["n_beads"] or not np.array_equal(frames["step"], expected):
        raise ValueError(f"{source}: incomplete trajectory or inconsistent frame times")
    if frames.offset + frames.nbytes != (source / "traj.bin").stat().st_size:
        raise ValueError(f"{source}: partial trailing frame")
    if not np.isfinite(frames["box"]).all() or np.any(frames["box"] <= 0):
        raise ValueError(f"{source}: invalid box lengths")

    result = analyse(source.as_posix(), output_dir=dest)
    comparison = compare_frames(source / "osmotic.csv", dest / "osmotic.csv")
    if result["lipids"] * 2 != old["n_lipids"] or result["steps"] != steps or comparison["frames"] != len(frames):
        raise ValueError(f"{source}: inconsistent lipid, step or frame counts")

    # Match src/bin/mfd.rs::run: four leaflets, excluding step zero. The separate
    # osmotic.json area_A2 is the mean over the last third, not the profile window.
    boxes = frames["box"][(frames["step"] > 0) & (frames["step"] >= steps // 2)]
    area = sum(float(x) * float(y) for x, y, _ in boxes)
    apl = 4.0 * area * meta["rc_angstrom"] ** 2 / (len(boxes) * old["n_lipids"])
    summary = {k: old[k] for k in SUMMARY_KEYS}
    summary.update(temperature_k=meta["temperature_k"], born_shells=born_shells(source, old),
                   area_per_lipid_leaflet_A2=apl, area_per_lipid_thesis_A2=apl * 0.5)
    write_json(dest / "meta.json", meta)
    write_json(dest / "summary.json", summary)
    if not comparison["differing_frames"]:
        done.touch()
    return dict(steps=steps, **comparison, profile_frames=len(boxes),
                original_area_per_lipid_leaflet_A2=old["area_per_lipid_leaflet_A2"],
                area_per_lipid_leaflet_A2=apl, last_third_area_per_lipid_leaflet_A2=result["area_A2"])


def main():
    sources = sorted(d for d in SOURCE.glob("q_*") if (d / "q_done").is_file())
    if not sources:
        raise FileNotFoundError(f"{SOURCE}: no completed two-bilayer runs")
    runs = {}
    for n, source in enumerate(sources, 1):
        row = runs[source.name] = recheck(source)
        print(f"{n}/{len(sources)}  {source.name}: {row['frames']} frames, "
              f"{row['differing_frames']} different, area {row['area_per_lipid_leaflet_A2']:.3f} A^2", flush=True)
    totals = {k: sum(row[k] for row in runs.values()) for k in ("steps", "frames", "differing_frames")}
    report = dict(source=SOURCE.as_posix(), output=OUTPUT.as_posix(), run_count=len(runs), **totals,
                  frame_comparison_absolute_tolerance=ATOL,
                  area_definition="4 * mean(Lx * Ly) * rc^2 / total lipids, steps >= 50% excluding step zero",
                  runs=runs)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    write_json(REPORT, report)
    print(f"{REPORT}: {len(runs)} runs, {totals['steps']} steps, {totals['frames']} frames")
    if totals["differing_frames"]:
        raise SystemExit(f"Frame differences found. Inspect {REPORT} before using these results.")


if __name__ == "__main__":
    main()
