"""Re-run the earlier C02/C04/C07 profile controls identified by check_archived_runs.

The X series is a development series. Keep these repeats separate from the C08
experiments, even when two directories have the same name.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from repeat_membranes import OUT, check, load


def cases():
    report = load(Path("thesis2"), "run_audit.json")
    if report["errors"]:
        raise ValueError("unresolved archive errors")
    for path, row in sorted(report["long_trajectories"].items()):
        src = Path(path)
        if src.parent.name not in ("x4", "x6", "x7"):
            continue
        if "profile_frames_below_initial_height" in row or "spurious_choline_distance_A" in row:
            yield src, OUT / src.parent.name / src.name


def arguments(src, dest):
    s = load(src)
    m = load(src, "meta.json")
    log = (src.parent / f"log_{src.name}.txt").read_text(encoding="utf-8")
    ps = re.search(r"\((data/AA_C(?:02|04|07)_v68\.8\.txt)\)", log)[1]
    mix = re.fullmatch(r"([\w=,.]+) bilayer, (\d+) lipids, (\d+) water", s["title"])
    kt = re.search(r"kT\* = ([\d.]+),", log)[1]
    temp = {"1.0000": "298", "1.0403": "310"}[kt]
    steps = s["steps"]
    if not mix or int(mix[2]) != s["n_lipids"] or steps % m["frame_every"] or not m["barostat"].startswith("Tension"):
        raise ValueError(f"{src}: unexpected configuration")
    ions = re.search(r"(\d+) salt units \(([\d.]+) mM\), (\d+) (NaW|CaW) and (\d+) ClW", log)
    water = int(mix[3])
    extra = []
    if ions:
        extra += ["--ions", ions[2], "--cation", ions[4]]
        water += int(ions[3]) + int(ions[5])
    if water != 200000 or bool(ions) != ("ClW" in s["types"]):
        raise ValueError(f"{src}: inconsistent ion or water counts")
    if s["born"] == "local, no pairs":
        extra += ["--born-pairs", "off"]
    born = "local" if "Born term" in log else "off"
    return ["membrane", "--mix", mix[1], "--lipids", mix[2], "--water", str(water), *extra,
            "--set", ps, "--bead-volume", "68.8", "--bonds", "geom", "--elec", "ewald",
            "--born", born, "--barostat", "tension", "--temperature", temp, "--seed", "1",
            "--backend", "gpu", "--steps", str(steps), "--frames", str(steps // m["frame_every"]),
            "--water-stride", "1", "--out", dest.as_posix()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyse", action="store_true", help="only check and summarise the repeats")
    args = parser.parse_args()
    exe = os.environ.get("MFD", "target/release/mfd")
    queue = [(s, d, arguments(s, d)) for s, d in cases()]
    if not queue:
        raise ValueError("no preliminary cases identified")
    runs = {}
    for i, (src, dest, options) in enumerate(queue, 1):
        print(f"{i}/{len(queue)} {dest}", flush=True)
        if not args.analyse and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (dest.parent / f"log_{dest.name}.txt").open("w", encoding="utf-8") as fh:
                subprocess.run([exe, *options], stdout=fh, stderr=subprocess.STDOUT, check=True)
        tr = check(src, dest)
        old, new = load(src), load(dest)
        if new["temperature_k"] != int(options[options.index("--temperature") + 1]):
            raise ValueError(f"{dest}: setup changed")
        if not {"TriMeNP", "TriMeNH2P"}.intersection(new["types"]) and new["head_head_A"] is not None:
            raise ValueError(f"{dest}: unexpected head distance")
        runs[src.as_posix()] = dict(steps=new["steps"], frames=tr["nf"], arguments=options,
                                     head_head_A=new["head_head_A"], water_half_A=new["water_half_A"],
                                     old_water_half_A=old["water_half_A"], new_summary=(dest / "summary.json").as_posix())
    report = dict(steps=sum(row["steps"] for row in runs.values()), runs=runs)
    Path("thesis2/preliminary_repeats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                         encoding="utf-8")


if __name__ == "__main__":
    main()
