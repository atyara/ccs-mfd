"""Long DMPC/oleate R=4 runs. Run from the project root after a CUDA build.

The primary series is fixed in advance: seeds 4 through 11, 500000 steps each.
Retain the 1000-step sampling interval and save every bead. Keep any control
arms separate from this series. --fixed repeats the same eight seeds in the
initial box over the historical 150000-step window. No existing trajectory
is overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path("runs/oleate")
SET = Path("data/AA_C08_v68.8.txt")
SEEDS = tuple(range(4, 12))
STEPS = 500000
HORIZON = 150000
EVERY = 1000


def command(seed, dest, fixed=False):
    steps = HORIZON if fixed else STEPS
    coupling = ["--barostat", "off", "--ptensor-every", "10"] if fixed else ["--barostat", "tension"]
    return ["membrane", "--mix", "DMPC=1,OLN=4", "--lipids", "2666", "--water", "200000",
            "--ions", "0", "--temperature", "310", *coupling, "--born", "local",
            "--set", SET.as_posix(), "--bead-volume", "68.8", "--bonds", "geom", "--elec", "ewald",
            "--seed", str(seed), "--steps", str(steps), "--frames", str(steps // EVERY),
            "--water-stride", "1", "--backend", "gpu", "--out", dest.as_posix()]


def run(fixed=False):
    exe = Path(os.environ.get("MFD", "target/release/mfd.exe" if os.name == "nt" else "target/release/mfd"))
    ROOT.mkdir(parents=True, exist_ok=True)
    steps = HORIZON if fixed else STEPS
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (exe, SET)}
    for seed in SEEDS:
        name = f"fixed_s{seed}" if fixed else f"s{seed}"
        dest = ROOT / name
        opts = command(seed, dest, fixed)
        provenance = dict(arguments=opts, sha256=hashes)
        manifest = ROOT / f"{name}.json"
        if not dest.exists():
            if shutil.disk_usage(ROOT).free < 3_000_000_000:
                raise OSError("insufficient space to save complete trajectory")
            print(f"Starting {dest}", flush=True)
            manifest.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            with (ROOT / f"log_{name}.txt").open("w", encoding="utf-8") as log:
                subprocess.run([exe, *opts], stdout=log, stderr=subprocess.STDOUT, check=True)
        if json.loads(manifest.read_text(encoding="utf-8")) != provenance:
            raise ValueError(f"{dest}: settings or inputs changed")
        summary = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
        meta = json.loads((dest / "meta.json").read_text(encoding="utf-8"))
        n = summary["n_beads"]
        size = 24 + 10 * n + (steps // EVERY + 1) * (20 + 12 * n)
        if (n != 225592 or summary["steps"] != steps or "CUDA" not in summary["backend"]
                or meta["water_stride"] != 1 or meta["frame_every"] != EVERY
                or (dest / "traj.bin").stat().st_size != size):
            raise ValueError(f"{dest}: unexpected setup or incomplete trajectory")
        print(f"Finished {dest} in {summary['wall_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", action="store_true", help="control at constant box dimensions")
    run(parser.parse_args().fixed)
