"""Finite-window sensitivity to composition. Run from the repository root.

Complete the three new ratios, interleaved by seed. The eight tension-free
R=4 trajectories are truncated in analysis, never rerun or overwritten.
Use the same CUDA binary and AA_C08 file throughout a comparison.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from run_oleate import EVERY, HORIZON, ROOT, SEEDS, SET, STEPS, command

BASE = ROOT / "composition"
NEW = (3, 5, 6)
RATIOS = (3, 4, 5, 6)


def folder(ratio, seed):
    if ratio == 4:
        return ROOT / f"s{seed}"
    return BASE / f"r{ratio}_s{seed}"


def arguments(ratio, seed):
    args = command(seed, folder(ratio, seed))
    if ratio != 4:
        args[args.index("--steps") + 1] = str(HORIZON)
        args[args.index("--frames") + 1] = str(HORIZON // EVERY)
        args[args.index("--mix") + 1] = f"DMPC=1,OLN={ratio}"
    return args


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(ratio, seed, hashes):
    dest = folder(ratio, seed)
    if load(dest.with_suffix(".json")) != dict(arguments=arguments(ratio, seed), sha256=hashes):
        raise ValueError(f"{dest}: inconsistent protocol")
    s = load(dest / "summary.json")
    meta = load(dest / "meta.json")
    n = s["n_beads"]
    steps = STEPS if ratio == 4 else HORIZON
    size = 24 + 10 * n + (steps // EVERY + 1) * (20 + 12 * n)
    if (s["steps"] != steps or s["n_lipids"] != 2666 or s["born"] != "local" or "CUDA" not in s["backend"]
            or meta["water_stride"] != 1 or meta["temperature_k"] != 310 or meta["frame_every"] != EVERY
            or not meta["barostat"].startswith("Tension,") or (dest / "traj.bin").stat().st_size != size):
        raise ValueError(f"{dest}: invalid or incomplete run")
    return s


def main():
    exe = Path(os.environ.get("MFD", "target/release/mfd.exe" if os.name == "nt" else "target/release/mfd"))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (exe, SET)}
    for seed in SEEDS:
        verify(4, seed, hashes)
    BASE.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for ratio in NEW:
            dest = folder(ratio, seed)
            if not dest.exists():
                if shutil.disk_usage(BASE).free < 3_000_000_000:
                    raise OSError("insufficient free disk space")
                args = arguments(ratio, seed)
                print("Starting", dest, flush=True)
                dest.with_suffix(".json").write_text(json.dumps(dict(arguments=args, sha256=hashes), indent=2)
                                                     + "\n", encoding="utf-8")
                with dest.with_suffix(".log").open("xb") as log:
                    subprocess.run([exe, *args], stdout=log, stderr=subprocess.STDOUT, check=True)
            out = verify(ratio, seed, hashes)
            print(f"Finished {dest} in {out['wall_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
