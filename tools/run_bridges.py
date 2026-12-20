"""Paired velocity/noise shooting from first water detections. Run from repository root.

Build mfd with --release --features cudarc --target-dir target/branch.
python tools/bridge_sites.py
python tools/run_bridges.py
python tools/run_bridges.py --before
The 3 arms use the same parent coordinates, topology and noise key per pair.
Raw frames are temporary. Retain the local particle histories, full-system
time series, final state and branch inputs, including the executable hash.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from bridge_sites import ROOT, SITES, read, types_for, counts
from oleate_water import HYDROPHOBIC, _centres
from run_oleate import SET, command
from vesicle_analysis import open_traj, wrap

EXE = Path(os.environ.get("MFD_BRANCH", "target/branch/release/mfd.exe" if os.name == "nt" else "target/branch/release/mfd"))
EVERY, STEPS = 100, 16000
REPS = 4
ARMS = {"free": None, "repel": ("HAcN", 6), "attract": ("HAcN", -6)}
BEFORE_ARMS = ("free", "attract")


def conditions(before=False):
    sites = [s for s in read(SITES) if s["primary"]]
    if len(sites) != 21:
        raise ValueError("unexpected number of primary configurations")
    for rep in range(1 if before else REPS):
        for i, site in enumerate(sites):
            if before:
                # The same fractional centre, in the preceding path-free frame.
                site = dict(site, initial=site["prior"], step=site["step"] - 1000)
            yield site, rep, (732000 if before else 731000) + 100 * rep + i


def options(site, seed, arm, path):
    args = command(site["seed"], path)
    args[args.index("--steps") + 1] = str(STEPS)
    args[args.index("--frames") + 1] = str(STEPS // EVERY)
    args += ["--branch-traj", site["folder"] + "/traj.bin", "--branch-step", str(site["step"]),
             "--branch-seed", str(seed)]
    if ARMS[arm]:
        bead, amplitude = ARMS[arm]
        args += ["--branch-pulse", ",".join(map(str, [bead, *site["site"], 3, amplitude, 500]))]
    return args


def inspect(tmp, site, args):
    tr = open_traj(tmp / "traj.bin")
    parent = open_traj(Path(site["folder"]) / "traj.bin")
    meta = read(tmp / "meta.json")
    s = read(tmp / "summary.json")
    pulse = args[args.index("--branch-pulse") + 1] if "--branch-pulse" in args else "off"
    if (s["steps"] != STEPS or "CUDA" not in s["backend"] or meta["water_stride"] != 1
            or meta["branch_seed"] != int(args[args.index("--branch-seed") + 1])
            or meta["branch_pulse"] != pulse or meta["topology_seed"] != site["seed"]
            or s["branch_step"] != site["step"] or s["n_beads"] != 225592):
        raise ValueError(f"{tmp}: wrong branch settings")
    for key in ("ids", "tags", "types", "mols"):
        np.testing.assert_array_equal(parent[key], tr[key])
    for key in ("box", "pos"):
        np.testing.assert_array_equal(parent["frames"][site["step"] // 1000][key], tr["frames"][0][key])
    np.testing.assert_array_equal(tr["frames"]["step"], np.arange(0, STEPS + 1, EVERY))
    series = np.genfromtxt(tmp / "membrane.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(series["step"], tr["frames"]["step"][1:])
    obs = np.genfromtxt(tmp / "observables.csv", delimiter=",", names=True)
    if not np.all(np.isfinite(obs["kT"])) or np.max(np.abs(obs["kT"] - 1.043)) > 0.1:
        raise ValueError("temperature outside verification range")
    ty = types_for(tmp, tr)
    hyd = np.flatnonzero(np.isin(ty, HYDROPHOBIC))
    water = np.flatnonzero(ty == "H2O")
    frac = np.array(site["site"])
    crops = {}
    local = []
    first_empty = None
    for i, f in enumerate(tr["frames"]):
        step, pos, box = int(f["step"]), f["pos"], f["box"].astype(float)
        # Reconstruct the global detector. Match an opening to the original site,
        # since an unrelated defect can appear somewhere else in the box.
        g = int(box[0] / 2)
        ix, iy = (pos[hyd, :2] / f["box"][:2] * np.float32(g)).astype(int).clip(0, g - 1).T
        empty = np.flatnonzero(np.bincount(ix + iy * g, minlength=g*g) == 0)
        if i and abs(len(empty)/(g*g) - series["hole_fraction"][i-1]) > 5.1e-7:
            raise ValueError(f"{tmp}: grid mismatch at {step}")
        if len(empty) and not first_empty:
            xy = (np.c_[empty % g, empty // g] + 0.5) / g
            distance = np.linalg.norm(wrap(xy - frac[:2], 1.) * box[:2], axis=1)
            first_empty = dict(step=step, distance_rc=float(distance.min()))
        if step > 3000 and step % 1000:
            continue
        if not np.isfinite(pos).all():
            raise ValueError(f"{tmp}: nonfinite frame")
        delta = wrap(pos - frac * box, box)
        ids = np.flatnonzero((np.abs(delta) < 6).all(axis=1))
        crops[f"ids_{step}"] = ids.astype("<u4")
        crops[f"d_{step}"] = delta[ids].astype("<f4")
        bridge = None
        if step <= 3000:
            xy = list(_centres(pos, box, hyd, water))
            bridge = min((float(np.linalg.norm(wrap(x - frac[:2], 1.) * box[:2])) for x in xy), default=None)
        local.append(dict(step=step, nearest_bridge_rc=bridge, **counts(ty[ids], delta[ids])))
    if any(site["initial"][k] != local[0][k] for k in site["initial"]):
        raise ValueError("mismatch at first detection")
    np.savez(tmp / "local.npz", box=tr["frames"]["box"], **crops)
    return dict(local=local, first_empty=first_empty, mean_kT=float(np.mean(obs["kT"])),
                end_H=float(series["hole_fraction"][-1]))


def archive(work, dest, site, manifest):
    # All memmaps close when inspect returns. The temporary trajectory belongs
    # only to this job. Parent frames are read-only and never deleted.
    tmp = Path(work.name) / "frames"
    metrics = inspect(tmp, site, manifest["arguments"])
    dest.mkdir()
    for name in ("local.npz", "meta.json", "summary.json", "observables.csv", "membrane.csv", "final.bin"):
        shutil.copyfile(tmp / name, dest / name)
    shutil.copyfile(Path(work.name) / "log.txt", dest / "log.txt")
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    work.cleanup()
    print(f"Finished {dest.name} H={metrics['end_H']:.3f}", flush=True)


def run(arms, before=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (EXE, SET, SITES)}
    pending = None
    with ThreadPoolExecutor(max_workers=1) as cpu:
        for arm in arms:
            for site, rep, seed in conditions(before):
                prefix = "before_" if before else ""
                dest = ROOT / f"{prefix}{arm}_{site['name']}_{rep}"
                args = options(site, seed, arm, Path("frames"))
                manifest = dict(arguments=args, sha256=sha, arm=arm, site=site["name"], replica=rep)
                if dest.exists():
                    if read(dest / "manifest.json") != manifest:
                        raise ValueError(f"{dest}: provenance changed or run incomplete")
                    continue
                if shutil.disk_usage(ROOT).free < 2_500_000_000:
                    raise OSError("insufficient free disk space")
                print(f"Starting {dest.name}", flush=True)
                work = TemporaryDirectory(dir=ROOT)
                tmp = Path(work.name) / "frames"
                with (Path(work.name) / "log.txt").open("wb") as out:
                    r = subprocess.run([EXE, *options(site, seed, arm, tmp)], stdout=out, stderr=subprocess.STDOUT)
                if r.returncode:
                    print((Path(work.name) / "log.txt").read_text(encoding="utf-8", errors="replace")[-2000:])
                    r.check_returncode()
                if pending:
                    pending.result()
                pending = cpu.submit(archive, work, dest, site, manifest)
        if pending:
            pending.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--before", action="store_true", help="control from preceding path-free frames")
    args = parser.parse_args()
    possible = BEFORE_ARMS if args.before else tuple(ARMS)
    if not set(args.arms) <= set(possible):
        parser.error(f"unknown arms, expected {possible}")
    run(args.arms or possible, args.before)
