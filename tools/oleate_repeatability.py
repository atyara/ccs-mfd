"""Numerical sensitivity of DMPC/oleate R=4, separate from the seed series.

Run from the project root with python tools/oleate_repeatability.py. Uses the
existing CUDA binary for two 2-step and two 1000-step temporary seed-1 runs.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from run_oleate import SET, command
from vesicle_analysis import open_traj


ARCHIVE = Path("runs/f4/oln_r4")
RECHECK = Path("runs/recheck/oln_r4")
OUT = Path("thesis2/oleate_numerics.json")


def summary(folder):
    return json.loads((folder / "summary.json").read_text(encoding="utf-8"))


def offsets(first, second, steps, every, samples):
    """Compare common IDs, accounting for periodicity and affine box changes."""
    a, b = [open_traj(path / "traj.bin") for path in (first, second)]
    for tr in (a, b):
        np.testing.assert_array_equal(tr["frames"]["step"], np.arange(0, steps + 1, every))
    np.testing.assert_array_equal(b["ids"], np.arange(225592))
    ids = a["ids"]
    np.testing.assert_array_equal(ids, np.unique(ids))
    for key in ("types", "tags", "mols"):
        np.testing.assert_array_equal(a[key], b[key][ids])

    rows = []
    for step in samples:
        x, y = [tr["frames"][step // every] for tr in (a, b)]
        u = x["pos"].astype(float) / x["box"] - y["pos"][ids].astype(float) / y["box"]
        d = np.linalg.norm((u - np.round(u)) * x["box"], axis=1)
        rows.append(dict(step=step, common_beads=len(ids), rms_rc=np.sqrt(np.mean(d**2)), max_rc=d.max()))
    return rows


def barostat(folder):
    """Reconstruct the update applied after each 100-step pressure average."""
    s = summary(folder)
    if s["barostat"] != "Tension, tau = 0.5 (DPD time), beta = 0.02, virial every 10 steps, box update every 100 steps":
        raise ValueError(f"{folder}: unexpected tension barostat")
    obs = np.genfromtxt(folder / "observables.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(obs["step"], np.arange(100, 150001, 100))
    box = np.column_stack([obs[k] for k in ("lx", "ly", "lz")])
    delta_p = obs["p_lat"] - obs["p_zz"]
    strain = np.clip(0.02 * 100 * s["dt"] / (3 * 0.5) * delta_p[:-1], -0.002, 0.002)
    error = np.diff(np.log(box), axis=0) - strain[:, None] * [1, 1, -2]
    windows = []
    for lo, hi in [(5000, 57500), (56000, 58000), (58000, 62000), (62000, 70000)]:
        mask = (obs["step"] > lo) & (obs["step"] <= hi)
        tension = -box[mask, 2] * delta_p[mask]
        windows.append(dict(start_exclusive=lo, end_inclusive=hi, mean_kT_star=obs["kT"][mask].mean(),
                            mean_tension=tension.mean(), sd_tension=tension.std()))
    return dict(run=folder.as_posix(), updates=len(strain),
                capped_updates=int(np.sum(abs(strain) == 0.002)),
                max_abs_log_length_error=np.max(abs(error)),
                max_relative_volume_drift=np.max(abs(box.prod(axis=1) / np.prod(s["box_dpd"]) - 1)),
                windows=windows)


def probe(exe, minimize, steps):
    frames = min(steps, 100)
    with TemporaryDirectory() as work:
        paths = [Path(work) / label for label in ("a", "b")]
        for dest in paths:
            opts = command(1, dest)
            opts[opts.index("--steps") + 1] = str(steps)
            opts[opts.index("--frames") + 1] = str(frames)
            opts.extend(["--minimize", str(minimize)])
            subprocess.run([exe, *opts], stdout=subprocess.DEVNULL, check=True)
            s = summary(dest)
            if "CUDA" not in s["backend"] or s["steps"] != steps:
                raise ValueError(f"{dest}: unexpected backend or step count")
        rows = offsets(*paths, steps, steps // frames, (0, 10, 100, 1000) if minimize else (0,))
        if rows[0]["common_beads"] != 225592:
            raise ValueError("Expected full trajectories in both probes")
        opts[opts.index("--out") + 1] = "<temporary>"
        return dict(backend=s["backend"], arguments=opts, offsets=rows)


def main():
    exe = Path(os.environ.get("MFD", "target/release/mfd.exe" if os.name == "nt" else "target/release/mfd"))
    runs = [ARCHIVE, RECHECK, RECHECK.with_name("oln_r4_s2"), RECHECK.with_name("oln_r4_s3")]
    report = dict(
        scope="Fixed-seed numerical sensitivity only. Temporary probes are excluded from seed statistics.",
        distance="Minimum-image fractional displacement scaled to the first box at each step, in r_c.",
        seed_1_archive_vs_recheck=offsets(ARCHIVE, RECHECK, 150000, 1000, (0, 1000)),
        barostat_checks=[barostat(path) for path in runs],
        probe_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (exe, SET)},
        seed_1_unminimized=probe(exe, 0, 2),
        seed_1_minimized=probe(exe, 100, 1000),
    )
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
