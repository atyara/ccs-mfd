"""Re-evaluate DMPC/oleate R=4 from stored frames, independently of water stride.

Run from the root after run_oleate.py and run_oleate.py --fixed. The archival
seed 1, its repeat and the early seeds 2, 3 are references only. The new
seed series has a common 150k window and an extended 500k follow-up.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binomtest

from oleate_rim import rim_stats
from run_oleate import EVERY, HORIZON, ROOT, SEEDS, SET, STEPS, command
from vesicle_analysis import circ_mean, open_traj, wrap

OUTPUT = Path("thesis2/oleate_long.json")
ARCHIVE = Path("runs/f4/oln_r4")
RECHECK = Path("runs/recheck")
TAIL = ("Et", "MeAc", "Pr", "Bu", "CisButene", "Me")
HOLD = 10
LEVEL = 0.01


def cases():
    yield "archive", 1, ARCHIVE
    for seed in range(1, 4):
        yield "recheck", seed, RECHECK / ("oln_r4" if seed == 1 else f"oln_r4_s{seed}")
    for arm in ("tension", "fixed"):
        for seed in SEEDS:
            yield arm, seed, ROOT / (f"s{seed}" if arm == "tension" else f"fixed_s{seed}")


def first(h, level=LEVEL, hold=HOLD):
    """First qualifying step, requiring the entire streak within the window."""
    streak = 0
    for step, value in enumerate(h, 1):
        streak = streak + 1 if value > level else 0
        if streak == hold:
            return (step - hold + 1) * EVERY
    return None


def start_step(h):
    """Trace back through nonzero frames to the start of the indexed opening."""
    sustained = first(h)
    if sustained is None:
        return None
    i = sustained // EVERY - 1
    while i and h[i - 1] > 0:
        i -= 1
    return (i + 1) * EVERY


def window(h, shifted):
    step = first(h)
    return dict(first_nonzero=first(h, 0, 1), first_above_1pct=first(h, LEVEL, 1),
                sustained_1pct=step, sustained_5pct=first(h, 0.05), sustained_10pct=first(h, 0.10),
                shifted_1pct=first(shifted), last_H=float(h[-1]), max_H=float(np.max(h)),
                min_H_since_event=None if step is None else float(np.min(h[step // EVERY - 1:])))


def grids(tr, tail):
    """Recreate engine grid (f32), then displace by half a cell in both axes."""
    indices = np.flatnonzero(tail)
    for frame in tr["frames"][1:]:
        box = frame["box"]
        g = max(1, int(box[0] / 2))
        u = frame["pos"][indices, :2] / box[:2] * np.float32(g)
        if not np.all(np.isfinite(u)):
            raise ValueError(f"nonfinite chain coordinates at step {frame['step']}")
        normal = u.astype(int).clip(0, g - 1)
        shifted = np.floor(u + 0.5).astype(int) % g
        yield [(g * g - np.count_nonzero(np.bincount(ix + iy * g))) / (g * g)
               for ix, iy in (normal.T, shifted.T)]


def void_site(frame, tail):
    """Largest projected tail-free disc on a periodic fine mesh, locally refined."""
    box = frame["box"][:2].astype(float)
    tree = cKDTree(frame["pos"][tail, :2] % box, boxsize=box)
    shape = np.ceil(box / 0.125).astype(int)
    xy = (np.indices(shape).reshape(2, -1).T + 0.5) * box / shape
    best = xy[np.argmax(tree.query(xy)[0])]
    near = (best + (np.indices((31, 31)).reshape(2, -1).T - 15) * 0.01) % box
    r = tree.query(near)[0]
    return near[np.argmax(r)] / box, float(np.max(r))


def prior_patch(tr, types, tail, step, rc):
    """Retrospective head separation and density around the emerging opening.

    In the preceding frame compare the same fractional xy site with 400
    uniformly spaced sites. Assign heads to the nearer side of the global
    tail midplane at that frame, so exchange does not bias the separation.
    """
    frame = tr["frames"][step // EVERY]
    before = tr["frames"][step // EVERY - 1]
    site, radius = void_site(frame, tail)
    _, prior_radius = void_site(before, tail)
    ref = (np.indices((20, 20)).reshape(2, -1).T + 0.5) / 20
    box = before["box"].astype(float)
    xy = np.vstack([site, ref]) * box[:2]
    chains = before["pos"][tail] % box
    heads = np.isin(types, ("HAcN", "DMPN"))
    pos = before["pos"][heads] % box
    z = wrap(pos[:, 2] - circ_mean(chains[:, 2], box[2]), box[2])
    oleate = types[heads] == "HAcN"
    chain_counts = cKDTree(chains[:, :2], boxsize=box[:2]).query_ball_point(xy, 2.5, return_length=True)
    near = cKDTree(pos[:, :2], boxsize=box[:2]).query_ball_point(xy, 2.5)
    width = []
    for group in near:
        up, lo = z[group][z[group] > 0], z[group][z[group] < 0]
        if len(up) and len(lo):
            width.append((np.mean(up) - np.mean(lo)) * rc / 10)
        else:
            width.append(np.nan)
    return dict(site_xy_fraction=site.tolist(), radius_rc=radius, prior_max_radius_rc=prior_radius,
                prior_heads=len(near[0]), prior_oleate=int(oleate[near[0]].sum()),
                prior_separation_nm=float(width[0]) if np.isfinite(width[0]) else None,
                reference_median_nm=float(np.nanmedian(width[1:])),
                prior_chains=int(chain_counts[0]), reference_median_chains=float(np.median(chain_counts[1:])))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hydration(tr, types, stop, onset, patch):
    """Match earlier water paths to the future void and to one another."""
    from oleate_water import water_sites

    sites = water_sites(tr, types, stop)
    adjacent, distances = [], {}
    for step, centres in sites.items():
        if onset and step >= onset:
            continue
        scale = tr["frames"][step // EVERY]["box"][:2]
        if onset:
            d = wrap(centres - patch["site_xy_fraction"], 1.0) * scale
            distances[str(step)] = float(np.min(np.linalg.norm(d, axis=1)))
        if step - EVERY in sites:
            d = wrap(centres[:, None, :] - sites[step - EVERY], 1.0) * scale
            if np.min(np.linalg.norm(d, axis=2)) <= 2:
                adjacent.append(step)
    return dict(last_step=stop, steps=list(sites), adjacent_before_opening=adjacent,
                distance_to_future_site_rc=distances)


def analyse(arm, seed, folder):

    steps = STEPS if arm == "tension" else HORIZON
    fixed = arm == "fixed"
    meta, s = [load(folder / name) for name in ("meta.json", "summary.json")]
    tr = open_traj(folder / "traj.bin")
    types = np.array(meta["types"])[tr["types"]]
    series = np.genfromtxt(folder / "membrane.csv", delimiter=",", names=True)
    time = np.arange(0, steps + 1, EVERY)
    np.testing.assert_array_equal(time, tr["frames"]["step"])
    np.testing.assert_array_equal(time[1:], series["step"])
    np.testing.assert_allclose(time[1:] * meta["step_ns"] / 1000, series["time_us"], atol=5.1e-7)
    stride = 100 if arm == "archive" else 1
    counts = dict(DMPN=533, HAcN=2133, NaW=2133, H2O=1979 if stride == 100 else 197867)
    barostat = "off" if fixed else load(ARCHIVE / "meta.json")["barostat"]
    if (s["n_beads"] != 225592 or s["steps"] != steps or s["born"] != "local"
            or "CUDA" not in s["backend"] or meta["water_stride"] != stride
            or meta["frame_every"] != EVERY or meta["barostat"] != barostat
            or (arm != "archive" and meta["temperature_k"] != 310)
            or any(np.sum(types == key) != num for key, num in counts.items())):
        raise ValueError(f"{folder}: unexpected system")
    reference = load(ARCHIVE / "summary.json")
    for key in ("dt", "lambda", "step_ns", "rc_angstrom", "box_dpd"):
        np.testing.assert_allclose(s[key], reference[key], atol=1e-9)
    hashes = None
    if arm in ("tension", "fixed"):
        manifest = load(folder.with_suffix(".json"))
        hashes = manifest["sha256"]
        if (manifest["arguments"] != command(seed, folder, fixed)
                or hashes[SET.name] != hashlib.sha256(SET.read_bytes()).hexdigest()):
            raise ValueError(f"{folder}: inputs differ from protocol")
    boxes = tr["frames"]["box"].astype(float)
    if fixed:
        np.testing.assert_array_equal(boxes, np.broadcast_to(boxes[0], boxes.shape))
    np.testing.assert_allclose(boxes.prod(axis=1), boxes[0].prod(), rtol=0.0001)
    area = boxes[:, 0] * boxes[:, 1] * meta["rc_angstrom"]**2 / 1333

    tail = np.isin(types, TAIL)
    h, shifted = np.array(list(grids(tr, tail))).T
    np.testing.assert_allclose(h, series["hole_fraction"], atol=5.1e-7, rtol=0)
    onset = start_step(h)
    prior = prior_patch(tr, types, tail, onset, meta["rc_angstrom"]) if onset else None
    stop = min(steps, onset + EVERY) if onset else steps
    water = None if stride > 1 else hydration(tr, types, stop, onset, prior)
    starts = {str(n): window(h[:n // EVERY], shifted[:n // EVERY]) for n in sorted({HORIZON, steps})}
    dmpc = [int(np.sum((types == "DMPN") & (tr["tags"] == tag))) for tag in (1, 2)]
    return dict(arm=arm, seed=seed, folder=folder.as_posix(), steps=steps, hashes=hashes,
                dmpc_per_initial_leaflet=dmpc, windows=starts, opening_start=onset,
                local=prior, water=water, rim=rim_stats(tr, types, onset),
                final_aggregates=int(series["n_aggregates"][-1]),
                largest_final_aggregate=int(series["largest_aggregate"][-1]),
                H=h.round(8).tolist(), area_A2=area.round(5).tolist())


def summary(rows, arm, n):
    group = [row["windows"][str(n)] for row in rows if row["arm"] == arm]
    if len(group) != len(SEEDS):
        raise ValueError(f"incomplete {arm} series")
    keys = ("sustained_1pct", "sustained_5pct", "sustained_10pct", "shifted_1pct")
    counts = {key: sum(w[key] is not None for w in group) for key in keys}
    ci = binomtest(counts["sustained_1pct"], len(group)).proportion_ci(method="exact")
    return dict(n=len(group), **counts, exact_95pct_interval=[float(ci.low), float(ci.high)])


def compare(rows):
    by_arm = {}
    for row in rows:
        arm, seed = row["arm"], row["seed"]
        if arm in ("fixed", "tension"):
            by_arm[arm, seed] = row["windows"][str(HORIZON)]["sustained_1pct"] is not None
    categories = {(True, True): "both", (False, False): "neither",
                  (True, False): "tension_only", (False, True): "fixed_only"}
    pairs = {key: [] for key in categories.values()}
    for seed in SEEDS:
        pairs[categories[by_arm["tension", seed], by_arm["fixed", seed]]].append(seed)
    tension_only = len(pairs["tension_only"])
    discordant = tension_only + len(pairs["fixed_only"])
    pairs["two_sided_sign_p"] = float(binomtest(tension_only, discordant).pvalue) if discordant else None
    return pairs


def environment(rows, rc_angstrom):
    """Compare trajectories, keeping each opening as one observation."""
    events = [r for r in rows if r["arm"] == "tension" and r["opening_start"] is not None]
    offsets, changes, heads = [], [], []
    for r in events:
        step = r["opening_start"]
        i = step // EVERY
        distances = r["water"]["distance_to_future_site_rc"]
        if all(str(step - n * EVERY) in distances for n in (1, 2)):
            offsets.append(max(distances[str(step - n * EVERY)] for n in (1, 2)) * rc_angstrom / 10)
        if i + 10 < len(r["area_A2"]):
            changes.append(r["area_A2"][i + 10] - r["area_A2"][i])
        if r["rim"]["growth"]["frames"] == 9:
            heads.append(r["rim"]["growth"])
    medians = {}
    for group in ("rim", "other"):
        counts = [x[group] for x in heads if x[group]["heads"]]
        medians[group] = {m: float(np.median([x[m] / x["heads"] for x in counts])) if counts else None
                          for m in ("oleate", "lateral")}
    return dict(openings=len(events), bridges_both_prior_frames=len(offsets),
                max_bridge_offset_nm=max(offsets, default=None), area_delta_10000_A2=changes,
                growth_runs=len(heads), growth_median_fractions=medians)


def check_starts(rows):
    """Verify matched particle identities and distinguish the eight arrangements."""
    paths = {(r["arm"], r["seed"]): Path(r["folder"]) / "traj.bin" for r in rows}
    arrangements = set()
    initial = {}
    for seed in SEEDS:
        a, b = [open_traj(paths[arm, seed]) for arm in ("tension", "fixed")]
        for key in ("ids", "types", "tags", "mols"):
            np.testing.assert_array_equal(a[key], b[key])
        arrangements.add(a["types"].tobytes())
        d = a["frames"][0]["pos"].astype(float) - b["frames"][0]["pos"]
        initial[str(seed)] = float(np.sqrt(np.mean(np.sum(wrap(d, a["lbox"]) ** 2, axis=1))))
    if len(arrangements) != len(SEEDS):
        raise ValueError("repeated initial molecular sequence across seeds")
    return initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="inspect finished cases without publishing a partial report")
    args = parser.parse_args()
    rows = []
    for arm, seed, folder in cases():
        if args.inspect and not (folder / "summary.json").exists():
            continue
        row = analyse(arm, seed, folder)
        rows.append(row)
        w = row["windows"][str(row["steps"])]
        print(arm, seed, row["opening_start"], w["sustained_1pct"], w["last_H"],
              None if row["water"] is None else row["water"]["steps"], flush=True)
    if args.inspect:
        return
    hashes = rows[-1]["hashes"]
    for row in rows:
        if row.pop("hashes") not in (None, hashes):
            raise ValueError("binary or particle set varies across new runs")
    aggregate = {f"{arm}_{n}": summary(rows, arm, n)
                 for arm, n in (("tension", HORIZON), ("tension", STEPS), ("fixed", HORIZON))}
    report = dict(sha256=hashes, step_ns=load(ARCHIVE / "meta.json")["step_ns"], frame_every=EVERY,
                  definition="H is the fraction of empty projected hydrophobic cells, one value per frame from step 1000. "
                             "Area (box xy / 1333) includes step 0. Event times require H strictly above the "
                             "threshold for 10 consecutive sampled frames within the window. Opening start traces "
                             "back to the first nonzero frame of that episode. Null event times are censored. "
                             "Water bridges are screened only up to the specified last_step for fully saved water.",
                  threshold=LEVEL, consecutive_samples=HOLD, totals=aggregate,
                  paired_start_rms_rc=check_starts(rows), paired_150000=compare(rows),
                  tension_events=environment(rows, load(ARCHIVE / "meta.json")["rc_angstrom"]), runs=rows)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(aggregate, report["paired_150000"])


if __name__ == "__main__":
    main()
