"""Recheck four compositions at the same horizon. Run from the repository root.

--inspect reads complete runs only, without writing or extrapolating. The default
requires every replicate and compares R=4 against the earlier analysis.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from bridge_sites import counts
from oleate_analysis import HOLD, LEVEL, OUTPUT as ORIGINAL, TAIL, first, grids, window
from oleate_water import _centres, water_sites
from run_composition import EVERY, HORIZON, RATIOS, SEEDS, SET, folder, load, verify
from vesicle_analysis import circ_mean, open_traj, wrap

OUTPUT = Path("thesis2/oleate_composition.json")
FOLLOW = 16000
HEAD_LIMIT = 9
EXAMPLES = Path("thesis2/oleate_composition_crops.npz")
OFFSETS = (-1000, 0, 1000, 4000)
ENDPOINTS = ("sustained_1pct", "shifted_1pct", "sustained_5pct", "sustained_10pct")


def empty_distance(frame, tail, site):
    """Minimum distance to an empty grid-cell centre in the first nonzero frame."""
    box = frame["box"][:2]
    g = max(1, int(box[0] / 2))
    ix, iy = (frame["pos"][tail, :2] / box * np.float32(g)).astype(int).clip(0, g-1).T
    empty = np.flatnonzero(np.bincount(ix + iy*g, minlength=g*g) == 0)
    xy = (np.c_[empty % g, empty // g] + 0.5) / g
    return float(np.linalg.norm(wrap(xy-site, 1.) * box, axis=1).min())


def precursors(tr, types, tail, h):
    """One detection per episode, stopping before any grid hole.

    Use the original first-detection cylinders, nearest periodic distances,
    and a common 16k follow-up. Episodes within one run are correlated.
    """
    t0 = first(h, 0, 1)
    sites = water_sites(tr, types, t0 if t0 else HORIZON)
    rows = []
    for t, centres in sites.items():
        if t-EVERY in sites or t == t0:
            continue
        frame = tr["frames"][t//EVERY]
        box = frame["box"].astype(float)
        chains = frame["pos"][tail].astype(float)
        z0 = circ_mean(chains[:, 2], box[2])
        for site in centres:
            near = np.sum(wrap(chains[:, :2]-site*box[:2], box[:2])**2, axis=1) < 4.5**2
            mid = z0 + wrap(chains[near, 2]-z0, box[2]).mean()
            d = wrap(frame["pos"] - np.r_[site*box[:2], mid], box)
            initial = counts(types, d)
            heads = initial["dmpc"] + initial["oleate"]
            centre = np.r_[site, (mid / box[2]) % 1]
            following = None
            if t + EVERY <= HORIZON:
                nxt = tr["frames"][t//EVERY+1]
                box2 = nxt["box"].astype(float)
                following = counts(types, wrap(nxt["pos"]-centre*box2, box2))
                following["heads"] = following["dmpc"] + following["oleate"]
                neighbours = sites.get(t+EVERY, np.empty((0,2)))
                separation = np.linalg.norm(wrap(neighbours-site, 1.) * box2[:2], axis=1)
                following["path_within_2rc"] = bool(np.any(separation <= 2))
            local, dist = None, None
            if t + FOLLOW <= HORIZON:
                local = False
                if t0 and t0 <= t + FOLLOW:
                    dist = empty_distance(tr["frames"][t0//EVERY], tail, site)
                    local = bool(first(h[t//EVERY:(t+FOLLOW)//EVERY]) and dist <= 6)
            rows.append(dict(step=t, site=centre.tolist(), heads=heads, **initial, next_frame=following,
                             first_distance_rc=dist, local_16k=local))
    return dict(episodes=rows, first_empty_with_new_path=bool(t0 and t0 in sites and t0-EVERY not in sites),
                frames_with_path=sorted(sites))


def analyse(ratio, seed, original):
    dest = folder(ratio, seed)
    summary = verify(ratio, seed, original["sha256"])
    meta = load(dest / "meta.json")
    tr = open_traj(dest / "traj.bin")
    tr["frames"] = tr["frames"][:HORIZON // EVERY + 1]
    frames = tr["frames"]
    types = np.asarray(meta["types"])[tr["types"]]
    n = int(2666/(1 + ratio) + 0.5)
    m = 2666 - n
    expected = dict(DMPN=n, TriMeNP=n, HAcN=m, NaW=m, H2O=200000-m, ClW=0)
    if any((types == key).sum() != value for key, value in expected.items()):
        raise ValueError(f"{dest}: incorrect composition")
    cfg = load(folder(4, SEEDS[0]) / "summary.json")
    for key in ("dt", "lambda", "barostat", "born_shells", "backend", "temperature_k"):
        if summary[key] != cfg[key]:
            raise ValueError(f"{dest}: different {key}")
    np.testing.assert_array_equal(frames["step"], np.arange(0, HORIZON + 1, EVERY))
    boxes = frames["box"].astype(float)
    np.testing.assert_allclose(boxes.prod(axis=1), boxes[0].prod(), rtol=0.0001)
    area = boxes[:, 0] * boxes[:, 1] * meta["rc_angstrom"]**2 / 1333
    series = np.genfromtxt(dest/"membrane.csv", delimiter=",", names=True)[:HORIZON//EVERY]
    np.testing.assert_array_equal(series["step"], frames["step"][1:])
    np.testing.assert_allclose(series["time_us"], series["step"] * meta["step_ns"] / 1000, atol=5.1e-7)
    obs = np.genfromtxt(dest/"observables.csv", delimiter=",", names=True)
    obs = obs[obs["step"] <= HORIZON]
    np.testing.assert_array_equal(obs["step"], np.arange(100, HORIZON+1, 100))
    tail = np.isin(types, TAIL)
    initial_h, _ = next(grids({"frames": [None, frames[0]]}, tail))
    initial_paths = len(list(_centres(frames[0]["pos"], boxes[0], np.flatnonzero(tail),
                                      np.flatnonzero(types == "H2O"))))
    h, shifted = np.asarray(list(grids(tr, tail))).T
    np.testing.assert_allclose(h, series["hole_fraction"], atol=5.1e-7, rtol=0)
    w = window(h, shifted)
    if ratio == 4:
        reference, = [r for r in original["runs"] if r["seed"] == seed and r["arm"] == "tension"]
        if w != reference["windows"][str(HORIZON)]:
            raise ValueError(f"{dest}: R=4 result changed")
    before_hole = w["first_nonzero"]//EVERY-1 if w["first_nonzero"] else len(h)
    return dict(ratio=ratio, seed=seed, dmpc=n, oleate=m, steps=HORIZON,
                time_us=HORIZON * meta["step_ns"]/1000, initial_area_A2=float(area[0]),
                initial_H=initial_h, initial_water_paths=initial_paths,
                area_1000_A2=float(area[1]), area_5000_A2=float(area[5]),
                last_intact_area_A2=float(area[before_hole]),
                max_intact_area_A2=float(area[:before_hole+1].max()),
                final_area_A2=float(area[-1]), mean_kT=float(obs["kT"].mean()), **w,
                final_aggregates=int(series["n_aggregates"][-1]),
                largest_final_aggregate=int(series["largest_aggregate"][-1]),
                **precursors(tr, types, tail, h), H=h.round(8).tolist())


def summarize(runs):
    rates = {}
    for ratio in RATIOS:
        group = [r for r in runs if r["ratio"] == ratio]
        if sorted(r["seed"] for r in group) != list(SEEDS):
            raise ValueError(f"R={ratio}: missing or duplicate seed")
        totals = {k: sum(r[k] is not None for r in group) for k in ENDPOINTS}
        ci = binomtest(totals["sustained_1pct"], len(group)).proportion_ci(method="exact")
        rates[str(ratio)] = dict(n=len(group), **totals, ci95=[float(ci.low), float(ci.high)],
                                 by_5000=sum((r["sustained_1pct"] or HORIZON) <= 5000 for r in group),
                                 median_final_H=float(np.median([r["last_H"] for r in group])),
                                 single_final=sum(r["largest_final_aggregate"] == 2666 for r in group))
    extra = [r for r in runs if r["ratio"] != 4]
    paths = [e for r in extra for e in r["episodes"]]
    follow = [e for e in paths if e["local_16k"] is not None]
    test = dict(n_episodes=len(paths), complete=len(follow), n_sources=sum(bool(r["episodes"]) for r in extra),
                head_limit=HEAD_LIMIT, follow_steps=FOLLOW,
                coincident=sum(r["first_empty_with_new_path"] for r in extra))
    for k, condition in (("low", False), ("high", True)):
        cases = [e for e in follow if (e["heads"] >= HEAD_LIMIT) == condition]
        test[k] = dict(n=len(cases), local=sum(e["local_16k"] for e in cases))
    for k, condition in (("path_lost", False), ("path_nearby", True)):
        cases = [e for e in follow if e["next_frame"]["path_within_2rc"] == condition]
        test[k] = dict(n=len(cases), local=sum(e["local_16k"] for e in cases))
    return rates, test


def example_views(runs):
    """Illustrative counterexamples selected after analysing the new R=5 runs."""
    data = {}
    for seed, local in ((6, False), (7, True)):
        row, = [r for r in runs if r["ratio"] == 5 and r["seed"] == seed]
        if not row["episodes"]:
            return None
        episode = row["episodes"][0]
        if episode["local_16k"] != local or (episode["heads"] >= HEAD_LIMIT) == local:
            return None
        dest = folder(5, seed)
        tr = open_traj(dest / "traj.bin")
        meta = load(dest / "meta.json")
        types = np.asarray(meta["types"])[tr["types"]]
        for offset in OFFSETS:
            frame = tr["frames"][(episode["step"]+offset)//EVERY]
            box = frame["box"].astype(float)
            d = wrap(frame["pos"] - box*episode["site"], box)
            rc = meta["rc_angstrom"]/10
            take = (abs(d[:,1]) < 1) & (abs(d[:,0])*rc < 4) & (abs(d[:,2])*rc < 4)
            key = f"s{seed}_{offset}"
            data[key+"_xz"] = (d[take][:, (0,2)]*rc).astype(np.float32)
            data[key+"_y"] = (d[take][:, 1]*rc).astype(np.float32)      # depth in the slab, for the shaded picture
            data[key+"_type"] = types[take]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    original = load(ORIGINAL)
    if hashlib.sha256(SET.read_bytes()).hexdigest() != original["sha256"][SET.name]:
        raise ValueError("Particle set has changed")
    runs = []
    for ratio in RATIOS:
        for seed in SEEDS:
            if args.inspect and not (folder(ratio, seed)/"summary.json").exists():
                continue
            row = analyse(ratio, seed, original)
            runs.append(row)
            print(ratio, seed, row["sustained_1pct"], round(row["last_H"], 3),
                  [(e["step"], e["heads"], e["local_16k"]) for e in row["episodes"]], flush=True)
    if args.inspect:
        return
    rates, test = summarize(runs)
    views = example_views(runs)
    if views:
        np.savez_compressed(EXAMPLES, **views)
    else:
        print("New trajectories differ from the illustrated examples. Skipping the plate.")
    data = dict(sha256=original["sha256"], steps=HORIZON, sample_every=EVERY, threshold=LEVEL,
                consecutive_samples=HOLD, rates=rates, new_episodes=test, runs=runs,
                example_crops=EXAMPLES.as_posix() if views else None)
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    with OUTPUT.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        fields = [k for k, value in runs[0].items() if not isinstance(value, list)]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    print(rates, test)


if __name__ == "__main__":
    main()
