"""Molecular environment and matched outcomes for the DMPC/oleate shootings."""
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bridge_sites import ROOT, SITES, RC_NM, read, types_for, counts
from oleate_analysis import first
from oleate_water import HYDROPHOBIC
from run_bridges import EVERY, STEPS, REPS, ARMS, BEFORE_ARMS, SET, conditions, options
from vesicle_analysis import open_traj, wrap

OUT = Path("thesis2/bridge_results.json")
COLS = Path("thesis2/bridge_trials.csv")
NEAR = 6.0


def outcome(h, first_empty):
    """Match the original projected opening definition at the original cadence."""
    h = np.asarray(h)
    if not np.all(np.isfinite(h)) or len(h) != STEPS // EVERY:
        raise ValueError("invalid series")
    k = 1000 // EVERY
    event = first(h[k - 1::k])
    if (first_empty is None) != (not np.any(h > 0)):
        raise ValueError("empty-cell time disagrees with projection")
    where = first_empty["distance_rc"] if first_empty else None
    local = bool(event and where <= NEAR)
    return dict(sustained=event, local=local, first_empty=None if not first_empty else first_empty["step"],
                first_distance_rc=where, final_H=float(h[-1]), end_above=bool(h[-1] > .01),
                all_last_10=bool(np.all(h[-10*k::] > 0.01)))


def surroundings(r):
    """Initial and previous state. No later frames used for features."""
    folder = Path(r["folder"])
    t = open_traj(folder / "traj.bin")
    types = types_for(folder, t)
    site = np.array(r["site"])
    heads = np.isin(types, ("DMPN", "HAcN"))
    tails = np.isin(types, HYDROPHOBIC)
    result = {}
    for key, i in [("prior", r["step"] // 1000 - 1), ("initial", r["step"] // 1000)]:
        frame = t["frames"][i]
        box = frame["box"].astype(float)
        d = wrap(frame["pos"] - box * site, box)
        rho2 = d[:, 0]**2 + d[:, 1]**2
        core = (rho2 < 4.) & (abs(d[:, 2]) < 1.9)
        sel = core & heads
        x = counts(types, d)
        if x != r[key]:
            raise ValueError("initial site features changed")
        x["heads"] = int(sel.sum())
        x["heads_by_tag"] = [int(np.sum(sel & (t["tags"] == tag))) for tag in (1, 2)]
        x["oleate_fraction_disk"] = float(np.mean(types[heads & (rho2 < 4.)] == "HAcN"))
        x["heads_inner"] = int(np.sum(sel & (abs(d[:, 2]) < 1.5)))
        x["tails_projected"] = int(np.sum(tails & (rho2 < 1.5**2)))
        # Count contacts for central marker beads with all neighbours, not only
        # those with their centres inside the cylinder.
        for name, what in [("sodium", "NaW"), ("water", "H2O")]:
            neighbours = (types == what) & (rho2 < 9.) & (abs(d[:, 2]) < 3)
            nn = cKDTree(d[neighbours]).query_ball_point(d[sel], 1., return_length=True)
            x[f"{name}_per_head"] = float(nn.mean()) if len(nn) else None
        # Test sensitivity of the exploratory head count to the cylinder.
        x["cylinders"] = {f"{radius:.1f}_{z:.1f}": int(np.sum(heads & (rho2 < radius**2) & (abs(d[:, 2]) < z)))
                          for radius in (1.9, 2., 2.1) for z in (1.8, 1.9, 2.)}
        result[key] = x
    return dict(r, **result)


@lru_cache(maxsize=12)
def source_particles(folder):
    p = Path(folder)
    tr = open_traj(p / "traj.bin")
    return types_for(p, tr), tr["tags"].copy()


def local_contacts(d, ty, tags):
    """Contacts per central water and contributions from both original leaflets.

    All points within 1 r_c of these cylinders lie inside the saved crop,
    a cube of half-width 6 r_c centred on the first path.
    """
    rho2 = d[:, 0]**2 + d[:, 1]**2
    core = (rho2 < 4.) & (abs(d[:, 2]) < 1.9)
    inner = core & (rho2 < 1.5**2) & (ty == "H2O")
    head = np.isin(ty, ("DMPN", "HAcN"))
    both = min(int(np.sum(head & core & (tags == j))) for j in (1, 2))
    result = dict(less_represented_leaflet=both)
    for k, mask in (("chains_per_water", np.isin(ty, HYDROPHOBIC)), ("heads_per_water", head)):
        nn = cKDTree(d[mask]).query_ball_point(d[inner], 1., return_length=True)
        result[k] = float(nn.mean()) if len(nn) else None
    return result


def trial(site, rep, seed, arm, before=False):
    prefix = "before_" if before else ""
    path = ROOT / f"{prefix}{arm}_{site['name']}_{rep}"
    man = read(path / "manifest.json")
    s = read(path / "summary.json")
    metrics = read(path / "metrics.json")
    if (man["arguments"] != options(site, seed, arm, Path("frames")) or man["arm"] != arm
            or man["site"] != site["name"] or man["replica"] != rep or s["branch_seed"] != seed
            or s["branch_step"] != site["step"] or s["steps"] != STEPS
            or s["topology_seed"] != site["seed"] or s["n_beads"] != 225592):
        raise ValueError(f"{path}: wrong parameters")
    seq = np.genfromtxt(path / "membrane.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(seq["step"], np.arange(EVERY, STEPS + 1, EVERY))
    result = outcome(seq["hole_fraction"], metrics["first_empty"])
    if result["final_H"] != metrics["end_H"]:
        raise ValueError("endpoints disagree")
    local = [x for x in metrics["local"] if x["step"] <= 3000]
    np.testing.assert_array_equal([x["step"] for x in local], np.arange(0, 3001, EVERY))
    if before and local[0]["nearest_bridge_rc"] is not None:
        raise ValueError("the earlier control already has a water path")
    if not before and (local[0]["nearest_bridge_rc"] is None or local[0]["nearest_bridge_rc"] > 0.001):
        raise ValueError("missing initial water path")
    if any(site["initial"][k] != local[0][k] for k in ("oleate", "water", "dmpc", "tails", "sodium")):
        raise ValueError("mismatch at step 0")
    for x in local:
        x["heads"] = x["oleate"] + x["dmpc"]
        x["bridge"] = x["nearest_bridge_rc"] is not None and x["nearest_bridge_rc"] <= NEAR
    ty, tags = source_particles(site["folder"])
    with np.load(path / "local.npz") as crop:
        for x in local[:11]:
            t = x["step"]
            ids, d = crop[f"ids_{t}"], crop[f"d_{t}"].astype(float)
            x.update(local_contacts(d, ty[ids], tags[ids]))
    return dict(site=site["name"], before=before, parent_seed=site["seed"], parent_step=site["step"],
                arm=arm, replica=rep, noise=seed, parent_opens=site["parent_opens"],
                **result, largest=int(seq["largest_aggregate"][-1]),
                mean_kT=metrics["mean_kT"], times=local), man["sha256"]


def rate(rows):
    n = len(rows)
    return dict(n=n, local=sum(x["local"] for x in rows),
                local_within_3rc=sum(x["sustained"] is not None and x["first_distance_rc"] <= 3.0 for x in rows),
                sustained=sum(x["sustained"] is not None for x in rows),
                late=sum(x["end_above"] and not x["sustained"] for x in rows),
                end_above=sum(x["end_above"] for x in rows),
                local_continuous_to_1000=sum(x["local"] and all(z["bridge"] for z in x["times"][:11]) for x in rows),
                local_interrupted_and_wet_at_1000=sum(x["local"] and x["times"][0]["bridge"] and x["times"][10]["bridge"]
                                                      and any(not z["bridge"] for z in x["times"][1:10]) for x in rows),
                bridge_at_1000=sum(x["times"][10]["bridge"] for x in rows))


def contrast(rows, arm):
    """Differences paired by starting state and thermostat key.

    For the uncertainty check keep all trials from the same source trajectory
    together. Sign swaps act on whole parent trajectories, not individual frames.
    """
    base = {(x["site"], x["noise"]): x for x in rows if x["arm"] == "free"}
    other = [x for x in rows if x["arm"] == arm]
    paired = [(x, base[x["site"], x["noise"]]) for x in other]
    by_parent = {}
    for a, b in paired:
        key = str(a["parent_seed"])
        by_parent[key] = by_parent.get(key, 0) + int(a["local"]) - int(b["local"])
    diffs = np.array(list(by_parent.values()))
    observed = abs(diffs.sum())
    null = np.array([0])
    for dx in diffs:
        null = np.r_[null + dx, null - dx]
    return dict(arm=arm, difference=float(diffs.sum() / len(paired)), changes=by_parent,
                gained=sum(x["local"] and not b["local"] for x, b in paired),
                lost=sum(not x["local"] and b["local"] for x, b in paired),
                two_sided_cluster_sign_p=float(np.mean(abs(null) >= observed)))


def profile(rows):
    if not rows:
        return {}
    return {key: np.mean([[f[key] for f in row["times"]] for row in rows], axis=0).tolist()
            for key in ("bridge", "heads", "oleate", "dmpc", "water", "tails", "sodium")}


def split_paths(rows):
    """Give each initial configuration with diverging unforced trajectories one vote."""
    split = []
    for name in sorted({r["site"] for r in rows}):
        branches = [r for r in rows if r["site"] == name]
        if len({r["local"] for r in branches}) == 2:
            split.append(branches)
    data = {"n_sites": len(split), "sites": [g[0]["site"] for g in split]}
    keys = ("heads", "oleate", "dmpc", "water", "tails", "sodium", "bridge", "less_represented_leaflet",
            "chains_per_water", "heads_per_water")
    for label, opens in (("opened", True), ("other", False)):
        data[label] = {}
        for key in keys:
            series = []
            for idx in range(11):
                by_site = []
                for g in split:
                    vals = [r["times"][idx][key] for r in g if r["local"] == opens]
                    have = [v for v in vals if v is not None]
                    if have:
                        by_site.append(np.mean(have))
                series.append(float(np.mean(by_site)) if by_site else None)
            data[label][key] = series
    return data


def describe(sites, opens):
    samples = [s for s in sites if not s["already_open"] and s["parent_opens"] == opens]
    def ranges(values):
        return [float(v) for v in np.percentile(values, [0, 50, 100])]
    result = {"n": len(samples)}
    for t in ("prior", "initial"):
        result[t] = {key: ranges([s[t][key] for s in samples if s[t][key] is not None])
                     for key in ("heads", "oleate", "dmpc", "water", "tails", "sodium", "tails_projected",
                                 "sodium_per_head", "water_per_head", "oleate_fraction_disk", "heads_inner")}
    return result

def report(sites, rows):
    groups = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    free = groups["free"]
    event_profile = {k: profile([r for r in free if r["local"] == v]) for k, v in (("opened", True), ("other", False))}
    per_site = []
    for s in sites:
        if s["primary"]:
            per_site.append(dict(site=s["name"], heads=s["initial"]["heads"], water=s["initial"]["water"],
                                 parent_opens=s["parent_opens"],
                                 **{a: rate([r for r in g if r["site"] == s["name"]])["local"] for a, g in groups.items()}))
    return dict(observed={k: describe(sites, v) for k, v in (("opened", True), ("transient", False))},
                totals={a: rate(g) for a, g in groups.items()},
                pairs=[contrast(rows, a) for a in ARMS if a != "free"],
                controls_by_parent={k: rate([x for x in free if x["parent_opens"] == v])
                                    for k, v in (("opened", True), ("transient", False))},
                profiles={a: profile(g) for a, g in groups.items()}, untreated=event_profile,
                split=split_paths(free), per_site=per_site)


def export(rows):
    with COLS.open("w", newline="", encoding="utf-8") as file:
        fields = [k for k in rows[0] if k != "times"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="check completed trials without publishing")
    args = parser.parse_args()
    sites = [surroundings(s) for s in read(SITES)]
    rows = []
    hashes = None
    for site, rep, seed in conditions():
        for arm in ARMS:
            if args.inspect and not (ROOT / f"{arm}_{site['name']}_{rep}" / "manifest.json").exists():
                continue
            row, sha = trial(site, rep, seed, arm)
            if hashes and hashes != sha:
                raise ValueError("nonidentical program or inputs")
            hashes = sha
            rows.append(row)
    for p in (SET, SITES):
        if hashes is None or hashes[p.name] != hashlib.sha256(p.read_bytes()).hexdigest():
            raise ValueError("input mismatch")
    for a in ARMS:
        print(a, rate([r for r in rows if r["arm"] == a]))
    if args.inspect:
        return
    if len(rows) != len(ARMS) * REPS * 21:
        raise ValueError("incomplete series")
    result = report(sites, rows)
    print(result["pairs"], result["controls_by_parent"])
    prior = []
    for site, rep, seed in conditions(before=True):
        for arm in BEFORE_ARMS:
            row, sha = trial(site, rep, seed, arm, before=True)
            if sha != hashes:
                raise ValueError("different pre-bridge executable or inputs")
            prior.append(row)
    result["before"] = {a: rate([r for r in prior if r["arm"] == a]) for a in BEFORE_ARMS}
    print("before", result["before"])
    result.update(steps=STEPS, sampling=EVERY, sha256=hashes,
                  definition="Sustained means the first of ten consecutive 1000-step samples with H > 0.01. "
                             "Local also requires the first nonzero 100-step frame to have an empty cell "
                             "centred within 6 r_c of the starting water path. Detection of water paths "
                             "every 100 steps ends at 3000. Distances use r_c. Observed ranges are min, median, max.",
                  sites=sites)
    export(rows + prior)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
