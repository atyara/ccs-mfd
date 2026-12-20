"""Independent checks for the publication package. Only Python's standard library.

Run from the root of the study or the unpacked distribution. No simulation,
coordinate file, plotting package or GPU is needed. The input consists of
saved per-frame measurements, local metrics, run manifests and reports.
"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median

DATA = Path("thesis2")
RUNS = Path("runs/oleate")


def check(ok, label):
    if not ok:
        raise ValueError(f"Evidence mismatch: {label}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def onset(h, level=0.01):
    """First of ten consecutive qualifying samples, starting at step 1000."""
    return next((1000*(j+1) for j in range(len(h)-9) if min(h[j:j+10]) > level), None)


def measure(folder, n, interval):
    samples = table(folder / "membrane.csv")
    check([float(r["step"]) for r in samples] == list(range(interval, n+1, interval)), folder)
    h = [float(r["hole_fraction"]) for r in samples]
    check(all(0 <= v <= 1 for v in h), folder)
    return h


def control_inputs(sha):
    for name in ("AA_C08_v68.8.txt", "bridge_sites.json"):
        if name in sha:
            path = (DATA if name.endswith(".json") else Path("data")) / name
            check(digest(path) == sha[name], path)


def verify_long(data):
    control_inputs(data["sha256"])
    counts = {}
    check(len(data["runs"]) == 20, "parent count")
    for row in data["runs"]:
        dest = Path(row["folder"])
        h = measure(dest, row["steps"], 1000)
        check(len(h) == len(row["H"]) and max(abs(a-b) for a,b in zip(h, row["H"])) < 5.2e-7, dest)
        if row["arm"] in ("tension", "fixed"):
            check(read(dest.with_suffix(".json"))["sha256"] == data["sha256"], dest)
        for t, w in row["windows"].items():
            k = f'{row["arm"]}_{t}'
            x = h[:int(t)//1000]
            check(onset(x) == w["sustained_1pct"], k)
            counts[k] = counts.get(k, 0) + (onset(x) is not None)
    for k, v in data["totals"].items():
        check(counts[k] == v["sustained_1pct"], k)
    check([counts[k] for k in ("tension_150000", "tension_500000", "fixed_150000")] == [2,6,3],
          "eight seeds at R=4")
    print("R=4: 20 trajectories checked. Openings at 150k / 500k / fixed 150k: 2 / 6 / 3.")


def verify_trials(report):
    control_inputs(report["sha256"])
    rows = table(DATA / "bridge_trials.csv")
    check(len(rows) == 294, "branch count")
    groups, counts = {}, {}
    for r in rows:
        arm, rep, before = r["arm"], int(r["replica"]), r["before"] == "True"
        path = RUNS/"branches"/(("before_" if before else "")+f'{arm}_{r["site"]}_{rep}')
        inputs = read(path / "manifest.json")
        check(inputs["sha256"] == report["sha256"], path)
        h = measure(path, 16000, 100)
        t = onset(h[9::10])
        metrics = read(path / "metrics.json")
        first = metrics["first_empty"]
        check((first["step"] if first else None) == next((i*100 for i,x in enumerate(h, 1) if x), None), path)
        opens = bool(t and first and first["distance_rc"] <= 6)
        check((str(t) if t else "") == r["sustained"] and str(opens) == r["local"], path)
        trials = groups.setdefault((before, r["site"], rep), {})
        check(arm not in trials, path)
        trials[arm] = (opens, r["parent_seed"], r["noise"])
        section = "before" if before else "totals"
        a = counts.setdefault((section, arm), dict(n=0, sustained=0, local=0, bridge_at_1000=0, late=0))
        a["n"] += 1
        a["sustained"] += bool(t)
        a["local"] += opens
        a["late"] += bool(h[-1] > .01 and not t)
        distance, = [x["nearest_bridge_rc"] for x in metrics["local"] if x["step"] == 1000]
        a["bridge_at_1000"] += distance is not None and distance <= 6
    for (section, arm), entries in counts.items():
        check(all(report[section][arm][k] == v for k,v in entries.items()), (section, arm))
    for (before, site, rep), results in groups.items():
        check(set(results) == ({"free","attract"} if before else {"free","repel","attract"}), site)
        check(len({r[1:] for r in results.values()}) == 1, (site, rep))
    for result in report["pairs"]:
        changes = {}
        for (before, site, rep), arms in groups.items():
            if before:
                continue
            free, seed, _ = arms["free"]
            changes[seed] = changes.get(seed, 0) + arms[result["arm"]][0] - free
        check(changes == result["changes"] and len(changes) == 11, "paired effects")
        diff = abs(sum(changes.values()))
        extreme = sum(abs(sum(i*x for i,x in zip(signs, changes.values()))) >= diff
                      for signs in itertools.product((-1,1), repeat=len(changes)))
        check(extreme / (2**len(changes)) == result["two_sided_cluster_sign_p"], "sign enumeration")
    check([counts["totals",a]["local"] for a in ("free","attract","repel")] == [27,45,20], "pulse counts")
    print("294 branches checked, including the 42 earlier controls and paired tests by source.")
    return groups


def verify_energy(data, groups):
    check(len(data["branches"]) == 4, "split sites")
    for site, trials in data["branches"].items():
        check(len(trials) == 4, site)
        for b in trials:
            record = groups[False, site, b["replica"]]["free"]
            check(record[0] == (b["outcome"] == "opened") and int(record[2]) == b["noise"], site)
    for label, timeline in data["means"].items():
        for step, values in timeline.items():
            for measure, reference in values.items():
                samples = [mean(b["values"][step][measure] for b in bs if b["outcome"] == label)
                           for bs in data["branches"].values()]
                check(math.isclose(mean(samples), reference, abs_tol=1e-10), (step,measure))
    print("16 branches checked at the four split sites. Equal weighting of sites reproduced.")


def verify_mix(data, original):
    check(data["sha256"] == original["sha256"], "same executable and set")
    windows = {(r["ratio"], r["seed"]):r for r in data["runs"]}
    check(len(windows) == len(data["runs"]) == 32, "composition count")
    records = table(DATA / "oleate_composition.csv")
    check(len(records) == 32, "composition CSV")
    outcomes = []
    for ratio in range(3, 7):
        group = [windows[ratio,i] for i in range(4,12)]
        stats = data["rates"][str(ratio)]
        for row in group:
            seed = row["seed"]
            p = RUNS/f"s{seed}" if ratio == 4 else RUNS/"composition"/f"r{ratio}_s{seed}"
            manifest = read(p.with_suffix(".json"))
            check(manifest["sha256"] == data["sha256"], p)
            argv = manifest["arguments"]
            check(argv[argv.index("--mix")+1] == f"DMPC=1,OLN={ratio}", p)
            h = measure(p, 500000 if ratio == 4 else 150000, 1000)[:150]
            check(len(row["H"]) == 150 and max(abs(a-b) for a,b in zip(h,row["H"])) < 5.2e-7, p)
            for pct in (1,5,10):
                check(onset(h, pct/100) == row[f"sustained_{pct}pct"], p)
            csvrow, = [r for r in records if int(r["ratio"]) == ratio and int(r["seed"]) == seed]
            check(csvrow["sustained_1pct"] == str(onset(h) or ""), p)
            check(row["oleate"] + row["dmpc"] == 2666, p)
            check(row["initial_H"] == 0 and row["initial_water_paths"] == 0, p)
            check(1.0295 <= row["area_1000_A2"]/row["initial_area_A2"] < 1.0335, p)
            check((onset(h) is None) == (row["shifted_1pct"] is None), p)
            if onset(h) is not None:
                check(row["largest_final_aggregate"] == 2666, p)
                check(abs(row["shifted_1pct"]-onset(h)) <= 1000, p)
            for e in row["episodes"]:
                t = e["step"]
                check(t in row["frames_with_path"] and t-1000 not in row["frames_with_path"], p)
                check(not any(h[:t//1000]), p)
                check(e["heads"] == e["dmpc"] + e["oleate"], p)
                local = None
                if t + 16000 <= 150000:
                    section = h[t//1000:t//1000+16]
                    local = onset(section) is not None and e["first_distance_rc"] <= 6
                check(e["local_16k"] == local, p)
        for key in ("sustained_1pct", "sustained_5pct", "sustained_10pct", "shifted_1pct"):
            check(sum(r[key] is not None for r in group) == stats[key], (ratio,key))
        check(median(r["last_H"] for r in group) == stats["median_final_H"], ratio)
        early = sum(0 < (r["sustained_1pct"] or 0) <= 5000 for r in group)
        check(early == stats["by_5000"] and stats["sustained_1pct"] - early == 2, ratio)
        outcomes.append(stats["sustained_1pct"])
    check(outcomes == [2,2,4,3], "reported counts by composition")
    check(sum(r["sustained_1pct"] != r["shifted_1pct"] for r in windows.values()) == 2,
          "grid-dependent onset times")
    extra = [r for r in windows.values() if r["ratio"] != 4]
    check(sum(bool(r["episodes"]) for r in extra) == data["new_episodes"]["n_sources"] == 13,
          "runs contributing early paths")
    check(sum(e["next_frame"]["path_within_2rc"] and r["first_nonzero"] == e["step"]+1000
              for r in extra for e in r["episodes"]) == 5, "nearby paths with empty cells")
    paths = [e for row in data["runs"] if row["ratio"] != 4 for e in row["episodes"] if e["local_16k"] is not None]
    for k, high in (("low",False), ("high",True)):
        group = [e for e in paths if (e["heads"] >= 9) == high]
        check(data["new_episodes"][k] == dict(n=len(group), local=sum(e["local_16k"] for e in group)), k)
    for k, present in (("path_lost",False), ("path_nearby",True)):
        group = [e for e in paths if e["next_frame"]["path_within_2rc"] == present]
        check(data["new_episodes"][k] == dict(n=len(group), local=sum(e["local_16k"] for e in group)), k)
    print("32 matched windows checked. Openings at R=3,4,5,6:", outcomes)


def main():
    if Path("SHA256SUMS").is_file():
        for line in Path("SHA256SUMS").read_text(encoding="utf-8").splitlines():
            sha, path = line.split("  ", 1)
            check(sha == digest(Path(path)), path)
        print("Distribution hashes verified.")
    originals = read(DATA / "oleate_long.json")
    verify_long(originals)
    report = read(DATA / "bridge_results.json")
    groups = verify_trials(report)
    verify_energy(read(DATA / "bridge_energy.json"), groups)
    data = read(DATA / "oleate_composition.json")
    verify_mix(data, originals)
    website = read(DATA / "results.json")
    for k,v in (("bridge_checks",report), ("oleate_composition",data), ("bridge_energy",read(DATA/"bridge_energy.json"))):
        check(all(value == v[key] for key,value in website[k].items()), k)
    check(website["oleate_long"]["totals"] == originals["totals"], "long summary")
    print("Numerical summaries on the results page agree with the reports.")


if __name__ == "__main__":
    main()
