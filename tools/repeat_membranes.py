"""Reproduce the full-water GPU checks without replacing the archived runs.

Run from the project root after building mfd with cudarc. Use --group sheets to
run just the fatty-acid and detergent checks. Use --analyse for the comparison.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import capacitance as cap
from vesicle_analysis import SOLVENT, circ_mean, frame_box, open_traj

OUT = Path("runs/recheck")
PARTICLES = "data/AA_C08_v68.8.txt"
Q = "q_c08_w13_x43_s1"


def cases():
    yield "reference", "f0/dmpc", "membrane --lipids 1600"
    yield "reference", "r/t_k4", "membrane --lipids 2000 --bond-k 4"
    yield "osmotic", "q/" + Q, "osmotic --lipids 500 --area 60 --gap-water 2834 --marked 0.043 --ptensor-every 10"
    yield "reference", "f0/dmpe", "membrane --mix DMPE --lipids 1600"
    for key, salt, species in (("NaW", 0, "NaW"), ("CaW", 0, "CaW"), ("Ca50", 50, "CaW")):
        yield "reference", "f6/dmps_" + key, f"membrane --mix DMPSZ --lipids 2000 --ions {salt} --cation {species}"
    for f in (0.75, 1.0, 0.5, 0.25, 0.0):
        yield "sheets", f"f1/ol_sheet_f{round(f * 100):03}", f"membrane --mix OLA={1-f},OLN={f} --lipids 3600 --ions 0 --temperature 298"
    yield "sheets", "f4/oln_r4", "membrane --mix DMPC=1,OLN=4 --lipids 2666 --ions 0"


def load(run, name="summary.json"):
    return json.loads((run / name).read_text(encoding="utf-8"))


def arguments(group, path, options):
    source = Path("runs") / path
    steps = load(source)["steps"]
    every = load(source, "meta.json")["frame_every"]
    if steps % every:
        raise ValueError(f"{path}: irregular output interval")
    return options.split() + [
        "--water", "10000" if group == "osmotic" else "200000",
        "--steps", str(steps), "--frames", str(steps // every),
        "--barostat", "tension", "--born", "local", "--set", PARTICLES,
        "--bead-volume", "68.8", "--bonds", "geom", "--elec", "ewald",
        "--seed", "1", "--water-stride", "1", "--backend", "gpu",
        "--out", (OUT / source.name).as_posix(),
    ]


def check(source, dest, same_seed=True):
    old, new = load(source), load(dest)
    for key in ("title", "n_beads", "n_lipids", "steps", "types", "born", "barostat", "dt", "lambda",
                "box_dpd", "rc_angstrom", "step_ns"):
        if old[key] != new[key]:
            raise ValueError(f"{dest}: {key} has changed from {old[key]} to {new[key]}")
    m = load(dest, "meta.json")
    tr = open_traj(dest / "traj.bin")
    expected = np.arange(0, new["steps"] + 1, load(source, "meta.json")["frame_every"])
    if ("CUDA" not in new["backend"] or m["water_stride"] != 1 or tr["n"] != new["n_beads"]
            or not np.array_equal(tr["frames"]["step"], expected)
            or not np.isfinite(tr["frames"]["pos"]).all()):
        raise ValueError(f"{dest}: incomplete or invalid GPU run")
    if same_seed:
        old_tr = open_traj(source / "traj.bin")
        for key in ("tags", "types", "mols"):
            if not np.array_equal(old_tr[key], tr[key][old_tr["ids"]]):
                raise ValueError(f"{dest}: {key} no longer match the reference")
        # A seed mismatch can otherwise go unnoticed with identical molecules.
        delta = (old_tr["frames"][0]["pos"] - tr["frames"][0]["pos"][old_tr["ids"]]).astype(float)
        delta -= tr["lbox"] * np.round(delta / tr["lbox"])
        if np.sqrt(np.mean(np.sum(delta ** 2, axis=1))) > 0.01:
            raise ValueError(f"{dest}: check seed and minimisation against the archived frame at step 0")
    return tr


def sample_water(tr, names, eps, stride, rc, dz=0.1):
    """Recreate all offsets of the writer's id % stride rule on the same DMPC frames.

    The non-solvent profile is common to every offset. Each solvent bead is
    kept in a fixed group over time. Do not treat these as independent runs.
    """
    ty = tr["types"]
    water, chain = ty == names.index("H2O"), ty == names.index("Et")
    if not np.array_equal(water, tr["tags"] == SOLVENT):
        raise ValueError("this sampling control requires a pure water solvent")
    eps_w = eps[names.index("H2O")]
    half = int(round(6 / dz))
    edges = np.arange(-half, half + 1) * dz
    solute_n = np.zeros(2 * half)
    solute_eps = np.zeros_like(solute_n)
    solvent = np.zeros((stride, 2 * half))
    offset = tr["ids"][water] % stride
    for f in range(tr["nf"] // 2, tr["nf"]):
        z = tr["frames"][f]["pos"][:, 2].astype(float)
        height = frame_box(tr, f)[2]
        z = (z - circ_mean(z[chain], height) + height / 2) % height - height / 2
        solute_n += np.histogram(z[~water], edges)[0]
        solute_eps += np.histogram(z[~water], edges, weights=eps[ty[~water]])[0]
        solvent += np.histogram2d(offset, z[water], bins=(np.arange(stride + 1), edges))[0]

    def value(count):
        profile = (solute_eps + eps_w * count) / (solute_n + count)
        return cap.capacitance(profile, eps_w, dz, rc) * 100

    return value(solvent.sum(axis=0)), value(solvent * stride), value(solvent[0])


def compare_capacitance(source, dest, tr):
    s = load(dest)
    eps = cap.permittivities(PARTICLES, s["types"], s["temperature_k"])
    stride = load(source, "meta.json")["water_stride"]
    full, offsets, unweighted = sample_water(tr, s["types"], eps, stride, s["rc_angstrom"])
    widths = {str(dz): cap.analyse(dest, PARTICLES, dz) * 100 for dz in (0.05, 0.1, 0.2)}
    np.testing.assert_allclose(full, widths["0.1"], rtol=1e-10)
    return dict(archived=cap.analyse(source, PARTICLES) * 100, full=full, layer_widths=widths,
                stride=stride, weighted=offsets[0], unweighted=unweighted,
                offset_mean=offsets.mean(), offset_sd=offsets.std(),
                offsets=offsets.tolist())


def probe(exe):
    """Measure numerical repeatability with a fixed seed and the *same* binary."""
    opts = next(arguments(*case) for case in cases() if case[0] == "osmotic")
    results = {}
    for nmin, steps in [(0, 2), (100, 2500)]:
        opts[opts.index("--steps") + 1] = str(steps)
        opts[opts.index("--frames") + 1] = str(min(steps, 100))
        with TemporaryDirectory() as work:
            data = []
            for i in range(2):
                folder = Path(work) / str(i)
                opts[-1] = str(folder)
                subprocess.run([exe, *opts, "--minimize", str(nmin)], stdout=subprocess.DEVNULL, check=True)
                data.append(open_traj(folder / "traj.bin")["frames"].copy())
            times = (0,) if not nmin else (0, 25, 100, 1000, 2500)
            samples = {}
            for step in times:
                a, b = [tr[tr["step"] == step][0] for tr in data]
                # Compare fractional coordinates, wrapped before scaling to the first box.
                u = a["pos"].astype(float) / a["box"] - b["pos"].astype(float) / b["box"]
                d = np.linalg.norm((u - np.round(u)) * a["box"], axis=1)
                samples[step] = dict(rms_rc=np.sqrt(np.mean(d ** 2)), max_rc=d.max())
            results[f"minimize_{nmin}"] = samples
    print(results)
    (OUT / "repeatability.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def oleate_seeds(exe, analyse_only):
    """Two independent starts for the periodic system where the matched runs disagreed."""
    import x_analysis

    case = next(c for c in cases() if c[1] == "f4/oln_r4")
    source = Path("runs") / case[1]
    rows = {}
    for label, seed in (("original", 1), ("repeat", 1), ("seed_2", 2), ("seed_3", 3)):
        dest = source if label == "original" else OUT / ("oln_r4" if seed == 1 else f"oln_r4_s{seed}")
        if seed != 1:
            opts = arguments(*case)
            opts[opts.index("--seed") + 1] = str(seed)
            opts[-1] = dest.as_posix()
            if not analyse_only and not dest.exists():
                print(f"Starting {dest}", flush=True)
                with (OUT / f"log_{dest.name}.txt").open("w", encoding="utf-8") as log:
                    subprocess.run([exe, *opts], stdout=log, stderr=subprocess.STDOUT, check=True)
            check(source, dest, same_seed=False)
            x_analysis.sheet(dest.as_posix())
        x = load(dest, "x.json")
        with (dest / "membrane.csv").open(newline="") as fh:
            series = list(csv.DictReader(fh))
        holes = np.array([float(r["hole_fraction"]) for r in series])
        first = next((int(float(r["step"])) for r in series if float(r["hole_fraction"]) > 0.01), None)
        rows[label] = dict(seed=seed, run=dest.as_posix(), kind=x["largest_kind"], first_over_one_percent=first,
                           final=holes[-1], maximum=holes.max(), steps=load(dest)["steps"])
        print(label, rows[label], flush=True)
    Path("thesis2/oleate_repeats.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare_osmotic(dest):
    """Replace the original seed 1 in the pooled estimate as a sensitivity check."""
    from osmotic_analysis import analyse, flux_intervals, flux_stats

    analyse(dest.as_posix())
    archived = OUT / "q"
    old = [p for p in sorted(archived.glob("q_c08_w13_x43_s*"))
           if (p / "q_done").is_file() and load(p)["steps"] == 500000]
    if len(old) != 5 or archived / Q not in old:
        raise ValueError("run tools/recheck_osmotic.py first; expected five 500000-step runs")
    keys = ("n_w", "n_w_flux", "mixed_end", "t_mixed", "n_in", "n_out", "p_atm", "p_err_atm")

    def one(path):
        x = load(path, "osmotic.json")
        with (path / "osmotic.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        area = np.mean([float(r["area_A2"]) for r in rows if int(r["step"]) >= x["steps"] / 2])
        np.testing.assert_allclose(area, load(path)["area_per_lipid_leaflet_A2"], rtol=1e-10)
        return dict(area_A2=area, **{k: x[k] for k in keys})

    def pooled(paths):
        intervals = []
        for path in paths:
            x = load(path, "osmotic.json")
            with (path / "osmotic.csv").open(newline="") as fh:
                intervals.extend(flux_intervals(list(csv.DictReader(fh)), x["steps"] / 10, x["steps"]))
        return flux_stats(intervals, x["unit_atm"], x["waters_per_bead"], x["lipids"])

    return dict(archived=one(archived / Q), repeat=one(dest), five_original=pooled(old),
                five_replacing_seed_1=pooled([dest if p.name == Q else p for p in old]))


def measurements(path, dest, tr):
    import ca_binding
    import chain_stats
    import x_analysis

    source = Path("runs") / path
    if dest.name == Q:
        return compare_osmotic(dest)

    def membrane(run):
        s = load(run)
        values = {k: s[k] for k in ("area_per_lipid_leaflet_A2", "hydrophobic_thickness_A",
                                     "flipflop_other_leaflet", "head_head_A")}
        if not set(s["types"]).intersection(("TriMeNP", "TriMeNH2P")):
            if run == dest and values["head_head_A"] is not None:
                raise ValueError(f"{run}: spurious choline peak")
            values["head_head_A"] = None
        if path.startswith(("f1/", "f4/")):
            x = load(run, "x.json")
            for k in ("n_agg", "largest", "largest_kind", "hole_end", "HAc_buried", "na_bound"):
                if k in x:
                    values[k] = x[k]
            if x["n_agg"] > 1 or x["largest_kind"] == "network" or s["box_final"][0] < 0.7 * s["box_dpd"][0]:
                for k in ("area_per_lipid_leaflet_A2", "hydrophobic_thickness_A", "flipflop_other_leaflet", "head_head_A"):
                    values[k] = None
        return values

    if path.startswith("f1/"):
        x_analysis.soap(dest.as_posix())
    elif path.startswith("f4/"):
        x_analysis.sheet(dest.as_posix())
    result = dict(archived=membrane(source), repeat=membrane(dest))
    if dest.name in ("dmpc", "t_k4"):
        result["capacitance_uF_cm2"] = compare_capacitance(source, dest, tr)
    if dest.name == "t_k4":
        result["chain_distances_and_order"] = chain_stats.analyse(dest.as_posix())
    if path.startswith("f6/"):
        ca_binding.analyse(dest.as_posix())
        binding = load(dest, "binding.json")
        result["contact_fraction"] = binding["contact_fraction"]
        result["phosphates_per_bound_ion"] = binding["phosphates_per_bound_ion"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("sheets", "reference", "osmotic"))
    parser.add_argument("--analyse", action="store_true", help="compare completed runs without starting simulations")
    parser.add_argument("--probe", action="store_true", help="only run paired, short numerical reproducibility checks")
    parser.add_argument("--oleate", action="store_true", help="run seeds 2 and 3 of the disputed DMPC/oleate case")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    exe = os.environ.get("MFD", "target/release/mfd")
    if args.probe:
        probe(exe)
        return
    if args.oleate:
        oleate_seeds(exe, args.analyse)
        return
    comparison = {}
    for group, path, options in cases():
        if args.group and args.group != group:
            continue
        source = Path("runs") / path
        dest = OUT / source.name
        if not args.analyse and not dest.exists():
            print(f"Starting {dest}", flush=True)
            with (OUT / f"log_{dest.name}.txt").open("w", encoding="utf-8") as log:
                subprocess.run([exe, *arguments(group, path, options)], stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        tr = check(source, dest)
        print(f"{dest}: {tr['nf']} complete frames, {tr['n']} beads", flush=True)
        if args.analyse:
            comparison[dest.name] = dict(source=source.as_posix(), steps=load(dest)["steps"],
                                         frames=tr["nf"], arguments=arguments(group, path, options),
                                         **measurements(path, dest, tr))
    if args.analyse and not args.group:
        data = dict(steps=sum(c["steps"] for c in comparison.values()), runs=comparison)
        (Path("thesis2") / "repeats.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")


if __name__ == "__main__":
    main()
