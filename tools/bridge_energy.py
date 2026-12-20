"""Local energy terms in the unforced branches of the split-site comparison.

Run python tools/bridge_energy.py from the repository root after bridge_analysis.py.
The branch crops contain all neighbours needed here. Neither the full electrostatic
energy nor a free energy can be inferred from these local contributions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from born_shells import sections
from bridge_analysis import OUT as REPORT, source_particles, trial
from bridge_sites import ROOT, SITES, read
from capacitance import permittivities
from oleate_water import HYDROPHOBIC
from run_bridges import EVERY, SET, conditions

OUT = Path("thesis2/bridge_energy.json")
HEADS = ("DMPN", "HAcN")
TEMPERATURE = 310


def water_repulsions():
    """Conservative water/chain coefficients in engine units at 310 K."""
    data = SET.read_text(encoding="utf-8").split("[Particle interactions]")[1]
    lines = data.split("[/Particle interactions]")[0].splitlines()
    table = [line.split() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    col = table[0].index(str(TEMPERATURE))
    pairs = {frozenset(row[0].split("_")): float(row[col]) for row in table[1:]}
    return {t: pairs[frozenset(("H2O", t))] for t in HYDROPHOBIC}


def born_self(d, heads, radii, eps, eps_water, rc):
    """Two-shell Born self term relative to water in kT, for unit charges.

    Follow src/born.rs, including bonded neighbours and excluding only self.
    All positions are minimum-image displacements from the same site.
    """
    u = cdist(d[heads], d, metric="sqeuclidean")
    u[np.arange(len(heads)), heads] = np.inf
    w1 = (1 - np.minimum(u, 1)**2)**2
    v = np.clip(u, 1, 4)
    w2 = (16 / 81) * ((v - 1) * (4 - v))**2

    def mean_eps(weights):
        total = weights.sum(axis=1)
        return np.divide(weights @ eps, total, out=np.full_like(total, eps_water), where=total > 1e-6)

    f = np.clip(1 - radii / rc, 0, 1)
    vacuum_bjerrum_A = 167100.2 / TEMPERATURE
    return vacuum_bjerrum_A / (2 * radii) * (f / mean_eps(w1) + (1 - f) / mean_eps(w2) - 1 / eps_water)


def measure(d, ty, eps, radii, repulsion, rc):
    """Sum over central particles with neighbours anywhere in the crop.

    Cylinder radius <= 2 and half-height 1.9 plus the largest interaction
    range (2) fit strictly inside the cube of half-width 6, all in r_c.
    """
    rho2 = d[:, 0]**2 + d[:, 1]**2
    slab = abs(d[:, 2]) < 1.9
    heads = np.flatnonzero(slab & (rho2 < 2**2) & np.isin(ty, HEADS))
    water = np.flatnonzero(slab & (rho2 < 1.5**2) & (ty == "H2O"))
    chains = np.flatnonzero(np.isin(ty, HYDROPHOBIC))
    if not len(heads) or not len(water) or not np.isfinite(d).all():
        raise ValueError("invalid crop or empty counting cylinder")
    b = born_self(d, heads, np.array([radii[t] for t in ty[heads]]),
                  np.array([eps[t] for t in ty]), eps["H2O"], rc)
    # Each water/chain pair contributes once. Match the engine's small-r cutoff.
    u = cdist(d[water], d[chains], metric="sqeuclidean")
    i, j = np.nonzero((u > 1e-10) & (u < 1))
    a = np.array([repulsion[t] for t in ty[chains[j]]])
    wc = (0.5 * a * (1 - np.sqrt(u[i, j]))**2).sum() / (TEMPERATURE / 298)
    return dict(heads=len(heads), water=len(water), born_self_per_head_kT=b.mean(),
                born_self_sum_kT=b.sum(), water_chain_per_water_kT=wc / len(water), water_chain_sum_kT=wc)


def average(series):
    """Average corresponding frames, giving each input series one vote."""
    return {step: {k: float(np.mean([s[step][k] for s in series])) for k in frame}
            for step, frame in series[0].items()}


def analyse():
    report = read(REPORT)
    split = report["split"]
    for path in (SET, SITES):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"][path.name]:
            raise ValueError(f"{path}: inputs differ from bridge_analysis.py")
    radii = sections(SET)["Born radius"]
    repulsion = water_repulsions()
    branches = {site: [] for site in split["sites"]}
    labels = ("opened", "other")
    for site, rep, seed in conditions():
        name = site["name"]
        if name not in branches:
            continue
        row, hashes = trial(site, rep, seed, "free")
        folder = ROOT / f"free_{name}_{rep}"
        if hashes != report["sha256"]:
            raise ValueError(f"{folder}: unexpected branch inputs")
        branches[name].append(dict(folder=folder.as_posix(), replica=rep, noise=seed,
                                   outcome="opened" if row["local"] else "other", times=row["times"]))

    # Stop at the first sample where a per-particle denominator vanishes
    # in any branch. Keep the same set of branches for all comparisons.
    if not branches or any({b["outcome"] for b in group} != set(labels) for group in branches.values()):
        raise ValueError("expected both outcomes at each split site")
    all_rows = [b for group in branches.values() for b in group]
    stop = min((x["step"] for b in all_rows for x in b["times"][:11] if not x["heads"] or not x["water"]),
               default=1000 + EVERY)
    steps = list(range(0, stop, EVERY))
    if not steps:
        raise ValueError("no common frame with both cylinders occupied")
    sites = {}
    for name, group in branches.items():
        for b in group:
            folder = Path(b["folder"])
            meta = read(folder / "meta.json")
            if (meta["temperature_k"] != TEMPERATURE or meta["water_stride"] != 1
                    or meta["branch_pulse"] != "off"):
                raise ValueError(f"{folder}: unexpected branch settings")
            types, _ = source_particles(Path(meta["branch_traj"]).parent.as_posix())
            eps = dict(zip(meta["types"], permittivities(SET, meta["types"], TEMPERATURE)))
            times = b.pop("times")
            values = {}
            with np.load(folder / "local.npz") as crop:
                for step in steps:
                    frame = times[step // EVERY]
                    d = crop[f"d_{step}"].astype(float)
                    ty = types[crop[f"ids_{step}"]]
                    v = measure(d, ty, eps, radii, repulsion, meta["rc_angstrom"])
                    if any(v[k] != frame[k] for k in ("heads", "water")):
                        raise ValueError(f"{folder}: occupancy mismatch at step {step}")
                    values[step] = v
            b["values"] = values
        if any(b["values"][0] != group[0]["values"][0] for b in group):
            raise ValueError(f"{name}: branches have different starting values")
        sites[name] = {label: average([b["values"] for b in group if b["outcome"] == label]) for label in labels}
    means = {label: average([s[label] for s in sites.values()]) for label in labels}
    for label in labels:
        for key in ("heads", "water"):
            np.testing.assert_allclose([v[key] for v in means[label].values()], split[label][key][:len(steps)])
    return dict(scope="Unforced branches at sites with both outcomes. Local contributions only, no free energies.",
                averaging="Per branch, then within outcome at each site, then equal weight per site.",
                born_self="Two shells relative to water for DMPN and HAcN within radius 2 and half-height 1.9 r_c. "
                          "Includes all neighbours within 2 r_c. Excludes pair corrections and the Ewald term.",
                water_chain="Each H2O within radius 1.5 and half-height 1.9 r_c against all chain beads within 1 r_c. "
                            "Each pair contributes a_ij (1 - r/r_c)^2 / (2 kT*) with kT* = T/298.",
                steps=steps, time_window="Common occupied cylinders up to step 1000, stopping before the first empty one.",
                temperature_K=TEMPERATURE, water_chain_aij=repulsion, branch_inputs_sha256=report["sha256"],
                n_sites=len(sites), n_branches={k: sum(b["outcome"] == k for b in all_rows) for k in labels},
                means=means, site_means=sites, branches=branches)


def export_crops(path):
    """Keep the original single-precision coordinates and species in the release."""
    data = read(OUT)
    arrays = {}
    for trials in data["branches"].values():
        for b in trials:
            folder = Path(b["folder"])
            meta = read(folder / "meta.json")
            types, _ = source_particles(Path(meta["branch_traj"]).parent.as_posix())
            with np.load(folder / "local.npz") as crop:
                for step in data["steps"]:
                    label = f"{b['noise']}_{step}"
                    arrays[label + "_d"] = crop[f"d_{step}"]
                    arrays[label + "_types"] = types[crop[f"ids_{step}"]]
    np.savez_compressed(path, **arrays)


def verify_crops(path):
    """Check all terms from the portable subset without parent trajectories."""
    data = read(OUT)
    if hashlib.sha256(SET.read_bytes()).hexdigest() != data["branch_inputs_sha256"][SET.name]:
        raise ValueError("Unexpected particle set")
    radii = sections(SET)["Born radius"]
    repulsion = water_repulsions()
    frames = 0
    with np.load(path, allow_pickle=False) as crop:
        for trials in data["branches"].values():
            for b in trials:
                meta = read(Path(b["folder"]) / "meta.json")
                eps = dict(zip(meta["types"], permittivities(SET, meta["types"], TEMPERATURE)))
                for step, expected in b["values"].items():
                    label = f"{b['noise']}_{step}"
                    got = measure(crop[label + "_d"].astype(float), crop[label + "_types"],
                                  eps, radii, repulsion, meta["rc_angstrom"])
                    for key in expected:
                        np.testing.assert_allclose(got[key], expected[key], rtol=1e-10, atol=1e-10)
                    frames += 1
    print(f"{frames} local energy frames verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-crops", type=Path, help="verify the supplied local coordinate subset")
    args = parser.parse_args()
    if args.check_crops:
        verify_crops(args.check_crops)
    else:
        result = analyse()
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(OUT, result["n_sites"], result["n_branches"], result["steps"])
