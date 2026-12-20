"""Audit archived MFD runs without replaying the dynamics.

python tools/check_archived_runs.py   ->   thesis2/run_audit.json

The binary layouts are in src/io.rs. Check file sizes and the last saved step,
not every coordinate of every frame. Formal charges and molecule tags come from
final.bin. The fusion logs record where the ions were placed initially.
"""
import json
import math
import os
from pathlib import Path
import re
import struct
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LONG = 100_000
IONS = {"NaW", "CaW", "ClW"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def charges():
    # Check that all archived particle sets agree on each formal charge.
    q = {"NaW": 1, "CaW": 2, "ClW": -1, "H2Om": 0, "ZnAc": 0}
    for path in sorted((ROOT / "data").glob("AA_*.txt")):
        table = path.read_text(encoding="utf-8").split("[Particle description]")[1].split("[/Particle description]")[0]
        for line in table.splitlines():
            fields = line.split("#")[0].split()
            if fields:
                name, z = fields[0], float(fields[3])
                require(z.is_integer() and q.setdefault(name, int(z)) == z, f"{path.name}: inconsistent charge for {name}")
    q["TriMeNH2P"] = q["TriMeNP"]
    return q


def trajectory(path, steps, interval):
    with path.open("rb") as f:
        magic, n = struct.unpack("<8sI", f.read(12))
        require(magic in (b"MFDTRJ02", b"MFDTRJ03"), "unknown trajectory format")
        stride = 12 * n + (20 if magic == b"MFDTRJ03" else 8)
        frames, remainder = divmod(path.stat().st_size - (24 + 10 * n), stride)
        require(frames >= 0 and not remainder, "truncated trajectory")
        if frames:
            f.seek(-stride, os.SEEK_END)
            last, = struct.unpack("<Q", f.read(8))
            require(last == steps and frames == 1 + math.ceil(steps / interval), f"trajectory ends at {last} after {frames} frames")
        else:
            require(steps < LONG, "long run without trajectory frames")
    return n, frames


def has_water_crossings(profile):
    """Same criterion as analysis::thickness, on the saved all-bead water histogram."""
    water = np.loadtxt(profile, delimiter=",", skiprows=1, usecols=1, ndmin=1)
    n = len(water)
    c = n // 2
    w = 0.25 * np.roll(water, 1) + 0.5 * water + 0.25 * np.roll(water, -1)
    outer = w[(np.abs(np.arange(n) - c) > n * 35 // 100) & np.isfinite(w)]
    if not len(outer) or not w[c] < outer.mean() / 2:
        return False
    sign = w - outer.mean() / 2
    cross = (sign[:-1] * sign[1:] <= 0) & (w[:-1] != w[1:])
    return bool(cross[:c].any() and cross[c:].any())


def long_run(path, meta, summary, frames):
    """Record which archived measurements need special treatment, without
    changing their source files. A contracted box flags potential edge bias,
    not a change to the chain peak in the centre of the profile.
    """
    types = set(summary["types"])
    row = dict(steps=summary["steps"], frames=frames, water_stride=meta["water_stride"])
    if "H2Om" in types:
        row["two_bilayers"] = True
    elif "hydrophobic_thickness_A" in summary:
        if summary.get("water_half_A") is not None and not has_water_crossings(path / "profiles.csv"):
            row["spurious_water_half_A"] = summary["water_half_A"]
            row["corrected_water_half_A"] = None
        if not types.intersection(("TriMeNP", "TriMeNH2P")) and summary.get("head_head_A") is not None:
            row["spurious_choline_distance_A"] = summary["head_head_A"]
            row["corrected_head_head_A"] = None
        if meta["barostat"] != "off":
            from vesicle_analysis import open_traj
            tr = open_traj(path / "traj.bin")
            if tr["version"] == 3:
                late = tr["frames"]["step"] >= summary["steps"] / 2
                contracted = int(np.sum(late & (tr["frames"]["box"][:, 2] < tr["lbox"][2])))
                if contracted:
                    row["profile_frames_below_initial_height"] = contracted
    return row


def fusion(path, title, names, ty, tags, charge):
    match = re.fullmatch(r"(\w+) vesicle fusion: membrane (\d+), vesicle (\d+)/(\d+), cargo (\d+), water (\d+)", title)
    require(match and match[1] in ("DMPC", "DMPS", "DMPSZ"), "review mixture or unknown fusion lipid")
    mem, outer, inner, cargo, water = map(int, match.groups()[1:])
    # Each archived fusion lipid carries exactly one phosphate. Tags are fixed
    # at construction, so diffusion cannot change the initial leaflet counts.
    ph = tags[ty == names.index("DMPN")]
    counts = np.bincount(ph, minlength=6)
    require((counts[1] + counts[2], counts[4], counts[5]) == (mem, outer, inner), "fusion leaflet counts")
    lumen_water = int((tags == 6).sum())
    require(int((ty == names.index("H2O")).sum()) == water + lumen_water, "fusion water count")
    if not IONS.intersection(names):
        require(lumen_water == cargo and match[1] == "DMPC", "unexpected cargo or missing counterions")
        return match[1], None

    log = (path.parent / f"log_{path.name}.txt").read_text(encoding="utf-8")
    split = re.search(r"ions: (\d+) \+ (\d+) outside, (\d+) \+ (\d+) in the lumen", log)
    require(split, "missing ion split in fusion log")
    co, ao, ci, ai = map(int, split.groups())
    cat = "CaW" if "CaW" in names else "NaW"
    z = 2 if cat == "CaW" else 1
    require((ty == names.index(cat)).sum() == co + ci and (ty == names.index("ClW")).sum() == ao + ai, "logged and saved ion counts differ")
    require(cargo == lumen_water + ci + ai, "lumen ion replacement count")
    qi = int(charge[tags == 5].sum())
    qo = int(charge[np.isin(tags, [1, 2, 4])].sum())
    require(qi + z * ci - ai == qo + z * co - ao == 0, "fusion compartments not neutral at setup")
    return match[1], dict(lipid=match[1], cation=cat, lipid_charge_inside_e=qi, lipid_charge_outside_e=qo,
                          cations_inside=ci, anions_inside=ai, cations_outside=co, anions_outside=ao, cargo_water=lumen_water)


def pn_distances(path, names, ty, xyz, box, rc):
    n = np.flatnonzero(ty == names.index("TriMeNP"))
    p = np.flatnonzero(ty == names.index("DMPN"))
    require(len(n) == 1000 and np.array_equal(n + 1, p), "unexpected DMPC head topology")
    d = xyz[n].astype(float) - xyz[p]
    d -= box * np.round(d / box)
    lengths = np.linalg.norm(d, axis=1) * rc
    require(np.isfinite(lengths).all(), "non-finite P-N distance")
    result = dict(bonds=len(n), mean_A=round(float(lengths.mean()), 4), sd_A=round(float(lengths.std()), 4))
    if "pnstiff" in path.name:
        log = (path.parent / f"log_{path.name}.txt").read_text(encoding="utf-8")
        stiff = re.search(r"chains \(data/chains_pn_stiff.txt\): (\d+) bonds.*\n\s*bond DMPN-TriMeNP: r0 = ([\d.]+) r_c, k = ([\d.]+)", log)
        require(stiff and int(stiff[1]) == len(n), "missing stiff P-N bonds in log")
        result.update(logged_bonds=int(stiff[1]), r0_rc=float(stiff[2]), k=float(stiff[3]))
    return result


def audit():
    q = charges()
    counts = Counter()
    lipids = Counter()
    follow_up = ("recheck", "oleate")
    report = dict(excluded=[f"runs/{name}" for name in follow_up], long_min_steps=LONG, long_trajectories={}, counts=counts, fusion_lipids=lipids,
                  fusion_ions={}, pn_final_frame={}, without_summary={}, without_final=[], without_frames=[], errors={})
    for folder, dirs, files in os.walk(ROOT / "runs"):
        path = Path(folder)
        if path == ROOT / "runs":
            dirs[:] = [name for name in dirs if name not in follow_up]
        if "meta.json" not in files and "summary.json" not in files:
            continue
        key = path.relative_to(ROOT).as_posix()
        try:
            m = json.loads((path / "meta.json").read_text(encoding="utf-8-sig"))
            if "summary.json" not in files:
                report["without_summary"][key] = m["title"]
                continue
            s = json.loads((path / "summary.json").read_text(encoding="utf-8-sig"))
            title, names, steps = s["title"], s["types"], s["steps"]
            require(title == m["title"] and names == m["types"], "metadata and summary disagree")
            counts["summaries"] += 1
            counts["long_runs"] += steps >= LONG
            mix = re.findall(r"(\w+)=([^\s,]+)", title)
            if len(mix) > 1:
                weights = [float(v) for _, v in mix]
                require(len({k.lower() for k, _ in mix}) == len(mix), "duplicate mixture component")
                require(min(weights) >= 0 and 0 < sum(weights) < math.inf, "invalid mixture weights")
                counts["explicit_mixtures"] += 1
            require(m["frame_every"] > 0, "invalid frame interval")
            selected, frames = trajectory(path / "traj.bin", steps, m["frame_every"])
            if frames:
                counts["trajectory_end_verified"] += 1
                counts["long_trajectory_end_verified"] += steps >= LONG
                if steps >= LONG:
                    report["long_trajectories"][key] = long_run(path, m, s, frames)
            else:
                report["without_frames"].append(key)
            ions = bool(IONS.intersection(names))
            is_fusion = "vesicle fusion:" in title
            osmotic = "H2Om" in names
            if "final.bin" not in files:
                report["without_final"].append(key)
                require(steps < LONG and not (ions or is_fusion or osmotic), "missing final configuration")
                continue
            final = path / "final.bin"
            with final.open("rb") as f:
                magic, n, last, *box = struct.unpack("<8sIQ3f", f.read(32))
                require(magic == b"MFDFIN01" and n == s["n_beads"] and last == steps and final.stat().st_size == 32 + 14 * n, "invalid final header or size")
                counts["final_end_verified"] += 1
                if not (ions or is_fusion or osmotic):
                    continue
                ty = np.fromfile(f, "u1", n)
                charge = np.array([q[name] for name in names])[ty]
                require(charge.sum() == 0, f"net charge {charge.sum()} e")
                counts["neutral_runs_with_hydrated_ions"] += ions
                if is_fusion:
                    lipid, detail = fusion(path, title, names, ty, np.fromfile(f, "u1", n), charge)
                    lipids[lipid] += 1
                    if detail:
                        report["fusion_ions"][key] = detail
                if osmotic:
                    require(selected == n and m["water_stride"] == 1 and s["n_lipids"] == 1000, "osmotic sample or lipid count")
                    gap = int(title.split("stress, ")[1].split()[0])
                    fraction = float(title.split("marked water x = ")[1])
                    marked = int((ty == names.index("H2Om")).sum())
                    require(marked == round(10_000 * fraction) and (ty == names.index("H2O")).sum() + marked == gap + 10_000,
                            "water counts disagree with run_q.sh or archived title")
                    counts["osmotic_all_beads"] += 1
                    if re.fullmatch(r"q_(c08|pnstiff)_w16_x0_s[12]", path.name):
                        f.seek(n, os.SEEK_CUR)  # skip tags
                        xyz = np.fromfile(f, "<f4", 3 * n).reshape(n, 3)
                        report["pn_final_frame"][key] = pn_distances(path, names, ty, xyz, np.array(box), m["rc_angstrom"])
        except (OSError, ValueError, KeyError, IndexError, struct.error) as error:
            report["errors"][key] = str(error)
    for field in ("without_final", "without_frames"):
        report[field].sort()
    return report


if __name__ == "__main__":
    result = audit()
    target = ROOT / "thesis2" / "run_audit.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(target, dict(result["counts"]), "errors:", len(result["errors"]))
    raise SystemExit(1 if result["errors"] or not result["counts"]["summaries"] else 0)
