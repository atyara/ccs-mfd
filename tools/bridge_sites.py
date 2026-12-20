"""Locate first detections independently of the subsequent outcome.

Use full-solvent source trajectories. For each run a new episode starts at
the first recorded path after at least one path-free sample. Never include a
source that already has an empty column in the primary shooting experiment.
"""
import json
from pathlib import Path

import numpy as np

from oleate_water import HYDROPHOBIC, _centres
from vesicle_analysis import circ_mean, open_traj, wrap

ROOT = Path("runs/oleate/branches")
SITES = Path("thesis2/bridge_sites.json")
PARENTS = Path("thesis2/oleate_long.json")
RC_NM = 0.5909760727369907


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def types_for(folder, tr):
    return np.array(read(folder / "meta.json")["types"])[tr["types"]]


def centre(frame, hyd, water):
    box = frame["box"].astype(float)
    pos = frame["pos"]
    xy, = list(_centres(pos, box, hyd, water))
    chain = pos[hyd].astype(float)
    local = np.sum(wrap(chain[:, :2] - xy * box[:2], box[:2])**2, axis=1) < 4.5**2
    z0 = circ_mean(chain[:, 2], box[2])
    z = z0 + wrap(chain[local, 2] - z0, box[2]).mean()
    return np.r_[xy, (z / box[2]) % 1]


def counts(types, d):
    """Fixed cylinder around the first water-path centre (lengths in r_c)."""
    lateral = d[:, 0]**2 + d[:, 1]**2
    core = (lateral < 4) & (np.abs(d[:, 2]) < 1.9)
    inner = core & (lateral < 1.5**2)
    return dict(oleate=int(np.sum(types[core] == "HAcN")),
                dmpc=int(np.sum(types[core] == "DMPN")),
                sodium=int(np.sum(types[core] == "NaW")),
                water=int(np.sum(types[inner] == "H2O")),
                tails=int(np.isin(types[core], HYDROPHOBIC).sum()))


def episodes():
    data = read(PARENTS)
    for row in data["runs"]:
        if not row["water"]:
            continue
        folder = Path(row["folder"])
        tr = open_traj(folder / "traj.bin")
        ty = types_for(folder, tr)
        hyd = np.flatnonzero(np.isin(ty, HYDROPHOBIC))
        water = np.flatnonzero(ty == "H2O")
        path_steps = set(row["water"]["steps"])
        first = [s for s in sorted(path_steps) if s - 1000 not in path_steps]
        for s in first:
            frame = tr["frames"][s // 1000]
            box = frame["box"].astype(float)
            assert frame["step"] == s
            site = centre(frame, hyd, water)
            name = f'{row["arm"][0]}{row["seed"]}_{s // 1000}'
            # The last path episode leads directly to the indexed nonzero-H streak.
            t0 = row["opening_start"]
            opens = bool(t0 and s <= t0 and all(i in path_steps for i in range(s, t0 + 1, 1000)))
            empty = row["H"][s // 1000 - 1] > 0
            before = tr["frames"][s // 1000 - 1]
            box0 = before["box"].astype(float)
            yield dict(name=name, arm=row["arm"], seed=row["seed"], folder=row["folder"],
                       step=s, site=site.tolist(), already_open=empty, parent_opens=opens,
                       prior=counts(ty, wrap(before["pos"] - box0 * site, box0)),
                       initial=counts(ty, wrap(frame["pos"] - box * site, box)),
                       primary=row["arm"] != "fixed" and not empty)


if __name__ == "__main__":
    sites = list(episodes())
    for r in sites:
        print(r["name"], int(r["parent_opens"]), int(r["already_open"]), *r["initial"].values())
    SITES.write_text(json.dumps(sites, indent=2, allow_nan=False) + "\n", encoding="utf-8")
