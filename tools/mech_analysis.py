"""Mechanics of a planar membrane run: area per lipid, tension from the pressure tensor,
holes. With several runs: area compressibility modulus K_A from the tension-area line.

usage: python tools/mech_analysis.py <run dir> ...   -> mech.json in every run dir
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402
from kalata_analysis import pore_diameter  # noqa: E402

KB = 1.380649e-23


def read_csv(p):
    with open(p) as f:
        head = f.readline().strip().split(",")
    d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    return {h: d[:, i] for i, h in enumerate(head)}


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    rc = meta["rc_angstrom"]
    t_k = meta.get("temperature_k", 310.15)
    unit = KB * t_k / (rc * 1e-10) ** 2 * 1e3  # kT/r_c^2 in mN/m
    obs = read_csv(os.path.join(run, "observables.csv"))
    mem = read_csv(os.path.join(run, "membrane.csv"))
    half = obs["step"] > obs["step"].max() / 2
    kt = obs["kT"][half].mean()
    # tension of the bilayer (both leaflets): Lz (P_zz - P_lat)
    g = obs["lz"] * (obs["p_zz"] - obs["p_lat"])
    g = g[half]
    nb = 10
    blocks = np.array([b.mean() for b in np.array_split(g, nb)])
    tr = open_traj(os.path.join(run, "traj.bin"))
    names = np.array(meta["types"])
    lip = np.isin(tr["tags"], [1, 2])
    n_lip = len(np.unique(tr["mols"][lip]))
    area = obs["lx"][half] * obs["ly"][half] / (n_lip / 2)
    tails = np.nonzero(lip & (names[tr["types"]] == "Et"))[0]
    pores = []
    for f in range(len(tr["frames"])):
        box = frame_box(tr, f)
        pores.append(pore_diameter(np.asarray(tr["frames"][f]["pos"][tails][:, :2], dtype=np.float64), box, rc))
    res = dict(run=os.path.basename(run), n_lipids=int(n_lip), rc=rc, kt=float(kt),
               area_rc=float(area.mean()), area_A=float(area.mean() * rc * rc),
               gamma_rc=float(g.mean()), gamma_mNm=float(g.mean() * unit), gamma_sem_mNm=float(blocks.std(ddof=1) / np.sqrt(nb) * unit),
               hole_max=float(mem["hole_fraction"].max()), hole_end=float(mem["hole_fraction"][-1]),
               pore_max_nm=float(max(pores)), pore_end_nm=float(pores[-1]), pores=[float(p) for p in pores],
               aggregates_end=int(mem["n_aggregates"][-1]), flips=int(mem["in_other_leaflet"][-1]))
    json.dump(res, open(os.path.join(run, "mech.json"), "w"))
    return res


if __name__ == "__main__":
    rows = [analyse(r) for r in sys.argv[1:]]
    for r in rows:
        print("%-14s %5d lipids, area %.1f A^2, tension %6.2f +- %.2f mN/m, largest hole %.1f nm (end %.1f), holes %.3f" % (
            r["run"], r["n_lipids"], r["area_A"], r["gamma_mNm"], r["gamma_sem_mNm"], r["pore_max_nm"], r["pore_end_nm"], r["hole_max"]))
