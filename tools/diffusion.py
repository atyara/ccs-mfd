"""Self-diffusion of the water beads of a run and the time unit that follows from the
self-diffusion of real water (Groot & Rabone 2001: a bead of N_m molecules moves N_m times
less far than one molecule, so tau = N_m D* r_c^2 / D_water).

usage: python tools/diffusion.py <run dir> [dt = 0.04] [T = 310.15 K]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

V_WATER_25 = 18.01528 / 0.99705 / 0.602214  # A^3 per molecule at 25 C


def water_diffusion(t_k):
    """Holz, Heil & Sacco, PCCP 2, 4740 (2000): D = D0 ((T / Ts) - 1)^gamma, m^2/s."""
    return 1.635e-8 * (t_k / 215.05 - 1.0) ** 2.063


def water_volume(t_k):
    """Molecular volume of liquid water in A^3 (density after Kell 1975, 0-100 C)."""
    t = t_k - 273.15
    rho = (999.83952 + 16.945176 * t - 7.9870401e-3 * t**2 - 46.170461e-6 * t**3 + 105.56302e-9 * t**4 - 280.54253e-12 * t**5) / (1 + 16.879850e-3 * t)
    return 18.01528 / (rho * 1e-3) / 0.602214


def analyse(run, dt, t_k):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    tr = open_traj(os.path.join(run, "traj.bin"))
    sel = np.nonzero(names[tr["types"]] == "H2O")[0]
    nf = len(tr["frames"])
    # unwrap by minimum image between consecutive frames (fixed box)
    box = frame_box(tr, 0)
    prev = np.asarray(tr["frames"][0]["pos"][sel], dtype=np.float64)
    path = [np.zeros_like(prev)]
    for f in range(1, nf):
        p = np.asarray(tr["frames"][f]["pos"][sel], dtype=np.float64)
        d = p - prev
        d -= box * np.round(d / box)
        path.append(path[-1] + d)
        prev = p
    path = np.array(path[nf // 4:])  # skip the start
    n = len(path)
    lags = np.arange(1, n // 2)
    msd = np.array([np.mean(np.sum((path[k:] - path[:-k]) ** 2, axis=2)) for k in lags])
    t = lags * meta["frame_every"] * dt
    half = len(lags) // 4
    slope, icpt = np.polyfit(t[half:], msd[half:], 1)
    d_star = slope / 6
    rc = meta["rc_angstrom"]
    n_m = rc**3 / 3 / water_volume(t_k)
    d_w = water_diffusion(t_k)
    tau_ps = n_m * d_star * (rc * 1e-10) ** 2 / d_w * 1e12
    return dict(run=os.path.basename(run), n=len(sel), rc=rc, d_star=d_star, n_m=n_m, d_water=d_w, tau_ps=tau_ps, step_ps=tau_ps * dt, thesis_step_ps=meta["step_ns"] * 1e3, t=t.tolist(), msd=msd.tolist())


if __name__ == "__main__":
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.04
    t_k = float(sys.argv[3]) if len(sys.argv) > 3 else 310.15
    r = analyse(sys.argv[1], dt, t_k)
    print("%s: %d water beads, D* = %.4f r_c^2/tau, r_c = %.3f A, N_m = %.2f, D_water(%.1f K) = %.3e m^2/s" % (r["run"], r["n"], r["d_star"], r["rc"], r["n_m"], t_k, r["d_water"]))
    print("  time unit %.1f ps, one step (dt %.2g) = %.2f ps; thesis convention: %.1f ps per step" % (r["tau_ps"], dt, r["step_ps"], r["thesis_step_ps"]))
    json.dump(r, open(os.path.join(sys.argv[1], "diffusion.json"), "w"))


def lateral(run, dt, tau_ps):
    """Lateral diffusion of the lipids of a planar membrane (tags 1, 2), start fragments, relative
    to the mean motion of their leaflet; in r_c^2/tau and, with the time unit tau_ps, in um^2/s."""
    meta = json.load(open(os.path.join(run, "meta.json")))
    tr = open_traj(os.path.join(run, "traj.bin"))
    lip = np.nonzero(np.isin(tr["tags"], [1, 2]))[0]
    # one bead per molecule: the first of each molecule
    _, first = np.unique(tr["mols"][lip], return_index=True)
    sel = lip[first]
    leaf = tr["tags"][sel]
    nf = len(tr["frames"])
    prev = np.asarray(tr["frames"][0]["pos"][sel], dtype=np.float64) / frame_box(tr, 0)
    path = [np.zeros((len(sel), 2))]
    for f in range(1, nf):
        box = frame_box(tr, f)
        p = np.asarray(tr["frames"][f]["pos"][sel], dtype=np.float64) / box
        d = p - prev
        d -= np.round(d)
        d = d[:, :2] * box[:2]
        for t in (1, 2):
            d[leaf == t] -= d[leaf == t].mean(axis=0)
        path.append(path[-1] + d)
        prev = p
    path = np.array(path[nf // 2:])
    n = len(path)
    lags = np.arange(1, n // 2)
    msd = np.array([np.mean(np.sum((path[k:] - path[:-k]) ** 2, axis=2)) for k in lags])
    t = lags * meta["frame_every"] * dt
    slope, _ = np.polyfit(t[len(t) // 4:], msd[len(t) // 4:], 1)
    d_star = slope / 4
    rc = meta["rc_angstrom"]
    return dict(run=os.path.basename(run), n=len(sel), d_star=d_star, um2_s=d_star * (rc * 1e-10) ** 2 / (tau_ps * 1e-12) * 1e12)
