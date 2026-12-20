"""Potential step across a bilayer between two walls from the long-range sum with the local permittivity.

usage: python tools/eps_capacitance.py [--skip 0.3] [--until 1.0] [--wall 1.0] [--width 2.5] <run dir>[:<charge>] [...]

The charge of the water above the membrane (cations minus anions, in e) is read from x.json of the run
(`python tools/x_analysis.py imbalance <run dir>` first), mean over the samples used; the salt is placed
at random on both sides, so it is not the number given to --imbalance. `:<charge>` overrides it.

Reads potential.csv of runs with `--eps local --eps-profile N` (lateral mean of the potential of the
mesh along z, in kT/e, with the uniform field of the slab) and the box of summary.json. The potential
step is the mean over the water next to the upper wall minus the one next to the lower wall, each in
a window that starts `--wall` r_c from the wall and is `--width` r_c wide. The first `--skip` of the
samples is left out (and what follows `--until`); the error is the standard error of ten block means.
With more than one run: specific capacitance from the slope of the charge per area against the
potential step (least squares, with and without the run of no imbalance as the origin).
permittivity.csv gives the layers in series: 1 / C = (1 / eps0) integral dz (1 / eps(z) - 1 / eps_w),
the same estimate as tools/capacitance.py, here with the permittivity of the nodes of the mesh
averaged over the run (a membrane that moves or undulates is smeared out). The column `series` of
potential.csv is the same sum for every sample with the lateral mean of the faces of the mesh: the
field of a mesh whose permittivity does not vary laterally, an upper bound of its capacitance.
"""
import argparse
import json
import os

import numpy as np

E = 1.602176634e-19
KB = 1.380649e-23
EPS0 = 8.8541878128e-12


def charge(run, s0, s1):
    """Mean net charge above the membrane between the steps s0 and s1, and its first and last value."""
    d = json.load(open(os.path.join(run, "x.json"), encoding="utf-8"))
    q = np.array([[f["step"], f["q_up"]] for f in d["series"]])
    use = (q[:, 0] >= s0) & (q[:, 0] <= s1)
    return float(q[use, 1].mean()), int(q[0, 1]), int(q[-1, 1]), len(d["crossings"])


def read(run, skip, wall, width, until=1.0):
    meta = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    rc = meta["rc_angstrom"] * 1e-10
    box = meta.get("box_final", meta["box_dpd"])
    with open(os.path.join(run, "potential.csv"), encoding="utf-8") as fh:
        fh.readline()
        z = np.array([float(v) for v in fh.readline().split(",")[3:]])
        rows = np.array([[float(v) for v in ln.split(",")] for ln in fh if ln.strip()])
    rows = rows[: max(2, int(len(rows) * until))]
    step, e0, series, phi = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3:]
    n0 = int(len(step) * skip)
    lo = (z >= wall) & (z <= wall + width)
    hi = (z <= box[2] - wall) & (z >= box[2] - wall - width)
    dv = phi[n0:, hi].mean(axis=1) - phi[n0:, lo].mean(axis=1)
    nb = 10
    blocks = np.array([b.mean() for b in np.array_split(dv, nb)])
    mean_phi = phi[n0:].mean(axis=0)
    out = dict(run=run, rc=rc, box=box, steps=(step[n0], step[-1]), kt_e=KB * meta["temperature_k"] / E, dv=float(dv.mean()), dv_err=float(blocks.std(ddof=1) / np.sqrt(nb)),
               dv_sd=float(dv.std()), samples=len(dv), flat_lo=float(mean_phi[lo].std()), flat_hi=float(mean_phi[hi].std()), z=z, phi=mean_phi,
               half=(float(dv[: len(dv) // 2].mean()), float(dv[len(dv) // 2:].mean())), area=box[0] * box[1] * rc * rc,
               c_layers=float(EPS0 / (series[n0:].mean() * rc)) if series[n0:].mean() > 0 else float("inf"))
    p = os.path.join(run, "permittivity.csv")
    if os.path.exists(p):
        d = np.loadtxt(p, delimiter=",", skiprows=1)
        zz, en = d[:, 0], d[:, 1]
        eps_w = en[(zz >= wall) & (zz <= wall + width)].mean()
        inside = (zz > wall) & (zz < box[2] - wall)
        dz = (zz[1] - zz[0]) * rc
        out["eps_w"] = float(eps_w)
        out["eps_min"] = float(en[inside].min())
        out["c_series"] = float(EPS0 / ((1.0 / en[inside] - 1.0 / eps_w).sum() * dz))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--skip", type=float, default=0.3)
    ap.add_argument("--until", type=float, default=1.0)
    ap.add_argument("--wall", type=float, default=1.0)
    ap.add_argument("--width", type=float, default=2.5)
    ap.add_argument("--profile", action="store_true", help="print the mean potential along z")
    a = ap.parse_args()
    pts = []
    for item in a.runs:
        run, _, given = item.partition(":") if not os.path.isdir(item) else (item, "", "")
        r = read(run, a.skip, a.wall, a.width, a.until)
        if given:
            n, note = float(given), ""
        else:
            n, q0, q1, nx = charge(run, *r["steps"])
            note = " (net charge above %+d at the start, %+d at the end, %d crossings in the whole run)" % (q0, q1, nx)
        sigma = n * E / r["area"]                      # C / m^2
        v = r["dv"] * r["kt_e"]
        ve = r["dv_err"] * r["kt_e"]
        c = sigma / v * 100 if n and v != 0 else float("nan")  # uF / cm^2
        print("%s: charge %+.2f e%s on %.1f nm^2 (%.4f C/m^2); potential step %.3f +- %.3f kT/e = %.4f +- %.4f V (halves %.3f %.3f kT/e, sd of a sample %.2f, %d samples, plateaus flat to %.3f and %.3f kT/e)%s" % (
            run, n, note, r["area"] * 1e18, sigma, r["dv"], r["dv_err"], v, ve, r["half"][0], r["half"][1], r["dv_sd"], r["samples"], r["flat_lo"], r["flat_hi"],
            "; C = %.2f uF/cm^2 (%.2f to %.2f)" % (c, sigma / (v + ve) * 100, sigma / (v - ve) * 100) if abs(n) >= 1 else ""))
        print("   layers in series, lateral mean of the permittivity of each sample: %.2f uF/cm^2 (upper bound for the mesh)" % (r["c_layers"] * 100))
        if "c_series" in r:
            print("   mean permittivity of the nodes over the run: water %.1f, lowest lateral mean %.2f; layers in series: %.2f uF/cm^2" % (r["eps_w"], r["eps_min"], r["c_series"] * 100))
        if a.profile:
            for zz, pp in zip(r["z"], r["phi"]):
                print("   %7.3f %9.4f" % (zz, pp))
        pts.append((sigma, v, ve))
    if len(pts) > 1:
        s, v, ve = (np.array(x) for x in zip(*pts))
        # sigma = C v (+ offset): least squares
        c1 = (s * v).sum() / (v * v).sum()
        A = np.vstack([v, np.ones_like(v)]).T
        (c2, off), *_ = np.linalg.lstsq(A, s, rcond=None)
        print("slope: C = %.2f uF/cm^2 through the origin, %.2f uF/cm^2 with an offset (offset %.4f V)" % (c1 * 100, c2 * 100, -off / c2))


if __name__ == "__main__":
    main()
