"""Water and lipid diffusion of planar membrane runs (pair friction series).

usage: python tools/friction_analysis.py <run dir> ...   -> friction.json in every run dir
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import diffusion  # noqa: E402


def log_values(run):
    d, n = os.path.split(run.rstrip("/\\"))
    out = {}
    p = os.path.join(d, "log_" + n + ".txt")
    if not os.path.exists(p):
        return out
    t = open(p, encoding="utf-8", errors="replace").read()
    m = re.search(r"hydrophobic \(FWHM tails\) ([\d.]+), total \(head flanks\) ([\d.]+), head-head ([\d.]+)", t)
    if m:
        out.update(chain=float(m.group(1)), total=float(m.group(2)), hh=float(m.group(3)))
    m = re.search(r"per leaflet = ([\d.]+) A\^2", t)
    if m:
        out["area"] = float(m.group(1))
    m = re.search(r"pair friction: water-water ([\d.]+), solute-water ([\d.]+), solute-solute ([\d.]+)", t)
    if m:
        out.update(g_ww=float(m.group(1)), g_sw=float(m.group(2)), g_ss=float(m.group(3)))
    m = re.search(r"dt = ([\d.]+)", t)
    out["dt"] = float(m.group(1)) if m else 0.04
    ts = [float(x) for x in re.findall(r"T = ([\d.]+)", t)]
    if ts:
        out["temp"] = float(np.mean(ts[len(ts) // 2:]))
    m = re.search(r"transmembrane exchange: (\d+) lipids", t)
    if m:
        out["flips"] = int(m.group(1))
    return out


def analyse(run, t_k=310.15):
    r = log_values(run)
    w = diffusion.analyse(run, r["dt"], t_k)
    lat = diffusion.lateral(run, r["dt"], w["tau_ps"])
    r.update(run=os.path.basename(run), d_water=w["d_star"], tau_ps=w["tau_ps"], step_ps=w["step_ps"], d_lip=lat["d_star"], d_lip_um2s=lat["um2_s"])
    json.dump(r, open(os.path.join(run, "friction.json"), "w"))
    return r


if __name__ == "__main__":
    for run in sys.argv[1:]:
        r = analyse(run)
        print("%-12s gamma_ss %5s: D_water %.4f, tau %.1f ps, D_lipid %.5f r_c^2/tau = %.1f um^2/s; T %.4f, area %.1f A^2, chain %.1f A, head-head %.1f A, flips %s" % (
            r["run"], r.get("g_ss", "-"), r["d_water"], r["tau_ps"], r["d_lip"], r["d_lip_um2s"], r.get("temp", float("nan")), r.get("area", float("nan")), r.get("chain", float("nan")), r.get("hh", float("nan")), r.get("flips", "-")))
