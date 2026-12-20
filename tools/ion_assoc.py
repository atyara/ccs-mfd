"""Association constant of a cation with a single-bead anion in water (runs of `mfd electrolyte`).

usage: python tools/ion_assoc.py <run dir> [<run dir> ...]      (writes <run>/assoc.json, prints a table)

The measurement the model is compared with (Kutus, Wagner, Wagner, Hunger, J. Mol. Liq. 363 (2022)
119868, eq. 7) reads the constant of M + X <-> MX from the equilibrium concentrations,
K = [MX] c0 / ([M] [X]), and extrapolates log K to infinite dilution with an extended
Debye-Hueckel law. The same reading is applied to the model:

  MX      a cation with at least one anion within the distance R (default 1 r_c: the two beads touch)
  [M]     cations without such an anion, [X] the anions not counted in a pair
  K       [MX] / ([M] [X]) in l/mol at the ionic strength I of the run (pairs count with their net charge)
  K0      at infinite dilution with the Davies equation, log K0 = log K + A dz2 (sqrt(I) / (1 + sqrt(I)) - 0.3 I),
          dz2 = z_M^2 + z_X^2 - (z_M + z_X)^2

R is the open choice; K0 is given for 0.75, 1.0 and 1.25 r_c. The integral of the pair distribution,
4 pi int_0^R g r^2 dr, is printed next to it (the same number at low concentration).
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

NA = 6.02214e23
RADII = (0.75, 1.0, 1.25)
RMAX, NB = 4.0, 80


def davies_a(t_k):
    """Debye-Hueckel constant A (log10, molar scale) of water."""
    t = t_k - 273.15
    eps = 87.740 - 0.40008 * t + 9.398e-4 * t * t - 1.410e-6 * t ** 3
    return 1.8246e6 / (eps * t_k) ** 1.5


def analyse(run, skip=0.3):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    rc_nm = meta["rc_angstrom"] / 10
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    charge = dict(zip(meta["types"], meta.get("charges", [])))
    ions = np.nonzero(tr["tags"] == 10)[0]
    kinds = sorted(set(tn[ions]))
    z = {"CaW": 2, "NaW": 1, "ClW": -1}
    zc = [k for k in kinds if z.get(k, charge.get(k, -1)) > 0]
    assert len(zc) == 1 and len(kinds) == 2, f"{run}: expected one cation and one anion kind, got {kinds}"
    cat_name = zc[0]
    an_name = [k for k in kinds if k != cat_name][0]
    z_m = z.get(cat_name, 1)
    z_x = -1
    cat, an = ions[tn[ions] == cat_name], ions[tn[ions] == an_name]
    nf = len(tr["frames"])
    first = int(skip * nf)
    edges = np.linspace(0, RMAX, NB + 1)
    hist = np.zeros(NB)
    bound = {r: [] for r in RADII}
    multi = {r: [] for r in RADII}
    vol = []
    for f in range(first, nf):
        box = np.asarray(frame_box(tr, f), float)
        pos = np.mod(np.asarray(tr["frames"][f]["pos"], float), box)
        tree = cKDTree(pos[an], boxsize=box)
        d, _ = tree.query(pos[cat], k=min(8, len(an)), distance_upper_bound=RMAX)
        hist += np.histogram(d[np.isfinite(d)], edges)[0]
        for r in RADII:
            n = (d < r).sum(axis=1)
            bound[r].append((n > 0).sum())
            multi[r].append((n > 1).sum())
        vol.append(box.prod())
    v_rc = float(np.mean(vol))
    v_l = v_rc * rc_nm ** 3 * 1e-24
    mol = 1 / (NA * v_l)                                   # mol/l of one bead in the box
    shell = 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = hist / (nf - first) / (len(cat) * len(an) / v_rc * shell)
    t_k = meta.get("temperature_k", 298.0)
    a_dh = davies_a(t_k)
    dz2 = z_m ** 2 + z_x ** 2 - (z_m + z_x) ** 2
    out = {"run": run.replace("\\", "/"), "cation": cat_name, "anion": an_name, "n_cation": len(cat), "n_anion": len(an),
           "frames": nf - first, "c_cation_M": len(cat) * mol, "rc_nm": rc_nm, "temperature_k": t_k, "radii": [],
           "r": (0.5 * (edges[1:] + edges[:-1])).tolist(), "g": g.tolist()}
    for r in RADII:
        b = np.asarray(bound[r], float)
        # block error over ten blocks of frames
        blocks = [x.mean() for x in np.array_split(b, 10)]
        res = []
        for nb in (b.mean(), *blocks):
            m, x = (len(cat) - nb) * mol, (len(an) - nb) * mol
            ionic = 0.5 * (z_m ** 2 * m + x + (z_m + z_x) ** 2 * nb * mol)
            k = nb * mol / (m * x) if nb > 0 else 0.0
            s = np.sqrt(ionic)
            log_k0 = (np.log10(k) if k > 0 else -np.inf) + a_dh * dz2 * (s / (1 + s) - 0.3 * ionic)
            res.append((k, log_k0, ionic))
        k, log_k0, ionic = res[0]
        err = float(np.std([x[1] for x in res[1:] if np.isfinite(x[1])]) / np.sqrt(10))
        sel = edges[1:] <= r + 1e-9
        k_g = float((g[sel] * shell[sel]).sum() * rc_nm ** 3 * 1e-24 * NA)
        out["radii"].append({"R_rc": r, "bound_fraction": float(b.mean() / len(cat)), "two_anions_fraction": float(np.mean(multi[r]) / len(cat)),
                             "ionic_strength_M": float(ionic), "K_per_M": float(k), "log_K0": float(log_k0), "log_K0_err": err,
                             "K_from_g_per_M": k_g})
    json.dump(out, open(os.path.join(run, "assoc.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    print(f"{'run':28s} {'pair':12s} {'c/mM':>6s} " + " ".join(f"{'logK0(R=' + str(r) + ')':>18s}" for r in RADII) + f" {'bound(1.0)':>10s} {'K_g(1.0)':>9s}")
    for run in sys.argv[1:]:
        o = analyse(run)
        cells = " ".join(f"{x['log_K0']:10.2f} +- {x['log_K0_err']:4.2f}" for x in o["radii"])
        mid = o["radii"][1]
        print(f"{os.path.basename(run.rstrip('/')):28s} {o['cation'] + '-' + o['anion']:12s} {1000 * o['c_cation_M']:6.1f} {cells} {mid['bound_fraction']:10.3f} {mid['K_from_g_per_M']:9.2f}")
