"""How strongly does the cation of the model bind to a phosphatidylserine membrane?

usage: python tools/ca_binding.py <run dir of a flat membrane> ...

The measurement (McLaughlin et al., J. Gen. Physiol. 77 (1981) 445) reads the intrinsic 1:1
association constant K from the charge that the water sees on the surface, with the theory of
Gouy, Chapman and Stern: a bound divalent ion turns a lipid of charge -1 into a complex of charge
+1, and K = theta / ((1 - theta) c(0)) with theta the bound ions per lipid and c(0) the
concentration of the free ion at the surface. The same reading is applied to the model:

  sigma(d)   charge per lipid of everything within the distance d outside the local plane of the
             phosphate beads (lipids and ions), from the frames of the second half of the run
  theta      (1 - sigma) / 2 for a divalent ion, 1 - sigma for a monovalent one
  c(0)       from the contact theorem, c(0) - c(mid water) = 2 pi l_B (sigma / area)^2 summed over
             the ions; with added salt the Grahame equation for the potential at the surface
  K          theta / ((1 - theta) c(0)) in l/mol

d is the open choice (the plane from which the layer counts as diffuse); K is given for several d.
Writes <run>/binding.json.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

NA = 6.02214e23
PLANES_NM = (0.0, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0)
GRID = 10


def stern(area_A2, l_b, z, k, c_mid=0.0):
    """Planar surface with one charge per lipid and its counter-ions of valence z (Gouy, Chapman, Stern):
    bound ions per lipid for the 1:1 association constant k (l/mol), the charge per lipid left for the
    diffuse layer, and the Gouy-Chapman length b (nm) of the bare surface. Beyond the surface the charge
    not yet compensated at the distance d is rest * (b / rest) / (b / rest + d)."""
    sig = 100.0 / area_A2
    b = 1 / (2 * np.pi * z * l_b * sig)
    lo, hi = 0.0, 1.0 / z - 1e-9
    for _ in range(80):
        th = 0.5 * (lo + hi)
        rest = 1 - z * th
        c0 = c_mid + 2 * np.pi * l_b * (sig * rest) ** 2 * 1e24 / NA
        lo, hi = (th, hi) if th / (1 - th) < k * c0 else (lo, th)
    return (th, 1 - z * th, b) if k > 0 else (0.0, 1.0, b)


def open_charge(rest, b, d):
    return rest * (b / rest) / (b / rest + d)


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = list(meta["types"])
    rc = meta["rc_angstrom"] / 10.0  # nm
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = np.array(names)[tr["types"]]
    cat = "CaW" if "CaW" in names else "NaW"
    z_cat = 2 if cat == "CaW" else 1
    i_p = np.nonzero(tn == "DMPN")[0]
    i_c = np.nonzero(tn == cat)[0]
    i_a = np.nonzero(tn == "ClW")[0]
    n_lip = len(i_p)
    frames = range(tr["nf"] // 2, tr["nf"])
    dmax = 12.0  # nm, histogram range outside the phosphate plane
    edges = np.linspace(-2.0, dmax, 281)
    h_c = np.zeros(len(edges) - 1)
    h_a = np.zeros(len(edges) - 1)
    inside = {d: [] for d in PLANES_NM}
    contact, coord, area, half_w = [], [], [], []
    for f in frames:
        pos = np.asarray(tr["frames"][f]["pos"], dtype=np.float64)
        box = frame_box(tr, f)
        p = pos[i_p]
        # membrane mid-plane (circular mean in z), then the phosphate plane of each leaflet on a grid
        ang = p[:, 2] / box[2] * 2 * np.pi
        zm = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) * box[2]) % box[2]
        rel = lambda z: (z - zm + 0.5 * box[2]) % box[2] - 0.5 * box[2]  # noqa: E731
        zp = rel(p[:, 2])
        cx = np.minimum((p[:, 0] % box[0] / box[0] * GRID).astype(int), GRID - 1)
        cy = np.minimum((p[:, 1] % box[1] / box[1] * GRID).astype(int), GRID - 1)
        plane = np.zeros((2, GRID, GRID))
        for s, sel in enumerate((zp > 0, zp < 0)):
            num = np.zeros((GRID, GRID))
            cnt = np.zeros((GRID, GRID))
            np.add.at(num, (cx[sel], cy[sel]), np.abs(zp[sel]))
            np.add.at(cnt, (cx[sel], cy[sel]), 1)
            plane[s] = np.where(cnt > 0, num / np.maximum(cnt, 1), np.abs(zp[sel]).mean())

        def outside(idx):
            q = pos[idx]
            z = rel(q[:, 2])
            gx = np.minimum((q[:, 0] % box[0] / box[0] * GRID).astype(int), GRID - 1)
            gy = np.minimum((q[:, 1] % box[1] / box[1] * GRID).astype(int), GRID - 1)
            return (np.abs(z) - plane[(z < 0).astype(int), gx, gy]) * rc

        d_c = outside(i_c)
        d_a = outside(i_a) if len(i_a) else np.zeros(0)
        h_c += np.histogram(d_c, edges)[0]
        h_a += np.histogram(d_a, edges)[0]
        for d in PLANES_NM:
            inside[d].append((-n_lip + z_cat * (d_c < d).sum() - (d_a < d).sum()) / n_lip)
        tree = cKDTree(p % box, boxsize=box)
        nb = tree.query_ball_point(pos[i_c] % box, 1.0, return_length=True)
        contact.append((nb > 0).mean())
        coord.append(nb[nb > 0].mean() if (nb > 0).any() else 0.0)
        area.append(box[0] * box[1] * rc * rc)
        half_w.append(0.5 * box[2] * rc - plane.mean() * rc)
    nf = len(frames)
    a_side = float(np.mean(area))  # nm^2 of one side
    a_lip = 2 * a_side / n_lip
    # concentrations in the middle of the water layer (the last nanometre before the periodic image)
    hw = float(np.mean(half_w))
    mids = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]
    vol_bin = 2 * a_side * width * 1e-24  # litres, both sides
    c_c = h_c / nf / vol_bin / NA
    c_a = h_a / nf / vol_bin / NA
    far = (mids > hw - 1.0) & (mids < hw)
    cb_c, cb_a = float(c_c[far].mean()), float(c_a[far].mean())
    t_k = 310.0
    eps = 74.2
    l_b = 1.602177e-19 ** 2 / (4 * np.pi * 8.854188e-12 * eps * 1.380649e-23 * t_k) * 1e9  # nm
    to_molar = 1e24 / NA  # nm^-3 -> mol/l
    out = dict(run=run, cation=cat, n_lipids=n_lip, area_per_lipid_A2=100 * a_lip, frames=nf, bjerrum_nm=l_b,
               contact_fraction=float(np.mean(contact)), phosphates_per_bound_ion=float(np.mean(coord)),
               c_mid_cation_M=cb_c, c_mid_anion_M=cb_a, water_half_width_nm=hw, planes=[])
    for d in PLANES_NM:
        sig = -float(np.mean(inside[d]))  # > 0: the surface still looks negative
        theta = (1 - sig) / 2 if z_cat == 2 else 1 - sig
        s_area = sig / a_lip  # e per nm^2
        rhs = 2 * np.pi * l_b * s_area ** 2 * to_molar  # mol/l
        if cb_a > 1e-4 and abs(sig) > 1e-6:
            # Grahame: sum_i c_i,mid (exp(-z_i phi) - 1) = 2 pi l_B sigma^2; phi < 0 at a negative surface
            g = lambda ph: cb_c * (np.exp(-z_cat * ph) - 1) + cb_a * (np.exp(ph) - 1) - rhs  # noqa: E731
            phi = brentq(g, -30, 0) if sig > 0 else brentq(g, 0, 30)
            c0 = cb_c * np.exp(-z_cat * phi)
        else:
            phi = float("nan")
            c0 = cb_c + rhs
        k = theta / ((1 - theta) * c0) if 0 < theta < 1 and c0 > 0 else float("nan")
        out["planes"].append(dict(d_nm=d, sigma_per_lipid=sig, theta=theta, c0_M=float(c0), K_per_M=float(k)))
    out["profile"] = dict(d_nm=mids.tolist(), cation_M=c_c.tolist(), anion_M=c_a.tolist())
    # charge per lipid that is not yet compensated within the distance d (positive: surface still negative)
    out["residual"] = dict(d_nm=edges[1:].tolist(), per_lipid=((n_lip - z_cat * np.cumsum(h_c) / nf + np.cumsum(h_a) / nf) / n_lip).tolist())
    json.dump(out, open(os.path.join(run, "binding.json"), "w"), indent=1)
    print("%s: %s, %.1f A^2 per lipid, %d frames; %.0f %% of the cations within r_c of a phosphate (%.2f phosphates each); "
          "mid water %.4f M cation, %.4f M anion" % (run, cat, 100 * a_lip, nf, 100 * out["contact_fraction"], out["phosphates_per_bound_ion"], cb_c, cb_a))
    for p in out["planes"]:
        print("   d = %.1f nm: residual charge %+.3f per lipid, theta %.3f, c(0) %.3f M, K = %.1f l/mol" % (
            p["d_nm"], -p["sigma_per_lipid"], p["theta"], p["c0_M"], p["K_per_M"]))


if __name__ == "__main__":
    for r in sys.argv[1:]:
        analyse(r.rstrip("/\\"))
