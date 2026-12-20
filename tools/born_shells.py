"""Surroundings of the charged beads in a finished run, as the Born term with the local
permittivity sees them (src/born.rs): share of each fragment type in the two shells, the mean
permittivities and the energy per ion, also for other choices of what a charged neighbour counts as;
then the pair term (interaction of the charged beads with the mean of their permittivities in place
of water), split into pairs within one molecule and between molecules, per molecule. Molecules are
told apart by the bead index (the beads of a molecule are consecutive), charges are +-1.

    python tools/born_shells.py <run dir> <particle set with [Permittivity] and [Born radius]> [temperature K] [cloud width r_c]
"""
from math import erf
import json
import math
import struct
import sys

import numpy as np

PARENT = {"TriMeNH2P": "TriMeN", "TriMeNP": "TriMeN", "DMPN": "DMP", "HAcN": "HAc", "MeNH2P": "MeNH2"}
ION = {"TriMeNH2P": "TriMeNP"}


def sections(path):
    out, sec = {}, None
    for l in open(path, encoding="utf-8"):
        s = l.strip()
        if s.startswith("[/"):
            sec = None
        elif s.startswith("["):
            sec = s.strip("[]")
            out[sec] = {}
        elif sec in ("Permittivity", "Born radius") and s and not s.startswith("#"):
            f = s.split()
            out[sec][f[0]] = float(f[1])
    return out


def switch(u, uo=4.0, uc=16.0):
    """CHARMM switch in r^2 as in born.rs: full to 2 r_c, none beyond 4 r_c."""
    x = np.clip(u, uo, uc)
    return (uc - x) ** 2 * (uc + 2.0 * x - 3.0 * uo) / (uc - uo) ** 3


def main(run, set_path, t_k=310.0, sigma=0.5):
    meta = json.load(open(run + "/meta.json"))
    names, rc = meta["types"], meta["rc_angstrom"]
    with open(run + "/final.bin", "rb") as fh:
        assert fh.read(8) == b"MFDFIN01"
        n, = struct.unpack("<I", fh.read(4))
        fh.read(8)
        lbox = np.array(struct.unpack("<3f", fh.read(12)), dtype=np.float64)
        types = np.frombuffer(fh.read(n), dtype=np.uint8).astype(int)
        fh.read(n)
        pos = np.frombuffer(fh.read(12 * n), dtype=np.float32).reshape(n, 3).astype(np.float64)
    sec = sections(set_path)
    t = t_k - 273.15
    eps_w = 87.740 - 0.40008 * t + 9.398e-4 * t * t - 1.410e-6 * t ** 3
    eps = np.array([eps_w if nm == "H2O" else sec["Permittivity"][PARENT.get(nm, nm)] for nm in names])
    charged = [k for k, nm in enumerate(names) if nm in PARENT]
    lb0 = 167100.2 / t_k
    print("%s: %d beads, r_c = %.3f A, eps of water %.2f" % (run, n, rc, eps_w))
    # what a charged neighbour counts as
    variants = {"parent liquid": eps, "water": np.where(np.isin(np.arange(len(names)), charged), eps_w, eps), "left out": None}
    is_ion = np.isin(types, charged)
    s_eff = {}
    for ti in charged:
        r_a = sec["Born radius"][ION.get(names[ti], names[ti])]
        b, f = lb0 / (2.0 * r_a), 1.0 - r_a / rc
        ids = np.nonzero(types == ti)[0]
        w1t, w2t = np.zeros(len(names)), np.zeros(len(names))
        res = {k: [] for k in variants}
        for i in ids:
            d = pos - pos[i]
            d -= lbox * np.round(d / lbox)
            r2 = np.einsum("ij,ij->i", d, d)
            near = np.nonzero((r2 < 4.0) & (r2 > 0.0))[0]
            u, tj = r2[near], types[near]
            w1 = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
            w2 = np.where(u >= 1.0, 16.0 / 81.0 * ((u - 1.0) * (4.0 - u)) ** 2, 0.0)
            w1t += np.bincount(tj, weights=w1, minlength=len(names)) / w1.sum()
            w2t += np.bincount(tj, weights=w2, minlength=len(names)) / w2.sum()
            for k, e in variants.items():
                if e is None:
                    keep = ~is_ion[near]
                    e1 = (w1[keep] * eps[tj[keep]]).sum() / w1[keep].sum()
                    e2 = (w2[keep] * eps[tj[keep]]).sum() / w2[keep].sum()
                else:
                    e1, e2 = (w1 * e[tj]).sum() / w1.sum(), (w2 * e[tj]).sum() / w2.sum()
                res[k].append((e1, e2, b * f * (1.0 / e1 - 1.0 / eps_w), b * (1.0 - f) * (1.0 / e2 - 1.0 / eps_w)))
                if k == "parent liquid":
                    s_eff[i] = (f / e1 + (1.0 - f) / e2, b * f * (1.0 / e1 - 1.0 / eps_w) + b * (1.0 - f) * (1.0 / e2 - 1.0 / eps_w))
        print("\n%s: R = %.2f A, B = %.1f kT, share of shell 1 %.2f, %d beads" % (names[ti], r_a, b, f, len(ids)))
        print("  share of the weight   " + "".join("%11s" % nm for nm in names))
        print("  shell 1               " + "".join("%11.3f" % v for v in w1t / len(ids)))
        print("  shell 2               " + "".join("%11.3f" % v for v in w2t / len(ids)))
        print("  charged neighbours as    eps_1   eps_2   U_1 [kT]  U_2 [kT]  largest U")
        for k, v in res.items():
            v = np.array(v)
            print("  %-22s %7.1f %7.1f %9.2f %9.2f %9.1f" % (k, v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean(), v[:, 3].mean(), (v[:, 2] + v[:, 3]).max()))
    # pair term with the effective permittivities of the parent-liquid rule
    ions = np.array(sorted(s_eff))
    q = np.array([-1.0 if names[types[i]].endswith("N") else 1.0 for i in ions])
    s = np.array([s_eff[i][0] for i in ions])
    mol_size = (n - (types == names.index("H2O")).sum()) // max(1, len(ions) // 2)
    w = 1.0 / eps_w
    e_in, e_out, e_out_w, n_in = 0.0, 0.0, 0.0, 0
    for a in range(len(ions)):
        d = pos[ions[a + 1:]] - pos[ions[a]]
        d -= lbox * np.round(d / lbox)
        u = np.einsum("ij,ij->i", d, d)
        near = np.nonzero(u < 16.0)[0]
        r = np.sqrt(u[near])
        k = np.array([erf(x / (2.0 * sigma)) for x in r]) / r
        sj = s[a + 1 + near]
        sij = 2.0 * s[a] * sj / (s[a] + sj)
        e = q[a] * q[a + 1 + near] * lb0 / rc * (sij - w) * switch(u[near]) * k
        same = np.abs(ions[a + 1 + near] - ions[a]) < mol_size
        e_in += e[same].sum()
        n_in += same.sum()
        e_out += e[~same].sum()
        e_out_w += (q[a] * q[a + 1 + near] * lb0 / rc * w * k)[~same & (u[near] < 4.0)].sum()
    nmol = len(ions) / 2
    print("\npair term (cloud width %.2f r_c), %d pairs within a molecule found for %d molecules:" % (sigma, n_in, nmol))
    print("  within the molecule %8.2f kT per molecule" % (e_in / nmol))
    print("  between molecules   %8.2f kT per molecule (their Coulomb energy within 2 r_c in water: %.2f)" % (e_out / nmol, e_out_w / nmol))
    print("  Born energy         %8.2f kT per molecule" % (sum(v[1] for v in s_eff.values()) / nmol))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 310.0, float(sys.argv[4]) if len(sys.argv) > 4 else 0.5)
