"""Sigma profile (COSMO-SAC 2010, three profiles) from an ORCA C-PCM calculation.

Input: <name>.cpcm and <name>.cpcm_corr of an ORCA run with a conductor-like continuum
(`! BP86 def2-TZVP TightSCF CPCMC DEFGRID3 Opt`, `%cpcm epsilon 999999999 end`; the recipe of
the NIST reference implementation, github.com/usnistgov/COSMOSAC, profiles/ORCA_TEST).
Output: a .sigma file in the format tools/cosmo_aij.py reads.

The procedure is that of `profiles/to_sigma.py` of the NIST repository (Bell et al., J. Chem.
Theory Comput. 16 (2020) 2635) for ORCA input, averaging "Hsieh":
  * screening charge density of each surface segment from the corrected charges,
  * averaged over neighbouring segments (r_av^2 = 7.25 A^2 / pi, f_decay = 3.57),
  * split into non-hydrogen-bonding, OH and other hydrogen-bonding segments by the atom a
    segment belongs to (bonds from covalent radii) and the sign of its charge density,
  * binned on -0.025 ... 0.025 e/A^2 in steps of 0.001, hydrogen-bonding part weighted with
    1 - exp(-sigma^2 / (2 * 0.007^2)).

Ions can have charge densities beyond +-0.025 e/A^2, which the COSMO-SAC grid does not
cover. Such segments stop the conversion unless --clip is given; then they are put into the
outermost bin and their area is reported in the meta line.

    python -I tools/orca_sigma.py in.cpcm out.sigma [--name NAME] [--charge Q] [--clip]
    python -I tools/orca_sigma.py --compare a.sigma b.sigma
"""
import json
import math
import re
import sys

import numpy as np

BOHR = 0.52917721067
SIGMA = np.linspace(-0.025, 0.025, 51)
R_AV2 = 7.25 / math.pi     # A^2
F_DECAY = 3.57
SIGMA_0 = 0.007            # e/A^2, hydrogen-bonding probability
SYMBOL = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 30: "Zn", 35: "Br", 53: "I"}
# covalent radii in A (Cordero et al., Dalton Trans. 2008, 2832)
COVALENT = {"H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Zn": 1.22, "Br": 1.20, "I": 1.39}


def _number_before(text, label):
    m = re.search(r"^\s*([-+0-9.Ee]+)\s*#\s*" + re.escape(label) + r"\s*$", text, re.MULTILINE)
    if m is None:
        raise ValueError(f"no '{label}' line in the .cpcm file")
    return float(m.group(1))


def _rows(block, ncol, count):
    out = []
    for line in block.splitlines():
        f = line.split()
        if len(f) == ncol:
            try:
                out.append([float(x) for x in f])
            except ValueError:
                continue
            if len(out) == count:
                break
    if len(out) != count:
        raise ValueError(f"expected {count} rows of {ncol} numbers, found {len(out)}")
    return np.array(out)


def read_cpcm(path):
    with open(path, encoding="ascii", errors="replace") as fh:
        text = fh.read()
    if "# SURFACE POINTS (A.U.)" not in text or "# CARTESIAN COORDINATES (A.U.)" not in text:
        raise ValueError(f"{path} is not an ORCA .cpcm file")
    n_atoms = int(_number_before(text, "Number of atoms"))
    n_seg = int(_number_before(text, "Number of surface points"))
    area = _number_before(text, "Area") * BOHR ** 2
    volume = _number_before(text, "Volume") * BOHR ** 3
    atoms = _rows(text.split("# CARTESIAN COORDINATES (A.U.)", 1)[1].split("# SURFACE POINTS", 1)[0], 5, n_atoms)
    seg = _rows(text.split("# SURFACE POINTS (A.U.)", 1)[1], 10, n_seg)
    with open(path + "_corr", encoding="ascii", errors="replace") as fh:
        corr = fh.read()
    if "C-PCM corrected charges:" not in corr:
        raise ValueError(f"no corrected charges in {path}_corr")
    q = _rows(corr.split("C-PCM corrected charges:", 1)[1], 1, n_seg)[:, 0]
    symbols = []
    for z in atoms[:, 4].astype(int):
        if z not in SYMBOL:
            raise ValueError(f"element with atomic number {z} is not in the table of tools/orca_sigma.py")
        symbols.append(SYMBOL[z])
    return {
        "symbols": symbols,
        "z": atoms[:, 4].astype(int),
        "radii": atoms[:, 3] * BOHR,
        "xyz": atoms[:, :3] * BOHR,
        "seg_xyz": seg[:, :3] * BOHR,
        "seg_area": seg[:, 3] * BOHR ** 2,
        "seg_charge": q,
        "seg_atom": seg[:, 9].astype(int),
        "area": area,
        "volume": volume,
    }


def bonded(symbols, xyz):
    n = len(symbols)
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    if n == 2:
        return [[1], [0]]
    return [[j for j in range(n) if j != i and d[i, j] < 1.15 * (COVALENT[symbols[i]] + COVALENT[symbols[j]])] for i in range(n)]


def hb_classes(symbols, bonds):
    out = []
    for i, s in enumerate(symbols):
        nb = [symbols[j] for j in bonds[i]]
        if s in ("N", "F"):
            out.append("OT")
        elif s == "O":
            out.append("OH" if "H" in nb else "OT")
        elif s == "H":
            out.append("OH" if "O" in nb else "OT" if ("N" in nb or "F" in nb) else "NHB")
        else:
            out.append("NHB")
    return out


# COSMO-SAC-dsp (Hsieh, Lin, Vrabec, Fluid Phase Equilib. 367 (2014) 109), table 2: atomic
# dispersion parameters eps/k_B in K. The hybridisation is read from the number of bonded atoms,
# which reproduces the values in the profile files of the NIST implementation (amide and
# pyrrole nitrogen count as sp3, the hydrogen of -COOH takes the H(OH) value).
EPS_ATOM = {"C4": 115.7023, "C3": 117.4650, "C2": 66.0691, "O2": 95.6184, "O1": -11.0549,
            "N3": 15.4901, "N2": 84.6268, "N1": 109.6621, "F": 52.9318, "Cl": 104.2534,
            "H_OH": 19.3477, "H_NH": 141.1709, "H_W": 58.3301}


def dispersion(symbols, bonds):
    """(class, sum of the atomic parameters in K or None, number of atoms counted). Classes as in
    the NIST profile files: H2O, COOH, HB-DONOR-ACCEPTOR, HB-ACCEPTOR, NHB. Hydrogen on carbon
    is not counted (eq. 12 of the paper). None: an atom without a parameter (S, P, ...)."""
    water = sorted(symbols) == ["H", "H", "O"]
    total, n, known = 0.0, 0, True
    donor = acceptor = cooh = False
    for i, s in enumerate(symbols):
        nb = [symbols[j] for j in bonds[i]]
        key = None
        if s == "C":
            key = {4: "C4", 3: "C3", 2: "C2"}.get(len(nb))
            if len(nb) == 3:
                oxy = [j for j in bonds[i] if symbols[j] == "O"]
                if any(len(bonds[j]) == 1 for j in oxy) and any(len(bonds[j]) == 2 and "H" in [symbols[k] for k in bonds[j]] for j in oxy):
                    cooh = True
        elif s == "O":
            key = "O2" if len(nb) >= 2 else "O1"
            acceptor = True
        elif s == "N":
            key = {1: "N1", 2: "N2"}.get(len(nb), "N3")
            acceptor = True
        elif s in ("F", "Cl"):
            key = s
            acceptor = acceptor or s == "F"
        elif s == "H":
            if "O" in nb:
                key, donor = ("H_W" if water else "H_OH"), True
            elif "N" in nb:
                key, donor = "H_NH", True
            elif "F" in nb:
                donor, known = True, False
            else:
                continue
        if key is None:
            known = False
            continue
        total += EPS_ATOM[key]
        n += 1
    flag = "H2O" if water else "COOH" if cooh else "HB-DONOR-ACCEPTOR" if donor else "HB-ACCEPTOR" if acceptor else "NHB"
    return flag, (total if known and n else None), n


def bin_profile(sigma, area, clip):
    p = np.zeros(51)
    clipped = 0.0
    for s, a in zip(sigma, area):
        if s < SIGMA[0] or s > SIGMA[-1]:
            if not clip:
                raise ValueError(f"charge density {s:.4f} e/A^2 is outside the grid (+-0.025); ions need --clip")
            clipped += a
            s = min(max(s, SIGMA[0]), SIGMA[-1])
        left = min(int((s - SIGMA[0]) / 0.001), 49)
        w = (SIGMA[left + 1] - s) / 0.001
        p[left] += a * w
        p[left + 1] += a * (1.0 - w)
    return p, clipped


def convert(path, clip=False):
    return profile(read_cpcm(path), clip)


def profile(c, clip=False, source="ORCA C-PCM, tools/orca_sigma.py"):
    """Sigma profile from the surface segments of a conductor calculation. `c`: symbols and xyz
    (A) of the atoms; seg_xyz (A), seg_area (A^2), seg_charge (e) and seg_atom (index) of the
    segments; area (A^2) and volume (A^3) of the cavity. Any program that gives these will do."""
    area = c["seg_area"]
    keep = area > 0.0
    sigma = np.zeros_like(area)
    sigma[keep] = c["seg_charge"][keep] / area[keep]
    rn2 = area / math.pi
    d2 = np.sum((c["seg_xyz"][:, None, :] - c["seg_xyz"][None, :, :]) ** 2, axis=2)
    w = np.exp(-F_DECAY * d2 / (rn2[None, :] + R_AV2)) * rn2[None, :] * R_AV2 / (rn2[None, :] + R_AV2)
    sigma_av = (w @ sigma) / w.sum(axis=1)
    bonds = bonded(c["symbols"], c["xyz"])
    for i, b in enumerate(bonds):
        if not b and len(bonds) > 1:
            raise ValueError(f"atom {i + 1} ({c['symbols'][i]}) has no bond: the geometry fell apart")
    cls = hb_classes(c["symbols"], bonds)
    sym = np.array(c["symbols"])[c["seg_atom"]]
    scl = np.array(cls)[c["seg_atom"]]
    m_oh = ((sym == "O") & (sigma_av > 0) & (scl == "OH")) | ((sym == "H") & (sigma_av < 0) & (scl == "OH"))
    m_ot = (np.isin(sym, ["O", "N", "F"]) & (sigma_av > 0) & (scl == "OT")) | ((sym == "H") & (sigma_av < 0) & (scl == "OT"))
    m_nhb = ~(m_oh | m_ot)
    parts, clipped = [], 0.0
    for m in (m_nhb, m_oh, m_ot):
        p, cl = bin_profile(sigma_av[m], area[m], clip)
        parts.append(p)
        clipped += cl
    p_hb = 1.0 - np.exp(-SIGMA ** 2 / (2 * SIGMA_0 ** 2))
    nhb = parts[0] + (parts[1] + parts[2]) * (1.0 - p_hb)
    profile = np.concatenate([nhb, parts[1] * p_hb, parts[2] * p_hb])
    meta = {
        "name": "?",
        "area [A^2]": c["area"],
        "volume [A^3]": c["volume"],
        "r_av [A]": math.sqrt(R_AV2),
        "f_decay": F_DECAY,
        "sigma_hb [e/A^2]": 0.0084,
        "averaging": "Hsieh",
        "source": source,
        "atoms": "".join(c["symbols"]),
        "screening charge [e]": float(c["seg_charge"].sum()),
        "segment area [A^2]": float(area.sum()),
        "sigma range [e/A^2]": [float(sigma_av.min()), float(sigma_av.max())],
        "clipped area [A^2]": clipped,
    }
    flag, total, n = dispersion(c["symbols"], bonds)
    meta["disp. flag"] = flag
    meta["disp. e/kB [K]"] = None if total is None else total / n
    meta["disp. sum [K]"], meta["disp. atoms"] = total, n
    return meta, profile


def write_sigma(path, meta, profile):
    out = ["# meta: " + json.dumps(meta), "# Rows are given as: sigma [e/A^2] followed by a space, then psigmaA [A^2]",
           "# In the case of three sigma profiles, the order is NHB, OH, then OT"]
    for k, v in enumerate(profile):
        out.append("%0.3f %17.14e" % (SIGMA[k % 51], v))
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


def read_sigma(path):
    with open(path, encoding="ascii", errors="replace") as fh:
        lines = fh.read().splitlines()
    meta = json.loads(lines[0].split("meta:", 1)[1])
    vals = np.array([float(l.split()[1]) for l in lines[1:] if l.strip() and not l.startswith("#")])
    return meta, vals


def main(argv):
    if len(argv) == 3 and argv[0] == "--compare":
        (ma, a), (mb, b) = read_sigma(argv[1]), read_sigma(argv[2])
        print("area %.4f / %.4f A^2, volume %.4f / %.4f A^3" % (ma["area [A^2]"], mb["area [A^2]"], ma["volume [A^3]"], mb["volume [A^3]"]))
        print("profile: largest difference %.3e A^2, sum of differences %.3e A^2 (total %.2f A^2)" % (np.max(np.abs(a - b)), np.sum(np.abs(a - b)), a.sum()))
        for k, nm in enumerate(("NHB", "OH", "OT")):
            print("  %-3s area %.3f / %.3f A^2" % (nm, a[51 * k:51 * k + 51].sum(), b[51 * k:51 * k + 51].sum()))
        return
    args = list(argv)
    clip = "--clip" in args
    if clip:
        args.remove("--clip")
    opts = {}
    for key in ("--name", "--charge"):
        if key in args:
            k = args.index(key)
            opts[key] = args[k + 1]
            del args[k:k + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    meta, profile = convert(args[0], clip)
    meta["name"] = opts.get("--name", "?")
    if "--charge" in opts:
        q = float(opts["--charge"])
        meta["charge [e]"] = q
        if abs(meta["screening charge [e]"] + q) > 0.05:
            sys.exit("screening charge %.3f e does not balance a molecular charge of %+g" % (meta["screening charge [e]"], q))
    write_sigma(args[1], meta, profile)
    lo, hi = meta["sigma range [e/A^2]"]
    print("%s: area %.2f A^2, volume %.2f A^3, sigma %.4f ... %.4f e/A^2, screening charge %+.3f e%s" % (
        meta["name"], meta["area [A^2]"], meta["volume [A^3]"], lo, hi, meta["screening charge [e]"],
        ", clipped %.2f A^2" % meta["clipped area [A^2]"] if meta["clipped area [A^2]"] else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
