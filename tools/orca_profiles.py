"""Sigma profiles of all fragments of the particle set from ORCA calculations.

Every molecule (the 24 uncharged fragments of AA_V01, the 9 charged ones and a few molecules for
checks) gets a geometry optimisation in a perfect conductor at the level the COSMO-SAC profile
databases use (BP86, triple-zeta basis). tools/orca_sigma.py turns the screening charges into a
profile file <profile dir>/<fragment>.sigma, which tools/cosmo_aij.py reads.

Cavity. COSMO-SAC 2010 was fitted with profiles from DMol3, whose cavity uses the radii Klamt
optimised for COSMO (H 1.30, C 2.00, N 1.83, O 1.72, S 2.16 A; P 2.12 A = 1.17 x Bondi). ORCA's
default is 1.2 x Bondi (O 1.82 A); with it ethanol comes out too little polar (ln gamma_inf in
water 3.0 instead of 2.0 with the database profile, measured 1.3). The inputs therefore set the
COSMO radii, and `run` checks in the ORCA output that they were used.

    python tools/orca_profiles.py inputs  [--work runs/orca] [--force]        (needs rdkit)
    python tools/orca_profiles.py run     [--work runs/orca] [--profiles data/cosmo_orca]
                                          [--orca C:/path/orca.exe] [--jobs 8] [--only EtOH,H2O]
    python tools/orca_profiles.py collect [--work runs/orca] [--profiles data/cosmo_orca]
    python -I tools/orca_profiles.py compare data/cosmo_orca data/cosmo_ud
"""
import glob
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orca_sigma  # noqa: E402

# fragment -> (SMILES, charge, molecule)
MOLECULES = {
    # uncharged fragments of AA_V01
    "AcNH2": ("CC(N)=O", 0, "acetamide"),
    "HAc": ("CC(O)=O", 0, "acetic acid"),
    "Ph": ("c1ccccc1", 0, "benzene"),
    "Bu": ("CCCC", 0, "n-butane"),
    "CisButene": ("C/C=C\\C", 0, "cis-2-butene"),
    "DMP": ("COP(=O)(O)OC", 0, "dimethyl phosphate"),
    "Et": ("CC", 0, "ethane"),
    "EtOH": ("CCO", 0, "ethanol"),
    "EtNH2": ("CCN", 0, "ethylamine"),
    "Guanidine": ("NC(N)=N", 0, "guanidine"),
    "Imidazole": ("c1c[nH]cn1", 0, "imidazole"),
    "Me": ("C", 0, "methane"),
    "MeSH": ("CS", 0, "methanethiol"),
    "MeOH": ("CO", 0, "methanol"),
    "MeAcNH": ("CC(=O)NC", 0, "N-methylacetamide"),
    "MeAc": ("CC(=O)OC", 0, "methyl acetate"),
    "MeNH2": ("CN", 0, "methylamine"),
    "PhOH": ("Oc1ccccc1", 0, "phenol"),
    "Pr": ("CCC", 0, "propane"),
    "PrOH": ("CCCO", 0, "1-propanol"),
    "Pyrrole": ("c1cc[nH]c1", 0, "pyrrole"),
    "Azolid": ("C1CCNC1", 0, "pyrrolidine"),
    "H2O": ("O", 0, "water"),
    "TriMeN": ("CN(C)C", 0, "trimethylamine"),
    # charged fragments of AA_V01
    "HAcN": ("CC(=O)[O-]", -1, "acetate"),
    "DMPN": ("COP(=O)([O-])OC", -1, "dimethyl phosphate anion"),
    "GuanidineP": ("NC(N)=[NH2+]", 1, "guanidinium"),
    "ImidazoleP": ("c1c[nH]c[nH+]1", 1, "imidazolium"),
    "MeNH2P": ("C[NH3+]", 1, "methylammonium"),
    "PhOHN": ("[O-]c1ccccc1", -1, "phenolate"),
    "MeSHN": ("C[S-]", -1, "methanethiolate"),
    "AzolidP": ("C1CC[NH2+]C1", 1, "pyrrolidinium"),
    "TriMeNP": ("C[NH+](C)C", 1, "trimethylammonium"),
    # checks and alternatives
    "TetraMeNP": ("C[N+](C)(C)C", 1, "tetramethylammonium (the choline nitrogen has no N-H)"),
    "Hexane": ("CCCCCC", 0, "n-hexane"),
    "Octanol": ("CCCCCCCCO", 0, "1-octanol"),
    "DME": ("COC", 0, "dimethyl ether"),
    "NMeImidazole": ("Cn1ccnc1", 0, "N-methylimidazole"),
    "Pyrazole": ("c1cn[nH]c1", 0, "pyrazole"),
    # ethylene oxide unit -CH2-CH2-O- as the difference diglyme - 1,2-dimethoxyethane (2026-12-10)
    "DMOE": ("COCCOC", 0, "1,2-dimethoxyethane"),
    "Diglyme": ("COCCOCCOC", 0, "diglyme"),
    # the same two with every O-C-C-O gauche and every C-O-C-C trans (start geometries
    # runs/pyscf/*_tgt_start.xyz): the conformation of the ethylene oxide chain in water and in the crystal
    "DMOEg": ("COCCOC", 0, "1,2-dimethoxyethane, tgt"),
    "Diglymeg": ("COCCOCCOC", 0, "diglyme, tgt-tgt"),
    # serine part of the phosphatidylserine head as one fragment: C-alpha with -NH3+ and -COO-
    # (the C-beta is a methyl group of the dimethyl phosphate bead); partial molar volume of
    # glycine in water 43.3 cm^3/mol = 72 A^3, one bead
    "GlyZ": ("[NH3+]CC(=O)[O-]", 0, "glycine zwitterion"),
    # small ethers, only to check the ether-water values against measured activity coefficients
    "Et2O": ("CCOCC", 0, "diethyl ether"),
    "THF": ("C1CCOC1", 0, "tetrahydrofuran"),
    "Dioxane": ("C1COCCO1", 0, "1,4-dioxane"),
    "MTBE": ("COC(C)(C)C", 0, "methyl tert-butyl ether"),
    # check and anchor molecules: measured limiting activity coefficients in water
    "Hexene1": ("C=CCCCC", 0, "1-hexene"),
    "Toluene": ("Cc1ccccc1", 0, "toluene"),
    # side-chain analogs with a measured distribution between water and cyclohexane (Wolfenden et al.
    # 2015), and cyclohexane itself (2026-12-14)
    "Cyclohexane": ("C1CCCCC1", 0, "cyclohexane"),
    "BuNH2": ("CCCCN", 0, "n-butylamine"),
    "pCresol": ("Cc1ccc(O)cc1", 0, "4-methylphenol"),
    "MeImidazole4": ("Cc1c[nH]cn1", 0, "4-methylimidazole"),
    "PrGuanidine": ("CCCN=C(N)N", 0, "n-propylguanidine"),
    "MeIndole3": ("Cc1c[nH]c2ccccc12", 0, "3-methylindole"),
    "Propionamide": ("CCC(N)=O", 0, "propionamide"),
    "PropionicAcid": ("CCC(O)=O", 0, "propionic acid"),
    "EtSMe": ("CCSC", 0, "ethyl methyl sulfide"),
    "Isobutane": ("CC(C)C", 0, "isobutane"),
}
# cavity radii in A by atomic number (Klamt's COSMO radii, as in the DMol3 profile databases)
RADII = {1: 1.30, 6: 2.00, 7: 1.83, 8: 1.72, 15: 2.12, 16: 2.16}

INPUT = """# {name}: {molecule} ({smiles}), charge {charge}
# conductor-like screening for a COSMO-SAC sigma profile, written by tools/orca_profiles.py
! BP86 def2-TZVP TightSCF CPCMC DEFGRID3 Opt

%maxcore 1500

%scf
   MaxIter 200
end

%geom
   MaxIter 200
end

%cpcm
   epsilon 999999999
   scale_gauss 1.0
{radii}
end

* xyz {charge} 1
{xyz}
*
"""


def option(args, name, default):
    if name in args:
        k = args.index(name)
        v = args[k + 1]
        del args[k:k + 2]
        return v
    return default


def flag(args, name):
    if name in args:
        args.remove(name)
        return True
    return False


def geometry(smiles, charge, name=None):
    """Use the stored gauche starts for the EO profiles, otherwise the lowest of 20 conformers."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if Chem.GetFormalCharge(mol) != charge:
        raise ValueError(f"{smiles}: formal charge {Chem.GetFormalCharge(mol)}, expected {charge}")
    if name in ("DMOEg", "Diglymeg"):
        # The SMILES alone would give exactly the same geometry as DMOE or Diglyme.
        path = os.path.join(os.path.dirname(__file__), "..", "runs", "pyscf", name + "_tgt_start.xyz")
        start = Chem.MolFromXYZFile(path)
        if start is None or [a.GetSymbol() for a in start.GetAtoms()] != [a.GetSymbol() for a in mol.GetAtoms()]:
            raise ValueError(f"{name}: invalid start geometry in {path}")
        pos = start.GetConformer().GetPositions()
        return [(a.GetSymbol(), a.GetAtomicNum(), *pos[k]) for k, a in enumerate(start.GetAtoms())]
    ids = list(AllChem.EmbedMultipleConfs(mol, 20, randomSeed=20261209))
    if not ids:
        raise ValueError(f"{smiles}: no 3D geometry")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    else:
        res = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000)
    best = min(range(len(ids)), key=lambda k: res[k][1])
    pos = mol.GetConformer(ids[best]).GetPositions()
    return [(a.GetSymbol(), a.GetAtomicNum(), *pos[k]) for k, a in enumerate(mol.GetAtoms())]


def cmd_inputs(args):
    work = option(args, "--work", "runs/orca")
    force = flag(args, "--force")
    made = 0
    for name, (smiles, charge, molecule) in MOLECULES.items():
        d = os.path.join(work, name)
        path = os.path.join(d, name + ".inp")
        if os.path.exists(path) and not force:
            continue
        atoms = geometry(smiles, charge, name)
        missing = sorted({z for _, z, *_ in atoms} - set(RADII))
        if missing:
            sys.exit(f"{name}: no cavity radius for atomic number(s) {missing}")
        radii = "\n".join("   radius[%d] %.2f" % (z, RADII[z]) for z in sorted({z for _, z, *_ in atoms}))
        xyz = "\n".join("%-2s %12.6f %12.6f %12.6f" % (s, x, y, z) for s, _, x, y, z in atoms)
        os.makedirs(d, exist_ok=True)
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(INPUT.format(name=name, molecule=molecule, smiles=smiles, charge=charge, radii=radii, xyz=xyz))
        made += 1
        print("  %-13s %-26s %2d atoms, charge %+d" % (name, molecule.split(" (")[0], len(atoms), charge))
    print("%d inputs written to %s (%d molecules in the table)" % (made, work, len(MOLECULES)))


def find_orca():
    hit = shutil.which("orca.exe") or shutil.which("orca")
    if hit and os.path.basename(os.path.dirname(hit)).lower() != "scripts":   # not the plotly/GNOME tools of that name
        return hit
    home = os.path.expanduser("~")
    for pat in ("C:/ORCA*/orca.exe", "C:/ORCA*/*/orca.exe", "C:/Program Files/ORCA*/orca.exe", "C:/Program Files/ORCA*/*/orca.exe",
                home + "/ORCA*/orca.exe", home + "/ORCA*/*/orca.exe", home + "/Downloads/ORCA*/orca.exe", home + "/Downloads/ORCA*/*/orca.exe"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


def finished(work, name):
    """'done', 'failed' or 'open' from the ORCA output of a molecule."""
    out = os.path.join(work, name, name + ".out")
    if not os.path.exists(out):
        return "open"
    with open(out, encoding="ascii", errors="replace") as fh:
        text = fh.read()
    if "ORCA TERMINATED NORMALLY" not in text:
        return "failed"
    if "THE OPTIMIZATION HAS CONVERGED" not in text:
        return "failed"
    if not (os.path.exists(os.path.join(work, name, name + ".cpcm")) and os.path.exists(os.path.join(work, name, name + ".cpcm_corr"))):
        return "failed"
    return "done"


def run_one(orca, work, name):
    d = os.path.join(work, name)
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with open(os.path.join(d, name + ".out"), "w", encoding="ascii", errors="replace") as fh:
        subprocess.run([orca, name + ".inp"], cwd=d, stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
    return name, finished(work, name), time.time() - t0


def cmd_run(args):
    work = option(args, "--work", "runs/orca")
    profiles = option(args, "--profiles", "data/cosmo_orca")
    orca = option(args, "--orca", None) or find_orca()
    jobs = int(option(args, "--jobs", max(1, min(8, (os.cpu_count() or 2) // 4))))
    only = option(args, "--only", None)
    names = only.split(",") if only else list(MOLECULES)
    if not orca or not os.path.exists(orca):
        sys.exit("ORCA not found; pass --orca with the full path of orca.exe")
    orca = os.path.abspath(orca)
    todo = []
    for n in names:
        if not os.path.exists(os.path.join(work, n, n + ".inp")):
            sys.exit(f"no input for {n}; run 'inputs' first")
        if finished(work, n) != "done":
            todo.append(n)
    # large molecules first, so the pool does not end on one long job
    todo.sort(key=lambda n: -os.path.getsize(os.path.join(work, n, n + ".inp")))
    print("%s\n%d of %d molecules to compute, %d at a time" % (orca, len(todo), len(names), jobs), flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, state, dt in pool.map(lambda n: run_one(orca, work, n), todo):
            print("  %-13s %-6s %6.0f s" % (name, state, dt), flush=True)
    print("ORCA runs took %.0f s" % (time.time() - t0), flush=True)
    collect(work, profiles, names)


def collect(work, profiles, names):
    os.makedirs(profiles, exist_ok=True)
    ok, bad = 0, []
    for name in names:
        smiles, charge, molecule = MOLECULES[name]
        state = finished(work, name)
        if state != "done":
            bad.append("%s (%s)" % (name, state))
            continue
        cpcm = os.path.join(work, name, name + ".cpcm")
        try:
            raw = orca_sigma.read_cpcm(cpcm)
            for z, r in zip(raw["z"], raw["radii"]):
                if abs(r - RADII[int(z)]) > 0.005:
                    raise ValueError("cavity radius %.3f A for atomic number %d, input asked for %.2f" % (r, z, RADII[int(z)]))
            meta, profile = orca_sigma.convert(cpcm, clip=charge != 0)
            if abs(meta["screening charge [e]"] + charge) > 0.05:
                raise ValueError("screening charge %+.3f e does not balance the charge %+d" % (meta["screening charge [e]"], charge))
        except (ValueError, OSError) as err:
            bad.append("%s (%s)" % (name, err))
            continue
        meta.update({"name": molecule, "fragment": name, "smiles": smiles, "charge [e]": charge,
                     "method": "ORCA, BP86/def2-TZVP, conductor, COSMO radii"})
        orca_sigma.write_sigma(os.path.join(profiles, name + ".sigma"), meta, profile)
        lo, hi = meta["sigma range [e/A^2]"]
        print("  %-13s area %7.2f A^2  sigma %+.4f ... %+.4f%s" % (name, meta["area [A^2]"], lo, hi,
              "   %.1f A^2 beyond the grid" % meta["clipped area [A^2]"] if meta["clipped area [A^2]"] else ""))
        ok += 1
    print("%d profiles in %s" % (ok, profiles))
    if bad:
        print("not converted: " + "; ".join(bad))


def cmd_collect(args):
    work = option(args, "--work", "runs/orca")
    profiles = option(args, "--profiles", "data/cosmo_orca")
    collect(work, profiles, list(MOLECULES))


def cmd_compare(args):
    """a_ij from the profiles of two directories for the uncharged molecules both have."""
    import numpy as np
    import cosmo_aij as c
    t, vb = 310.0, 68.8
    table = {**c.FRAGMENTS, **c.EXTRA}
    a, b = c.load(args[0], table), c.load(args[1], table)
    common = [n for n in table if n in a and n in b]
    md = c.Model(t)
    na, nb = c.segments_per_bead(a, vb)[0], c.segments_per_bead(b, vb)[0]
    print("%d molecules in both; segments per bead (%.1f A^3): %.2f / %.2f" % (len(common), vb, na, nb))
    print("%-13s %9s %9s   a(.,H2O) at %.0f K" % ("", "area", "area", t))
    for n in common:
        wa = c.a_from_chi(md.chi_bead(a[n], a["H2O"], na), t) if n != "H2O" else c.A_II
        wb = c.a_from_chi(md.chi_bead(b[n], b["H2O"], nb), t) if n != "H2O" else c.A_II
        print("  %-11s %9.2f %9.2f   %6.2f %6.2f  %+5.2f" % (n, a[n].area, b[n].area, wa, wb, wa - wb))
    d = []
    for i, p in enumerate(common):
        for q in common[i + 1:]:
            d.append((c.a_from_chi(md.chi_bead(a[p], a[q], na), t) - c.a_from_chi(md.chi_bead(b[p], b[q], nb), t), p, q))
    v = np.array([x[0] for x in d])
    print("all %d pairs: mean difference %+.2f, rms %.2f, largest %.2f" % (len(v), v.mean(), np.sqrt((v ** 2).mean()), np.abs(v).max()))
    for dv, p, q in sorted(d, key=lambda x: -abs(x[0]))[:8]:
        print("  %-11s %-11s %+6.2f" % (p, q, dv))
    md2 = c.Model(298.15)
    print("ln gamma_inf at 298 K (first / second directory / measured)")
    for s, w, exp in [("EtOH", "H2O", 1.33), ("MeOH", "H2O", 0.50), ("PrOH", "H2O", 2.6), ("MeAc", "H2O", 3.1), ("PhOH", "H2O", 4.0),
                      ("Ph", "H2O", 7.8), ("Bu", "H2O", 9.9), ("Hexane", "H2O", 13.1), ("Octanol", "H2O", 9.4)]:
        if s in common and w in common:
            print("  %-8s in %-5s %6.2f %6.2f %6.2f" % (s, w, md2.ln_gamma_inf(a[s], a[w])[0], md2.ln_gamma_inf(b[s], b[w])[0], exp))


if __name__ == "__main__":
    cmds = {"inputs": cmd_inputs, "run": cmd_run, "collect": cmd_collect, "compare": cmd_compare}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
