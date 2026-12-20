"""Sigma profiles of all fragments of the particle set with PySCF (no licence, pip install pyscf).

Per molecule: start geometry from the SMILES (rdkit), geometry optimisation and screening
charges in a perfect conductor at BP86/def2-TZVP (the level of the COSMO-SAC profile databases),
outlying-charge correction, then the sigma profile with tools/orca_sigma.py. The molecule table
and the cavity radii are those of tools/orca_profiles.py.

    python tools/pyscf_profiles.py one  NAME [--work runs/pyscf] [--profiles data/cosmo_pyscf]
                                        [--radii cosmo|bondi] [--xyz FILE] [--no-opt]
    python tools/pyscf_profiles.py run  [--work runs/pyscf] [--profiles data/cosmo_pyscf]
                                        [--jobs 6] [--threads 4] [--only A,B] [--radii cosmo]
    python tools/pyscf_profiles.py collect [--work runs/pyscf] [--profiles data/cosmo_pyscf]

`one` computes in this process (threads: OMP_NUM_THREADS); `run` starts one process per molecule.
The raw surface (segments, charges, geometry) is kept in <work>/<NAME>.npz, so the profiles can
be rebuilt with `collect` without a new calculation.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orca_sigma  # noqa: E402
from orca_profiles import MOLECULES, RADII, geometry, option, flag  # noqa: E402

BOHR = 0.52917721067
GTOL = 1.0e-3      # Eh/Bohr, largest gradient component at convergence
METHOD = "PySCF, BP86/def2-TZVP (density fitting), conductor, outlying-charge correction"


def radii_table(kind):
    from pyscf.solvent import pcm
    table = 1.2 * pcm.modified_Bondi.copy()          # PySCF's (and ORCA's) default, in Bohr
    if kind == "cosmo":
        for z, r in RADII.items():
            table[z] = r / BOHR
    elif kind != "bondi":
        sys.exit("--radii must be cosmo or bondi")
    return table


def in_core_df(mol):
    """Density fitting that always holds the 3-centre integrals in memory: the integral-direct
    Coulomb build PySCF 2.15.1 uses otherwise dies on Windows with a bogus 3.2 GB allocation."""
    from pyscf import df

    class InCoreDF(df.DF):
        def get_jk(self, dm, hermi=1, with_j=True, with_k=True, direct_scf_tol=1e-13, omega=None):
            if self._cderi is None:
                self.build()
            return super().get_jk(dm, hermi, with_j, with_k, direct_scf_tol, omega)

    return InCoreDF(mol, auxbasis="def2-universal-jfit")


def make_mf(atoms, charge, radii, lebedev=29, verbose=0):
    from pyscf import gto, dft
    mol = gto.M(atom=[(s, xyz) for s, xyz in atoms], basis="def2-tzvp", charge=charge, spin=0, unit="Angstrom", verbose=verbose, max_memory=3000)
    mf = dft.RKS(mol, xc="bp86").density_fit(with_df=in_core_df(mol))
    mf.grids.atom_grid = (75, 302)
    mf.conv_tol = 1e-9
    mf = mf.PCM()
    mf.with_solvent.method = "COSMO"
    mf.with_solvent.eps = float("inf")
    mf.with_solvent.radii_table = radii
    mf.with_solvent.lebedev_order = lebedev          # 29: 302 points per atom, 17: 110
    return mol, mf


def optimise(atoms, charge, radii, log):
    """Cartesian BFGS on the energy in the conductor; returns the final atoms and the step count.
    The cavity surface has 110 points per atom here (302 for the profile): the gradient of the
    screening energy costs time and memory with the square of the number of points."""
    from scipy.optimize import minimize
    mol, mf = make_mf(atoms, charge, radii, lebedev=17)
    scanner = mf.nuc_grad_method().as_scanner()
    symbols = [s for s, _ in atoms]
    count = [0]

    def fun(x):
        m = mol.set_geom_(x.reshape(-1, 3), unit="Bohr", inplace=False)
        e, g = scanner(m)
        count[0] += 1
        log("  step %3d  E = %.8f Eh  |g|max = %.5f" % (count[0], e, np.abs(g).max()))
        return e, np.asarray(g).ravel()

    x0 = mol.atom_coords().ravel()
    res = minimize(fun, x0, jac=True, method="BFGS", options={"gtol": GTOL, "norm": np.inf, "maxiter": 150, "hess_inv0": 2.0 * np.eye(len(x0))})
    gmax = float(np.abs(res.jac).max())
    if gmax > 3 * GTOL:
        raise RuntimeError("geometry not converged: |g|max = %.5f after %d steps (%s)" % (gmax, count[0], res.message))
    xyz = res.x.reshape(-1, 3) * BOHR
    return [(s, tuple(p)) for s, p in zip(symbols, xyz)], count[0], gmax


def surface(atoms, charge, radii):
    """Single point in the conductor; returns the dict tools/orca_sigma.profile reads, plus extras."""
    from pyscf.solvent import cosmors
    mol, mf = make_mf(atoms, charge, radii)
    e = mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    ps = cosmors.get_pcm_parameters(mf)
    seg = ps["segments"]
    return {
        "symbols": np.array([s for s, _ in atoms]),
        "xyz": np.array([p for _, p in atoms], dtype=float),
        "radii": np.array(ps["atoms"]["radius"]) * BOHR,
        "seg_xyz": np.c_[seg["x"], seg["y"], seg["z"]] * BOHR,
        "seg_area": np.array(seg["area"]) * BOHR ** 2,
        "seg_charge": np.array(seg["charge_corr"]),
        "seg_charge_raw": np.array(seg["charge"]),
        "seg_atom": np.array(seg["atom_index"]) - 1,
        "area": ps["pcm_data"]["area"] * BOHR ** 2,
        "volume": ps["pcm_data"]["volume"] * BOHR ** 3,
        "energy": float(e),
        "charge": charge,
    }


def read_xyz(path):
    with open(path, encoding="ascii") as fh:
        rows = [l.split() for l in fh.read().splitlines()[2:] if l.strip()]
    return [(r[0], tuple(float(v) for v in r[1:4])) for r in rows]


def write_profile(name, raw, profiles, radii_kind):
    smiles, charge, molecule = MOLECULES[name]
    c = {k: raw[k] for k in ("xyz", "seg_xyz", "seg_area", "seg_charge", "seg_atom")}
    c["symbols"] = [str(s) for s in raw["symbols"]]
    c["area"], c["volume"] = float(raw["area"]), float(raw["volume"])
    meta, prof = orca_sigma.profile(c, clip=charge != 0, source="tools/pyscf_profiles.py")
    if abs(meta["screening charge [e]"] + charge) > 0.02:
        raise ValueError("screening charge %+.3f e does not balance the charge %+d" % (meta["screening charge [e]"], charge))
    meta.update({"name": molecule, "fragment": name, "smiles": smiles, "charge [e]": charge, "method": METHOD,
                 "radii": radii_kind, "outlying charge [e]": float(np.sum(raw["seg_charge"]) - np.sum(raw["seg_charge_raw"]))})
    os.makedirs(profiles, exist_ok=True)
    orca_sigma.write_sigma(os.path.join(profiles, name + ".sigma"), meta, prof)
    return meta


def cmd_one(args):
    work = option(args, "--work", "runs/pyscf")
    profiles = option(args, "--profiles", "data/cosmo_pyscf")
    kind = option(args, "--radii", "cosmo")
    xyz = option(args, "--xyz", None)
    no_opt = flag(args, "--no-opt")
    name = args[0]
    smiles, charge, molecule = MOLECULES[name]
    os.makedirs(work, exist_ok=True)
    t0 = time.time()

    def log(text):
        print(text, flush=True)

    radii = radii_table(kind)
    atoms = read_xyz(xyz) if xyz else [(s, (x, y, z)) for s, _, x, y, z in geometry(smiles, charge, name)]
    log("%s: %s, %d atoms, charge %+d, radii %s" % (name, molecule, len(atoms), charge, kind))
    steps, gmax = 0, float("nan")
    if not no_opt:
        atoms, steps, gmax = optimise(atoms, charge, radii, log)
    raw = surface(atoms, charge, radii)
    raw["steps"], raw["gmax"], raw["seconds"] = steps, gmax, time.time() - t0
    np.savez(os.path.join(work, name + ".npz"), **raw)
    with open(os.path.join(work, name + ".xyz"), "w", encoding="ascii", newline="\n") as fh:
        fh.write("%d\n%s, %s, E = %.8f Eh\n" % (len(atoms), name, METHOD, raw["energy"]))
        fh.write("".join("%-2s %12.6f %12.6f %12.6f\n" % (s, *p) for s, p in atoms))
    meta = write_profile(name, raw, profiles, kind)
    lo, hi = meta["sigma range [e/A^2]"]
    log("%s done: %d steps, %.0f s, area %.2f A^2, sigma %+.4f ... %+.4f, outlying charge %+.4f e%s" % (
        name, steps, time.time() - t0, meta["area [A^2]"], lo, hi, meta["outlying charge [e]"],
        ", %.1f A^2 beyond the grid" % meta["clipped area [A^2]"] if meta["clipped area [A^2]"] else ""))


def cmd_run(args):
    work = option(args, "--work", "runs/pyscf")
    profiles = option(args, "--profiles", "data/cosmo_pyscf")
    kind = option(args, "--radii", "cosmo")
    jobs = int(option(args, "--jobs", 6))
    threads = option(args, "--threads", "4")
    only = option(args, "--only", None)
    names = only.split(",") if only else list(MOLECULES)
    os.makedirs(work, exist_ok=True)
    todo = [n for n in names if not os.path.exists(os.path.join(work, n + ".npz"))]
    todo.sort(key=lambda n: -sum(ch.isalpha() and ch not in "Hh" for ch in MOLECULES[n][0]))   # large first
    print("%d of %d molecules to compute, %d at a time with %s threads each" % (len(todo), len(names), jobs, threads), flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
    me = os.path.abspath(__file__)

    def one(name):
        t0 = time.time()
        with open(os.path.join(work, name + ".log"), "w", encoding="ascii", errors="replace") as fh:
            rc = subprocess.run([sys.executable, me, "one", name, "--work", work, "--profiles", profiles, "--radii", kind],
                                stdout=fh, stderr=subprocess.STDOUT, env=env, check=False).returncode
        return name, rc, time.time() - t0

    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, rc, dt in pool.map(one, todo):
            print("  %-13s %s %6.0f s" % (name, "ok    " if rc == 0 else "FAILED", dt), flush=True)
            if rc:
                failed.append(name)
    print("all runs took %.0f s; failed: %s" % (time.time() - t0, ", ".join(failed) or "none"), flush=True)


def cmd_collect(args):
    work = option(args, "--work", "runs/pyscf")
    profiles = option(args, "--profiles", "data/cosmo_pyscf")
    kind = option(args, "--radii", "cosmo")
    for name in MOLECULES:
        path = os.path.join(work, name + ".npz")
        if os.path.exists(path):
            raw = dict(np.load(path))
            meta = write_profile(name, raw, profiles, kind)
            lo, hi = meta["sigma range [e/A^2]"]
            print("  %-13s area %7.2f A^2  sigma %+.4f ... %+.4f  %3d steps %5.0f s%s" % (name, meta["area [A^2]"], lo, hi, int(raw["steps"]), float(raw["seconds"]),
                  "   %.1f A^2 beyond the grid" % meta["clipped area [A^2]"] if meta["clipped area [A^2]"] else ""))
        else:
            print("  %-13s not computed" % name)


if __name__ == "__main__":
    cmds = {"one": cmd_one, "run": cmd_run, "collect": cmd_collect}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
