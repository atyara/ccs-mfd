"""Thesis 7.1 / 7.2 / 7.3.3: proteins from PDB structures (runs of `mfd protein`).

usage: python tools/protein_analysis.py <run dir> [<run dir> ...] [--from-step 5000]

Per run (<run>/protein.json):
  water runs (calmodulin, haemoglobin), per stored frame from --from-step on:
    rg        fragment-based radius of gyration of the protein, all fragments, equal weights [A]
    rg_bb     the same for the alpha-C (backbone) fragments only [A]
    d_ij      distances of the probe fragments (types ...PD<n>) [A]
    a_ijk     probe angles with the vertex at the middle probe j [deg]
    stats     min, q1, median, mean, q3, max, sd of every series (thesis box plots, fig. 7.5)
    crystal   the same quantities in the start structure (frame 0)
  Zn(Ri)2 runs (insulin), per frame and protein molecule:
    dmin      smallest distance of a protein fragment to a ZnAc fragment [nm]
    contact   dmin < 1 r_c
    im        imidazole fragments within 1 r_c of a ZnAc fragment
    h         height of the protein centroid above the layer surface (75th percentile of the ZnAc
              heights) [nm]
    pulled    ZnAc fragments more than 2 r_c above the surface
"""
import json
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

PEPTIDE = 8
CONTACT = 1.0
PULL = 2.0
# MFD_CONTACT_A=<distance in A>: contact at this physical distance instead of 1 r_c (PULL twice
# as far), to compare runs with different length units; output then goes to protein_A.json
CONTACT_A = float(os.environ["MFD_CONTACT_A"]) if "MFD_CONTACT_A" in os.environ else None


def unwrap(p, box, pz=True):
    """Molecule beads in template order, made whole by chaining minimal images."""
    d = np.diff(p, axis=0)
    per = np.array([1.0, 1.0, 1.0 if pz else 0.0])
    d -= per * box * np.round(d / box)
    return np.vstack([p[:1], p[:1] + np.cumsum(d, axis=0)])


def rg(x):
    return float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))


def angle(a, b, c):
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def stats(v):
    v = np.asarray(v, dtype=float)
    q = np.percentile(v, [0, 25, 50, 75, 100])
    return dict(min=q[0], q1=q[1], med=q[2], mean=float(v.mean()), q3=q[3], max=q[4], sd=float(v.std()), n=len(v))


def analyse(run, from_step):
    global CONTACT, PULL
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = meta["types"]
    rc = meta["rc_angstrom"]
    if CONTACT_A:
        CONTACT = CONTACT_A / rc
        PULL = 2 * CONTACT
    tr = open_traj(os.path.join(run, "traj.bin"))
    tnames = np.array([names[t] for t in tr["types"]])
    pep = np.nonzero(tr["tags"] == PEPTIDE)[0]
    mols = [pep[tr["mols"][pep] == m] for m in np.unique(tr["mols"][pep])]
    walls = "ZnAc" in names
    step_ns = meta["step_ns"]
    out = dict(run=run, rc_angstrom=rc, step_ns=step_ns, n_proteins=len(mols))
    if not walls:
        idx = mols[0]
        tn = tnames[idx]
        bb = np.array([bool(re.search(r"(BB|PD\d)$", n)) and not n.startswith("HAc") for n in tn])
        probes = {}
        for k, n in enumerate(tn):
            m = re.search(r"PD(\d)$", n)
            if m and not n.startswith("HAc"):
                probes.setdefault(int(m.group(1)), []).append(k)
        pn = sorted(probes)
        pairs = [(i, j) for a, i in enumerate(pn) for j in pn[a + 1:]]
        triples = [(1, 3, 4), (2, 4, 3), (2, 3, 4), (1, 4, 3)]
        triples = [t for t in triples if all(x in probes for x in t)]

        def measure(f):
            box = frame_box(tr, f)
            x = unwrap(np.asarray(tr["frames"][f]["pos"][idx], dtype=np.float64), box) * rc
            pp = {k: x[v].mean(0) for k, v in probes.items()}
            r = dict(rg=rg(x), rg_bb=rg(x[bb]))
            for i, j in pairs:
                r[f"d{i}{j}"] = float(np.linalg.norm(pp[i] - pp[j]))
            for i, j, k in triples:
                r[f"a{i}{j}{k}"] = angle(pp[i], pp[j], pp[k])
            return r

        steps = np.asarray(tr["frames"]["step"])
        rows = [measure(f) for f in range(tr["nf"])]
        keys = list(rows[0])
        out["crystal"] = rows[0]
        out["t_us"] = [round(float(s) * step_ns / 1e3, 4) for s in steps]
        out["series"] = {k: [round(r[k], 3) for r in rows] for k in keys}
        sel = steps >= from_step
        out["from_step"] = from_step
        out["stats"] = {k: stats([r[k] for r, s in zip(rows, sel) if s]) for k in keys}
        out["residues"] = int(bb.sum())
        out["beads"] = int(len(idx))
    else:
        zn = np.nonzero(tnames == "ZnAc")[0]
        res = []
        for f in range(tr["nf"]):
            box = frame_box(tr, f)
            P = np.asarray(tr["frames"][f]["pos"], dtype=np.float64)
            zz = P[zn, 2]
            z_s = float(np.percentile(zz, 75))
            tree = cKDTree(np.mod(P[zn], box) * [1, 1, 1], boxsize=[box[0], box[1], box[2] * 10])
            row = dict(step=int(tr["frames"][f]["step"]), pulled=int((zz > z_s + PULL).sum()), mol=[])
            for idx in mols:
                q = P[idx].copy()
                q[:, :2] = np.mod(q[:, :2], box[:2])
                d, _ = tree.query(q)
                im = tnames[idx] == "Imidazole"
                x = unwrap(P[idx], box, pz=False)
                row["mol"].append(dict(
                    name="his" if im.sum() > 2 else "wt",
                    dmin=round(float(d.min()) * rc / 10, 3),
                    contact=bool(d.min() < CONTACT),
                    im=int((d[im] < CONTACT).sum()),
                    h=round(float(x[:, 2].mean() - z_s) * rc / 10, 3)))
            res.append(row)
        out["t_us"] = [round(r["step"] * step_ns / 1e3, 4) for r in res]
        out["frames"] = res
        kinds = [m["name"] for m in res[0]["mol"]]
        out["kinds"] = kinds
        last = res[-max(1, len(res) // 10):]  # last 10 % of the run
        for kind in sorted(set(kinds)):
            ks = [i for i, n in enumerate(kinds) if n == kind]
            out[f"{kind}_contact_last"] = float(np.mean([r["mol"][i]["contact"] for r in last for i in ks]))
            out[f"{kind}_im_last"] = float(np.mean([r["mol"][i]["im"] for r in last for i in ks]))
            first = []
            for i in ks:
                t = next((out["t_us"][f] for f, r in enumerate(res) if r["mol"][i]["contact"]), None)
                first.append(t)
            out[f"{kind}_first_contact_us"] = first
    out["contact_rc"] = CONTACT
    json.dump(out, open(os.path.join(run, "protein_A.json" if CONTACT_A else "protein.json"), "w"))
    return out


def main():
    args = sys.argv[1:]
    from_step = 5000
    if "--from-step" in args:
        k = args.index("--from-step")
        from_step = int(args[k + 1])
        del args[k:k + 2]
    for run in args:
        o = analyse(run, from_step)
        if "stats" in o:
            s = o["stats"]
            extra = " ".join(f"{k} {s[k]['mean']:.1f} ({o['crystal'][k]:.1f})" for k in s if k.startswith(("d", "a")))
            print(f"{run}: Rg {s['rg']['mean']:.2f} +- {s['rg']['sd']:.2f} A [{s['rg']['min']:.1f}, {s['rg']['max']:.1f}] (start {o['crystal']['rg']:.2f}); {extra}")
        else:
            print(f"{run}: {o['kinds']} " + " ".join(f"{k} {v}" for k, v in o.items() if k.endswith(("_last", "_us"))))


if __name__ == "__main__":
    main()
