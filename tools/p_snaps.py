"""3D snapshots of the thesis experiments with the revised model for the plates of the paper:
viz_p/data/<set>/<name>.json, set = c08 (runs/p), v01 (runs/m3, runs/m4, runs/m5; proteins: cam_*, hb*) rev (runs/m2: the steps of the revision) or built (chain variants, runs/chk and runs/chain; two bilayers with their counter-ions, runs/ca).

usage: python tools/p_snaps.py [name prefix ...]      e.g. c08/fus v01

Format and bead codes as in tools/x_snaps.py; in the zinc runs 16 is the zinc acetate bead and 17
the imidazole bead (these runs show no salt). A file newer than the trajectory is kept.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from export_rest import Run, centred, largest_centre, dump  # noqa: E402
from snap import HYDROPHOBIC  # noqa: E402
from vesicle_analysis import circ_mean  # noqa: E402
from x_snaps import codes, snap, frames_at, tails_centre  # noqa: E402

OUT = "viz_p/data"
NO_SALT = (16, 17)


def keep_of(code, drop=NO_SALT):
    return (code != 255) & ~np.isin(code, drop)


def fusion(run):
    """Slab of 16 r_c through the vesicle centre ("snaps") and all chain beads of the flat membrane
    and the vesicle for the view from above ("top"). The window is fixed in z by the first frame,
    membrane in the upper part, and follows the vesicle sideways."""
    r = Run(run)
    code = codes(r, vesicle=True)
    code[np.where(r.tags == 6)[0][::3]] = 28
    P, box = r.frame(0)
    mem = np.isin(r.tags, (1, 2)) & (code == 1)
    ves = code == 4
    zm = circ_mean(P[mem, 2], box[2])
    out = dict(snaps=[], top=[])
    for f in frames_at(r, (0.0, 0.34, 0.68, 1.35, 99.0)):
        P, box = r.frame(f)
        c = np.array([circ_mean(P[ves, 0], box[0]), circ_mean(P[ves, 1], box[1]), zm - 0.19 * box[2]])
        D = centred(P, box, c)
        out["snaps"].append(snap(r, f, code, c, keep=(code != 255) & (np.abs(D[:, 1]) < 8.0)))
        out["top"].append(snap(r, f, code, c, keep=mem | ves))
    return out


def aggregate(run, times=(99.0,), slab=None):
    """Lipids in water, centred on the largest aggregate; slab: half thickness in r_c along y."""
    r = Run(run)
    code = codes(r)
    out = []
    for f in frames_at(r, times):
        P, box = r.frame(f)
        c = largest_centre(P, box, np.nonzero(code == 1)[0])
        k = keep_of(code, ())
        if slab:
            k &= np.abs(centred(P, box, c)[:, 1]) < slab
        out.append(snap(r, f, code, c, keep=k))
    return {"snaps": out}


def layer(run, times=(0.0, 99.0)):
    """A bilayer with or without peptides: centred in z on the chain beads, salt left out."""
    r = Run(run)
    code = codes(r)
    out = []
    for f in frames_at(r, times):
        P, box = r.frame(f)
        out.append(snap(r, f, code, tails_centre(P, box, code, (2,)), keep=keep_of(code)))
    return {"snaps": out}


def zinc(run):
    """Zinc ricinoleate film (tag 1) with peptides or insulin (tag 8); the box is not periodic in z."""
    r = Run(run)
    code = codes(r)
    tn = r.tn.astype(str)
    code[np.isin(code, NO_SALT)] = 255
    code[tn == "ZnAc"] = 16
    code[np.char.startswith(tn, "Imidazole")] = 17
    out = []
    for f in frames_at(r, (0.0, 99.0)):
        P, box = r.frame(f)
        c = box / 2.0
        out.append(snap(r, f, code, c))
    return {"snaps": out}


def surfactant(run):
    """Water slab with surfactant at both surfaces; air beads left out."""
    r = Run(run)
    code = codes(r)
    code[r.tags == 11] = 255
    code[(r.tags == 9) & np.isin(r.tn, HYDROPHOBIC)] = 3
    P, box = r.frame(r.nf - 1)
    return {"snaps": [snap(r, r.nf - 1, code, box / 2.0)]}


def osmotic(run, times=(99.0,)):
    """Two bilayers under osmotic stress: slab of 8 r_c, centred between the bilayers; the chains of
    the second bilayer in the colour of the vesicle, marked water in that of the cargo."""
    r = Run(run)
    code = codes(r)
    hyd = code == 1
    mols = np.unique(r.mols[hyd])
    code[hyd & np.isin(r.mols, mols[len(mols) // 2:])] = 4
    code[r.tn == "H2Om"] = 28
    one = hyd & np.isin(r.mols, mols[:len(mols) // 2])
    out = dict(snaps=[])
    for f in frames_at(r, times):
        P, box = r.frame(f)
        z1, z2 = circ_mean(P[one, 2], box[2]), circ_mean(P[code == 4, 2], box[2])
        c = np.array([box[0] / 2, box[1] / 2, (z1 + 0.5 * ((z2 - z1) % box[2])) % box[2]])
        D = centred(P, box, c)
        out["snaps"].append(snap(r, f, code, c, keep=(code != 255) & (np.abs(D[:, 1]) < 4.0)))
    return out


def two_bilayers(run, times=(99.0,)):
    """Two bilayers with their counter-ions (section "Three open points built into the engine"): slab of 5 r_c,
    centred between the bilayers and, where chains connect them, on that place; the chains of the
    second bilayer in the colour of the vesicle, cations shown."""
    r = Run(run)
    code = codes(r)
    hyd = code == 1
    mols = np.unique(r.mols[hyd])
    code[hyd & np.isin(r.mols, mols[len(mols) // 2:])] = 4
    one = hyd & np.isin(r.mols, mols[:len(mols) // 2])
    out = dict(snaps=[])
    for f in frames_at(r, times):
        P, box = r.frame(f)
        z1, z2 = circ_mean(P[one, 2], box[2]), circ_mean(P[code == 4, 2], box[2])
        c = np.array([box[0] / 2, box[1] / 2, (z1 + 0.5 * ((z2 - z1) % box[2])) % box[2]])
        D = centred(P, box, c)
        mid = hyd & (np.abs(D[:, 2]) < 0.75)
        if mid.sum() >= 30:
            c[0], c[1] = circ_mean(P[mid, 0], box[0]), circ_mean(P[mid, 1], box[1])
            D = centred(P, box, c)
        out["snaps"].append(snap(r, f, code, c, keep=(code != 255) & (np.abs(D[:, 1]) < 2.5)))
    return out


PROT_LUT = {1: 10, 2: 1, 3: 3, 4: 8, 5: 17, 9: 9, 10: 9, 11: 9, 12: 9, 17: 28}


def protein(run, model, chains=False, times=(99.0,)):
    """A protein in water, made whole and turned onto its crystal structure (tools/export_rest.py); water and salt are left out.
    Codes of the renderer: 10 backbone, or 1, 3, 8, 17 the backbones of the four haemoglobin subunits; 28 side chains; 9 probe residues."""
    import base64
    from export_rest import prot_snap
    r = Run(run)
    _, box = r.frame(0)
    lut = np.zeros(256, np.uint8)
    for a, b in PROT_LUT.items():
        lut[a] = b
    out = []
    for f in frames_at(r, times):
        s = prot_snap(r, f, model, float(np.max(box)), chain_codes=chains)
        raw = np.frombuffer(base64.b64decode(s["b64"]), np.uint8)
        n = s["n"]
        s["b64"] = base64.b64encode(raw[:3 * n].tobytes() + lut[raw[3 * n:]].tobytes()).decode()
        out.append(s)
    return {"snaps": out}


C, V = "runs/p", "runs/m3"
JOBS = []
# calmodulin without and with backbone springs, haemoglobin without and with contact springs between the subunits
for s, d in (("c08", C), ("v01", V + "/prot")):
    for k in (0, 2):
        JOBS.append(("%s/cam_k%d" % (s, k), "%s/cam_k%d_s1" % (d, k), lambda run: protein(run, "models/cam.txt")))
    JOBS.append(("%s/hb" % s, d + "/hb", lambda run: protein(run, "models/hb.txt", chains=True)))
JOBS.append(("c08/hb_inter8", C + "/hb_inter8", lambda run: protein(run, "models/hb.txt", chains=True)))
JOBS.append(("v01/hb_inter8", "runs/m5/prot/hb_c8", lambda run: protein(run, "models/hb.txt", chains=True)))
for s, m in (("c08", "c08"), ("c08", "noborn"), ("v01", "v01")):
    JOBS.append(("%s/q_%s_w13" % (s, m), "runs/q/q_%s_w13_x43_s1" % m, osmotic))
JOBS.append(("c08/q_c08_w13_long", "runs/q/q_c08_w13_x43_s2", osmotic))
for k in ("stretch_s1", "stretch_s2", "fixed", "mid3750_s1", "mid3750_s2", "mid3650_s1", "mid3650_s2"):
    JOBS.append(("c08/fus_" + k, C + "/fus_" + k, fusion))
JOBS.append(("v01/fus_stretch_s1", V + "/fus_stretch_s1", fusion))
for s, d in (("c08", C), ("v01", V)):
    for k in ("dmpc", "er", "mito", "plasma"):
        JOBS.append(("%s/ves_%s_brick" % (s, k), "%s/ves_%s_brick" % (d, k), lambda run: aggregate(run, slab=5.0)))
        JOBS.append(("%s/ves_%s_random" % (s, k), "%s/ves_%s_random" % (d, k), aggregate))
        JOBS.append(("%s/mic_%s_400" % (s, k), "%s/mic_%s_400" % (d, k), aggregate))
    JOBS.append(("%s/mic_dmpc_1200" % s, "%s/mic_dmpc_1200" % d, aggregate))
    for n in (24, 144, 264, 350, "pore"):
        JOBS.append(("%s/kalata_%s" % (s, n), "%s/kalata_%s" % (d, n), layer))
for r in ("his6", "his8", "his10", "mix_Phe"):
    JOBS.append(("c08/zn_anch_" + r, C + "/zn_anch_" + r, zinc))
    JOBS.append(("v01/zn_anch_" + r, "runs/m4/zn_" + r, zinc))
for k in ("wt_s1", "his8_s1", "his6_s1"):
    JOBS.append(("c08/ins_" + k, C + "/ins_" + k, zinc))
    JOBS.append(("v01/ins_" + k, "runs/m4/prot/insh_" + k, zinc))
for x, n in ((12, 1000), (12, 2000), (12, 3000), (6, 1500), (16, 1500)):
    JOBS.append(("c08/surf_c%d_%d" % (x, n), C + "/surf_c%d_%d" % (x, n), surfactant))
    JOBS.append(("v01/surf_c%d_%d" % (x, n), "runs/m5/surf_c%d_%d" % (x, n), surfactant))
# the DMPC bilayer after each step of the revision (repulsions of AA_V01): original conventions, new unit and bonds, Ewald sum
for k, d in (("thesis", "mem_thesis"), ("geom", "mem_geom"), ("ewald", "mem_new")):
    JOBS.append(("rev/dmpc_" + k, "runs/m2/" + d, lambda run: layer(run, times=(99.0,))))
# chain variants of the paper section "Three open points built into the engine": reference model, variant PW at 310 K, DPPC in PW cooled to 224 K
for k, d in (("dmpc_ref", "runs/chk/m2_ref_DMPC"), ("dmpc_pw", "runs/chk/m2_PW_DMPC3_long"), ("dppc_pw_224", "runs/chain/s_PW_DPPC3_f_c0.75")):
    JOBS.append(("built/" + k, d, lambda run: layer(run, times=(99.0,))))

# two DMPS bilayers with their counter-ions (same section): anchored calcium with the local permittivity, a run that stays apart and one with a chain connection
JOBS.append(("built/adh_ca_apart", "runs/ca/eps_adh2_dmpsz_Ca_new_s2", two_bilayers))
JOBS.append(("built/adh_ca_connected", "runs/ca/eps_adh2_dmpsz_Ca_new", lambda run: two_bilayers(run, times=(3.3,))))


def main():
    want = sys.argv[1:]
    for name, run, fn in JOBS:
        if want and not any(name.startswith(w) for w in want):
            continue
        traj, dst = os.path.join(run, "traj.bin"), os.path.join(OUT, name + ".json")
        if not os.path.exists(traj) or not os.path.exists(os.path.join(run, "meta.json")):
            print("  -- %s: no trajectory in %s" % (name, run))
            continue
        if os.path.exists(dst) and os.path.getmtime(dst) > os.path.getmtime(traj):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            d = fn(run)
        except Exception as e:       # a run of another layout: say so, go on
            print("  !! %s: %r" % (name, e))
            continue
        json.dump(d, open(dst, "w"))
        print("  %s  %s" % (name, ", ".join("%s %d" % (k, len(v)) for k, v in d.items())))


if __name__ == "__main__":
    main()
