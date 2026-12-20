"""Picture plates of the runs with the original thesis parameters for the paper: paper/fig/bild_old_*.png.

usage: MFD_LANG=en python tools/paper_plates_old.py [name ...]

The snapshots of the older result pages (viz_rest/data, viz_fusion/data) use other bead codes than tools/render.py; they are
rewritten with the codes of the renderer into a temporary folder and drawn with the plate code of tools/f_bilder.py.
"""
import base64
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_bilder as B  # noqa: E402

TMP = tempfile.mkdtemp(prefix="mfd_old_")
B.DATA = TMP
# renderer codes: 1 green, 2 brown, 3 yellow, 4 pale green, 8 orange, 9 red, 10 blue, 16 cyan, 17 purple, 20 grey, 24 light grey, 25 yellow, 26 blue-grey, 28 pale blue
LIPID = {1: 1, 2: 9, 9: 10, 10: 10, 11: 10, 12: 10, 13: 10, 14: 10}
KB1 = {**LIPID, 17: 3, 18: 17, 19: 8, 20: 17}
SURF = {1: 1, 2: 8, 3: 9}
PROT = {1: 20, 2: 1, 3: 10, 4: 8, 5: 17, 9: 9, 10: 9, 11: 9, 12: 9, 17: 28}


def recode(snaps, table):
    out = []
    for s in snaps:
        raw = np.frombuffer(base64.b64decode(s["b64"]), np.uint8)
        n = s["n"]
        code = raw[3 * n:]
        keep = np.isin(code, list(table))
        lut = np.zeros(256, np.uint8)
        for a, b in table.items():
            lut[a] = b
        q = raw[:3 * n].reshape(n, 3)[keep]
        d = dict(s, n=int(keep.sum()), b64=base64.b64encode(q.tobytes() + lut[code[keep]].tobytes()).decode())
        out.append(d)
    return out


def take(src, name, table):
    j = json.load(open(src))
    snaps = j["snaps"] if "snaps" in j else [j["snap"]]
    os.makedirs(os.path.dirname(os.path.join(TMP, name)), exist_ok=True)
    json.dump({"snaps": recode(snaps, table)}, open(os.path.join(TMP, name + ".json"), "w"))
    return name


def fusion_file():
    """Slab frames of the vesicle fusion at the six times of thesis Fig. 6.17."""
    v = json.load(open("viz_fusion/data/vesicle.json"))
    blob = base64.b64decode(open("viz_fusion/data/vesicle.b64.txt").read().strip())
    snaps = []
    for k in v["keys"]:
        f = v["frames"][k["frame"]]
        n = f["n"]
        q = np.frombuffer(blob, np.uint8, 3 * n, f["off"])
        c = np.frombuffer(blob, np.uint8, n, f["off"] + 3 * n)
        g, t = c >> 3, c & 7
        code = np.where(g == 3, 28, np.where(g == 0, np.where(t <= 2, 1, 10), np.where(t <= 2, 3, 8))).astype(np.uint8)
        snaps.append(dict(n=n, lo=[0.0, 0.0, 0.0], size=v["box"], b64=base64.b64encode(q.tobytes() + code.tobytes()).decode(), t_us=k["thesis"], rc=v["rc"]))
    json.dump({"snaps": snaps}, open(os.path.join(TMP, "fusion.json"), "w"))
    return "fusion"


def fusion():
    f = fusion_file()
    leg = [(1, "membrane: chains"), (10, "membrane: head groups"), (3, "vesicle: chains"), (8, "vesicle: head groups"), (28, "vesicle cargo (water)")]
    B.plate("old_fusion", [B.panel(f, snap=k, frame=((0.12, 0.88), (0, 1), (0.22, 0.98))) for k in range(6)], cols=3, legend=leg, pxrc=11, bar=10, time=True, tdigits=2)


def micelles():
    leg = [(1, "chains"), (9, "phosphate"), (10, "choline")]
    ps = [B.panel(take("viz_rest/data/mic/dmpc_%d.json" % n, "mic_%d" % n, LIPID), el=90, label="%d lipids" % n) for n in (1200, 1000, 800, 600, 400)]
    B.plate("old_micelles", ps, cols=5, legend=leg, pxrc=7, bar=10)


def vesicles():
    leg = [(1, "chains"), (9, "phosphate"), (10, "choline")]
    a = take("viz_rest/data/ves/dmpc_random.json", "ves_random", LIPID)
    b = take("viz_rest/data/ves/dmpc_brick.json", "ves_brick", LIPID)
    ps = [B.panel(a, snap=k, label="dispersed start") for k in range(4)] + [B.panel(b, snap=k, label="bilayer start") for k in range(4)]
    B.plate("old_vesicles", ps, cols=4, legend=leg, pxrc=8, bar=10, time=True, tdigits=2)


def surfactants():
    leg = [(1, "alkyl chain"), (8, "ethylene oxide"), (9, "terminal hydroxyl")]
    items = [("c6_1500", "C6E6, a(Me, air) = 23.03"), ("ma30_c6_1500", "C6E6, a(Me, air) = 30"), ("c16_1500", "C16E6, a(Me, air) = 23.03"), ("ma30_c16_1500", "C16E6, a(Me, air) = 30")]
    ps = [B.panel(take("viz_rest/data/ch4/%s.json" % k, "ch4_" + k, SURF), label=lab) for k, lab in items]
    B.plate("old_surfactants", ps, cols=2, legend=leg, pxrc=9, bar=10)


def kalata():
    leg = [(1, "lipid chains"), (9, "phosphate"), (10, "lipid head groups"), (3, "kalata B1: hydrophobic patch"), (8, "charged side chains"), (17, "other peptide beads")]
    ps = []
    for k, lab in (("24", "24 peptides"), ("350", "350 peptides"), ("pore", "1450 lipids, 216 peptides")):
        ps.append(B.panel(take("viz_rest/data/kb1/%s.json" % k, "kb1_" + k, KB1), snap=-1, frame=((0, 1), (0.4, 0.6), (0, 1)), label=lab))
    B.plate("old_kalata", ps, cols=3, legend=leg, pxrc=9, bar=10)


def take_centred(src, name, table, on):
    """As take(), with the beads of the codes `on` moved to the middle of the periodic x and y (the bytes wrap with the box)."""
    j = json.load(open(src))
    out = []
    for s in recode(j["snaps"], table):
        raw = np.frombuffer(base64.b64decode(s["b64"]), np.uint8).copy()
        n = s["n"]
        q, code = raw[:3 * n].reshape(n, 3), raw[3 * n:]
        m = np.isin(code, on)
        for ax in (0, 1):
            ang = q[m, ax] * (2 * np.pi / 256)
            c = int(round(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 256 / (2 * np.pi)))
            q[:, ax] = (q[:, ax].astype(int) - c + 128) % 256
        out.append(dict(s, b64=base64.b64encode(q.tobytes() + code.tobytes()).decode()))
    os.makedirs(os.path.dirname(os.path.join(TMP, name)), exist_ok=True)
    json.dump({"snaps": out}, open(os.path.join(TMP, name + ".json"), "w"))
    return name


SMALL = {28: 0.26}      # side-chain beads drawn small, so that the backbone stays visible


def proteins():
    """Calmodulin at three strengths of the backbone springs (seen along y) and haemoglobin at three times: the whole molecule, water left out."""
    leg = [(10, "calmodulin backbone"), (1, "haemoglobin backbone: α1"), (3, "β1"), (8, "α2"), (17, "β2"), (28, "side chains"), (9, "probe residues")]
    cam = {1: 10, 9: 9, 10: 9, 11: 9, 12: 9, 17: 28}
    hbt = {2: 1, 3: 3, 4: 8, 5: 17, 9: 9, 10: 9, 11: 9, 12: 9, 17: 28}
    c = take("viz_rest/data/prot/cam_k.json", "cam_k", cam)
    h = take("viz_rest/data/prot/hb.json", "hb", hbt)
    j = json.load(open("viz_rest/data/prot/cam_k.json"))["snaps"]
    hj = json.load(open("viz_rest/data/prot/hb.json"))["snaps"]
    ps = [B.panel(c, snap=i, az=90, label="calmodulin, k = %g" % j[i]["k"], radii=SMALL) for i in (0, 2, 4)]
    ps += [B.panel(h, snap=i, label="haemoglobin, %.0f µs" % hj[i]["t_us"], radii=SMALL) for i in (0, 5, 10)]
    B.plate("old_proteins", ps, cols=6, legend=leg, pxrc=40, bar=2, font=0.55)


def zinc():
    """The zinc ricinoleate layer between its walls at the end of the runs with histidine peptides: the whole box seen from the side."""
    leg = [(1, "ricinoleate chain"), (8, "hydroxyl"), (16, "zinc acetate bead"), (17, "imidazole"), (24, "other peptide beads")]
    zn = {1: 1, 2: 8, 3: 16, 9: 17, 10: 24}
    ps = [B.panel(take("viz_rest/data/zn/his%d.json" % n, "zn_his%d" % n, zn), label="His%d" % n) for n in (6, 8, 10)]
    B.plate("old_zinc", ps, cols=3, legend=leg, pxrc=9, bar=10)


def insulin():
    """Insulin and the zinc ricinoleate layer at the end of one run each: slab of a fifth of the box through the molecule.
    The chain beads of the layer are not drawn; the molecule lies between the two faces of the layer."""
    leg = [(8, "hydroxyl"), (16, "zinc acetate bead"), (17, "imidazole"), (20, "other insulin beads")]
    ins = {2: 8, 24: 16, 9: 17, 10: 20}
    fr = ((0.22, 0.78), (0.4, 0.6), (0, 1))
    ps = [B.panel(take_centred("viz_rest/data/prot/ins_%s.json" % k, "ins_" + k, ins, (17, 20)), frame=fr, label=lab)
          for k, lab in (("wt", "wild type"), ("his6", "with His6 tag"), ("his8", "with His8 tag"))]
    B.plate("old_insulin", ps, cols=3, legend=leg, pxrc=16, bar=5)


PLATES = dict(old_fusion=fusion, old_micelles=micelles, old_vesicles=vesicles, old_surfactants=surfactants, old_kalata=kalata, old_proteins=proteins, old_zinc=zinc, old_insulin=insulin)

if __name__ == "__main__":
    for name in (sys.argv[1:] or PLATES):
        PLATES[name]()
