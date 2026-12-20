"""Picture plates of the thesis experiments with the revised model, particle set AA_C08 beside the
original repulsions AA_V01, for the paper: paper/fig/bild_p_*.png.

usage: MFD_LANG=en python tools/paper_plates_c08.py [name ...]      (after tools/p_snaps.py)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_bilder as B  # noqa: E402

B.DATA = "viz_p/data"
LIPID = [(1, "chains, glycerol ester"), (9, "phosphate"), (10, "choline")]
OLD, NEW = "AA_V01", "AA_C08"


def fusion():
    leg = [(1, "membrane: chains"), (4, "vesicle: chains"), (9, "phosphate"), (10, "choline"), (28, "vesicle cargo (water)")]
    fr = ((0.08, 0.92), (0, 1), (0.02, 0.86))
    ps = [B.panel("v01/fus_stretch_s1", snap=i, frame=fr, label=OLD) for i in range(5)]
    ps += [B.panel("c08/fus_stretch_s1", snap=i, frame=fr, label=NEW) for i in range(5)]
    ps += [B.panel("c08/fus_stretch_s1", snap=i, key="top", el=90, only=(1, 4), label="from above") for i in range(5)]
    B.plate("p_fusion", ps, cols=5, legend=leg, pxrc=6, bar=10, time=True, tdigits=2)


def vesicles():
    ps = []
    for s, lab in (("v01", OLD), ("c08", NEW)):
        ps.append(B.panel("%s/ves_dmpc_brick" % s, label="%s, bilayer start (section)" % lab))
        ps.append(B.panel("%s/ves_dmpc_random" % s, label="%s, dispersed start" % lab))
        ps.append(B.panel("%s/mic_dmpc_400" % s, label="%s, 400 lipids" % lab))
    B.plate("p_vesicles", ps, cols=3, legend=LIPID, pxrc=9, bar=10)


def vesicles_mixed():
    """The vesicles of the three biological lipid mixtures, bilayer start, both sets: sections through the largest aggregate."""
    leg = [(1, "hydrophobic beads"), (8, "uncharged polar beads"), (9, "anionic beads"), (10, "cationic beads")]
    ps = [B.panel("%s/ves_%s_brick" % (s, k), label="%s, %s" % (lab, name), hide=(16, 17)) for s, lab in (("v01", OLD), ("c08", NEW))
          for k, name in (("er", "endoplasmic reticulum"), ("mito", "mitochondrion"), ("plasma", "plasma membrane"))]
    B.plate("p_vesicles_mixed", ps, cols=3, legend=leg, pxrc=9, bar=10)


def kalata():
    leg = [(1, "lipid chains"), (8, "uncharged polar beads"), (9, "anionic beads"), (10, "cationic lipid beads"), (24, "peptide: backbone"), (25, "hydrophobic side chain"), (26, "cationic side chain")]
    fr = ((0, 1), (0.42, 0.58), (0.1, 0.9))
    ps = []
    for s, lab in (("v01", OLD), ("c08", NEW)):
        for n in (144, 264, 350):
            ps.append(B.panel("%s/kalata_%s" % (s, n), frame=fr, label="%s, %d peptides" % (lab, n)))
    B.plate("p_kalata", ps, cols=3, legend=leg, pxrc=10, bar=10)


def zinc():
    leg = [(1, "ricinoleate chain"), (8, "hydroxyl"), (16, "zinc acetate bead"), (17, "imidazole"), (24, "backbone"), (25, "alkyl side chain"), (9, "anionic"), (26, "cationic")]
    fr = ((0, 1), (0.42, 0.58), (0, 0.6))
    ps = []
    for s, lab in (("v01", OLD), ("c08", NEW)):
        ps.append(B.panel("%s/zn_anch_his8" % s, frame=fr, label="%s, His8" % lab))
        ps.append(B.panel("%s/ins_his8_s1" % s, frame=fr, label="%s, insulin with His8" % lab))
        ps.append(B.panel("%s/ins_wt_s1" % s, frame=fr, label="%s, insulin" % lab))
    B.plate("p_zinc", ps, cols=3, legend=leg, pxrc=10, bar=5, valign="bottom")


def surfactants():
    leg = [(3, "alkyl chain"), (8, "ethylene oxide, hydroxyl")]
    fr = ((0, 1), (0.4, 0.6), (0, 1))
    ps = [B.panel("%s/surf_c12_%d" % (s, n), frame=fr, label="%s, %d per surface" % (lab, n)) for s, lab in (("v01", OLD), ("c08", NEW)) for n, c in ((1000, 1.11), (2000, 2.22), (3000, 3.33))]
    B.plate("p_surfactants", ps, cols=3, legend=leg, pxrc=6, bar=10)


def osmotic():
    leg = [(1, "chains, bilayer 1"), (4, "chains, bilayer 2"), (9, "phosphate"), (10, "choline"), (28, "marked water")]
    fr = ((0, 1), (0, 1), (0.14, 0.86))
    ps = [B.panel("c08/q_c08_w13", frame=fr, label=NEW), B.panel("c08/q_noborn_w13", frame=fr, label=NEW + ", no Born term"), B.panel("v01/q_v01_w13", frame=fr, label=OLD)]
    B.plate("p_osmotic", ps, cols=3, legend=leg, pxrc=14, bar=5)


def proteins():
    """Calmodulin without and with backbone springs, haemoglobin without and with contact springs between the subunits, at the end of run 1 with each set."""
    leg = [(10, "calmodulin backbone"), (1, "haemoglobin backbone: α1"), (3, "β1"), (8, "α2"), (17, "β2"), (28, "side chains"), (9, "probe residues")]
    small = {28: 0.26}
    ps = []
    for s, lab in (("v01", OLD), ("c08", NEW)):
        ps.append(B.panel("%s/cam_k0" % s, az=90, label="%s, k = 0" % lab, radii=small))
        ps.append(B.panel("%s/cam_k2" % s, az=90, label="%s, k = 2" % lab, radii=small))
        ps.append(B.panel("%s/hb" % s, label="%s, no contact springs" % lab, radii=small))
        ps.append(B.panel("%s/hb_inter8" % s, label="%s, contact springs" % lab, radii=small))
    B.plate("p_proteins", ps, cols=4, legend=leg, pxrc=40, bar=2, font=0.55)


def revision():
    """The DMPC bilayer of 1600 lipids after each step of the revision, all three at the same scale in nm."""
    import json
    fr = ((0, 1), (0.42, 0.58), (0.25, 0.75))
    items = (("thesis", "original conventions"), ("geom", "new length unit and bonds"), ("ewald", "with charge clouds and the Ewald sum"))
    rc = {k: json.load(open(os.path.join(B.DATA, "rev/dmpc_%s.json" % k)))["snaps"][-1]["rc"] for k, _ in items}
    ps = [B.panel("rev/dmpc_" + k, frame=fr, label=lab, zoom=rc[k] / min(rc.values())) for k, lab in items]
    B.plate("rev_membrane", ps, cols=1, legend=LIPID, pxrc=30, bar=5)


def built_chains():
    """Bilayers of 512 lipids with three chain models (section \"Three open points built into the engine\")."""
    fr = ((0, 1), (0.44, 0.56), (0.2, 0.8))
    items = (("dmpc_ref", "DMPC, reference model, 310 K"), ("dmpc_pw", "DMPC, variant PW, 310 K"), ("dppc_pw_224", "DPPC, variant PW, 224 K"))
    ps = [B.panel("built/" + k, frame=fr, label=lab) for k, lab in items]
    B.plate("b_chains", ps, cols=3, legend=LIPID, pxrc=30, bar=5)


def built_bilayers():
    """Two DMPS bilayers with anchored calcium and the local permittivity (same section): slab of 5 r_c, in the second run through the place where chains connect them."""
    leg = [(1, "chains, bilayer 1"), (4, "chains, bilayer 2"), (9, "phosphate"), (8, "serine (glycine bead)"), (16, "calcium")]
    fr = ((0, 1), (0, 1), (0.2, 0.8))
    ps = [B.panel("built/adh_ca_apart", frame=fr, label="second run"), B.panel("built/adh_ca_connected", frame=fr, label="first run")]
    B.plate("b_bilayers", ps, cols=2, legend=leg, pxrc=22, bar=5, time=True)


PLATES = dict(p_proteins=proteins, b_chains=built_chains, b_bilayers=built_bilayers, rev_membrane=revision, p_vesicles_mixed=vesicles_mixed, p_osmotic=osmotic, p_fusion=fusion, p_vesicles=vesicles, p_kalata=kalata, p_zinc=zinc, p_surfactants=surfactants)

if __name__ == "__main__":
    for name in (sys.argv[1:] or PLATES):
        PLATES[name]()
