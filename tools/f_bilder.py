"""Picture plates of the final pass for print: thesis2/fig/bild_<name>.png (tools/render.py).

usage: python tools/f_bilder.py [name ...]      (after runs/analyse_f.sh, which writes viz_f/data)

A plate is a row or grid of panels, each one snapshot of one run, all drawn at the same scale
(pixels per r_c), with a label under each panel, one colour key and one scale bar. A plate whose
snapshot files are missing is skipped; a missing panel is left out.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
import render as R  # noqa: E402

import f_en  # noqa: E402

DATA, OUT = "viz_f/data", f_en.OUT
PXRC = 26.0          # pixels per r_c at full size
FULL = ((0, 1), (0, 1), (0, 1))


def panel(file, snap=-1, frame=FULL, el=0.0, az=0.0, label="", key="snaps", zoom=1.0, **kw):
    """zoom: this panel is drawn with zoom times the pixels per r_c of the plate (runs with another length unit at the same scale in nm)."""
    return dict(file=file, snap=snap, frame=frame, el=el, az=az, label=label, key=key, zoom=zoom, kw=kw)


def draw(p, pxrc):
    src = os.path.join(DATA, p["file"] + ".json")
    if not os.path.exists(src):
        return None
    s = json.load(open(src)).get(p["key"]) or []
    k = p["snap"] if p["snap"] >= 0 else len(s) + p["snap"]
    if k >= len(s) or k < 0:
        return None
    size = np.array(s[k]["size"])
    fr = np.array(p["frame"], float)
    ext = (fr[:, 1] - fr[:, 0]) * size
    e = np.radians(p["el"])
    w = ext[0] if p["az"] == 0 else ext[1]
    h = ext[2] * abs(np.cos(e)) + (ext[1] if p["az"] == 0 else ext[0]) * abs(np.sin(e))
    px = int(round(pxrc * max(w, h) / 0.92))
    tmp = os.path.join(OUT, "_panel.png")
    R.KEY = p["key"]
    R.picture(src, tmp, snap=k, az=p["az"], el=p["el"], px=px, frame=p["frame"], **p["kw"])
    R.KEY = "snaps"
    im = Image.open(tmp).convert("RGB")
    im.load()
    os.remove(tmp)
    # cut the empty margin that render() leaves around the shorter side, keep 2 % of paper
    a = np.asarray(im).sum(2) < 3 * 250
    if a.any():
        ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
        m = int(0.02 * max(im.size))
        im = im.crop((max(xs[0] - m, 0), max(ys[0] - m, 0), min(xs[-1] + m, im.size[0]), min(ys[-1] + m, im.size[1])))
    return im, s[k].get("t_us"), s[k]["rc"]


def plate(name, panels, cols=None, legend=None, bar=5, pxrc=PXRC, time=False, valign="center", tdigits=1, font=1.0):
    """font: factor on the label size, for plates of few r_c per panel (single molecules)."""
    os.makedirs(OUT, exist_ok=True)
    got = [(p, draw(p, pxrc * p["zoom"])) for p in panels]
    got = [(p, d) for p, d in got if d]
    if not got:
        return
    cols = cols or len(got)
    rows = [got[i:i + cols] for i in range(0, len(got), cols)]
    fs = int(pxrc * 1.35 * font)
    if f_en.EN:     # paper: labels of about 7 pt at the width the plate is printed with
        tot = sum(max((r[c][1][0].size[0] for r in rows if c < len(r)), default=0) for c in range(cols))
        fs = max(fs, int(tot * 0.0155 / f_en.PRINT_WIDTH.get(name, 1.0)))
    f = R.font(fs)
    gap = int(pxrc * 1.2 * font)
    cw = [max((r[c][1][0].size[0] for r in rows if c < len(r)), default=0) for c in range(cols)]
    rh = [max(d[0].size[1] for _, d in r) for r in rows]
    lab_h = int(fs * 1.7)
    W = sum(cw) + gap * (cols - 1)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    legend = [(cd, f_en.tr(lab)) for cd, lab in legend or []]
    leg_w = sum(int(fs * 1.35 + probe.textlength(lab, font=f) + fs * 1.3) for _, lab in legend or [])
    bar_w = (bar * 10.0 / got[0][1][2] * pxrc * got[0][0]["zoom"] + probe.textlength("%g nm" % bar, font=f) + fs) if bar else 0
    two = leg_w + bar_w > W            # key and scale bar do not fit on one line
    W = max(W, leg_w, int(bar_w))
    H = sum(rh) + lab_h * len(rows) + gap * (len(rows) - 1) + int(fs * (4.3 if two else 2.4))
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(out)
    y = 0
    for r, h in zip(rows, rh):
        x = 0
        for c, (p, (im, t, rc)) in enumerate(r):
            oy = (h - im.size[1]) // 2 if valign == "center" else h - im.size[1]
            out.paste(im, (x + (cw[c] - im.size[0]) // 2, y + oy))
            lab = f_en.tr(p["label"])
            if time and t is not None:
                lab = (lab + " · " if lab else "") + ("%.*f µs" % (tdigits, t)).replace(".", "." if f_en.EN else ",")
            d.text((x + cw[c] // 2, y + h + int(fs * 0.25)), lab, fill=(30, 30, 30), font=f, anchor="ma")
            x += cw[c] + gap
        y += h + lab_h + gap
    y = H - int(fs * (3.6 if two else 1.7))
    x = 0
    for cd, lab in legend or []:
        d.ellipse([x, y, x + fs, y + fs], fill=tuple(int(v) for v in R.rgb(R.COL.get(cd, "#8a8f98"))))
        d.text((x + int(fs * 1.35), y - int(fs * 0.08)), lab, fill=(30, 30, 30), font=f)
        x += int(fs * 1.35 + d.textlength(lab, font=f) + fs * 1.3)
    if bar:
        y = H - int(fs * 1.7)
        L = bar * 10.0 / got[0][1][2] * pxrc * got[0][0]["zoom"]
        d.rectangle([W - L, y + fs * 0.45, W, y + fs * 0.45 + max(4, fs // 5)], fill=(30, 30, 30))
        d.text((W - L - int(fs * 0.4), y + fs * 0.5), "%g nm" % bar, fill=(30, 30, 30), font=f, anchor="rm")
    dst = os.path.join(OUT, "bild_%s.png" % name)
    if f_en.EN:     # paper: 300 dpi at the printed width is enough (text width 16 cm = 1900 px)
        wmax = int(2100 * max(f_en.PRINT_WIDTH.get(name, 1.0), 0.6))
        if out.size[0] > wmax:
            out = out.resize((wmax, round(out.size[1] * wmax / out.size[0])), Image.LANCZOS)
    out.save(dst, dpi=(300, 300))
    print("  bild_%s  %d x %d, %d panels" % (name, W, H, len(got)))


def n_snaps(file):
    p = os.path.join(DATA, file + ".json")
    return len(json.load(open(p))["snaps"]) if os.path.exists(p) else 0


def series(file, k):
    """k snapshot indices spread over the run, first and last included."""
    n = n_snaps(file)
    return sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k))) if n else []


MID = (0.42, 0.58)       # slab through the middle of the box, as fractions of y
LIPID = [(1, "Kette, Glycerin-Ester"), (9, "Phosphat"), (10, "Cholin")]


def dmpc():
    plate("dmpc", [panel("x0/dmpc", frame=((0, 1), MID, (0.3, 0.7)))], legend=LIPID, pxrc=44)


def membranen():
    fr = ((0, 1), MID, (0.3, 0.7))
    plate("membranen", [panel("x0/dmpc", frame=fr, label="DMPC"), panel("x0/dmpc_dmpg", frame=fr, label="DMPC/DMPG 3:1"), panel("x0/dmpe", frame=fr, label="DMPE")],
          legend=[(1, "Kette, Glycerin-Ester"), (8, "Glycerin der Kopfgruppe (PG)"), (9, "Phosphat"), (10, "Cholin, Ammonium")], cols=1, pxrc=30)


def fettsaeure():
    fr = ((0, 1), MID, (0, 1))
    plate("fettsaeure_schicht", [panel("x1/sheet_%s" % f, frame=fr, label="%d %% geladen" % int(f)) for f in ("000", "025", "050", "075", "100")],
          legend=[(3, "Kette"), (8, "Carboxyl (COOH)"), (9, "Carboxylat")], pxrc=22)
    plate("fettsaeure_verteilt", [panel("x1/random_%s" % f, label="%d %% geladen" % int(f), hide=(16,)) for f in ("000", "025", "050", "075", "100")],
          legend=[(1, "Kette"), (8, "Carboxyl (COOH)"), (9, "Carboxylat")], pxrc=14, bar=10)


def pore():
    for k in ("imb_600", "imb_400", "imb_200"):
        if n_snaps("x2/" + k) >= 4:
            fr = ((0, 1), MID, (0.2, 0.8))
            leg = [(1, "Kette, Glycerin-Ester"), (9, "Phosphat"), (10, "Cholin"), (16, "Natrium"), (17, "Chlorid")]
            plate("pore_" + k, [panel("x2/" + k, snap=i, frame=fr) for i in series("x2/" + k, 5)], time=True, pxrc=18, legend=leg)
            n = len(json.load(open(os.path.join(DATA, "x2", k + ".json"))).get("pore") or [])
            if n:           # the window of 26 r_c around the discharge, every stored time point of it
                cut = ((0, 1), (0.40, 0.60), (0.12, 0.88))
                m = min(n, 7)
                plate("pore_" + k + "_nah", [panel("x2/" + k, snap=i, frame=cut, key="pore") for i in range(m)]
                      + [panel("x2/" + k, snap=i, key="pore", el=90, only=(1,)) for i in range(m)], cols=m, time=True, pxrc=20, legend=leg, tdigits=2)


def peptid():
    leg = [(1, "Kette, Glycerin-Ester"), (8, "Glycerin (PG)"), (9, "Phosphat"), (10, "Cholin"), (24, "Peptid: Rückgrat"), (25, "hydrophobe Seitenkette"), (26, "Lysin")]
    for k, lab in (("pcpg_s1", "DMPC/DMPG 3:1"), ("pc_s1", "DMPC")):
        plate("peptid_" + k, [panel("x3/" + k, frame=((0, 1), (0.40, 0.60), (0.15, 0.85)), label=lab + ", Schnitt von der Seite"),
                              panel("x3/" + k, frame=((0, 1), (0, 1), (0.5, 1)), el=90, label="von oben, obere Hälfte", hide=(1,))], legend=leg, pxrc=22)


def detergens():
    leg = [(1, "Kette des Lipids"), (3, "Kette des Detergens")]
    ps = [panel("x4/%s_r%s" % (d, r), el=90, only=(1, 3), label="%s, R = %s" % (lab, r)) for d, lab in (("lmpc", "Lyso-PC"), ("oln", "Oleat"), ("c12eo6", "C12E6")) for r in ("1", "2", "4")]
    plate("detergens_oben", ps, cols=3, legend=leg, pxrc=12, bar=10)
    fr = ((0, 1), MID, (0.2, 0.8))
    ps = [panel("x4/%s_r%s" % (d, r), frame=fr, label="%s, R = %s" % (lab, r)) for d, lab in (("lmpc", "Lyso-PC"), ("oln", "Oleat"), ("c12eo6", "C12E6")) for r in ("1", "4")]
    plate("detergens_schnitt", ps, cols=2, legend=leg + [(8, "Ester, Ether"), (9, "Phosphat, Carboxylat"), (10, "Cholin")], pxrc=16)


def tropfen():
    leg = [(2, "Dodecan"), (3, "Kette der Fettsäure"), (8, "Carboxyl (COOH)"), (9, "Carboxylat"), (16, "Natrium"), (20, "feste Oberfläche")]
    fr = ((0.1, 0.9), MID, (0, 0.62))
    for w in ("EtOH", "MeAc"):
        for s in ("OLNin", "OLAin"):
            k = "x5/%s_%s" % (w, s)
            if n_snaps(k) >= 4:
                plate("tropfen_%s_%s" % (w, s), [panel(k, snap=i, frame=fr) for i in series(k, 5)], time=True, legend=leg, pxrc=16, valign="bottom")
    for w, wl in (("EtOH", "polare Oberfläche"), ("MeAc", "Ester-Oberfläche"), ("Et", "unpolare Oberfläche")):
        plate("tropfen_%s" % w, [panel("x5/%s_%s" % (w, s), frame=fr, label=lab) for s, lab in (("none", "nur Wasser"), ("OLN", "Oleat im Wasser"), ("OLA", "Ölsäure im Wasser"),
                                                                                              ("OLNin", "Oleat im Öl"), ("OLAin", "Ölsäure im Öl"))],
              legend=leg, pxrc=16, valign="bottom")


def calcium():
    leg = [(1, "Kette, Membran"), (4, "Kette, Vesikel"), (8, "Ester, Glycerin"), (9, "Phosphat, Carboxylat"), (16, "Ca oder Na (hydratisiert)"), (28, "Füllung")]
    fr = ((0, 1), (0.44, 0.56), (0, 1))
    plate("calcium", [panel("x6/" + k, frame=fr, label=lab) for k, lab in (("CaW", "Calcium"), ("NaW", "Natrium"), ("Ca50", "Calcium und 50 mM CaCl2"))], legend=leg, pxrc=11, bar=10)
    for k in ("CaW", "NaW", "Ca50"):
        if n_snaps("x6/" + k) >= 3:
            plate("calcium_zeit_" + k, [panel("x6/" + k, snap=i, frame=fr) for i in series("x6/" + k, 4)], time=True, legend=leg, pxrc=9, bar=10)


def facing(file, snap=-1):
    """View (az, el) along the thinnest direction of the chain beads of a snapshot: a flat piece is seen from above."""
    src = os.path.join(DATA, file + ".json")
    if not os.path.exists(src):
        return dict(az=0.0, el=0.0)
    n_snaps = len(json.load(open(src))["snaps"])
    P, code, size, _ = R.load(src, snap if snap >= 0 else n_snaps + snap)
    q = P[np.isin(code, (1, 3))]
    w, v = np.linalg.eigh(np.cov((q - q.mean(0)).T))
    n = v[:, 0] * (-1 if v[2, 0] > 0 else 1)
    return dict(az=float(np.degrees(np.arctan2(-n[0], n[1]))), el=float(np.degrees(-np.arcsin(np.clip(n[2], -1, 1)))))


def detergens_rand():
    """Counter-test of experiment 4: patches with free edges over time, end states, random starts."""
    leg = [(1, "Kette des Lipids"), (3, "Kette des Detergens"), (8, "Ester, Ether, Hydroxyl"), (9, "Phosphat, Carboxylat"), (10, "Cholin")]
    for d, lab in (("lmpc", "Lyso-PC"), ("c12eo6", "C12E6"), ("oln", "Oleat")):
        ps = [panel("x4/patch_%s_r4" % d, snap=k, **facing("x4/patch_%s_r4" % d, k)) for k in range(6)]
        plate("rand_zeit_%s_r4" % d, ps, cols=6, legend=leg, pxrc=9, bar=10, time=True)
    ends = [("patch_dmpc", "DMPC allein"), ("patch_lmpc_r05", "Lyso-PC, R = 0,5"), ("patch_lmpc_r1", "Lyso-PC, R = 1"), ("patch_lmpc_r2", "Lyso-PC, R = 2"), ("patch_lmpc_r4", "Lyso-PC, R = 4"),
            ("patch_lmpc_only", "Lyso-PC allein"), ("patch_c12eo6_r1", "C12E6, R = 1"), ("patch_c12eo6_r2", "C12E6, R = 2"), ("patch_c12eo6_r4", "C12E6, R = 4"),
            ("patch_c12eo6_only", "C12E6 allein"), ("patch_oln_r1", "Oleat, R = 1"), ("patch_oln_r2", "Oleat, R = 2"), ("patch_oln_r4", "Oleat, R = 4")]
    plate("rand_ende", [panel("x4/" + k, label=lab, **facing("x4/" + k)) for k, lab in ends], cols=5, legend=leg, pxrc=9, bar=10)
    rs = [("rand_lmpc_r05", "Lyso-PC, R = 0,5"), ("rand_lmpc_r4", "Lyso-PC, R = 4"), ("rand_c12eo6_r05", "C12E6, R = 0,5"), ("rand_c12eo6_r4", "C12E6, R = 4")]
    plate("verteilt_ende", [panel("x4/" + k, label=lab) for k, lab in rs], cols=4, legend=leg, pxrc=11, bar=10)


PLATES = dict(detergens_rand=detergens_rand, dmpc=dmpc, membranen=membranen, fettsaeure=fettsaeure, pore=pore, peptid=peptid, detergens=detergens, tropfen=tropfen, calcium=calcium)

if __name__ == "__main__":
    for name in (sys.argv[1:] or PLATES):
        PLATES[name]()
    f_en.report()
