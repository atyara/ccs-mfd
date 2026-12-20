"""Result page of the method improvement (2026-12-09): viz_method/index.html.

usage: python tools/export_method.py data/znac_fig314.json

Reads the runs of runs/run_m2.sh (runs/m2), the ion-pair analyses (runs/m2/ions*.json), the mesh
check (runs/m2/ewaldcheck.txt), the earlier calmodulin / insulin runs (runs/prot) and the ZnAc
reading (written by tools/heatmap_fit.py to the path given as ZNAC_JSON). The checks of the open
points and the remaining experiments with the revised method (runs/m3) come from
tools/export_method2.py.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_method2 as m2  # noqa: E402
import export_method3 as m3  # noqa: E402

R = "runs/m2"
OUT = "viz_method"
ZNAC_JSON = sys.argv[1] if len(sys.argv) > 1 else None

EXP = dict(area=60.6, tails=25.4, hh=35.3)  # DMPC, 30 C: Kucerka et al., Biophys. J. 88 (2005) 2626
CAM_CRYSTAL = 21.36  # A, heavy atoms and alpha-C of 4BW8 chain B
CAM_THESIS = 23.28  # median at k_BB = 2, thesis fig. 7.6


def de(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def mem(name):
    log = open(f"{R}/log_mem_{name}.txt").read()
    a = float(re.search(r"per leaflet = ([\d.]+) A\^2", log).group(1))
    arc = float(re.search(r"area per lipid: ([\d.]+) r_c\^2", log).group(1))
    t = re.search(r"FWHM tails\) ([\d.]+), total \(head flanks\) ([\d.]+), head-head ([\d.]+)", log)
    rc = float(re.search(r"units: r_c = ([\d.]+) A", log).group(1))
    sps = float(re.search(r"\(([\d.]+) steps/s", log).group(1))
    rows = list(csv.DictReader(open(f"{R}/mem_{name}/observables.csv")))
    kt = float(np.mean([float(r["kT"]) for r in rows[len(rows) // 2:]]))
    ar = np.array([float(r["lx"]) * float(r["ly"]) / 800 for r in rows[len(rows) // 2:]]) * rc * rc
    return dict(area=float(ar.mean()), area_log=a, area_rc=arc, tails=float(t.group(1)), total=float(t.group(2)), hh=float(t.group(3)), rc=rc, sps=sps, kt=kt)


def ions():
    out = {}
    for f in ("ions.json", "ions2.json"):
        for r, run in zip(json.load(open(f"{R}/{f}")), dict(**{"ions.json": ["thesis", "ewald", "off"], "ions2.json": ["thesis_dt01", "ewald_dt01"]})[f]):
            n = len(r["paired"])
            out[run] = float(np.mean(r["paired"][n // 2:]))
    gr = {g["run"].replace("ions_", ""): g for g in json.load(open(f"{R}/ions_gr.json"))}
    return out, gr


def ewald_check():
    rows, cur = [], None
    for ln in open("runs/m3/ewaldcheck.txt"):
        if ln.startswith("=="):
            cur = dict(opt=ln[3:].strip())
            rows.append(cur)
        m = re.search(r"^(\d+) charges \(net ([+-]\d+)\) in ([\d.]+) x ([\d.]+) x ([\d.]+) r_c( \(slab)?", ln)
        if m:
            cur.update(n=int(m.group(1)), net=int(m.group(2)), box=[float(m.group(k)) for k in (3, 4, 5)], slab=bool(m.group(6)))
        m = re.search(r"relative ([\d.e+-]+)\), largest error ([\d.e+-]+)", ln)
        if m:
            cur.update(rel=float(m.group(1)), emax=float(m.group(2)))
        m = re.search(r"mesh spacing <= ([\d.]+)", ln)
        if m:
            cur["h"] = float(m.group(1))
        m = re.search(r"virial (exact|mesh)\s+([-\d.]+) ([-\d.]+) ([-\d.]+)", ln)
        if m:
            cur["w_" + m.group(1)] = [float(m.group(k)) for k in (2, 3, 4)]
        m = re.search(r"pressure error ([-\d.e+]+) kT", ln)
        if m:
            cur["p_err"] = abs(float(m.group(1)))
        m = re.search(r"time: exact sum ([\d.]+) s, mesh \(two force evaluations of the whole system\) ([\d.]+) s", ln)
        if m:
            cur["t_exact"], cur["t_mesh"] = float(m.group(1)), float(m.group(2))
    return rows


def cam(pattern):
    v = []
    for f in sorted(glob.glob(pattern)):
        s = json.load(open(f))["stats"]
        v.append((s["rg"]["med"], s["rg_bb"]["med"]))
    return np.array(v)


def insulin(pattern):
    """Per run: share of the frames of the second half in contact, and whether the molecule
    stays (in contact in at least 90 % of the frames after its first lasting contact)."""
    out = []
    for f in sorted(glob.glob(pattern)):
        j = json.load(open(f))
        c = np.array([fr["mol"][0]["contact"] for fr in j["frames"]], dtype=float)
        im = np.array([fr["mol"][0]["im"] for fr in j["frames"]], dtype=float)
        n = len(c)
        stay = any(c[i:].mean() >= 0.9 for i in range(0, int(0.8 * n)) if c[i])
        out.append(dict(run=os.path.basename(os.path.dirname(f)), frac=float(c[n // 2:].mean()), stay=bool(stay), im=float(im[n // 2:].mean())))
    return out


def bars(rows, ref, unit, vmax, nd=1):
    """rows: (label, value, colour). Dashed marker at `ref`."""
    h = ['<div class="bars">']
    for lab, v, col in rows:
        h.append(f'<span class="l">{lab}</span><span class="t"><i style="width:{100 * v / vmax:.1f}%;--c:{col}"></i><u style="left:{100 * ref / vmax:.1f}%"></u></span><span class="v">{de(v, nd)} {unit}</span>')
    h.append("</div>")
    return "".join(h)


def main():
    M = {k: mem(k) for k in ("thesis", "geom", "new", "new_s2")}
    new = {k: (M["new"][k] + M["new_s2"][k]) / 2 for k in ("area", "tails", "hh", "total", "kt", "sps")}
    paired, gr = ions()
    chk = ewald_check()
    cam_old = cam("runs/prot/cam_k2*/protein.json")
    cam_new = cam("runs/m3/prot/cam_k2_s*/protein.json")
    step_conv = float(re.search(r"1 step = ([\d.]+) ps", open(f"{R}/log_mem_new.txt").read()).group(1))
    C = m2.controls(new["area"], EXP)
    X = m2.experiments()
    H = m2.render_experiments(X)
    T = m2.texts(X, H)
    O = m3.collect()
    SOLVED, F3 = m3.sections(O, X)
    zn = json.load(open(ZNAC_JSON)) if ZNAC_JSON else {}
    G, B, LB = "var(--grey)", "var(--blue)", "var(--lblue)"

    def mbars(key, unit, vmax):
        return bars([("Methode der Arbeit", M["thesis"][key], G), ("neue Einheit und Bindungen", M["geom"][key], LB), ("dazu neue Elektrostatik", new[key], B)], EXP[key], unit, vmax)

    slow = 100 * (1 - new["sps"] / M["thesis"]["sps"])
    base = chk[0]
    chk_rows = []
    names = {"--h-max 0.5": "500 Ionenpaare, Gitterweite 0,5 r<sub>c</sub> (Standard)", "--h-max 0.35": "dieselben, Gitterweite 0,35 r<sub>c</sub>", "--h-max 0.25": "dieselben, Gitterweite 0,25 r<sub>c</sub>",
             "--net 25 --lz 12": "Nettoladung +25, flache Box", "--slab --lz 14": "Schicht zwischen Wänden", "--slab --net 10": "Schicht zwischen Wänden, Nettoladung +10",
             "--pairs 4000 --water 200000": "4000 Ionenpaare in 200 000 Wasser"}
    for c in chk:
        w = "–"
        if "p_err" in c:
            w = de(c["p_err"] * 1e5, 2 if c["p_err"] < 1e-5 else 1) + " · 10<sup>−5</sup>"
        chk_rows.append(f'<tr><td>{names.get(c["opt"], c["opt"])}</td><td class="num">{c["n"]}</td><td class="num">{de(100 * c["rel"], 3)} %</td><td class="num">{de(c["emax"], 4)}</td><td class="num">{w}</td></tr>')

    zn_old = dict([("H2O", 4.7), ("HAc", 5.1), ("Imidazole", 4.7), ("MeOH", 6.7), ("Guanidine", 13.1), ("PrOH", 10.7), ("MeNH2", 17.9), ("AcNH2", 20.3), ("EtNH2", 19.4), ("EtOH", 23.2), ("PhOH", 21.3), ("DMP", 28.5),
                   ("Azolid", 28.9), ("MeAcNH", 32.1), ("MeAc", 46.2), ("TriMeN", 46.8), ("Et", 47.2), ("HAcN", 3.1), ("DMPN", 6.6), ("GuanidineP", 3.1), ("ImidazoleP", 3.0), ("MeNH2P", 3.0), ("PhOHN", 4.2), ("MeSHN", 29.8), ("AzolidP", 6.7), ("TriMeNP", 23.1)])
    zn_lab = {"Et": "Et, Me, Pr, Bu, Ph, CisButene, MeSH, Pyrrole"}
    zn_cells = "".join(f'<tr><td>{zn_lab.get(k, k)}</td><td class="num">{de(zn_old[k])}</td><td class="num">{de(zn[k])}</td><td class="num">{"+" if zn[k] - zn_old[k] > 0.04 else ""}{de(zn[k] - zn_old[k])}</td></tr>' for k in zn_old if k in zn)

    series = [dict(name="Arbeit, dt = 0,04", color="orange", dash=0, pts=list(zip(gr["thesis"]["r"], gr["thesis"]["g"]))),
              dict(name="Arbeit, dt = 0,01", color="orange", dash=1, pts=list(zip(gr["thesis_dt01"]["r"], gr["thesis_dt01"]["g"]))),
              dict(name="neu, dt = 0,04", color="blue", dash=0, pts=list(zip(gr["ewald"]["r"], gr["ewald"]["g"]))),
              dict(name="neu, dt = 0,01", color="blue", dash=1, pts=list(zip(gr["ewald_dt01"]["r"], gr["ewald_dt01"]["g"])))]
    data = dict(gr=series)

    html = rf'''<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MFD-Methode physikalisch nachgeschärft</title>
<meta name="claude:search" content="Bericht über die Verbesserung einer Simulationsmethode (Molekulare Fragmentdynamik, DPD) in einer Rust/CUDA-Engine: reale Längeneinheit, Bindungslängen aus der Molekülgeometrie und Elektrostatik mit verschmierten Ladungen und Ewald-Summe. Zeigt Balkenvergleiche mit Messwerten einer DMPC-Membran, eine Kurve der Ionenpaar-Abstände, Tabellen zur Genauigkeit der Gittersumme und neu abgelesene Parameter. Laborbericht mit Diagrammen und Tabellen.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap" rel="stylesheet">
<style>
/* VOICE  work: a lab report on a method revision, precise and calm (sister page of the reproduction pages)
   IDEA   every change is paired with the measurement or exact result it was checked against
   PICTURE bars with the reference value as a dashed marker; one line chart for the ion pairs
   COLOUR white ground (night: deep slate); grey = method of the thesis, blue = new method, dashed ink = reference
   TYPE   Source Serif 4 for titles + Inter for text and figures
   LAYOUT title, key figures, review table; then one band per change: finding, chart, table */
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#0e1417);--ink:light-dark(#14181b,#e6ecef);--mute:light-dark(#56626b,#9aa8b1);--rule:light-dark(#dfe5e8,#25313a);--panel:light-dark(#f2f5f6,#151e23);--blue:light-dark(#3563d6,#6f93ee);--lblue:light-dark(#9db4ee,#3f5796);--orange:light-dark(#d9770f,#f09a3a);--grey:light-dark(#8a959c,#7d8a92);--ok:light-dark(#1f8a3b,#4cc26a)}}
*{{box-sizing:border-box;min-width:0}}
html{{scroll-padding-top:16px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}}
h1,h2,h3{{font-family:"Source Serif 4",Georgia,serif;font-weight:600;letter-spacing:-.02em;line-height:1.1;text-wrap:balance;margin:0}}
h1{{font-size:clamp(30px,4.2vw,46px);max-width:26ch}}
h2{{font-size:clamp(23px,2.6vw,30px);margin-bottom:10px;max-width:40ch}}
h3{{font-size:clamp(18px,1.9vw,21px);margin:26px 0 8px}}
p{{margin:0 0 12px;max-width:74ch}}
.band{{padding:clamp(26px,4vw,56px) max(5vw,16px)}}
.wrap{{max-width:1180px;margin:0 auto}}
.rule{{border-top:1px solid var(--rule)}}
.lede{{color:var(--mute);margin-top:14px;font-size:17px}}
.sec{{font:600 14px Inter,sans-serif;color:var(--mute);margin-bottom:6px}}
.jump{{margin-top:18px;font-size:15px;color:var(--mute)}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(13em,1fr));margin-top:26px;border-top:2px solid var(--ink)}}
.kpi{{padding:12px 16px 4px 0}}
.kpi b{{display:block;font:600 clamp(24px,2.7vw,32px)/1.1 Inter,sans-serif;letter-spacing:-.02em;font-variant-numeric:tabular-nums;white-space:nowrap}}
.kpi span{{display:block;font-size:14px;color:var(--mute)}}
.tablewrap{{overflow-x:auto;margin-top:8px}}
table{{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%}}
th,td{{padding:7px 10px;text-align:left;border-bottom:1px solid var(--rule);vertical-align:top}}
thead th{{border-bottom:2px solid var(--ink);font-weight:600}}
td.num,th.num{{text-align:right}}
td.num{{white-space:nowrap}}
thead th{{vertical-align:bottom;line-height:1.3}}
table.rev{{min-width:820px}}
table.rev td:first-child{{font-weight:600;white-space:nowrap}}
table.narrow{{width:auto;min-width:min(100%,420px)}}
.three{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px 34px;margin-top:10px}}
.two{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px 34px}}
.mult h4{{margin:0;font-size:15px;font-weight:600}}
.mult p{{font-size:14px;color:var(--mute);margin:0}}
.bars{{display:grid;grid-template-columns:minmax(0,1fr) max-content;gap:3px 12px;align-items:center;margin-top:10px;font-size:14px}}
.bars .l{{grid-column:1/-1;margin-top:6px}}
.bars .t{{height:16px;background:var(--panel);border-radius:3px;position:relative}}
.bars .t i{{position:absolute;left:0;top:0;bottom:0;background:var(--c);border-radius:0 4px 4px 0}}
.bars .t u{{position:absolute;top:-4px;bottom:-4px;width:0;border-left:2px dashed var(--ink)}}
.bars .v{{font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}}
.key{{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;color:var(--mute);margin:10px 0 4px}}
.key i{{display:inline-block;width:22px;height:0;border-top:2.5px solid var(--c);vertical-align:4px;margin-right:6px}}
.key i.d{{border-top-style:dashed}}
.key i.f{{width:10px;height:13px;border:0;background:var(--c);border-radius:2px;vertical-align:-2px}}
.key i.m{{width:0;height:15px;border:0;border-left:2px dashed var(--ink);vertical-align:-3px}}
.fig{{position:relative;height:340px;margin-top:6px}}
.fig>svg{{position:absolute;inset:0;width:100%;height:100%;overflow:visible}}
svg text{{font:13px Inter,sans-serif;fill:var(--mute)}}
svg .lab{{fill:var(--ink);font-weight:600}}
.tip{{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--rule);border-radius:6px;padding:6px 9px;font-size:13px;line-height:1.4;box-shadow:0 2px 10px rgb(0 0 0 / .15);white-space:nowrap;font-variant-numeric:tabular-nums}}
.tip[hidden]{{display:none}}
.cap{{font-size:14px;color:var(--mute);margin-top:8px;max-width:none}}
.note{{background:var(--panel);padding:14px 16px;border-radius:6px;font-size:15px;max-width:none;margin-top:14px}}
pre{{background:var(--panel);padding:12px 14px;border-radius:6px;overflow-x:auto;font:13px/1.5 ui-monospace,Consolas,monospace;margin:8px 0 12px}}
code{{font:13px ui-monospace,Consolas,monospace}}
ul{{margin:0 0 12px;padding-left:20px;max-width:74ch}}
li{{margin-bottom:6px}}
a{{color:inherit}}
@media(max-width:820px){{.three,.two{{grid-template-columns:minmax(0,1fr)}}table{{font-size:13px}}th,td{{padding:6px 5px}}.fig{{height:300px}}}}
</style>
</head>
<body>
<header class="band"><div class="wrap">
<h1>Die MFD-Methode, physikalisch nachgeschärft: Länge, Bindungen und Elektrostatik</h1>
<p class="lede">Durchsicht der Engine und des Modells der Arbeit. Die Engine rechnet richtig; drei Annahmen des Modells sind durch physikalisch begründete ersetzt und an Messwerten, an der Kristallstruktur und an exakten Summen geprüft. Alle Versuche der Arbeit sind mit der neuen Methode wiederholt; die danach offenen Punkte sind einzeln nachgerechnet.</p>
<div class="kpis">
<div class="kpi"><b>{de(new["area"])} Å²</b><span>Fläche pro DMPC-Lipid, spannungsfrei. Experiment {de(EXP["area"])} Å², Methode der Arbeit {de(M["thesis"]["area"])} Å²</span></div>
<div class="kpi"><b>{de(100 * paired["ewald"], 0)} % / {de(100 * paired["ewald_dt01"], 0)} %</b><span>gepaarte Ionen bei dt = 0,04 und 0,01. Mit der Elektrostatik der Arbeit {de(100 * paired["thesis"], 0)} % und {de(100 * paired["thesis_dt01"], 0)} %</span></div>
<div class="kpi"><b>{de(cam_new[:, 0].mean(), 2)} Å</b><span>Gyrationsradius von Calmodulin. Kristallstruktur {de(CAM_CRYSTAL, 2)} Å, bisher {de(cam_old[:, 0].mean(), 1)} Å</span></div>
<div class="kpi"><b>{de(100 * base["rel"], 2)} %</b><span>Kraftfehler der schnellen Gittersumme gegenüber der exakten Ewald-Summe</span></div>
</div>
<p class="jump">Springen zu: <a href="#befund">Durchsicht</a> · <a href="#membran">Membran</a> · <a href="#elektro">Elektrostatik</a> · <a href="#protein">Proteine</a> · <a href="#parameter">Parameter</a> · <a href="#geprueft">Geprüft</a> · <a href="#versuche">Versuche</a> · <a href="#geloest">Offene Punkte</a> · <a href="#offen">Offen</a> · <a href="#nutzen">Aufruf</a></p>
</div></header>

<section id="befund" class="band rule"><div class="wrap">
<p class="sec">Durchsicht des Projekts</p>
<h2>Die Engine rechnet richtig; die Schwächen lagen in drei Annahmen des Modells</h2>
<p>Integrator, Thermostat, Paarkräfte und Barostat halten der Prüfung stand: Der Druck der reinen DPD-Flüssigkeit ist 23,654 (Literatur 23,65), die Temperatur liegt in der Membran etwa 1 % über dem Sollwert. Die Abweichungen von Messwerten kommen aus dem Modell, nicht aus der Numerik.</p>
<div class="tablewrap"><table class="rev">
<thead><tr><th>Baustein</th><th>Befund</th><th>Änderung</th><th>Geprüft an</th></tr></thead>
<tbody>
<tr><td>Längeneinheit</td><td>r<sub>c</sub> folgt aus lösungsmittelzugänglichen Fragmentvolumina. Für Wasser sind das 119,5 Å³, das Vierfache des realen Volumens. Für DMPC ergibt das r<sub>c</sub> = 7,38 Å.</td><td>r<sub>c</sub> aus dem realen Volumen pro Bead: Molekülvolumen geteilt durch die Zahl der Beads, mal Dichte 3. Für DMPC (1101 Å³, 16 Beads) 5,91 Å.</td><td>Fläche und Dicke der DMPC-Membran</td></tr>
<tr><td>Bindungslängen</td><td>Summe der Kugelradien derselben Volumina: 1,0 bis 1,2 r<sub>c</sub>, etwa das 2,4-Fache des realen Abstands zweier Fragmente einer Kette.</td><td>Abstand der Fragmentmitten im realen Molekül: 1,27 Å je Schweratom auf dem Bindungspfad.</td><td>C<sub>2</sub>–C<sub>2</sub> 2,54 Å, Cα–Cα 3,8 Å, P–N 4,5 Å</td></tr>
<tr><td>Elektrostatik</td><td>Punktladungen mit Kraftdeckel 100, abgeschnitten bei 5 r<sub>c</sub>. Der Kern ist 19 kT tief und schmaler als ein Zeitschritt. Dazu a<sub>ij</sub> = 50 und 1 für geladene Paare, die die Coulomb-Kraft ein zweites Mal enthalten.</td><td>Gauß-förmige Ladungswolken (Breite 0,5 r<sub>c</sub>), Summe über alle periodischen Bilder (Ewald), Kopplung aus der Bjerrum-Länge von Wasser. a<sub>ij</sub> geladener Paare von den ungeladenen Stammfragmenten.</td><td>Madelung-Konstante, exakte Ewald-Summe, Zeitschritt-Test</td></tr>
<tr><td>Nettoladung</td><td>Geladene Proteine ohne Gegenionen. Das Abschneiden bei 5 r<sub>c</sub> wirkte wie eine grobe Abschirmung.</td><td>Hydratisierte Ionen (geladene Wasser-Beads) als Gegenionen und Salz, Option <code>--ions</code>.</td><td>Calmodulin (Ladung −25)</td></tr>
<tr><td>Wände in z</td><td>Für Schichtsysteme gab es keine passende Summe.</td><td>Ewald-Summe mit leerem Raum über der Schicht, Dipol- und Nettoladungskorrektur.</td><td>exakte Summe, unabhängig von der Lücke</td></tr>
<tr><td>ZnAc-Parameter</td><td>Aus den Farben von Abb. 3.14 geschätzt, auf etwa ±5.</td><td>Farbskala an 487 Zellen mit bekanntem Wert kalibriert, Lesefehler etwa ±1.</td><td>Streuung der Kalibrierung 0,3 bis 0,5</td></tr>
<tr><td>Fixierte Beads</td><td>Der Thermostat rechnete für fixierte Beads mit einer vorhergesagten Geschwindigkeit; die Temperaturanzeige zählte sie mit.</td><td>Fixierte Beads ruhen auch für den Thermostat und zählen nicht zu den Freiheitsgraden.</td><td>{T["fix_cell"]}</td></tr>
</tbody></table></div>
</div></section>

<section id="membran" class="band rule"><div class="wrap">
<p class="sec">Längeneinheit und Bindungen</p>
<h2>Mit realer Längeneinheit und realen Bindungslängen trifft die spannungsfreie DMPC-Membran die Messwerte</h2>
<p>1600 DMPC in 200 000 Wasser-Beads, Barostat auf Spannung null, 100 000 Schritte, Mittel über die zweite Hälfte. Die gestrichelte Marke ist der Messwert für DMPC bei 30 °C; gerechnet ist bei 37 °C, wo die Fläche etwa 1 Å² größer ist.</p>
<div class="three">
<div class="mult"><h4>Fläche pro Lipid</h4><p>je Schicht, Å²</p>{mbars("area", "Å²", 90)}</div>
<div class="mult"><h4>Dicke der Kettenregion</h4><p>Halbwertsbreite der Kettendichte, Å; Messwert 2 D<sub>C</sub></p>{mbars("tails", "Å", 60)}</div>
<div class="mult"><h4>Kopf-Kopf-Abstand</h4><p>Abstand der Kopfgruppenmaxima, Å; Messwert D<sub>HH</sub></p>{mbars("hh", "Å", 60)}</div>
</div>
<div class="key"><span><i class="f" style="--c:var(--grey)"></i>Methode der Arbeit</span><span><i class="f" style="--c:var(--lblue)"></i>neue Einheit und Bindungen</span><span><i class="f" style="--c:var(--blue)"></i>dazu neue Elektrostatik (Mittel aus 2 Läufen)</span><span><i class="m"></i>Experiment (Kučerka et al. 2005)</span></div>
<p class="cap">Die Fläche liegt jetzt {de(abs(new["area"] - EXP["area"]))} Å² neben dem Messwert statt {de(M["thesis"]["area"] - EXP["area"])} Å² darüber. Die Membran bleibt etwa {de(100 * (new["tails"] / EXP["tails"] - 1), 0)} % (Ketten) und {de(100 * (new["hh"] / EXP["hh"] - 1), 0)} % (Kopf-Kopf) zu dick. Die beiden Läufe der neuen Methode unterscheiden sich um {de(abs(M["new"]["area"] - M["new_s2"]["area"]))} Å².</p>
<p>Den Ausschlag geben die Bindungen: Mit realer Einheit, aber den alten Bindungslängen, wäre die Fläche 45,7 Å² (ein Lauf über 40 000 Schritte). Die Elektrostatik verschiebt sie um weitere {de(new["area"] - M["geom"]["area"])} Å². Die Temperatur liegt mit der neuen Methode {de(100 * (new["kt"] / 1.0403 - 1))} % über dem Sollwert, mit der alten {de(100 * (M["thesis"]["kt"] / 1.0403 - 1))} %: Die kürzeren Bindungen schwingen weniger gegen den Zeitschritt.</p>
</div></section>

<section id="elektro" class="band rule"><div class="wrap">
<p class="sec">Elektrostatik</p>
<h2>Mit der Elektrostatik der Arbeit hängt das Ergebnis vom Zeitschritt ab, mit der neuen nicht</h2>
<p>1000 Ionenpaare Methylammonium und Acetat in 100 000 Wasser-Beads, als enge Paare gestartet. Gezeigt ist, wie viel häufiger als im Mittel ein Anion im Abstand r von einem Kation liegt.</p>
<div class="fig" id="gr" role="img" aria-label="Paarverteilung Kation–Anion für die Elektrostatik der Arbeit und die neue, je bei zwei Zeitschritten"></div>
<div class="key"><span><i style="--c:var(--orange)"></i>Arbeit, dt = 0,04</span><span><i class="d" style="--c:var(--orange)"></i>Arbeit, dt = 0,01</span><span><i style="--c:var(--blue)"></i>neu, dt = 0,04</span><span><i class="d" style="--c:var(--blue)"></i>neu, dt = 0,01</span></div>
<p class="cap">Senkrechte Achse logarithmisch. Mit den Parametern der Arbeit sitzen die Gegenionen bei kleinem Zeitschritt zu über 90 % im Kern des Potentials (Abstand unter 0,1 r<sub>c</sub>); beim Zeitschritt der Arbeit springen sie über diesen Kern hinweg.</p>
<div class="two">
<div>
<h3>Anteil der Kationen mit einem Anion näher als 1 r<sub>c</sub></h3>
{bars([("Arbeit, dt = 0,04", 100 * paired["thesis"], "var(--orange)"), ("Arbeit, dt = 0,01", 100 * paired["thesis_dt01"], "var(--orange)"), ("neu, dt = 0,04", 100 * paired["ewald"], B), ("neu, dt = 0,01", 100 * paired["ewald_dt01"], B)], 11.6, "%", 100, 0)}
<p class="cap">Gestrichelt: 11,6 % bei rein zufälliger Verteilung.</p>
</div>
<div>
<h3>Warum der alte Ansatz nicht konvergiert</h3>
<p>Zwei entgegengesetzte Punktladungen gewinnen bis zum Kontakt 19 kT; die weiche DPD-Abstoßung (hier a<sub>ij</sub> = 1) hält sie nicht auseinander. Im Gleichgewicht wären fast alle Ionen gepaart. Der Kern ist aber nur 0,1 r<sub>c</sub> breit, und ein Bead legt pro Schritt etwa 0,04 r<sub>c</sub> zurück. Was herauskommt, bestimmt der Integrator.</p>
<p>Die Ladungswolke begrenzt den Gewinn auf 1,4 kT, die Größenordnung eines realen Kontaktionenpaars in Wasser. Die Paarung ist dann unabhängig vom Zeitschritt und nur wenig höher als zufällig, wie für ein gelöstes Salz bei 0,24 mol/l zu erwarten.</p>
</div>
</div>

<h3>Die Gittersumme stimmt mit der exakten Ewald-Summe überein</h3>
<p>Die Wechselwirkung zweier Wolken ist Γ q<sub>i</sub> q<sub>j</sub> erf(r / 2σ) / r. Ihre Summe über alle periodischen Bilder ist genau der reziproke Teil einer Ewald-Summe mit α = 1 / 2σ; ein Abschneideradius entfällt. Die Engine wertet sie auf einem Gitter aus (B-Splines 6. Ordnung, zwei schnelle Fourier-Transformationen pro Schritt auf der Grafikkarte). Geprüft ist die Referenzsumme an der Madelung-Konstante von Kochsalz (1,747565, auf 10<sup>−6</sup> getroffen) und an numerischen Ableitungen der Energie, die Gittersumme an der Referenzsumme:</p>
<div class="tablewrap"><table>
<thead><tr><th>Testsystem</th><th class="num">Ladungen</th><th class="num">Kraftfehler (rms, relativ)</th><th class="num">größter Fehler</th><th class="num">Fehler im Druck (kT/r<sub>c</sub>³)</th></tr></thead>
<tbody>{"".join(chk_rows)}</tbody></table></div>
<p class="cap">Kräfte in DPD-Einheiten; die mittlere Kraft auf eine Ladung ist 0,7. Der Druck der Flüssigkeit ist etwa 23 kT/r<sub>c</sub>³; für Schichten zwischen Wänden wird der Druck der Gittersumme nicht gebraucht. Die exakte Summe für 8000 Ladungen dauert {de(chk[-1]["t_exact"], 1)} s, zwei vollständige Kraftberechnungen mit der Gittersumme zusammen {de(1000 * chk[-1]["t_mesh"], 0)} ms.</p>
<p>Die Rechenzeit pro Schritt steigt für die Membran um {de(slow, 0)} % ({de(M["thesis"]["sps"], 0)} auf {de(new["sps"], 0)} Schritte pro Sekunde bei 225 600 Beads).</p>
</div></section>

<section id="protein" class="band rule"><div class="wrap">
<p class="sec">Proteinstruktur</p>
<h2>{T["prot_h2"]}</h2>
<div class="two">
<div>
<h3>Calmodulin mit Stabilisierungspotentialen (k = 2)</h3>
{bars([("Arbeit (Abb. 7.6)", CAM_THESIS, G), ("Methode der Arbeit", float(cam_old[:, 0].mean()), LB), ("neue Methode", float(cam_new[:, 0].mean()), B)], CAM_CRYSTAL, "Å", 30, 2)}
<p class="cap">Gyrationsradius aller Fragmente, Median über die Zeit, Mittel über je 3 Läufe. Gestrichelt: {de(CAM_CRYSTAL, 2)} Å, alle Schweratome der Kristallstruktur 4BW8.</p>
<p>Das Rückgrat lag schon immer auf dem Kristallwert, weil die Potentiale es dort halten. Die Seitenketten standen aber an Bindungen, die im Verhältnis zum Protein mehr als doppelt so lang waren wie in Wirklichkeit, und blähten das Protein um etwa 1 Å auf. Mit realen Bindungslängen verschwindet der Überschuss. Gerechnet ist mit 25 Gegenionen und 150 mmol/l Salz.</p>
</div>
<div>
<h3>Gyrationsradius gegen die Kraftkonstante der Potentiale</h3>
{H.get("cam", "")}
{T["cam_p"]}
</div>
</div>
{T["hb"]}
</div></section>

<section id="parameter" class="band rule"><div class="wrap">
<p class="sec">Geschätzte Parameter</p>
<h2>ZnAc: Die Farbkarte der Arbeit lässt sich auf etwa ±1 ablesen; die Werte ändern sich um höchstens {de(max(abs(zn[k] - zn_old[k]) for k in zn_old if k in zn))}</h2>
<p>Zinkacetat steht in keinem verfügbaren Parametersatz, nur als Zeile in den Farbkarten der Abbildungen 3.13 und 3.14. Für die neue Ablesung ist die Farbskala von Abb. 3.14 an allen 487 Zellen kalibriert, deren Wert aus dem Satz AA_V01 bekannt ist. Am besten passt die Spalte für 310 K, mit einer Streuung von 0,3 bis 0,5 und einem größten Fehler von 2,0.</p>
<div class="tablewrap"><table class="narrow">
<thead><tr><th>ZnAc gegen</th><th class="num">bisher</th><th class="num">neu</th><th class="num">Änderung</th></tr></thead>
<tbody>{zn_cells}</tbody></table></div>
<p class="cap">a<sub>ij</sub> in DPD-Einheiten; der Wert gleicher Fragmente ist 23,03. Die acht unpolaren Partner haben in der Abbildung exakt dieselbe Farbe.</p>
<div class="note">Zwei Dinge bleiben unsicher und lassen sich aus der Arbeit nicht klären. Erstens zeigt Abb. 3.13, auf dieselbe Weise kalibriert, für vier Partner eine andere ZnAc-Zeile (DMP 37, Azolidin 38, Methylacetamid 35, Ethanol 19): Die Parameter wurden zwischen den beiden Abbildungen geändert; verwendet ist die spätere. Zweitens weicht in Abb. 3.14 die Zeile des Thiolat-Fragments vom Satz AA_V01 ab; sie ist aus der Kalibrierung herausgenommen.</div>
<h3>Methan gegen Luft bleibt ohne Quelle</h3>
<p>Für die Tensidversuche (Kapitel 4) fehlt weiter der Wert für Methan gegen die Luft-Beads. Besser schätzen lässt er sich nicht: Luft ist in diesem Modell eine Flüssigkeit mit der Dichte von Wasser, und für eine solche gibt es keine Mischungsenergie, aus der ein a<sub>ij</sub> folgen würde. Physikalisch richtig wäre eine Gasphase ohne Beads (Vielkörper-DPD); das ist eine andere Methode.</p>
</div></section>

<section id="geprueft" class="band rule"><div class="wrap">
<p class="sec">Die offenen Punkte der ersten Fassung</p>
<h2>Virial, Wolkenbreite, a<sub>ij</sub> und Zeitschritt ändern das Ergebnis nicht; die Dicke der Ketten hängt am einheitlichen Bead-Volumen, die Zeitskala an der einheitlichen Reibung</h2>
{m2.render_controls(C, new, EXP, step_conv)}
{m2.fix_block(X)}
</div></section>

<section id="versuche" class="band rule"><div class="wrap">
<p class="sec">Die übrigen Versuche der Arbeit mit der neuen Methode</p>
{T["versuche"]}
</div></section>

<section id="geloest" class="band rule"><div class="wrap">
<p class="sec">Die offenen Punkte der zweiten Fassung</p>
<h2>{m3.headline(F3)}</h2>
<p>Die zweite Fassung dieser Seite schloss mit elf offenen Punkten. Jeder ist hier mit einem physikalisch begründeten Ansatz nachgerechnet und an Messwerten geprüft; angepasst ist nirgends an das Ergebnis, das herauskommen soll. Wo der Ansatz das Modell erweitert, steht es dabei.</p>
{m3.overview(F3)}
{SOLVED}
</div></section>

<section id="offen" class="band rule"><div class="wrap">
<p class="sec">Grenzen</p>
<h2>Was offen bleibt</h2>
{m3.OFFEN}
</div></section>

<section id="nutzen" class="band rule"><div class="wrap">
<p class="sec">Aufruf</p>
<h2>Die neue Methode ist eine Option; ohne sie rechnet die Engine wie bisher</h2>
<pre>mfd membrane --lipids 1600 --barostat tension --bead-volume 68.8 --bonds geom --elec ewald
mfd protein  --model models/cam.txt --kbb 2 --bead-volume 54.4 --bonds geom --elec ewald --ions 150
mfd protein  --mode zn --wall-z --model models/ins_wt.txt --bead-volume 60 --bonds geom --elec ewald --ions 150 --zn 2360 --water 270000
mfd protein  --mode zn --wall-z --model models/ins_wt.txt --bead-volume 60 --bonds geom --elec ewald --ions 150 --zn 1000 --water 270000 --anchor ZnRi2 --height 2.9
mfd protein  --mode zn --wall-z --model models/ins_his8.txt --bead-volume 60 --bonds geom --elec ewald --ions 150 --zn 1000 --water 270000 --wall-beads Et --height 2.9
mfd protein  --model models/hb.txt --water 100000 --kbb 2 --bb-inter 8 --bead-volume 55 --bonds geom --elec ewald --ions 150
mfd surfactant --chain 12 --n 2000 --water-air 140.3 --me-air 43.9 --dme-air 44.3 --meoh-air 42.7 --bead-volume 45 --bonds geom
mfd ewaldcheck [--slab] [--net 25] [--h-max 0.35]</pre>
<ul>
<li><code>--bead-volume V</code>: reales Volumen pro Bead in Å³ (Molekülvolumen durch Zahl der Beads); daraus r<sub>c</sub> = (3 V)<sup>1/3</sup>. Verwendet: Lipide 68,8, Calmodulin 54,4, Hämoglobin 55, Systeme mit Zinkricinoleat 60, Tenside 45.</li>
<li><code>--bonds geom</code>: Bindungslängen aus der Molekülgeometrie.</li>
<li><code>--elec ewald</code>: Ladungswolken mit Ewald-Summe; <code>--charge-sigma</code> setzt die Breite, <code>--h-max</code> die Gitterweite, <code>--charge-aij thesis</code> behält 50 und 1 für geladene Paare.</li>
<li><code>--ions c</code>: Gegenionen und c mmol/l Salz als hydratisierte Ionen, in allen Systemen mit Wasser. Die Ionen behalten gegenüber allen Fragmenten die a<sub>ij</sub> von Wasser.</li>
<li><code>--zn N</code> und <code>--layer mono|bilayer</code>: Menge und Startanordnung des Zinkricinoleats.</li>
<li><code>--anchor ZnRi2</code>: hält das letzte Bead (Kettenende) jedes Zinkricinoleat-Moleküls für den ganzen Lauf fest. <code>--height h</code>: Starthöhe des Proteins über der Schicht in nm.</li>
<li><code>--barostat tension --baro-gamma g</code>: vorgegebene Membranspannung in kT/r<sub>c</sub>².</li>
<li><code>--a-shift x</code>: hebt alle a<sub>ij</sub> um x an (Probe zur Kompressibilität).</li>
<li><code>--type-volumes Et=59.6,MeAc=96.6,…</code>: Volumen einzelner Fragmente in Å³; ihre a<sub>ij</sub> werden bei gleichem Druck und gleichem Flory-Huggins-Parameter neu gesetzt.</li>
<li><code>--gamma-ss g</code>, <code>--gamma-sw g</code>: Reibung zwischen Beads gelöster Moleküle und zwischen ihnen und Wasser; mit hohen Werten den Zeitschritt senken (<code>--dt</code>).</li>
<li><code>--wall-beads Et</code>: Oberfläche aus festen Beads am Boden (mit <code>--wall-z</code>). <code>--anchor-spring</code> mit <code>--anchor ZnRi2</code>: Kettenende an einem festen Bead mit Bindungsfeder.</li>
<li><code>--bb-inter d</code>: Kontaktfedern zwischen Cα verschiedener Ketten, die in der Struktur näher als d Å liegen; <code>--k-inter</code> setzt ihre Federkonstante.</li>
<li><code>--water-air</code>, <code>--me-air</code>, <code>--dme-air</code>, <code>--meoh-air</code>: Abstoßung der Flüssigkeits-Beads gegen die Luft-Beads (Tenside).</li>
<li>Auswertung: Die Umgebungsvariable <code>MFD_CONTACT_A=7.5</code> (<code>zn_analysis.py</code>, <code>protein_analysis.py</code>) und <code>MFD_KB1_A=7.5</code> (<code>kalata_analysis.py</code>) halten die Kontaktabstände bei ihrer Länge in der Einheit der Arbeit, damit Läufe mit verschiedenem r<sub>c</sub> vergleichbar sind. <code>MFD_ZNAC=first</code> rechnet mit der ersten Ablesung der ZnAc-Werte.</li>
</ul>
<p class="cap">Quellen im Projekt: <code>src/ewald.rs</code> (Summe, Tests), <code>src/gpu_kernels.cu</code> (Gitter), <code>tools/heatmap_cells.py</code> und <code>tools/heatmap_fit.py</code> (Farbkarte), <code>tools/diffusion.py</code>, <code>tools/ions_screen.py</code>, <code>tools/zn_layer.py</code> (Prüfungen), <code>runs/run_m2.sh</code>, <code>runs/run_m3_sigma.sh</code>, <code>runs/run_m3.sh</code>, <code>runs/run_m3b.sh</code>, <code>runs/run_m4.sh</code> bis <code>run_m4e.sh</code> und <code>runs/run_m5a.sh</code> bis <code>run_m5l.sh</code> (Läufe dieser Seite); <code>tools/mech_analysis.py</code>, <code>tools/friction_analysis.py</code>, <code>tools/kalata_clusters.py</code> (Auswertung der offenen Punkte).</p>
</div></section>

<script type="application/json" id="data">{json.dumps(data, separators=(",", ":"))}</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const NS = 'http://www.w3.org/2000/svg';
const el = (n, a, t) => {{ const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (t != null) e.textContent = t; return e; }};
const fmt = v => v >= 100 ? String(Math.round(v)).replace(/\B(?=(\d{{3}})+(?!\d))/g, ' ') : v.toFixed(v >= 10 ? 1 : 2).replace('.', ',');
function grChart(host) {{
  host.textContent = '';
  const W = host.clientWidth, H = host.clientHeight, m = {{l: 58, r: 16, t: 30, b: 40}};
  const s = el('svg', {{viewBox: `0 0 ${{W}} ${{H}}`}}); host.appendChild(s);
  const x0 = 0, x1 = 3, y0 = Math.log10(0.05), y1 = Math.log10(1e5);
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (Math.log10(Math.max(v, 0.05)) - y0) / (y1 - y0) * (H - m.t - m.b);
  for (const e of [-1, 0, 1, 2, 3, 4, 5]) {{
    const v = 10 ** e, y = Y(v);
    s.appendChild(el('line', {{x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: 'var(--rule)', 'stroke-width': e === 0 ? 1.5 : 1}}));
    s.appendChild(el('text', {{x: m.l - 8, y: y + 4, 'text-anchor': 'end'}}, e < 0 ? '0,1' : String(v).replace(/\B(?=(\d{{3}})+(?!\d))/g, ' ')));
  }}
  for (const v of [0, 0.5, 1, 1.5, 2, 2.5, 3]) s.appendChild(el('text', {{x: X(v), y: H - m.b + 18, 'text-anchor': 'middle'}}, String(v).replace('.', ',')));
  const xl = el('text', {{x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'lab'}}); xl.innerHTML = 'Abstand Kation–Anion in r<tspan dy="4" font-size="10">c</tspan>'; s.appendChild(xl);
  s.appendChild(el('text', {{x: 0, y: 13, class: 'lab'}}, 'relative Häufigkeit g(r)'));
  for (const q of D.gr) {{
    const d = q.pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('');
    s.appendChild(el('path', {{d, fill: 'none', stroke: `var(--${{q.color}})`, 'stroke-width': 2, 'stroke-dasharray': q.dash ? '6 4' : '', 'stroke-linejoin': 'round'}}));
  }}
  const cross = el('line', {{y1: m.t, y2: H - m.b, stroke: 'var(--mute)', 'stroke-width': 1, visibility: 'hidden'}}); s.appendChild(cross);
  const tip = document.createElement('div'); tip.className = 'tip'; tip.hidden = true; host.appendChild(tip);
  const hit = el('rect', {{x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent'}}); s.appendChild(hit);
  const move = ev => {{
    const r = host.getBoundingClientRect(), px = ev.clientX - r.left;
    const n = D.gr[0].pts.length, i = Math.max(0, Math.min(n - 1, Math.round((px - m.l) / (W - m.l - m.r) * (x1 - x0) / (x1 / n) - 0.5)));
    const rx = D.gr[0].pts[i][0];
    cross.setAttribute('x1', X(rx)); cross.setAttribute('x2', X(rx)); cross.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>r = ${{rx.toFixed(3).replace('.', ',')}} r<sub>c</sub></b><br>` + D.gr.map(q => `${{q.name}}: ${{fmt(q.pts[i][1])}}`).join('<br>');
    tip.hidden = false;
    const tw = tip.offsetWidth; tip.style.left = Math.min(W - tw - 4, Math.max(4, X(rx) + 12)) + 'px'; tip.style.top = (m.t + 6) + 'px';
  }};
  hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
  hit.addEventListener('pointerleave', () => {{ tip.hidden = true; cross.setAttribute('visibility', 'hidden'); }});
}}
const host = document.getElementById('gr');
new ResizeObserver(() => grChart(host)).observe(host);
</script>
</body>
</html>
'''
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8", newline="\n").write(html)
    print("membrane", {k: {a: round(b, 2) for a, b in v.items()} for k, v in M.items()})
    print("new mean", {a: round(b, 2) for a, b in new.items()})
    print("paired", {k: round(v, 3) for k, v in paired.items()})
    print("cam old", cam_old.mean(0).round(2), "new", cam_new.mean(0).round(2))
    print("controls", {k: v for k, v in C.items() if not k.endswith("_bars")})
    print("written", os.path.join(OUT, "index.html"), len(html))


if __name__ == "__main__":
    main()
