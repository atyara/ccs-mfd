"""Open points of the method page, solved on a physical basis (runs/m5 and the added seeds in
runs/m3): data and texts of the section. Imported by export_method.py.

usage (check): python tools/export_method3.py
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import export_method2 as m2  # noqa: E402
import friction_analysis as fa  # noqa: E402

R5, R3 = "runs/m5", "runs/m3"
KB = 1.380649e-23
de, num, table = m2.de, m2.num, m2.table


def jload(f):
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None


def core_density(run):
    f = os.path.join(run, "profiles.csv")
    if not os.path.exists(f):
        return None
    h = open(f).readline().strip().split(",")
    d = np.loadtxt(f, delimiter=",", skiprows=1)
    c = np.argsort(np.abs(d[:, 0]))[:5]
    return float(d[c, h.index("Et")].mean())


def volumes():
    def one(run):
        v = fa.log_values(run)
        if "area" not in v:
            return None
        v["core"] = core_density(run)
        v["rc"] = json.load(open(run + "/meta.json"))["rc_angstrom"]
        return v
    ref = [x for x in (one("runs/m2/mem_new"), one("runs/m2/mem_new_s2")) if x]
    new = [x for x in (one(f"{R5}/mem_volk_s{s}") for s in (1, 2, 3)) if x]
    log = open(f"{R5}/log_mem_volk_s1.txt", encoding="utf-8", errors="replace").read() if os.path.exists(f"{R5}/log_mem_volk_s1.txt") else ""
    par = {m.group(1): dict(v=float(m.group(2)), rho=float(m.group(3)), aii=float(m.group(5)), aw0=float(m.group(6)), aw=float(m.group(7)))
           for m in re.finditer(r"^\s+(\w+): ([\d.]+) A\^3, pure density ([\d.]+), a_ii ([\d.]+) -> ([\d.]+), a\(H2O\) ([\d.]+) -> ([\d.]+)", log, re.M)}
    mean = lambda rows, k: float(np.mean([r[k] for r in rows])) if rows else None
    return dict(flips_ref=rng([x["flips"] for x in ref], 0), ref={k: mean(ref, k) for k in ("area", "chain", "hh", "core")}, new={k: mean(new, k) for k in ("area", "chain", "hh", "core")}, runs=new, par=par,
                n_ref=len(ref), rc=ref[0]["rc"] if ref else None)


def friction():
    rows = []
    for n in ("ref", "gs20", "gs60", "gs100", "gs250"):
        run = f"{R5}/mem_{n}"
        if not os.path.exists(run + "/summary.json"):
            continue
        f = run + "/friction.json"
        r = jload(f) or fa.analyse(run)
        r.setdefault("g_ss", 4.326)
        m = re.search(r"^done: (\d+) steps", open(f"{R5}/log_mem_{n}.txt", encoding="utf-8", errors="replace").read(), re.M)
        r["steps"] = int(m.group(1)) if m else 0
        rows.append(r)
    return rows


def mechanics():
    rows = []
    for f in sorted(glob.glob(f"{R5}/mem_g[0-9]*/mech.json")) + sorted(glob.glob(f"{R5}/mem_n*/mech.json")) + [f"{R5}/mem_ref/mech.json"]:
        j = jload(f)
        if j:
            pr = j.pop("pores", None) or []
            big = [i for i, x in enumerate(pr) if x >= 5.0]
            j["t_tear"] = big[0] * 1200 if big else None
            j["kind"] = "n" if "mem_n" in f else "g"
            rows.append(j)
    return rows


def air():
    out = []
    for f in glob.glob(f"{R5}/air_a*/surf.json"):
        j = json.load(open(f))
        out.append((float(re.search(r"air_a(\d+)", f.replace("\\", "/")).group(1)), j["gamma_raw"], j["gamma_sem"], j["rc"]))
    return sorted(out)


def surf():
    rows = []
    for x in (6, 12, 16):
        for n in (0, 400, 1000, 1500, 2000, 2500, 3000):
            j = jload(f"{R5}/surf_c{x}_{n}/surf.json")
            if j:
                rows.append(dict(x=x, n=n, **{k: j[k] for k in ("gamma_raw", "gamma_sem", "coverage", "in_micelles", "rc")}))
    return rows


def ves_series(run):
    f = f"{run}/membrane.csv"
    if not os.path.exists(f):
        return None
    rows = list(csv.DictReader(open(f)))
    return [(int(float(r["step"])), int(float(r["n_aggregates"])), int(float(r["largest_aggregate"]))) for r in rows]


def salt():
    out = {}
    for k in (0, 2):
        for c in (0, 150, 500):
            v = m2.protein_med(f"{R5}/prot/cam_k{k}_i{c}_s*/protein.json")
            if len(v):
                out[(k, c)] = [float(x) for x in v]
    return out


def hb():
    def one(f):
        j = jload(f)
        if not j:
            return None
        st, cr = j["stats"], j["crystal"]
        pairs = ("d12", "d13", "d14", "d23", "d24", "d34")
        return dict(rg=st["rg"]["med"], sd=st["rg"]["sd"], bb=st["rg_bb"]["med"], bb0=cr["rg_bb"], rg0=cr["rg"], shift=float(np.mean([abs(st[k]["med"] - cr[k]) for k in pairs])),
                    dmax=max(st[k]["med"] for k in pairs), dmax0=max(cr[k] for k in pairs),
                    worst=max(abs(st[k]["med"] - cr[k]) for k in pairs))
    out = dict(none=one(f"{R3}/prot/hb/protein.json"))
    for c in (8, 10):
        out[c] = one(f"{R5}/prot/hb_c{c}/protein.json")
        log = f"{R5}/prot/log_hb_c{c}.txt"
        if out[c] and os.path.exists(log):
            m = re.search(r"closer than [\d.]+ A\): (\d+)", open(log, encoding="utf-8", errors="replace").read())
            out[c]["springs"] = int(m.group(1)) if m else None
    return out


def zinc():
    Z = dict(layer={}, his={}, mix={}, ins={})
    for key, run in (("wall", f"{R5}/znw_his8"), ("spring", f"{R5}/zns_his8"), ("fixed", "runs/m4/zn_his8")):
        j = jload(run + "/layer.json")
        Z["layer"][key] = j["states"][-1] if j else None
    for key, pat in (("wall", f"{R5}/znw_his%d"), ("spring", f"{R5}/zns_his%d"), ("fixed", "runs/m4/zn_his%d")):
        for n in (6, 8, 10):
            j = jload((pat % n) + "/zn_A.json")
            if j:
                Z["his"][(key, n)] = j["end"]
    for key, pat in (("wall", f"{R5}/znw_mix_%s"), ("fixed", "runs/m4/zn_mix_%s")):
        for p in ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp"):
            j = jload((pat % p) + "/zn_A.json")
            if j:
                Z["mix"][(key, p)] = j["end"]
    for key, pat in (("wall", f"{R5}/prot/insw_%s_s*/protein_A.json"), ("spring", f"{R5}/prot/inss_%s_s*/protein_A.json"), ("fixed", "runs/m4/prot/insh_%s_s*/protein_A.json"),
                     ("wall0", f"{R5}/prot/insw0_%s_s*/protein_A.json")):
        for k in ("wt", "his6", "his8"):
            r = m2.insulin_runs(pat % k)
            if r:
                Z["ins"][(key, k)] = r
    Z["ins_mix"] = {key: m2.insulin_mix(pat) for key, pat in (("wall", f"{R5}/prot/insw_mix_s*/protein_A.json"), ("fixed", "runs/m4/prot/insh_mix_s*/protein_A.json"))}
    return Z


def collect():
    return dict(vol=volumes(), fric=friction(), mech=mechanics(), air=air(), surf=surf(), salt=salt(), hb=hb(), zn=zinc(),
                ves=dict(q=ves_series(f"{R3}/ves_plasma_random"), q0=ves_series(f"{R3}/ves_plasma_random_q0"), long=ves_series(f"{R3}/ves_plasma_random_long"), part=ves_series(f"{R3}/ves_plasma_random_part"),
                         fin_long=(jload(f"{R3}/ves_plasma_random_long/morph.json") or {}).get("final"),
                         fin_part=(jload(f"{R3}/ves_plasma_random_part/morph.json") or {}).get("final")))


# ---------------------------------------------------------------------------------------- texts
def kt_mn(rc, t_k):
    return KB * t_k / (rc * 1e-10) ** 2 * 1e3


def rng(vals, nd=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    a, b = min(vals), max(vals)
    return de(a, nd) if de(a, nd) == de(b, nd) else f"{de(a, nd)} bis {de(b, nd)}"


def sp(v):
    return f"{int(round(v)):,}".replace(",", " ")


def interp_a(curve, g):
    """a at which the calibration curve reaches the tension g (linear between the points)."""
    for (a0, g0, *_), (a1, g1, *_) in zip(curve, curve[1:]):
        if g0 <= g <= g1:
            return a0 + (a1 - a0) * (g - g0) / (g1 - g0)
    return None


def interp_g(curve, a):
    for (a0, g0, *_), (a1, g1, *_) in zip(curve, curve[1:]):
        if a0 <= a <= a1:
            return g0 + (g1 - g0) * (a - a0) / (a1 - a0)
    return None


def sec_volume(O):
    v = O["vol"]
    if not v["runs"]:
        return "", None
    r, n, par = v["ref"], v["new"], v["par"]
    exp = dict(area=60.6, chain=25.4, hh=35.3)
    v_et_ref = v["rc"] ** 3 / r["core"]
    v_et_new = v["rc"] ** 3 / n["core"]
    rows = [[k, de(par[k]["v"], 1), de(par[k]["rho"], 2), "23,03 → " + de(par[k]["aii"], 2), de(par[k]["aw0"], 2) + " → " + de(par[k]["aw"], 2)] for k in ("Et", "MeAc", "DMPN", "TriMeNH2P") if k in par]
    t1 = table([("Fragment", False), ("Volumen (Å³)", True), ("Dichte der reinen Flüssigkeit (r<sub>c</sub><sup>−3</sup>)", True), ("a<sub>ii</sub>", True), ("a gegen Wasser", True)], rows, "narrow")
    dev = lambda x, k: f'{de(x[k])} ({"+" if x[k] >= exp[k] else "−"}{de(abs(100 * (x[k] / exp[k] - 1)), 0)} %)'
    rows = [["Fläche je Lipid (Å²)", dev(r, "area"), dev(n, "area"), rng([x["area"] for x in v["runs"]]), "60,6"],
            ["Kettenregion, Halbwertsbreite (Å)", dev(r, "chain"), dev(n, "chain"), rng([x["chain"] for x in v["runs"]]), "25,4"],
            ["Kopf–Kopf-Abstand (Å)", dev(r, "hh"), dev(n, "hh"), rng([x["hh"] for x in v["runs"]]), "35,3"],
            ["Volumen je Ketten-Bead in der Membranmitte (Å³)", de(v_et_ref, 1), de(v_et_new, 1), "", de(par["Et"]["v"], 1)]]
    t2 = table([("", False), ("einheitliches Bead-Volumen", True), ("Volumen je Fragment", True), (f"Spanne der {len(v['runs'])} Läufe", True), ("Messwert", True)], rows)
    head = f"Kettenregion: Mit dem gemessenen Volumen je Fragment liegt ihre Dicke {de(abs(100 * (n['chain'] / exp['chain'] - 1)), 0)} % statt {de(100 * (r['chain'] / exp['chain'] - 1), 0)} % über dem Messwert"
    html = f"""
<h3>{head}</h3>
<p>Bisher hatte jedes Bead dasselbe Volumen, bei DMPC 68,8 Å³ (Lipidvolumen 1101 Å³ durch 16 Beads). Die Röntgenstruktur gibt mehr her: Aus der Fläche von 60,6 Å² und der Kettendicke von 25,4 Å folgen 770 Å³ für die beiden Ketten ab dem zweiten Kohlenstoff, also 27,5 Å³ je CH<sub>2</sub>-Gruppe, wenn die CH<sub>3</sub>-Gruppe doppelt zählt. Die zwölf Ethan-Beads (C3 bis C14) füllen damit 715 Å³, je {de(par["Et"]["v"], 1)} Å³; für die vier Beads von Estern, Phosphat und Cholin bleiben je {de(par["MeAc"]["v"], 1)} Å³.</p>
<p>Ein Bead mit dem Volumen v hat in seiner reinen Flüssigkeit die Dichte 3 · v<sub>0</sub>/v (v<sub>0</sub> = r<sub>c</sub>³/3 ist das Volumen eines Wasser-Beads). Seine Abstoßung gegen seinesgleichen folgt aus der Zustandsgleichung der DPD-Flüssigkeit, p = ρkT + 0,101 · a · ρ², mit dem Druck der Wasser-Beads. Die Abstoßung zwischen zwei Fragmenten wird so gesetzt, dass der Flory-Huggins-Parameter des Partikelsatzes erhalten bleibt: a<sub>ij</sub> = √(a<sub>ii</sub>a<sub>jj</sub>) + p · χ<sub>ij</sub> / (0,0454 · (a<sub>ii</sub>ρ<sub>i</sub> + a<sub>jj</sub>ρ<sub>j</sub>)). Für gleiche Volumina ist das die Abbildung des Satzes selbst. Der Ansatz stammt von Kaçar, Peters und de With (2013); die Formel für die gemischten Paare ist hier aus der Zustandsgleichung hergeleitet und nicht mit dem Wortlaut der Veröffentlichung abgeglichen.</p>
{t1}
<p>Angepasst ist damit nichts: Die Volumina sind Messwerte, alles andere folgt aus dem Partikelsatz. Gerechnet ist die spannungsfreie DMPC-Membran mit 1600 Lipiden über 100 000 Schritte, {len(v["runs"])} Startzahlen.</p>
{t2}
<p class="cap">In Klammern: Abweichung vom Messwert. Messwerte: Kučerka et al. 2005 (30 °C). Volumen je Ketten-Bead: r<sub>c</sub>³ durch die Dichte der Ethan-Beads in der Membranmitte; letzte Spalte: Vorgabe.</p>
<p>Die Ketten-Beads nehmen in der Membranmitte nahezu das vorgegebene Volumen ein ({de(v_et_new, 1)} gegenüber {de(par["Et"]["v"], 1)} Å³). Die Kettenregion wird um {de(r["chain"] - n["chain"], 1)} Å dünner, die Fläche {"sinkt" if n["area"] < r["area"] else "steigt"} um {de(abs(r["area"] - n["area"]), 1)} Å², der Kopf–Kopf-Abstand liegt bei {de(n["hh"])} Å. Die Halbwertsbreite ist etwas größer als die Dicke, die aus Volumen und Fläche folgt (2 · 715 Å³ / {de(n["area"])} Å² = {de(2 * 715 / n["area"])} Å; im Experiment 2 · 715 / 60,6 = 23,6 Å für dieselben Gruppen); daran gemessen bleibt eine Abweichung von {de(abs(100 * (60.6 / n["area"] - 1)), 0)} %. Eine Nebenwirkung: Die Lipide wechseln häufiger die Seite der Membran; am Ende der Läufe sitzen {rng([x["flips"] for x in v["runs"]], 0)} von 1600 in der anderen Schicht, mit einheitlichem Volumen waren es {v["flips_ref"]}. Die Option heißt <code>--type-volumes</code>. Die übrigen Versuche sind damit nicht neu gerechnet.</p>
"""
    return html, dict(chain=n["chain"], dev=100 * (n["chain"] / exp["chain"] - 1), area=n["area"])


def sec_time(O):
    f = [r for r in O["fric"] if r.get("temp")]
    if len(f) < 2:
        return "", None
    ok = [r for r in f if abs(r["temp"] - f[0]["temp"]) < 0.02 and r["area"] > 50]
    bad = [r for r in f if r not in ok]
    rows = []
    for r in f:
        good = r in ok
        rows.append([de(r["g_ss"], 1), de(r["dt"], 3), de(r["temp"], 3), de(r["step_ps"], 2) if good else "–", de(r["d_lip_um2s"], 0) if good else "–", de(r["area"]) if good else "zerfällt", de(r["chain"]) if good else "–"])
    t = table([("Reibung zwischen Lipid-Beads γ", True), ("Zeitschritt", True), ("Temperatur (kT, Soll 1,040)", True), ("ein Schritt auf der Wasseruhr (ps)", True), ("Diffusion der Lipide (µm²/s)", True),
               ("Fläche (Å²)", True), ("Kettenregion (Å)", True)], rows)
    base = f[0]
    best = min(ok, key=lambda r: r["d_lip_um2s"])
    # 1/D linear in gamma (two lowest stable points) -> gamma for the measured values
    x = np.array([r["g_ss"] for r in ok]); y = np.array([1 / r["d_lip_um2s"] for r in ok])
    sl, ic = np.polyfit(x, y, 1)
    g5, g9 = (1 / 5.0 - ic) / sl, (1 / 9.0 - ic) / sl
    cost = base["step_ps"] / best["step_ps"]
    hit = best["d_lip_um2s"] <= 12
    head = (f"Zeitskala: Mit eigener Reibung für die Lipide lässt sich die gemessene Diffusion erreichen, aber nur mit {de(cost, 0)}-mal kürzeren Schritten" if hit else
            f"Zeitskala: Eigene Reibung für die Lipide bremst sie auf {de(best['d_lip_um2s'], 0)} µm²/s; die gemessenen 5 bis 9 µm²/s verlangen noch kürzere Schritte")
    html = f"""
<h3>{head}</h3>
<p>Die Reibung zwischen zwei Beads darf in DPD für jedes Paar anders sein, ohne dass sich das Gleichgewicht ändert, solange das Rauschen mitgeht. Die Engine rechnet das jetzt (<code>--gamma-ss</code>, <code>--gamma-sw</code>): Wasser gegen Wasser behält γ = 4,3 und legt mit der Selbstdiffusion von Wasser die Zeiteinheit fest; die Reibung zwischen Beads gelöster Moleküle ist frei und kann an der gemessenen Diffusion der Lipide in der Membran geeicht werden (5 bis 9 µm²/s). Gerechnet an der spannungsfreien DMPC-Membran, je ein Lauf.</p>
{t}
<p class="cap">Wasseruhr: Zeiteinheit aus der Selbstdiffusion der Wasser-Beads desselben Laufs. Reibung Lipid gegen Wasser: geometrisches Mittel.</p>
<p>Mit der einheitlichen Reibung diffundieren die Lipide mit {de(base["d_lip_um2s"], 0)} µm²/s, zehn- bis zwanzigmal zu schnell. Die Diffusion sinkt mit der Reibung nur langsam: Ihr Kehrwert wächst höchstens linear, und für 9 und 5 µm²/s wären nach linearer Fortsetzung γ ≈ {sp(round(g9, -1))} und {sp(round(g5, -1))} nötig, eher mehr. {"Bei dt = 0,04 heizt sich das System schon mit γ = " + de(bad[0]["g_ss"], 0) + " auf (" + de(bad[0]["temp"], 2) + " kT), und die Membran zerfällt; " if bad else ""}der Zeitschritt muss also mit der Reibung sinken. {"Mit γ = " + de(best["g_ss"], 0) + " und dt = " + de(best["dt"], 3) + " kommen " + de(best["d_lip_um2s"], 0) + " µm²/s heraus; die Membran bleibt erhalten (Fläche " + de(best["area"]) + " statt " + de(base["area"]) + " Å², Kettenregion " + de(best["chain"]) + " Å, über " + sp(best["steps"] * best["dt"]) + " Zeiteinheiten gerechnet)." if best is not base else ""}</p>
<p>Eine einheitliche Uhr ist damit im Prinzip möglich, kostet aber Rechenzeit: Schon bei γ = {de(best["g_ss"], 0)} steht ein Schritt für {de(best["step_ps"], 2)} ps statt für {de(base["step_ps"], 1)} ps auf der Wasseruhr. Die schnelle Bewegung der Lipide ist kein Fehler der Rechnung, sondern Folge der weichen Potentiale; sie macht die Vorgänge der Arbeit in einigen 10<sup>5</sup> Schritten erst erreichbar. Die übrigen Versuche bleiben deshalb bei einheitlicher Reibung, und Zeiten bleiben in Schritten angegeben. Nicht geprüft ist die Viskosität: In DPD ist das Verhältnis von Viskosität zu Diffusion des Wassers viel kleiner als in echtem Wasser, sodass große Teilchen auf der Wasseruhr anders laufen als Wasser selbst.</p>
"""
    return html, dict(base=base["d_lip_um2s"], best=best["d_lip_um2s"], g=best["g_ss"], dt=best["dt"], cost=cost, hit=hit)


def sec_mech(O, X):
    m = O["mech"]
    g = sorted([r for r in m if r["kind"] == "g"], key=lambda r: r["gamma_mNm"] if r["pore_max_nm"] < 5 else 1e9)
    if len(g) < 4:
        return "", None
    a0 = next(r["area_A"] for r in g if r["run"] == "mem_ref")
    intact = [r for r in g if r["pore_max_nm"] < 5]
    torn = sorted([r for r in g if r["pore_max_nm"] >= 5], key=lambda r: r["run"])
    lo = [r for r in intact if r["gamma_mNm"] < 13]
    ka = float(np.polyfit([np.log(r["area_A"] / a0) for r in lo], [r["gamma_mNm"] for r in lo], 1)[0])
    unit = kt_mn(g[0]["rc"], 310.15)
    set_t = lambda r: float(re.search(r"mem_g([\d.]+)", r["run"]).group(1)) * unit if "mem_g" in r["run"] else 0.0
    rows = [[de(r["gamma_mNm"], 1), de(r["area_A"]), "+" + de(100 * (r["area_A"] / a0 - 1), 0) + " %", "geschlossen"] for r in intact]
    rows += [[de(set_t(r), 1) + " (vorgegeben)", "–", "–", "reißt"] for r in torn]
    t = table([("Spannung (mN/m)", True), ("Fläche je Lipid (Å²)", True), ("Dehnung", True), ("Membran nach 60 000 Schritten", False)], rows, "narrow")
    top = intact[-1]
    fx = sorted([r for r in m if r["kind"] == "n"], key=lambda r: -r["n_lipids"])
    t2 = ""
    if fx:
        rows = [[str(r["n_lipids"]), de(r["area_A"]), "+" + de(100 * (r["area_A"] / a0 - 1), 0) + " %", de(r["gamma_mNm"], 1) if r["pore_max_nm"] < 5 else "–", "geschlossen" if r["pore_max_nm"] < 5 else f'reißt nach {sp(r["t_tear"])} Schritten (Loch bis {de(r["pore_max_nm"], 0)} nm)'] for r in fx]
        t2 = table([("Lipide in fester Box", True), ("Fläche je Lipid (Å²)", True), ("Dehnung", True), ("Spannung (mN/m)", True), ("Membran nach 60 000 Schritten", False)], rows, "narrow")
    f = X["fus"]["new"]
    s1 = f.get("stretch_s1")
    fstr = 100 * (s1["area_rc"] / X["fus"]["a0_new"] - 1) if s1 else None
    tear = min(set_t(r) for r in torn) if torn else None
    s2 = f.get("stretch_s2")
    fixed_txt = ""
    if fx:
        okf = [r for r in fx if r["pore_max_nm"] < 5]
        brk = [r for r in fx if r["pore_max_nm"] >= 5]
        fixed_txt = f'In fester Box ohne Vesikel bleibt die Membran bis {de(100 * (max(r["area_A"] for r in okf) / a0 - 1), 0)} % Dehnung über 60 000 Schritte geschlossen. '
        if brk:
            b0 = max(brk, key=lambda r: r["n_lipids"])
            fixed_txt += f'Bei {de(100 * (b0["area_A"] / a0 - 1), 0)} % reißt sie nach etwa {sp(b0["t_tear"])} Schritten. '
    html = f"""
<h3>Fusion: Die Membran des Modells ist {de(243 / ka, 1)}-mal zu weich und reißt erst bei etwa der Hälfte Dehnung; die Fusion läuft an dieser Reißgrenze ab</h3>
<p>Offen war, warum das Vesikel nur mit einer um die Hälfte überdehnten Membran verschmilzt. Dazu ist die Mechanik der DMPC-Membran gemessen: 1600 Lipide, vorgegebene Spannung (<code>--barostat tension --baro-gamma</code>), 60 000 Schritte je Lauf.</p>
{t}
<p class="cap">Spannung der Doppelschicht aus dem Drucktensor, zweite Laufhälfte. Dehnung gegenüber der spannungsfreien Fläche von {de(a0)} Å².</p>
<p>Aus den Läufen bis 12 mN/m folgt ein Flächenmodul von {de(ka, 0)} mN/m. Gemessen sind an Vesikeln aus Phosphatidylcholinen 243 mN/m, fast unabhängig von der Kettenlänge (Rawicz et al. 2000). Echte Membranen reißen je nach Zusammensetzung und Belastungsgeschwindigkeit bei 1 bis 25 mN/m (Evans et al. 2003), bei 243 mN/m Flächenmodul also nach wenigen Prozent Dehnung. Die Membran des Modells hält {de(top["gamma_mNm"], 0)} mN/m bei {de(100 * (top["area_A"] / a0 - 1), 0)} % Dehnung aus {"und reißt bei vorgegebenen " + de(tear, 0) + " mN/m" if tear else ""}.</p>
{t2}
<p>{fixed_txt}Die Fusion mit weniger Lipiden lief bei {de(fstr, 0) if fstr else "–"} % Dehnung und etwa {de(s1["gamma"], 0) if s1 and s1.get("gamma") else "–"} mN/m ab; die Pore unter dem Vesikel öffnete sich dort nach {sp(s1["t_pore"]) if s1 and s1.get("t_pore") else "–"} und {sp(s2["t_pore"]) if s2 and s2.get("t_pore") else "–"} Schritten. Das Vesikel löst also früh aus, was die Membran bei dieser Dehnung nach längerer Zeit von selbst täte; in der Box der Arbeit (24 mN/m, weit unter der Reißgrenze) blieb die Fusion aus. Das passt zum Bild einer Fusion, die von der Spannung getrieben wird: Sie braucht eine Spannung nahe der, bei der die Membran von selbst aufgeht. In mN/m liegt diese Grenze beim Modell ({de(top["gamma_mNm"], 0)} bis {de(tear, 0) if tear else "–"}) nur wenig über dem Bereich echter Membranen; die große Dehnung ist die Folge des zu kleinen Flächenmoduls.</p>
<p>Woher die Weichheit kommt, ist damit nicht gezeigt. Ein Hinweis: Zwei Flüssigkeiten aus einzelnen Beads mit der Abstoßung von Ethan gegen Wasser (a = 38,1) haben nach der Eichkurve des Tensid-Abschnitts eine Grenzflächenspannung von etwa {de(O["gow"], 0) if O.get("gow") else "–"} mN/m; zwischen Kohlenwasserstoff und Wasser sind es rund 40 mN/m. Für gebundene Ketten ist das nicht nachgerechnet.</p>
"""
    return html, dict(ka=ka, top=top["gamma_mNm"], top_strain=100 * (top["area_A"] / a0 - 1), tear=tear)


def sec_zinc(O):
    Z = O["zn"]
    L, I = Z["layer"], Z["ins"]
    if not L.get("wall"):
        return "", None
    labs = (("wall", "auf hydrophober Oberfläche, nichts fixiert"), ("spring", "Kettenende mit Feder an festem Bead"), ("fixed", "Kettenende fixiert (bisher)"))

    def tally(key, k):
        R = I.get((key, k)) or []
        return len(R), sum(r["first"] is not None for r in R), sum(r["stay"] for r in R)

    def imb(key, k):
        v = [r["im_bound"] for r in I.get((key, k)) or [] if r["stay"] and r["im_bound"] is not None]
        return float(np.mean(v)) if v else None

    def lay(key):
        v = [L[key]] if L.get(key) else []
        v += [r["layer"] for k in ("wt", "his6", "his8") for r in I.get((key, k)) or [] if r.get("layer")]
        return v
    rows = []
    for key, lab in labs:
        v = lay(key)
        if not v:
            continue
        rows.append([lab, str(len(v)), f'{max(x["empty"] for x in v)} von {v[0]["cells"]}', de(float(np.mean([x["even"] for x in v])), 1)])
    t_lay = table([("Halt der Schicht (1000 Moleküle)", False), ("Läufe", True), ("freie Wandfelder, höchstens", True), ("Film (nm)", True)], rows, "narrow")
    rows = []
    for key, lab in labs:
        got = [(nm, tally(key, k), imb(key, k)) for k, nm in (("wt", "Wildtyp"), ("his6", "His6"), ("his8", "His8")) if I.get((key, k))]
        for j, (nm, t, im) in enumerate(got):
            rows.append("<tr>" + (f'<td rowspan="{len(got)}">{lab}</td>' if j == 0 else "") + f"<td>{nm}</td><td class=num>{t[0]}</td><td class=num>{t[1]}</td><td class=num>{t[2]}</td><td class=num>{num(im)}</td></tr>")
    t_ins = table([("Halt der Schicht", False), ("Insulin", False), ("Läufe", True), ("berührt die Schicht", True), ("bleibt", True), ("Imidazol am ZnAc, solange gebunden", True)], rows) if rows else ""
    his = lambda key: [100 * Z["his"][(key, n)][f"contact_His{n}"] if (key, n) in Z["his"] else None for n in (6, 8, 10)]
    rows = [[lab] + [num(x, 0, " %") for x in his(key)] for key, lab in labs if any(x is not None for x in his(key))]
    rows.append(["Arbeit", "58 %", "50 %", "55 %"])
    t_his = table([("Halt der Schicht", False), ("His<sub>6</sub>", True), ("His<sub>8</sub>", True), ("His<sub>10</sub>", True)], rows, "narrow")
    mix = lambda key, p, who: 100 * Z["mix"][(key, p)][f"contact_{who}"] if (key, p) in Z["mix"] else None
    partners = ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp")
    t_mix = ""
    if any(("wall", p) in Z["mix"] for p in partners):
        rows = [[f"His + {p}", num(mix("wall", p, "His"), 0, " %"), num(mix("wall", p, p), 0, " %"), num(mix("fixed", p, "His"), 0, " %"), num(mix("fixed", p, p), 0, " %")] for p in partners]
        t_mix = table([("Gemisch", False), ("Oberfläche: His", True), ("Partner", True), ("fixiert: His", True), ("Partner", True)], rows, "narrow")
    w_wt, w_h8, s_wt, s_h8 = tally("wall", "wt"), tally("wall", "his8"), tally("spring", "wt"), tally("spring", "his8")
    mxw = Z["ins_mix"]["wall"]
    more = sum((mix("wall", p, p) or 0) > (mix("wall", p, "His") or 0) for p in ("Phe", "Ala", "Leu", "Ile", "Trp"))
    w0 = [tally("wall0", k) for k in ("wt", "his8")]
    salt0 = (f' Ohne zugesetztes Salz (nur Gegenionen, je {w0[0][0]} Läufe) bleiben {w0[0][2]} von {w0[0][0]} Wildtyp- und {w0[1][2]} von {w0[1][0]} His8-Hexameren, mit {num(imb("wall0", "wt"))} und {num(imb("wall0", "his8"))} Imidazol-Fragmenten am Zink.' if w0[0][0] else "")
    html = f"""
<h3>Zinkricinoleat: Auf einer hydrophoben Oberfläche hält die Schicht aus 1000 Molekülen ohne jede Fixierung; {"His8-Insulin bindet darauf mit " + num(imb("wall", "his8")) + " Imidazol-Fragmenten am Zink, der Wildtyp mit " + num(imb("wall", "wt")) if I.get(("wall", "his8")) else "die Bindungsversuche laufen darauf wie auf der fixierten Schicht"}</h3>
<p>Offen war, was die Schicht an der Wand hält. Die glatte Wand der Box hält sie nicht: 1000 freie Moleküle reißen mit der neuen Einheit auf. Bisher waren deshalb die Kettenenden fixiert. Physikalisch näher liegen zwei Varianten, die jetzt gerechnet sind:</p>
<ul>
<li><strong>Hydrophobe Oberfläche</strong> (<code>--wall-beads Et</code>): Den Boden bilden zwei Lagen fester Ethan-Beads mit der Dichte der Flüssigkeit. Die Ketten des Zinkricinoleats liegen darauf, weil sie so dem Wasser ausweichen; kein Bead des Zinkricinoleats ist festgehalten.</li>
<li><strong>Federn</strong> (<code>--anchor-spring --anchor ZnRi2</code>): Jedes Molekül trägt an einer Kette ein zusätzliches festes Bead; das eigentliche Kettenende hängt daran mit seiner gewöhnlichen Bindungsfeder.</li>
</ul>
{t_lay}
<p class="cap">Wandfelder: 14 × 14 Felder von 2 nm, frei = ohne Zinkricinoleat. Film: Dicke bei gleichmäßiger Verteilung.</p>
<p>In allen drei Varianten bleibt die Wand vollständig bedeckt. Die Kopfgruppen liegen auf der Oberfläche im Median {de(L["wall"]["head_pct"][2] - 0.50, 1)} nm über deren oberster Lage, mit Federn {de(L["spring"]["head_pct"][2], 1) if L.get("spring") else "–"} nm und fixiert {de(L["fixed"]["head_pct"][2], 1) if L.get("fixed") else "–"} nm über der Wand.</p>
<p><strong>Insulin.</strong> Ein Hexamer, 50 000 Schritte, Start wie auf der fixierten Schicht (<code>--height 2.9</code>).</p>
{t_ins}
<p class="cap">Bleibt: nach einem Kontakt in mindestens 90 % der folgenden Bilder in Kontakt (näher als 7,5 Å).</p>
<p>{"Auf der Oberfläche bleiben " + str(w_wt[2]) + " von " + str(w_wt[0]) + " Wildtyp- und " + str(w_h8[2]) + " von " + str(w_h8[0]) + " His8-Hexameren" if w_wt[0] else ""}{", mit Federn " + str(s_wt[2]) + " von " + str(s_wt[0]) + " und " + str(s_h8[2]) + " von " + str(s_h8[0]) if s_wt[0] else ""}. Wie die Schicht gehalten wird, ändert das Bild nicht: Wildtyp und His8 adsorbieren beide, und nur die Histidin-Varianten binden mit mehreren Imidazol-Fragmenten am Zink.{" Im gemischten Lauf auf der Oberfläche bleiben " + str(mxw["his"][0]) + " von " + str(mxw["his"][1]) + " His8- und " + str(mxw["wt"][0]) + " von " + str(mxw["wt"][1]) + " Wildtyp-Hexameren." if mxw["runs"] else ""}{salt0}</p>
<p><strong>Histidinpeptide und Aminosäuren.</strong> 100 Peptide über 50 000 Schritte; je 100 Histidin und Partner über 40 000 Schritte; je ein Lauf.</p>
<div class="two">{t_his}{t_mix}</div>
<p class="cap">Anteil mit Kontakt zu einer ZnAc-Kopfgruppe am Ende des Laufs.</p>
<p>{"Die hydrophoben Partner binden auf der Oberfläche in " + str(more) + " von 5 Gemischen häufiger als Histidin. " if t_mix else ""}Wie zuvor sind das Zwischenstände nach 40 000 und 50 000 Schritten, keine Gleichgewichte. Welche der Varianten der Rechnung der Arbeit entspricht, lässt sich aus deren Text nicht entscheiden.</p>
"""
    return html, dict(wall=(w_wt, w_h8), im=(imb("wall", "wt"), imb("wall", "his8")))


def sec_hb(O):
    h = O["hb"]
    got = [(c, h[c]) for c in (8, 10) if h.get(c)]
    if not got or not h["none"]:
        return "", None
    n = h["none"]
    rows = [["keine (Modell der Arbeit)", "0", de(n["rg"]), de(n["bb"]), de(n["shift"], 1), de(n["dmax"], 0)]]
    for c, r in got:
        rows.append([f"Cα-Paare näher als {c} Å", str(r.get("springs") or "–"), de(r["rg"]), de(r["bb"]), de(r["shift"], 1), de(r["dmax"], 0)])
    rows.append(["Kristallstruktur", "", de(n["rg0"]), de(n["bb0"]), "0", de(n["dmax0"], 0)])
    t = table([("Federn zwischen den Ketten", False), ("Zahl", True), ("Gyrationsradius (Å)", True), ("Rückgrat (Å)", True), ("Verschiebung der Untereinheiten (Å)", True), ("größter Abstand (Å)", True)], rows)
    b = got[0][1]
    html = f"""
<h3>Hämoglobin: Mit {b.get("springs") or "wenigen"} Kontaktfedern zwischen den Ketten verschieben sich die Untereinheiten um {de(b["shift"], 1)} statt {de(n["shift"], 0)} Å</h3>
<p>Die Stabilisierungspotentiale der Arbeit wirken innerhalb jeder Kette. Was die vier Ketten in ihrer Anordnung hält, sind im Protein die Kontakte an den Grenzflächen; das Modell kennt sie nicht, und die DPD-Kräfte allein halten die Anordnung nicht. Ergänzt sind deshalb Federn zwischen Cα-Atomen verschiedener Ketten, die in der Kristallstruktur näher als 8 oder 10 Å beieinander liegen, mit dem Abstand der Struktur als Ruhelänge und derselben Federkonstante (<code>--bb-inter</code>). Das ist das übliche elastische Netzwerk, auf die Kontaktflächen beschränkt. Je ein Lauf über 1 000 000 Schritte.</p>
{t}
<p class="cap">Verschiebung: mittlere Änderung der sechs Abstände zwischen den Messpunkten der Untereinheiten gegenüber der Kristallstruktur.</p>
<p>Mit den Kontaktfedern bleibt die Quartärstruktur erhalten: Der Gyrationsradius des Rückgrats ist {" und ".join(de(x["bb"]) for _, x in got)} Å (Kristall {de(n["bb0"])} Å, ohne Federn {de(n["bb"])} Å). Der Abstand zweier Untereinheiten weicht höchstens um {" und ".join(de(x["worst"]) for _, x in got)} Å von der Kristallstruktur ab (ohne Federn {de(n["worst"], 0)} Å){"; mit der Grenze von 10 Å sitzen die Untereinheiten also genauer" if len(got) == 2 and got[1][1]["worst"] < got[0][1]["worst"] else ""}. Die Arbeit nennt 28,5 ± 0,5 Å für alle Fragmente; die Kristallstruktur hat {de(n["rg0"])} Å. Die Federn sind eine Erweiterung des Modells der Arbeit; sie legen die Anordnung fest, die sie halten sollen, und sagen sie nicht vorher.</p>
"""
    return html, dict(shift=b["shift"], shift0=n["shift"], springs=b.get("springs"))


def n_vesicle(d_nm, area, hh):
    ro = d_nm * 5.0
    ri = ro - hh
    return 4 * np.pi * (ro * ro + ri * ri) / area


def sec_ves(O):
    v = O["ves"]
    if not v["q"] or not v["q0"]:
        return "", None
    area, hh = 61.6, 36.6
    # inner head-group radius of a closed double layer of 400 lipids
    b, c = hh, (hh * hh - 400 * area / (4 * np.pi)) / 2
    ri400 = (-b + np.sqrt(b * b - 4 * c)) / 2
    at = lambda S, step: next((x for x in S if x[0] >= step), S[-1])
    runs = [(nm, v[k], v[f]) for nm, k, f in (("erster Lauf", "part", "fin_part"), ("Wiederholung", "long", "fin_long")) if v.get(k)]
    rows = []
    for st in (200000, 400000, 600000, 800000, 1000000):
        if any(S[-1][0] >= st - 5000 for _, S, _ in runs):
            rows.append([sp(st)] + [f"{at(S, st)[1]} / {at(S, st)[2]}" if S[-1][0] >= st - 5000 else "–" for _, S, _ in runs])
    t = table([("Schritte", True)] + [(f"{nm}: Aggregate / Lipide im größten", True) for nm, _, _ in runs], rows, "narrow") if rows else ""

    def fin_txt(nm, S, f):
        if not f:
            return f"Im {nm} stehen nach {sp(S[-1][0])} Schritten {S[-1][1]} Aggregate, das größte mit {S[-1][2]} Lipiden. "
        big = f["kinds"].split(";")[0].split(":")
        rest = sorted((int(k.split(":")[1]) for k in f["kinds"].split(";")[1:] if k), reverse=True)
        what = (f"ein Vesikel aus {big[1]} Lipiden, das {big[2]} Wasser-Beads einschließt (Hohlraum mit etwa {de((int(big[2]) * 68.8 * 3 / (4 * np.pi)) ** (1 / 3) / 10, 1)} nm Radius)" if big[0] == "liposome"
                else f"{'eine ' if big[0] in ('micelle', 'tube', 'sheet') else 'ein '}{m2.KIND.get(big[0], big[0])} aus {big[1]} Lipiden")
        return (f"{'Der erste Lauf' if nm.startswith('erster') else 'Die ' + nm} endet nach {sp(f['step'])} Schritten mit {f['n_agg']} Aggregaten: {what}"
                + (f", daneben Mizellen mit {', '.join(str(x) for x in rest)} Lipiden" if rest else "") + ". ")

    n_lipo = sum(1 for _, _, f in runs if f and f.get("n_liposome"))
    n_fin = sum(1 for _, _, f in runs if f)
    if n_lipo:
        head = f"aus zufälliger Verteilung schließt sich mit mehr Rechenzeit in {n_lipo} von {n_fin} Läufen das größte Aggregat zu einem sehr kleinen Vesikel"
        concl = "Die Mizellen der neuen Methode sind also kein Endzustand: Sie verschmelzen weiter, mit jeder Stufe langsamer, weil weniger und größere Aggregate seltener zusammentreffen, und das jeweils größte Aggregat schließt am Ende Wasser ein. Mit einem Hohlraum von rund 1 nm Radius stehen diese Aggregate an der Grenze zwischen großer Mizelle und Vesikel. Ein Vesikel aus allen 1800 Lipiden, wie es der Ziegel-Start liefert, ist in keinem Lauf entstanden."
    else:
        head = "aus zufälliger Verteilung verschmelzen die Mizellen weiter, auch ohne Ladungen nur langsam"
        concl = "Das Verschmelzen ist nicht zum Stillstand gekommen, es wird nur mit jeder Stufe langsamer, weil weniger und größere Aggregate seltener zusammentreffen. Die Mizellen der neuen Methode sind kein Endzustand; ein Vesikel ist in der gerechneten Zeit aber nicht entstanden."
    html = f"""
<h3>Vesikel: 400 Lipide sind für ein Vesikel zu wenige; {head}</h3>
<p><strong>Liposomen aus 400 Lipiden (6.1.3).</strong> Eine geschlossene Doppelschicht aus 400 Lipiden mit {de(area)} Å² je Lipid und {de(hh)} Å Kopf–Kopf-Abstand hätte innen einen Radius von {de(ri400, 0)} Å bis zur Kopfgruppenebene; für Wasser bleibt kein Platz. Für DMPC nennt eine Zusammenstellung 16,8 nm Durchmesser für beschallte Vesikel und 13,4 nm als berechneten Mindestwert; das sind mit den Maßen des Modells etwa {sp(round(n_vesicle(16.8, area, hh), -2))} und {sp(round(n_vesicle(13.4, area, hh), -2))} Lipide. Dass 400 Lipide Mizellen bilden, ist also das zu erwartende Ergebnis. Die Vesikel aus dem Ziegel mit 1800 Lipiden liegen bei der Größe der beschallten Vesikel.</p>
<p><strong>Vesikel aus zufälliger Verteilung (6.1.4).</strong> Vermutet war, dass die gleich geladenen Mizellen der gemischten Membranen sich mit der neuen Elektrostatik abstoßen und deshalb nicht verschmelzen. Die Plasmamembran ist dazu ohne Elektrostatik nachgerechnet (<code>--elec off</code>) und mit Elektrostatik über die mehrfache Zeit.</p>
<p>Ohne Ladungen stehen nach 200 000 Schritten {v["q0"][-1][1]} Mizellen statt {v["q"][-1][1]}; die größte hat {v["q0"][-1][2]} statt {v["q"][-1][2]} Lipide. Die Ladungen bremsen das Verschmelzen also etwas, sind aber nicht der Grund für die Mizellen.</p>
{t}
<p class="cap">Plasmamembran, 1800 Lipide, zufällige Verteilung, mit Ladungen, Gegenionen und 150 mmol/l Salz. Der erste Lauf brach nach 681 000 Schritten mit einem Fehler der Grafikkarte ab und ist bis dahin ausgewertet; die Wiederholung hat dieselben Einstellungen.</p>
<p>{"".join(fin_txt(*r) for r in runs)}{concl}</p>
"""
    lasts = [S[-1] for _, S, _ in runs]
    return html, dict(q0=v["q0"][-1][1], q=v["q"][-1][1], n_lipo=n_lipo, n_fin=n_fin, agg=[x[1] for x in lasts], big=[x[2] for x in lasts])


def sec_kalata(X):
    k = X["kb1"]
    rows = [r for r in k["rows"] if r["runs"]]
    if not rows:
        return "", None
    flat = float(np.mean([w["amp_0"] for r in rows for w in r["runs"]]))
    bent = lambda w: w["far_end"] >= 20 or w["amp_end"] > flat + 20
    near = lambda w: w["cl"] and w["cl"]["dz_med_A"] < 40
    hi = [(r["n"], w) for r in rows if r["n"] > 200 for w in r["runs"]]
    lo = [(r["n"], w) for r in rows if r["n"] < 200 for w in r["runs"]]
    nb = sum(bent(w) for _, w in hi)
    agree = sum(bent(w) == bool(near(w)) for _, w in hi)
    pr = [p for p in k.get("pore_runs", []) if p]
    opened = [p for p in pr if p["pore_max"] >= 3.0]
    vol_l = (43.62 * 5.910e-9) ** 3  # box of the thesis particle numbers, litres
    mm = lambda n: n / 6.02214e23 / vol_l * 1e3
    html = f"""
<h3>Kalata B1: Ob die Membran verformt wird, entscheidet sich daran, ob das Peptidaggregat sie erreicht; das geschieht in {nb} von {len(hi)} Läufen oberhalb von 200 Peptiden</h3>
<p>Offen war, wie fest die Schwelle bei etwa 200 Peptiden steht und ob die Pore bei 1450 Lipiden auftritt. Dazu sind je Konzentration bis zu drei Startzahlen gerechnet (Tabelle im Abschnitt <a href="#versuche">Versuche</a>). Bis 144 Peptide bleibt die Membran in allen {len(lo)} Läufen eben. Mit 264 und 350 Peptiden wird sie in {nb} von {len(hi)} Läufen verformt, und zwar genau dann, wenn das große Aggregat auf der Membran aufsetzt: In {agree} von {len(hi)} Läufen fällt beides zusammen (Abstand der Peptide von der Membranmitte im Median unter 4 nm oder um 10 nm). {"Von den " + str(len(pr)) + " Läufen mit 1450 Lipiden und 216 Peptiden öffnet " + ("einer" if len(opened) == 1 else str(len(opened))) + " eine Pore (bis " + de(max(p["pore_max"] for p in opened), 0) + " nm, am Ende " + de(max(p["pore_end"] for p in opened), 0) + " nm); auch dort liegt das Aggregat auf der Membran." if opened else ("In keinem der " + str(len(pr)) + " Läufe mit 1450 Lipiden öffnet sich eine Pore." if pr else "")}</p>
<p>Die Schwelle ist damit keine scharfe Konzentration, sondern eine Wahrscheinlichkeit: Erst oberhalb von 144 Peptiden entsteht ein Aggregat, das die Membran verformen kann, und ob es sie in 400 000 Schritten trifft, hängt vom Lauf ab. Zwei Messungen ordnen das ein. In Puffer liegt Kalata B1 auch bei millimolarer Konzentration überwiegend als Monomer vor (Nourse et al. 2004); die Läufe entsprechen {de(mm(24), 0)} mmol/l (24 Peptide) bis {de(mm(350), 0)} mmol/l (350). Mit 24 Peptiden bleibt auch im Modell das größte Aggregat klein; für die hohen Konzentrationen gibt es keinen Messwert, an dem sich das große Aggregat prüfen ließe. An Membranen bildet Kalata B1 Poren von 41 bis 47 Å Durchmesser, vermutlich aus mehreren Peptiden (Huang et al. 2009). {"Die Öffnung im Modell ist mehrfach so groß und entsteht an einer um 10 % verdünnten Membran; sie ist ein Riss unter dem Aggregat, keine Pore dieser Art." if opened else ""}</p>
"""
    return html, dict(nb=nb, n=len(hi), pores=(len(opened), len(pr)))


def sec_surf(O, X):
    c, S = O["air"], O["surf"]
    if not c or not S:
        return "", None
    rc = S[0]["rc"]
    u = kt_mn(rc, 298.15)
    w = next((r for r in S if r["n"] == 0), None)
    if not w:
        return "", None
    tg = (("Wasser", "H2O", 72.0), ("Alkan (Methan-Beads)", "Me", 24.0), ("1,2-Dimethoxyethan", "DME", 24.6), ("Methanol", "MeOH", 22.3))
    used = {"H2O": 140.3, "Me": 43.9, "DME": 44.3, "MeOH": 42.7}   # as passed to the runs (runs/run_m5g.sh)
    rows = [[nm, de(g, 1), de(g / u, 2), de(used[k], 1)] for nm, k, g in tg]
    for nm, k, g in tg:
        assert abs(interp_a(c, g / u) - used[k]) < 0.6, (k, interp_a(c, g / u))
    t_cal = table([("Flüssigkeit", False), ("Oberflächenspannung, Messwert (mN/m)", True), ("in kT/r<sub>c</sub>²", True), ("Abstoßung gegen Luft-Beads", True)], rows, "narrow")
    curve = ", ".join(f"a = {de(a, 0)}: {de(g * u, 1)}" for a, g, *_ in c if a >= 35)
    th = {(r["x"], r["n"]): r for r in X["surf"]["rows"]}
    rows = []
    for r in S:
        if r["n"] == 0:
            continue
        o = th.get((r["x"], r["n"]))
        rows.append([f'C<sub>{r["x"]}</sub>E<sub>6</sub>', sp(r["n"]), de(r["coverage"], 2), de(r["gamma_raw"] * u, 1), de((w["gamma_raw"] - r["gamma_raw"]) * u, 1),
                     num(72.0 - o["thesis"]) if o else "–", sp(r["in_micelles"]) if r["in_micelles"] else "0"])
    t = table([("Tensid", False), ("eingesetzt je Grenzfläche", True), ("Belegung der Grenzfläche (1/nm²)", True), ("Oberflächenspannung (mN/m)", True), ("Absenkung (mN/m)", True), ("Absenkung: Arbeit, geeicht (mN/m)", True),
               ("Moleküle in Mizellen", True)], rows)
    c12 = [r for r in S if r["x"] == 12 and r["n"] > 0]
    sat = [r for r in c12 if r["in_micelles"] > 0]
    full = max(c12, key=lambda r: r["coverage"] if not r["in_micelles"] else 0)
    html = f"""
<h3>Tenside: Mit Luftparametern aus gemessenen Oberflächenspannungen sättigt die Grenzfläche bei {rng([r["coverage"] for r in sat] + [full["coverage"]], 1)} Molekülen pro nm² und {rng([r["gamma_raw"] * u for r in sat], 0)} mN/m; gemessen sind 2,2 pro nm² und 32 mN/m</h3>
<p>Offen waren der Parameter Methan gegen Luft ohne Quelle und die nicht erreichte Sättigung. Stickstoff und Sauerstoff kommen im Partikelsatz nicht vor; jede Abstoßung gegen die Luft-Beads ist eine Annahme. Sie lässt sich aber an einer Messgröße festmachen: an der Oberflächenspannung der reinen Flüssigkeit. Dazu ist die Spannung zwischen einer Flüssigkeit aus einzelnen Beads und den Luft-Beads als Funktion ihrer Abstoßung gemessen (15 × 15 nm, 30 000 Schritte; 1 kT/r<sub>c</sub>² = {de(u, 1)} mN/m): {curve} mN/m. Daraus folgen die Parameter:</p>
{t_cal}
<p class="cap">Messwerte bei 20 bis 25 °C. Für die Alkylkette steht der Wert flüssiger Alkane um C<sub>10</sub> bis C<sub>12</sub>. Bisher: Wasser, DME und Methanol 50, Methan 30.</p>
<p>Der bisherige Wert 30 für Methan gegen Luft ergibt praktisch keine Grenzfläche ({de(interp_g(c, 30.0) * u, 1)} mN/m); die 50 für Wasser ergaben {de(interp_g(c, 50.0) * u, 0)} statt 72 mN/m. Mit den geeichten Werten hat die reine Wasseroberfläche {de(w["gamma_raw"] * u, 1)} mN/m. An Tensiddaten ist nichts angepasst.</p>
{t}
<p class="cap">30 × 30 nm je Grenzfläche; 20 000 Schritte, ab 2000 Molekülen 40 000; je ein Lauf (<code>--water-air --me-air --dme-air --meoh-air</code>). Absenkung gegenüber der reinen Wasseroberfläche derselben Rechnung.</p>
<p>Bis {sp(full["n"])} Moleküle C<sub>12</sub>E<sub>6</sub> je Grenzfläche bleiben alle dort ({de(full["coverage"], 2)} pro nm², {de(full["gamma_raw"] * u, 0)} mN/m). {"Mit " + " und ".join(sp(r["n"]) for r in sat) + " eingesetzten Molekülen gehen " + " und ".join(sp(r["in_micelles"]) for r in sat) + " in Mizellen im Wasser; an der Grenzfläche bleiben " + rng([r["coverage"] for r in sat], 2) + " pro nm² bei " + rng([r["gamma_raw"] * u for r in sat], 0) + " mN/m." if sat else ""} Gemessen sind für C<sub>12</sub>E<sub>6</sub> eine größte Belegung von 3,7 · 10<sup>−10</sup> mol/cm² (2,2 Moleküle pro nm²) und 32 mN/m an der kritischen Mizellkonzentration. Die Sättigung, die mit der Einheit der Arbeit schon bei 1,0 pro nm² eintrat, liegt jetzt beim Messwert. {"Die beiden Läufe oberhalb der Sättigung unterscheiden sich um " + de(abs(sat[0]["gamma_raw"] - sat[-1]["gamma_raw"]) * u, 0) + " mN/m; sie sind nach 40 000 Schritten nicht im Gleichgewicht." if len(sat) > 1 else ""}</p>
<p>Grenzen: Die Luft ist eine dichte Flüssigkeit aus Beads, kein Gas; die Eichung gilt für Flüssigkeiten aus einzelnen Beads, nicht für Ketten; DME gegen Wasser ist weiterhin durch Ethanol ersetzt.</p>
"""
    return html, dict(cov=[r["coverage"] for r in sat] + [full["coverage"]], gam=[r["gamma_raw"] * u for r in sat], water=w["gamma_raw"] * u)


def sec_salt(O):
    s = O["salt"]
    if not s:
        return "", None
    cell = lambda k, c: (de(float(np.mean(s[(k, c)])), 1) + f' ({rng(s[(k, c)], 1)})') if (k, c) in s else "–"
    rows = [[lab] + [cell(k, c) for c in (0, 150, 500)] for k, lab in ((2, "mit Stabilisierung (k = 2)"), (0, "ohne Stabilisierung (k = 0)"))]
    t = table([("Calmodulin, Gyrationsradius (Å)", False), ("nur Gegenionen", True), ("150 mmol/l", True), ("500 mmol/l", True)], rows, "narrow")
    html = f"""
<h3>Salz: Die Wahl von 150 mmol/l ändert an den stabilisierten Proteinen nichts; nur die freie, 25-fach geladene Kette reagiert auf das Salz</h3>
<p>150 mmol/l ist die physiologische Konzentration; die Arbeit rechnet ohne Ionen. Wie viel an dieser Wahl hängt, zeigt Calmodulin (Nettoladung −25) mit drei Salzgehalten, je drei Startzahlen über 20 000 Schritte.</p>
{t}
<p class="cap">Mittel und Spanne der Läufe (Median über die Zeit je Lauf). Kristallstruktur: 21,36 Å.</p>
<p>Mit Stabilisierungspotentialen ist der Gyrationsradius bei allen drei Salzgehalten gleich. Ohne sie weitet sich die Kette auf, wenn nur die Gegenionen da sind, und bleibt mit Salz kompakter: Das Salz schirmt die Abstoßung der gleichnamigen Ladungen ab, wie zu erwarten (Debye-Länge 8 Å bei 150 mmol/l). Für die Versuche der Arbeit, die alle mit Stabilisierung rechnen, ist die Salzkonzentration damit keine empfindliche Größe.</p>
"""
    return html, True


def sec_aij():
    return """
<h3>a<sub>ij</sub>: Aus Sigma-Profilen neu berechnet stimmen die hydrophoben Fragmente gegen Wasser auf etwa 2 mit dem Satz der Arbeit überein; die polaren weichen ab</h3>
<p>Die Paarenergien, aus denen der Partikelsatz der Arbeit stammt, liegen nicht vor. Ein unabhängiger Weg ist gerechnet: COSMO-SAC (Fassung 2010) aus Sigma-Profilen der Fragmente, umgerechnet auf Beads (<code>tools/cosmo_aij.py</code>, Option <code>--set</code>). Ohne jede Anpassung ergibt das für Butan gegen Wasser 39,7 (Satz der Arbeit 40,2) und für die CH<sub>2</sub>-Gruppe in Wasser 1,41 kT (gemessen 1,49 kT). Polare Fragmente liegen im Satz der Arbeit weit unter a<sub>ii</sub> (Methanol gegen Wasser 16,1), nach COSMO-SAC knapp darüber (25,5), was dem Vorzeichen gemessener Aktivitätskoeffizienten entspricht. Die spannungsfreie DMPC-Membran hat mit dem neuen Satz 55,6 Å² je Lipid (Messwert 60,6); der ganze Unterschied zum Satz der Arbeit (61,5 Å²) hängt an einem Wert, Phosphat gegen Wasser. Je ein Lauf.</p>
<p>Für die geladenen Fragmente fehlen noch Profile der Ionen selbst; sie sollen aus quantenchemischen Rechnungen kommen, die vorbereitet, aber nicht gelaufen sind. Bis dahin bleibt der Satz der Arbeit der Stand dieser Seite.</p>
"""


def sections(O, X):
    """HTML of the section and the facts the summary needs."""
    if O["air"]:
        u = kt_mn(5.910, 310.15)
        g = interp_g(O["air"], 38.11)
        O["gow"] = g * u if g else None
    parts, F = [], {}
    for key, fn in (("vol", lambda: sec_volume(O)), ("time", lambda: sec_time(O)), ("mech", lambda: sec_mech(O, X)), ("zn", lambda: sec_zinc(O)), ("hb", lambda: sec_hb(O)),
                    ("ves", lambda: sec_ves(O)), ("kb1", lambda: sec_kalata(X)), ("surf", lambda: sec_surf(O, X)), ("salt", lambda: sec_salt(O))):
        h, f = fn()
        parts.append(h)
        F[key] = f
    parts.append(sec_aij())
    return "\n".join(parts), F


def overview(F):
    """Table: open point -> what was done -> result."""
    rows = []
    v, t, m, z, h, ve, k, sf = (F.get(x) for x in ("vol", "time", "mech", "zn", "hb", "ves", "kb1", "surf"))
    if v:
        rows.append(["Kettenregion 14 % zu dick", "Bead-Volumen je Fragment aus der Röntgenstruktur", f'{de(v["chain"])} Å ({"+" if v["dev"] > 0 else "−"}{de(abs(v["dev"]), 0)} %), Fläche {de(v["area"])} Å²', "gelöst für DMPC"])
    if t:
        rows.append(["keine einheitliche Zeitskala", "eigene Reibung für gelöste Moleküle", f'Lipide {de(t["best"], 0)} statt {de(t["base"], 0)} µm²/s mit γ = {de(t["g"], 0)}; Schritte {de(t["cost"], 0)}-mal kürzer', "möglich, aber teuer; bleibt Grenze"])
    if m:
        rows.append(["Fusion nur an überdehnter Membran", "Flächenmodul und Reißgrenze gemessen", f'Modul {de(m["ka"], 0)} statt 243 mN/m; hält {de(m["top"], 0)} mN/m bei +{de(m["top_strain"], 0)} %', "erklärt; Weichheit bleibt"])
    if z:
        rows.append(["Halt der Zinkricinoleat-Schicht", "hydrophobe Oberfläche aus festen Beads; Federn", f'Schicht geschlossen ohne Fixierung; His8 mit {num(z["im"][1])}, Wildtyp mit {num(z["im"][0])} Imidazol am Zink', "gelöst"])
    if h:
        rows.append(["Quartärstruktur von Hämoglobin", "Kontaktfedern zwischen den Ketten", f'Verschiebung {de(h["shift"], 1)} statt {de(h["shift0"], 0)} Å', "gelöst als Erweiterung"])
    if ve:
        rows.append(["Liposomen aus 400 Lipiden; Vesikel aus zufälligem Start", "Geometrie; Lauf ohne Ladungen; mehrfache Laufzeit",
                     "400 Lipide reichen geometrisch nicht; " + (f'sehr kleines Vesikel (600 bis 700 Lipide) in {ve["n_lipo"]} von {ve["n_fin"]} langen Läufen' if ve["n_lipo"] else f'nach langer Laufzeit noch {rng(ve["agg"], 0)} Aggregate'),
                     "erklärt; Vesikel aus allen Lipiden nur vom Ziegel-Start"])
    if k:
        rows.append(["Kalata B1: Schwelle und Pore", "drei Startzahlen je Konzentration", f'verformt in {k["nb"]} von {k["n"]} Läufen über 200 Peptiden; Pore in {k["pores"][0]} von {k["pores"][1]}', "als Wahrscheinlichkeit belegt"])
    if sf:
        rows.append(["Tenside: Luftparameter, Sättigung", "Eichung an Oberflächenspannungen reiner Flüssigkeiten", f'Sättigung bei {rng(sf["cov"], 1)} pro nm² und {rng(sf["gam"], 0)} mN/m (Messwert 2,2 und 32)', "gelöst"])
    rows.append(["Salz 150 mmol/l als Wahl", "Calmodulin bei 0, 150 und 500 mmol/l", "mit Stabilisierung kein Unterschied", "gelöst"])
    rows.append(["a<sub>ij</sub> nicht nachrechenbar", "COSMO-SAC aus Sigma-Profilen", "hydrophobe Fragmente auf etwa 2 bestätigt; polare weichen ab", "teils; Ionen stehen aus"])
    rows.append(["Statistik: meist ein Lauf je Bedingung", "weitere Startzahlen", "je 3 bis 5 Läufe für Kalata B1, Bead-Volumen, Calmodulin mit Salz und Insulin auf der Oberfläche", "teils; Rest ein Lauf"])
    return table([("offener Punkt", False), ("Ansatz", False), ("Ergebnis", False), ("Stand", False)], rows)


OFFEN = """
<ul>
<li><strong>Bead-Volumen je Fragment.</strong> Gerechnet ist nur die spannungsfreie DMPC-Membran. Die Formel für gemischte Paare ist nicht mit der Veröffentlichung abgeglichen; für die Kopfgruppe steht ein mittleres Volumen statt der Werte je Fragment.</li>
<li><strong>Zeitskala.</strong> Eine gemeinsame Uhr für Wasser und Lipide kostet ein Vielfaches an Schritten. Die Versuche bleiben bei einheitlicher Reibung, Zeiten in Schritten. Die Viskosität ist nicht geprüft.</li>
<li><strong>Mechanik der Membran.</strong> Sie ist zu weich und reißt erst bei großer Dehnung. Die Ursache ist nicht nachgewiesen; die Abstoßung der Ketten gegen Wasser müsste dazu an der Grenzflächenspannung geprüft werden, und das änderte die ganze Membran.</li>
<li><strong>Zinkricinoleat.</strong> Welche der drei Arten, die Schicht zu halten, der Rechnung der Arbeit entspricht, ist offen. Die gebundenen Anteile der Aminosäuren und Peptide sind nach 50 000 Schritten nicht im Gleichgewicht.</li>
<li><strong>Hämoglobin.</strong> Die Kontaktfedern halten die Anordnung der Untereinheiten fest; vorhersagen kann das Modell sie nicht.</li>
<li><strong>Vesikel.</strong> Aus zufälliger Verteilung entsteht auch in 1 000 000 Schritten kein Vesikel aus allen 1800 Lipiden; die langen Läufe sind zwei, einer davon unvollständig.</li>
<li><strong>Kalata B1.</strong> Ob das große Aggregat im Wasser bei 14 bis 34 mmol/l der Wirklichkeit entspricht, ist ohne Messwert nicht zu prüfen; bei millimolarer Konzentration ist das Peptid gemessen überwiegend monomer.</li>
<li><strong>Tenside.</strong> Die Läufe oberhalb der Sättigung sind nicht im Gleichgewicht. Die Luft ist eine dichte Bead-Flüssigkeit, die Eichung gilt für einzelne Beads, DME gegen Wasser ist durch Ethanol ersetzt.</li>
<li><strong>a<sub>ij</sub>.</strong> Für geladene Fragmente fehlen eigene Sigma-Profile; die quantenchemischen Rechnungen dazu sind vorbereitet, aber nicht gelaufen.</li>
<li><strong>Statistik.</strong> Mehrere Startzahlen gibt es für die Membran, Calmodulin, Insulin, die Fusion, Kalata B1 und die Prüfung der fixierten Phase. Tenside, Hämoglobin, Mizellen, Vesikel sowie Aminosäuren und Peptide am Zinkricinoleat sind ein Lauf je Bedingung.</li>
</ul>
"""


def headline(F):
    return "Kettenregion, Tenside, Zinkricinoleat und Hämoglobin sind gelöst; Zeitskala, Fusion und Vesikel sind erklärt, bleiben aber Grenzen des Modells"


if __name__ == "__main__":
    O = collect()
    print("vol", O["vol"])
    for r in O["fric"]:
        print("fric", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in O["mech"]:
        print("mech", r["run"], r["n_lipids"], round(r["area_A"], 1), round(r["gamma_mNm"], 2), round(r["pore_max_nm"], 1))
    print("air", O["air"])
    for r in O["surf"]:
        print("surf", r)
    print("salt", O["salt"])
    print("hb", O["hb"])
    Z = O["zn"]
    print("layer", Z["layer"])
    print("his", {k: round(v.get("contact_His%d" % k[1], float("nan")), 3) for k, v in Z["his"].items()})
    print("mix", {k: v for k, v in list(Z["mix"].items())[:2]})
    for k, v in Z["ins"].items():
        print("ins", k, len(v), "touch", sum(r["first"] is not None for r in v), "stay", sum(r["stay"] for r in v), "im", [round(r["im_bound"], 1) if r["im_bound"] is not None else None for r in v])
    print("ins_mix", Z["ins_mix"])
    for k, v in O["ves"].items():
        print("ves", k, v if isinstance(v, dict) else (v[-1] if v else None))
    X = m2.experiments()
    html, F = sections(O, X)
    print(F)
    open("runs/m5/section_preview.html", "w", encoding="utf-8").write(html)
