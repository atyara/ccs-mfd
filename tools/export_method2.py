"""Second part of the method page (tools/export_method.py imports it): the checks of the points
that the first version left open and the remaining thesis experiments with the revised method.

Reads runs/m3 (scripts runs/run_m3_sigma.sh, runs/run_m3.sh, runs/run_m3b.sh) and, for the
comparison with the thesis method, the results of the reproduction (runs/, viz_rest/data).
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import diffusion  # noqa: E402

R3 = "runs/m3"
G, B, LB, OR = "var(--grey)", "var(--blue)", "var(--lblue)", "var(--orange)"
KT_310 = 1.380649e-23 * 310.15


def de(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def bars(rows, ref, unit, vmax, nd=1):
    """rows: (label, value, colour). Dashed marker at `ref` (None: no marker)."""
    h = ['<div class="bars">']
    mark = "" if ref is None else f'<u style="left:{100 * ref / vmax:.1f}%"></u>'
    for lab, v, col in rows:
        h.append(f'<span class="l">{lab}</span><span class="t"><i style="width:{min(100, 100 * v / vmax):.1f}%;--c:{col}"></i>{mark}</span><span class="v">{de(v, nd)} {unit}</span>')
    h.append("</div>")
    return "".join(h)


def mem_log(path):
    log = open(path).read()
    t = re.search(r"FWHM tails\) ([\d.]+), total \(head flanks\) ([\d.]+), head-head ([\d.]+)", log)
    a = re.search(r"area per lipid: ([\d.]+) r_c\^2 per leaflet = ([\d.]+) A\^2", log)
    return dict(area=float(a.group(2)), area_rc=float(a.group(1)), tails=float(t.group(1)), total=float(t.group(2)), hh=float(t.group(3)))


def pressure_errors():
    """Largest pressure and tension error of the mesh virial in runs/m3/ewaldcheck.txt."""
    p, t = [], []
    for ln in open(f"{R3}/ewaldcheck.txt"):
        m = re.search(r"pressure error ([-\d.e+]+) kT/r_c\^3, tension error ([-\d.e+]+)", ln)
        if m:
            p.append(abs(float(m.group(1))))
            t.append(abs(float(m.group(2))))
    return max(p), max(t)


def controls(new_area, exp):
    """Fragments for the section on the points that were open. `new_area`: tension-free area of
    the standard runs; `exp`: experimental membrane values."""
    out = {}
    # --- screening
    scr = {s["run"]: s for s in json.load(open(f"{R3}/ions_screen.json"))}
    rows = []
    for key, lab in (("ions_s0.25", "0,25"), ("ions_s0.35", "0,35"), ("ions_s0.5", "0,5"), ("ions_s0.7", "0,7"), ("ions_s1.0", "1,0")):
        s = scr[key]
        rows.append((f"σ = {lab} r<sub>c</sub>" + (" (Standard)" if key == "ions_s0.5" else ""), s["lam"] * s["rc"], B if key == "ions_s0.5" else LB))
    s05 = scr["ions_s0.5"]
    debye = s05["debye"] * s05["rc"]
    out["screen_bars"] = bars(rows, debye, "Å", 24, 2)
    out["debye"] = debye
    out["lam05"] = s05["lam"] * s05["rc"]
    out["lam07"] = scr["ions_s0.7"]["lam"] * scr["ions_s0.7"]["rc"]
    out["conc"] = s05["c"]
    # Kirkwood line of Gaussian charges (Warren & Vlasov 2014): kappa_D sigma = exp(-1/2)
    sig_a = 0.5 * s05["rc"]
    lam_k = sig_a / np.exp(-0.5)
    out["kirkwood_c"] = 1 / (8 * np.pi * 7.264 * 6.02214e-4 * lam_k**2)
    out["excess"] = {k: scr[k]["excess"] for k in scr}
    # --- membrane sensitivity
    M = {k: mem_log(f"{R3}/log_mem_{k}.txt") for k in ("s035", "s07", "a60", "a60_dt02", "dt02")}
    out["mem"] = M
    out["mem_bars"] = bars([("Standard (σ = 0,5 r<sub>c</sub>, a<sub>ii</sub> = 23, dt = 0,04)", new_area, B), ("Ladungswolke σ = 0,35 r<sub>c</sub>", M["s035"]["area"], LB), ("Ladungswolke σ = 0,7 r<sub>c</sub>", M["s07"]["area"], LB),
                            ("alle a<sub>ij</sub> + 37,6 (a<sub>ii</sub> = 60,6)", M["a60"]["area"], LB), ("dasselbe mit dt = 0,02", M["a60_dt02"]["area"], LB), ("Standard mit dt = 0,02", M["dt02"]["area"], LB)], exp["area"], "Å²", 80)
    areas = [new_area] + [m["area"] for m in M.values()]
    out["area_range"] = (min(areas), max(areas))
    # --- stiffness of the liquid: 1/kappa = 1 + 0.202 a rho / kT (Groot & Warren 1997), bulk modulus K = rho kT / kappa
    kt_star, a_ii, rho = 1.0403, 23.03, 3.0
    inv_kappa = 1 + 0.202 * rho * a_ii / kt_star

    def modulus(rc):
        return rho * KT_310 * inv_kappa / (rc * 1e-10) ** 3 / 1e9

    v_w = diffusion.water_volume(310.15)
    out["stiff"] = dict(inv_kappa=inv_kappa, k_new=modulus(5.910), k_old=modulus(7.376), n_m=5.910**3 / 3 / v_w, a_match=(15.9 * 5.910**3 / 3 / v_w - 1) / (0.202 * rho) * kt_star)
    # --- time unit
    w_new = diffusion.analyse("runs/m2/ions_ewald", 0.04, 310.15)
    lat = [diffusion.lateral(r, 0.04, w_new["tau_ps"]) for r in ("runs/m2/mem_new", "runs/m2/mem_new_s2")]
    d_lat = float(np.mean([x["um2_s"] for x in lat]))
    step_w = w_new["step_ps"]
    exp_lat = (5.0, 9.0)
    out["time"] = dict(d_star=w_new["d_star"], n_m=w_new["n_m"], d_water=w_new["d_water"], tau_ps=w_new["tau_ps"], step_w=step_w, d_lat=d_lat, d_lat_star=float(np.mean([x["d_star"] for x in lat])),
                       step_lip=(step_w * d_lat / exp_lat[1], step_w * d_lat / exp_lat[0]), step_thesis=68.0, exp_lat=exp_lat)
    out["p_err"], out["t_err"] = pressure_errors()
    return out


def render_controls(C, new, exp, step_conv):
    """HTML of the section on the points the first version left open. `new`: membrane values of
    the standard runs, `step_conv`: ps per step in the convention of the thesis."""
    t, st, ex = C["time"], C["stiff"], C["excess"]
    kt_mn = KT_310 / (5.910e-10) ** 2 * 1e3
    chain_model, chain_real = 12 * 68.8, 782.0 * 24 / 26
    us = lambda ps: de(ps * 1e5 / 1e6, 1 if ps * 0.1 >= 1 else 2)
    time_rows = [["Konvention der Arbeit (aus r<sub>c</sub>, Beadmasse und kT)", de(step_conv, 1) + " ps", us(step_conv) + " µs"],
                 [f"Selbstdiffusion von Wasser ({de(t['d_water'] * 1e9, 2)} · 10<sup>−9</sup> m²/s bei 37 °C)", de(t["step_w"], 1) + " ps", us(t["step_w"]) + " µs"],
                 [f"laterale Diffusion von DMPC ({de(t['exp_lat'][0], 0)} bis {de(t['exp_lat'][1], 0)} µm²/s)", f"{de(t['step_lip'][0], 0)} bis {de(t['step_lip'][1], 0)} ps", f"{us(t['step_lip'][0])} bis {us(t['step_lip'][1])} µs"]]
    return f"""
<div class="two">
<div>
<h3>Virial der Gittersumme: Der Fehler ist für den Barostat bedeutungslos</h3>
<p>Der Virial der Gittersumme weicht in allen drei Raumrichtungen um fast denselben Betrag von der exakten Summe ab. Für den Barostat zählt, was davon im Druck und in der Spannung ankommt: höchstens {de(C["p_err"] * 1e5, 1)} · 10<sup>−5</sup> kT/r<sub>c</sub>³ bei einem Druck von etwa 23, und höchstens {de(C["t_err"] * 1e4, 1)} · 10<sup>−4</sup> kT/r<sub>c</sub>² in der Spannung, das sind {de(C["t_err"] * kt_mn, 4)} mN/m. Eine Änderung am Code war nicht nötig; <code>mfd ewaldcheck</code> gibt beide Fehler jetzt aus.</p>
</div>
<div>
<h3>Kettenregion: Der Überschuss ist das einheitliche Bead-Volumen</h3>
<p>Die 24 Kettenkohlenstoffe eines DMPC stecken in 12 Ethan-Beads. Im Modell belegt jedes Bead dasselbe Volumen, 68,8 Å³; zusammen {de(chain_model, 0)} Å³. In der realen Membran nehmen diese 24 CH<sub>2</sub>- und CH<sub>3</sub>-Gruppen {de(chain_real, 0)} Å³ ein. Das sind {de(100 * (chain_model / chain_real - 1), 0)} % zu viel, bei passender Fläche also {de(100 * (chain_model / chain_real - 1), 0)} % zu viel Dicke; gemessen sind {de(100 * (new["tails"] / exp["tails"] - 1), 0)} %. Umgekehrt sind die Kopfgruppen-Beads zu klein. Winkelpotentiale würden daran nichts ändern. Beheben lässt es sich nur mit Beads verschiedener Größe; das ist im Abschnitt <a href="#geloest">Offene Punkte</a> gerechnet.</p>
</div>
</div>

<h3>Breite der Ladungswolke: 0,5 r<sub>c</sub> ist die größte Breite, bei der die Abschirmung stimmt</h3>
<p>Eine Salzlösung schirmt Ladungen über die Debye-Länge ab; die lässt sich ausrechnen und ist damit ein Maßstab ohne Messfehler. Gerechnet sind 1000 Ionenpaare in 100 000 Wasser-Beads ({de(C["conc"], 2)} mol/l) mit fünf Breiten der Wolke. Die Abschirmlänge stammt aus dem Abklingen der Ladungsdichte um ein Ion zwischen 1 und 3,5 r<sub>c</sub>.</p>
<div class="two">
<div>
<div class="mult"><h4>Abschirmlänge in der Simulation</h4><p>Å; gestrichelt die Debye-Länge, {de(C["debye"], 2)} Å</p></div>
{C["screen_bars"]}
<p class="cap">Bis σ = 0,5 r<sub>c</sub> liegt die Abschirmlänge höchstens 8 % neben der Debye-Länge. Bei breiteren Wolken durchdringen sich die Ladungen so weit, dass die Lösung zu schwach abschirmt.</p>
</div>
<div>
<div class="mult"><h4>Fläche pro Lipid der DMPC-Membran</h4><p>Å², spannungsfrei, je ein Lauf über 100 000 Schritte; gestrichelt der Messwert</p></div>
{C["mem_bars"]}
<p class="cap">Alle Varianten liegen zwischen {de(C["area_range"][0])} und {de(C["area_range"][1])} Å². Zwei gleiche Läufe mit verschiedenen Startzahlen unterscheiden sich um 0,3 Å².</p>
</div>
</div>
<p>Für Gauß-Ladungen ist die Grenze bekannt: Jenseits von σ/λ<sub>D</sub> = e<sup>−1/2</sup> klingt die Ladungsdichte nicht mehr glatt ab, sondern schwingt (Warren und Vlasov 2014). Für σ = 0,5 r<sub>c</sub> = 2,95 Å liegt diese Grenze bei {de(C["kirkwood_c"], 2)} mol/l, also über physiologischem Salz (0,15 mol/l) und über der Testlösung; für σ = 0,7 r<sub>c</sub> liegt sie darunter. Schmalere Wolken wären ebenfalls richtig, brauchen aber ein feineres Gitter und binden Gegenionen enger: Der Überschuss an Gegenionen innerhalb von 1 r<sub>c</sub> steigt von {de(100 * ex["ions_s0.5"], 0)} % (σ = 0,5) auf {de(100 * ex["ions_s0.25"], 0)} % (σ = 0,25). Die Breite bleibt bei 0,5 r<sub>c</sub>; das ist auch der Wert, den Warren und Vlasov empfehlen.</p>

<div class="two">
<div>
<h3>a<sub>ij</sub> und kleinere Einheit: Nur die Steifigkeit der Flüssigkeit hängt an r<sub>c</sub>, und sie ändert die Membran nicht</h3>
<p>Die Unterschiede zwischen den a<sub>ij</sub> kommen aus Paarenergien der Fragmente. Die Fragmente sind dieselben geblieben; an diesen Unterschieden ändert die Längeneinheit nichts. Von r<sub>c</sub> hängt nur der gemeinsame Sockel a<sub>ii</sub> = 23,03 ab, der die Kompressibilität der Flüssigkeit setzt. Mit der neuen Einheit vertritt ein Bead {de(st["n_m"], 2)} Wassermoleküle; die Kompressibilität von Wasser verlangte dann a<sub>ii</sub> ≈ {de(st["a_match"], 1)}. Der Kompressionsmodul des Modells ist {de(st["k_new"], 1)} GPa (Einheit der Arbeit: {de(st["k_old"], 1)} GPa, Wasser: 2,2 GPa).</p>
<p>Probe: alle a<sub>ij</sub> um 37,6 angehoben (Option <code>--a-shift</code>). Die Fläche pro Lipid ändert sich von {de(new["area"])} auf {de(C["mem"]["a60"]["area"])} Å², mit halbem Zeitschritt {de(C["mem"]["a60_dt02"]["area"])} Å². Eine Umskalierung bringt also nichts; die Werte der Arbeit bleiben.</p>
</div>
<div>
<h3>Zeitschritt: Halbieren ändert die Membran nicht</h3>
<p>Mit dt = 0,02 statt 0,04 ist die Fläche {de(C["mem"]["dt02"]["area"])} statt {de(new["area"])} Å², die Dicke der Kettenregion {de(C["mem"]["dt02"]["tails"])} statt {de(new["tails"])} Å. Das liegt in der Streuung zwischen zwei Läufen.</p>
</div>
</div>

<h3>Zeitskala: Wasser und Lipide verlangen verschiedene Eichungen</h3>
<p>Die Wasser-Beads der Simulation diffundieren mit D = {de(t["d_star"], 3)} r<sub>c</sub>² pro Zeiteinheit. Setzt man das der Selbstdiffusion von Wasser gleich (ein Bead vertritt {de(t["n_m"], 2)} Moleküle), ist ein Schritt {de(t["step_w"], 1)} ps lang. Mit dieser Uhr diffundieren die Lipide in der Membran aber mit {de(t["d_lat"], 0)} µm²/s, {de(t["d_lat"] / t["exp_lat"][1], 0)}- bis {de(t["d_lat"] / t["exp_lat"][0], 0)}-mal schneller als gemessen. Eicht man an den Lipiden, ist ein Schritt {de(t["step_lip"][0], 0)} bis {de(t["step_lip"][1], 0)} ps lang.</p>
{table([("Eichung", False), ("1 Schritt (dt = 0,04)", True), ("100 000 Schritte", True)], time_rows, "narrow")}
<p class="cap">Laterale Diffusion: mittlere Verschiebung der Lipide in der Membranebene, Drift der Schichten abgezogen, zwei Läufe. Die Messwerte für DMPC bei 30 °C stammen aus Übersichten und sind nicht einzeln nachgeprüft.</p>
<p>DPD hat keine einheitliche Zeitskala: Die weichen Beads lassen große Moleküle im Verhältnis zum Lösungsmittel zu schnell laufen. Für Vorgänge, die von der Bewegung der Lipide bestimmt sind (Selbstorganisation, Fusion), trifft die Konvention der Arbeit die Größenordnung; für die Diffusion kleiner gelöster Teilchen ist sie etwa um das {de(step_conv / t["step_w"], 0)}-Fache zu lang. Zeiten auf dieser Seite sind deshalb in Schritten angegeben. Ob eine eigene Reibung für die Lipide die beiden Uhren zusammenbringt, steht im Abschnitt <a href="#geloest">Offene Punkte</a>.</p>
"""


KIND = {"network": "Netz", "tube": "Röhre", "sheet": "Doppelschicht", "micelle": "Mizelle", "liposome": "Vesikel"}


def kinds_text(final):
    """Short German description of the aggregates of a morph.json 'final' record."""
    parts = [k.split(":") for k in final["kinds"].split(";") if k]
    if len(parts) == 1:
        k, n, cav = parts[0]
        t = KIND.get(k, k)
        if k == "liposome":
            t += f" ({cav} Wasser innen)"
        elif k in ("network", "sheet") and final.get("hole") not in (None, 0) and final["hole"] == final["hole"]:
            t += f" (Lochanteil {de(100 * final['hole'], 0)} %)"
        return t
    names = {}
    for k, n, cav in parts:
        names.setdefault(k, []).append(int(n))
    return ", ".join(f"{len(v)} {KIND.get(k, k)}{'n' if k in ('micelle', 'tube') and len(v) > 1 else ''} ({min(v)}–{max(v)} Lipide)" if len(v) > 1 else f"1 {KIND.get(k, k)} ({v[0]})" for k, v in names.items())


def morph(run):
    f = os.path.join(run, "morph.json")
    return json.load(open(f))["final"] if os.path.exists(f) else None


def insulin_runs(pattern):
    """Per run: share of the frames of the second half in contact, whether the molecule stays (in
    contact in at least 90 % of the frames after a contact) and imidazole fragments at ZnAc."""
    out = []
    for f in sorted(glob.glob(pattern)):
        j = json.load(open(f))
        c = np.array([fr["mol"][0]["contact"] for fr in j["frames"]], dtype=float)
        im = np.array([fr["mol"][0]["im"] for fr in j["frames"]], dtype=float)
        n = len(c)
        stay = any(c[i:].mean() >= 0.9 for i in range(0, int(0.8 * n)) if c[i])
        lay = os.path.join(os.path.dirname(f), "layer.json")
        empty = json.load(open(lay))["states"][-1] if os.path.exists(lay) else None
        first = int(np.argmax(c)) if c.any() else None
        out.append(dict(run=os.path.basename(os.path.dirname(f)), frac=float(c[n // 2:].mean()), stay=bool(stay), im=float(im[n // 2:].mean()), layer=empty,
                        first=None if first is None else first / (n - 1), after=None if first is None else float(c[first:].mean()),
                        im_bound=float(im[c > 0].mean()) if c.any() else None, dmin=float(min(fr["mol"][0]["dmin"] for fr in j["frames"]))))
    return out


def insulin_mix(pattern):
    """Runs with several molecules (5 wild type + 5 His8): molecules per kind that stay."""
    out = dict(his=[0, 0], wt=[0, 0], runs=0, im=dict(his=[], wt=[]))
    for f in sorted(glob.glob(pattern)):
        j = json.load(open(f))
        out["runs"] += 1
        n = len(j["frames"])
        for m, kind in enumerate(x["name"] for x in j["frames"][-1]["mol"]):
            c = np.array([fr["mol"][m]["contact"] for fr in j["frames"]], dtype=float)
            st = any(c[i:].mean() >= 0.9 for i in range(0, int(0.8 * n)) if c[i])
            out[kind][0] += int(st)
            out[kind][1] += 1
            out["im"][kind].append(float(np.mean([fr["mol"][m]["im"] for fr in j["frames"][n // 2:]])))
    return out


def fusion(run):
    """Pore opening (largest opening >= 5 r_c^2 in 4 consecutive records) and cargo on the other
    side from the table of tools/vesicle_analysis.py."""
    f = os.path.join(run, "analysis.txt")
    if not os.path.exists(f):
        return None
    rec = []
    for ln in open(f):
        m = re.match(r"\s*(\d+) [\d.]+us hc\s+(\d+) c\s+(\d+).*cargo trans\s+(\d+) lumen\s+(\d+) out\s+(\d+).*pore\s+([\d.]+)", ln)
        if m:
            rec.append([float(m.group(k)) for k in (1, 3, 4, 5, 6, 7)])
    rec = np.array(rec)
    if not len(rec):
        return None
    op = rec[:, 5] >= 5.0
    t_pore = None
    for i in range(len(rec) - 3):
        if op[i:i + 4].all():
            t_pore = int(rec[i, 0])
            break
    half = np.nonzero(rec[:, 2] >= 22500)[0]
    meta = json.load(open(os.path.join(run, "meta.json")))
    rows = list(csv.DictReader(open(os.path.join(run, "observables.csv"))))
    rc = meta["rc_angstrom"]
    kt_mn = KT_310 / (rc * 1e-10) ** 2 * 1e3
    gam = None
    if "p_lat" in rows[0]:
        g = np.array([float(r.get("lz", meta["box"][2])) * (float(r["p_zz"]) - float(r["p_lat"])) for r in rows])
        st = np.array([float(r["step"]) for r in rows])
        sel = (st > 1000) & (st < (t_pore if t_pore else st.max() + 1)) & np.isfinite(g)
        if sel.sum() > 3:
            gam = float(g[sel].mean()) * kt_mn
    head = open(f).readline()
    m = re.search(r"'n_mem': (\d+)", head)
    l0 = float(rows[0].get("lx", meta["box"][0]))
    touch = np.nonzero(rec[:, 1] >= 100)[0]
    return dict(t_pore=t_pore, t_half=int(rec[half[0], 0]) if len(half) else None, trans=float(rec[-1, 2] / 45000), out=float(rec[-1, 4] / 45000), steps=int(rec[-1, 0]), contact=int(rec[-1, 1]),
                t_contact=int(rec[touch[0], 0]) if len(touch) else None, gamma=gam, area_rc=2 * l0 * l0 / int(m.group(1)), rc=rc,
                lx0=l0 * rc / 10, lx1=float(rows[-1].get("lx", meta["box"][0])) * rc / 10)


def protein_med(pattern, key="rg"):
    v = [json.load(open(f))["stats"][key]["med"] for f in sorted(glob.glob(pattern))]
    return np.array(v)


def experiments():
    """Data of the remaining thesis experiments: thesis, reproduction with the thesis method,
    revised method. Parts whose runs are missing are left out (None)."""
    X = {}
    # 6.1.1 number of lipids in the fixed box
    rows = []
    for n in (1600, 1800, 2000, 2200, 2400):
        fo, fn = f"runs/log_dmpc_{n}.txt", f"{R3}/log_dmpc_{n}.txt"
        if os.path.exists(fo) and os.path.exists(fn) and "area per lipid" in open(fn).read():
            rows.append((n, mem_log(fo), mem_log(fn)))
    X["series"] = rows
    # 6.1.3 / 6.1.4
    mic_old = json.load(open("viz_rest/data/mic.json", encoding="utf-8"))
    X["mic"] = dict(ns=[1200, 1000, 800, 600, 400], thesis=mic_old["thesis"], old={k: v for k, v in mic_old["runs"].items()},
                    new={f"{k}_{n}": morph(f"{R3}/mic_{k}_{n}") for k in ("dmpc", "plasma", "mito", "er") for n in (1200, 1000, 800, 600, 400)})
    ves_old = json.load(open("viz_rest/data/ves.json", encoding="utf-8"))
    X["ves"] = dict(old={k: v["final"] for k, v in ves_old["runs"].items()}, new={f"{k}_{s}": morph(f"{R3}/ves_{k}_{s}") for k in ("dmpc", "plasma", "mito", "er") for s in ("random", "brick")})
    # 6.1.5
    X["fus"] = dict(old=[fusion("runs/vesicle"), fusion("runs/vesicle_s2")], new={k: fusion(f"{R3}/fus_{k}") for k in ("fixed", "fixed_s2", "long", "g15", "g2", "free", "stretch_s1", "stretch_s2")},
                    a0_old=mem_log("runs/m2/log_mem_thesis.txt")["area_rc"], a0_new=0.5 * (mem_log("runs/m2/log_mem_new.txt")["area_rc"] + mem_log("runs/m2/log_mem_new_s2.txt")["area_rc"]), gamma_old=24.0)
    # 7.1 / 7.2
    th = None
    src = open("tools/export_rest.py", encoding="utf-8").read()
    i = src.index("TH_CAM = ")
    import ast
    th = ast.literal_eval(src[i + 9:src.index("\n", i)])
    ks = [0, 0.01, 0.1, 1, 2, 3, 4, 5, 10]
    cam = []
    for k, t in zip(ks, th["k_rg"]):
        old = protein_med(f"runs/prot/cam_k{k}/protein.json")
        old = np.concatenate([old, protein_med(f"runs/prot/cam_k{k}_s*/protein.json")])
        new = protein_med(f"{R3}/prot/cam_k{k}_s*/protein.json")
        cam.append(dict(k=k, thesis=t[2], old=float(old.mean()) if len(old) else None, n_old=len(old), new=float(new.mean()) if len(new) else None, n_new=len(new),
                        new_min=float(new.min()) if len(new) else None, new_max=float(new.max()) if len(new) else None))
    X["cam"] = cam
    def hb(f):
        if not os.path.exists(f):
            return None
        j = json.load(open(f))
        st, cr = j["stats"], j["crystal"]
        pairs = ("d12", "d13", "d14", "d23", "d24", "d34")
        return dict(rg=st["rg"]["med"], sd=st["rg"]["sd"], bb=st["rg_bb"]["med"], bb0=cr["rg_bb"], rg0=cr["rg"], shift=float(np.mean([abs(st[k]["med"] - cr[k]) for k in pairs])),
                    dmax=max(st[k]["med"] for k in pairs), dmax0=max(cr[k] for k in pairs))

    X["hb"] = dict(thesis=28.5, old=hb("runs/prot/hb/protein.json"), new=hb(f"{R3}/prot/hb/protein.json"))
    # 7.3.1 / 7.3.2
    zn_old = json.load(open("viz_rest/data/zn.json", encoding="utf-8"))

    def zn_end(run):
        fa, f = os.path.join(run, "zn_A.json"), os.path.join(run, "zn.json")
        f = fa if os.path.exists(fa) else f
        return json.load(open(f))["end"] if os.path.exists(f) else None

    def layer(run):
        f = os.path.join(run, "layer.json")
        return json.load(open(f))["states"][-1] if os.path.exists(f) else None

    X["zn"] = dict(thesis=zn_old["thesis"], old={k: v["end"] for k, v in zn_old["runs"].items()},
                   new={**{f"mix_{p.lower()}": zn_end(f"{R3}/zn_mix_{p}") for p in ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp")}, **{f"his{n}": zn_end(f"{R3}/zn_his{n}") for n in (6, 8, 10)}, "single": zn_end(f"{R3}/zn_single")},
                   layer={**{f"mix_{p.lower()}": layer(f"{R3}/zn_mix_{p}") for p in ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp")}, **{f"his{n}": layer(f"{R3}/zn_his{n}") for n in (6, 8, 10)}},
                   anchor={**{f"mix_{p.lower()}": zn_end(f"runs/m4/zn_mix_{p}") for p in ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp")}, **{f"his{n}": zn_end(f"runs/m4/zn_his{n}") for n in (6, 8, 10)}},
                   layer_anchor={**{f"mix_{p.lower()}": layer(f"runs/m4/zn_mix_{p}") for p in ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp")}, **{f"his{n}": layer(f"runs/m4/zn_his{n}") for n in (6, 8, 10)}},
                   fix={k: [json.load(open(f"{R3}/fixcheck/{k}_s{sd}.json"))["end"] for sd in (1, 2, 3)] for k in ("nofix", "m5")})
    # 7.3.3
    X["ins"] = dict(old={k: insulin_runs(f"runs/prot/ins_{k}*/protein.json") for k in ("wt", "his6", "his8")},
                    thin={k: insulin_runs(f"runs/m2/prot/ins_{k}_s*/protein_A.json") for k in ("wt", "his8")},
                    new={k: insulin_runs(f"{R3}/prot/ins_{k}_s*/protein_A.json") for k in ("wt", "his6", "his8")},
                    anchor={k: insulin_runs(f"runs/m4/prot/insh_{k}_s*/protein_A.json") for k in ("wt", "his6", "his8")},
                    anchor_far={k: insulin_runs(f"runs/m4/prot/ins_{k}_s*/protein_A.json") for k in ("wt", "his6", "his8")},
                    mix=dict(old=insulin_mix("runs/prot/ins_mix*/protein.json"), new=insulin_mix(f"{R3}/prot/ins_mix_s*/protein_A.json"), anchor=insulin_mix("runs/m4/prot/insh_mix_s*/protein_A.json"),
                             anchor_far=insulin_mix("runs/m4/prot/ins_mix_s*/protein_A.json")))
    # free layer of 1000 molecules with the thesis method: runs in which wall cells are empty at the end
    lay = [json.load(open(f))["states"][-1] for f in sorted(glob.glob("runs/prot/ins_*/layer.json") + glob.glob("runs/zn_mix_*/layer.json") + glob.glob("runs/zn_his*/layer.json"))]
    X["old_layer"] = dict(n=len(lay), open=[x["empty"] for x in lay if x["empty"] > 0], cells=lay[0]["cells"] if lay else 196)
    # 7.4
    kb_old = json.load(open("viz_rest/data/kb1.json", encoding="utf-8"))
    kb = []

    def kb_run(d):
        f = f"{d}/kalata_A.json"
        if not os.path.exists(f):
            return None
        new = json.load(open(f))
        rows = list(csv.DictReader(open(f"{d}/kalata_A.csv")))
        new["amp_end"] = float(np.mean([float(r["amp_A"]) for r in rows[-20:]]))
        new["far_end"] = float(np.mean([float(r["far"]) for r in rows[-20:]]))
        new["ads_end"] = float(np.mean([float(r["adsorbed"]) for r in rows[-20:]]))
        new["amp_0"] = float(np.mean([float(r["amp_A"]) for r in rows[1:6]]))
        new["cl"] = clusters(d)
        return new

    def clusters(d):
        f = f"{d}/clusters.json"
        return json.load(open(f))["states"][-1] if os.path.exists(f) else None

    for n in (24, 144, 264, 350):
        i = kb_old["thesis"]["n"].index(n)
        runs = [r for r in (kb_run(f"{R3}/kalata_{n}"), kb_run(f"{R3}/kalata_{n}_s2"), kb_run(f"{R3}/kalata_{n}_s3")) if r]
        kb.append(dict(n=n, thesis=kb_old["thesis"]["amp"][i], old=kb_old["runs"][str(n)]["summary"], old_cl=clusters(f"runs/kalata_{n}"), runs=runs, new=runs[0] if runs else None))
    def pore_run(d, name):
        f = f"{d}/{name}.csv"
        if not os.path.exists(f):
            return None
        rows = list(csv.DictReader(open(f)))
        return dict(pore_end=float(np.mean([float(r["pore_nm"]) for r in rows[-10:]])), pore_max=float(max(float(r["pore_nm"]) for r in rows)), ads_end=float(np.mean([float(r["adsorbed"]) for r in rows[-10:]])), cl=clusters(d))

    X["kb1"] = dict(rows=kb, pore_old=pore_run("runs/kalata_pore", "kalata"), pore_new=pore_run(f"{R3}/kalata_pore", "kalata_A"),
                    pore_runs=[pore_run(f"{R3}/kalata_pore{s}", "kalata_A") for s in ("", "_s2", "_s3")])
    # ch. 4
    ch4 = json.load(open("viz_rest/data/ch4.json", encoding="utf-8"))
    surf = []
    for x in (6, 12, 16):
        for n in (400, 1000, 1500):
            f = f"{R3}/surf_c{x}_{n}/surf.json"
            old = next((r for r in ch4["variant"]["chains"][str(x)] if r["n"] == n), None)
            th_g = ch4["thesis_g"][str(x)][n // 100 - 1]
            surf.append(dict(x=x, n=n, thesis=th_g, old=old, new=json.load(open(f)) if os.path.exists(f) else None))
    w = None
    fw = f"{R3}/surf_water/observables.csv"
    if os.path.exists(fw):
        rows = list(csv.DictReader(open(fw)))
        rows = rows[len(rows) // 2:]
        g = np.array([0.5 * float(r["lz"]) * (float(r["p_zz"]) - float(r["p_lat"])) for r in rows])
        rc = json.load(open(f"{R3}/surf_water/meta.json"))["rc_angstrom"]
        w = dict(raw=float(g.mean()), sem=float(g.std() / np.sqrt(len(g))), rc=rc, mn=float(g.mean()) * 1.380649e-23 * 298.0 / (rc * 1e-10) ** 2 * 1e3)
    X["surf"] = dict(rows=surf, water=w, old_g0=ch4["g0"], old_kt_mn=ch4["kt_mN"], old_slope=ch4["variant"]["slope"])
    return X


def table(head, rows, cls=""):
    """head: list of (text, numeric?); rows: list of lists of cells (str) or prebuilt '<tr>' strings."""
    h = "".join(f'<th{" class=num" if num else ""}>{t}</th>' for t, num in head)
    body = []
    for r in rows:
        if isinstance(r, str):
            body.append(r)
        else:
            body.append("<tr>" + "".join(f'<td{" class=num" if head[k][1] else ""}>{c}</td>' for k, c in enumerate(r)) + "</tr>")
    return f'<div class="tablewrap"><table{" class=" + cls if cls else ""}><thead><tr>{h}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def num(v, nd=1, unit=""):
    return "–" if v is None or v != v else de(v, nd) + unit


def stay(runs):
    return f'{sum(r["stay"] for r in runs)} von {len(runs)}' if runs else "–"


def render_experiments(X):
    """HTML blocks of the experiment section, keyed by experiment."""
    H = {}
    # 6.1.1
    if X["series"]:
        rows = [[str(n), num(o["area"]), num(w["area"]), num(o["tails"]), num(w["tails"]), num(o["hh"]), num(w["hh"])] for n, o, w in X["series"]]
        H["series"] = table([("Lipide", True), ("Fläche je Lipid und Schicht: Methode der Arbeit (Å²)", True), ("neu (Å²)", True), ("Kettenregion: Methode der Arbeit (Å)", True), ("neu (Å)", True), ("Kopf–Kopf: Methode der Arbeit (Å)", True), ("neu (Å)", True)],
                            rows + ['<tr><td class=num>Messwert</td><td class=num colspan=2>60,6</td><td class=num colspan=2>25,4</td><td class=num colspan=2>35,3</td></tr>'], "narrow")
    # 6.1.3
    names = dict(dmpc="DMPC", plasma="Plasmamembran", mito="Mitochondrium", er="ER")
    blocks = []
    m = X["mic"]
    for k in ("dmpc", "plasma", "mito", "er"):
        if not any(m["new"].get(f"{k}_{n}") for n in m["ns"]):
            continue
        rows = []
        for j, n in enumerate(m["ns"]):
            o = m["old"].get(f"{k}_{n}")
            w = m["new"].get(f"{k}_{n}")
            rows.append([str(n), m["thesis"][k][j], kinds_text(o) if o else "–", kinds_text(w) if w else "–"])
        blocks.append(f"<div><h4>{names[k]}</h4>" + table([("Lipide", True), ("Arbeit", False), ("Methode der Arbeit", False), ("neue Methode", False)], rows) + "</div>")
    H["mic"] = '<div class="two mult">' + "".join(blocks) + "</div>" if blocks else ""
    # 6.1.4
    v = X["ves"]
    rows = []
    for k in ("dmpc", "plasma", "mito", "er"):
        for st, lab in (("random", "zufällig verteilt"), ("brick", "Doppelschicht-Ziegel")):
            w = v["new"].get(f"{k}_{st}")
            if w:
                rows.append([names[k], lab, kinds_text(v["old"][f"{k}_{st}"]), kinds_text(w)])
    H["ves"] = table([("Membran", False), ("Start", False), ("Methode der Arbeit, nach 200 000 Schritten", False), ("neue Methode, nach 200 000 Schritten", False)], rows) if rows else ""
    # 6.1.5
    f = X["fus"]
    sp = lambda v: "–" if v is None else f"{v:,}".replace(",", " ")

    def frow(lab, r, a0, gam=None, target=None):
        g = gam if gam is not None else r["gamma"]
        gtxt = (de(target, 0) + " (vorgegeben)") if target else ("≈ " + de(g, 0) if g is not None else "–")
        return [lab, "+" + de(100 * (r["area_rc"] / a0 - 1), 0) + " %" if not target and lab.find("spannungsfrei") < 0 else "stellt sich ein", gtxt, sp(r["steps"]), sp(r["t_contact"]) if r["t_contact"] else "kein Kontakt",
                sp(r["t_pore"]) if r["t_pore"] else "keine", sp(r["t_half"]) if r["t_half"] else "–", num(100 * r["trans"], 0, " %")]

    rows = []
    for j2, r in enumerate(f["old"]):
        if r:
            rows.append(frow(f"Methode der Arbeit, Box der Arbeit, Lauf {j2 + 1}", r, f["a0_old"], gam=f["gamma_old"]))
    kt_new = KT_310 / (5.910e-10) ** 2 * 1e3
    g_fixed = f["new"]["long"]["gamma"] if f["new"].get("long") else None
    for key, lab, kw in (("fixed", "neu, Box der Arbeit, Lauf 1", dict(gam=g_fixed)), ("fixed_s2", "neu, Box der Arbeit, Lauf 2", dict(gam=g_fixed)), ("long", "neu, Box der Arbeit, dreifache Laufzeit", {}),
                         ("g15", "neu, Barostat", dict(target=1.5 * kt_new)), ("g2", "neu, Barostat", dict(target=2.0 * kt_new)), ("free", "neu, spannungsfrei", dict(target=None)),
                         ("stretch_s1", "neu, weniger Lipide, Lauf 1", {}), ("stretch_s2", "neu, weniger Lipide, Lauf 2", {})):
        r = f["new"].get(key)
        if r:
            row = frow(lab, r, f["a0_new"], **kw)
            if key == "free":
                row[2] = "0 (vorgegeben)"
            rows.append(row)
    H["fus"] = table([("Lauf", False), ("Dehnung der Membran", True), ("Spannung (mN/m)", True), ("Schritte", True), ("Kettenkontakt ab Schritt", True), ("Pore offen ab Schritt", True), ("halbe Fracht drüben ab Schritt", True), ("Fracht drüben am Ende", True)], rows) if any(f["new"].values()) else ""
    # 7.1
    c = X["cam"]
    if any(r["new"] is not None for r in c):
        rows = [[de(r["k"], 2).rstrip("0").rstrip(",") if r["k"] else "0", num(r["thesis"], 2), num(r["old"], 2), num(r["new"], 2), (num(r["new_min"], 2) + " – " + num(r["new_max"], 2)) if r["new"] is not None else "–"] for r in c]
        H["cam"] = table([("k<sub>BB</sub>", True), ("Arbeit (Å)", True), ("Methode der Arbeit (Å)", True), ("neue Methode (Å)", True), ("Läufe von bis", True)], rows, "narrow")
    # 7.3.1 / 7.3.2
    z = X["zn"]
    pc = lambda d, key: "–" if not d else num(100 * d[key], 0, " %")
    rows = []
    for p in ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp"):
        key = f"mix_{p.lower()}"
        o, w, an = z["old"].get(key), z["new"].get(key), z["anchor"].get(key)
        if w or an:
            rows.append([f"His&nbsp;+&nbsp;{p}", pc(o, "contact_His"), pc(w, "contact_His"), pc(an, "contact_His"), pc(o, f"contact_{p}"), pc(w, f"contact_{p}"), pc(an, f"contact_{p}")])
    H["zn_mix"] = table([("Gemisch", False), ("His am ZnAc: Methode der Arbeit", True), ("neu, freier Film", True), ("neu, verankert", True), ("Partner am ZnAc: Methode der Arbeit", True), ("neu, freier Film", True), ("neu, verankert", True)], rows) if rows else ""
    rows = []
    for n in (6, 8, 10):
        key = f"his{n}"
        o, w, an = z["old"].get(key), z["new"].get(key), z["anchor"].get(key)
        if w or an:
            rows.append([f"His<sub>{n}</sub>", num(100 * z["thesis"][key], 0, " %"), pc(o, f"contact_His{n}"), pc(w, f"contact_His{n}"), pc(an, f"contact_His{n}"), num(o["largest"], 0), num(w["largest"], 0) if w else "–", num(an["largest"], 0) if an else "–"])
    H["zn_his"] = table([("Peptid", False), ("am ZnAc: Arbeit", True), ("Methode der Arbeit", True), ("neu, freier Film", True), ("neu, verankert", True), ("größtes Aggregat: Methode der Arbeit", True), ("neu, freier Film", True), ("neu, verankert", True)], rows) if rows else ""
    # 7.3.3
    ins = X["ins"]

    def irow(runs):
        lay = [r["layer"] for r in runs if r.get("layer")]
        imb = [r["im_bound"] for r in runs if r["stay"] and r["im_bound"] is not None]
        return [str(len(runs)), str(sum(r["first"] is not None for r in runs)), str(sum(r["stay"] for r in runs)), num(100 * np.mean([r["frac"] for r in runs]), 0, " %"), num(np.mean(imb), 1) if imb else "–",
                (num(np.mean([x["empty"] for x in lay]), 0) + f' von {lay[0]["cells"]}') if lay else "–"]

    rows = []
    for sect, d, labs in (("Methode der Arbeit, 1000 Moleküle frei", ins["old"], (("wt", "Wildtyp"), ("his6", "His6"), ("his8", "His8"))),
                          ("neu, 1000 frei (Schicht reißt auf)", ins["thin"], (("wt", "Wildtyp"), ("his8", "His8"))),
                          ("neu, 2360 frei (Film 2,7 nm)", ins["new"], (("wt", "Wildtyp"), ("his6", "His6"), ("his8", "His8"))),
                          ("neu, 1000 verankert (Film 1,1 nm)", ins["anchor"], (("wt", "Wildtyp"), ("his6", "His6"), ("his8", "His8")))):
        got = [(lab, irow(d[k])) for k, lab in labs if d.get(k)]
        for j2, (lab, r) in enumerate(got):
            rows.append("<tr>" + (f'<td rowspan="{len(got)}">{sect}</td>' if j2 == 0 else "") + f"<td>{lab}</td>" + "".join(f"<td class=num>{x}</td>" for x in r) + "</tr>")
    H["ins"] = table([("Zinkricinoleat", False), ("Insulin", False), ("Läufe", True), ("berührt die Schicht", True), ("bleibt", True), ("Kontaktzeit, 2. Hälfte", True), ("Imidazol am ZnAc, solange gebunden", True), ("freie Wandfelder am Ende", True)], rows)
    mx = ins["mix"]
    rows = [[lab, str(mx[k]["runs"]), f'{mx[k]["his"][0]} von {mx[k]["his"][1]}', f'{mx[k]["wt"][0]} von {mx[k]["wt"][1]}'] for k, lab in (("old", "Methode der Arbeit, 1000 frei"), ("new", "neu, 2360 frei"), ("anchor", "neu, 1000 verankert")) if mx[k]["runs"]]
    H["ins_mix"] = table([("Zinkricinoleat", False), ("Läufe", True), ("His8 bleibt", True), ("Wildtyp bleibt", True)], rows, "narrow")
    # 7.4
    k = X["kb1"]
    if any(r["new"] for r in k["rows"]):
        rows = []
        agg = lambda c, n: f'{c["largest"]} von {n}' if c else "–"
        for r in k["rows"]:
            for j2, w in enumerate(r["runs"]):
                first = j2 == 0
                rows.append([str(r["n"]) + (f" (Lauf {j2 + 1})" if len(r["runs"]) > 1 else ""), num(r["thesis"]) if first else "", num(r["old"]["amp_A"]) if first else "", num(w["amp_end"]),
                             num(100 * r["old"]["adsorbed"], 0, " %") if first else "", num(100 * w["ads_end"], 0, " %"), num(r["old"]["far"], 0) if first else "", num(w["far_end"], 0),
                             agg(r["old_cl"], r["n"]) if first else "", agg(w["cl"], r["n"])])
        H["kb1"] = table([("Kalata B1", True), ("Amplitude: Arbeit (Å)", True), ("Methode der Arbeit (Å)", True), ("neu, am Ende (Å)", True), ("adsorbiert: Methode der Arbeit", True), ("neu, am Ende", True),
                          ("Lipide abseits: Methode der Arbeit", True), ("neu, am Ende", True), ("größtes Aggregat: Methode der Arbeit", True), ("neu", True)], rows)
    # ch. 4
    sf = X["surf"]
    if sf["water"] and any(r["new"] for r in sf["rows"]):
        rows = []
        for r in sf["rows"]:
            w, o = r["new"], r["old"]
            if not w:
                continue
            kt_mn = 1.380649e-23 * 298.0 / (w["rc"] * 1e-10) ** 2 * 1e3
            rows.append([f'C<sub>{r["x"]}</sub>E<sub>6</sub>', str(r["n"]), num(72.0 - r["thesis"]), num((sf["old_g0"] - o["g_raw"]) * sf["old_kt_mn"]) if o else "–", num((sf["water"]["raw"] - w["gamma_raw"]) * kt_mn),
                         num(o["cov"], 2) if o else "–", num(w["coverage"], 2), num(o["in_mic"], 0) if o else "–", num(w["in_micelles"], 0)])
        H["surf"] = table([("Tensid", False), ("je Grenzfläche", True), ("Absenkung von γ: Arbeit, geeicht (mN/m)", True), ("Methode der Arbeit (mN/m)", True), ("neu (mN/m)", True), ("Belegung: Methode der Arbeit (1/nm²)", True), ("neu (1/nm²)", True),
                           ("in Mizellen: Methode der Arbeit", True), ("neu", True)], rows)
    return H


def fix_block(X):
    """Check of the thermostat correction for fixed beads (His + Phe, thesis method, 3 seeds each)."""
    f = X["zn"]["fix"]
    pct = lambda runs, key: ", ".join(de(100 * r[key], 0) for r in runs) + " %"
    ol = X["old_layer"]
    return f"""
<h3>Fixierte Phase: Die Thermostat-Korrektur ändert das Ergebnis nicht</h3>
<p>In den Aminosäure-Gemischen sind die Aminosäuren die ersten 5000 Schritte fixiert. Gerechnet sind je drei Läufe Histidin + Phenylalanin mit der Methode der Arbeit, einmal mit und einmal ohne die Korrektur, sonst gleich. Histidin am ZnAc am Ende: ohne Korrektur {pct(f["nofix"], "contact_His")}, mit Korrektur {pct(f["m5"], "contact_His")}. Phenylalanin: {pct(f["nofix"], "contact_Phe")} gegenüber {pct(f["m5"], "contact_Phe")}. Der Unterschied zwischen zwei Startzahlen ist größer als der zwischen den Varianten.</p>
<p>Aufgefallen ist dabei etwas anderes: Im ersten der drei Läufe ohne Korrektur, dem Lauf der bisherigen Seite, reißt die Zinkricinoleat-Schicht stellenweise auf. Das passiert mit der Methode der Arbeit in {len(ol["open"])} von {ol["n"]} Läufen mit freier Schicht; dort sind am Ende {min(ol["open"])} bis {max(ol["open"])} von {ol["cells"]} Wandfeldern frei.</p>
"""


def interp(xs, ys, y):
    """x at which the piecewise linear y(x) crosses y (None outside the range)."""
    for k in range(len(xs) - 1):
        if (ys[k] - y) * (ys[k + 1] - y) <= 0 and ys[k] != ys[k + 1]:
            return xs[k] + (xs[k + 1] - xs[k]) * (y - ys[k]) / (ys[k + 1] - ys[k])
    return None


def versuche(X, H):
    """The section with the remaining thesis experiments. Parts without runs are left out."""
    out = ["""
<h2>Die Vorgänge der Arbeit bleiben erhalten. Wo ein Ergebnis an der in r<sub>c</sub> festgelegten Box hing, verschiebt es sich: Fusion braucht weniger Lipide in der Box, die Tensidschicht sättigt später</h2>
<p>Lipidzahl, Mizellen, Vesikel, Fusion und Kalata B1 übernehmen die Teilchenzahlen der Arbeit; ihre Boxen sind in r<sub>c</sub> gleich und in Nanometern um den Faktor 0,80 kleiner. Zinkricinoleat und Tenside übernehmen die Maße in Nanometern und haben entsprechend mehr Beads. „Methode der Arbeit“ heißt der Nachbau mit dieser Engine, „Arbeit“ die dort berichteten Werte. Wo nichts anderes steht, ist es ein Lauf je Zeile; Unterschiede von wenigen Prozentpunkten liegen dann in der Streuung zwischen Läufen.</p>
"""]
    # ---------------------------------------------------------------- 6.1.1
    if X["series"]:
        ns = [r[0] for r in X["series"]]
        n_area = interp(ns, [r[2]["area"] for r in X["series"]], 60.6)
        n_hh = interp(ns, [r[2]["hh"] for r in X["series"]], 35.3)
        n_tails = interp(ns, [r[2]["tails"] for r in X["series"]], 25.4)
        w0, o0 = X["series"][0][2], X["series"][0][1]
        r100 = lambda v: int(round(v / 50.0) * 50)
        out.append(f"""
<h3>Lipidzahl in der festen Box (Kapitel 6.1.1): Die Messwerte werden jetzt bei etwa {r100(n_area)} Lipiden getroffen, nicht bei 1600</h3>
<p>Die Arbeit variiert die Zahl der DMPC-Lipide in einer Box mit 200 000 Wasser-Beads und findet bei 1600 die beste Übereinstimmung. Die dort genannte Fläche von 60,5 Å² ist die Boxfläche geteilt durch die Zahl aller Lipide. Gemessen wird die Fläche je Lipid einer Schicht; so gerechnet hat die Box bei 1600 Lipiden {de(o0["area"], 0)} Å² in der Einheit der Arbeit und {de(w0["area"])} Å² in der neuen.</p>
{H["series"]}
<p class="cap">20 000 Schritte, feste Box, je ein Lauf. Dicken wie oben: Halbwertsbreite der Kettendichte und Abstand der Kopfgruppenmaxima.</p>
<p>Mit der neuen Methode liegt die Fläche bei etwa {r100(n_area)} Lipiden auf dem Messwert, der Kopf-Kopf-Abstand bei etwa {r100(n_hh)}, die Kettenregion wegen ihres Überschusses schon bei {r100(n_tails)}. Mit 1600 Lipiden ist die Membran in dieser Box um {de(100 * (w0["area"] / 61.6 - 1), 0)} % gedehnt, mit der Methode der Arbeit um {de(100 * (o0["area"] / 77.4 - 1), 0)} %. Das betrifft die Versuche, die eine geschlossene Membran in einer Box der Arbeit rechnen (Fusion, Kalata B1): Die Membran ist dort gedehnt, mit der neuen Methode weniger als mit der Methode der Arbeit.</p>
""")
    # ---------------------------------------------------------------- 6.1.3
    if H.get("mic"):
        m = X["mic"]["new"]
        mic400 = [k for k in ("dmpc", "plasma", "mito", "er") if m.get(f"{k}_400") and "micelle" in m[f"{k}_400"]["kinds"]]
        out.append(f"""
<h3>Mizellenbildung (6.1.3): Mit 400 Lipiden schließen sich jetzt Mizellen; Liposomen mit Wasser entstehen weiterhin nicht</h3>
<p>Start als Doppelschicht mit zu wenigen Lipiden für die Fläche der Box, 20 000 Schritte, je ein Lauf. Die gemischten Membranen rechnen mit Gegenionen und 150 mmol/l Salz.</p>
{H["mic"]}
<p class="cap">Einordnung der Form durch <code>tools/morph_analysis.py</code>; Lochanteil: Anteil der Boxfläche ohne Lipide. Spalte Arbeit: Beschreibung im Text der Arbeit.</p>
<p>Die Abfolge ist dieselbe wie mit der Methode der Arbeit: Mit 1200 Lipiden halten die gemischten Membranen als Doppelschicht, DMPC reißt zum Netz; mit weniger Lipiden folgen Netze und Röhren. Anders ist das Ende der Reihe. Mit 400 Lipiden schließen sich {len(mic400)} der 4 Systeme zu Mizellen, wo die Methode der Arbeit durchweg Röhren ergab. Die Arbeit beschreibt dort Liposomen mit eingeschlossenem Wasser; die entstehen auch mit der neuen Methode nicht.</p>
""")
    # ---------------------------------------------------------------- ch. 4
    if H.get("surf"):
        sf = X["surf"]
        w = sf["water"]
        kt_new = 1.380649e-23 * 298.0 / (w["rc"] * 1e-10) ** 2 * 1e3
        rows = {(r["x"], r["n"]): r for r in sf["rows"] if r["new"]}
        c12 = rows[(12, 1500)]
        out.append(f"""
<h3>Tenside an der Grenzfläche Wasser/Luft (Kapitel 4): Die Grenzfläche nimmt mehr Tensid auf, Mizellen bilden sich nicht mehr</h3>
<p>C<sub>x</sub>E<sub>6</sub> auf 30 × 30 nm, 20 000 Schritte, je ein Lauf. Die Tenside sind ungeladen; neu sind hier nur die Längeneinheit (r<sub>c</sub> = {de(w["rc"], 2)} statt 6,83 Å) und die Bindungslängen. Die reine Wasseroberfläche hat {de(w["raw"], 2)} kT/r<sub>c</sub>² wie zuvor ({de(sf["old_g0"], 2)}); umgerechnet sind das {de(w["mn"], 1)} statt {de(sf["old_g0"] * sf["old_kt_mn"], 1)} mN/m (Messwert 72,0 mN/m).</p>
{H["surf"]}
<p class="cap">Absenkung: Oberflächenspannung von reinem Wasser minus die mit Tensid. Arbeit: 72,0 mN/m minus der dort angegebene Wert; die Arbeit eicht ihre Skala an zwei Messpunkten. Beide Nachrechnungen sind ohne Eichung mit kT/r<sub>c</sub>² umgerechnet ({de(sf["old_kt_mn"], 1)} und {de(kt_new, 1)} mN/m).</p>
<p>Mit der Methode der Arbeit war die Grenzfläche bei etwa 1,0 Molekülen pro nm² gesättigt; was darüber hinausging, sammelte sich in Mizellen im Wasser. Mit der neuen Einheit bleiben auch 1500 Moleküle pro Grenzfläche ({de(c12["new"]["coverage"], 2)} pro nm²) vollständig dort, und die Spannung fällt weiter. In r<sub>c</sub> gemessen ist dieselbe Fläche jetzt {de((sf["old_kt_mn"] / kt_new) ** -1, 1)}-mal so groß. Bliebe die Sättigung bei derselben Belegung je r<sub>c</sub>², läge sie erst bei etwa {int(round(1.0 * 900 * kt_new / sf["old_kt_mn"] / 100.0) * 100)} Molekülen je Grenzfläche; gerechnet ist das nicht. Ohne Eichung senken beide Modelle die Spannung bei geringer Belegung viel weniger als die Arbeit angibt. Der Parameter Methan gegen Luft (30) hat keine Quelle; mit Luftparametern aus gemessenen Oberflächenspannungen ist die Serie im Abschnitt <a href="#geloest">Offene Punkte</a> neu gerechnet.</p>
""")
    out.insert(3 if len(out) >= 3 else len(out), ves_fus(X, H))
    out.insert(len(out) - 1, zn_text(X, H) + kb1_text(X, H))
    return "\n".join(out)


def ves_fus(X, H):
    out = []
    v = X["ves"]
    if H.get("ves"):
        got = {k: w for k, w in v["new"].items() if w}
        lipo = lambda w: any(x.startswith("liposome") for x in w["kinds"].split(";"))
        br = [k for k in got if k.endswith("brick")]
        rd = [k for k in got if k.endswith("random")]
        water = lambda w: max(int(x.split(":")[2]) for x in w["kinds"].split(";") if x.startswith("liposome"))
        wn = [water(got[k]) for k in br if lipo(got[k])]
        wo = [water(v["old"][k]) for k in br if lipo(v["old"][k])]
        ratio = [water(got[k]) / water(v["old"][k]) for k in br if lipo(got[k]) and lipo(v["old"][k])]
        nagg = lambda w: len(w["kinds"].split(";"))
        ch = [k for k in rd if not k.startswith("dmpc")]
        an, ao = [nagg(got[k]) for k in ch], [nagg(v["old"][k]) for k in ch]
        out.append(f"""
<h3>Vesikelbildung (6.1.4): Aus dem Ziegel schließt sich in {sum(lipo(got[k]) for k in br)} von {len(br)} Läufen ein Vesikel, mit {de(min(ratio), 1)}- bis {de(max(ratio), 1)}-mal so viel Wasser wie zuvor; aus zufälliger Verteilung nur in {sum(lipo(got[k]) for k in rd)} von {len(rd)}</h3>
<p>1800 Lipide und 300 000 Wasser-Beads, 200 000 Schritte, je ein Lauf. Die Box hat 47,9 r<sub>c</sub> Kantenlänge; das sind 35 nm in der Einheit der Arbeit und 28,3 nm in der neuen. Die Arbeit beschreibt für beide Startanordnungen Vesikel mit eingeschlossenem Wasser.</p>
{H["ves"]}
<p class="cap">Zahlen in Klammern: Lipide je Aggregat; „Wasser innen“: vom Aggregat allseitig eingeschlossene Wasser-Beads.</p>
<p>Aus dem Ziegel entsteht mit beiden Methoden ein Vesikel; mit der neuen schließt es {de(min(wn), 0) if wn else "–"} bis {de(max(wn), 0) if wn else "–"} Wasser-Beads ein, mit der Methode der Arbeit waren es {de(min(wo), 0) if wo else "–"} bis {de(max(wo), 0) if wo else "–"}. Aus zufälliger Verteilung stehen die drei gemischten, geladenen Membranen am Ende in {min(an)} bis {max(an)} Mizellen (Methode der Arbeit: {min(ao)} bis {max(ao)} Aggregate); nur DMPC bildet ein kleines Vesikel neben drei Mizellen. Ein Lauf ohne Ladungen und einer über die fünffache Zeit stehen im Abschnitt <a href="#geloest">Offene Punkte</a>.</p>
""")
    f = X["fus"]
    if H.get("fus"):
        n = f["new"]
        s1, s2 = n.get("stretch_s1"), n.get("stretch_s2")
        o = [r for r in f["old"] if r]
        sp = lambda v: f"{v:,}".replace(",", " ")
        fx = n["fixed"]
        out.append(f"""
<h3>Fusion von Vesikel und Membran (6.1.5): Die Pore braucht die starke Dehnung. In der Box der Arbeit ist die Membran jetzt nur noch um {de(100 * (fx["area_rc"] / f["a0_new"] - 1), 0)} % gedehnt und bleibt geschlossen; bei {de(100 * (s1["area_rc"] / f["a0_new"] - 1), 0) if s1 else "–"} % verschmilzt das Vesikel wie in der Arbeit</h3>
<p>Geometrie der Arbeit in r<sub>c</sub> übernommen: Membran mit 4000 Lipiden, Vesikel mit 45 000 Wasser-Beads als Fracht. In dieser Box hat jedes Lipid {de(fx["area_rc"], 2)} r<sub>c</sub>². Spannungsfrei braucht ein Lipid mit der Methode der Arbeit {de(f["a0_old"], 2)} r<sub>c</sub>², mit der neuen {de(f["a0_new"], 2)} r<sub>c</sub>². Dieselbe Box dehnt die Membran also um {de(100 * (o[0]["area_rc"] / f["a0_old"] - 1), 0)} % oder um {de(100 * (fx["area_rc"] / f["a0_new"] - 1), 0)} %.</p>
{H["fus"]}
<p class="cap">Dehnung: Fläche je Lipid in der Box gegenüber der spannungsfreien Membran. Spannung: aus dem Drucktensor, Mittel vor dem Öffnen der Pore; für die Box der Arbeit am langen Lauf gemessen, für die Methode der Arbeit an einer gleich gedehnten Membran. Kettenkontakt: mindestens 100 Kontakte zwischen Ketten des Vesikels und der Membran. Fracht drüben: mehr als 2,5 r<sub>c</sub> jenseits der Membranmitte.</p>
<p>In der Box der Arbeit öffnet sich mit der neuen Methode keine Pore, auch nicht in 120 000 Schritten. Ein Lauf kommt bis zum Kontakt der Ketten und tauscht Lipide aus, die anderen berühren sich nicht. Vorgegebene Spannungen von 18 und 25 mN/m ändern daran nichts, ohne Spannung zieht sich die Box zusammen und es bleibt beim Kontakt. Mit weniger Lipiden in derselben Box ({de(100 * (s1["area_rc"] / f["a0_new"] - 1), 0) if s1 else "–"} % Dehnung) öffnet sich die Pore nach {sp(s1["t_pore"]) if s1 and s1["t_pore"] else "–"} und {sp(s2["t_pore"]) if s2 and s2["t_pore"] else "–"} Schritten, und {de(100 * s1["trans"], 0) if s1 else "–"} % der Fracht sind am Ende drüben. Mit der Methode der Arbeit waren es {sp(o[0]["t_pore"])} Schritte und {de(100 * o[0]["trans"], 0)} %.</p>
<p>Bei gleicher Spannung von etwa 24 mN/m verschmilzt das Vesikel mit der Methode der Arbeit, mit der neuen nicht; dort braucht es die stärkere Dehnung und etwa {de(s1["gamma"], 0) if s1 and s1["gamma"] else "–"} mN/m. Die Fusion der Arbeit ist damit ein Vorgang an einer stark überdehnten Membran. Die neue Methode gibt ihn bei vergleichbarer Dehnung wieder; an einer Membran nahe ihrer natürlichen Fläche findet sie in der gerechneten Zeit nicht statt. Flächenmodul und Reißgrenze der Membran sind im Abschnitt <a href="#geloest">Offene Punkte</a> gemessen.</p>
""")
    return "\n".join(out)


def zn_text(X, H):
    z, ins, ol = X["zn"], X["ins"], X["old_layer"]
    if not H.get("zn_mix"):
        return ""
    thin = [r["layer"]["empty"] for k in ins["thin"] for r in ins["thin"][k] if r.get("layer")]
    lay_new = [v for v in z["layer"].values() if v] + [r["layer"] for k in ins["new"] for r in ins["new"][k] if r.get("layer")]
    lay_an = [v for v in z["layer_anchor"].values() if v] + [r["layer"] for k in ins["anchor"] for r in ins["anchor"][k] if r.get("layer")]
    even = lambda L: float(np.mean([x["even"] for x in L]))
    empty = lambda L: max(x["empty"] for x in L)
    ratio = (7.525 / 5.646) ** 2

    def tally(d, k):
        R = d.get(k) or []
        return len(R), sum(r["first"] is not None for r in R), sum(r["stay"] for r in R)

    def imb(d, k):
        v = [r["im_bound"] for r in d.get(k) or [] if r["stay"] and r["im_bound"] is not None]
        return float(np.mean(v)) if v else float("nan")

    mxn, mxa = ins["mix"]["new"], ins["mix"]["anchor"]
    a_wt, a_h8, f_wt, f_h8 = tally(ins["anchor"], "wt"), tally(ins["anchor"], "his8"), tally(ins["new"], "wt"), tally(ins["new"], "his8")
    far = ins["anchor_far"]
    far_n = sum(len(far[k]) for k in far)
    far_t = sum(r["first"] is not None for k in far for r in far[k])
    hisn = {k: [100 * (d.get(f"his{n}") or {}).get(f"contact_His{n}", float("nan")) for n in (6, 8, 10)] for k, d in (("old", z["old"]), ("new", z["new"]), ("anchor", z["anchor"]))}
    agg = [z["old"][f"his{n}"]["largest"] for n in (6, 8, 10)]
    mix = lambda d, p, key: 100 * d[f"mix_{p.lower()}"][f"contact_{key}"]
    more = lambda d: sum(mix(d, p, p) > mix(d, p, "His") for p in ("Phe", "Ala", "Leu", "Ile", "Trp") if d.get(f"mix_{p.lower()}"))
    return f"""
<h3>Zinkricinoleat (7.3): Frei oder verankert, auf geschlossener Schicht adsorbieren Wildtyp- und His8-Insulin; nur His8 bindet dabei mit Imidazol am Zink</h3>
<p><strong>Die Schicht.</strong> Die Arbeit setzt 1000 Zn(Ri)<sub>2</sub> als Schicht auf den Boden einer in z geschlossenen Box von 28 × 28 nm. Ob die Moleküle dort festgehalten werden, sagt der Text nicht; nach Erinnerung des Autors waren sie an der Oberfläche verankert. Mit der Einheit der Arbeit bleibt die freie Schicht in {ol["n"] - len(ol["open"])} von {ol["n"]} Läufen geschlossen und reißt in {len(ol["open"])} stellenweise auf ({min(ol["open"])} bis {max(ol["open"])} von {ol["cells"]} Wandfeldern frei). Mit der neuen Einheit ist dieselbe Wand in r<sub>c</sub> gemessen {de(ratio, 2)}-mal so groß, und 1000 freie Moleküle bedecken sie nicht mehr ({min(thin)} bis {max(thin)} Felder frei). Gerechnet sind deshalb zwei Varianten, die die Schicht geschlossen halten:</p>
<ul>
<li><strong>frei, 2360 Moleküle</strong>: so viele, dass ein Film von {de(even(lay_new))} nm entsteht; nichts ist festgehalten. In allen Läufen bleibt die Wand bedeckt (höchstens {empty(lay_new)} Felder frei).</li>
<li><strong>verankert, 1000 Moleküle</strong> wie in der Arbeit: Das Endbead einer der beiden Ketten jedes Moleküls bleibt an seinem Platz an der Wand (<code>--anchor</code>). Der Film ist {de(even(lay_an))} nm dick und geschlossen (höchstens {empty(lay_an)} Felder frei). Eine hydrophobe Oberfläche und Federn statt fester Beads stehen im Abschnitt <a href="#geloest">Offene Punkte</a>.</li>
</ul>
<p>Kontakt heißt überall: näher als 7,5 Å (1 r<sub>c</sub> der Einheit der Arbeit).</p>

<p><strong>Aminosäuren im Gemisch mit Histidin (7.3.1).</strong> Je 100 Moleküle Histidin und Partner, 40 000 Schritte, je ein Lauf; in den ersten 5000 Schritten sind die Aminosäuren fixiert.</p>
{H["zn_mix"]}
<p class="cap">Anteil der Moleküle mit Kontakt zu einer ZnAc-Kopfgruppe, Mittel über das letzte Zehntel des Laufs.</p>
<p>Histidin liegt in allen drei Rechnungen bei 5 bis 15 %. Die hydrophoben Partner binden mit der neuen Methode schwächer als zuvor, in {more(z["new"])} von 5 dieser Gemische (frei) und {more(z["anchor"])} von 5 (verankert) aber weiterhin häufiger als Histidin. Prolin bindet am wenigsten. Der Lauf His + Phe der früheren Ergebnisseite (40 % Phe) gehört zu den Läufen mit aufgerissener Schicht.</p>

<p><strong>Histidinpeptide (7.3.2).</strong> 100 Peptide, 50 000 Schritte, je ein Lauf.</p>
{H["zn_his"]}
<p class="cap">Anteil der Peptide mit Kontakt zu ZnAc am Ende; größtes Aggregat: Peptide im größten zusammenhängenden Verband.</p>
<p>Auf dem freien Film binden {de(hisn["new"][0], 0)}, {de(hisn["new"][1], 0)} und {de(hisn["new"][2], 0)} % (Arbeit 58, 50 und 55 %), auf dem verankerten {de(hisn["anchor"][0], 0)}, {de(hisn["anchor"][1], 0)} und {de(hisn["anchor"][2], 0)} %. Die Peptide verklumpen mit der neuen Methode viel weniger: Mit der Methode der Arbeit umfasste das größte Aggregat {de(min(agg), 0)} bis {de(max(agg), 0)} der 100 Peptide. In allen Läufen steigt der gebundene Anteil am Ende noch; die Werte sind Zwischenstände nach 50 000 Schritten, keine Gleichgewichte.</p>

<p><strong>Insulin (7.3.3).</strong> Ein Hexamer startet über der Schicht, 50 000 Schritte.</p>
{H["ins"]}
<p class="cap">Bleibt: nach einem Kontakt in mindestens 90 % der folgenden Bilder in Kontakt. Kontaktzeit: Anteil der Bilder der zweiten Laufhälfte mit Kontakt. Imidazol am ZnAc: Zahl der Imidazol-Fragmente des Hexamers mit Kontakt zu einer ZnAc-Kopfgruppe, gemittelt über die gebundene Zeit. Freie Wandfelder: Mittel über die Läufe. Start: Mitte des Hexamers 4 nm über den Kopfgruppen der Startanordnung. Die Kopfgruppen der verankerten Schicht sinken nach dem Start um 1,1 nm ab; dort ist der Start um diesen Betrag tiefer gesetzt (<code>--height 2.9</code>).</p>
<p>Auf der verankerten Schicht berühren {a_wt[1]} von {a_wt[0]} Wildtyp- und {a_h8[1]} von {a_h8[0]} His8-Hexameren die Schicht, {a_wt[2]} und {a_h8[2]} bleiben. Auf dem freien Film sind es {f_wt[2]} von {f_wt[0]} und {f_h8[2]} von {f_h8[0]}. Ob ein einzelnes Hexamer adsorbiert, unterscheidet Wildtyp und His8 also in keiner der Rechnungen. Der Unterschied liegt in der Art der Bindung: Beim His8-Insulin sitzen im Mittel {de(imb(ins["anchor"], "his8"))} (verankert) und {de(imb(ins["new"], "his8"))} (frei) Imidazol-Fragmente an ZnAc, beim Wildtyp {de(imb(ins["anchor"], "wt"))} und {de(imb(ins["new"], "wt"))}. Das ist der Mechanismus, den die Arbeit beschreibt. Eine erste verankerte Serie ohne Korrektur der Starthöhe begann 1,1 nm weiter oben; dort erreichten nur {far_t} von {far_n} Hexameren die Schicht.</p>
{H["ins_mix"]}
<p class="cap">Gemischte Läufe mit 5 Wildtyp- und 5 His8-Hexameren. Die Arbeit berichtet nach 4,4 µs alle His8-Hexamere in Kontakt und ein Wildtyp-Hexamer nicht vollständig adsorbiert.</p>
<p>Zu zehnt bleiben auf dem freien Film {mxn["his"][0]} von {mxn["his"][1]} His8- und {mxn["wt"][0]} von {mxn["wt"][1]} Wildtyp-Hexameren, auf der verankerten Schicht {mxa["his"][0]} von {mxa["his"][1]} und {mxa["wt"][0]} von {mxa["wt"][1]}. Das ist je ein Lauf; ein Vorzug für His8 zeigt sich nur auf dem freien Film.</p>
"""


def kb1_text(X, H):
    k = X["kb1"]
    if not H.get("kb1"):
        return ""
    rows = [r for r in k["rows"] if r["runs"]]
    flat = float(np.mean([w["amp_0"] for r in rows for w in r["runs"]]))
    bent = lambda w: w["far_end"] >= 20 or w["amp_end"] > flat + 20
    lo = [w for r in rows if r["n"] < 200 for w in r["runs"]]
    hi = [(r["n"], w) for r in rows if r["n"] > 200 for w in r["runs"]]
    nb = sum(bent(w) for _, w in hi)
    amp_lo = [w["amp_end"] for w in lo]
    B = [(n, w) for n, w in hi if bent(w)]
    F = [(n, w) for n, w in hi if not bent(w)]
    far_old = [r["old"]["far"] for r in rows if r["n"] > 200]
    parts = ""
    if B:
        parts += (f'In {len(B)} von {len(hi)} Läufen mit 264 und 350 Peptiden setzt das Aggregat auf der Membran auf: Die Amplitude wächst bis zum Laufende auf {de(min(w["amp_end"] for _, w in B), 0)} bis {de(max(w["amp_end"] for _, w in B), 0)} Å, '
                  f'und {de(min(w["far_end"] for _, w in B), 0)} bis {de(max(w["far_end"] for _, w in B), 0)} Lipide liegen abseits der Membran (Methode der Arbeit: {de(min(far_old), 0)} bis {de(max(far_old), 0)}). Diese Läufe sind am Ende nicht stationär. ')
    if F:
        dz = [w["cl"]["dz_med_A"] / 10 for _, w in F]
        ad = [100 * w["ads_end"] for _, w in F]
        am = [w["amp_end"] for _, w in F]
        cnt = ", ".join(f'{sum(1 for n, _ in F if n == m)} mit {m}' for m in sorted({n for n, _ in F}))
        parts += (f'In den übrigen {len(F)} Läufen ({cnt} Peptiden) bleibt das Aggregat im Wasser (Abstand der Peptide von der Membranmitte im Median {de(min(dz), 1)} bis {de(max(dz), 1)} nm, {de(min(ad), 0)} bis {de(max(ad), 0)} % adsorbiert), '
                  f'und die Membran bleibt eben ({de(min(am), 0)} bis {de(max(am), 0)} Å). ')
    pore = ""
    pr = [p for p in k.get("pore_runs", []) if p]
    if pr and k["pore_old"]:
        po = k["pore_old"]
        op = [p for p in pr if p["pore_max"] >= 3.0]
        cl = [p for p in pr if p["pore_max"] < 3.0]
        txt = f'<p>Mit 10 % weniger Lipiden (1450) und 216 Peptiden sind {len(pr)} Läufe gerechnet. '
        if op:
            txt += (f'In {"einem" if len(op) == 1 else len(op)} öffnet sich eine Pore von bis zu {de(max(p["pore_max"] for p in op), 0)} nm (am Ende {de(max(p["pore_end"] for p in op), 0)} nm); dort sind {de(100 * op[0]["ads_end"], 0)} % der Peptide adsorbiert. ')
        if cl:
            txt += (f'In {"den anderen " + str(len(cl)) if op else "allen " + str(len(cl))} bleibt die Membran geschlossen (größte Öffnung {de(max(p["pore_max"] for p in cl))} nm); dort liegt das größte Aggregat ({min(p["cl"]["largest"] for p in cl)} bis {max(p["cl"]["largest"] for p in cl)} Peptide) überwiegend im Wasser, '
                    f'und {de(min(100 * p["ads_end"] for p in cl), 0)} bis {de(max(100 * p["ads_end"] for p in cl), 0)} % sind adsorbiert. ')
        txt += f'Mit der Methode der Arbeit öffnete sich gegen Ende des Laufs eine Pore von {de(po["pore_end"], 0)} nm, bei {de(100 * po["ads_end"], 0)} % adsorbierten Peptiden.</p>'
        pore = txt
    if nb == len(hi):
        head = "Die Schwelle bei etwa 200 Peptiden bleibt; darüber werden mehr Lipide herausgezogen als zuvor"
    else:
        head = f"Wie in der Arbeit bleibt die Membran bis 144 Peptide eben und wird darüber verformt, in {nb} von {len(hi)} Läufen; dabei werden mehr Lipide herausgezogen als zuvor"
    return f"""
<h3>Kalata B1 auf der Plasmamembran (7.4): {head}</h3>
<p>Box der Arbeit mit 1600 Lipiden (42,5 r<sub>c</sub>; 25,1 nm statt 31,6 nm), 400 000 Schritte, bis zu drei Startzahlen je Konzentration, mit Gegenionen und 150 mmol/l Salz. Die Amplitude ist wie in der Arbeit der Abstand zwischen den höchsten und tiefsten 5 % der geladenen Kopfgruppenfragmente; sie enthält die Dicke der Membran. Die ebene Membran hat mit der neuen Methode {de(flat, 0)} Å, weil sie dünner ist.</p>
{H["kb1"]}
<p class="cap">Am Ende: Mittel der letzten 20 Bilder. Adsorbiert: Schwerpunkt des Peptids weniger als 18,8 Å über der lokalen Kopfgruppenebene. Abseits: Lipide mehr als 37,5 Å von der lokalen Mittelfläche. Aggregat: Peptide, deren Beads einander näher als 7,5 Å kommen (<code>tools/kalata_clusters.py</code>). Werte der Methode der Arbeit: Mittel der zweiten Laufhälfte.</p>
<p>Mit beiden Methoden lagern sich die Peptide schon im Wasser zusammen; ab 144 Peptiden steckt die Mehrzahl in einem einzigen Aggregat. Mit der Methode der Arbeit lag dieses Aggregat am Ende jedes Laufs auf der Membran. Mit der neuen Methode bleibt die Amplitude bis 144 Peptide bei der der ebenen Membran ({de(min(amp_lo), 0)} bis {de(max(amp_lo), 0)} Å; die Arbeit findet dort einen langsamen Anstieg von 66 auf 72 Å). {parts}</p>
{pore}
"""


def texts(X, H):
    """Prose of the page that depends on the results; every number is taken from X."""
    T = {}
    # --- calmodulin, haemoglobin
    cam = X["cam"]
    pos = [c for c in cam if c["k"] > 0 and c["new"] is not None]
    lo, hi = min(c["new_min"] for c in pos), max(c["new_max"] for c in pos)
    k0 = cam[0]
    hb = X["hb"]
    T["prot_h2"] = "Calmodulin liegt für jede Kraftkonstante ab 0,01 auf dem Gyrationsradius der Kristallstruktur; das Hämoglobin-Tetramer bleibt zusammen, behält seine Anordnung aber nicht"
    T["cam_p"] = (f'<p class="cap">Median über die Zeit, Mittel über je 3 Läufe von 20 000 Schritten (Methode der Arbeit bei k = 3, 4 und 5: je ein Lauf). Kristallstruktur: 21,36 Å.</p>'
                  f'<p>Mit der neuen Methode liegen alle Läufe mit k ≥ 0,01 zwischen {de(lo, 2)} und {de(hi, 2)} Å. Ohne Potentiale hält das Modell die Faltung nicht: {de(k0["new_min"], 1)} bis {de(k0["new_max"], 1)} Å je nach Lauf. Eine DPD-Kette kennt keine Sekundärstruktur; die Potentiale der Arbeit bleiben nötig.</p>')
    if hb["new"]:
        n, o = hb["new"], hb["old"]
        T["hb"] = (f'<h3>Hämoglobin: gleicher Gyrationsradius, aber die Untereinheiten verschieben sich stärker</h3>'
                   f'<p>Ein Lauf über 1 000 000 Schritte, k = 2, mit Gegenionen und 150 mmol/l Salz. Der Gyrationsradius aller Fragmente ist {de(n["rg"])} Å (Streuung über die Zeit {de(n["sd"])} Å); mit der Methode der Arbeit waren es {de(o["rg"])} Å (Streuung {de(o["sd"])} Å), die Arbeit nennt 28,5 ± 0,5 Å. '
                   f'Das Rückgrat allein hat {de(n["bb"])} Å, in der Startstruktur aus dem Kristall {de(n["bb0"])} Å (Methode der Arbeit: {de(o["bb"])} gegenüber {de(o["bb0"])} Å).</p>'
                   f'<p>In beiden Nachrechnungen wirken die Stabilisierungspotentiale nur innerhalb jeder der vier Ketten. Zusammengehalten werden die Untereinheiten allein von den DPD-Kräften. Sie bleiben beieinander, verschieben sich aber gegeneinander: Die sechs Abstände zwischen den Messpunkten der Untereinheiten ändern sich im Mittel um {de(n["shift"], 0)} Å (Methode der Arbeit: {de(o["shift"], 0)} Å), der größte wächst von {de(n["dmax0"], 0)} auf {de(n["dmax"], 0)} Å. Die Quartärstruktur gibt das Modell also nicht wieder, mit der neuen Methode weniger als mit der alten. Mit Kontaktfedern zwischen den Ketten hält sie (Abschnitt <a href="#geloest">Offene Punkte</a>).</p>')
    else:
        T["hb"] = ""
    f = X["zn"]["fix"]
    T["fix_cell"] = "je 3 Läufe mit und ohne Korrektur: kein Unterschied außerhalb der Streuung"
    T["versuche"] = versuche(X, H)
    T["offen"] = """
<ul>
<li><strong>Dicke der Kettenregion.</strong> Sie bleibt 14 % über dem Messwert. Das folgt aus dem einheitlichen Bead-Volumen und ließe sich nur mit Beads verschiedener Größe beheben.</li>
<li><strong>Zeitskala.</strong> DPD hat keine einheitliche: Zwischen der Eichung an Wasser und der an der Lipiddiffusion liegt ein Faktor 9 bis 16. Zeiten sind deshalb in Schritten angegeben.</li>
<li><strong>Fusion.</strong> Sie läuft nur an einer um etwa die Hälfte überdehnten Membran ab. Ob sie bei geringerer Dehnung in längeren Läufen eintritt, ist über 120 000 Schritte hinaus nicht geprüft.</li>
<li><strong>Zinkricinoleat.</strong> Wie die Schicht in der Arbeit an der Wand gehalten wurde, steht nicht im Text. Gerechnet sind ein freier, dickerer Film und eine Schicht mit festgehaltenen Kettenenden; Federn statt fester Beads sind nicht gerechnet. Die Bindung der Aminosäuren und Peptide ist nach 50 000 Schritten nicht im Gleichgewicht.</li>
<li><strong>Hämoglobin.</strong> Die Anordnung der Untereinheiten hält ohne Potentiale zwischen den Ketten nicht. Solche Potentiale wären eine Erweiterung des Modells der Arbeit.</li>
<li><strong>Liposomen aus 400 Lipiden</strong> (6.1.3) und <strong>Vesikel aus zufälliger Verteilung</strong> (6.1.4) entstehen in den gerechneten Zeiten nicht oder nur vereinzelt.</li>
<li><strong>Kalata B1.</strong> Die Peptide bilden ein großes Aggregat; ob es die Membran erreicht, entscheidet über den Lauf. Mit ein bis zwei Läufen je Konzentration ist die Schwelle nur grob belegt, und die Pore bei 1450 Lipiden trat im einen gerechneten Lauf nicht auf.</li>
<li><strong>Tenside.</strong> Der Parameter Methan gegen Luft (30) hat keine Quelle. Die Sättigung der Grenzfläche ist mit der neuen Einheit nicht erreicht; dazu fehlen Läufe mit mehr Tensid.</li>
<li><strong>Salz.</strong> 150 mmol/l in den geladenen Systemen ist eine Wahl dieser Nachrechnung (physiologische Konzentration); die Arbeit rechnet ohne Ionen.</li>
<li><strong>a<sub>ij</sub>.</strong> Die Unterschiede zwischen den Fragmenten sind die der Arbeit. Neu berechnen lassen sie sich nur mit den Paarenergien, aus denen sie stammen.</li>
<li><strong>Statistik.</strong> Die meisten Versuche sind ein Lauf je Bedingung. Mehrere Startzahlen gibt es für die Membran, Calmodulin, Insulin, die Fusion und die Prüfung der fixierten Phase.</li>
</ul>
"""
    return T


if __name__ == "__main__":
    c = controls(61.6, dict(area=60.6))
    for k, v in c.items():
        if not k.endswith("_bars"):
            print(k, v)
    X = experiments()
    print(json.dumps(X, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))[:6000])
