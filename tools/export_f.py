"""Result page of the final pass (2026-12-10/11): every experiment with the one particle set AA_C08.

usage: python tools/export_f.py        -> viz_f/index.html (+ viz_f/data/x*/*.json from tools/x_snaps.py, X_PASS=f)

Reads <run>/x.json (tools/x_analysis.py), summary.json and the logs of runs/f0 ... runs/f6; runs that
are missing are left out. Sections 2, 3 and 5 are those of tools/export_x.py read from the new runs;
the sentences that judge the results are in tools/f_text.py (written after the numbers were seen).
Also writes thesis2/results.json: every number of the tables, for the figures and the thesis.
"""
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(__file__))
import cosmo_aij as CA  # noqa: E402
import export_x as E  # noqa: E402
import f_text as T  # noqa: E402
import x_page as P  # noqa: E402
from result_json import json_values  # noqa: E402

OUT = "viz_f"
E.T, E.OUT = T, OUT
_X = E.X
E.X = lambda run: _X(run.replace("runs/x", "runs/f"))
X, has, n, thin, KIND, C, ORDER = E.X, E.has, E.n, E.thin, E.KIND, E.C, E.ORDER
HIDE_CH, HIDE_HD, HIDE_ION = E.HIDE_CH, E.HIDE_HD, E.HIDE_ION
RES = {}
PROFILES, TEMPLATE, VB = "data/cosmo_pyscf", "data/AA_V01_GlyZ.txt", 68.8


def S(run):
    p = os.path.join(run, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cols(path):
    r = list(csv.reader(open(path)))
    return {h: [float(x[i]) for x in r[1:]] for i, h in enumerate(r[0])}


def section(k, body, stage=None, js=""):
    return dict(id="x%d" % k, sec=T.SEC[k], h2=T.H2[k], body="<p>%s</p>" % T.P[k] + body, stage=stage, js=js)


# ------------------------------------------------------------------------------------------ 0
def anchors():
    """Rows of the anchor table and the points of the model-against-measurement chart."""
    CA.ANCHOR, CA.PROFILE_DIR = True, PROFILES
    mols = CA.load(PROFILES, {**CA.FRAGMENTS, **CA.EXTRA})
    nseg, _ = CA.segments_per_bead(mols, VB)
    w = mols["H2O"]
    groups = {}
    for f, e in CA.MEASURED_WATER.items():
        if f in mols:
            groups.setdefault(e[0], []).append(f)
    out, pts = [], dict(anchor=[], check=[])
    for prof, frags in groups.items():
        e = CA.MEASURED_WATER[frags[0]]
        m = CA.anchor_molecule(prof, mols)
        row = dict(fragments=frags, molecule=e[1], source=e[3], t_points=[p[0] for p in e[2]], segments=m.area / CA.AEFF)
        for t in (298.15, 310.15):
            md = CA.Model(t)
            wa = CA.water_anchor(md, frags[0], mols, nseg)
            f0 = "Et" if "Et" in frags else frags[0]
            chi = md.chi_bead(mols[f0], w, nseg)
            row["%.0f" % t] = dict(model=wa[1], meas=wa[2], dchi=wa[0], a0=CA.a_from_chi(chi, t), a1=CA.a_from_chi(chi + wa[0], t), frag=f0)
        out.append(row)
        pts["anchor"].append([row["298"]["meas"], row["298"]["model"], e[1]])
    md = CA.Model(298.15)
    checks = []
    for prof, e in CA.CHECK_WATER.items():
        m = CA.anchor_molecule(prof, mols)
        model, meas = md.ln_gamma_inf(m, w)[0], CA.ln_gamma_measured(e[1], 298.15)
        checks.append(dict(molecule=e[0], model=model, meas=meas, per_seg=(meas - model) / (m.area / CA.AEFF), source=e[2]))
        pts["check"].append([meas, model, e[0]])
    CA.ANCHOR = False
    return out, checks, pts, nseg


GERMAN = {"n-hexane": "n-Hexan", "1-hexene": "1-Hexen", "benzene": "Benzol", "methanol": "Methanol", "ethanol": "Ethanol", "1-propanol": "1-Propanol",
          "methyl acetate": "Methylacetat", "N-methylacetamide": "N-Methylacetamid", "1,2-dimethoxyethane": "1,2-Dimethoxyethan", "toluene": "Toluol",
          "1,4-dioxane": "1,4-Dioxan", "dimethyl ether": "Dimethylether"}
FRAG = {"Me": "Methan", "Et": "Ethan", "Pr": "Propan", "Bu": "Butan", "Hexane": "Hexan", "CisButene": "cis-2-Buten", "Ph": "Benzol", "MeOH": "Methanol", "EtOH": "Ethanol",
        "PrOH": "1-Propanol", "MeAc": "Methylacetat", "MeAcNH": "N-Methylacetamid", "EO": "Ethylenoxid-Einheit"}


def sec0():
    rows_a, checks, pts, nseg = anchors()
    rows = []
    for r in rows_a:
        a, b = r["298"], r["310"]
        rows.append([", ".join(FRAG.get(f, f) for f in r["fragments"] if f != "Hexane"), GERMAN[r["molecule"]], n(a["model"], 2), n(a["meas"], 2), ("%+.2f" % a["dchi"]).replace(".", ",").replace("-", "−"),
                     "%s → %s" % (n(a["a0"], 2), n(a["a1"], 2)), "%s → %s" % (n(b["a0"], 2), n(b["a1"], 2)), T.SRC.get(r["molecule"], r["source"])])
    body = '<div class="two">' + P.fig("x0-g", "ln γ∞ in Wasser bei 25 °C: Modell gegen Messung") + "<div>" + T.NOTE.get(0, "") + "</div></div>"
    body += P.key([(C["blue"], "Molekül, an dem ein Wasser-Paar verankert ist"), (C["orange"], "Prüfmolekül, nicht verankert"), (C["grey"], "Modell = Messung")])
    body += P.table(["Beads", "gemessenes Molekül", "ln γ∞ Modell", "gemessen", "Δχ je Bead", "a gegen Wasser bei 25 °C", "bei 37 °C", "Quelle der Messung"], rows, num_cols=(2, 3, 4, 5, 6))
    body += '<p class="cap">%s</p>' % T.CAP[0]
    crow = [[GERMAN[c["molecule"]], n(c["model"], 2), n(c["meas"], 2), ("%+.3f" % c["per_seg"]).replace(".", ",").replace("-", "−"), T.SRC.get(c["molecule"], c["source"])] for c in checks]
    body += "<h3>Prüfmoleküle: trägt die Regel auf Verwandte?</h3>" + P.table(["Molekül", "ln γ∞ Modell", "gemessen", "Fehler je Segment", "Quelle der Messung"], crow, num_cols=(1, 2, 3))
    body += '<p class="cap">%s</p>' % T.CAP0B
    # base membranes without tension
    mrows = []
    for run, lab, key in (("runs/f0/dmpc", "DMPC", "DMPC"), ("runs/f0/dmpc_dmpg", "DMPC/DMPG 3:1, 150 mM NaCl", "PCPG"), ("runs/f0/dmpe", "DMPE", "DMPE"),
                          ("runs/f6/dmps_NaW", "DMPS mit Na⁺", "DMPS"), ("runs/f6/dmps_CaW", "DMPS mit Ca²⁺", "DMPSCa"), ("runs/f6/dmps_Ca50", "DMPS mit Ca²⁺ und 50 mM CaCl₂", "DMPSCa50")):
        d = S(run)
        if not d:
            continue
        # Older summaries reported a spurious peak distance for the empty choline profile.
        hh = d.get("head_head_A") if key in ("DMPC", "PCPG") else None
        mrows.append([lab, n(d["area_per_lipid_leaflet_A2"], 1), n(d["hydrophobic_thickness_A"], 1), n(hh, 1) if hh is not None else "–", d["flipflop_other_leaflet"], T.MEASURED.get(key, "–")])
        RES["base_" + key] = dict(area_A2=d["area_per_lipid_leaflet_A2"], hydrophobic_A=d["hydrophobic_thickness_A"], head_head_A=hh, flip=d["flipflop_other_leaflet"])
    body += "<h3>Spannungsfreie Membranen mit AA_C08</h3>" + P.table(["Membran", "Fläche je Lipid in Å²", "Dicke der Kettenschicht in Å", "Kopf-Kopf-Abstand in Å", "Lipide mit Seitenwechsel", "Messung"], mrows, num_cols=(1, 2, 3, 4))
    body += '<p class="cap">%s</p>' % T.CAP0C
    lo = min(p[0] for k in pts for p in pts[k]) - 0.5
    hi = max(max(p[0], p[1]) for k in pts for p in pts[k]) + 0.5
    ser = [dict(pts=[[lo, lo], [hi, hi]], c=C["grey"], line=True), dict(pts=[p[:2] for p in pts["anchor"]], c=C["blue"], dots=True, line=False),
           dict(pts=[p[:2] for p in pts["check"]], c=C["orange"], dots=True, line=False)]
    js = P.chart_js("x0-g", ser, "ln γ∞ gemessen", "ln γ∞ Modell", x=[lo, hi], y=[lo, hi])
    RES["anchors"], RES["checks"], RES["nseg"] = rows_a, checks, nseg
    items = [dict(key=k, label=lab, file=f"x0/{k}", note=note) for k, lab, note in T.X0_ITEMS if has(f"x0/{k}")]
    st = P.stage("v0", "Spannungsfreie Membranen", items, [(1, "Kette, Glycerin-Ester"), (8, "Glycerin der Kopfgruppe (nur DMPG)"), (9, "Phosphat"), (10, "Cholin, Ammonium"), 16, 17], T.STAGE[0], hide=(HIDE_CH, HIDE_HD, HIDE_ION), below="Von oben") if items else None
    return section(0, body, st, js)


# ------------------------------------------------------------------------------------------ 1
def sec1():
    fr = ("000", "025", "050", "075", "100")
    rows, ser, items, srow = [], [], [], []
    RES["x1_random"], RES["x1_sheet"] = {}, {}
    for f in fr:
        d = X(f"runs/f1/ol_random_f{f}")
        if not d:
            continue
        form = KIND.get(d["largest_kind"], d["largest_kind"]) + (" mit Hohlraum" if d["cavity"] else "")
        ser.append([int(f), d["mean_size"]])
        rows.append([f"{int(f)} %", d["n_agg"], d["largest"], form, n(d["mean_size"], 0), n(100 * d["HAc_buried"], 0) + " %" if "HAc_buried" in d else "–",
                     n(d.get("HAcN_water"), 2), n(100 * d["na_bound"], 0) + " %" if "na_bound" in d else "–"])
        RES["x1_random"][f] = {k: d.get(k) for k in ("n_agg", "largest", "largest_kind", "mean_size", "HAc_buried", "HAcN_water", "na_bound", "free_fraction")}
        if has(f"x1/random_{f}"):
            items.append(dict(key=f"random_{f}", label=f"{int(f)} % · verteilt gestartet", file=f"x1/random_{f}", note=f"{d['n_agg']} Aggregate, das größte mit {d['largest']} Molekülen ({form})"))
    sser = []
    for f in fr:
        run = f"runs/f1/ol_sheet_f{f}"
        d, s = X(run), S(run)
        if not d or not s:
            continue
        mem, obs = cols(run + "/membrane.csv"), cols(run + "/observables.csv")
        whole = d["n_agg"] == 1 and d["largest_kind"] in ("sheet", "holes") and obs["lx"][-1] > 0.7 * obs["lx"][0]
        hole = sum(mem["hole_fraction"][-10:]) / 10
        state = ("geschlossene Doppelschicht" if hole < 0.01 else "Doppelschicht mit Löchern") if whole else ("%d Aggregate, das größte: %s" % (d["n_agg"], KIND.get(d["largest_kind"], d["largest_kind"])))
        if f == "025" and whole and hole < 0.01:
            state = "geschlossener Ölfilm mit geladenen Oberflächen"
        if not whole and d["n_agg"] == 1 and obs["lx"][-1] <= 0.7 * obs["lx"][0]:
            state = "zusammengezogen zu einer dicken Ölschicht"
        srow.append([f"{int(f)} %", state, n(s["area_per_lipid_leaflet_A2"], 1) if whole else "–", n(s["hydrophobic_thickness_A"], 1) if whole else "–", n(hole, 3) if whole else "–",
                     s["flipflop_other_leaflet"] if whole else "–", n(100 * d["HAc_buried"], 0) + " %" if "HAc_buried" in d else "–", n(100 * d["na_bound"], 0) + " %" if "na_bound" in d else "–"])
        RES["x1_sheet"][f] = dict(whole=whole, state=state, area_A2=s["area_per_lipid_leaflet_A2"], thick_A=s["hydrophobic_thickness_A"], hole=hole, flip=s["flipflop_other_leaflet"],
                                  n_agg=d["n_agg"], largest=d["largest"], kind=d["largest_kind"], HAc_buried=d.get("HAc_buried"), na_bound=d.get("na_bound"), lx0=obs["lx"][0], lx1=obs["lx"][-1])
        sser.append(dict(pts=thin(list(zip(obs["time_us"], [x * s["rc_angstrom"] / 10 for x in obs["lx"]])), 150), c=ORDER[len(sser)], name=f"{int(f)} %"))
        if has(f"x1/sheet_{f}"):
            items.append(dict(key=f"sheet_{f}", label=f"{int(f)} % · als Doppelschicht gestartet", file=f"x1/sheet_{f}", note=state))
    body = '<div class="two">' + P.fig("x1-l", "Kantenlänge der spannungsfreien Schicht") + "<div>" + T.NOTE.get(1, "") + "</div></div>"
    body += "<h3>Start als periodische Doppelschicht, 3600 Moleküle</h3>" + P.table(["geladen", "Zustand nach 10 µs", "Fläche je Molekül in Å²", "Dicke der Kettenschicht in Å", "Lochanteil", "Moleküle mit Seitenwechsel", "–COOH ohne Wasser", "Na⁺ am Kopf"], srow, num_cols=(2, 3, 4, 5, 6, 7))
    body += '<p class="cap">%s</p>' % T.CAP[1]
    body += "<h3>Start im Wasser verteilt, 1500 Moleküle</h3>" + P.table(["geladen", "Aggregate", "größtes (Moleküle)", "Form des größten", "mittlere Größe", "–COOH ohne Wasser", "Wasser um –COO⁻", "Na⁺ am Aggregat"], rows, num_cols=(1, 2, 4, 5, 6, 7))
    body += '<p class="cap">%s</p>' % T.CAP1B
    js = P.chart_js("x1-l", sser, "Zeit in µs", "Kantenlänge in nm", rpad=70) if sser else ""
    st = P.stage("v1", "Ölsäure und Oleat in Wasser", items, [(1, "Kette (verteilter Start)"), (3, "Kette (Start als Schicht)"), (8, "Carboxyl (–COOH)"), (9, "Carboxylat (–COO⁻)"), 16], T.STAGE[1], hide=(HIDE_CH, HIDE_HD, HIDE_ION), opts=dict(slabDefault=False))
    return section(1, body, st, js)


# ------------------------------------------------------------------------------------------ 4
def oleate_followup():
    path = "thesis2/oleate_long.json"
    if not os.path.isfile(path):
        return "", ""
    with open(path, encoding="utf-8") as file:
        study = json.load(file)
    stats = study["totals"]
    early, late, fixed = [stats[key] for key in ("tension_150000", "tension_500000", "fixed_150000")]
    data = {(r["arm"], r["seed"]): r for r in study["runs"]}
    seeds = sorted(seed for arm, seed in data if arm == "tension")
    rows, curves, legend = [], [], []
    summary = dict(totals=stats, paired_150000=study["paired_150000"], by_seed={})

    def onset(w):
        step = w["sustained_1pct"]
        return "–" if step is None else n(step * study["step_ns"] / 1000, 2)

    for seed, colour in zip(seeds, ORDER, strict=True):
        run = data["tension", seed]
        t, f = run["windows"], data["fixed", seed]["windows"]
        summary["by_seed"][seed] = dict(tension=t, fixed=f)
        rows.append([seed, onset(t["500000"]), n(t["150000"]["last_H"] * 100),
                     n(t["500000"]["last_H"] * 100), onset(f["150000"]), n(f["150000"]["last_H"] * 100)])
        points = [[round(i * study["frame_every"] * study["step_ns"] / 1000, 4), round(h * 100, 4)]
                  for i, h in enumerate(run["H"], 1)]
        curves.append(dict(pts=points, c=colour, name=str(seed)))
        legend.append((colour, str(seed)))
    RES["oleate_long"] = summary
    title = '<h3 id="oleat">DMPC und Oleat bei R = 4 mit acht weiteren Startwerten</h3>'
    chart = P.fig("x4-oleate", "Flächenregelung aktiv, Startwerte 4 bis 11", legend)
    note = (f'<p>Bis Schritt 150 000 öffnet sich die Membran in <b>{early["sustained_1pct"]} von 8</b> Läufen, '
            f'bis Schritt 500 000 in <b>{late["sustained_1pct"]} von 8</b>. Bei fester Box sind es '
            f'<b>{fixed["sustained_1pct"]} von 8</b> bis Schritt 150 000. Die früheren Versuche sind hier separat gehalten.</p>'
            '<p>Wir zählen eine Öffnung, wenn in zehn aufeinanderfolgenden Bildern mehr als 1 % der Rasterzellen '
            'in der Draufsicht keine hydrophoben Beads enthalten. Der erste dieser Zeitpunkte gilt als Beginn. '
            'Alle 1 000 Schritte wird ein Bild mit allen Wasser-Beads gespeichert.</p>')
    body = title + '<div class="two">' + chart + '<div>' + note + T.OLEATE + '</div></div>'
    body += P.table(["Startwert", "Beginn in µs", "leer nach 10 µs (%)", "leer nach 33,3 µs (%)",
                     "feste Box, Beginn in µs", "feste Box, leer nach 10 µs (%)"], rows, num_cols=range(6))
    body += ('<p class="cap">Die ersten drei Messspalten gelten für die Regelung auf Spannung null. '
             'Die feste Box hält die Anfangsfläche von 46,68 Å² je Molekül. Ein Strich bedeutet, dass bis Laufende '
             'keine anhaltende Öffnung beobachtet wurde. Alle Zeiten folgen der Umrechnung der Dissertation.</p>')
    return body, P.chart_js("x4-oleate", curves, "Zeit in µs", "Leere Rasterzellen in %")


def bridge_checks():
    path = "thesis2/bridge_results.json"
    if not os.path.isfile(path):
        return "", ""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    RES["bridge_checks"] = {key: data[key] for key in ("totals", "before", "pairs", "split", "per_site")}
    body = '<h3>Warum manche Wasserbrücken wieder verschwinden</h3>' + T.BRIDGES
    viewer_js = ""
    if os.path.isfile(os.path.join(OUT, "bridges.png")):
        body += ('<figure style="max-width:870px;margin:1.2rem auto"><img src="bridges.png" width="100%" '
                 'alt="Oben drängen die Ketten das Wasser zurück, unten entsteht aus demselben Startbild ein Loch.">'
                 '<figcaption class="cap">Zwei Wiederholungen derselben Wasserbrücke mit neuen Geschwindigkeiten '
                 'und Zufallsfolgen. Der Schnitt ist 7 nm breit und etwa 1,18 nm tief.</figcaption></figure>')
    if all(has(f"x4/bridge_{name}") for name in ("open", "reseal")):
        choices = [dict(key=name, label=label, file=f"x4/bridge_{name}", steps=True,
                        note="Gleicher Startort, ohne äußeres Feld", start=0)
                   for name, label in (("open", "Öffnung"), ("reseal", "Verschluss"))]
        stage, viewer_js = P.stage("bridge3d", "Dieselbe Wasserbrücke bei zwei Neustarts",
                                   choices, [1, (8,"DMPC-Phosphat"), (9,"Oleatkopf"),
                                             (10,"Cholin"), (16,"Natrium"), 29],
                                   "Schnitt durch die ursprüngliche Brückenmitte",
                                   hide=(HIDE_CH, HIDE_HD, HIDE_ION, (8, "Wasser")), bar_nm=1,
                                   below="Von oben", opts=dict(slab=1.0, dt=160, slabDefault=True))
        body += ('<h3>Eine Wasserbrücke, zwei Verläufe in 3D</h3>'
                 '<p>Beide Varianten beginnen mit demselben gespeicherten Bild. Wähle einen Verlauf und bewege den Zeitregler. '
                 'Die Ansicht zeigt alle 100 Schritte einen Ausschnitt von 7,1 nm Kantenlänge. '
                 'Der Schnitt blendet die Teilchen vor und hinter der Mitte aus.</p>' + stage)
    arms = [("repel", "Oleatköpfe verdrängt", C["orange"]), ("free", "ohne Eingriff", C["grey"]),
            ("attract", "Oleatköpfe herangezogen", C["blue"])]
    rows = []
    for sub, when in (("totals", "Beginn der Episode"), ("before", "1 000 Schritte früher")):
        for key, label, _ in arms:
            if key not in data[sub]:
                continue
            x = data[sub][key]
            rows.append([when, label, x["n"], x["bridge_at_1000"], x["local"], n(100*x["local"]/x["n"], 1)])
    body += P.table(["Startzeitpunkt", "Eingriff", "Läufe", "Wasserpfad bei Schritt 1 000",
                     "lokale Öffnungen", "Anteil (%)"], rows, num_cols=(2, 3, 4, 5))
    energy = Path("thesis2/bridge_energy.json")
    if energy.exists():
        diagnostic = json.loads(energy.read_text(encoding="utf-8"))
        means = diagnostic["means"]
        RES["bridge_energy"] = {k: diagnostic[k] for k in ("n_sites", "n_branches", "means")}
        rows = []
        for label, key in [("Polare Köpfe", "heads"), ("Wasser-Beads", "water"),
                           ("Born-Selbstenergie je Kopf", "born_self_per_head_kT"),
                           ("Born-Selbstenergie aller gezählten Köpfe", "born_self_sum_kT"),
                           ("Abstoßung durch Ketten je Wasser-Bead", "water_chain_per_water_kT"),
                           ("Kettenabstoßung aller gezählten Wasser-Beads", "water_chain_sum_kT")]:
            rows.append([label] + [n(means[a][t][key], 2 if key.endswith("kT") else 1)
                                   for a, t in (("opened", "0"), ("opened", "200"), ("other", "200"))])
        body += ('<h3>Lokale Energiebeiträge während der ersten 200 Schritte</h3>'
                 '<p>Bei den vier Startbildern mit beiden Verläufen vergleichen wir sieben spätere Öffnungen mit neun '
                 'Verschlüssen. Wir mitteln je Ausgang zuerst innerhalb eines Startbildes und gewichten die vier Bilder gleich. '
                 'Die ersten zwei Zeilen zeigen Teilchenzahlen, die übrigen Energien in k<sub>B</sub>T.</p>')
        body += P.table(["Messgröße", "Start", "öffnet sich", "schließt sich"], rows, num_cols=(1, 2, 3))
        body += ('<p>Bei allen vier Startbildern sind beide Beiträge je Teilchen nach 200 Schritten geringer, wenn sich die Membran später öffnet. '
                 'Im wachsenden Defekt sammeln sich mehr Wasser und Köpfe, daher fallen die Summen im Mittel höher aus. '
                 'Die beiden Beiträge erfassen nur einen Teil der Wechselwirkungen. Eine freie Energiebarriere lässt sich daraus nicht berechnen.</p>')
    body += '<h3>Wie sich ein kurzer Eingriff an den Oleatköpfen auswirkt</h3>'
    body += P.key([(c, label) for _, label, c in arms])
    body += '<div class="two">' + P.fig("bridge-water", "Wasser im Membrankern") + '<div>' + T.PULSE + '</div></div>'
    curves = [dict(pts=[[i*100, round(v, 3)] for i, v in enumerate(data["profiles"][key]["water"][:16])],
                   c=c, name=label) for key, label, c in arms]
    return body, viewer_js + P.chart_js("bridge-water", curves, "Schritte nach dem Start", "Wasser-Beads im Mittel")


def composition():
    path = Path("thesis2/oleate_composition.json")
    if not path.exists():
        return "", ""
    data = json.loads(path.read_text(encoding="utf-8"))
    rates, test = data["rates"], data["new_episodes"]
    RES["oleate_composition"] = dict(rates=rates, new_episodes=test)
    rows, curves, legend = [], [], []
    for (key, stats), colour in zip(rates.items(), (C["grey"], C["blue"], C["orange"], C["purple"]), strict=True):
        group = [r for r in data["runs"] if str(r["ratio"]) == key]
        events = sorted(r["sustained_1pct"] for r in group if r["sustained_1pct"] is not None)
        lo, hi = stats["ci95"]
        rows.append([key, group[0]["dmpc"], group[0]["oleate"], n(100*group[0]["oleate"]/2666),
                     f'{len(events)} / {stats["n"]}', f'{n(100*lo, 0)}–{n(100*hi, 0)}',
                     stats["sustained_10pct"], n(100*stats["median_final_H"])])
        pts = [[0, 0]]
        for i, t in enumerate(events):
            pts.extend([[t/1000, i], [t/1000, i+1]])
        pts.append([data["steps"]/1000, len(events)])
        name = f"R = {key}"
        curves.append(dict(pts=pts, name=name, c=colour))
        legend.append((colour, name))
    body = ('<h3 id="mischungsreihe">Wie häufig öffnet sich die Membran bei mehr Oleat?</h3>'
            '<p>Wir vergleichen 24 zusätzliche Läufe mit den ersten 150 000 Schritten der acht Langläufe bei R = 4. '
            'Jede Schicht besteht aus 2 666 Molekülen bei 310 K. Ein Natriumion ersetzt für jedes Oleat ein Wasser-Bead. '
            'Die Startwerte 4 bis 11 sind gleich, die molekularen Anordnungen unterscheiden sich.</p>')
    chart = P.fig("x4-mix", "Schichten mit bestätigter Öffnung", legend)
    body += '<div class="two">' + chart + '<div><p><b>Bis Schritt 150 000</b> öffneten sich bei drei und vier Oleaten pro DMPC '
    body += (f'je {rates["3"]["sustained_1pct"]} von acht Schichten, bei fünf Oleaten {rates["5"]["sustained_1pct"]} '
             f'und bei sechs Oleaten {rates["6"]["sustained_1pct"]}. Jede Stufe markiert den Beginn einer bestätigten Öffnung. '
             'Die Kurven für R = 3 und R = 4 liegen bis kurz vor Schritt 110 000 übereinander.</p>'
             '<p><b>Eine feste Grenze ist nicht erkennbar.</b> Alle elf geöffneten Schichten blieben jeweils ein zusammenhängendes Aggregat. '
             'Die breiten 95-%-Konfidenzintervalle in der Tabelle zeigen die Unsicherheit bei acht unabhängigen Starts pro Mischung.</p></div></div>')
    body += P.table(["R", "DMPC", "Oleat", "Oleat (%)", "geöffnet", "95-%-Intervall (%)", "über 10 %", "leere Zellen am Ende (%)"],
                    rows, num_cols=range(8), ident="mix-counts")
    body += ('<p class="cap">Die Spalte „über 10 %“ zählt die Läufe nach einer strengeren Definition, wiederum über zehn Bilder. '
             'Die letzte Spalte zeigt den Median aller acht Endbilder. Die Intervalle gelten für das 1-%-Kriterium. '
             '<a href="../thesis2/oleate_composition.csv">Einzelwerte der 32 Läufe als CSV</a></p>')
    body += ('<p><b>Wie stark zählen die ersten Schritte?</b> Die Fläche nahm in den ersten 1 000 Schritten um 3,0 bis 3,3 % zu. '
             'Bis Schritt 5 000 begannen zwei Öffnungen bei R = 5 und eine bei R = 6. '
             'Betrachtet man nur die bis dahin geschlossenen Schichten, öffneten sich anschließend bei jeder Mischung zwei '
             '(von 8, 8, 6 und 7). Diesen Zeitpunkt haben wir nachträglich gewählt. Ob die drei frühen Öffnungen mit der '
             'Startanordnung oder mit dem höheren Oleatanteil zusammenhängen, bleibt offen.</p>')
    low, high = test["low"], test["high"]
    near, lost = test["path_nearby"], test["path_lost"]
    body += (f'<p><b>Wie gut lässt sich die Öffnung vorhersagen?</b> In {test["n_sources"]} der 24 neuen Läufe erkannten wir '
             f'{test["complete"]} Wasserbrücken vor der ersten leeren Rasterzelle. Bei weniger als neun polaren Köpfen '
             f'folgte in {low["local"]} von {low["n"]} Fällen innerhalb von 16 000 Schritten eine lokale Öffnung, '
             f'ab neun Köpfen in {high["local"]} von {high["n"]} Fällen. Brücken desselben Laufs sind voneinander abhängig.</p>'
             f'<p>War 1 000 Schritte später im Umkreis von zwei Wechselwirkungsradien noch ein Wasserpfad zu sehen, '
             f'öffnete sich die Schicht in {near["local"]} von {near["n"]} Fällen, sonst in {lost["local"]} von {lost["n"]}. '
             'In fünf dieser sieben Fälle war im zweiten Bild bereits eine Rasterzelle leer. '
             'Der Wasserpfad zeigt dann eine beginnende Öffnung an. Als Frühwarnung ist er nur bedingt geeignet.</p>')
    if data["example_crops"]:
        body += ('<p><b>Gegenprobe bei R = 5.</b> Bei Startwert 6 verschwindet ein Wasserpfad mit 13 polaren Köpfen. '
                 'Bei Startwert 7 wächst ein Pfad mit nur sechs Köpfen. Die Tabelle zeigt, wie sich die Belegung '
                 'am selben Ort innerhalb von 1 000 Schritten ändert.</p>')
        examples = []
        for seed in (6, 7):
            entry, = [r for r in data["runs"] if r["ratio"] == 5 and r["seed"] == seed]
            e = entry["episodes"][0]
            examples.append([seed, "öffnet sich" if e["local_16k"] else "schließt sich",
                             *[f'{e[k]} → {e["next_frame"][k]}' for k in ("heads", "water", "tails")]])
        body += P.table(["Startwert", "Wasserpfad", "Polare Köpfe", "Wasser-Beads", "Ketten-Beads"], examples,
                        num_cols=(0, 2, 3, 4))
    body += ('<p><b>Vergleich mit dem Experiment.</b> Nach Zugabe von Natriumoleat zu DMPC-Vesikeln bei pH 8,5 deuteten Messungen auf Wachstum '
             'und Teilung hin (<a href="https://doi.org/10.1016/j.colsurfb.2006.01.001">Rogerson u. a. 2006</a>). '
             'Bei Ei-Phosphatidylcholin beobachtete man bei pH 10 große Vesikel und bei höherem Fettsäureanteil Mischmizellen '
             '(<a href="https://doi.org/10.1021/la00007a020">Edwards u. a. 1995</a>). Die Versuche an gekrümmten Vesikeln liefern '
             'keinen Grenzwert für das Aufreißen einer ebenen, vorgemischten Schicht mit vollständig geladenem Oleat.</p>')
    return body, P.chart_js("x4-mix", curves, "Schritte in Tausend", "geöffnete Schichten", y=[0, 8.3])


def sec4():
    rows, items, ser = [], [], {}
    RES["x4"] = {}
    keys = [("lmpc_r05", "Lyso-PC", "0,5"), ("lmpc_r1", "Lyso-PC", "1"), ("lmpc_r2", "Lyso-PC", "2"), ("lmpc_r4", "Lyso-PC", "4"), ("oln_r1", "Oleat", "1"), ("oln_r2", "Oleat", "2"), ("oln_r4", "Oleat", "4"),
            ("c12eo6_r1", "C12E6", "1"), ("c12eo6_r2", "C12E6", "2"), ("c12eo6_r4", "C12E6", "4")]
    for k, lab, r in keys:
        d, s = X(f"runs/f4/{k}"), S(f"runs/f4/{k}")
        if not d or not s:
            continue
        form = KIND.get(d["largest_kind"], d["largest_kind"])
        rows.append([lab, r, form if d["n_agg"] == 1 else "%d Aggregate, das größte: %s" % (d["n_agg"], form), n(d["hole_max"], 3), n(d["hole_end"], 3), n(d["area_per_molecule_A2"], 1), n(s["hydrophobic_thickness_A"] / 10, 1)])
        RES["x4"][k] = dict(kind=d["largest_kind"], n_agg=d["n_agg"], hole_max=d["hole_max"], hole_end=d["hole_end"], area_A2=d["area_per_molecule_A2"], thick_A=s["hydrophobic_thickness_A"])
        ser.setdefault(lab, []).append([float(r.replace(",", ".")), 100 * d["hole_end"]])
        if has(f"x4/{k}"):
            items.append(dict(key=k, label=f"{lab} · R = {r}", file=f"x4/{k}", note=f"{d['n_agg']} Aggregate, das größte: {form}"))
    for k, lab in (("lmpc_water", "Lyso-PC aus dem Wasser"), ("c12eo6_water", "C12E6 allein in Wasser")):
        d = X(f"runs/f4/{k}")
        if d:
            RES["x4"][k] = dict(n_agg=d["n_agg"], largest=d["largest"], kind=d["largest_kind"], kinds=d["kinds"])
            if has(f"x4/{k}"):
                items.append(dict(key=k, label=lab, file=f"x4/{k}", note=f"{d['n_agg']} Aggregate, das größte mit {d['largest']} Molekülen"))
    labs = list(ser)
    body = P.key([(ORDER[i], l) for i, l in enumerate(labs)]) + '<div class="two">' + P.fig("x4-loch", "Lochanteil der Schicht nach 10 µs in %") + "<div>" + T.NOTE.get(4, "") + "</div></div>"
    body += P.table(["Detergens", "je Lipid (R)", "Form am Ende", "größter Lochanteil", "Lochanteil am Ende", "Fläche je Molekül in Å²", "Dicke der Kettenschicht in nm"], rows, num_cols=(1, 3, 4, 5, 6))
    body += '<p class="cap">%s</p>' % T.CAP[4]
    followup, fj = oleate_followup()
    bridges, bj = bridge_checks()
    mixtures, mj = composition()
    eb, ej = edge4(items)
    body += followup + bridges + mixtures + eb
    js = P.chart_js("x4-loch", [dict(pts=sorted(ser[l]), c=ORDER[i], dots=True, line=True) for i, l in enumerate(labs)], "Detergens je Lipid (R)", "Lochanteil in %", x=[0, 4.2]) if ser else ""
    js += fj + bj + mj + ej
    st = P.stage("v4", "Doppelschicht aus DMPC und Detergens", items, [(1, "Kette des Lipids"), 3, 8, 9, 10], T.STAGE[4], hide=(HIDE_CH, HIDE_HD), below="Von oben", opts=dict(slabDefault=False))
    return section(4, body, st, js)


# form of the end state, read from the pictures (thesis2/fig/bild_rand_ende.png, bild_verteilt_ende.png)
FORM = {"patch_dmpc": "Vesikel", "patch_lmpc_r05": "Vesikel", "patch_lmpc_r1": "offene Scheibe", "patch_lmpc_r2": "offene Scheibe", "patch_lmpc_r4": "drei verbundene Bänder",
        "patch_lmpc_only": "Ring", "rand_lmpc_r05": "getrennte Mizellen", "rand_lmpc_r4": "getrennte Mizellen", "patch_c12eo6_r1": "Vesikel", "patch_c12eo6_r2": "offene Scheibe",
        "patch_c12eo6_r4": "Ring", "patch_c12eo6_only": "Ring", "rand_c12eo6_r05": "getrennte Scheiben", "rand_c12eo6_r4": "getrennte Mizellen",
        "patch_oln_r1": "gebogene Scheibe", "patch_oln_r2": "verzweigter Strang", "patch_oln_r4": "vier verbundene Stränge"}
G4 = [("patch_dmpc", "ohne Detergens", "0", "Rand"),
      ("patch_lmpc_r05", "Lyso-PC", "0,5", "Rand"), ("patch_lmpc_r1", "Lyso-PC", "1", "Rand"), ("patch_lmpc_r2", "Lyso-PC", "2", "Rand"), ("patch_lmpc_r4", "Lyso-PC", "4", "Rand"),
      ("patch_lmpc_only", "Lyso-PC", "nur Detergens", "Rand"), ("rand_lmpc_r05", "Lyso-PC", "0,5", "verteilt"), ("rand_lmpc_r4", "Lyso-PC", "4", "verteilt"),
      ("patch_c12eo6_r1", "C12E6", "1", "Rand"), ("patch_c12eo6_r2", "C12E6", "2", "Rand"), ("patch_c12eo6_r4", "C12E6", "4", "Rand"),
      ("patch_c12eo6_only", "C12E6", "nur Detergens", "Rand"), ("rand_c12eo6_r05", "C12E6", "0,5", "verteilt"), ("rand_c12eo6_r4", "C12E6", "4", "verteilt"),
      ("patch_oln_r1", "Oleat", "1", "Rand"), ("patch_oln_r2", "Oleat", "2", "Rand"), ("patch_oln_r4", "Oleat", "4", "Rand")]


def edge4(items):
    """Counter-test of experiment 4 (runs/f7, tools/g_analysis.py): bilayer patch with free edges, random start."""
    rows, ser, ref = [], {}, None
    RES["x4_edge"] = {}
    for k, lab, r, start in G4:
        run = f"runs/f7/{k}"
        if not os.path.exists(run + "/summary.json") or not os.path.exists(run + "/x.json"):
            continue
        d = json.load(open(run + "/x.json"))
        ax = d["largest_axes_nm"]
        form = FORM[k]
        assert (form == "Vesikel") == bool(d["cavity"]), k
        t_end = d["series"][-1]["t_us"]
        rows.append([lab, r, start, "13" if start == "Rand" else "20", d["n_agg"], d["largest"], form, " · ".join(n(x, 1) for x in ax), n(d["flatness"], 2) if start == "Rand" else "–",
                     n(100 * d["lipid_in_largest"], 0) + " %" if d["n_lipid"] else "–", n(d["mean_size"], 0)])
        RES["x4_edge"][k] = {a: d[a] for a in ("n_molecules", "n_lipid", "n_detergent", "n_agg", "free", "largest", "largest_shape", "largest_axes_nm", "lipid_in_largest", "mean_size", "cavity", "flatness")}
        RES["x4_edge"][k]["form"] = form
        if start == "Rand" and r not in ("0", "nur Detergens"):
            ser.setdefault(lab, []).append([float(r.replace(",", ".")), d["flatness"]])
        if k == "patch_dmpc":
            ref = d["flatness"]
        RES["x4_edge"][k]["t_end_us"] = t_end
        RES["x4_edge"][k]["sizes"] = [[a["n"], a["lipid"]] for a in d["aggregates"]]
        if has(f"x4/{k}"):
            what = "%s · %s%s" % ("freier Rand" if start == "Rand" else "verteilt gestartet", lab, "" if r in ("0", "nur Detergens") else " · R = " + r)
            if r == "nur Detergens":
                what = "freier Rand · nur " + lab
            items.append(dict(key=k, label=what, file=f"x4/{k}", note=("ein Aggregat: %s" % form) if d["n_agg"] == 1 else "%d Aggregate, das größte mit %d Molekülen" % (d["n_agg"], d["largest"])))
    if not rows:
        return "", ""
    labs = list(ser)
    body = "<h3>%s</h3><p>%s</p>" % (T.H3_EDGE, T.P_EDGE)
    body += P.key([(ORDER[i], l) for i, l in enumerate(labs)]) + '<div class="two">' + P.fig("x4-flach", "Flächigkeit des Stücks mit freiem Rand am Ende des Laufs") + "<div>" + T.NOTE_EDGE + "</div></div>"
    body += P.table(["Detergens", "je Lipid (R)", "Start", "Laufzeit in µs", "Aggregate", "größtes (Moleküle)", "Form am Ende", "Hauptachsen des größten in nm", "Flächigkeit", "Lipid im größten", "mittlere Größe"],
                    rows, num_cols=(3, 4, 5, 8, 9, 10))
    js = P.chart_js("x4-flach", [dict(pts=sorted(ser[l]), c=ORDER[i], dots=True, line=True) for i, l in enumerate(labs)], "Detergens je Lipid (R)", "Flächigkeit", x=[0, 4.2], y=[0, 1], yd=1,
                    hlines=[[ref, "DMPC allein: Vesikel"]] if ref else [])
    return body + '<p class="cap">%s</p>' % T.CAP_EDGE, js


# ------------------------------------------------------------------------------------------ 6
HOLD = 4000      # steps with the lipids held at the start of the vesicle runs


def binding():
    """How the model's cations sit at the flat DMPS membranes, read like the zeta-potential measurement
    (tools/ca_binding.py): charge per lipid not yet compensated at the distance d from the phosphate plane."""
    import ca_binding as CB
    rows, rows2, js, figs = [], [], "", ""
    RES["x6_binding"] = {}
    for k, ion, z, kmeas, col, fid in (("NaW", "Na⁺", 1, 0.6, C["blue"], "x6-na"), ("CaW", "Ca²⁺", 2, 12.0, C["red"], "x6-ca")):
        f = f"runs/f6/dmps_{k}/binding.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        th, rest, b = CB.stern(d["area_per_lipid_A2"], d["bjerrum_nm"], z, kmeas, d["c_mid_cation_M"])
        r = d["residual"]
        at = lambda x: min(zip(r["d_nm"], r["per_lipid"]), key=lambda q: abs(q[0] - x))[1]  # noqa: E731
        kk = {q["d_nm"]: q["K_per_M"] for q in d["planes"]}
        reach = next((x for x, y in zip(r["d_nm"], r["per_lipid"]) if y <= rest), None)
        rows.append([ion, n(100 * d["contact_fraction"], 0) + " %", n(d["phosphates_per_bound_ion"], 2), "%s bis %s" % (n(kk[0.3], 1), n(kk[0.8], 1)), n(kmeas, 1),
                     n(100 * (1 - rest), 0) + " %", n(reach, 2) if reach is not None else "–"])
        for x in (0.2, 0.5, 0.8, 1.2):
            rows2.append([ion, n(x, 1), n(at(x), 2), n(CB.open_charge(1.0, b, x), 2), n(CB.open_charge(rest, b, x), 2)])
        RES["x6_binding"][k] = dict(contact=d["contact_fraction"], phosphates=d["phosphates_per_bound_ion"], area_A2=d["area_per_lipid_A2"], c_mid_M=d["c_mid_cation_M"], K_measured=kmeas,
                                    stern_bound=th, stern_rest=rest, gouy_chapman_nm=b, model_reaches_stern_rest_nm=reach, planes=d["planes"])
        xs = [i * 0.02 for i in range(0, 126)]
        ser = [dict(pts=[[x, CB.open_charge(1.0, b, x)] for x in xs], c=C["grey"], dash=True, w=1.8),
               dict(pts=[[x, CB.open_charge(rest, b, x)] for x in xs], c="var(--ink)", dash="2 3", w=1.8),
               dict(pts=thin([[x, y] for x, y in zip(r["d_nm"], r["per_lipid"]) if 0 <= x <= 2.5], 120), c=col)]
        figs += P.fig(fid, "%s: nicht ausgeglichene Ladung je Lipid" % ("Natrium" if z == 1 else "Calcium"))
        js += P.chart_js(fid, ser, "Abstand von der Phosphat-Ebene in nm", "je Lipid", x=[0, 2.5], y=[0, 1], yd=1, xd=1)
    if not rows:
        return "", ""
    d50 = json.load(open("runs/f6/dmps_Ca50/binding.json")) if os.path.exists("runs/f6/dmps_Ca50/binding.json") else None
    if d50:
        RES["x6_binding"]["Ca50"] = dict(contact=d50["contact_fraction"], c_mid_M=d50["c_mid_cation_M"], planes=d50["planes"])
    body = "<h3>%s</h3><p>%s</p>" % (T.H3_BIND, T.P_BIND)
    body += P.key([(C["blue"], "Modell, Natrium"), (C["red"], "Modell, Calcium"), (C["grey"], "diffuse Schicht ohne Bindung (Gouy-Chapman)", "d"), ("var(--ink)", "mit der gemessenen Bindungskonstante", "d")])
    body += '<div class="two">' + figs + "</div>"
    body += P.table(["Gegenion", "Ionen an einem Phosphat", "Phosphate je Ion", "scheinbare Konstante in l/mol", "gemessen in l/mol",
                     "Ausgleich an der Oberfläche laut Messung", "im Modell erreicht bei (nm)"], rows, num_cols=(1, 2, 3, 4, 5, 6))
    body += P.table(["Gegenion", "Abstand in nm", "offene Ladung je Lipid im Modell", "ohne Bindung (Gouy-Chapman)", "mit der gemessenen Konstante"], rows2, num_cols=(1, 2, 3, 4))
    body += '<p class="cap">%s</p>' % T.CAP_BIND + T.NOTE_BIND
    return body, js


def sec6():
    rows, ser, items = [], [], []
    RES["x6"] = {}
    nm = lambda d, v: n(v * d["rc_A"] / 10, 1)
    for i, (k, lab) in enumerate((("CaW", "Ca²⁺"), ("NaW", "Na⁺"), ("Ca50", "Ca²⁺ und 50 mM CaCl₂"))):
        d = X(f"runs/f6/fus_{k}")
        if not d:
            continue
        b0 = max((x["bridge"] for x in d["series"] if x.get("bridge") is not None and x["step"] <= HOLD), default=None)   # while the lipids are held
        rows.append([lab, "%s → %s" % (nm(d, d["gap_start"]), nm(d, d["gap"])), n(100 * d["cat_bound"], 0) + " %", n(b0, 0) if b0 is not None else "–", n(d["bridge"], 0), n(d["tail_contact"], 0),
                     n(d["aspect_end"], 2), n(100 * d["cargo_out_end"] / d["n_cargo"], 0) + " %"])
        RES["x6"][k] = {a: d.get(a) for a in ("gap_start", "gap", "cat_bound", "bridge", "tail_contact", "aspect_end", "cargo_out_end", "n_cargo", "rc_A")}
        ser.append(dict(pts=thin([(x["t_us"], x["gap"] * d["rc_A"] / 10) for x in d["series"]]), c=ORDER[i], name=lab))
        if has(f"x6/{k}"):
            items.append(dict(key=k, label=lab, file=f"x6/{k}", note="Abstand der Oberflächen %s nm (Mittel der zweiten Hälfte), %s brückende Kationen" % (nm(d, d["gap"]), n(d["bridge"], 0))))
    body = '<div class="two">' + P.fig("x6-c", "Abstand der Oberflächen von Vesikel und Membran") + "<div>" + T.NOTE.get(6, "") + "</div></div>"
    body += P.table(["Gegenion", "Abstand der Oberflächen in nm", "Kationen an einem Kopf", "brückende Kationen, solange die Lipide festgehalten sind", "am Ende", "Ketten-Kontakte", "Achsenverhältnis am Ende", "Füllung außerhalb am Ende"], rows, num_cols=(1, 2, 3, 4, 5, 6, 7))
    body += '<p class="cap">%s</p>' % T.CAP[6]
    js = P.chart_js("x6-c", ser, "Zeit in µs", "Abstand in nm", rpad=150) if ser else ""
    bb, bj = binding()
    body, js = body + bb, js + bj
    st = P.stage("v6", "DMPS-Vesikel unter einer DMPS-Membran", items, [(1, "Kette, Membran"), (4, "Kette, Vesikel"), 8, 9, 10, (16, "Ca²⁺ oder Na⁺ (hydratisiert)"), 17, 28], T.STAGE[6],
                 hide=(HIDE_CH, HIDE_HD, HIDE_ION, (8, "Füllung")), opts=dict(slabDefault=True)) if items else None
    return section(6, body, st, js)


def sec7():
    body = P.table(["Frage", "Befund mit AA_C08", "Einordnung"], T.LIMITS)
    return dict(id="x7", sec=T.SEC[7], h2=T.H2[7], body="<p>%s</p>" % T.P[7] + body + T.NOTE.get(7, ""), stage=None, js="")


def collect_x():
    """Numbers of the sections taken over from export_x.py, for thesis2/results.json."""
    RES["x2"] = {k: (lambda d: d and dict(q0=d["series"][0]["q_up"], q1=d["series"][-1]["q_up"], crossings=len(d.get("crossings", [])), dv_model_V=d["dv_model_V"],
                                         events=[e for e in d.get("events", []) if e["n"] >= 3], rough_nm=max(x["rough"] for x in d["series"]) * d["rc_A"] / 10))(X(f"runs/f2/{k}"))
                 for k in ("imb_0", "imb_25", "imb_75", "imb_200", "imb_400", "imb_600", "noborn_0", "noborn_200")}
    RES["x3"] = {k: (lambda d: d and {a: d.get(a) for a in ("bound", "upper", "lower", "inserted", "spanning", "t_half_bound_us", "hole_max")})(X(f"runs/f3/pex_{k}")) for k in ("pcpg_s1", "pcpg_s2", "pc_s1", "pc_s2")}
    RES["x5"] = {}
    for w in ("EtOH", "MeAc", "Et"):
        for s in ("none", "OLN", "OLA", "OLNin", "OLAin"):
            d = X(f"runs/f5/drop_{w}_{s}")
            if d:
                RES["x5"][f"{w}_{s}"] = dict(theta=d["theta"], height_nm=d["height"] * d["rc_A"] / 10, base_nm=d["base"] * d["rc_A"] / 10, wall_contact=d["wall_contact"],
                                             off=d["series"][-1]["wall_contact"] < 0.002, soap_at_drop=d.get("soap_at_drop"), soap_at_wall=d.get("soap_at_wall"), soap_free=d.get("soap_free"))


def offline_frames(html):
    """Local HTML cannot reliably fetch adjacent JSON files. Load one section
    on demand from a classic script when opened from disk. Keep HTTP unchanged.
    """
    root = Path(OUT)
    target = root / "local"
    target.mkdir(exist_ok=True)
    for sub in sorted((root / "data").glob("x[0-6]")):
        # Preserve numeric precision and avoid parsing other sections on first load.
        entries = []
        for path in sorted(sub.glob("*.json")):
            text = path.read_text(encoding="utf-8").strip()
            name = json.dumps(path.relative_to(root).as_posix())
            entries.append(name + ":" + text)
        code = 'Object.assign(window.mfdSnapshots,{\n' + ',\n'.join(entries) + '\n});\n'
        (target / (sub.name + ".js")).write_text(code, encoding="utf-8", newline="\n")
    signature = "async function fetchJSON(url, onbytes) {"
    if html.count(signature) != 1:
        raise ValueError("Unexpected viewer template")
    return html.replace(signature, r"""const localSections = new Map();
window.mfdSnapshots = Object.create(null);
async function fetchJSON(url, onbytes) {
  if (location.protocol === 'file:') {
    const match = /^data\/(x[0-6])\/[^/]+\.json$/.exec(url);
    if (!match) throw new Error('Unbekannter Datensatz ' + url);
    const section = match[1];
    if (!localSections.has(section)) {
      localSections.set(section, new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = 'local/' + section + '.js';
        script.onload = () => resolve();
        script.onerror = () => {
          localSections.delete(section);
          reject(new Error('3D-Daten fehlen. Bitte den Ordner local neben index.html belassen.'));
        };
        document.head.appendChild(script);
      }));
    }
    await localSections.get(section);
    if (!window.mfdSnapshots[url]) throw new Error('Datensatz fehlt ' + url);
    return window.mfdSnapshots[url];
  }""")


def main():
    sections = [sec0(), sec1(), E.sec2(), E.sec3(), sec4(), E.sec5(), sec6(), sec7()]
    collect_x()
    head = dict(title=T.TITLE, search=T.SEARCH, h1=T.H1, lede=T.LEDE, kpis=T.KPIS, jump=[("plan", "Übersicht")] + [("x%d" % k, T.JUMP[k]) for k in range(0, 8)])
    html = offline_frames(P.page(head, T.PLAN, sections, T.FOOTER))
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8", newline="\n").write(html)
    os.makedirs("thesis2", exist_ok=True)
    with open("thesis2/results.json", "w", encoding="utf-8") as fh:
        json.dump(json_values(RES), fh, indent=1, ensure_ascii=False, allow_nan=False)
    files = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(OUT, "data")) for f in fs]
    print("wrote %s/index.html (%d kB), data %.1f MB in %d files; thesis2/results.json" % (OUT, len(html) // 1024, sum(os.path.getsize(f) for f in files) / 1e6, len(files)))


if __name__ == "__main__":
    main()
