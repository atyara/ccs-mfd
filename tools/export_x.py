"""Result page of the six experiments of 2026-12-10: viz_x/index.html (+ viz_x/data/x*/*.json).

usage: python tools/export_x.py

Reads <run>/x.json (tools/x_analysis.py) of the runs in runs/x1 ... runs/x6; the 3D snapshots are
written by tools/x_snaps.py. Runs that are missing are left out. The sentences that judge the
results are in tools/x_text.py (written after the numbers were seen). Frame and viewer:
tools/x_page.py (same look as the earlier result pages).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import x_page as P  # noqa: E402
import x_text as T  # noqa: E402

OUT = "viz_x"
C = dict(blue="var(--blue)", red="var(--red)", green="var(--green)", orange="var(--orange)", grey="var(--grey)", accent="var(--accent)", purple="#8e5bd6", cyan="#2fb9dc")
ORDER = [C["blue"], C["orange"], C["green"], C["red"], C["purple"], C["cyan"], C["grey"], "var(--yellow)"]
HIDE_CH, HIDE_HD, HIDE_ION, HIDE_PEP = (1, "Ketten"), (2, "Kopfgruppen"), (4, "Ionen"), (8, "Peptide")


def X(run):
    p = os.path.join(run, "x.json")
    return json.load(open(p)) if os.path.exists(p) else None


def has(name):
    return os.path.exists(os.path.join(OUT, "data", name + ".json"))


def n(v, d=1):
    return "–" if v is None or v != v else (("%." + str(d) + "f") % v).replace(".", ",")


def thin(pts, k=120):
    step = max(1, len(pts) // k)
    out = pts[::step]
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return [[round(a, 3), None if b != b else round(b, 3)] for a, b in out]


KIND = {"micelle": "kompakt, ohne Wasserkern", "liposome": "Vesikel", "sheet": "Schicht", "holes": "Schicht mit Löchern", "network": "Netz", "tube": "Röhre", "": "–"}


def section(k, body, stage=None, js=""):
    return dict(id="x%d" % k, sec=T.SEC[k], h2=T.H2[k], body="<p>%s</p>" % T.P[k] + body, stage=stage, js=js)


# ------------------------------------------------------------------------------------------ 1
def sec1():
    rows, ser, items = [], {"random": [], "brick": []}, []
    labs = (("random", "verteilt"), ("brick", "Doppelschicht-Stück"))
    for start, lab in labs:
        for f in ("100", "075", "050", "025", "000"):
            d = X(f"runs/x1/ol_{start}_f{f}")
            if not d:
                continue
            ser[start].append([int(f), d["mean_size"]])
            form = KIND.get(d["largest_kind"], d["largest_kind"]) + (" mit Hohlraum" if d["cavity"] else "")
            rows.append([f"{int(f)} %", lab, d["n_agg"], d["largest"], form, n(d.get("HAc_water"), 2), n(100 * d["HAc_buried"], 0) + " %" if "HAc_buried" in d else "–",
                         n(d.get("HAcN_water"), 2), n(100 * d["na_bound"], 0) + " %" if "na_bound" in d else "–"])
            if has(f"x1/{start}_{f}"):
                items.append(dict(key=f"{start}_{f}", label=f"{int(f)} % · {lab}", file=f"x1/{start}_{f}", note=f"{d['n_agg']} Aggregate, das größte mit {d['largest']} Molekülen ({form})"))
    body = P.key([(C["blue"], "Start: im Wasser verteilt"), (C["orange"], "Start: ein Stück Doppelschicht")]) + '<div class="two">' + P.fig("x1-n", "Mittlere Aggregatgröße") + "<div>" + T.NOTE.get(1, "") + "</div></div>"
    body += P.table(["geladen", "Start", "Aggregate", "größtes (Moleküle)", "Form des größten", "Wasser um –COOH", "–COOH vergraben", "Wasser um –COO⁻", "Na⁺ am Aggregat"], rows, num_cols=(0, 2, 3, 5, 6, 7, 8))
    body += '<p class="cap">%s</p>' % T.CAP[1]
    js = P.chart_js("x1-n", [dict(pts=sorted(ser[k]), c=ORDER[i], dots=True, line=True) for i, (k, _) in enumerate(labs) if ser[k]], "Anteil geladener Köpfe in %", "Moleküle je Aggregat", x=[0, 100])
    st = P.stage("v1", "Ölsäure und Oleat in Wasser", items, [1, 8, (9, "Carboxylat (–COO⁻)"), 16], T.STAGE[1], hide=(HIDE_CH, HIDE_HD, HIDE_ION), opts=dict(slabDefault=False))
    return section(1, body, st, js)


# ------------------------------------------------------------------------------------------ 2
def sec2():
    rows, ser, items, pore_items, keyrow = [], [], [], [], []
    keys = [("imb_0", "0"), ("imb_25", "25"), ("imb_75", "75"), ("imb_200", "200"), ("imb_400", "400"), ("imb_600", "600"), ("noborn_0", "0, ohne Born-Term"), ("noborn_200", "200, ohne Born-Term")]
    # voltage per unit of charge: the same capacitor in every run (runs with the Born term that kept a clear charge)
    per_e = [abs(d["dv_model_V"]) / d["series"][-1]["q_up"] for d in (X(f"runs/x2/{k}") for k, _ in keys if "noborn" not in k) if d and d["series"][-1]["q_up"] >= 20]
    per_e = sum(per_e) / len(per_e) if per_e else float("nan")
    for i, (k, lab) in enumerate(keys):
        d = X(f"runs/x2/{k}")
        if not d:
            continue
        s = d["series"]
        ev = [e for e in d.get("events", []) if e["n"] >= 3]
        evt = "; ".join("%d Ionen bei %s–%s µs" % (e["n"], n(e["t0_us"]), n(e["t1_us"])) for e in ev) or "keiner"
        rows.append([lab, "%+d" % s[0]["q_up"], "%+d" % s[-1]["q_up"], len(d.get("crossings", [])), evt, n(per_e * s[0]["q_up"], 2), n(abs(d["dv_model_V"]), 2), n(max(x["rough"] for x in s) * d["rc_A"] / 10, 1)])
        ser.append(dict(pts=thin([(x["t_us"], x["q_up"]) for x in s], 200), c=ORDER[i % len(ORDER)], dash="noborn" in k))
        keyrow.append((ORDER[i % len(ORDER)], "N = " + lab, "d") if "noborn" in k else (ORDER[i % len(ORDER)], "N = " + lab))
        if has(f"x2/{k}"):
            note = "Nettoladung oben %+d → %+d e, %d Ionen durch die Membran" % (s[0]["q_up"], s[-1]["q_up"], len(d.get("crossings", [])))
            if ev and "pore" in json.load(open(os.path.join(OUT, "data", f"x2/{k}.json"))):
                pore_items.append(dict(key=k + "_pore", label=f"N = {lab} · Ausschnitt um den Ionenschub", file=f"x2/{k}", part="pore", start=0, note="Ausschnitt von 15 nm um die Stelle des größten Ionenschubs"))
            items.append(dict(key=k, label=f"N = {lab}", file=f"x2/{k}", note=note))
    body = P.key(keyrow) + '<div class="two">' + P.fig("x2-q", "Ladungsüberschuss im oberen Wasserraum") + "<div>" + T.NOTE.get(2, "") + "</div></div>"
    body += P.table(["zusätzliche Ionen je Seite (N)", "Nettoladung oben, Start", "Ende", "Ionen durch die Membran", "Schübe", "Spannung am Start in V", "am Ende in V", "Welligkeit in nm"], rows, num_cols=(1, 2, 3, 5, 6, 7))
    body += '<p class="cap">%s</p>' % T.CAP[2]
    ys = [p[1] for s in ser for p in s["pts"]]
    js = P.chart_js("x2-q", ser, "Zeit in µs", "Nettoladung in e", y=[min(0, min(ys)) if ys else 0, max(ys) * 1.08 if ys else 1]) if ser else ""
    st = P.stage("v2", "DMPC-Membran mit Ionen-Ungleichgewicht", pore_items + items, [1, (9, "Phosphat"), (10, "Cholin"), 16, 17], T.STAGE[2],
                 hide=(HIDE_CH, HIDE_HD, HIDE_ION), below="Von oben", opts=dict(dt=350))
    print("x2: %.2f mV per e" % (1000 * per_e))
    return section(2, body, st, js)


# ------------------------------------------------------------------------------------------ 3
def sec3():
    rows, ser, items = [], [], []
    keys = [("pcpg_s1", "DMPC/DMPG 3:1", 1), ("pcpg_s2", "DMPC/DMPG 3:1", 2), ("pc_s1", "DMPC", 1), ("pc_s2", "DMPC", 2)]
    for i, (k, lab, seed) in enumerate(keys):
        d = X(f"runs/x3/pex_{k}")
        if not d:
            continue
        rows.append([lab, seed, n(d["bound"]), "%s / %s" % (n(d["upper"]), n(d["lower"])), n(d["inserted"]), n(d["spanning"]), n(d["t_half_bound_us"], 2), n(d["hole_max"], 3)])
        ser.append(dict(pts=thin([(x["t_us"], x["bound"]) for x in d["series"]]), c=C["red"] if "pcpg" in k else C["blue"], dash=seed == 2, name=lab if seed == 1 else None))
        if has(f"x3/{k}"):
            items.append(dict(key=k, label=f"{lab} · Lauf {seed}", file=f"x3/{k}", note="im Mittel %s von 32 Peptiden gebunden" % n(d["bound"])))
    body = P.key([(C["red"], "DMPC/DMPG 3:1 (geladen)"), (C["blue"], "DMPC (neutral)"), (C["grey"], "zweiter Lauf", "d")])
    body += '<div class="two">' + P.fig("x3-b", "Gebundene Peptide") + "<div>" + T.NOTE.get(3, "") + "</div></div>"
    body += P.table(["Membran", "Lauf", "gebunden (von 32)", "oben / unten", "in der Kopfgruppenschicht", "Seitenkette bis zur Mitte", "Hälfte gebunden nach µs", "größter Lochanteil"], rows, num_cols=(1, 2, 4, 5, 6, 7))
    body += '<p class="cap">%s</p>' % T.CAP[3]
    js = P.chart_js("x3-b", ser, "Zeit in µs", "Peptide", y=[0, 32], rpad=110) if ser else ""
    st = P.stage("v3", "Pexiganan auf der Membran", items, [1, (8, "Glycerin (nur DMPG)"), (9, "Phosphat"), (10, "Cholin"), 24, 25, 26], T.STAGE[3],
                 hide=(HIDE_CH, HIDE_HD, HIDE_PEP), below="Von oben")
    return section(3, body, st, js)


# ------------------------------------------------------------------------------------------ 4
def sec4():
    rows, items = [], []
    keys = [("lmpc_r05", "Lyso-PC", "0,5"), ("lmpc_r1", "Lyso-PC", "1"), ("lmpc_r2", "Lyso-PC", "2"), ("lmpc_r4", "Lyso-PC", "4"),
            ("oln_r1", "Oleat", "1"), ("oln_r2", "Oleat", "2"), ("oln_r4", "Oleat", "4"), ("c12e6_r2", "C12E6, Kopf aus Dimethylether", "2"),
            ("c12eo6_r1", "C12E6, Kopf aus Ethylenoxid", "1"), ("c12eo6_r2", "C12E6, Kopf aus Ethylenoxid", "2")]
    for k, lab, r in keys:
        d = X(f"runs/x4/{k}")
        if not d:
            continue
        form = KIND.get(d["largest_kind"], d["largest_kind"])
        thick = [float(l.split("(FWHM tails)")[1].split(",")[0]) for l in open(f"runs/x4/log_{k}.txt", errors="ignore") if l.startswith("thickness")]
        rows.append([lab, r, form, n(d["hole_max"], 3), n(d["hole_end"], 3), n(d["area_per_molecule_A2"], 1), n(thick[-1] / 10, 1) if thick else "–"])
        if has(f"x4/{k}"):
            items.append(dict(key=k, label=f"{lab.replace(', Kopf aus', ' ·')} · R = {r}", file=f"x4/{k}", note=f"{d['n_agg']} Aggregate, das größte: {form}"))
    for k, lab in (("lmpc_water", "Lyso-PC aus dem Wasser"), ("c12eo6_water", "C12E6 (Ethylenoxid) allein in Wasser")):
        d = X(f"runs/x4/{k}")
        if d and has(f"x4/{k}"):
            items.append(dict(key=k, label=lab, file=f"x4/{k}", note=f"{d['n_agg']} Aggregate, das größte mit {d['largest']} Molekülen"))
    body = T.NOTE.get(4, "") + P.table(["Detergens", "je Lipid (R)", "Form am Ende", "größter Lochanteil", "Lochanteil am Ende", "Fläche je Molekül in Å²", "Dicke der Kettenschicht in nm"], rows, num_cols=(1, 3, 4, 5, 6))
    body += '<p class="cap">%s</p>' % T.CAP[4]
    st = P.stage("v4", "Doppelschicht aus DMPC und Detergens", items, [(1, "Kette des Lipids"), 3, 8, 9, 10], T.STAGE[4], hide=(HIDE_CH, HIDE_HD), below="Von oben", opts=dict(slabDefault=False))
    return section(4, body, st)


# ------------------------------------------------------------------------------------------ 5
def sec5():
    rows, ser, items, keyrow = [], [], [], []
    walls = [("EtOH", "polar (Ethanol-Beads)"), ("MeAc", "Ester (Methylacetat-Beads)"), ("Et", "unpolar (Ethan-Beads)")]
    soaps = [("none", "nur Wasser"), ("OLN", "600 Oleat im Wasser"), ("OLA", "600 Ölsäure im Wasser"), ("OLNin", "600 Oleat im Öl"), ("OLAin", "600 Ölsäure im Öl")]
    for w, wl in walls:
        for i, (s, sl) in enumerate(soaps):
            d = X(f"runs/x5/drop_{w}_{s}")
            if not d:
                continue
            off = d["series"][-1]["wall_contact"] < 0.002
            rows.append([wl, sl, "abgelöst" if off else n(d["theta"], 0) + "°", n(d["height"] * d["rc_A"] / 10, 1), n(d["base"] * d["rc_A"] / 10, 1), n(100 * d["wall_contact"], 1) + " %",
                         "%s / %s / %s" % (n(100 * d["soap_at_drop"], 0), n(100 * d["soap_at_wall"], 0), n(100 * d["soap_free"], 0)) if "n_soap" in d else "–"])
            if w == "EtOH":
                # once the drop has left the surface there is no contact angle: drawn as 180 degrees from then on
                gone = next((j for j, x in enumerate(d["series"]) if x["wall_contact"] < 0.002), len(d["series"])) if off else len(d["series"])
                ser.append(dict(pts=thin([(x["t_us"], 180.0 if j >= gone else x["theta"]) for j, x in enumerate(d["series"])]), c=ORDER[i]))
                keyrow.append((ORDER[i], sl))
            if has(f"x5/{w}_{s}"):
                items.append(dict(key=f"{w}_{s}", label=f"{wl.split(' (')[0]} · {sl}", file=f"x5/{w}_{s}", note="Tropfen hat sich abgelöst" if off else "Kontaktwinkel durch das Öl %s°" % n(d["theta"], 0)))
    body = P.key(keyrow) + '<div class="two">' + P.fig("x5-t", "Kontaktwinkel auf der polaren Oberfläche") + "<div>" + T.NOTE.get(5, "") + "</div></div>"
    body += P.table(["Oberfläche", "Flüssigkeit", "Kontaktwinkel durch das Öl", "Höhe in nm", "Auflageradius in nm", "Öl an der Oberfläche", "Fettsäure: am Tropfen / an der freien Oberfläche / im Wasser, %"], rows, num_cols=(2, 3, 4, 5))
    body += '<p class="cap">%s</p>' % T.CAP[5]
    js = P.chart_js("x5-t", ser, "Zeit in µs", "Grad", y=[0, 180], yt=[0, 45, 90, 135, 180]) if ser else ""
    st = P.stage("v5", "Öltropfen auf einer Oberfläche", items, [2, (3, "Kette der Fettsäure"), (8, "–COOH"), (9, "–COO⁻"), 16, 20], T.STAGE[5], hide=(HIDE_CH, HIDE_HD, HIDE_ION), opts=dict(slab=3.0))
    return section(5, body, st, js)


# ------------------------------------------------------------------------------------------ 6
def sec6():
    rows, ser, items = [], [], []
    nm = lambda d, v: n(v * d["rc_A"] / 10, 1)
    keys = [("fus2_CaW", "Ca²⁺", "DMPS-Fläche"), ("fus2_NaW", "Na⁺", "DMPS-Fläche"), ("fus_CaW", "Ca²⁺", "DMPC-Fläche"), ("fus_NaW", "Na⁺", "DMPC-Fläche")]
    for i, (k, lab, build) in enumerate(keys):
        d = X(f"runs/x6/{k}")
        if not d:
            continue
        rows.append([lab, build, "%s → %s" % (nm(d, d["gap_start"]), nm(d, d["gap"])), n(100 * d["cat_bound"], 0) + " %", n(d["bridge"], 0), n(d["tail_contact"], 0),
                     n(d["aspect_end"], 2), n(100 * d["cargo_out_end"] / d["n_cargo"], 0) + " %"])
        ser.append(dict(pts=thin([(x["t_us"], x["gap"] * d["rc_A"] / 10) for x in d["series"]]), c=ORDER[i % 2], dash="fus2" not in k))
        f = k.replace("fus2_", "b_").replace("fus_", "")
        if has(f"x6/{f}"):
            items.append(dict(key=f, label=f"{lab} · gebaut mit {build}", file=f"x6/{f}", note="Abstand der Oberflächen am Ende %s nm, %s brückende Kationen" % (nm(d, d["gap"]), n(d["bridge"], 0))))
    body = P.key([(ORDER[0], "Ca²⁺"), (ORDER[1], "Na⁺"), (C["grey"], "erster Aufbau mit der Fläche von DMPC", "d")])
    body += '<div class="two">' + P.fig("x6-c", "Abstand der Oberflächen von Vesikel und Membran") + "<div>" + T.NOTE.get(6, "") + "</div></div>"
    body += P.table(["Gegenion", "Aufbau", "Abstand der Oberflächen in nm", "Kationen an einem Kopf", "brückende Kationen", "Ketten-Kontakte", "Achsenverhältnis am Ende",
                     "Füllung außerhalb am Ende"], rows, num_cols=(2, 3, 4, 5, 6, 7))
    body += '<p class="cap">%s</p>' % T.CAP[6]
    js = P.chart_js("x6-c", ser, "Zeit in µs", "nm") if ser else ""
    st = P.stage("v6", "DMPS-Vesikel unter einer DMPS-Membran", items, [(1, "Kette, Membran"), 4, 8, 9, (10, "Ammonium"), (16, "Ca²⁺ oder Na⁺ (hydratisiert)"), 28], T.STAGE[6],
                 hide=(HIDE_CH, HIDE_HD, HIDE_ION, (8, "Füllung")), bar_nm=10)
    return section(6, body, st, js)


# ------------------------------------------------------------------------------------------ 7
def sec7():
    body = P.table(["Baustein", "Herkunft des Profils", "a gegen Wasser", "a gegen Ethan (Kette)", "a gegen Methanol"], T.X7_ROWS, num_cols=(2, 3, 4))
    body += '<p class="cap">%s</p>' % T.CAP[7] + T.NOTE.get(7, "")
    return section(7, body)


# ------------------------------------------------------------------------------------------ 8
def area_of(log):
    """Tension-free area per lipid in A^2 from the log of a membrane run."""
    v = [float(l.split("=")[1].split("A^2")[0]) for l in open(log, errors="ignore") if l.startswith("area per lipid")]
    return v[-1] if v else None


def sec8():
    body = P.table(["Lücke", "Ursache im Rechenweg", "Änderung", "Grundlage"], T.X8_CAUSES)
    body += '<p class="cap">%s</p>' % T.CAP[8]
    A = lambda k: n(area_of(f"runs/x7/log_{k}.txt"), 1)
    o50b, n50b, o50r, n50r = X("runs/x1/ol_brick_f050"), X("runs/x7/c07_ol_f050"), X("runs/x1/ol_random_f050"), X("runs/x7/c07_ol_random_f050")
    r1o, r1n, r2o, r2n = X("runs/x4/c12eo6_r1"), X("runs/x7/c07_c12eo6_r1"), X("runs/x4/c12eo6_r2"), X("runs/x7/c07_c12eo6_r2")
    agg = lambda d: "%d Aggregate, %s %% der COOH-Gruppen ohne Wasser" % (d["n_agg"], n(100 * d["HAc_buried"], 0))
    rows = [["Basis", "Fläche je Lipid, DMPC spannungsfrei", "62,9 Å²", A("c07_dmpc") + " Å²", "60,6 Å²"],
            ["Ether", "ln γ∞ von vier Ethern in Wasser, mittlere Abweichung", "+1,42", "+0,82", "0"],
            ["Ether", "C12E6 in DMPC, 1 je Lipid: Fläche je Molekül", n(r1o["area_per_molecule_A2"], 1) + " Å²", n(r1n["area_per_molecule_A2"], 1) + " Å²", "–"],
            ["Ether", "C12E6 in DMPC, 2 je Lipid: Fläche je Molekül", n(r2o["area_per_molecule_A2"], 1) + " Å²", n(r2n["area_per_molecule_A2"], 1) + " Å²", "–"],
            ["Ether", "… Dicke der Kettenschicht", "7,2 nm", "2,5 nm", "–"],
            ["Säure", "Ölsäure, 50 % geladen, Start als Doppelschicht-Stück", agg(o50b), agg(n50b), "Doppelschicht, Vesikel"],
            ["Säure", "… Start verteilt", agg(o50r), agg(n50r), "Doppelschicht, Vesikel"],
            ["PS-Kopf", "Fläche je Lipid, DMPS mit Na⁺", "80,3 Å²", "%s Å² · neu abgebildet %s Å²" % (A("c07_dmps_NaW"), A("c07_dmpsz_NaW")), "unter der von PC"],
            ["PS-Kopf", "Fläche je Lipid, DMPS mit Ca²⁺", "75,3 Å²", "%s Å² · neu abgebildet %s Å²" % (A("c07_dmps_CaW"), A("c07_dmpsz_CaW")), "unter der von PC"]]
    body += "<h3>Vorher und nachher</h3>" + P.table(["Lücke", "Größe", "AA_C04 / AA_C06", "AA_C07", "Messung"], rows)
    body += '<p class="cap">%s</p>' % T.CAP8B
    body += "<h3>Ether in Wasser gegen die Messung</h3>" + P.table(["Ether", "Temperatur", "ohne Dispersionsterm", "mit Dispersionsterm", "gemessen"], T.X8_ETHERS, num_cols=(1, 2, 3, 4))
    body += '<p class="cap">%s</p>' % T.CAP8C
    nm = lambda d, v: n(v * d["rc_A"] / 10, 1)
    # second look: tests that put the question properly
    s50, s50o, m100 = X("runs/x7/t_ol_050"), X("runs/x7/t_ol_050_c04"), X("runs/x7/t_ol_100")
    trow = [["Fettsäure", "ungeladen", "AA_C07", "Ölschicht, keine Doppelschicht", "–", "–"],
            ["Fettsäure", "50 % geladen", "AA_C07", "geschlossene Doppelschicht", A("t_ol_050"), n(100 * s50["HAc_buried"], 0) + " %"],
            ["Fettsäure", "50 % geladen", "AA_C04", "geschlossene Doppelschicht", A("t_ol_050_c04"), n(100 * s50o["HAc_buried"], 0) + " %"],
            ["Fettsäure", "100 % geladen", "AA_C07", "zerfällt in %d Mizellen" % m100["n_agg"], "–", "–"],
            ["DMPS, Serin als ein Bead", "Na⁺, ohne Salz", "AA_C07", "Doppelschicht", A("c07_dmpsz_NaW"), "–"],
            ["DMPS, Serin als ein Bead", "Na⁺, 150 mM NaCl", "AA_C07", "Doppelschicht", A("t_dmpsz_Na150"), "–"],
            ["DMPS, Serin als ein Bead", "Ca²⁺, ohne Salz", "AA_C07", "Doppelschicht", A("c07_dmpsz_CaW"), "–"],
            ["DMPS, Serin als ein Bead", "Ca²⁺, 50 mM CaCl₂", "AA_C07", "Doppelschicht", A("t_dmpsz_Ca50"), "–"],
            ["DMPE", "–", "AA_C07", "Doppelschicht", A("t_dmpe"), "–"],
            ["DMPC", "–", "AA_C07", "Doppelschicht", A("c07_dmpc"), "–"]]
    body += "<h3>Nachgeprüft mit Versuchen, die die Frage besser stellen</h3>" + P.table(["System", "Bedingung", "Satz", "Form nach 10 µs", "Fläche je Molekül in Å²", "COOH ohne Wasser"], trow, num_cols=(4, 5))
    body += '<p class="cap">%s</p>' % T.CAP8D
    frow, items = [], []
    for k, lab in (("CaW", "Ca²⁺"), ("NaW", "Na⁺"), ("Ca50", "Ca²⁺ und 50 mM CaCl₂")):
        for run, what in ((f"runs/x6/fus2_{k}", "AA_C04, Kopf wie in der Arbeit"), (f"runs/x7/c07_fusz_{k}", "AA_C07, Serin als ein Bead"),
                          (f"runs/x7/t_fus_{k}", "AA_C07, Serin als ein Bead, Lipide anfangs festgehalten")):
            d = X(run)
            if d:
                frow.append([lab, what, "%s → %s" % (nm(d, d["gap_start"]), nm(d, d["gap"])), n(100 * d["cat_bound"], 0) + " %", n(d["bridge"], 0), n(d["tail_contact"], 0),
                             n(d["aspect_end"], 2), n(100 * d["cargo_out_end"] / d["n_cargo"], 0) + " %"])
    if frow:
        body += "<h3>Vesikel unter der Membran</h3>" + '<p class="cap" style="margin-bottom:8px">%s</p>' % T.CAP8E + P.table(["Gegenion", "Satz und Kopf", "Abstand der Oberflächen in nm", "Kationen an einem Kopf", "brückende Kationen", "Ketten-Kontakte",
                                                               "Achsenverhältnis am Ende", "Füllung außerhalb am Ende"], frow, num_cols=(2, 3, 4, 5, 6, 7))
    body += T.NOTE[8]
    for key, lab, note in T.X8_ITEMS:
        if has("x7/" + key):
            items.append(dict(key=key, label=lab, file="x7/" + key, note=note))
    st = P.stage("v8", "Die Läufe mit dem neuen Satz AA_C07", items, [(1, "Kette"), (3, "Kette des Tensids"), (4, "Kette, Vesikel"), 8, 9, 10, (16, "Ca²⁺ oder Na⁺ (hydratisiert)"), 28], T.STAGE[8],
                 hide=(HIDE_CH, HIDE_HD, HIDE_ION, (8, "Füllung")), opts=dict(slabDefault=False)) if items else None
    return section(8, body, st)


def main():
    sections = [sec1(), sec2(), sec3(), sec4(), sec5(), sec6(), sec7(), sec8()]
    head = dict(title=T.TITLE, search=T.SEARCH, h1=T.H1, lede=T.LEDE, kpis=T.KPIS, jump=[("plan", "Übersicht")] + [("x%d" % k, T.JUMP[k]) for k in range(1, 9)])
    html = P.page(head, T.PLAN, sections, T.FOOTER)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8", newline="\n").write(html)
    files = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(OUT, "data")) for f in fs]
    print("wrote %s/index.html (%d kB), data %.1f MB in %d files" % (OUT, len(html) // 1024, sum(os.path.getsize(f) for f in files) / 1e6, len(files)))


if __name__ == "__main__":
    main()
