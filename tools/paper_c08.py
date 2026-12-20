"""The thirteen experiments of the thesis with the revised model, read by one set of rules for the
original repulsions AA_V01 (runs/m2 to runs/m5) and for the particle set AA_C08 (runs/p, started
by runs/run_p.sh). Writes thesis2/p_results.json and prints a digest.

usage: python tools/paper_c08.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import export_method2 as M  # noqa: E402  (fusion, insulin_runs, insulin_mix, morph)

P = "runs/p"
KINDS = ("dmpc", "er", "mito", "plasma")


def js(f):
    return json.load(open(f)) if os.path.exists(f) else None


def summary(run):
    s = js(os.path.join(run, "summary.json"))
    if not s or "area_per_lipid_leaflet_A2" not in s:
        return None
    return dict(area=s["area_per_lipid_leaflet_A2"], hyd=s["hydrophobic_thickness_A"], tot=s["total_thickness_A"], hh=s["head_head_A"], flips=s["flipflop_other_leaflet"], steps=s["steps"])


def morph(run):
    m = M.morph(run)
    if not m:
        return None
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in m.items()}


def kalata(run):
    f = os.path.join(run, "kalata_A.csv")
    j = js(os.path.join(run, "kalata_A.json"))
    if not j or not os.path.exists(f):
        return None
    rows = list(csv.DictReader(open(f)))
    mean = lambda k, sel: float(np.mean([float(r[k]) for r in sel]))  # noqa: E731
    return dict(n=j["n_kb1"], lipids=j["n_lipids"], amp_end=mean("amp_A", rows[-20:]), amp_start=mean("amp_A", rows[1:6]), far_end=mean("far", rows[-20:]), ads_end=mean("adsorbed", rows[-20:]),
                pore_end=mean("pore_nm", rows[-10:]), pore_max=float(max(float(r["pore_nm"]) for r in rows)), extracted=mean("extracted", rows[-20:]))


def lumen_end(run):
    """Share of the cargo still inside the vesicle at the end (table of tools/vesicle_analysis.py)."""
    import re
    v = [int(m.group(1)) for m in (re.search(r"lumen\s+(\d+)", ln) for ln in open(os.path.join(run, "analysis.txt"))) if m]
    return v[-1] / 45000 if v else None


def protein(f):
    j = js(f)
    if not j:
        return None
    st, cr = j["stats"], j["crystal"]
    pairs = [k for k in ("d12", "d13", "d14", "d23", "d24", "d34") if k in st and k in cr]
    out = dict(rg=st["rg"]["med"], sd=st["rg"]["sd"], bb=st["rg_bb"]["med"], rg0=cr["rg"], bb0=cr["rg_bb"])
    if pairs:
        out["shift"] = float(np.mean([abs(st[k]["med"] - cr[k]) for k in pairs]))
        out["worst"] = float(max(abs(st[k]["med"] - cr[k]) for k in pairs))
    return out


def cam(pattern):
    """pattern with {k}: calmodulin runs of all seeds for one force constant."""
    rows = []
    for k in (0, 0.01, 0.1, 1, 2, 3, 4, 5, 10):
        v = [x for x in (protein(f) for f in sorted(glob.glob(pattern.format(k=k)))) if x]
        if v:
            rows.append(dict(k=k, n=len(v), rg=float(np.mean([x["rg"] for x in v])), rg_min=min(x["rg"] for x in v), rg_max=max(x["rg"] for x in v), bb=float(np.mean([x["bb"] for x in v])),
                             rg0=v[0]["rg0"], bb0=v[0]["bb0"]))
    return rows


def zn_end(run):
    fa, f = os.path.join(run, "zn_A.json"), os.path.join(run, "zn.json")
    j = js(fa) or js(f)
    return j["end"] if j else None


def layer(run):
    j = js(os.path.join(run, "layer.json"))
    return j["states"][-1] if j else None


def zn(fmt):
    """fmt with {r}: folder of the run r (his6, mix_Phe ...)."""
    out = {}
    for n in (6, 8, 10):
        e = zn_end(fmt.format(r="his%d" % n))
        if e:
            out["his%d" % n] = dict(zone=e.get("zone_His%d" % n), contact=e.get("contact_His%d" % n), cluster=e.get("cluster"), largest=e.get("largest"), layer=layer(fmt.format(r="his%d" % n)))
    for p in ("Phe", "Ala", "Leu", "Ile", "Pro", "Trp"):
        e = zn_end(fmt.format(r="mix_" + p))
        if e:
            out["mix_" + p] = dict(his=e.get("contact_His"), partner=e.get("contact_" + p), his_zone=e.get("zone_His"), partner_zone=e.get("zone_" + p), layer=layer(fmt.format(r="mix_" + p)))
    return out


def insulin(fmt):
    """fmt with {k}: glob of the protein_A.json files of kind k (wt, his6, his8, mix)."""
    out = {}
    for k in ("wt", "his6", "his8"):
        runs = M.insulin_runs(fmt.format(k=k))
        if runs:
            out[k] = dict(n=len(runs), stay=sum(r["stay"] for r in runs), frac=float(np.mean([r["frac"] for r in runs])), im=float(np.mean([r["im"] for r in runs])),
                          im_bound=[r["im_bound"] for r in runs], empty=[r["layer"]["empty"] if r["layer"] else None for r in runs])
    mix = M.insulin_mix(fmt.format(k="mix"))
    if mix["runs"]:
        out["mix"] = dict(his=mix["his"], wt=mix["wt"], im_his=float(np.mean(mix["im"]["his"])), im_wt=float(np.mean(mix["im"]["wt"])))
    return out


def surf(fmt):
    rows = []
    for x in (6, 12, 16):
        for n in (400, 1000, 1500, 2000, 2500, 3000):
            j = js(os.path.join(fmt.format(x=x, n=n), "surf.json"))
            if j:
                kt_mn = 1.380649e-23 * 298.0 / (j["rc"] * 1e-10) ** 2 * 1e3
                rows.append(dict(x=x, n=n, gamma=j["gamma_raw"] * kt_mn, sem=j["gamma_sem"] * kt_mn, coverage=j["coverage"], in_micelles=j["in_micelles"], detached=j["detached"], micelles=j["micelles"],
                                 tail_fwhm_nm=j["tail_fwhm_nm"]))
    w = fmt.format(x=12, n=0)
    f = os.path.join(w, "observables.csv")
    water = None
    if os.path.exists(f):
        rows_w = list(csv.DictReader(open(f)))
        rows_w = rows_w[len(rows_w) // 2:]
        rc = js(os.path.join(w, "meta.json"))["rc_angstrom"]
        g = np.array([0.5 * float(r["lz"]) * (float(r["p_zz"]) - float(r["p_lat"])) for r in rows_w])
        water = float(g.mean()) * 1.380649e-23 * 298.0 / (rc * 1e-10) ** 2 * 1e3
    return dict(rows=rows, water=water)


def ions(runs):
    """Mean over the second half of the run: share of the cations with an anion within r_c, radius of
    gyration of the original pairs, from the output of tools/ions_analysis.py (one entry per run)."""
    out = {}
    for name, (f, labels) in runs.items():
        j = js(f)
        for lab, r in zip(labels, j or []):
            h = len(r["paired"]) // 2
            out[name + ":" + lab] = dict(c_eff=r["c_eff"], paired=float(np.mean(r["paired"][h:])), rg_A=float(np.mean(r["rg_A"][h:])), cluster=float(np.mean(r["cluster"][h:])), step_ps=1000 * r["step_ns"])
    return out


def collect(tag):
    v = tag == "v01"
    X = {}
    d3 = "runs/m3" if v else P
    X["series"] = {n: summary("%s/dmpc_%d" % (d3, n)) for n in (1600, 1800, 2000, 2200, 2400)}
    X["mic"] = {"%s_%d" % (k, n): morph("%s/mic_%s_%d" % (d3, k, n)) for k in KINDS for n in (1200, 1000, 800, 600, 400)}
    X["ves"] = {"%s_%s" % (k, s): morph("%s/ves_%s_%s" % (d3, k, s)) for k in KINDS for s in ("brick", "random")}
    X["fus"] = {k: M.fusion("%s/fus_%s" % (d3, k)) for k in ("fixed", "fixed_s2", "long", "free", "g15", "g2", "stretch_s1", "stretch_s2")}
    if not v:       # supplement runs/run_p2.sh: two stretches between the thesis box and the stretch runs; the stretch runs without the Born term
        X["fus"].update({k: M.fusion("%s/fus_%s" % (d3, k)) for k in ("mid3750_s1", "mid3750_s2", "mid3650_s1", "mid3650_s2", "noborn_s1", "noborn_s2") if os.path.exists("%s/fus_%s/p_done" % (d3, k))})
    for r in X["fus"].values():     # nominal area per lipid of the flat membrane and its strain against the tension-free bilayer of the set
        if r:
            r["area_A2"] = r["area_rc"] * r["rc"] ** 2
            r["strain"] = 100 * (r["area_A2"] / (61.6 if v else 59.4) - 1)
            r["lumen"] = lumen_end("%s/fus_%s" % (d3, [k for k, q in X["fus"].items() if q is r][0]))
    X["kb1"] = {str(n): kalata("%s/kalata_%s" % (d3, n)) for n in (24, 144, 264, 350, "pore")}
    X["cam"] = cam("runs/m3/prot/cam_k{k}_s*/protein.json" if v else P + "/cam_k{k}_s*/protein.json")
    X["hb"] = dict(free=protein(("runs/m3/prot/hb" if v else P + "/hb") + "/protein.json"), inter8=protein(("runs/m5/prot/hb_c8" if v else P + "/hb_inter8") + "/protein.json"))
    X["zn_anch"] = zn("runs/m4/zn_{r}" if v else P + "/zn_anch_{r}")
    X["zn_film"] = zn("runs/m3/zn_{r}" if v else P + "/zn_film_{r}")
    X["ins"] = insulin("runs/m4/prot/insh_{k}_s*/protein_A.json" if v else P + "/ins_{k}_s*/protein_A.json")
    X["surf"] = surf("runs/m5/surf_c{x}_{n}" if v else P + "/surf_c{x}_{n}")
    return X


def digest(X):
    def f(x, nd=1):
        return "-" if x is None else ("%." + str(nd) + "f") % x
    for tag in ("v01", "c08"):
        D = X[tag]
        print("==== " + tag)
        for n, s in D["series"].items():
            if s:
                print("  DMPC %s: area %s, hydrophobic %s, total %s, head-head %s, flips %d" % (n, f(s["area"]), f(s["hyd"]), f(s["tot"]), f(s["hh"]), s["flips"]))
        for k, m in D["mic"].items():
            if m:
                print("  mic %-12s %d aggregates, largest %d (%s); %s" % (k, m["n_agg"], m["largest"], m["largest_kind"], m["kinds"][:70]))
        for k, m in D["ves"].items():
            if m:
                print("  ves %-14s %d aggregates, largest %d (%s), water inside %s; liposomes %d" % (k, m["n_agg"], m["largest"], m["largest_kind"], m["cav_total"], m["n_liposome"]))
        for k, r in D["fus"].items():
            if r:
                print("  fus %-11s area %s A2 (strain %s %%), pore at %s, half at %s, across %s %%, in the vesicle %s %%, steps %d, contact %s at %s, tension %s mN/m, box %s -> %s nm" % (
                    k, f(r["area_A2"]), f(r["strain"], 0), r["t_pore"], r["t_half"], f(100 * r["trans"], 0), f(100 * r["lumen"], 0), r["steps"], r["contact"], r["t_contact"], f(r["gamma"]),
                    f(r["lx0"], 2), f(r["lx1"], 2)))
        for k, r in D["kb1"].items():
            if r:
                print("  kb1 %-5s amp start %s end %s A, adsorbed %s, far %s, extracted %s, pore end %s max %s nm" % (
                    k, f(r["amp_start"]), f(r["amp_end"]), f(r["ads_end"], 2), f(r["far_end"], 2), f(r["extracted"], 2), f(r["pore_end"]), f(r["pore_max"])))
        for r in D["cam"]:
            print("  cam k=%-5s Rg %s (%s-%s, %d runs), backbone %s; crystal %s / %s" % (r["k"], f(r["rg"], 2), f(r["rg_min"], 2), f(r["rg_max"], 2), r["n"], f(r["bb"], 2), f(r["rg0"], 2), f(r["bb0"], 2)))
        for k, r in D["hb"].items():
            if r:
                print("  hb %-7s Rg %s +- %s, backbone %s (crystal %s / %s), subunit shift %s, worst %s" % (k, f(r["rg"], 2), f(r["sd"], 2), f(r["bb"], 2), f(r["rg0"], 2), f(r["bb0"], 2), f(r.get("shift"), 2), f(r.get("worst"), 2)))
        for part in ("zn_anch", "zn_film"):
            for k, r in D[part].items():
                lay = r["layer"]
                if k.startswith("his"):
                    print("  %s %-8s zone %s contact %s, cluster %s, largest %s, empty cells %s" % (part, k, f(r["zone"], 3), f(r["contact"], 3), f(r["cluster"]), f(r["largest"]), lay["empty"] if lay else "-"))
                else:
                    print("  %s %-8s His contact %s zone %s, partner contact %s zone %s" % (part, k, f(r["his"], 3), f(r["his_zone"], 3), f(r["partner"], 3), f(r["partner_zone"], 3)))
        for k, r in D["ins"].items():
            if k == "mix":
                print("  ins mix: His8 stay %s, wild type stay %s; imidazole %s / %s" % (r["his"], r["wt"], f(r["im_his"]), f(r["im_wt"])))
            else:
                print("  ins %-5s stay %d of %d, in contact %s, imidazole at ZnAc %s, empty cells %s" % (k, r["stay"], r["n"], f(r["frac"], 2), f(r["im"]), r["empty"]))
        s = D["surf"]
        print("  surf water %s mN/m" % f(s["water"]))
        for r in s["rows"]:
            print("  surf C%dE6 n=%d: %s +- %s mN/m, coverage %s /nm2, in micelles %s, detached %s, tail layer %s nm" % (
                r["x"], r["n"], f(r["gamma"]), f(r["sem"]), f(r["coverage"], 2), f(r["in_micelles"], 2), f(r["detached"], 2), f(r["tail_fwhm_nm"], 2)))
    for k, r in X.get("ions", {}).items():
        print("  ions %s: paired %.3f, Rg %.1f A, cluster %.2f, step %.1f ps" % (k, r["paired"], r["rg_A"], r["cluster"], r["step_ps"]))
    for k, r in X.get("ctl", {}).items():
        print("  ctl %s: %s" % (k, r))


def main():
    X = dict(v01=collect("v01"), c08=collect("c08"))
    X["ions"] = ions(dict(v01=("runs/m3/ions_pairs.json", ["dt 0.04", "no charge"]), c08=(P + "/ions_pairs.json", ["dt 0.04", "dt 0.01", "no charge"])))
    ctl = {}
    for e in (78, 8):
        v = [x for x in (protein(f) for f in sorted(glob.glob(P + "/ctl_cam_eps%d_s*/protein.json" % e))) if x]
        if v:
            ctl["cam_eps%d" % e] = dict(rg=float(np.mean([x["rg"] for x in v])), bb=float(np.mean([x["bb"] for x in v])), n=len(v))
    for k in ("eps78", "eps8", "znw"):
        e = zn_end(P + "/ctl_zn_his8_" + k)
        if e:
            ctl["zn_his8_" + k] = dict(zone=e.get("zone_His8"), contact=e.get("contact_His8"))
    X["ctl"] = ctl
    os.makedirs("thesis2", exist_ok=True)
    json.dump(X, open("thesis2/p_results.json", "w", encoding="utf-8"), indent=1)
    digest(X)


if __name__ == "__main__":
    main()
