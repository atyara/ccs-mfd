"""Tables, figures and record of the paper section "Three open points built into the engine"
(paper/sections/06d_built.tex): calcium anchored on association constants, the local permittivity in
the long-range sum, chain geometry and an ordered phase.

usage: MFD_LANG=en python tools/paper_built.py [ca] [eps] [chain]      (from the project root; all parts by default)

Reads runs/ca, runs/eps, runs/chain and runs/chk (analysed first where the record of a run is missing:
tools/ion_assoc.py, tools/ca_binding.py, tools/ca_gap.py, tools/x_analysis.py imbalance, tools/chain_order.py),
writes paper/tables/b_*.tex, paper/fig/b_*.pdf|png and thesis2/built.json.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_figs as F  # noqa: E402
from f_figs import plt, K, CM  # noqa: E402
import paper_tables as PT  # noqa: E402
import ca_binding as CB  # noqa: E402
import eps_capacitance as EC  # noqa: E402
import chain_table as CT  # noqa: E402

CA, EPS, CH, CHK = "runs/ca", "runs/eps", "runs/chain", "runs/chk"
RECORD = "thesis2/built.json"
E = 1.602176634e-19


def have(run, name="summary.json"):
    return os.path.exists(os.path.join(run, name))


def tool(*args):
    subprocess.run([sys.executable] + list(args), check=True, stdout=subprocess.DEVNULL)


# ---------------------------------------------------------------- calcium

MEASURED_K = {("CaW", "DMPN"): (1.34, 0.06, "kutus2022"), ("CaW", "HAcN"): (1.18, None, "nist46"),
              ("NaW", "DMPN"): (-0.11, 0.08, "kutus2022"), ("NaW", "HAcN"): (-0.18, None, "nist46")}
PAIR_LABEL = {("CaW", "DMPN"): "Ca$^{2+}$ + dimethyl phosphate$^-$", ("CaW", "HAcN"): "Ca$^{2+}$ + acetate$^-$",
              ("NaW", "DMPN"): "Na$^{+}$ + dimethyl phosphate$^-$", ("NaW", "HAcN"): "Na$^{+}$ + acetate$^-$"}
A_WATER = {"DMPN": 9.89, "HAcN": 4.67}          # repulsion of the anion bead against water in AA_C08_v68.8 (310 K file)


def log_k(run, radius=1.0):
    p = os.path.join(run, "assoc.json")
    if not os.path.exists(p):
        tool("tools/ion_assoc.py", run)
    d = json.load(open(p, encoding="utf-8"))
    r = next(x for x in d["radii"] if abs(x["R_rc"] - radius) < 1e-6)
    return dict(run=run, log_k0=r["log_K0"], err=r["log_K0_err"], bound=r["bound_fraction"], c_mM=1000 * d["c_cation_M"])


def anchored_values():
    out = {}
    for ln in open("data/ion_pairs_ca.txt", encoding="utf-8"):
        s = ln.split("#")[0].split()
        if len(s) == 3:
            out[(s[0], s[1])] = float(s[2])
    return out


def mid_plane_maps(panels, name):
    """Chain beads in the plane between two bilayers, seen along the normal: one panel for each (run, step, label).
    The plane is the minimum of the chain density between the two bilayers, the layer 1.5 r_c thick."""
    from export_rest import Run
    from x_snaps import codes
    fig, axs = plt.subplots(1, len(panels), figsize=(15.5 * CM, 15.5 * CM / len(panels) + 0.75 * CM))
    out, cache, im = [], {}, None
    for ax, (run, step, lab) in zip(axs, panels):
        if run not in cache:
            r = Run(run)
            cache[run] = (r, codes(r) == 1)
        r, hyd = cache[run]
        f = int(np.argmin(abs(r.steps - step)))
        P, box = r.frame(f)
        z = P[hyd, 2] % box[2]
        h, e = np.histogram(z, np.arange(0, box[2] + 0.5, 0.5))
        c = 0.5 * (e[1:] + e[:-1])
        m = np.median(z)
        between = (c > np.median(z[z < m])) & (c < np.median(z[z > m]))
        zmin = c[between][np.argmin(h[between])]
        mid = np.abs(z - zmin) < 0.75
        n = int(round(box[0]))
        H = np.histogram2d(P[hyd, 0][mid] % box[0], P[hyd, 1][mid] % box[1], bins=n, range=((0, box[0]), (0, box[1])))[0] / (1.5 * (box[0] / n) * (box[1] / n))
        L = box[0] * r.rc * 0.1
        im = ax.imshow(H.T, origin="lower", extent=(0, L, 0, box[1] * r.rc * 0.1), cmap="Greens", vmin=0, vmax=3.0, interpolation="nearest")
        ax.set_title("%s\n%.1f µs" % (lab, r.t_us(f)), fontsize=6.5, pad=2, fontweight="normal", loc="left")
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10] if ax is axs[0] else [])
        ax.tick_params(labelsize=6.5, length=2)
        ax.set_xlabel("x / nm", fontsize=7, labelpad=1)
        out.append(dict(run=run, step=int(r.steps[f]), t_us=r.t_us(f), chain_beads_in_plane=int(mid.sum()), cells_above_1=float((H > 1.0).mean())))
    axs[0].set_ylabel("y / nm", fontsize=7, labelpad=1)
    fig.subplots_adjust(left=0.055, right=0.915, bottom=0.2, top=0.82, wspace=0.08)
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.2, 0.012, 0.62]))
    cb.set_label("chain beads / $r_{\\mathrm{c}}^{3}$", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5, length=2)
    F.save(fig, name)
    plt.close(fig)
    return out


def calcium():
    rec = {}
    anch = anchored_values()
    rows, assoc = [], {}
    for cat, an in (("CaW", "DMPN"), ("CaW", "HAcN"), ("NaW", "DMPN"), ("NaW", "HAcN")):
        ion = cat[:2]
        base = log_k("%s/base_%s_%s" % (CA, ion, an))
        m, me, cite = MEASURED_K[(cat, an)]
        a = dict(pair="%s-%s" % (cat, an), measured=m, measured_err=me, a_water=A_WATER[an], base=base)
        meas = ("%.2f" % m if me is None else "$%.2f\\pm%.2f$" % (m, me)).replace("$-", "$-") + "~\\cite{%s}" % cite
        if m < 0 and me is None:
            meas = "$-$%.2f~\\cite{%s}" % (-m, cite)
        elif m < 0:
            meas = "$-%.2f\\pm%.2f$~\\cite{%s}" % (-m, me, cite)
        row = [PAIR_LABEL[(cat, an)], meas, "%.2f" % A_WATER[an], "%.2f" % base["log_k0"]]
        if (cat, an) in anch:
            fit = [log_k("%s/fit_%s_%s_s%d" % (CA, ion, an, s)) for s in (1, 2)]
            eps = log_k("%s/eps_fit_%s_%s" % (CA, ion, an))
            a.update(a_anchored=anch[(cat, an)], fit=fit, fit_eps=eps)
            row += ["%.1f" % anch[(cat, an)], ", ".join("%.2f" % f["log_k0"] for f in fit), "%.2f" % eps["log_k0"]]
        else:
            row += ["--", "--", "--"]
        if have("%s/eps_base_%s_%s" % (CA, ion, an), "meta.json"):
            a["base_eps"] = log_k("%s/eps_base_%s_%s" % (CA, ion, an))
        assoc[a["pair"]] = a
        rows.append(row)
    PT.write("b_assoc", "llrrrrr", ["pair", "measured", "$a$ (set)", "model", "$a$ (anchored)", "model", "model, local $\\varepsilon$"], rows)
    rec["association"] = assoc
    rec["dilution"] = [log_k("%s/fit_Ca_DMPN_n%d" % (CA, n)) for n in (20, 180) if have("%s/fit_Ca_DMPN_n%d" % (CA, n), "meta.json")]
    rec["sodium_scan"] = {a: log_k("%s/scan_Na_DMPN_a%d" % (CA, a)) for a in (30, 40) if have("%s/scan_Na_DMPN_a%d" % (CA, a), "meta.json")}
    rec["calcium_scan"] = {"%s_a%d" % (an, a): log_k("%s/scan_Ca_%s_a%d" % (CA, an, a)) for an in ("DMPN", "HAcN") for a in (5, 0, -5, -10, -15)
                           if have("%s/scan_Ca_%s_a%d" % (CA, an, a), "meta.json")}

    # flat membranes read like the zeta-potential measurement
    k_meas = {"NaW": 0.6, "CaW": 12.0}
    rows, mem = [], {}
    for key, run, lab in (("Na", "runs/f6/dmps_NaW", "Na$^+$"), ("Ca_set", "runs/f6/dmps_CaW", "Ca$^{2+}$, set"), ("Ca_anchored", CA + "/mem_dmpsz_Ca_new", "Ca$^{2+}$, anchored")):
        if not have(run, "binding.json"):
            tool("tools/ca_binding.py", run)
        d = json.load(open(os.path.join(run, "binding.json"), encoding="utf-8"))
        cat = d["cation"]
        z = 2 if cat == "CaW" else 1
        th, rest, b = CB.stern(d["area_per_lipid_A2"], d["bjerrum_nm"], z, k_meas[cat], d["c_mid_cation_M"])
        r = d["residual"]
        reach = next((x for x, y in zip(r["d_nm"], r["per_lipid"]) if x >= 0 and y <= rest), None)
        pl = {round(p["d_nm"], 1): p for p in d["planes"]}
        mem[key] = dict(run=run, area_A2=d["area_per_lipid_A2"], contact=d["contact_fraction"], phosphates=d["phosphates_per_bound_ion"], c_mid_mM=1000 * d["c_mid_cation_M"],
                        gouy_chapman_nm=b, sigma0=pl[0.0]["sigma_per_lipid"], sigma03=pl[0.3]["sigma_per_lipid"], sigma08=pl[0.8]["sigma_per_lipid"], stern_rest=rest,
                        reach_nm=reach, K03=pl[0.3]["K_per_M"], K08=pl[0.8]["K_per_M"], K_measured=k_meas[cat])
        x = mem[key]
        rows.append([lab, PT.n(x["area_A2"], 1), "%.0f" % (100 * x["contact"]), PT.n(x["phosphates"], 2), PT.n(x["c_mid_mM"], 1), PT.n(b, 3), PT.n(x["sigma0"], 2), PT.n(x["sigma03"], 2),
                     PT.n(x["sigma08"], 2), PT.n(rest, 2), PT.n(reach, 2), "%.1f--%.1f" % (x["K03"], x["K08"]), PT.n(k_meas[cat], 1)])
    PT.write("b_binding", "lrrrrrrrrrrrr", ["ion", "$A$", "contact", "$n_{\\mathrm{P}}$", "$c_{\\mathrm{mid}}$", "$b$", "$\\sigma(0)$", "$\\sigma(0.3)$", "$\\sigma(0.8)$",
                                              "$\\sigma_{\\mathrm{Stern}}$", "$d^{*}$", "$K_{\\mathrm{app}}$", "$K_{\\mathrm{meas}}$"], rows)
    rec["membrane"] = mem

    # two bilayers with their counter-ions: the first run of each counter-ion over a million steps, repeats with other seeds over 300000
    groups = [("Ca_anchored", "Ca$^{2+}$, anchored", "uniform", K["red"], ["adh2_dmpsz_Ca_new"] + ["adh2_dmpsz_Ca_new_s%d" % i for i in range(2, 9)]),
              ("Ca_set", "Ca$^{2+}$, set", "uniform", K["orange"], ["adh2_dmpsz_Ca_old"] + ["adh2_dmpsz_Ca_old_s%d" % i for i in range(2, 9)]),
              ("Na", "Na$^+$", "uniform", K["blue"], ["adh2_dmpsz_Na"] + ["adh2_dmpsz_Na_s%d" % i for i in range(2, 9)]),
              ("Ca_anchored_eps", "Ca$^{2+}$, anchored", "local", K["red"], ["eps_adh2_dmpsz_Ca_new", "eps_adh2_dmpsz_Ca_new_s2"]),
              ("Ca_set_eps", "Ca$^{2+}$, set", "local", K["orange"], ["eps_adh2_dmpsz_Ca_old"]),
              ("Na_eps", "Na$^+$", "local", K["blue"], ["eps_adh2_dmpsz_Na", "eps_adh2_dmpsz_Na_s2"])]
    rows, adh = [], {}
    fig, axs = plt.subplots(1, 3, figsize=(15.5 * CM, 6.3 * CM))
    for key, lab, eps_kind, col, names in groups:
        one = []
        for name in names:
            run = os.path.join(CA, name)
            if not have(run):
                continue
            if not have(run, "gap.json"):
                tool("tools/ca_gap.py", run)
            g = json.load(open(os.path.join(run, "gap.json"), encoding="utf-8"))
            s = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
            r = g["rows"]
            st = np.array([x["step"] for x in r])
            nw = np.array([x["waters_per_lipid"] for x in r])
            br = np.array([x["bridges"] for x in r])
            ar = np.array([x["area_A2"] for x in r])
            mix = np.array([x["mixed_chain_fraction"] for x in r])
            last = st >= st[-1] - 100000
            w3 = (st > 250000) & (st <= 300000)          # the last 50000 of the first 300000 steps
            first = np.nonzero(mix > 0.02)[0]
            x = dict(run=run, steps=int(st[-1]), step_ns=s["step_ns"], cations=g["cations"], nw_start=float(nw[0]), nw_300k=float(nw[w3].mean()),
                     nw_end=float(nw[last].mean()) if st[-1] >= 1000000 else None, bridges_300k=float(br[w3].mean()),
                     bridges_end=float(br[last].mean()) if st[-1] >= 1000000 else None, area_300k=float(ar[w3].mean()), area_end=float(ar[last].mean()),
                     plane_gap_start_nm=r[0]["plane_gap_nm"], plane_gap_end_nm=float(np.mean([y["plane_gap_nm"] for y, u in zip(r, last) if u])),
                     mixed_max=float(mix.max()), mixed_300k=float(mix[w3].mean()), connected=bool(len(first)),
                     t_connected_us=float(st[first[0]] * s["step_ns"] * 1e-3) if len(first) else None)
            one.append(x)
            t = st * s["step_ns"] * 1e-3
            ls = "--" if eps_kind == "local" else "-"
            if x["connected"]:           # the mid-planes are those of the original bilayers: no reading of the gap once lipids have exchanged
                x["nw_end"] = x["bridges_end"] = None
            upto = first[0] + 1 if len(first) else len(t)
            kw = dict(color=col, lw=0.7, label=("%s, %s $\\varepsilon$" % (lab, eps_kind)) if len(one) == 1 else None)
            axs[0].plot(t[:upto], nw[:upto], ls, **kw)
            axs[1].plot(t[:upto], br[:upto], ls, **kw)
            axs[2].plot(t, 100 * mix, ls, **kw)
            if len(first):
                for ax, v in ((axs[0], nw), (axs[1], br)):
                    ax.plot(t[first[0]], v[first[0]], "o", ms=2.6, mfc="white", mec=col, mew=0.7, zorder=5)
        if not one:
            continue
        adh[key] = one
        free = [x for x in one if not x["connected"]] or one
        rng = lambda k, d=1: (PT.n(free[0][k], d) if len(free) == 1 else "%.*f--%.*f" % (d, min(x[k] for x in free), d, max(x[k] for x in free)))   # noqa: E731
        long = one[0] if one[0]["nw_end"] is not None else None
        rows.append([lab, eps_kind, len(one), sum(x["connected"] for x in one), PT.n(one[0]["nw_start"], 1), rng("nw_300k"), rng("bridges_300k", 0), rng("area_300k"),
                     PT.n(long["nw_end"], 1) if long else "--"])
    if rows:
        PT.write("b_adhesion", "llrrrrrrr", ["counter-ion", "$\\varepsilon$", "runs", "connected", "water, start", "\\qty{25}{\\micro\\second}", "bridging", "$A$ / \\AAsq", "water, \\qty{82}{\\micro\\second}"], rows)
        F.axes(axs[0], "time / µs", "water per lipid", None)
        F.axes(axs[1], "time / µs", "bridging cations", None)
        F.axes(axs[2], "time / µs", "chains exchanged / %", None)
        for ax, lab in zip(axs, "abc"):
            ax.text(-0.3, 1.02, lab, transform=ax.transAxes, fontweight="bold", fontsize=9)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        hs, ls = axs[0].get_legend_handles_labels()
        fig.legend(hs, ls, fontsize=6.5, loc="lower center", ncol=3, frameon=False, handlelength=2.6, columnspacing=1.6)
        F.save(fig, "b_calcium")
    plt.close(fig)
    rec["two_bilayers"] = adh
    conn = [(CA + "/adh2_dmpsz_Na", 100000, "Na$^+$"), (CA + "/adh2_dmpsz_Na", 240000, "Na$^+$"), (CA + "/adh2_dmpsz_Na", 400000, "Na$^+$"),
            (CA + "/eps_adh2_dmpsz_Ca_new", 40000, "Ca$^{2+}$, local $\\varepsilon$"), (CA + "/eps_adh2_dmpsz_Ca_new", 100000, "Ca$^{2+}$, local $\\varepsilon$"),
            (CA + "/eps_adh2_dmpsz_Ca_new", 300000, "Ca$^{2+}$, local $\\varepsilon$")]
    if all(have(p[0], "traj.bin") for p in conn):
        rec["connection_maps"] = mid_plane_maps(conn, "b_stalk")

    # the vesicle under the membrane (the experiment of the paper)
    v = {}
    for key, run in (("Ca_set", "runs/f6/fus_CaW"), ("Na", "runs/f6/fus_NaW"), ("Ca_anchored", CA + "/fus_dmpsz_Ca_new")):
        if have(run, "x.json"):
            d = json.load(open(os.path.join(run, "x.json"), encoding="utf-8"))
            f = d["rc_A"] / 10
            v[key] = dict(run=run, gap_start_nm=d["gap_start"] * f, gap_nm=d["gap"] * f, at_head=d["cat_bound"], bridge=d.get("bridge"), tail_contact=d["tail_contact"], aspect_end=d["aspect_end"],
                          cargo_out=d["cargo_out_end"] / d["n_cargo"])
    rec["vesicle"] = v
    return rec


# ---------------------------------------------------------------- local permittivity

WALL_RUNS = ["m2_imb_0", "m2_imb_2", "m2_imb_4", "m2_thr_6", "m2_thr_7", "imb_0", "imb_2", "imb_4", "thr_6", "thr_7", "thr_8", "imb_6", "imb_8", "imb_10"]
OLD = {"imb_0": "a", "imb_2": "a", "imb_4": "a", "imb_6": "a", "imb_8": "a", "imb_10": "a", "thr_6": "b", "thr_7": "b", "thr_8": "b"}


def wall_run(key):
    run = os.path.join(EPS, key)
    if not have(run, "x.json"):
        tool("tools/x_analysis.py", "imbalance", run)
    meta = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(run, "x.json"), encoding="utf-8"))
    kt = 1.380649e-23 * meta["temperature_k"] / E
    lz = meta["box_dpd"][2]
    with open(os.path.join(run, "potential.csv"), encoding="utf-8") as fh:
        fh.readline()
        z = np.array([float(x) for x in fh.readline().split(",")[3:]])
        a = np.array([[float(x) for x in ln.split(",")] for ln in fh if ln.strip()])
    step, phi = a[:, 0], a[:, 3:]
    dv = (phi[:, (z <= lz - 1) & (z >= lz - 3.5)].mean(1) - phi[:, (z >= 1) & (z <= 3.5)].mean(1)) * kt
    us = meta["step_ns"] * 1e-3
    t = step * us
    cr = d["crossings"]
    every = d["series"][1]["t_us"] - d["series"][0]["t_us"]
    area = meta["box_dpd"][0] * meta["box_dpd"][1] * (meta["rc_angstrom"] * 0.1) ** 2
    out = dict(key=key, run=run, engine="merged" if key.startswith("m2_") else "earlier state " + OLD[key], area_nm2=area, time_us=float(t[-1]), q_start=d["q_up_start"], q_end=d["q_up_end"],
               crossings=len(cr), hole_max=d["hole_max"], flips=meta["flipflop_other_leaflet"], iterations=meta["eps_iterations_per_step"], unconverged=meta["eps_unconverged"],
               steps_per_second=meta["steps_per_second"], z=z, phi_mean=phi[len(phi) * 3 // 10:].mean(0) * kt, lz=lz)
    block = lambda v: float(np.std([b.mean() for b in np.array_split(v, 10)], ddof=1) / np.sqrt(10)) if len(v) >= 40 else None   # noqa: E731
    skip = step >= 0.05 * step[-1]            # the first 2000 steps: the ions settle at the two surfaces
    if cr:
        t0, t1 = cr[0]["t_us"], cr[-1]["t_us"]
        before, after = dv[(t < t0 - every) & skip], dv[t > t1 + every]
        out.update(t_first_us=t0, t_last_us=t1, dv_before=float(before.mean()) if len(before) else None, dv_before_err=block(before) if len(before) else None,
                   dv_after=float(after.mean()), dv_after_err=block(after))
        out["c_after"] = abs(out["q_end"]) * E / (area * 1e-18) / abs(out["dv_after"]) * 100 if out["q_end"] else None
    else:
        v = dv[skip]
        out.update(t_first_us=None, dv_before=float(v.mean()), dv_before_err=block(v), dv_after=None)
        out["c_before"] = abs(out["q_start"]) * E / (area * 1e-18) / abs(out["dv_before"]) * 100 if out["q_start"] else None
    return out


def eps():
    rec = {}
    runs = [wall_run(k) for k in WALL_RUNS if have(os.path.join(EPS, k))]
    order = sorted(runs, key=lambda r: (abs(r["q_start"]), r["engine"] != "merged", r["key"]))
    rows = []
    for r in order:
        mark = "" if r["engine"] == "merged" else "$^{%s}$" % r["engine"][-1]
        num = lambda v, d=2: "--" if v is None else "%.*f" % (d, abs(v))   # noqa: E731
        rows.append(["%+d%s" % (r["q_start"], mark), num(r["dv_before"]), r["crossings"], num(r["t_first_us"]), "%+d" % r["q_end"] if r["crossings"] else "--", num(r["dv_after"]),
                     num(r.get("c_before") or r.get("c_after")), r["flips"]])
    PT.write("b_eps", "rrrrrrrr", ["$Q$ / $e$", "$|\\Delta V|$ / \\si{\\volt}", "crossings", "first / \\si{\\micro\\second}", "$Q_{\\mathrm{end}}$ / $e$",
                                   "$|\\Delta V_{\\mathrm{end}}|$ / \\si{\\volt}", "$C$ / \\si{\\micro\\farad\\per\\centi\\metre\\squared}", "flips"], rows)
    quiet = [r for r in runs if not r["crossings"] and r["q_start"]]
    s = np.array([r["q_start"] * E / (r["area_nm2"] * 1e-18) for r in quiet])
    v = np.array([r["dv_before"] for r in quiet])
    fit = None
    if len(quiet) >= 3:
        A = np.vstack([v, np.ones_like(v)]).T
        (c2, off), *_ = np.linalg.lstsq(A, s, rcond=None)
        fit = dict(c_uF_cm2=float(c2 * 100), offset_V=float(-off / c2), c_origin=float((s * v).sum() / (v * v).sum() * 100), runs=[r["key"] for r in quiet],
                   c_single=[r["c_before"] for r in quiet])
    rec["wall_runs"] = [{k: x for k, x in r.items() if k not in ("z", "phi_mean")} for r in order]
    rec["capacitance_fit"] = fit
    rec["capacitance_after_discharge"] = [r["c_after"] for r in runs if r.get("c_after")]

    # the present model through the same solver, and the series estimate of the same runs
    uni = next((k for k in ("m2_uni_20", "uni8_20") if have(os.path.join(EPS, k))), None)
    u = None
    if uni:
        run = os.path.join(EPS, uni)
        if not have(run, "x.json"):
            tool("tools/x_analysis.py", "imbalance", run)
        r = EC.read(run, 0.3, 1.0, 2.5)
        q, q0, q1, nx = EC.charge(run, *r["steps"])
        vv = r["dv"] * r["kt_e"]
        u = dict(run=run, q=q, dv=vv, dv_err=r["dv_err"] * r["kt_e"], c_uF_cm2=q * E / r["area"] / vv * 100, crossings=nx, z=r["z"], phi=r["phi"] * r["kt_e"], lz=r["box"][2])
        rec["uniform"] = {k: x for k, x in u.items() if k not in ("z", "phi")}
    series = []
    for r in quiet:
        e = EC.read(r["run"], 0.3, 1.0, 2.5)
        series.append(dict(key=r["key"], layers_each_sample=e["c_layers"] * 100, layers_mean_nodes=e.get("c_series", float("nan")) * 100, eps_min=e.get("eps_min")))
    rec["series_estimate"] = series

    # tension-free bilayer with and without the option
    free = {}
    for key in ("m2_dmpc_ref", "m2_dmpc_eps", "dmpc_ref", "dmpc_eps", "dmpc_eps_tol3"):
        run = os.path.join(EPS, key)
        if have(run):
            m = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
            ob = np.genfromtxt(os.path.join(run, "observables.csv"), delimiter=",", names=True)
            a = (ob["lx"] * ob["ly"])[len(ob) // 2:]
            scale = m["rc_angstrom"] ** 2 / (m["n_lipids"] / 2)
            free[key] = dict(steps=m["steps"], area_A2=m["area_per_lipid_leaflet_A2"], area_second_half=float(a.mean() * scale),
                             area_err=float(np.std([b.mean() for b in np.array_split(a * scale, 10)], ddof=1) / np.sqrt(10)), kT=float(ob["kT"][len(ob) // 2:].mean()),
                             flips=m["flipflop_other_leaflet"], steps_per_second=m["steps_per_second"], iterations=m.get("eps_iterations_per_step"), unconverged=m.get("eps_unconverged"))
    rec["tension_free"] = free
    if os.path.exists(os.path.join(EPS, "bench.txt")):
        sp = {}
        for ln in open(os.path.join(EPS, "bench.txt"), encoding="utf-8"):
            k = ln.split()[0].rsplit("_", 1)[0]
            sp.setdefault(k, []).append(float(ln.split("(")[1].split()[0]))
        rec["speed_steps_per_second"] = sp

    # figure: potential across the membrane, and charge against potential step
    fig, axs = plt.subplots(1, 2, figsize=(15.5 * CM, 5.8 * CM))
    ax = axs[0]
    show = next((r for r in runs if r["key"] in ("m2_imb_2", "imb_4") and not r["crossings"]), None)
    if show:
        zc = (show["z"] - 0.5 * show["lz"]) * 0.591
        ax.plot(zc, show["phi_mean"] - show["phi_mean"][0], color=K["red"], lw=1.2)
        ax.text(1.5, (show["phi_mean"][-1] - show["phi_mean"][0]) - 0.035, "local permittivity,\n$Q=%+d\\,e$" % show["q_start"], color=K["red"], fontsize=6.5, va="top")
    if u:
        zc = (u["z"] - 0.5 * u["lz"]) * 0.591
        ax.plot(zc, u["phi"] - u["phi"][0], color=K["blue"], lw=1.2)
        ax.text(1.5, (u["phi"][-1] - u["phi"][0]) + 0.03, "permittivity of water,\n$Q=%+d\\,e$" % round(u["q"]), color=K["blue"], fontsize=6.5, va="bottom")
    ax.axhline(0, color=K["grey"], lw=0.5)
    F.axes(ax, "height above the middle of the membrane / nm", "potential / V", None)
    ax = axs[1]
    for r in runs:
        col = K["red"]
        if not r["crossings"]:
            ax.errorbar([r["dv_before"]], [r["q_start"] / r["area_nm2"] * 100], xerr=[r["dv_before_err"] or 0], fmt="o", ms=4, color=col, capsize=0, lw=0.8)
        else:
            if r["dv_before"] is not None:
                ax.plot([r["dv_before"]], [r["q_start"] / r["area_nm2"] * 100], "o", ms=4, mfc="none", color=col)
            ax.plot([r["dv_after"]], [r["q_end"] / r["area_nm2"] * 100], "s", ms=3.5, color=K["grey"])
    if fit:
        x = np.array([-0.75, 1.15])
        ax.plot(x, fit["c_uF_cm2"] / 100 * (x - fit["offset_V"]) / E * 1e-18 * 100, color=K["red"], lw=0.8)
    if u:
        ax.plot([u["dv"]], [u["q"] / (u.get("area_nm2") or runs[0]["area_nm2"]) * 100], "D", ms=4, color=K["blue"])
        x = np.array([0.0, 0.12])
        ax.plot(x, u["c_uF_cm2"] / 100 * x / E * 1e-18 * 100, color=K["blue"], lw=0.8)
    ax.plot([], [], "o", ms=4, color=K["red"], label="no crossing")
    ax.plot([], [], "o", ms=4, mfc="none", color=K["red"], label="before the first crossing")
    ax.plot([], [], "s", ms=3.5, color=K["grey"], label="after the last crossing")
    ax.plot([], [], "D", ms=4, color=K["blue"], label="permittivity of water")
    ax.set_ylim(-9.5, 11.5)
    ax.legend(fontsize=6.0, loc="lower right")
    ax.axhline(0, color=K["grey"], lw=0.5)
    ax.axvline(0, color=K["grey"], lw=0.5)
    F.axes(ax, "potential step / V", "charge / (e per 100 nm²)", None)
    for ax, lab in zip(axs, "ab"):
        ax.text(-0.17, 1.02, lab, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.tight_layout()
    F.save(fig, "b_eps")
    return rec


# ---------------------------------------------------------------- chains

def order(run):
    r = CT.load(run)
    rel = lambda k: r[k][0] / r[k + "_real"][0] if k in r and k + "_real" in r else None   # noqa: E731
    return dict(run=run, unit=r["unit"], r12=rel("r12"), r13=rel("r13"), r14=rel("r14"), area=r["area"][0], area_err=r["area"][1] if len(r["area"]) > 1 else None, d_chain=r["d_chain"],
                d_pp=r["d_pp"], s_bond=r["s_bond"], s_ee=r["s_ee"], tilt=r["tilt"], psi6=r["psi6"], d_lat=r["d_lat"], v_carbon=r["v_carbon"], flips=r.get("flipflop_other_leaflet"),
                undul=r["undul"], water_mid=r["water_mid"], kT=r["kT"][0], steps=r.get("steps"), u_cons=r.get("u_cons"))


def slab(run):
    """Tension and volume per carbon of a dodecane slab (tools/slab_tension.py)."""
    import slab_tension as ST
    out = subprocess.run([sys.executable, "tools/slab_tension.py", run], check=True, capture_output=True, text=True).stdout.split()
    return dict(run=run, gamma=float(out[2]), gamma_err=float(out[4]), v_carbon=float(out[out.index("carbon") + 1]))


def membrane_tension(run):
    o = np.genfromtxt(os.path.join(run, "observables.csv"), delimiter=",", names=True)
    o = o[len(o) // 3:]
    rc = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))["rc_angstrom"]
    g = o["lz"] * (o["p_zz"] - o["p_lat"])
    conv = 1.380649e-23 * 298.0 / (rc * 1e-10) ** 2 * 1e3
    return float(g.mean() * conv), float(np.std([x.mean() for x in np.array_split(g, 5)]) / 2 * conv)


VARIANTS = [   # key, runs, slab run, label
    ("reference", ["a0", "a0_s2"], "d_et_ref", "reference (C$_2$ beads, $k=4$)"),
    ("ris", ["a1"], "g_et_ris", "springs of \\cref{sec:t-chain}"),
    ("ex12", ["h1a"], None, "real bonds, no 1--2 repulsion"),
    ("ex13", ["h1b"], None, "the same, 1--3 springs, no 1--3 repulsion"),
    ("bend", ["h3e"], "g_et_bend", "the same, angle potential for the springs"),
    ("P", ["P_DMPC3_s1", "P_DMPC3_s2"], "k_pr_70_w67.2", "P: C$_3$ beads, volume of the liquid"),
    ("RW", ["RW_DMPC_s1", "RW_DMPC_s2"], "k_ref_w66", "RW: reference, measured tension"),
    ("PW", ["PW_DMPC3_s1", "PW_DMPC3_s2"], "k_pr_70_w210", "PW: P, measured tension"),
    ("EW", ["EW_DMPC2_s1", "EW_DMPC2_s2"], "k_et_28_w113", "EW: as PW, C$_2$ beads"),
]
KT_K = 298.0


def chain():
    rec = {}
    rows, var = [], {}
    for key, runs, sl, lab in VARIANTS:
        o = [order(os.path.join(CH, r)) for r in runs if have(os.path.join(CH, r))]
        s = slab(os.path.join(CH, sl)) if sl and have(os.path.join(CH, sl)) else None
        var[key] = dict(runs=o, slab=s)
        m = lambda k, d: ", ".join("%.*f" % (d, x[k]) for x in o) if len({"%.*f" % (d, x[k]) for x in o}) > 1 else "%.*f" % (d, o[0][k])   # noqa: E731
        rows.append([lab, "%.2f" % np.mean([x["r12"] for x in o]), "%.0f" % s["gamma"] if s else "--", m("area", 1), "%.1f" % np.mean([x["d_chain"] for x in o]),
                     ("%.2f" % np.mean([x["s_bond"] for x in o])).replace("-0.00", "0.00"), ", ".join(str(x["flips"]) for x in o) if len({x["flips"] for x in o}) > 1 else str(o[0]["flips"])])
        if key in ("bend", "RW"):
            rows.append("\\addlinespace")
    PT.write("b_chain", "lrrrrrr", ["chain model", "$r_{12}$", "$\\gamma$ / \\si{\\milli\\newton\\per\\metre}", "area / \\AAsq", "$d_{\\mathrm{c}}$ / \\si{\\angstrom}", "$S$", "crossed"], rows)
    rec["variants"] = var
    rec["slabs"] = {k: slab(os.path.join(CH, k)) for k in ("g_et", "g_pr", "g_bu", "g_pr_k", "g_pr_v", "k_pr_70_w100", "k_pr_70_w140", "k_et_28_w44", "k_bu_190", "k_bu_190_w220",
                                                           "k_ref_w60", "k_ref_w80") if have(os.path.join(CH, k))}
    rec["other_lipids"] = {k: [order(os.path.join(CH, r)) for r in runs if have(os.path.join(CH, r))] for k, runs in (
        ("DPPC_reference", ["r_dppc2", "r_dppc2_s2"]), ("DPPC_PW", ["PW_DPPC3_s1", "PW_DPPC3_s2"]), ("DMPE_reference", ["r_dmpe", "r_dmpe_s2"]), ("DMPE_PW", ["PW_DMPE3_s1", "PW_DMPE3_s2"]),
        ("DPPC_P", ["P_DPPC3_s1"]), ("DMPE_P", ["P_DMPE3_s1"]))}
    rec["repeat_merged_engine"] = {k: order(os.path.join(CHK, r)) for k, r in (("PW_100000_steps", "m2_PW_DMPC3_long"), ("reference", "m2_ref_DMPC")) if have(os.path.join(CHK, r))}
    rec["tension_and_area"] = {k: dict(order(os.path.join(CH, "w_PW_DMPC3_%s" % k))) for k in ("100", "140", "210") if have(os.path.join(CH, "w_PW_DMPC3_%s" % k))}
    fixed = {}
    for a in ("56", "60.6", "64", "68", "72"):
        run = os.path.join(CH, "f_PW_DMPC3_" + a)
        if have(run):
            g, ge = membrane_tension(run)
            fixed[a] = dict(tension=g, err=ge, s_bond=order(run)["s_bond"])
    rec["fixed_area"] = fixed
    use = [a for a in ("64", "68", "72") if a in fixed]
    if len(use) == 3:
        x, y = np.array([float(a) for a in use]), np.array([fixed[a]["tension"] for a in use])
        slope, icpt = np.polyfit(x, y, 1)
        a0 = -icpt / slope
        rec["area_modulus"] = dict(zero_tension_area=float(a0), modulus=float(slope * a0), from_areas=use)

    # temperature scans
    scans = {"reference DMPC": ("s_R_DMPC", ["c0.75", "c0.6", "c0.45", "c0.3"], ["h0.45", "h0.6", "h0.75", "h1.0403"]),
             "reference DPPC": ("s_R_DPPC2", ["c0.75", "c0.6", "c0.45", "c0.3"], ["h0.45", "h0.6", "h0.75", "h1.0403"]),
             "PW DPPC, coarse": ("s_PW_DPPC3", ["c0.9", "c0.75", "c0.6", "c0.45", "c0.3"], ["h0.45", "h0.6", "h0.75", "h0.9", "h1.0403"]),
             "PW DPPC": ("s_PW_DPPC3_f", ["c0.9", "c0.85", "c0.8", "c0.75"], ["h0.8", "h0.85", "h0.9"]),
             "PW DMPC": ("s_PW_DMPC3_f", ["c0.9", "c0.85", "c0.8", "c0.75"], ["h0.8", "h0.85", "h0.9"]),
             "PW DMPE": ("s_PW_DMPE3_f", ["c0.9", "c0.85", "c0.8", "c0.75"], ["h0.8", "h0.85", "h0.9"])}
    sc = {}
    for name, (tag, cool, heat) in scans.items():
        legs = []
        for leg in [""] + cool + heat:
            run = os.path.join(CH, tag + ("_" + leg if leg else ""))
            if have(run):
                o = order(run)
                o.update(leg=leg or "start", kt=1.0403 if not leg else float(leg[1:]), T=KT_K * (1.0403 if not leg else float(leg[1:])), heating=leg.startswith("h"))
                legs.append(o)
        sc[name] = legs
    rec["scans"] = sc
    fig, axs = plt.subplots(1, 3, figsize=(15.5 * CM, 5.4 * CM))
    style = {"reference DMPC": (K["grey"], "reference, DMPC"), "PW DPPC": (K["red"], "PW, DPPC"), "PW DPPC, coarse": (K["red"], None), "PW DMPC": (K["blue"], "PW, DMPC"),
             "PW DMPE": (K["green"], "PW, DMPE")}
    for name, (col, lab) in style.items():
        legs = sc.get(name, [])
        if not legs:
            continue
        down = [x for x in legs if not x["heating"]]
        up = [down[-1]] + [x for x in legs if x["heating"]]
        for ax, k in zip(axs, ("area", "s_bond", "psi6")):
            ax.plot([x["T"] for x in down], [x[k] for x in down], "o-", ms=3, lw=1.0, color=col, label=lab)
            ax.plot([x["T"] for x in up], [x[k] for x in up], "o--", ms=3, lw=0.8, mfc="none", color=col)
    F.axes(axs[0], "temperature / K", "area per lipid / Å²", None)
    F.axes(axs[1], "temperature / K", "bond order $S$", None)
    F.axes(axs[2], "temperature / K", "hexagonal order", None)
    axs[2].legend(fontsize=6.0, loc="center left")
    for ax, lab in zip(axs, "abc"):
        ax.set_xlim(70, 325)
        ax.text(-0.22, 1.02, lab, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.tight_layout()
    F.save(fig, "b_scan")
    return rec


def main():
    parts = [p for p in sys.argv[1:] if p in ("ca", "eps", "chain")] or ["ca", "eps", "chain"]
    rec = json.load(open(RECORD, encoding="utf-8")) if os.path.exists(RECORD) else {}
    for p, f in (("ca", calcium), ("eps", eps), ("chain", chain)):
        if p in parts:
            rec[p] = f()
    with open(RECORD, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))


if __name__ == "__main__":
    main()
