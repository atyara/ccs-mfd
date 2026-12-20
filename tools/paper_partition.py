"""Table for the paper: the COSMO-SAC model of the particle set against the measured distribution of the
side-chain analogs between water and cyclohexane (tools/cosmo_aij.py partition).
Writes paper/tables/partition.tex and thesis2/partition.json.

usage: python tools/paper_partition.py [data/cosmo_pyscf]
"""
import io
import json
import math
import os
import sys
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosmo_aij as C  # noqa: E402

# Cyclohexane -> water at pH 7 in kcal/mol, the earlier series of the same laboratory (Radzicka and
# Wolfenden 1988, as tabulated by Wolfenden, J. Gen. Physiol. 129 (2007) 357, table I); only the analogs
# that do not ionize at pH 7. log K = value / (RT ln 10).
OLD = {"Bu": 4.92, "Isobutane": 4.92, "Pr": 4.04, "Toluene": 2.98, "Me": 1.81, "EtSMe": 2.35, "MeIndole3": 2.33, "MeSH": 1.28,
       "pCresol": -0.14, "EtOH": -2.57, "MeOH": -3.40, "Propionamide": -5.54, "AcNH2": -6.64}
RT10 = C.R_KCAL * 298.15 * math.log(10.0)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "data/cosmo_pyscf"
    with redirect_stdout(io.StringIO()):
        rows = C.cmd_partition([d])
    missing = set(C.MEASURED_CYCLOHEXANE) - {row[0] for row in rows}
    if missing:
        sys.exit("Missing profiles for the comparison: " + ", ".join(sorted(missing)))
    shift = math.log(C.RHO_CYCLOHEXANE / C.RHO_WATER)
    out, s = [], ["\\begin{tabular}{@{}l l r r r r r@{}}", "\\toprule",
                  " & & \\multicolumn{2}{c}{$\\log K$ measured} & & \\multicolumn{2}{c}{model $-$ measured} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(l){6-7}",
                  "residue & analog & 2015 & 1988 & $\\log K$ model & 2015 & 1988 \\\\", "\\midrule"]
    for name, mol, res, frag, nseg, gw, gwm, gc, gcm, err in rows:
        model = (gw - gc + shift) / math.log(10.0)
        new = C.MEASURED_CYCLOHEXANE[name][1]
        old = OLD[name] / RT10 if name in OLD else None
        out.append(dict(profile=name, analog=mol, residue=res, segments=nseg, logk_model=model, logk_2015=new, logk_1988=old,
                        ln_g_water_model=gw, ln_g_water_measured=gwm, ln_g_cyclohexane_model=gc, ln_g_cyclohexane_measured=gcm))
        s.append("%s & %s & $%.2f$ & %s & $%.2f$ & $%+.2f$ & %s \\\\" % (res, mol, new, "" if old is None else "$%.2f$" % old, model, model - new, "" if old is None else "$%+.2f$" % (model - old)))
    s += ["\\bottomrule", "\\end{tabular}", ""]
    open("paper/tables/partition.tex", "w", encoding="utf-8", newline="\n").write("\n".join(s))
    e15 = [r["logk_model"] - r["logk_2015"] for r in out]
    paired15 = [r["logk_model"] - r["logk_2015"] for r in out if r["logk_1988"] is not None]
    e88 = [r["logk_model"] - r["logk_1988"] for r in out if r["logk_1988"] is not None]
    dd = [r["logk_2015"] - r["logk_1988"] for r in out if r["logk_1988"] is not None]
    rms = lambda v: math.sqrt(sum(x * x for x in v) / len(v))
    polar = [r for r in out if r["profile"] in ("AcNH2", "Propionamide", "HAc", "PropionicAcid")]
    S = dict(n=len(out), rms_2015=rms(e15), rms_1988=rms(e88), n_1988=len(e88), rms_between_series=rms(dd), kcal_per_log=RT10,
             rms_2015_paired=rms(paired15),
             rms_amides_acids=rms([r["logk_model"] - r["logk_2015"] for r in polar]))
    print("2015 rms for the %d shared analogs %.2f; rms for the four amides and acids %.2f" % (
        len(paired15), S["rms_2015_paired"], S["rms_amides_acids"]))
    print("%d analogs: rms of model - measured in log K %.2f (2015, %.2f kcal/mol), %.2f (1988, %d analogs); rms between the two series %.2f (%.2f kcal/mol)" % (
        S["n"], S["rms_2015"], S["rms_2015"] * RT10, S["rms_1988"], S["n_1988"], S["rms_between_series"], S["rms_between_series"] * RT10))
    for r in out:
        print("  %-22s 2015 %6.2f  1988 %6s  model %6.2f" % (r["analog"], r["logk_2015"], "" if r["logk_1988"] is None else "%.2f" % r["logk_1988"], r["logk_model"]))
    json.dump(dict(rows=out, summary=S), open("thesis2/partition.json", "w"), indent=1)


if __name__ == "__main__":
    main()
