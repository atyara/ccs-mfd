"""Counter-ions at flat PS membranes, read like the zeta-potential measurement (table of tools/paper_tables.py
`binding`), for any runs analysed with tools/ca_binding.py.

usage: python tools/ca_report.py <run dir> [<run dir> ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import ca_binding as CB  # noqa: E402

K_MEASURED = {"NaW": 0.6, "CaW": 12.0}   # l/mol: Eisenberg et al. 1979; McLaughlin et al. 1981


def row(run):
    d = json.load(open(os.path.join(run, "binding.json")))
    cat = d["cation"]
    z = 2 if cat == "CaW" else 1
    th, rest, b = CB.stern(d["area_per_lipid_A2"], d["bjerrum_nm"], z, K_MEASURED[cat], d["c_mid_cation_M"])
    r = d["residual"]
    reach = next((x for x, y in zip(r["d_nm"], r["per_lipid"]) if x >= 0 and y <= rest), None)
    pl = {round(p["d_nm"], 1): p for p in d["planes"]}
    return dict(run=run, cation=cat, area_A2=d["area_per_lipid_A2"], contact=d["contact_fraction"], phosphates=d["phosphates_per_bound_ion"],
                c_mid_mM=1000 * d["c_mid_cation_M"], sigma0=pl[0.0]["sigma_per_lipid"], sigma03=pl[0.3]["sigma_per_lipid"], sigma08=pl[0.8]["sigma_per_lipid"],
                stern_rest=rest, reach_nm=reach, K03=pl[0.3]["K_per_M"], K08=pl[0.8]["K_per_M"], K_measured=K_MEASURED[cat])


if __name__ == "__main__":
    print(f"{'run':34s} ion  {'A':>5s} {'cont%':>5s} {'nP':>5s} {'c_mid':>6s} {'s(0)':>5s} {'s(.3)':>5s} {'s(.8)':>5s} {'sStern':>6s} {'d*':>5s} {'K_app':>10s} {'K_meas':>6s}")
    for run in sys.argv[1:]:
        x = row(run.rstrip("/"))
        reach = "  -  " if x["reach_nm"] is None else f"{x['reach_nm']:5.2f}"
        print(f"{x['run'][-34:]:34s} {x['cation']} {x['area_A2']:5.1f} {100 * x['contact']:5.0f} {x['phosphates']:5.2f} {x['c_mid_mM']:6.2f} {x['sigma0']:5.2f} {x['sigma03']:5.2f} "
              f"{x['sigma08']:5.2f} {x['stern_rest']:6.2f} {reach} {x['K03']:4.1f}-{x['K08']:5.1f} {x['K_measured']:6.1f}")
