"""One table over runs analysed with tools/chain_order.py (reads <run>/chain_order.json, analyses
the run first if the file is missing).

usage: python tools/chain_table.py <run dir> [...]
Columns: distances of alkyl beads along a chain as a fraction of the real chain (r12, r13, r14),
box area per lipid and area along the membrane (box area times the area factor of the undulating
midplane), width of the chain region, distance of the phosphate planes, order of the bonds between
alkyl beads and of the first-to-last vector against z, mean tilt, hexagonal order of the chain
centres, lateral diffusion, volume per chain carbon in the middle, lipids that changed the
leaflet, undulation (sd of the midplane height), water in the midplane, thermostat temperature.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import chain_order  # noqa: E402


def load(run):
    p = os.path.join(run, "chain_order.json")
    if not os.path.exists(p):
        here = os.path.dirname(os.path.abspath(__file__))
        refp = os.path.join(here, "..", "data", "ris_ref_310.json")
        ref = json.load(open(refp, encoding="ascii")) if os.path.exists(refp) else None
        chain_order.analyse(run, ref)
    return json.load(open(p, encoding="ascii"))


def main():
    print("%-22s %-2s %4s %4s %4s | %5s %5s %5s %5s | %6s %6s %5s | %5s %6s %5s %4s | %5s %5s %5s" % (
        "run", "", "r12", "r13", "r14", "A_box", "A_mem", "d_ch", "d_PP", "S_bond", "S_ee", "tilt", "psi6", "D_lat", "v_C", "ex", "undul", "w_mid", "kT"))
    for run in sys.argv[1:]:
        try:
            r = load(run)
        except Exception as e:
            print("%-22s failed: %s" % (os.path.basename(os.path.normpath(run)), e))
            continue

        def rel(k):
            return "%4.2f" % (r[k][0] / r[k + "_real"][0]) if k in r and k + "_real" in r else "   -"
        print("%-22s %-2s %s %s %s | %5.1f %5.1f %5.1f %5.1f | %6.3f %6.3f %5.1f | %5.3f %6.2f %5.1f %4s | %5.1f %5.2f %5.3f" % (
            os.path.basename(os.path.normpath(run)), r["unit"], rel("r12"), rel("r13"), rel("r14"), r["area"][0], r["area"][0] * r["area_factor"], r["d_chain"], r["d_pp"],
            r["s_bond"], r["s_ee"], r["tilt"], r["psi6"], r["d_lat"], r["v_carbon"], r.get("flipflop_other_leaflet", "-"), r["undul"], r["water_mid"], r["kT"][0]))


if __name__ == "__main__":
    main()
