import sys, json
import numpy as np
d = json.load(open(sys.argv[1]))
def sat(rgb):
    R, G, B = rgb
    return (1 - G / 255) if R >= G else -(1 - R / 255)
D = 23.03
cells = [c for c in d["cells"] if c["known"] and c["r"] != c["c"] and "MeSHN" not in (c["r"], c["c"])]
for ti, T in enumerate(d["temps"]):
    xs = np.array([sat(c["rgb"]) for c in cells]); ys = np.array([c["known"][ti] for c in cells])
    line = [str(T)]
    fits = {}
    for side, m in (("red", xs > 0.004), ("green", xs < -0.004)):
        x, y = xs[m], ys[m] - D
        # end points fixed by the saturated cells (50 and 1); interior: a = D + k1 s + k2 s|s|
        A = np.stack([x, x * np.abs(x)], 1)
        k, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ k
        inner = np.abs(x) < 0.95
        fits[side] = k
        line.append("%s k1 %.2f k2 %.2f  sd %.2f (inner %.2f) max %.1f n %d" % (side, k[0], k[1], r.std(), r[inner].std(), np.abs(r).max(), m.sum()))
    print(" | ".join(line))
    if T == 310.0: keep = (fits, xs, ys)
fits, xs, ys = keep
def a_of(s):
    k = fits["red"] if s > 0 else fits["green"]
    return D + k[0] * s + k[1] * s * abs(s)
pred = np.array([a_of(s) for s in xs])
for lo, hi in [(-1.01, -0.9), (-0.9, -0.5), (-0.5, -0.3), (-0.3, -0.15), (-0.15, -0.004), (0.004, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 0.9), (0.9, 1.01)]:
    m = (xs > lo) & (xs <= hi)
    if m.any(): print("s in (%.2f, %.2f]: n=%3d  mean resid %+.2f  sd %.2f" % (lo, hi, m.sum(), (ys[m] - pred[m]).mean(), (ys[m] - pred[m]).std()))
old = dict([("H2O", 4.7), ("HAc", 5.1), ("Imidazole", 4.7), ("MeOH", 6.7), ("Guanidine", 13.1), ("PrOH", 10.7), ("MeNH2", 17.9), ("AcNH2", 20.3), ("EtNH2", 19.4), ("EtOH", 23.2), ("PhOH", 21.3), ("DMP", 28.5), ("Azolid", 28.9), ("MeAcNH", 32.1), ("MeAc", 46.2), ("TriMeN", 46.8), ("Ph", 47.2), ("Bu", 47.2), ("CisButene", 47.2), ("Et", 47.2), ("Me", 47.2), ("MeSH", 47.2), ("Pr", 47.2), ("Pyrrole", 47.2), ("HAcN", 3.1), ("DMPN", 6.6), ("GuanidineP", 3.1), ("ImidazoleP", 3.0), ("MeNH2P", 3.0), ("PhOHN", 4.2), ("MeSHN", 29.8), ("AzolidP", 6.7), ("TriMeNP", 23.1)])
alias = {"MeAcNH2": "MeAcNH", "TriMeNH2": "TriMeN", "TriMeNH2P": "TriMeNP"}
out = {}
print("\nZnAc: new (old)")
for c in d["cells"]:
    if "ZnAc" in (c["r"], c["c"]) and c["r"] != c["c"]:
        o = c["c"] if c["r"] == "ZnAc" else c["r"]; o = alias.get(o, o)
        out[o] = round(float(a_of(sat(c["rgb"]))), 1)
        if o not in old: old[o] = float("nan")
print(", ".join("%s %.1f (%.1f)" % (k, v, old[k]) for k, v in out.items()))
json.dump(out, open(sys.argv[2], "w"), indent=1)
