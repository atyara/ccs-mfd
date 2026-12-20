"""Charge screening in the ion runs: the charge correlation g+-(r) - (g++(r) + g--(r)) / 2
decays like exp(-r / lambda) / r; lambda is compared with the Debye length. Also the excess
of counter-ions next to an ion (Kirkwood-Buff type integral of g+- - 1 up to 1 r_c).

usage: python tools/ions_screen.py <out json> <run dir> [<run dir> ...]
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from vesicle_analysis import open_traj, frame_box  # noqa: E402

RMAX, NB = 5.0, 100
L_B_310 = 7.264  # A, water at 310 K (ewald.rs)


def pair_hist(a, b, box, edges, same):
    tb = cKDTree(b, boxsize=box)
    pairs = tb.query_ball_point(a, RMAX, return_length=False)
    ta = cKDTree(a, boxsize=box)
    d = ta.sparse_distance_matrix(tb, RMAX, output_type="ndarray")["v"]
    if same:
        d = d[d > 0]
    return np.histogram(d, edges)[0]


def analyse(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    names = np.array(meta["types"])
    tr = open_traj(os.path.join(run, "traj.bin"))
    tn = names[tr["types"]]
    ion = np.nonzero(tr["tags"] == 10)[0]
    cat, an = ion[tn[ion] == "MeNH2P"], ion[tn[ion] == "HAcN"]
    edges = np.linspace(0, RMAX, NB + 1)
    hpm, hpp, hmm = np.zeros(NB), np.zeros(NB), np.zeros(NB)
    nf = len(tr["frames"])
    used = 0
    for f in range(nf // 4, nf):
        box = frame_box(tr, f)
        p = np.mod(np.asarray(tr["frames"][f]["pos"], dtype=np.float64), box)
        p[p >= box] = 0.0
        hpm += pair_hist(p[cat], p[an], box, edges, False)
        hpp += pair_hist(p[cat], p[cat], box, edges, True)
        hmm += pair_hist(p[an], p[an], box, edges, True)
        used += 1
    vol = float(np.prod(frame_box(tr, 0)))
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    n = len(cat)
    gpm = hpm / (used * n * n / vol * shell)
    gpp = hpp / (used * n * (n - 1) / vol * shell)
    gmm = hmm / (used * n * (n - 1) / vol * shell)
    r = 0.5 * (edges[1:] + edges[:-1])
    delta = gpm - 0.5 * (gpp + gmm)
    rc = meta["rc_angstrom"]
    c_molar = n / vol / (rc * 1e-9) ** 3 / 6.02214e26 * 1e-3 * 1e3  # mol/l
    c_molar = n / (vol * rc**3 * 1e-27) / 6.02214e23
    debye = 1 / np.sqrt(8 * np.pi * L_B_310 * c_molar * 6.02214e-4) / rc  # r_c
    # fit r * delta = A exp(-r / lambda) between 1 and 3.5 r_c
    m = (r > 1.0) & (r < 3.5) & (delta > 0)
    slope, icpt = np.polyfit(r[m], np.log(r[m] * delta[m]), 1)
    lam = -1 / slope
    # counter-ions within 1 r_c above the mean density
    m1 = r < 1.0
    excess = float(np.sum((gpm[m1] - 1) * shell[m1]) * n / vol)
    like = float(np.sum((0.5 * (gpp + gmm)[m1] - 1) * shell[m1]) * n / vol)
    return dict(run=os.path.basename(run), rc=rc, c=c_molar, debye=debye, lam=lam, n_fit=int(m.sum()), neg=int(((r > 1.0) & (r < 3.5) & (delta <= 0)).sum()),
                excess=excess, like=like, r=[round(float(x), 3) for x in r], gpm=[round(float(x), 4) for x in gpm], gll=[round(float(x), 4) for x in 0.5 * (gpp + gmm)])


if __name__ == "__main__":
    out = [analyse(x) for x in sys.argv[2:]]
    json.dump(out, open(sys.argv[1], "w"))
    for o in out:
        print("%-14s c = %.3f mol/l, Debye length %.3f r_c = %.2f A; fitted screening length %.3f r_c = %.2f A (%d bins, %d not positive); counter-ions within 1 r_c: %+.4f above mean, like ions %+.4f; g+-(0.5) %.2f g+-(0.05) %.2f" % (
            o["run"], o["c"], o["debye"], o["debye"] * o["rc"], o["lam"], o["lam"] * o["rc"], o["n_fit"], o["neg"], o["excess"], o["like"], o["gpm"][10], o["gpm"][1]))
