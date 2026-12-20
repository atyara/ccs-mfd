"""Stiffness of alkyl chains for the bead model from the rotational isomeric state (RIS) model.

usage: python tools/ris_stiffness.py [--t 310] [--e-gauche 500] [--e-pentane 2000] [--rc 5.9098] [--a 23.03] [--bond-k 4]

A chain of CH2 groups has three states per C-C bond, trans and two gauche. A gauche state costs
E_gauche, two neighbouring gauche states of opposite sense cost E_pentane in addition (Abe, Jernigan,
Flory 1966). The tool enumerates all states of a chain of 14 carbons with these weights and takes
the centres of the beads from the carbon positions: an Et bead is two carbons, so that the centres
of bonded beads are 2.54 A apart in the all-trans chain.

What the bead model needs is the distribution of the distance r13 between a bead and its next but
one neighbour, the only quantity three beads in a row have besides the two bond lengths. Without a
term of its own the bead chain is freely jointed: P(r13) ~ r13 exp(-U_rep / kT) for two bonds of fixed
length, U_rep = a (1 - r13 / r_c)^2 / 2 being the repulsion every pair of beads has. The real chain
is stiffer. The tool gives the spring between the two outer beads, U = k13 (r13 - r0)^2 / 2, with
which the freely jointed chain has the mean and the variance of r13 of the RIS chain; nothing in it
comes from a simulation.
"""
import itertools
import math
import sys

import numpy as np

R_GAS = 1.98720425864e-3          # kcal / (mol K)


def opt(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def chain(torsions, bond=1.53, angle=112.0):
    """Carbon positions for the torsion angles in degrees (180 = trans)."""
    th = math.radians(180.0 - angle)
    p = [np.zeros(3), np.array([bond, 0.0, 0.0]), np.array([bond + bond * math.cos(th), bond * math.sin(th), 0.0])]
    for phi in torsions:
        a, b, c = p[-3], p[-2], p[-1]
        bc = (c - b) / np.linalg.norm(c - b)
        side = (a - b) - np.dot(a - b, bc) * bc              # where the atom before the bond lies
        side /= np.linalg.norm(side)
        n = np.cross(bc, side)
        f = math.radians(phi)                                # 0: cis (same side as a), 180: trans
        p.append(c + bond * (math.cos(th) * bc + math.sin(th) * (math.cos(f) * side + math.sin(f) * n)))
    p = np.array(p)
    return p


def self_check():
    t = chain([180.0] * 5)
    assert abs(np.linalg.norm(t[3] - t[0]) - 3.90) < 0.02 and abs(np.linalg.norm(t[2] - t[0]) - 2.537) < 0.005, "all-trans geometry"
    assert abs(np.linalg.norm((t[2] + t[3]) / 2 - (t[0] + t[1]) / 2) - 2.537) < 0.005
    g = chain([67.5])
    assert abs(np.linalg.norm(g[3] - g[0]) - 3.0) < 0.15, "gauche 1-4 distance"


def ris(n_carbon, t_k, e_g, e_p, gauche=67.5):
    """States of a chain of n_carbon carbons: list of (weight, positions). gauche: torsion of the
    gauche state measured from cis, in degrees (trans = 180)."""
    kt = R_GAS * t_k * 1000.0                             # cal / mol
    sigma, omega = math.exp(-e_g / kt), math.exp(-e_p / kt)
    ang = {0: 180.0, 1: gauche, -1: -gauche}
    out = []
    for st in itertools.product((0, 1, -1), repeat=n_carbon - 3):
        w = 1.0
        for i, s in enumerate(st):
            if s:
                w *= sigma
                if i and st[i - 1] == -s:
                    w *= omega
        out.append((w, chain([ang[s] for s in st])))
    return out, sigma, omega


def moments(states, groups):
    """Mean and variance of |centre(groups[0]) - centre(groups[-1])| and the weights, distances."""
    w = np.array([s[0] for s in states])
    r = np.array([np.linalg.norm(s[1][groups[0]].mean(0) - s[1][groups[-1]].mean(0)) for s in states])
    w = w / w.sum()
    m = float((w * r).sum())
    return m, float((w * (r - m) ** 2).sum()), w, r


def jointed(k, r0, b1, b2, a, rc, kt=1.0, n=4000):
    """Mean and variance of r13 of two bonds of lengths b1, b2 with the spring (k, r0) and the bead
    repulsion a (energies in kT, lengths in A)."""
    r = np.linspace(abs(b1 - b2) + 1e-6, b1 + b2, n)
    u = 0.5 * k * (r - r0) ** 2 + np.where(r < rc, 0.5 * a * (1.0 - r / rc) ** 2, 0.0)
    p = r * np.exp(-(u - u.min()) / kt)
    p /= p.sum()
    m = float((p * r).sum())
    return m, float((p * (r - m) ** 2).sum())


def fit(mean, var, b1, b2, a, rc):
    """Spring (k in kT / A^2, r0 in A) with which the jointed chain has this mean and variance."""
    best = None
    for r0 in np.linspace(0.6 * (b1 + b2), 1.6 * (b1 + b2), 201):
        lo, hi = 0.0, 400.0
        for _ in range(60):                               # the variance falls with k
            k = 0.5 * (lo + hi)
            if jointed(k, r0, b1, b2, a, rc)[1] > var:
                lo = k
            else:
                hi = k
        m, v = jointed(k, r0, b1, b2, a, rc)
        err = abs(m - mean)
        if abs(v - var) < 0.02 * var and (best is None or err < best[0]):
            best = (err, k, r0, m, v)
    return best


def main():
    self_check()
    t_k, e_g, e_p = opt("--t", 310.0), opt("--e-gauche", 500.0), opt("--e-pentane", 2000.0)
    rc, a, gauche = opt("--rc", 5.9098), opt("--a", 23.03), opt("--gauche", 67.5)
    kt_unit = t_k / 298.0                                 # the engine's energy unit is kT at 298 K
    states, sigma, omega = ris(14, t_k, e_g, e_p, gauche)
    w = np.array([s[0] for s in states])
    n_g = np.array([sum(1 for x in st if x) for st in itertools.product((0, 1, -1), repeat=11)])
    print("RIS: T = %.0f K, E_gauche = %.0f cal/mol (sigma = %.3f), E_pentane = %.0f cal/mol (omega = %.3f), gauche at %.1f deg" % (t_k, e_g, sigma, e_p, omega, gauche))
    print("  share of gauche bonds %.3f; all-trans chains of 14 carbons %.4f" % (float((w * n_g).sum() / w.sum()) / 11, w[0] / w.sum()))
    c = lambda i, n: list(range(i, i + n))                # n carbons from carbon i (0-based)
    print("\nbeads in a row          all-trans   mean r   sd      <cos theta>")
    cases = [("Et-Et", [c(4, 2), c(6, 2)]), ("Et-Et-Et", [c(4, 2), c(6, 2), c(8, 2)]), ("Et-Et-Et-Et", [c(3, 2), c(5, 2), c(7, 2), c(9, 2)]),
             ("Et-Pr-Et", [c(3, 2), c(5, 3), c(8, 2)]), ("Pr-Pr-Pr", [c(2, 3), c(5, 3), c(8, 3)]), ("Bu-Bu-Bu", [c(1, 4), c(5, 4), c(9, 4)]),
             ("Et-Et-Pr", [c(3, 2), c(5, 2), c(7, 3)]), ("Me-Et-Et", [c(4, 1), c(5, 2), c(7, 2)])]
    trans = states[0][1]
    res = {}
    for name, g in cases:
        m, v, ww, r = moments(states, g)
        rt = float(np.linalg.norm(trans[g[0]].mean(0) - trans[g[-1]].mean(0)))
        cos = ""
        if len(g) == 3:
            ca = np.array([np.dot(s[1][g[0]].mean(0) - s[1][g[1]].mean(0), s[1][g[2]].mean(0) - s[1][g[1]].mean(0)) /
                           np.linalg.norm(s[1][g[0]].mean(0) - s[1][g[1]].mean(0)) / np.linalg.norm(s[1][g[2]].mean(0) - s[1][g[1]].mean(0)) for s in states])
            cos = "%7.3f" % float((ww * ca).sum())
        print("  %-20s %7.3f   %7.3f  %6.3f  %s" % (name, rt, m, math.sqrt(v), cos))
        res[name] = (m, v, rt, g)
    print("\nspring between the outer beads of three in a row (bond lengths: the all-trans distances of --bonds geom)")
    print("beads           RIS mean, sd / A     k13 / (kT/A^2)   r0 / A    k13 / (engine units, r_c)   r0 / r_c    jointed chain without the spring: mean, sd / A")
    for name in ("Et-Et-Et", "Et-Pr-Et", "Pr-Pr-Pr", "Bu-Bu-Bu", "Et-Et-Pr", "Me-Et-Et"):
        m, v, rt, g = res[name]
        b1 = float(np.linalg.norm(trans[g[0]].mean(0) - trans[g[1]].mean(0)))
        b2 = float(np.linalg.norm(trans[g[1]].mean(0) - trans[g[2]].mean(0)))
        f = fit(m, v, b1, b2, a / kt_unit, rc)
        free = jointed(0.0, 0.0, b1, b2, a / kt_unit, rc)
        if f is None:
            print("  %-12s no spring found" % name)
            continue
        _, k, r0, mm, vv = f
        print("  %-12s %6.3f %6.3f        %8.3f       %7.3f        %8.2f              %7.4f      %6.3f %6.3f   (fit %6.3f %6.3f)" % (
            name, m, math.sqrt(v), k, r0, k * rc * rc * kt_unit, r0 / rc, free[0], math.sqrt(free[1]), mm, math.sqrt(vv)))


if __name__ == "__main__":
    main()
