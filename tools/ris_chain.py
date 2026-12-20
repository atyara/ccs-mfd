"""Bonded terms of alkyl chains for any decomposition into beads, from the real chain.

usage: python tools/ris_chain.py --write data/chains_x_310.txt [--t 310] [--units Et,Pr,Bu,MeAc]
           [--k-cap 150] [--rc 5.9098] [--spring] [--smooth 0.012] [--json data/ris_ref_310.json]
       (tools/ris_stiffness.py, the tool for chains of Et beads with capped springs, is unchanged)

The real chain is the rotational isomeric state model of tools/ris_stiffness.py (C-C 1.53 A,
C-C-C 112 degrees, gauche 500 cal/mol above trans, 2000 cal/mol more for g+g-), every state
weighted exactly, plus the thermal motion inside a state: Gaussian torsion (sd 11.9 degrees at
310 K) and bond angle (sd 4.0 degrees at 310 K). The two widths follow from the curvature of the
torsion potential at trans and from the bending constant of united-atom alkane force fields
(7204 K/rad^2 and 62500 K/rad^2; values quoted from memory of the TraPPE-UA model, to be checked).
Nothing comes from a simulation of a membrane.

A bead is the centre of n consecutive carbons: Et 2, Pr 3, Bu 4. MeAc, the ester bead that holds
C1 and C2 of the acyl chain, the ester oxygen and the glycerol carbon, is treated as 4 chain
atoms; the real ester group is stiffer (planar, trans), so terms with MeAc are an approximation.

Written for `mfd --chains FILE --exclude 13` (the bead repulsion of 1-2 and 1-3 pairs is taken
out, so the terms below are the whole interaction of these pairs):
  bond A B r0 k            harmonic, mean and variance of the distance of the two centres; k is
                           capped at --k-cap (engine units) for the time step, r0 corrected so that
                           the mean distance stays right
  bend A B C u_0 ... u_128 potential of the angle at B in kT on a uniform grid of cos theta from
                           -1 (straight) to 1: U = -ln P(cos theta) of the real chain; P is
                           smoothed with a Gaussian of sd --smooth in cos theta (the straight
                           all-trans state of a chain of Et beads is a peak too narrow for a
                           time step of 0.04: wider smoothing or a smaller step)
  angle A B C r0 k         (only with --spring, instead of bend) harmonic spring between the outer
                           beads with the mean and variance of their distance
"""
import itertools
import json
import math
import sys

import numpy as np

R_GAS = 1.98720425864e-3          # kcal / (mol K)
SIZE = {"Et": 2, "Pr": 3, "Bu": 4, "MeAc": 4}
NT = 129


def opt(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def build(tors, ang, bond=1.53):
    """Carbon positions (M, n, 3) for torsions (M, n - 3) and bond angles (M, n - 2) in radians
    (torsion pi = trans)."""
    m, nt = tors.shape
    n = nt + 3
    p = np.zeros((m, n, 3))
    p[:, 1, 0] = bond
    th = ang[:, 0]
    p[:, 2, 0] = bond - bond * np.cos(th)
    p[:, 2, 1] = bond * np.sin(th)
    for i in range(nt):
        a, b, c = p[:, i], p[:, i + 1], p[:, i + 2]
        bc = c - b
        bc /= np.linalg.norm(bc, axis=1)[:, None]
        nrm = np.cross(b - a, bc)
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        mm = np.cross(nrm, bc)
        th, phi = ang[:, i + 1], tors[:, i]
        p[:, i + 3] = c + bond * (-np.cos(th)[:, None] * bc + (np.sin(th) * np.cos(phi))[:, None] * mm + (np.sin(th) * np.sin(phi))[:, None] * nrm)
    return p


def weights(states, sigma, omega):
    """Statistical weights of torsion states (M, nt) with entries 0 (trans), +1, -1."""
    w = sigma ** (states != 0).sum(1).astype(float)
    opp = (states[:, 1:] * states[:, :-1] == -1).sum(1)
    return w * omega ** opp


class Ris:
    def __init__(self, t_k, e_g=500.0, e_p=2000.0, gauche=67.5, replicas=3, seed=1):
        kt = R_GAS * t_k * 1000.0
        self.t_k = t_k
        self.sigma, self.omega = math.exp(-e_g / kt), math.exp(-e_p / kt)
        self.gauche = math.radians(gauche)
        self.sd_tor = math.sqrt(t_k / 7204.0)
        self.sd_ang = math.sqrt(t_k / 62500.0)
        self.replicas = replicas
        self.samples = 1.5e6
        self.rng = np.random.default_rng(seed)

    def angles(self, states):
        """Torsions and bond angles with thermal motion for the states (M, nt)."""
        tors = np.where(states == 0, math.pi, states * self.gauche) + self.rng.normal(0.0, self.sd_tor, states.shape)
        ang = math.radians(112.0) + self.rng.normal(0.0, self.sd_ang, (states.shape[0], states.shape[1] + 1))
        return tors, ang

    def enumerate(self, n_carbon):
        """All states of a chain of n_carbon carbons, each with thermal motion, in batches until
        about `samples` chains are made: yields weights (M, summing to one over all batches) and
        positions (M, n, 3)."""
        st = np.array(list(itertools.product((0, 1, -1), repeat=n_carbon - 3)), dtype=np.int8)
        w = weights(st, self.sigma, self.omega)
        copies = max(self.replicas, int(math.ceil(self.samples / len(st))))
        per = max(1, min(copies, 200000 // len(st)))
        done = 0
        while done < copies:
            k = min(per, copies - done)
            yield np.tile(w, k) / (w.sum() * copies), build(*self.angles(np.tile(st, (k, 1))))
            done += k

    def sample(self, n_carbon, m):
        """m chains drawn with the exact weights (forward-backward over the transfer matrix)."""
        s, o = self.sigma, self.omega
        u = np.array([[1.0, s, s], [1.0, s, s * o], [1.0, s * o, s]])     # rows: previous state t, g+, g-
        nt = n_carbon - 3
        beta = np.ones((nt, 3))
        for i in range(nt - 2, -1, -1):
            beta[i] = u @ beta[i + 1]
        code = np.array([0, 1, -1], dtype=np.int8)
        idx = np.zeros((m, nt), dtype=np.int64)
        p0 = np.array([1.0, s, s]) * beta[0]
        idx[:, 0] = self.rng.choice(3, size=m, p=p0 / p0.sum())
        for i in range(1, nt):
            pr = u[idx[:, i - 1]] * beta[i][None, :]
            pr /= pr.sum(1)[:, None]
            r = self.rng.random(m)
            idx[:, i] = (r > pr[:, 0]).astype(np.int64) + (r > pr[:, 0] + pr[:, 1]).astype(np.int64)
        return build(*self.angles(code[idx]))


def centres(p, sizes, first=1):
    """Centres (M, len(sizes), 3) of consecutive units of the given numbers of carbons, starting at
    carbon `first`."""
    out, i = [], first
    for s in sizes:
        out.append(p[:, i:i + s].mean(1))
        i += s
    return np.stack(out, axis=1)


class Moments:
    """Weighted mean and sd, accumulated over batches."""

    def __init__(self):
        self.s = np.zeros(3)

    def add(self, w, x):
        self.s += [w.sum(), (w * x).sum(), (w * x * x).sum()]

    def get(self):
        m = self.s[1] / self.s[0]
        return float(m), math.sqrt(max(float(self.s[2] / self.s[0] - m * m), 0.0))


FINE = 2048


def bend_potential(h, width=0.012):
    """U(cos theta) / kT on the NT nodes from the histogram h of cos theta (FINE bins from -1 to 1):
    -ln of the smoothed density, zero at the minimum; where the real chain never goes the potential
    continues with the last slope (at least 6 kT per unit of cos theta)."""
    fine = FINE
    # Gaussian smoothing of this width (sd) in cos theta with reflecting ends
    sd = width * fine / 2.0
    k = np.arange(-int(4 * sd), int(4 * sd) + 1)
    g = np.exp(-0.5 * (k / sd) ** 2)
    g /= g.sum()
    pad = len(k) // 2
    ext = np.concatenate([h[pad - 1::-1], h, h[:-pad - 1:-1]])
    sm = np.convolve(ext, g, mode="same")[pad:pad + fine]
    centres_c = -1.0 + (np.arange(fine) + 0.5) * 2.0 / fine
    nodes = np.linspace(-1.0, 1.0, NT)
    p = np.interp(nodes, centres_c, sm)
    pmax = p.max()
    u = np.full(NT, np.nan)
    ok = p > pmax * math.exp(-9.0)
    u[ok] = -np.log(p[ok] / pmax)
    # the well-sampled range is one interval from the straight side; continue beyond it
    last = int(np.flatnonzero(ok).max())
    first = int(np.flatnonzero(ok).min())
    dn = nodes[1] - nodes[0]
    slope = max((u[last] - u[max(last - 4, first)]) / (dn * max(1, last - max(last - 4, first))), 6.0)
    for i in range(last + 1, NT):
        u[i] = u[last] + slope * (nodes[i] - nodes[last])
    for i in range(first - 1, -1, -1):
        u[i] = u[first]
    bad = np.isnan(u)
    if bad.any():                                           # holes inside the range
        u[bad] = np.interp(nodes[bad], nodes[~bad], u[~bad])
    return u - u.min()


def spring_fit(mean, sd, b1, b2):
    """Harmonic spring (r0 / A, k / (kT/A^2)) between the outer beads of two bonds of fixed lengths
    with this mean and sd of their distance: P(r) ~ r exp(-k (r - r0)^2 / 2), no bead repulsion."""
    r = np.linspace(abs(b1 - b2) + 1e-6, b1 + b2, 4000)

    def mom(k, r0):
        pr = r * np.exp(-0.5 * k * (r - r0) ** 2)
        pr /= pr.sum()
        m = float((pr * r).sum())
        return m, math.sqrt(float((pr * (r - m) ** 2).sum()))

    best = None
    for r0 in np.linspace(0.6 * (b1 + b2), 1.6 * (b1 + b2), 401):
        lo, hi = 0.0, 400.0
        for _ in range(60):
            k = 0.5 * (lo + hi)
            if mom(k, r0)[1] > sd:
                lo = k
            else:
                hi = k
        m, s = mom(k, r0)
        if abs(s - sd) < 0.02 * sd and (best is None or abs(m - mean) < best[0]):
            best = (abs(m - mean), r0, k, m, s)
    return best


def main():
    out = opt("--write", None, str)
    t_k = opt("--t", 310.0)
    rc = opt("--rc", 5.9098)
    k_cap = opt("--k-cap", 150.0)
    units = opt("--units", "Et,Pr,Bu,MeAc", str).split(",")
    spring = "--spring" in sys.argv
    kt_unit = t_k / 298.0
    ris = Ris(t_k, opt("--e-gauche", 500.0), opt("--e-pentane", 2000.0), replicas=int(opt("--replicas", 3)))
    # check of the builder: all-trans geometry
    tr = build(np.full((1, 5), math.pi), np.full((1, 6), math.radians(112.0)))[0]
    assert abs(np.linalg.norm(tr[2] - tr[0]) - 2.537) < 0.005 and abs(np.linalg.norm(tr[3] - tr[0]) - 3.90) < 0.02
    g = build(np.array([[math.radians(67.5)]]), np.full((1, 2), math.radians(112.0)))[0]
    assert abs(np.linalg.norm(g[3] - g[0]) - 3.0) < 0.15
    lines = ["# Bonded terms of alkyl chains from the real chain at %.0f K (tools/ris_chain.py: rotational isomeric" % t_k,
             "# states, E_gauche %.0f cal/mol, pentane effect %.0f cal/mol, thermal motion inside a state)," % (opt("--e-gauche", 500.0), opt("--e-pentane", 2000.0)),
             "# for mfd --chains FILE --exclude 13. Units: A, kT of the run. MeAc counts as 4 chain atoms.",
             "# bond A B r0 k: k capped at %.0f engine units (r_c = %.4f A); real chain in the comment" % (k_cap, rc),
             "# %s" % ("angle A B C r0 k: spring between the outer beads (mean and variance of the real chain)" if spring else
                       "bend A B C u_0 ... u_%d: U / kT of the angle at B on a uniform grid of cos theta from -1 to 1" % (NT - 1)),
             "# Trial of 2026-12-18, not part of the model."]
    ref = {"t_k": t_k, "sigma": ris.sigma, "omega": ris.omega, "bond": {}, "triple": {}, "r14": {}}
    chain_units = [u for u in units if u != "MeAc"]
    # bonds
    for a, b in itertools.combinations_with_replacement(units, 2):
        if a == "MeAc" and b == "MeAc":
            continue
        mo = Moments()
        for w, p in ris.enumerate(SIZE[a] + SIZE[b] + 2):
            c = centres(p, [SIZE[a], SIZE[b]])
            mo.add(w, np.linalg.norm(c[:, 1] - c[:, 0], axis=1))
        m, sd = mo.get()
        k_real = 1.0 / sd ** 2
        k = min(k_real, k_cap / (kt_unit * rc * rc))
        r0 = m - 2.0 / (k * m)                              # <r> = r0 + 2 kT / (k r0) for a stiff spring in 3D
        lines.append("bond %s %s %.4f %.4f   # real chain %.3f +- %.3f A, k %.1f kT/A^2 = %.0f engine units" % (a, b, r0, k, m, sd, k_real, k_real * kt_unit * rc * rc))
        ref["bond"]["%s-%s" % (a, b)] = [m, sd]
    # triples: centre a chain unit, outer beads any
    for b in chain_units:
        for a, c3 in itertools.combinations_with_replacement(units, 2):
            if a == "MeAc" and c3 == "MeAc":
                continue
            m13o, mco, mu, mv = Moments(), Moments(), Moments(), Moments()
            hist, straight = np.zeros(FINE), 0.0
            for w, p in ris.enumerate(SIZE[a] + SIZE[b] + SIZE[c3] + 2):
                c = centres(p, [SIZE[a], SIZE[b], SIZE[c3]])
                u, v = c[:, 0] - c[:, 1], c[:, 2] - c[:, 1]
                lu, lv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
                cos = (u * v).sum(1) / (lu * lv)
                m13o.add(w, np.linalg.norm(c[:, 2] - c[:, 0], axis=1))
                mco.add(w, cos)
                mu.add(w, lu)
                mv.add(w, lv)
                hist += np.histogram(cos, bins=FINE, range=(-1.0, 1.0), weights=w)[0]
                straight += float(w[cos < -0.95].sum())
            (m13, sd13), mc = m13o.get(), mco.get()[0]
            name = "%s-%s-%s" % (a, b, c3)
            ref["triple"][name] = {"r13": [m13, sd13], "cos": mc, "straight": straight}
            if spring:
                f = spring_fit(m13, sd13, mu.get()[0], mv.get()[0])
                if f is None:
                    lines.append("# angle %s %s %s: no spring found for %.3f +- %.3f A" % (a, b, c3, m13, sd13))
                else:
                    lines.append("angle %s %s %s %.4f %.4f   # real chain %.3f +- %.3f A (spring gives %.3f +- %.3f)" % (a, b, c3, f[1], f[2], m13, sd13, f[3], f[4]))
            else:
                ub = bend_potential(hist, opt("--smooth", 0.012))
                lines.append("# %s: outer beads %.3f +- %.3f A apart, <cos theta> %.3f, %.0f %% within 18 degrees of straight" % (name, m13, sd13, mc, 100 * straight))
                lines.append("bend %s %s %s %s" % (a, b, c3, " ".join("%.3f" % x for x in ub)))
    # distances along a chain of equal units (for the comparison with a run): sampled chains
    for u in chain_units:
        n = 4 * SIZE[u] + 2
        acc = {k: [] for k in ("r12", "r13", "r14", "s")}
        for _ in range(6):
            p = ris.sample(n, 60000)
            c = centres(p, [SIZE[u]] * 4)
            for sep in (1, 2, 3):
                acc["r1%d" % (sep + 1)].append(np.linalg.norm(c[:, sep] - c[:, 0], axis=1))
        ref["r14"][u] = {k: [float(np.mean(np.concatenate(v))), float(np.std(np.concatenate(v)))] for k, v in acc.items() if v}
        lines.append("# chain of %s beads, real chain: r12 %.2f +- %.2f, r13 %.2f +- %.2f, r14 %.2f +- %.2f A" % (
            (u,) + tuple(x for k in ("r12", "r13", "r14") for x in ref["r14"][u][k])))
    text = "\n".join(lines) + "\n"
    if out:
        with open(out, "w", encoding="ascii", newline="\n") as fh:
            fh.write(text)
        print("wrote %s (%d lines)" % (out, len(lines)))
    for ln in lines:
        print(ln if len(ln) < 200 else ln[:160] + " ...")
    js = opt("--json", None, str)
    if js:
        with open(js, "w", encoding="ascii", newline="\n") as fh:
            json.dump(ref, fh, indent=1)


if __name__ == "__main__":
    main()
