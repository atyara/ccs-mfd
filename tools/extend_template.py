"""Add an uncharged fragment to a particle-set template for tools/cosmo_aij.py write.

usage: python tools/extend_template.py <template in> <template out> <name> <description> <mass g/mol> <proxy>

cosmo_aij.py write takes the particle list, the variants and the charged-fragment rules from a
template set (AA_V01) and replaces its a_ij. A fragment that AA_V01 does not have (DME, the
ethylene oxide unit) needs its rows in the template first. They are written here with the
values of a proxy fragment (for DME: ethanol, its isomer, as in the thesis surfactant runs),
through the same rules, so that the rule check of `write` passes; `write` then replaces every
one of them by the COSMO-SAC value. The fragment volume column (solvent-accessible volume,
used only by the MFsim length unit) is the proxy's.
"""
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
import cosmo_aij as ca  # noqa: E402


def main():
    src, dst, name, desc, mass, proxy = sys.argv[1:7]
    lines, names, charge, temps, pairs = ca.read_particle_set(src)
    if name in names:
        sys.exit(f"{name} is already in {src}")
    old = [{} for _ in temps]
    for _, p, q, v in pairs:
        for t in range(len(temps)):
            old[t][(p, q)] = old[t][(q, p)] = v[t]

    def a0(t):
        def f(a, b):
            a2, b2 = (proxy if x == name else x for x in (a, b))
            if a2 == b2:
                return ca.A_II
            return old[t][(a2, b2)]
        return f
    charge2 = dict(charge)
    charge2[name] = 0
    new_rows = ["%s_%s" % (name, name) + " " + " ".join("%.4f" % ca.A_II for _ in temps)]
    for x in names:
        vals = []
        for t in range(len(temps)):
            r = ca.rule(name, x, charge2, a0(t))
            if r is None:
                sys.exit(f"no rule for {name}_{x}")
            vals.append(r)
        new_rows.append("%s_%s" % (name, x) + " " + " ".join("%.4f" % v for v in vals))
    proxy_line = next(l for l in lines if l.split()[:1] == [proxy])
    f = proxy_line.split()
    part = "%-10s %-17s %-9s %-6s %-11s %-11s %-15s %s" % (name, desc, f[2], 0, mass, f[5], f[6], f[7])
    out = []
    for l in lines:
        if l.strip() == "[/Particle description]":
            out.append(part)
        if l.strip() == "[/Particle interactions]":
            out.extend(new_rows)
        out.append(l)
    with open(dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"wrote {dst}: {name} added with the rows of {proxy} ({len(new_rows)} pairs)")


if __name__ == "__main__":
    main()
