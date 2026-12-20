"""Sigma profile of a repeat unit as the difference of two molecules (e.g. the ethylene oxide
unit -CH2-CH2-O- = diglyme - 1,2-dimethoxyethane), written in the format of the other profiles.

usage: python tools/diff_profile.py <longer.sigma> <shorter.sigma> <out.sigma> <name>

The profile of a molecule is the sum of its surface segments, so the difference of two members
of a homologous series is the profile of the unit they differ by, with the end groups removed
(the same step that gives the CH2 increment from hexane and butane). Bins where the difference
is negative (a segment that moved to a neighbouring bin) are set to zero and reported.
"""
import json
import sys

import numpy as np


def read(path):
    lines = open(path, encoding="ascii", errors="replace").read().splitlines()
    meta = json.loads(lines[0].split("meta:", 1)[1])
    rows = np.array([[float(x) for x in l.split()] for l in lines[1:] if l.strip() and not l.startswith("#")])
    return meta, rows, [l for l in lines[1:] if l.startswith("#")]


def main():
    a, b, out, name = sys.argv[1:5]
    ma, ra, comments = read(a)
    mb, rb, _ = read(b)
    assert np.allclose(ra[:, 0], rb[:, 0])
    d = ra[:, 1] - rb[:, 1]
    neg = float(-d[d < 0].sum())
    d = np.clip(d, 0.0, None)
    meta = {"name": name, "area [A^2]": float(d.sum()), "volume [A^3]": ma["volume [A^3]"] - mb["volume [A^3]"],
            "source": "tools/diff_profile.py: %s minus %s" % (ma.get("name"), mb.get("name")), "charge [e]": 0,
            "negative area set to zero [A^2]": neg, "method": ma.get("method", "")}
    # dispersion parameter of the unit (COSMO-SAC-dsp): mean over the atoms the two molecules differ by
    if ma.get("disp. sum [K]") is not None and mb.get("disp. sum [K]") is not None and ma["disp. atoms"] > mb["disp. atoms"]:
        meta["disp. flag"] = ma["disp. flag"]
        meta["disp. sum [K]"] = ma["disp. sum [K]"] - mb["disp. sum [K]"]
        meta["disp. atoms"] = ma["disp. atoms"] - mb["disp. atoms"]
        meta["disp. e/kB [K]"] = meta["disp. sum [K]"] / meta["disp. atoms"]
    with open(out, "w", encoding="ascii", newline="\n") as fh:
        fh.write("# meta: " + json.dumps(meta) + "\n" + "\n".join(comments) + "\n")
        fh.write("\n".join("%.4f %.10f" % (s, v) for s, v in zip(ra[:, 0], d)) + "\n")
    print("wrote %s: area %.2f A^2, volume %.1f A^3, %.2f A^2 negative set to zero" % (out, d.sum(), meta["volume [A^3]"], neg))


if __name__ == "__main__":
    main()
