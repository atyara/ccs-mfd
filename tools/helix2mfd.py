"""Protein model file (format of tools/pdb2mfd.py) for a peptide as an ideal alpha-helix.

usage: python tools/helix2mfd.py <name> <one-letter sequence> <out file> [--amide]

Alpha-C positions of an ideal alpha-helix (radius 2.3 A, 100 degrees and 1.5 A rise per
residue); fragments from the amino-acid table of AA_V01 at pH 7.4 (Lys, Arg and the N-terminus
protonated, Asp, Glu and the C-terminus deprotonated, His uncharged). --amide: amidated
C-terminus (an acetamide fragment in place of the acetate). All residues form one
stabilisation group, so the backbone springs of the engine keep the helix.
"""
import math
import sys

SIDE = {"A": "Me", "R": "Pr-GuanidineP", "N": "AcNH2", "D": "HAcN", "C": "MeSH", "E": "Me-HAcN", "Q": "Me-AcNH2", "G": "",
        "H": "Me-Imidazole", "I": "Et-Et", "L": "Me-Pr", "K": "Pr-MeNH2P", "M": "Et-MeSH", "F": "Me-Ph", "S": "MeOH",
        "T": "PrOH", "W": "Me-Pyrrole-Ph", "Y": "Me-PhOH", "V": "Pr"}
CHARGE = {"R": 1, "K": 1, "D": -1, "E": -1}


def main():
    name, seq, out = sys.argv[1:4]
    amide = "--amide" in sys.argv
    if "P" in seq:
        sys.exit("proline is not handled (it breaks a helix)")
    toks = []
    for k, aa in enumerate(seq):
        bb = "MeNH2PBB" if k == 0 else "MeAcNHBB"
        toks.append(bb + ("(%s)" % SIDE[aa] if SIDE[aa] else ""))
    toks.append("AcNH2" if amide else "HAcNBB")
    q = 1 + sum(CHARGE.get(a, 0) for a in seq) - (0 if amide else 1)
    lines = ["# helix2mfd: %s, ideal alpha-helix, pH 7.4, AA_V01 amino-acid table%s" % (seq, ", amidated C-terminus" if amide else ""),
             "# residues %d, net charge %+d" % (len(seq), q), "name " + name, "spices " + "-".join(toks)]
    for k, aa in enumerate(seq):
        phi = math.radians(100.0 * k)
        lines.append("res %d A %d %s 0 0 %.3f %.3f %.3f" % (k + 1, k + 1, aa, 2.3 * math.cos(phi), 2.3 * math.sin(phi), 1.5 * k))
    with open(out, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote %s: %d residues, net charge %+d" % (out, len(seq), q))


if __name__ == "__main__":
    main()
