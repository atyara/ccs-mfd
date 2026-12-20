"""PDB structure -> MFD protein model (thesis ch. 3.2 and 7).

One alpha-C ("backbone") fragment per residue with the side-chain fragments of the
amino-acid table of the thesis particle set AA_V01 (data/AA_V01.txt, [Amino acids]),
charge states at a given pH from the pKa rules of that table:
  N terminus  TN rule replaces the backbone fragment of the first residue (MeNH2PBB, AzolidPBB)
  C terminus  TC rule appends the acid fragment (HAcNBB) after the last residue
  side chains SCB rule (residue bound in a protein), disulfides (SSBOND) -> MeSHSS ring closure
Probes replace the backbone fragment by its PD<n> variant (MeAcNHBB -> MeAcNHPD<n>).
An optional His tag (n His) is appended to a chain end; its alpha-C positions are made up
(self-avoiding walk with 3.8 A steps over the protein surface, deterministic) and it gets no
stabilisation potentials (group -1).

usage: python -I tools/pdb2mfd.py <pdb> --chains B --out models/cam.txt [--name CaM]
          [--probes 1,50,100,144] [--groups AB:0] [--his-tag B:C:8] [--ph 7.4]
  --chains    chains of the molecule in this order (several chains = parts <...> of one molecule)
  --probes    backbone fragment numbers (1-based, molecule order) that become probe 1, 2, ...
  --groups    stabilisation groups: "AB:0" = chains A and B in group 0; default: one group per chain
  --his-tag   chain:end:n, end N or C (e.g. B:C:8 = 8 His after the C terminus of chain B)

The PDB file is read as data only. Output: plain text read by `mfd protein --model`:
  name <name>
  spices <fSMILES>
  res <k> <chain> <resnum> <aa> <group> <probe> <x> <y> <z>   (alpha-C, Angstrom; one line per
                                                              backbone fragment, molecule order)
"""
import argparse
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AA_FILE = os.path.join(HERE, "..", "data", "AA_V01.txt")
THREE = {}  # three-letter -> one-letter


def read_table(path):
    """[Amino acids] rows and the fragment charges of the particle set."""
    rows, frags, sec = {}, {}, None
    with open(path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("[") and s.endswith("]"):
                sec = s
                continue
            if not s or s.startswith("#"):
                continue
            if sec == "[Particle description]":
                t = s.split()
                frags[t[0]] = float(t[3])  # charge
            elif sec == "[Amino acids]":
                t = s.split()
                one, three, spices, rules = t[0], t[1].upper(), t[3], t[4] if len(t) > 4 else ""
                THREE[three] = one
                rule = {}
                for item in rules.split(";"):
                    if "&" not in item:
                        continue
                    key, rest = item.split("&", 1)
                    cond, forms = rest.split("?", 1)
                    if key == "SS":
                        rule["SS"] = (cond, forms)
                    else:
                        a, b = forms.split(":")
                        rule[key] = (float(cond), a.rstrip("+-"), b.rstrip("+-"))
                bb, side = spices, []
                if "(" in spices:
                    bb, rest = spices.split("(", 1)
                    side = rest.rstrip(")").split("-")
                rows[one] = dict(bb=bb, side=side, rule=rule)
    return rows, frags


def choose(rule, ph):
    pka, prot, deprot = rule
    return prot if ph < pka else deprot


def read_pdb(path, chains):
    """alpha-C per residue (first altloc) and SSBOND pairs, for the given chains."""
    res = {c: [] for c in chains}
    seen = set()
    ss = []
    with open(path, encoding="ascii", errors="replace") as f:
        for ln in f:
            rec = ln[:6]
            if rec == "SSBOND":
                c1, n1, c2, n2 = ln[15], int(ln[17:21]), ln[29], int(ln[31:35])
                ss.append(((c1, n1), (c2, n2)))
            elif rec == "ATOM  " and ln[12:16].strip() == "CA":
                c = ln[21]
                if c not in res:
                    continue
                key = (c, int(ln[22:26]), ln[26])
                if key in seen:  # alternate location: keep the first
                    continue
                seen.add(key)
                aa = THREE.get(ln[17:20].upper())
                if aa is None:
                    sys.exit(f"{path}: residue {ln[17:20]} {key} is not in the amino-acid table")
                res[c].append(dict(chain=c, num=key[1], aa=aa, ca=(float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))))
            elif rec == "ENDMDL":
                break
    ss = [p for p in ss if p[0][0] in res and p[1][0] in res]
    return res, ss


def tag_walk(start, centroid, others, n, seed):
    """n alpha-C positions from `start`: 3.8 A steps, at least 4.2 A from every other alpha-C,
    as close to the protein surface (distance `r_s` from the centroid) as possible."""
    rng = random.Random(seed)
    r_s = max(math.dist(p, centroid) for p in others)
    pts, cur = [], start
    for _ in range(n):
        best = None
        for _ in range(400):
            v = [rng.gauss(0, 1) for _ in range(3)]
            nv = math.sqrt(sum(x * x for x in v))
            q = tuple(cur[k] + 3.8 * v[k] / nv for k in range(3))
            if any(math.dist(q, o) < 4.2 for o in others + pts if math.dist(o, cur) > 1e-6):
                continue
            score = abs(math.dist(q, centroid) - r_s)
            if best is None or score < best[0]:
                best = (score, q)
        if best is None:
            sys.exit("his tag: no free position")
        cur = best[1]
        pts.append(cur)
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb")
    ap.add_argument("--chains", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--probes", default="")
    ap.add_argument("--groups", default="")
    ap.add_argument("--his-tag", default="")
    ap.add_argument("--ph", type=float, default=7.4)
    a = ap.parse_args()
    rows, frags = read_table(AA_FILE)
    chains = list(a.chains)
    res, ss = read_pdb(a.pdb, chains)
    group = {c: k for k, c in enumerate(chains)}
    if a.groups:
        for item in a.groups.split(","):
            cs, g = item.split(":")
            for c in cs:
                group[c] = int(g)
    # His tag: extra residues with made-up alpha-C positions, no potentials
    tag = {}
    if a.his_tag:
        c, end, n = a.his_tag.split(":")
        allca = [r["ca"] for cc in chains for r in res[cc]]
        cen = tuple(sum(p[k] for p in allca) / len(allca) for k in range(3))
        anchor = res[c][-1] if end == "C" else res[c][0]
        pts = tag_walk(anchor["ca"], cen, allca, int(n), seed=7)
        tr = [dict(chain=c, num=0, aa="H", ca=p, tag=True) for p in pts]
        if end == "C":
            for k, r in enumerate(tr):
                r["num"] = anchor["num"] + 1 + k
            res[c] = res[c] + tr
        else:
            for k, r in enumerate(tr):
                r["num"] = anchor["num"] - 1 - k
            res[c] = tr[::-1] + res[c]
        tag = dict(chain=c, end=end, n=int(n))
    # disulfide ring labels
    label = {}
    for k, (p, q) in enumerate(ss, start=1):
        label[p] = k
        label[q] = k
    order = [r for c in chains for r in res[c]]
    probes = {int(x): k for k, x in enumerate(a.probes.split(","), start=1) if x}
    for i in probes:
        if not 1 <= i <= len(order):
            sys.exit(f"probe {i} outside 1..{len(order)}")
    parts, lines, k = [], [], 0
    charge = 0
    for c in chains:
        toks = []
        rr = res[c]
        for j, r in enumerate(rr):
            k += 1
            row = rows[r["aa"]]
            bb = row["bb"]
            side = list(row["side"])
            rule = row["rule"]
            if j == 0:
                bb = choose(rule["TN"], a.ph)
            # side chain charge state (bound residue)
            if "SCB" in rule:
                pka, x, y = rule["SCB"]
                pick = choose(rule["SCB"], a.ph)
                side = [pick if t in (x, y) else t for t in side]
            if (c, r["num"]) in label and not r.get("tag"):
                ref, ss_name = rule["SS"]
                side = [f"{ss_name}[{label[(c, r['num'])]}]" if t == ref else t for t in side]
            if k in probes:
                if not bb.endswith("BB"):
                    sys.exit(f"probe on {bb}")
                bb = bb[:-2] + f"PD{probes[k]}"
            for t in [bb] + side:
                base = t.split("[")[0]
                if base not in frags:
                    sys.exit(f"fragment {base} (residue {c}{r['num']} {r['aa']}) is not in the particle set")
            tok = bb + ("(" + "-".join(side) + ")" if side else "")
            toks.append(tok)
            g = -1 if r.get("tag") else group[c]
            x, y, z = r["ca"]
            lines.append(f"res {k} {c} {r['num']} {r['aa']} {g} {probes.get(k, 0)} {x:.3f} {y:.3f} {z:.3f}")
        toks.append(choose(rows[rr[-1]["aa"]]["rule"]["TC"], a.ph))
        parts.append("-".join(toks))
    spices = parts[0] if len(parts) == 1 else "".join(f"<{p}>" for p in parts)
    # net charge from the fragment charges of the particle set
    for t in spices.replace("<", "-").replace(">", "-").replace("(", "-").replace(")", "-").split("-"):
        base = t.split("[")[0]
        if base:
            charge += frags[base]
    charge = int(round(charge))
    name = a.name or os.path.splitext(os.path.basename(a.pdb))[0]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(f"# pdb2mfd: {os.path.basename(a.pdb)} chains {a.chains}, pH {a.ph}, AA_V01 amino-acid table\n")
        f.write(f"# residues {len(order)}, disulfides {len(ss)}, probes {a.probes or '-'}, net charge {charge:+d}")
        f.write(f", his tag {tag['n']} at {tag['chain']}-{tag['end']}\n" if tag else "\n")
        f.write(f"name {name}\nspices {spices}\n")
        f.write("\n".join(lines) + "\n")
    print(f"{a.out}: {name}, {len(order)} residues, {sum(len(p.split('-')) for p in parts)} main-chain tokens, "
          f"{len(ss)} disulfides, net charge {charge:+d}, probes {probes}")


if __name__ == "__main__":
    main()
