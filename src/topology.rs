//! fSMILES ("fragment SMILES") – the line notation of the thesis (chapter 3.1.1,
//! appendix 11.3) that describes a molecule as a graph of molecular fragments.
//!
//! Supported:
//! * fragment names (`[A-Za-z][A-Za-z0-9]*`) with optional repeat count (`6Et` = 6 Et in a row)
//! * `-` bonds of the main chain, `(`/`)` (nested) branches
//! * `[n]` ring closures, `[START]` / `[END]` orientation markers
//! * `<...>` distinct (unbonded) parts of one molecule
//!
//! Monomer blocks (`{...}`, `#label`) are not needed for lipids and are rejected.

use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug)]
pub struct MoleculeTemplate {
    pub name: String,
    pub fsmiles: String,
    /// Fragment name of every bead.
    pub beads: Vec<String>,
    pub bonds: Vec<(u32, u32)>,
    pub start: Option<u32>,
    pub end: Option<u32>,
}

impl MoleculeTemplate {
    pub fn n_beads(&self) -> usize {
        self.beads.len()
    }

    pub fn neighbors(&self) -> Vec<Vec<u32>> {
        let mut nb = vec![Vec::new(); self.beads.len()];
        for &(a, b) in &self.bonds {
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
        nb
    }

    /// Graph distance of every bead from `root`.
    pub fn bfs_depth(&self, root: u32) -> Vec<u32> {
        let nb = self.neighbors();
        let mut depth = vec![u32::MAX; self.beads.len()];
        let mut q = VecDeque::new();
        depth[root as usize] = 0;
        q.push_back(root);
        while let Some(v) = q.pop_front() {
            for &w in &nb[v as usize] {
                if depth[w as usize] == u32::MAX {
                    depth[w as usize] = depth[v as usize] + 1;
                    q.push_back(w);
                }
            }
        }
        depth
    }

    /// Path START -> END (inclusive) if both markers exist.
    pub fn start_end_path(&self) -> Option<Vec<u32>> {
        let (s, e) = (self.start?, self.end?);
        let nb = self.neighbors();
        let mut prev = vec![u32::MAX; self.beads.len()];
        let mut seen = vec![false; self.beads.len()];
        let mut q = VecDeque::new();
        seen[s as usize] = true;
        q.push_back(s);
        while let Some(v) = q.pop_front() {
            if v == e {
                break;
            }
            for &w in &nb[v as usize] {
                if !seen[w as usize] {
                    seen[w as usize] = true;
                    prev[w as usize] = v;
                    q.push_back(w);
                }
            }
        }
        if !seen[e as usize] {
            return None;
        }
        let mut path = vec![e];
        let mut v = e;
        while v != s {
            v = prev[v as usize];
            path.push(v);
        }
        path.reverse();
        Some(path)
    }
}

impl MoleculeTemplate {
    /// Same molecule with every fragment name mapped by `f` (e.g. thesis spelling ->
    /// particle-set spelling).
    pub fn renamed(mut self, f: impl Fn(&str) -> &str) -> Self {
        for b in self.beads.iter_mut() {
            *b = f(b).to_string();
        }
        self
    }

    /// Net formal charge with the given charge lookup.
    pub fn net_charge(&self, q: impl Fn(&str) -> f32) -> f32 {
        self.beads.iter().map(|b| q(b)).sum()
    }
}

/// Lipid of thesis table 6.1 or molecule of [`extra_molecules`] by name.
pub fn thesis_lipid(name: &str) -> Result<MoleculeTemplate, String> {
    let fs = molecule_library().into_iter().find(|(n, _)| *n == name).ok_or(format!("unknown lipid {name}"))?.1;
    parse_fsmiles(name, fs)
}

/// Amphiphiles and oils beyond thesis table 6.1, built from fragments of the particle set
/// (particle-set spelling). Chains follow the lipids: Et = two carbons, the oleoyl chain as in DOPC.
///   DMPG       dimyristoyl-phosphatidylglycerol (charge -1): the head glycerol as EtOH + MeOH
///   DMPS       dimyristoyl-phosphatidylserine (charge -1): head as PS of table 6.1, tails of DMPC
///   OLA / OLN  oleic acid / oleate: acetic acid (C1, C2) + Et + Pr + CisButene + 3 Et + Me = C18:1
///   DEA / DEN  decanoic acid / decanoate
///   C12E6      hexaethylene glycol dodecyl ether: MeOH + 6 DME + 5 Et + Me (the head as in
///              thesis fig. 4.3, the tail in C2 beads)
///   C12, C16   dodecane, hexadecane
///   LMPC       1-myristoyl-lysophosphatidylcholine: DMPC without one chain, the free glycerol
///              carbon with its hydroxyl group as MeOH
///   DPC        dodecylphosphocholine
pub fn extra_molecules() -> Vec<(&'static str, &'static str)> {
    vec![
        ("DMPG", "MeOH[START]-EtOH-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        ("DMPS", "HAcN[START](MeNH2P)-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        // diagnosis of the PS head (2026-12-10): the same head with the carboxyl group protonated
        // (net charge 0), and phosphatidylethanolamine (the ammonium of PS on the phosphate of PC)
        ("DMPSH", "HAc[START](MeNH2P)-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        ("DMPE", "MeNH2P[START]-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        // phosphatidylserine with the serine part as one bead (AA_C07): glycine zwitterion = C-alpha,
        // -NH3+ and -COO-; the C-beta is a methyl group of the phosphate bead. No carbon is counted
        // twice (DMPS counts C-alpha in the acetate and in the methylammonium bead), 16 beads as DMPC,
        // net charge -1 on the phosphate
        ("DMPSZ", "GlyZ[START]-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        ("OLA", "HAc[START]-Et-Pr-CisButene-3Et-Me[END]"),
        ("OLN", "HAcN[START]-Et-Pr-CisButene-3Et-Me[END]"),
        ("DEA", "HAc[START]-3Et-Et[END]"),
        ("DEN", "HAcN[START]-3Et-Et[END]"),
        ("C12E6", "MeOH[START]-6DME-5Et-Me[END]"),
        // the same with the in-chain ethylene oxide unit EO of AA_C06 in place of dimethyl ether
        ("C12EO6", "MeOH[START]-6EO-5Et-Me[END]"),
        ("C12", "Et[START]-4Et-Et[END]"),
        ("C16", "Et[START]-6Et-Et[END]"),
        ("LMPC", "TriMeNP[START]-DMPN(MeOH)-MeAc-6Et[END]"),
        ("DPC", "TriMeNP[START]-DMPN-6Et[END]"),
    ]
}

/// Trial of 2026-12-18 (chain geometry): the same lipids with other decompositions of the alkyl
/// chains. The ester bead MeAc holds C1 and C2 of the acyl chain, as in DMPC = `MeAc-6Et` (C14);
/// by that count `DPPC` of table 6.1 (`MeAc-8Et`) is a C18 chain. Suffix 2 / 3 / 4: chains of Et
/// (C2), Pr (C3), Bu (C4) beads.
///   DMPC3, DMPE3   C14 = MeAc + 4 Pr          DMPC4, DMPE4   C14 = MeAc + 3 Bu
///   DPPC2          C16 = MeAc + 7 Et          DPPC3 = MeAc + 4 Pr + Et, DPPC4 = MeAc + 3 Bu + Et
///   DMPC2, DMPE2   DMPC and DMPE in particle-set spelling (Et chains)
///   C12P, C12B     dodecane as 4 Pr and as 3 Bu (C12 is 6 Et)
pub fn chain_molecules() -> Vec<(&'static str, &'static str)> {
    vec![
        ("DMPC2", "TriMeNP[START]-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        ("DMPE2", "MeNH2P[START]-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        ("DPPC2", "TriMeNP[START]-DMPN(MeAc-7Et)(MeAc-7Et[END])"),
        ("DMPC3", "TriMeNP[START]-DMPN(MeAc-4Pr)(MeAc-4Pr[END])"),
        ("DMPE3", "MeNH2P[START]-DMPN(MeAc-4Pr)(MeAc-4Pr[END])"),
        ("DPPC3", "TriMeNP[START]-DMPN(MeAc-4Pr-Et)(MeAc-4Pr-Et[END])"),
        ("DMPC4", "TriMeNP[START]-DMPN(MeAc-3Bu)(MeAc-3Bu[END])"),
        ("DMPE4", "MeNH2P[START]-DMPN(MeAc-3Bu)(MeAc-3Bu[END])"),
        ("DPPC4", "TriMeNP[START]-DMPN(MeAc-3Bu-Et)(MeAc-3Bu-Et[END])"),
        ("C12P", "Pr[START]-2Pr-Pr[END]"),
        ("C12B", "Bu[START]-Bu-Bu[END]"),
    ]
}

/// Table 6.1, [`extra_molecules`] and [`chain_molecules`].
pub fn molecule_library() -> Vec<(&'static str, &'static str)> {
    let mut v = thesis_lipids();
    v.extend(extra_molecules());
    v.extend(chain_molecules());
    v
}

/// Membrane compositions of thesis ch. 6 (van Meer et al.): (lipid, fraction). PC is
/// split equally into DMPC, DPPC, DOPC and POPC (the thesis does not give the split),
/// PE is POPE and PI is PIP2 (the only PE / PI species of table 6.1).
pub fn membrane_composition(kind: &str) -> Result<Vec<(&'static str, f64)>, String> {
    let pc = |f: f64| [("DMPC", f / 4.0), ("DPPC", f / 4.0), ("DOPC", f / 4.0), ("POPC", f / 4.0)];
    let mut v: Vec<(&'static str, f64)> = Vec::new();
    match kind.to_ascii_lowercase().as_str() {
        "er" => {
            v.extend(pc(0.50));
            v.extend([("POPE", 0.30), ("PIP2", 0.15), ("PS", 0.05)]);
        }
        "mito" | "mitochondrion" => {
            v.extend(pc(0.50));
            v.extend([("POPE", 0.30), ("PIP2", 0.10), ("CL", 0.10)]);
        }
        "plasma" => {
            v.extend(pc(0.40));
            v.extend([("POPE", 0.20), ("PIP2", 0.05), ("PS", 0.10), ("SM", 0.25)]);
        }
        "dmpc" => v.push(("DMPC", 1.0)),
        _ if kind.contains('=') => {
            // "DMPC=0.75,DMPG=0.25": molecules of the library with their fractions
            for item in kind.split(',') {
                let (n, f) = item.split_once('=').ok_or(format!("--mix {item}: expected name=fraction"))?;
                let name = molecule_library().into_iter().find(|(l, _)| l.eq_ignore_ascii_case(n.trim())).ok_or(format!("unknown molecule {n}"))?.0;
                let f: f64 = f.trim().parse().map_err(|_| format!("--mix {item}: bad fraction"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("--mix {item}: expected a finite, non-negative fraction"));
                }
                if f > 0.0 {
                    // Round once per species even when a name occurs more than once.
                    if let Some((_, sum)) = v.iter_mut().find(|(n, _)| *n == name) {
                        *sum += f;
                    } else {
                        v.push((name, f));
                    }
                }
            }
            if v.is_empty() {
                return Err(format!("--mix {kind}: no molecule with a positive fraction"));
            }
            if !v.iter().map(|(_, f)| f).sum::<f64>().is_finite() {
                return Err(format!("--mix {kind}: total fraction too large"));
            }
        }
        _ => {
            // a single molecule of the library
            let name = molecule_library().into_iter().find(|(n, _)| n.eq_ignore_ascii_case(kind)).ok_or(format!("unknown lipid {kind}"))?.0;
            v.push((name, 1.0));
        }
    }
    Ok(v)
}

pub fn parse_fsmiles(name: &str, s: &str) -> Result<MoleculeTemplate, String> {
    let c: Vec<char> = s.chars().filter(|ch| !ch.is_whitespace()).collect();
    let mut beads: Vec<String> = Vec::new();
    let mut bonds: Vec<(u32, u32)> = Vec::new();
    let mut start = None;
    let mut end = None;
    let mut current: Option<u32> = None;
    let mut stack: Vec<Option<u32>> = Vec::new();
    let mut rings: HashMap<u32, u32> = HashMap::new();
    let mut i = 0usize;
    let err = |i: usize, msg: &str| format!("fSMILES '{s}' at position {i}: {msg}");

    while i < c.len() {
        let ch = c[i];
        match ch {
            '-' => i += 1,
            '(' => {
                if current.is_none() {
                    return Err(err(i, "branch without preceding fragment"));
                }
                stack.push(current);
                i += 1;
            }
            ')' => {
                current = stack.pop().ok_or_else(|| err(i, "unbalanced ')'"))?;
                i += 1;
            }
            '<' | '>' => {
                if !stack.is_empty() {
                    return Err(err(i, "part delimiter inside branch"));
                }
                current = None;
                i += 1;
            }
            '[' => {
                let close = c[i..].iter().position(|&x| x == ']').ok_or_else(|| err(i, "missing ']'"))? + i;
                let content: String = c[i + 1..close].iter().collect();
                let cur = current.ok_or_else(|| err(i, "attribute without fragment"))?;
                match content.as_str() {
                    "START" => start = Some(cur),
                    "END" => end = Some(cur),
                    _ => {
                        let label: u32 = content.parse().map_err(|_| err(i, &format!("unknown attribute [{content}]")))?;
                        if let Some(other) = rings.remove(&label) {
                            bonds.push((other, cur));
                        } else {
                            rings.insert(label, cur);
                        }
                    }
                }
                i = close + 1;
            }
            '{' | '}' | '#' => return Err(err(i, "monomer notation is not supported")),
            _ if ch.is_ascii_alphanumeric() => {
                let mut count = 1u32;
                if ch.is_ascii_digit() {
                    let j0 = i;
                    while i < c.len() && c[i].is_ascii_digit() {
                        i += 1;
                    }
                    count = c[j0..i].iter().collect::<String>().parse().map_err(|_| err(j0, "bad count"))?;
                    if i >= c.len() || !c[i].is_ascii_alphabetic() {
                        return Err(err(i, "count must be followed by a fragment name"));
                    }
                }
                let j0 = i;
                while i < c.len() && c[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let frag: String = c[j0..i].iter().collect();
                for _ in 0..count {
                    let idx = beads.len() as u32;
                    beads.push(frag.clone());
                    if let Some(cur) = current {
                        bonds.push((cur, idx));
                    }
                    current = Some(idx);
                }
            }
            _ => return Err(err(i, &format!("unexpected character '{ch}'"))),
        }
    }
    if !stack.is_empty() {
        return Err(format!("fSMILES '{s}': unbalanced '('"));
    }
    if !rings.is_empty() {
        return Err(format!("fSMILES '{s}': unclosed ring label(s)"));
    }
    if beads.is_empty() {
        return Err(format!("fSMILES '{s}': empty"));
    }
    Ok(MoleculeTemplate { name: name.to_string(), fsmiles: s.to_string(), beads, bonds, start, end })
}

/// The membrane lipids of thesis table 6.1.
pub fn thesis_lipids() -> Vec<(&'static str, &'static str)> {
    vec![
        ("DMPC", "TriMeNH2P[START]-DMPN(MeAc-6Et)(MeAc-6Et[END])"),
        ("DPPC", "TriMeNH2P[START]-DMPN(MeAc-8Et)(MeAc-8Et[END])"),
        ("DOPC", "TriMeNH2P[START]-DMPN(MeAc-Et-Pr-CisButene-3Et-Pr)(MeAc-Et-Pr-CisButene-3Et-Pr[END])"),
        ("POPC", "TriMeNH2P[START]-DMPN(MeAc-8Et)(MeAc-Et-Pr-CisButene-2Et-Pr[END])"),
        ("POPE", "MeNH2P[START]-DMPN(MeAc-Et-Pr-CisButene-2Et-Pr)(MeAc-8Et[END])"),
        (
            "CL",
            "DMPN(MeAc-Et-Pr-CisButene-CisButene-2Et)(MeAc-Et-Pr-CisButene-CisButene-2Et)-MeOH[START]-DMPN(MeAc-Et-Pr-CisButene-CisButene-2Et)(MeAc-Et-Pr-CisButene-CisButene-2Et[END])",
        ),
        // Table 6.1 has START on the tail end and END on a ring phosphate, the reverse of
        // every other lipid; swapped here so that the builders put the head group outwards.
        ("PIP2", "DMPN[1](MeAc-8Et)(4CisButene-Et[END])-MeOH-DMPN-DMPN[START]-MeOH-MeOH[1]"),
        ("PS", "HAcN[START](MeNH2P)-DMPN(MeAc-9Et)(MeAc-9Et[END])"),
        ("SM", "TriMeNH2P[START]-DMPN(MeAcNH2-7Et)(MeOH-CisButene-6Et[END])"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dmpc() {
        let m = parse_fsmiles("DMPC", "TriMeNH2P[START]-DMPN(MeAc-6Et)(MeAc-6Et[END])").unwrap();
        assert_eq!(m.n_beads(), 16);
        assert_eq!(m.bonds.len(), 15);
        assert_eq!(m.beads[0], "TriMeNH2P");
        assert_eq!(m.beads[1], "DMPN");
        assert_eq!(m.start, Some(0));
        assert_eq!(m.end, Some(15));
        // DMPN bonded to both MeAc
        let nb = m.neighbors();
        let dmpn: Vec<_> = nb[1].iter().map(|&k| m.beads[k as usize].as_str()).collect();
        assert_eq!(dmpn.iter().filter(|&&s| s == "MeAc").count(), 2);
        assert_eq!(m.start_end_path().unwrap().len(), 9);
    }

    #[test]
    fn pip2_head_is_start() {
        let m = thesis_lipid("PIP2").unwrap();
        // START on a ring phosphate, END on the arachidonoyl tail end
        assert_eq!(m.beads[m.start.unwrap() as usize], "DMPN");
        assert_eq!(m.beads[m.end.unwrap() as usize], "Et");
        let c: f64 = membrane_composition("plasma").unwrap().iter().map(|x| x.1).sum();
        assert!((c - 1.0).abs() < 1e-12);
    }

    #[test]
    fn membrane_mixtures() {
        assert_eq!(membrane_composition("dmPc=1,DMPS=0, DMPG=2, DMPC=3").unwrap(), [("DMPC", 4.0), ("DMPG", 2.0)]);
        for mix in ["DMPC=1,DMPG=-1", "DMPC=0", "DMPC=NaN,DMPG=1", "DMPC=inf", "DMPC=1e308,DMPG=1e308"] {
            assert!(membrane_composition(mix).is_err(), "{mix}");
        }
    }

    #[test]
    fn all_library_molecules_parse() {
        for (n, s) in molecule_library() {
            let m = parse_fsmiles(n, s).unwrap();
            assert!(m.start.is_some() && m.end.is_some(), "{n}");
            assert_eq!(m.bonds.len() + 1 - (n == "PIP2") as usize, m.n_beads(), "{n}");
            assert!(m.start_end_path().is_some(), "{n}");
        }
    }
}
