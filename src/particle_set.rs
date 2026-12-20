//! MFsim particle sets ("Particle set for MFsim" text files): fragment volumes, molar
//! masses, charges and repulsion parameters a_ij at the tabulated temperatures.
//!
//! The thesis used the set "Amino Acids / Biomembrane", version 1.0.0.0 (AA_V01, embedded
//! below). Its charged-fragment entries follow thesis eqs. 3.4–3.6 (like charges 50,
//! opposite charges 1). The BB (backbone), PD1–9 (backbone probe) and SS (disulfide)
//! variants carry their parent's values against every other fragment; only the
//! parent–variant cross term differs (e.g. MeAcNH–MeAcNHBB 22.41 instead of 23.03).
//!
//! File layout:
//! ```text
//! [Particle description]
//! # Name  Description  Mass[DPD]  Charge  Mass[g/mol]  Volume[A^3]  Graphics-Radius  Color
//! [Particle interactions]
//! Pair   293 298 310          <- temperatures of the columns
//! A_B    a293 a298 a310
//! [Amino acids]               <- SPICES and charge rules (not needed here)
//! [Bead volume]               <- optional: real volume per bead (A^3) the a_ij are made for
//! [Permittivity]              <- optional: fragment, static permittivity of its liquid
//! [Born radius]               <- optional: charged fragment, Born radius in A
//! ```
//!
//! The last two sections belong to the Born term with the local permittivity (`mfd --born local`,
//! [`crate::born`], [`born_term`]); a set that has them carries no Born term in its a_ij.
//!
//! `--set <file>` of `mfd` selects another set for the whole run ([`select`]); every force
//! field is then built from it instead of AA_V01. `tools/cosmo_aij.py` writes such sets with
//! a_ij from COSMO-SAC; their a_ij - a_ii is proportional to the bead volume, so one file
//! belongs to one `--bead-volume`.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::forcefield::{BondParams, ForceField};
use crate::mfd_params::{self, BOND_K, DPD_SIGMA, REFERENCE_TEMPERATURE};

/// The thesis particle set (MFsim "Amino Acids / Biomembrane" 1.0.0.0).
pub const AA_V01: &str = include_str!("../data/AA_V01.txt");

static ACTIVE: OnceLock<String> = OnceLock::new();

/// Make the particle set in `text` the set of this process (once, before any force field is
/// built). Returns the parsed set.
pub fn select(text: String) -> Result<ParticleSet, String> {
    let ps = ParticleSet::parse(&text)?;
    ACTIVE.set(text).map_err(|_| "a particle set is already selected".to_string())?;
    Ok(ps)
}

/// Whether a set other than the embedded AA_V01 was selected.
pub fn selected() -> bool {
    ACTIVE.get().is_some()
}

#[derive(Clone, Debug)]
pub struct Fragment {
    pub name: String,
    pub description: String,
    pub charge: f32,
    /// g/mol
    pub molar_mass: f64,
    /// Angstrom^3
    pub volume: f64,
}

#[derive(Clone, Debug)]
pub struct ParticleSet {
    pub title: String,
    pub version: String,
    /// Temperatures of the a_ij columns in K.
    pub temperatures: Vec<f64>,
    pub fragments: Vec<Fragment>,
    index: HashMap<String, usize>,
    /// (i <= j) -> a_ij per temperature column
    a: HashMap<(usize, usize), Vec<f32>>,
    /// Real volume per bead (A^3) the a_ij are made for (`[Bead volume]`; AA_V01 has none).
    pub bead_volume: Option<f64>,
    /// Static relative permittivity of the liquid of uncharged fragments (`[Permittivity]`).
    pub permittivity: HashMap<String, f64>,
    /// Born radius of charged fragments in Angstrom (`[Born radius]`).
    pub born_radius: HashMap<String, f64>,
}

/// Fragment names used in the thesis that are spelled differently in the particle set.
pub fn canonical(name: &str) -> &str {
    match name {
        "TriMeNH2P" => "TriMeNP",
        "MeAcNH2" => "MeAcNH",
        "HacN" => "HAcN",
        "Bz" => "Ph",
        _ => name,
    }
}

/// Parent fragment of a BB (backbone), PD1-9 (probe) or SS (disulfide) variant
/// (`MeAcNHPD1` -> `MeAcNH`, `HAcNBB` -> `HAcN`, `MeSHSS` -> `MeSH`); other names unchanged.
pub fn parent_fragment(name: &str) -> &str {
    if let Some(p) = name.strip_suffix("BB").or_else(|| name.strip_suffix("SS")) {
        return p;
    }
    if let Some(k) = name.rfind("PD") {
        if k > 0 && k + 2 < name.len() && name[k + 2..].bytes().all(|c| c.is_ascii_digit()) {
            return &name[..k];
        }
    }
    name
}

/// Uncharged parent of a fragment: variant suffixes (BB, PDn, SS) and the charge suffix (P / N)
/// removed, thesis spellings mapped (`MeNH2PBB` -> `MeNH2`, `DMPN` -> `DMP`, `TriMeNH2P` -> `TriMeN`).
pub fn uncharged_parent(name: &str) -> &str {
    match canonical(parent_fragment(canonical(name))) {
        "HAcN" => "HAc",
        "DMPN" => "DMP",
        "GuanidineP" => "Guanidine",
        "ImidazoleP" => "Imidazole",
        "MeNH2P" => "MeNH2",
        "PhOHN" => "PhOH",
        "MeSHN" => "MeSH",
        "AzolidP" => "Azolid",
        "TriMeNP" => "TriMeN",
        "NaW" | "ClW" | "CaW" | "H2Om" => "H2O",
        p => p,
    }
}

/// Repulsion between two charged fragments from their uncharged parents (the active particle
/// set at the temperature of the force field). The thesis values for charged pairs (50 for like, 1 for
/// opposite charges, eqs. 3.5 / 3.6) stand in for the Coulomb interaction at short range; with
/// an explicit Coulomb interaction of charge clouds they would count it twice. Pairs with a
/// hydrated ion (NaW, CaW, ClW) keep the values of water. Returns the changed pairs (name, name,
/// old, new).
pub fn neutral_parent_repulsion(ff: &mut ForceField) -> Result<Vec<(String, String, f32, f32)>, String> {
    let ps = ParticleSet::extended();
    let n = ff.ntypes();
    let mut out = Vec::new();
    for i in 0..n {
        for j in i..n {
            if ff.charge[i] == 0.0 || ff.charge[j] == 0.0 {
                continue;
            }
            // a hydrated ion is a water bead with a charge: its repulsion parameters are those
            // of water (the hydration of a charged fragment included), nothing stands in for
            // a Coulomb interaction
            let ion = |k: usize| matches!(ff.names[k].as_str(), "NaW" | "ClW" | "CaW");
            if ion(i) || ion(j) {
                continue;
            }
            let v = ps.a_ij(uncharged_parent(&ff.names[i]), uncharged_parent(&ff.names[j]), ff.temperature_k)?;
            out.push((ff.names[i].clone(), ff.names[j].clone(), ff.a[i * n + j], v));
            ff.a[i * n + j] = v;
            ff.a[j * n + i] = v;
        }
    }
    Ok(out)
}

/// Permittivity of the zinc acetate bead for the Born term. Zinc acetate has no liquid; the
/// stand-in is acetic acid, the liquid of its carboxyl part. `MFD_ZNAC_EPS` sets another value.
fn znac_permittivity(ps: &ParticleSet) -> Option<f64> {
    std::env::var("MFD_ZNAC_EPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|&v| v > 0.0).or(ps.permittivity.get("HAc").copied())
}

/// Parameters of the Born term with the local permittivity ([`crate::born`]) for the types of
/// `ff`, from the sections `[Permittivity]` and `[Born radius]` of the active particle set.
/// Every type takes the permittivity of its uncharged parent (water: the engine's formula at the
/// temperature of the force field); a charged type without a radius in the set (the hydrated
/// ions NaW, CaW and ClW, which are whole beads of water around an ion) takes the radius of a bead.
/// With `pairs` the ions also interact with the local permittivity; that needs the Ewald sum of
/// charge clouds (`--elec ewald`), whose cloud width it takes. The charges are those the
/// electrostatics sees (c_eff q). Returns the parameters and one line of text per charged type.
pub fn born_term(ff: &ForceField, rc_angstrom: f64, pairs: bool) -> Result<(crate::born::Born, Vec<String>), String> {
    let ps = ParticleSet::active();
    if ps.permittivity.is_empty() || ps.born_radius.is_empty() {
        return Err("the particle set has no [Permittivity] and [Born radius] sections (write one with tools/cosmo_aij.py write ... --born local)".into());
    }
    let eps_w = crate::ewald::water_permittivity(ff.temperature_k);
    let c_eff = ff.elec.as_ref().map(|e| e.c_effective).unwrap_or(1.0);
    let charge: Vec<f32> = ff.charge.iter().map(|&q| c_eff * q).collect();
    let n = ff.ntypes();
    let (mut eps, mut radius, mut notes) = (vec![0.0; n], vec![0.0; n], Vec::new());
    for t in 0..n {
        let name = ff.names[t].as_str();
        let parent = uncharged_parent(name);
        eps[t] = if parent == "H2O" {
            eps_w
        } else if parent == "ZnAc" && !ps.permittivity.contains_key("ZnAc") {
            let eps = znac_permittivity(&ps).ok_or("no permittivity for ZnAc: the set has none for HAc, its stand-in")?;
            notes.push(format!("ZnAc: permittivity {eps} (stand-in, not measured; MFD_ZNAC_EPS sets another value)"));
            eps
        } else {
            *ps.permittivity.get(parent).ok_or(format!("no permittivity for {parent} (fragment {name}) in the particle set"))?
        };
        if ff.charge[t] != 0.0 {
            let ion = canonical(parent_fragment(canonical(name)));
            let (r, how) = match ps.born_radius.get(ion) {
                Some(&r) => (r, "cavity of the ion"),
                None => (rc_angstrom * (1.0 / (4.0 * std::f64::consts::PI)).cbrt(), "no radius in the set: sphere of the bead volume"),
            };
            radius[t] = r;
            let b = (charge[t] as f64).powi(2) * crate::ewald::vacuum_bjerrum_length(ff.temperature_k) / (2.0 * r);
            notes.push(format!(
                "{name}: R = {r:.2} A ({how}), Born energy in a vacuum {b:.1} kT, shell 1 holds {:.0} % of it; neighbour permittivity {:.2} ({parent})",
                100.0 * (1.0 - r / rc_angstrom).clamp(0.0, 1.0),
                eps[t]
            ));
        }
    }
    let born = crate::born::Born::new(&charge, &eps, &radius, ff.temperature_k, rc_angstrom, ff.kt as f64);
    if !pairs {
        return Ok((born, notes));
    }
    let ew = ff.elec.as_ref().and_then(|e| e.ewald).ok_or("the pair term of the local permittivity needs the Ewald sum of charge clouds (--elec ewald); without it use --born-pairs off")?;
    Ok((born.with_pairs(ew.sigma), notes))
}

/// Length in Angstrom that one heavy atom adds along a chain (C-C 1.53 A at 112 degrees).
pub const PATH_STEP: f64 = 1.27;

/// Extent of a fragment along the chain it is part of, in heavy atoms on the bonding path
/// (rings: distance across the ring plus one step). With [`PATH_STEP`] the distance between
/// the centres of two bonded fragments is `PATH_STEP * (n_i + n_j) / 2`. The rule reproduces
/// the known distances it can be checked against: two C2 units of an alkyl chain 2.54 A,
/// neighbouring alpha-carbons 3.8 A (three backbone atoms per residue) and the P-N distance
/// of a phosphocholine head, about 4.5 A. Ring and branched fragments are estimates.
pub fn path_atoms(name: &str) -> f64 {
    match uncharged_parent(name) {
        "H2O" | "Me" => 1.0,
        "Et" | "MeOH" | "MeNH2" | "TriMeN" => 2.0,
        "MeSH" => 2.4,
        "HAc" | "AcNH2" | "GlyZ" => 2.5,
        "Imidazole" | "Pyrrole" => 2.7,
        "Guanidine" => 2.8,
        "Pr" | "EtOH" | "EtNH2" | "MeAcNH" | "Azolid" | "DME" | "EO" => 3.0,
        "N2" | "O2" => 2.0, // never bonded
        "Ph" => 3.2,
        "CisButene" => 3.4,
        "Bu" | "PrOH" | "MeAc" => 4.0,
        "PhOH" => 4.3,
        "ZnAc" => 4.8,
        "DMP" => 5.0,
        other => panic!("no path length for fragment {other}"),
    }
}

/// Zinc acetate (ZnAc), the head of zinc ricinoleate Zn(Ri)2 in thesis 7.3. It is in none of
/// the available particle sets; the thesis set had it (a ZnAc row in figs. 3.13 / 3.14, only as
/// colours). These a_ij are read from the colours of fig. 3.14 with `tools/heatmap_cells.py` and
/// `tools/heatmap_fit.py`: the colour scale is calibrated on the 487 cells of the figure whose
/// values are known from AA_V01 (best match: the 310 K column, residual sd 0.3 to 0.5, largest
/// 2.0), so the reading is good to about +-1. The eight hydrophobic partners have exactly the
/// same colour (one value, 46.7). Fig. 3.13 (the earlier, uncharged set, own colour scale,
/// calibrated the same way) shows a different ZnAc row for some partners (DMP 37, Azolid 38,
/// MeAcNH 35, EtOH 19): the thesis parameters themselves changed between the two figures; the
/// later figure is used. The same values are used at every temperature.
pub const ZNAC_ESTIMATE: &[(&str, f32)] = &[
    ("H2O", 3.4), ("HAc", 3.8), ("Imidazole", 3.4), ("MeOH", 6.5), ("Guanidine", 12.3), ("PrOH", 10.4),
    ("MeNH2", 17.0), ("AcNH2", 19.8), ("EtNH2", 18.7), ("EtOH", 23.2), ("PhOH", 20.9), ("DMP", 29.3),
    ("Azolid", 29.7), ("MeAcNH", 33.0), ("MeAc", 45.3), ("TriMeN", 46.0),
    ("Ph", 46.7), ("Bu", 46.7), ("CisButene", 46.7), ("Et", 46.7), ("Me", 46.7), ("MeSH", 46.7), ("Pr", 46.7), ("Pyrrole", 46.7),
    ("HAcN", 1.8), ("DMPN", 6.2), ("GuanidineP", 1.8), ("ImidazoleP", 1.8), ("MeNH2P", 1.8), ("PhOHN", 2.8),
    ("MeSHN", 30.8), ("AzolidP", 6.5), ("TriMeNP", 23.0),
];
/// The first reading of the same figure (colours judged by eye, good to about +-5). Kept only to
/// repeat earlier runs: set the environment variable `MFD_ZNAC=first`.
pub const ZNAC_FIRST_ESTIMATE: &[(&str, f32)] = &[
    ("H2O", 4.7), ("HAc", 5.1), ("Imidazole", 4.7), ("MeOH", 6.7), ("Guanidine", 13.1), ("PrOH", 10.7),
    ("MeNH2", 17.9), ("AcNH2", 20.3), ("EtNH2", 19.4), ("EtOH", 23.2), ("PhOH", 21.3), ("DMP", 28.5),
    ("Azolid", 28.9), ("MeAcNH", 32.1), ("MeAc", 46.2), ("TriMeN", 46.8),
    ("Ph", 47.2), ("Bu", 47.2), ("CisButene", 47.2), ("Et", 47.2), ("Me", 47.2), ("MeSH", 47.2), ("Pr", 47.2), ("Pyrrole", 47.2),
    ("HAcN", 3.1), ("DMPN", 6.6), ("GuanidineP", 3.1), ("ImidazoleP", 3.0), ("MeNH2P", 3.0), ("PhOHN", 4.2),
    ("MeSHN", 29.8), ("AzolidP", 6.7), ("TriMeNP", 23.1),
];
/// Zn(OAc)2, g/mol (the thesis time mapping of 7.3 needs 180-320 g/mol).
pub const ZNAC_MOLAR_MASS: f64 = 183.5;
/// A^3: with this volume the boxes of 7.3 come out as stated (28 x 28 x 21 nm^3 for 1e5 water,
/// 1000 Zn(Ri)2 and 200 amino acids).
pub const ZNAC_VOLUME: f64 = 1150.0;

impl ParticleSet {
    /// Add a fragment that is not in the set. `pairs` gives a_ij against parent fragments (BB,
    /// PD and SS variants use their parent's value); `self_a` is the diagonal. The values are
    /// used at every temperature column.
    pub fn add_fragment(&mut self, frag: Fragment, self_a: f32, pairs: &[(&str, f32)]) -> Result<(), String> {
        if self.index.contains_key(&frag.name) {
            return Err(format!("fragment {} is already in the set", frag.name));
        }
        let map: HashMap<&str, f32> = pairs.iter().copied().collect();
        let k = self.fragments.len();
        let nt = self.temperatures.len();
        for (i, f) in self.fragments.iter().enumerate() {
            let v = *map.get(parent_fragment(&f.name)).ok_or(format!("no a_ij given for {} - {}", frag.name, f.name))?;
            self.a.insert((i, k), vec![v; nt]);
        }
        self.a.insert((k, k), vec![self_a; nt]);
        self.index.insert(frag.name.clone(), k);
        self.fragments.push(frag);
        Ok(())
    }

    /// AA_V01 plus the estimated zinc acetate fragment `ZnAc` ([`ZNAC_ESTIMATE`]).
    pub fn aa_v01_with_znac() -> Self {
        Self::with_znac(Self::aa_v01())
    }

    /// `ps` plus the zinc acetate fragment. The estimate is on the scale of AA_V01; in another
    /// set it is not consistent with the other fragments.
    fn with_znac(ps: Self) -> Self {
        let frag = Fragment {
            name: "ZnAc".into(),
            description: "Zinc_acetate_(estimated_from_thesis_fig._3.14)".into(),
            charge: 0.0,
            molar_mass: ZNAC_MOLAR_MASS,
            volume: ZNAC_VOLUME,
        };
        let first = std::env::var("MFD_ZNAC").map(|v| v == "first").unwrap_or(false);
        if first {
            eprintln!("ZnAc: first reading of fig. 3.14 (MFD_ZNAC=first)");
        }
        // Fragments the estimate has no value for (DME, EO, GlyZ: none of them occurs in the
        // systems of thesis 7.3) take the like-bead value, so that the zinc row can be carried
        // into a set that has them. The row stays the reading of the thesis figure in every set.
        let estimate: &[(&str, f32)] = if first { ZNAC_FIRST_ESTIMATE } else { ZNAC_ESTIMATE };
        let mut pairs: Vec<(&str, f32)> = estimate.to_vec();
        let mut filled = Vec::new();
        for f in &ps.fragments {
            let parent = parent_fragment(&f.name);
            if !pairs.iter().any(|(n, _)| *n == parent) {
                pairs.push((parent, 23.03));
                filled.push(parent.to_string());
            }
        }
        if !filled.is_empty() {
            eprintln!("ZnAc: no estimate against {}; like-bead value 23.03 used", filled.join(", "));
        }
        let mut with = ps.clone();
        match with.add_fragment(frag, 23.03, &pairs) {
            Ok(()) => {
                // Born term with the local permittivity: zinc acetate has no liquid. Stand-in:
                // acetic acid, the liquid of its carboxyl part (`MFD_ZNAC_EPS` sets another value).
                if !with.permittivity.is_empty() && !with.permittivity.contains_key("ZnAc") {
                    if let Some(eps) = znac_permittivity(&with) {
                        with.permittivity.insert("ZnAc".into(), eps);
                    }
                }
                with
            }
            Err(e) => {
                eprintln!("ZnAc left out of this set: {e}");
                ps
            }
        }
    }

    /// A copy of fragment `of` under a new name with another charge (same volume, mass and
    /// a_ij at every temperature).
    pub fn add_copy(&mut self, name: &str, of: &str, charge: f32) -> Result<(), String> {
        if self.index.contains_key(name) {
            return Err(format!("fragment {name} is already in the set"));
        }
        let src = *self.index.get(canonical(of)).ok_or(format!("unknown fragment {of}"))?;
        let k = self.fragments.len();
        for i in 0..k {
            let v = self.a[&(i.min(src), i.max(src))].clone();
            self.a.insert((i, k), v);
        }
        let v = self.a[&(src, src)].clone();
        self.a.insert((k, k), v);
        let mut frag = self.fragments[src].clone();
        frag.name = name.into();
        frag.charge = charge;
        self.index.insert(name.into(), k);
        self.fragments.push(frag);
        Ok(())
    }

    /// The active set with the zinc acetate estimate and hydrated ions: `NaW` (+1) and `ClW`
    /// (-1) are water beads that carry a charge (a monovalent ion with its hydration shell;
    /// Groot 2003), for counter-ions and salt.
    pub fn extended() -> Self {
        let mut ps = Self::with_znac(Self::active());
        ps.add_copy("NaW", "H2O", 1.0).unwrap();
        ps.add_copy("ClW", "H2O", -1.0).unwrap();
        // a divalent cation with its hydration shell (`--cation CaW`): the same bead, charge +2
        ps.add_copy("CaW", "H2O", 2.0).unwrap();
        // marked water for the osmotic stress experiment (`mfd osmotic`): water in every pair;
        // the subcommand raises its repulsion against the chain beads so that it cannot cross a bilayer
        ps.add_copy("H2Om", "H2O", 0.0).unwrap();
        ps
    }

    /// The embedded thesis set AA_V01.
    pub fn aa_v01() -> Self {
        Self::parse(AA_V01).expect("embedded particle set AA_V01")
    }

    /// The set of this process: the one given to [`select`], else AA_V01.
    pub fn active() -> Self {
        match ACTIVE.get() {
            Some(text) => Self::parse(text).expect("the selected particle set was parsed before"),
            None => Self::aa_v01(),
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut section = String::new();
        let (mut title, mut version) = (String::new(), String::new());
        let mut temperatures: Vec<f64> = Vec::new();
        let mut fragments: Vec<Fragment> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut raw_pairs: Vec<(usize, String, String, Vec<f32>)> = Vec::new();
        let mut bead_volume: Option<f64> = None;
        let mut permittivity: HashMap<String, f64> = HashMap::new();
        let mut born_radius: HashMap<String, f64> = HashMap::new();
        for (ln, raw) in text.lines().enumerate() {
            let line = raw.trim();
            let ln = ln + 1;
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with("[/") {
                section.clear();
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].to_string();
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            match section.as_str() {
                "Title" => title = line.to_string(),
                "Version" => version = line.to_string(),
                "Particle description" => {
                    if f.len() < 6 {
                        return Err(format!("line {ln}: particle description needs 6 fields"));
                    }
                    let num = |k: usize| f[k].parse::<f64>().map_err(|_| format!("line {ln}: bad number '{}'", f[k]));
                    let frag = Fragment { name: f[0].to_string(), description: f[1].to_string(), charge: num(3)? as f32, molar_mass: num(4)?, volume: num(5)? };
                    if index.insert(frag.name.clone(), fragments.len()).is_some() {
                        return Err(format!("line {ln}: fragment {} defined twice", frag.name));
                    }
                    fragments.push(frag);
                }
                "Particle interactions" => {
                    if f[0] == "Pair" {
                        temperatures = f[1..].iter().map(|s| s.parse::<f64>().map_err(|_| format!("line {ln}: bad temperature '{s}'"))).collect::<Result<_, _>>()?;
                        continue;
                    }
                    let (p, q) = f[0].split_once('_').ok_or(format!("line {ln}: pair name '{}' without '_'", f[0]))?;
                    let v: Vec<f32> = f[1..].iter().map(|s| s.parse::<f32>().map_err(|_| format!("line {ln}: bad a_ij '{s}'"))).collect::<Result<_, _>>()?;
                    raw_pairs.push((ln, p.to_string(), q.to_string(), v));
                }
                "Bead volume" => {
                    let v = line.parse::<f64>().map_err(|_| format!("line {ln}: bad bead volume '{line}'"))?;
                    if v <= 0.0 {
                        return Err(format!("line {ln}: bead volume must be positive"));
                    }
                    bead_volume = Some(v);
                }
                "Permittivity" | "Born radius" => {
                    let v = f.get(1).and_then(|s| s.parse::<f64>().ok()).filter(|&v| v > 0.0).ok_or(format!("line {ln}: expected '<fragment> <positive number>'"))?;
                    let map = if section == "Permittivity" { &mut permittivity } else { &mut born_radius };
                    if map.insert(f[0].to_string(), v).is_some() {
                        return Err(format!("line {ln}: {} given twice in [{section}]", f[0]));
                    }
                }
                _ => {}
            }
        }
        if temperatures.is_empty() {
            return Err("no 'Pair <T1> <T2> ...' header in [Particle interactions]".into());
        }
        let mut a = HashMap::new();
        for (ln, p, q, v) in raw_pairs {
            let i = *index.get(&p).ok_or(format!("line {ln}: unknown fragment {p}"))?;
            let j = *index.get(&q).ok_or(format!("line {ln}: unknown fragment {q}"))?;
            if v.len() != temperatures.len() {
                return Err(format!("line {ln}: {} values for {} temperatures", v.len(), temperatures.len()));
            }
            if a.insert((i.min(j), i.max(j)), v).is_some() {
                return Err(format!("line {ln}: pair {p}_{q} given twice"));
            }
        }
        let n = fragments.len();
        if a.len() != n * (n + 1) / 2 {
            return Err(format!("{} pairs for {n} fragments (expected {})", a.len(), n * (n + 1) / 2));
        }
        Ok(ParticleSet { title, version, temperatures, fragments, index, a, bead_volume, permittivity, born_radius })
    }

    pub fn fragment(&self, name: &str) -> Option<&Fragment> {
        self.index.get(canonical(name)).map(|&i| &self.fragments[i])
    }

    fn column(&self, t_k: f64) -> Result<usize, String> {
        self.temperatures.iter().position(|&t| (t - t_k).abs() < 0.5).ok_or(format!("a_ij only tabulated for {:?} K", self.temperatures))
    }

    /// a_ij of two fragments (thesis aliases allowed) at a tabulated temperature.
    pub fn a_ij(&self, p: &str, q: &str, t_k: f64) -> Result<f32, String> {
        let col = self.column(t_k)?;
        let i = *self.index.get(canonical(p)).ok_or(format!("fragment {p} not in particle set {}", self.title))?;
        let j = *self.index.get(canonical(q)).ok_or(format!("fragment {q} not in particle set {}", self.title))?;
        Ok(self.a[&(i.min(j), i.max(j))][col])
    }

    /// Force field for the fragment types `names` (thesis aliases allowed; the names are
    /// kept as given) at a tabulated temperature, with the MFD conventions of the thesis:
    /// sigma = 3, kT* = T / 298 K, gamma = sigma^2 / 2kT*, harmonic bonds k = 4 (lengths
    /// from the fragment volumes, set per system with
    /// [`ForceField::set_volume_based_bond_lengths`]) and the electrostatics of eq. 3.9 /
    /// table 6.3.
    pub fn forcefield(&self, names: &[&str], t_k: f64) -> Result<ForceField, String> {
        let mut seen: HashMap<&str, &str> = HashMap::new();
        for &nm in names {
            if let Some(prev) = seen.insert(canonical(nm), nm) {
                return Err(format!("fragment types {prev} and {nm} are the same fragment"));
            }
        }
        let mut pairs = Vec::with_capacity(names.len() * (names.len() + 1) / 2);
        for (i, &p) in names.iter().enumerate() {
            for &q in &names[i..] {
                pairs.push((p, q, self.a_ij(p, q, t_k)?));
            }
        }
        let charges: Vec<(&str, f32)> = names.iter().map(|&nm| (nm, self.fragment(nm).unwrap().charge)).collect();
        let kt = (t_k / REFERENCE_TEMPERATURE) as f32;
        let gamma = DPD_SIGMA * DPD_SIGMA / (2.0 * kt);
        let mut ff = ForceField::from_pairs(names, &pairs, &charges, gamma, BondParams { k: BOND_K, r0: 1.0 }, Some(mfd_params::thesis_electrostatics()), t_k)?;
        ff.kt = kt;
        for (k, &nm) in names.iter().enumerate() {
            let f = self.fragment(nm).unwrap();
            ff.volume[k] = f.volume;
            ff.molar_mass[k] = f.molar_mass;
        }
        Ok(ff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_aa_v01() {
        let ps = ParticleSet::aa_v01();
        assert_eq!(ps.title, "Amino Acids / Biomembrane");
        assert_eq!(ps.version, "1.0.0.0");
        assert_eq!(ps.temperatures, vec![293.0, 298.0, 310.0]);
        assert_eq!(ps.fragments.len(), 56);
        let a = |p, q| ps.a_ij(p, q, 310.0).unwrap();
        assert_eq!(a("Et", "H2O"), 38.1064);
        assert_eq!(a("H2O", "Et"), 38.1064);
        assert_eq!(a("MeAcNH", "MeAcNHBB"), 22.4119);
        assert_eq!(a("MeAcNHBB", "MeAcNHBB"), 23.03);
        assert_eq!(a("H2O", "DMPN"), 10.3815);
        assert_eq!(a("DMPN", "TriMeNP"), 1.0);
        assert_eq!(a("TriMeNH2P", "DMPN"), 1.0);
        assert_eq!(a("MeNH2P", "HAcN"), 1.0);
        assert_eq!(a("MeNH2P", "TriMeNP"), 50.0);
        // variants equal their parent against third fragments
        assert_eq!(a("MeAcNHPD1", "H2O"), a("MeAcNH", "H2O"));
        assert_eq!(a("MeSHSS", "Pr"), a("MeSH", "Pr"));
        let f = ps.fragment("TriMeNH2P").unwrap();
        assert_eq!((f.charge, f.volume, f.molar_mass), (1.0, 309.5, 59.11));
        assert_eq!(ps.fragment("HAcN").unwrap().charge, -1.0);
        assert_eq!(ps.fragment("GuanidineP").unwrap().charge, 1.0);
        assert!(ps.a_ij("Et", "H2O", 300.0).is_err());
        assert!(ps.a_ij("DME", "H2O", 298.0).is_err());
    }

    /// The hand-copied DMPC table of `mfd_params` is the particle set.
    #[test]
    fn matches_membrane_forcefield() {
        let ps = ParticleSet::aa_v01();
        for t in mfd_params::TABLE_TEMPERATURES {
            let old = mfd_params::membrane_forcefield_at(t);
            let names: Vec<&str> = old.names.iter().map(|s| s.as_str()).collect();
            let new = ps.forcefield(&names, t).unwrap();
            assert_eq!(old.a, new.a, "{t} K");
            assert_eq!(old.charge, new.charge);
            assert_eq!(old.volume, new.volume);
            assert_eq!(old.molar_mass, new.molar_mass);
            assert_eq!((old.kt, old.gamma), (new.kt, new.gamma));
        }
    }

    /// A set written by tools/cosmo_aij.py: same fragments and conventions, a_ij from COSMO-SAC.
    #[test]
    fn parses_cosmo_set() {
        let ps = ParticleSet::parse(include_str!("../data/AA_C01_v68.8.txt")).unwrap();
        assert_eq!(ps.bead_volume, Some(68.8));
        assert_eq!(ParticleSet::aa_v01().bead_volume, None);
        assert_eq!(ps.fragments.len(), 56);
        assert_eq!(ps.temperatures, vec![293.0, 298.0, 310.0]);
        let a = |p, q| ps.a_ij(p, q, 310.0).unwrap();
        assert_eq!(a("Et", "Et"), 23.03);
        assert_eq!(a("DMPN", "TriMeNP"), 1.0);
        assert_eq!(a("MeNH2P", "TriMeNP"), 50.0);
        assert_eq!(a("MeAcNH", "MeAcNHBB"), 22.4119);
        // alkane fragments are equally hydrophobic, whatever their size, and mix ideally
        assert!((a("Et", "H2O") - 39.8).abs() < 0.5 && (a("Bu", "H2O") - a("Et", "H2O")).abs() < 0.3);
        assert!((a("Bu", "Et") - 23.03).abs() < 0.05);
        // no polar fragment is attracted to water more than water itself by a wide margin
        assert!(a("MeOH", "H2O") > 23.03 && a("MeAc", "H2O") > a("MeOH", "H2O"));
        assert_eq!(a("MeAcNHPD1", "H2O"), a("MeAcNH", "H2O"));
        // the set builds the membrane force field under the thesis fragment names
        let ff = ps.forcefield(&mfd_params::MEMBRANE_FRAGMENTS, 310.0).unwrap();
        assert_eq!(ff.ntypes(), 5);
    }

    #[test]
    fn znac_estimate() {
        let ps = ParticleSet::aa_v01_with_znac();
        assert_eq!(ps.fragments.len(), 57);
        let a = |p, q| ps.a_ij(p, q, 310.0).unwrap();
        assert_eq!(a("ZnAc", "H2O"), 3.4);
        assert_eq!(a("Imidazole", "ZnAc"), 3.4);
        assert_eq!(a("ZnAc", "HAcNBB"), 1.8);
        assert_eq!(a("ZnAc", "MeAcNHPD3"), 33.0);
        assert_eq!(a("ZnAc", "ZnAc"), 23.03);
        assert_eq!(ps.a_ij("ZnAc", "Et", 293.0).unwrap(), 46.7);
        assert_eq!(parent_fragment("MeNH2PPD1"), "MeNH2P");
        assert_eq!(parent_fragment("MeNH2P"), "MeNH2P");
        assert_eq!(parent_fragment("MeSHSS"), "MeSH");
        assert!(ParticleSet::aa_v01().add_fragment(ps.fragment("ZnAc").unwrap().clone(), 23.03, &[("H2O", 4.7)]).is_err());
    }

    #[test]
    fn geometric_bond_rule() {
        assert_eq!(uncharged_parent("MeNH2PBB"), "MeNH2");
        assert_eq!(uncharged_parent("TriMeNH2P"), "TriMeN");
        assert_eq!(uncharged_parent("HAcNPD1"), "HAc");
        assert_eq!(uncharged_parent("MeAcNHPD3"), "MeAcNH");
        assert_eq!(uncharged_parent("MeSHSS"), "MeSH");
        let d = |p, q| PATH_STEP * (path_atoms(p) + path_atoms(q)) / 2.0;
        assert!((d("Et", "Et") - 2.54).abs() < 0.01);
        assert!((d("MeAcNHBB", "MeAcNHBB") - 3.8).abs() < 0.02);
        assert!((d("DMPN", "TriMeNH2P") - 4.5).abs() < 0.1);
        // every fragment of the set has a path length
        for f in &ParticleSet::extended().fragments {
            assert!(path_atoms(&f.name) > 0.0);
        }
    }

    #[test]
    fn rejects_duplicate_aliases() {
        let ps = ParticleSet::aa_v01();
        assert!(ps.forcefield(&["H2O", "TriMeNP", "TriMeNH2P"], 310.0).is_err());
    }
}
