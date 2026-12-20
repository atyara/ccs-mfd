//! `mfd` – command line driver for the membrane studies of thesis chapter 6.
//!
//! ```text
//! mfd membrane --lipids 1600 --water 200000 --steps 20000 --out runs/dmpc_1600
//! mfd membrane --seed 4 --branch-traj runs/original/traj.bin --branch-step 6000 --branch-seed 1234 --out runs/branch
//! mfd membrane --lipids 1600 --steps 50000 --minimize 300 --out runs/flipflop   (6.1.2)
//! mfd membrane --lipids 800  --steps 20000 --out runs/micelle_800              (6.1.3)
//! mfd osmotic  --lipids 500 --gap-water 3000 --water 20000 --marked 0.1
//! mfd vesicle  --lipids 1800 --water 300000 --start random --steps 200000      (6.1.4)
//! mfd fusion   --steps 40000                                                    (6.1.5)
//! mfd micelle  --membrane 1600 --micelle 200 --steps 40000   (micelle meets membrane)
//! mfd info
//! mfd ewaldcheck [--slab] [--net 25]     (mesh Ewald sum against the exact sum)
//! mfd borncheck --set file [--slab]      (Born term of both engines against the direct sum)
//! mfd epscheck --set file [--slab] [--uniform]   (mesh sum with the local permittivity against its CPU reference)
//! ```
//!
//! A membrane branch requires all beads in the original trajectory (--water-stride 1).
//! Repeat the original composition and --seed to rebuild its topology. Only positions
//! and the frame box are transferred. The new trajectory starts at local step zero
//! with fresh velocities and pair noise from --branch-seed and no minimisation.
//!
//! Options of the revised method (all runs; without them the thesis method is used):
//!
//! ```text
//! --bead-volume V   real volume per bead in A^3 -> r_c = (3 V)^(1/3)  (DMPC: 68.8, proteins: ~55)
//! --bonds geom      bond lengths from the molecular geometry (1.27 A per heavy atom on the path)
//! --elec ewald      Gaussian charge clouds, Ewald sum, Bjerrum length of water
//!                   (--charge-sigma 0.5 r_c, --charge-aij parent|thesis)
//! --born local      electrostatics with the permittivity of the beads around each charged bead:
//!                   its Born energy and the Coulomb interaction of the charged beads (born.rs;
//!                   needs a particle set with [Permittivity] and [Born radius], --set, and for the
//!                   interaction --elec ewald; --born-pairs off: Born energy only, as before 2026-12-10)
//! --eps local       the long-range sum with the permittivity of the beads: div(eps grad phi) = -4 pi rho
//!                   on the mesh of the Ewald sum, solved every step (dielectric.rs; GPU only; needs
//!                   --elec ewald and a set with [Permittivity]). With --born local the Born term keeps
//!                   only what the mesh does not hold and has no pair term. --eps-tol 1e-4 (residual),
//!                   --eps-maxit 200, --eps-predict 1 (start of a solution: 0 last step, 1 linear, 2
//!                   quadratic), --eps-precond 0.25, --eps-background 1e-6,
//!                   --eps-profile N (potential.csv: lateral mean of the potential along z every N
//!                   steps; permittivity.csv: mean permittivity of the mesh along z).
//!                   --eps uniform: the same solver with the permittivity of water for every bead
//!                   (the model without the option, for its potential along z)
//! --ions c          counter-ions and c mmol/l salt as hydrated ions (protein runs)
//! --set file        particle set instead of AA_V01, e.g. data/AA_C01_v68.8.txt (a_ij from
//!                   COSMO-SAC, tools/cosmo_aij.py; made for one --bead-volume)
//! ```
//!
//! Trial options for the chain geometry (2026-12-18; not part of the model):
//!
//! ```text
//! --chains file     bonded terms of the chains (tools/ris_stiffness.py): `bond`, `angle` (spring across a
//!                   triple) and `bend` lines (table of a bending potential in cos theta)
//! --exclude 12|13   take the bead repulsion out of bonded pairs (12) and also of the outer beads of
//!                   bonded triples (13), for the pairs that take their terms from --chains
//! --volume-rule site   cross terms of --type-volumes with the Flory-Huggins parameter per bead volume
//!                   of the set; --type-aii "Bu=80": self-repulsion of a type set directly
//! --pair-aij "Pr-H2O=80"   repulsion of single pairs set directly, after all other rules
//! --box-by-volume   (membrane) box volume from the bead volumes of --type-volumes
//! --lipid-area x    (membrane) box with x A^2 per lipid of a leaflet at the same volume (no barostat)
//! --branch-relay    a branch of a branch: take the header box of --branch-traj as it is
//! --chain-check     compare the forces of the chain terms of the engine with the reference, then stop
//! ```

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use ccs_dpd::analysis::{self, LeafletTracker, LipidSet, MidSurface, Profiles};
use ccs_dpd::barostat::Barostat;
use ccs_dpd::builder::{Builder, composition_counts, lattice_sites, tag};
use ccs_dpd::engine::{Engine, Params, Simulator};
use ccs_dpd::ewald::{self, GaussEwald};
use ccs_dpd::forcefield::{BondParams, ForceField};
use ccs_dpd::io::{Csv, Json, TrajectoryWriter, load_branch_frame, write_final};
use ccs_dpd::mfd_params::{self, Units};
use ccs_dpd::rng::Rng;
use ccs_dpd::particle_set::{self, ParticleSet, canonical};
use ccs_dpd::peptide::{PeptideModel, random_rotation};
use ccs_dpd::topology::{MoleculeTemplate, membrane_composition, parse_fsmiles, thesis_lipid};

struct Args {
    command: String,
    map: HashMap<String, String>,
    branch: Option<Branch>,
}

struct Branch {
    traj: String,
    step: u64,
    seed: u64,
}

impl Args {
    fn parse(v: &[String]) -> Self {
        let command = v.first().cloned().unwrap_or_else(|| "help".into());
        let mut map = HashMap::new();
        let mut i = 1;
        while i < v.len() {
            if let Some(k) = v[i].strip_prefix("--") {
                let val = if i + 1 < v.len() && !v[i + 1].starts_with("--") {
                    i += 1;
                    v[i].clone()
                } else {
                    "true".to_string()
                };
                map.insert(k.to_string(), val);
            }
            i += 1;
        }
        let mut a = Args { command, map, branch: None };
        let keys = ["branch-traj", "branch-step", "branch-seed"];
        if keys.iter().any(|k| a.map.contains_key(*k)) || a.map.contains_key("branch-pulse") {
            assert_eq!(a.command, "membrane", "branch options require membrane");
            assert!(keys.iter().all(|k| a.map.contains_key(*k)), "supply --branch-traj, --branch-step and --branch-seed together");
            assert_eq!(a.get("minimize", 0usize), 0, "a branch cannot be minimised again");
            a.branch = Some(Branch { traj: a.s("branch-traj", ""), step: a.get("branch-step", 0), seed: a.get("branch-seed", 0) });
        }
        a
    }
    fn get<T: std::str::FromStr>(&self, k: &str, d: T) -> T {
        self.map.get(k).map_or(d, |s| s.parse().unwrap_or_else(|_| panic!("--{k}: invalid value '{s}'")))
    }
    fn s(&self, k: &str, d: &str) -> String {
        self.map.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    fn flag(&self, k: &str) -> bool {
        self.map.get(k).map(|v| v != "false" && v != "no").unwrap_or(false)
    }
    fn water_stride(&self) -> usize {
        // The osmotic flux is a count of individual water crossings.
        let stride = self.get("water-stride", if self.command == "osmotic" { 1 } else { 25 });
        assert!(stride > 0, "--water-stride must be positive");
        stride
    }
}


fn main() {
    let a = Args::parse(&std::env::args().skip(1).collect::<Vec<_>>());
    if let Some(t) = a.map.get("threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().unwrap()).build_global().unwrap();
    }
    if let Some(p) = a.map.get("set") {
        select_particle_set(&a, p);
    }
    match a.command.as_str() {
        "info" => {
            let mut ff = membrane_forcefield(a.get("temperature", 310.0));
            let dmpc = parse_fsmiles("DMPC", ccs_dpd::topology::thesis_lipids()[0].1).unwrap();
            let u = units_for(&ff, 200_000, &dmpc, 1600, 0.04);
            ff.set_volume_based_bond_lengths(u.rc_angstrom, 0.0);
            println!("MFD fragment set (T = {} K), kT* = {:.4}, gamma = {:.4}, sigma = {:.3}", ff.temperature_k, ff.kt, ff.gamma, ff.sigma());
            println!("{}", ff.describe());
            println!("units (1600 DMPC + 2e5 H2O): r_c = {:.4} A, tau = {:.4} ns, step = {:.2} ps", u.rc_angstrom, u.tau_ns, u.step_ns * 1e3);
            let n = ff.ntypes();
            println!("bonds: k = {}; r0 table:", ff.bond.k);
            for i in 0..n {
                for j in i..n {
                    println!("  {:>10}-{:<10} {:.4}", ff.names[i], ff.names[j], ff.bond_length(i, j));
                }
            }
            println!("electrostatics: {:?}", ff.elec);
        }
        "membrane" => membrane(&a),
        "osmotic" => osmotic(&a),
        "vesicle" => vesicle(&a),
        "fusion" => fusion(&a),
        "micelle" => micelle(&a),
        "droplet" => droplet(&a),
        "pepmem" => pepmem(&a),
        "kalata" => kalata(&a),
        "ions" => ions(&a),
        "electrolyte" => electrolyte(&a),
        "surfactant" => surfactant(&a),
        "zn" => zn(&a),
        "protein" => protein(&a),
        "virialcheck" => virial_check(&a),
        "ewaldcheck" => ewald_check(&a),
        "borncheck" => born_check(&a),
        "epscheck" => eps_check(&a),
        _ => {
            println!("usage: mfd <membrane|osmotic|vesicle|fusion|micelle|droplet|pepmem|kalata|ions|surfactant|zn|protein|info|virialcheck|ewaldcheck|borncheck|epscheck> [--options]");
        }
    }
}

fn lipid_species(b: &mut Builder, name: &str) -> usize {
    let fs = ccs_dpd::topology::thesis_lipids().into_iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("unknown lipid {name}")).1;
    b.add_species(parse_fsmiles(name, fs).unwrap()).unwrap()
}

/// MFsim/thesis units of a water + lipid system.
fn units_for(ff: &ForceField, n_water: usize, lipid: &ccs_dpd::topology::MoleculeTemplate, n_lipid: usize, dt: f64) -> Units {
    let mut c = vec![0usize; ff.ntypes()];
    c[ff.type_index("H2O").unwrap()] += n_water;
    for b in &lipid.beads {
        c[ff.type_index(b).unwrap()] += n_lipid;
    }
    mfd_params::mfsim_units(ff, &c, dt)
}

/// Length unit from the real volume of a bead instead of the solvent-accessible fragment
/// volumes: `--bead-volume V` (A^3 per bead, r_c = (3 V)^(1/3)) or `--rc` (A). The time unit
/// scales with r_c.
fn requested_rc(a: &Args) -> Option<f64> {
    let rc = match (a.map.get("bead-volume"), a.map.get("rc")) {
        (Some(v), _) => (mfd_params::DENSITY * v.parse::<f64>().unwrap()).cbrt(),
        (None, Some(r)) => r.parse().unwrap(),
        (None, None) => return None,
    };
    assert!(rc.is_finite() && rc > 0.0, "--rc and --bead-volume must be finite and positive");
    Some(rc)
}

fn physical_units(a: &Args, u: Units) -> Units {
    let Some(rc) = requested_rc(a) else { return u };
    let f = rc / u.rc_angstrom;
    Units { rc_angstrom: rc, tau_ns: u.tau_ns * f, step_ns: u.step_ns * f }
}

/// `--ions <mM>`: counter-ions plus this much NaCl or CaCl2 (0 = counter-ions only).
/// Each hydrated ion takes the place of one water bead.
struct Ions {
    mm: Option<f64>,
    na: MoleculeTemplate,
    cl: MoleculeTemplate,
    /// Charge number of the cation: 1 (NaW) or 2 (`--cation CaW`, a divalent ion with its
    /// hydration shell; the salt is then c mmol/l of a 1:2 salt).
    valence: usize,
}

impl Ions {
    fn new(a: &Args) -> Self {
        let cat = a.s("cation", "NaW");
        let valence = match cat.as_str() {
            "NaW" => 1,
            "CaW" => 2,
            o => panic!("--cation NaW | CaW (got {o})"),
        };
        let mm = a.map.get("ions").map(|v| v.parse::<f64>().expect("--ions: expected a concentration in mM"));
        assert!(mm.is_none_or(|x| x.is_finite() && x >= 0.0), "--ions must be finite and non-negative");
        Ions { mm, na: parse_fsmiles(&cat, &cat).unwrap(), cl: parse_fsmiles("ClW", "ClW").unwrap(), valence }
    }

    /// The ion species for the force field (none without `--ions`).
    fn templates(&self) -> Vec<&MoleculeTemplate> {
        if self.mm.is_some() { vec![&self.na, &self.cl] } else { Vec::new() }
    }

    fn counterions(&self, q: f32) -> (usize, usize) {
        if self.mm.is_none() {
            return (0, 0);
        }
        let q = q.round() as i64;
        let z = self.valence;
        if q < 0 {
            // counter-ions of valence z; an odd remainder is made up by one more anion
            let k = ((-q) as usize).div_ceil(z);
            (k, k * z - (-q) as usize)
        } else {
            (0, q as usize)
        }
    }

    /// (cations, anions) for solutes of net charge `q` in a box of `vol` r_c^3 at the length
    /// unit `rc` (A): salt from the volume, counter-ions from the charge.
    fn counts(&self, q: f32, vol: f64, rc: f64) -> (usize, usize) {
        let Some(mm) = self.mm else { return (0, 0) };
        let salt = (mm * 1e-3 * 6.022e-4 * vol * rc * rc * rc).round();
        assert!(salt.is_finite() && salt >= 0.0 && salt <= u32::MAX as f64, "invalid number of salt units: {salt}");
        let salt = salt as usize;
        let (c, a) = self.counterions(q);
        let (cat, an) = (salt + c, self.valence * salt + a);
        println!("ions: net charge of the solutes {q:+}, {salt} salt units ({mm} mM), {cat} {} and {an} ClW", self.na.name);
        (cat, an)
    }

    /// Adds the ion species to the builder and fills the ions into `region`; returns the two
    /// species (cation, anion).
    fn fill(&self, b: &mut Builder, n: (usize, usize), region: impl Fn([f32; 3]) -> bool, rng: &mut Rng) -> Option<(usize, usize)> {
        self.mm?;
        let s_na = b.add_species(self.na.clone()).unwrap();
        let s_cl = b.add_species(self.cl.clone()).unwrap();
        b.fill(s_na, n.0, tag::ION, &region, rng);
        b.fill(s_cl, n.1, tag::ION, &region, rng);
        Some((s_na, s_cl))
    }
}

/// Avoid wrapping unsigned counts (and attempting an enormous fill) in release builds.
fn water_after_ions(water: usize, (cat, an): (usize, usize)) -> usize {
    water.checked_sub(cat).and_then(|w| w.checked_sub(an))
        .unwrap_or_else(|| panic!("too little water: cannot replace {water} beads with {cat} cations and {an} anions"))
}

/// Net charge of a molecule.
fn net_charge(ff: &ForceField, t: &MoleculeTemplate) -> f32 {
    t.beads.iter().map(|bd| ff.charge[ff.type_index(bd).unwrap()]).sum()
}

/// Length unit (A) of a system of `parts` (molecule, count): MFsim convention or `--bead-volume`.
fn system_rc(a: &Args, ff: &ForceField, parts: &[(&MoleculeTemplate, usize)]) -> f64 {
    let mut tc = vec![0usize; ff.ntypes()];
    for (t, c) in parts {
        for bd in &t.beads {
            tc[ff.type_index(bd).unwrap()] += c;
        }
    }
    physical_units(a, mfd_params::mfsim_units(ff, &tc, a.get("dt", 0.04f32) as f64)).rc_angstrom
}

/// Ion numbers for a lipid mix of `n_lip` lipids plus `extra` solutes and `n_w` water in `lbox`.
fn lipid_ion_counts(a: &Args, ions: &Ions, ff: &ForceField, lipids: &[(MoleculeTemplate, f64)], n_lip: usize, extra: &[(&MoleculeTemplate, usize)], n_w: usize, lbox: [f32; 3]) -> (usize, usize) {
    if ions.mm.is_none() {
        return (0, 0);
    }
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let fr: Vec<f64> = lipids.iter().map(|l| l.1).collect();
    let mut parts: Vec<(&MoleculeTemplate, usize)> = lipids.iter().zip(composition_counts(&fr, n_lip)).map(|(l, c)| (&l.0, c)).collect();
    parts.extend_from_slice(extra);
    let q: f32 = parts.iter().map(|(t, c)| *c as f32 * net_charge(ff, t)).sum();
    parts.push((&water, n_w));
    ions.counts(q, lbox.iter().map(|&x| x as f64).product(), system_rc(a, ff, &parts))
}

/// `--set <file>`: every force field of this run comes from this particle set. A set made for
/// one bead volume (a_ij - a_ii proportional to it) must be used with that `--bead-volume`.
fn select_particle_set(a: &Args, path: &str) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("--set {path}: {e}"));
    let ps = particle_set::select(text).unwrap_or_else(|e| panic!("--set {path}: {e}"));
    println!("particle set: {} {} ({path})", ps.title, ps.version);
    if let Some(v) = ps.bead_volume {
        match a.map.get("bead-volume").map(|s| s.parse::<f64>().unwrap()) {
            Some(run) if (run - v).abs() > 0.011 * v => {
                panic!("--set {path} is made for a bead volume of {v} A^3, the run has --bead-volume {run}: write a set for it with tools/cosmo_aij.py")
            }
            Some(_) => {}
            None => println!("  made for a bead volume of {v} A^3; this run has no --bead-volume (MFsim length unit)"),
        }
    }
}

/// DMPC membrane fragments (thesis names): the hand-copied AA_V01 table, or the set of `--set`.
fn membrane_forcefield(t_k: f64) -> ForceField {
    if particle_set::selected() {
        ParticleSet::active().forcefield(&mfd_params::MEMBRANE_FRAGMENTS, t_k).unwrap_or_else(|e| panic!("{e}"))
    } else {
        mfd_params::membrane_forcefield_at(t_k)
    }
}

fn force_field(a: &Args) -> ForceField {
    let mut ff = membrane_forcefield(a.get("temperature", 310.0));
    apply_ff_options(a, &mut ff);
    ff
}

/// Force field of the thesis particle set AA_V01 for every fragment of `species` (in
/// particle-set spelling; types in order of first appearance), with the command-line
/// options of [`force_field`].
fn set_forcefield(a: &Args, species: &[&MoleculeTemplate]) -> ForceField {
    let mut names: Vec<&str> = Vec::new();
    for t in species {
        for b in &t.beads {
            if !names.contains(&b.as_str()) {
                names.push(b);
            }
        }
    }
    let ps = ParticleSet::extended();
    if particle_set::selected() && names.contains(&"ZnAc") {
        eprintln!("warning: the a_ij of ZnAc are the estimate on the scale of AA_V01, not of the selected particle set");
    }
    let mut ff = ps.forcefield(&names, a.get("temperature", 310.0)).unwrap_or_else(|e| panic!("{e}"));
    apply_ff_options(a, &mut ff);
    ff
}

/// Allow the same parameter file for thesis names and particle-set names.
fn fragment_index(ff: &ForceField, name: &str) -> Option<usize> {
    ff.names.iter().position(|n| canonical(n) == canonical(name))
}

/// Lipids of a membrane kind (DMPC, ER, Mito, Plasma or one lipid of table 6.1) with their
/// fractions, and the force field for water + these lipids + `extra` species. Pure DMPC keeps
/// the hand-copied DMPC table (same values, thesis fragment names) so that it stays
/// comparable with the earlier runs and tools.
fn membrane_species(a: &Args, kind: &str, extra: &[&MoleculeTemplate]) -> (ForceField, Vec<(MoleculeTemplate, f64)>) {
    let comp = membrane_composition(kind).unwrap_or_else(|e| panic!("{e}"));
    if comp.len() == 1 && comp[0].0 == "DMPC" && extra.is_empty() {
        return (force_field(a), vec![(thesis_lipid("DMPC").unwrap(), 1.0)]);
    }
    let lipids: Vec<(MoleculeTemplate, f64)> = comp.iter().map(|&(n, f)| (thesis_lipid(n).unwrap().renamed(canonical), f)).collect();
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let mut all: Vec<&MoleculeTemplate> = vec![&water];
    all.extend(lipids.iter().map(|l| &l.0));
    all.extend(extra.iter().copied());
    (set_forcefield(a, &all), lipids)
}

/// Adds the lipid species to the builder; returns the mix (species, fraction) and the total
/// number of lipid beads for `n_lip` lipids.
fn add_lipids(b: &mut Builder, lipids: Vec<(MoleculeTemplate, f64)>, n_lip: usize) -> (Vec<(usize, f64)>, usize) {
    let fr: Vec<f64> = lipids.iter().map(|l| l.1).collect();
    let counts = composition_counts(&fr, n_lip);
    let beads = lipids.iter().zip(&counts).map(|(l, c)| l.0.n_beads() * c).sum();
    let mix = lipids.into_iter().map(|(t, f)| (b.add_species(t).unwrap(), f)).collect();
    (mix, beads)
}

/// `--type-volumes "Et=59.6,MeAc=96.6"` as (fragment, volume in A^3).
fn type_volumes(a: &Args) -> Vec<(String, f64)> {
    let Some(tv) = a.map.get("type-volumes") else { return Vec::new() };
    tv.split(',')
        .map(|item| {
            let (name, v) = item.split_once('=').unwrap_or_else(|| panic!("--type-volumes {item}: expected name=volume"));
            (name.trim().to_string(), v.trim().parse::<f64>().unwrap_or_else(|_| panic!("--type-volumes {item}: bad volume")))
        })
        .collect()
}

fn lipid_beads(lipids: &[(MoleculeTemplate, f64)], n_lip: usize) -> usize {
    let fr: Vec<f64> = lipids.iter().map(|l| l.1).collect();
    lipids.iter().zip(composition_counts(&fr, n_lip)).map(|(l, c)| l.0.n_beads() * c).sum()
}

fn apply_ff_options(a: &Args, ff: &mut ForceField) {
    if a.s("elec", "on") == "off" {
        ff.elec = None;
    } else if let Some(el) = ff.elec.as_mut() {
        el.c_effective = a.get("c-eff", el.c_effective);
        el.f_max = a.get("f-max", el.f_max);
    }
    if let Some(kt) = a.map.get("kt") {
        // thermostat temperature in DPD units, sigma kept at 3
        ff.kt = kt.parse().unwrap();
        ff.gamma = mfd_params::DPD_SIGMA * mfd_params::DPD_SIGMA / (2.0 * ff.kt);
    }
}

/// `n` molecules of species `sp` as straight rods at random positions and orientations; `ok`
/// decides on the beads of each candidate.
fn place_random(b: &mut Builder, sp: usize, n: usize, tg: u32, ok: impl Fn(&[[f32; 3]]) -> bool, rng: &mut Rng) {
    let l = b.lbox;
    let (mut tries, mut placed) = (0usize, 0usize);
    while placed < n {
        tries += 1;
        assert!(tries < 2000 * n + 100_000, "cannot place {n} molecules of {}", b.species_template(sp).name);
        let c = [0, 1, 2].map(|k| rng.range(0.0, l[k] as f64) as f32);
        let d = rng.unit_vector();
        let conf = b.straight_conformation(sp, c, [d[0] as f32, d[1] as f32, d[2] as f32]);
        if ok(&conf) {
            b.add_molecule(sp, &conf, tg);
            placed += 1;
        }
    }
}

/// Planar bilayer in an xy-layer in the middle of the box (chapters 6.1.1-6.1.3).
///   --mix "DMPC=0.75,DMPG=0.25"   molecules of the library (topology.rs) with their fractions
///   --solute C12E6 --n-solute N   N molecules of the library at random in the water
///   --imbalance N                 N extra cations above and N extra anions below the membrane
///                                 (needs --wall-z, which separates the two water layers, and --ions)
fn membrane(a: &Args) {
    let lipid = a.s("mix", &a.s("lipid", "DMPC"));
    let n_lip: usize = a.get("lipids", 1600);
    let n_w: usize = a.get("water", 200_000);
    let ions = Ions::new(a);
    let solute = a.map.get("solute").map(|s| thesis_lipid(s).unwrap_or_else(|e| panic!("--solute: {e}")).renamed(canonical));
    let n_sol: usize = if solute.is_some() { a.get("n-solute", 100) } else { 0 };
    let mut extra: Vec<&MoleculeTemplate> = ions.templates();
    extra.extend(solute.iter());
    let (ff, lipids) = membrane_species(a, &lipid, &extra);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let n_sol_beads = solute.as_ref().map(|t| t.n_beads() * n_sol).unwrap_or(0);
    let lbox = if a.flag("box-by-volume") {
        // --box-by-volume: every lipid bead counts with its volume of --type-volumes in units of
        // the bead volume, so that the water keeps its density when the beads differ in size
        let v0: f64 = a.map.get("bead-volume").expect("--box-by-volume needs --bead-volume").parse().unwrap();
        let vols = type_volumes(a);
        let fr: Vec<f64> = lipids.iter().map(|l| l.1).collect();
        let eff: f64 = lipids.iter().zip(composition_counts(&fr, n_lip)).map(|(l, c)| c as f64 * l.0.beads.iter().map(|b| vols.iter().find(|(n, _)| canonical(n) == canonical(b)).map_or(1.0, |(_, v)| v / v0)).sum::<f64>()).sum();
        println!("box by volume: the lipid beads count as {:.1} beads of {v0} A^3 ({} beads)", eff, lipid_beads(&lipids, n_lip));
        Builder::cubic_box(n_w + eff.round() as usize + n_sol_beads, 3.0)
    } else {
        Builder::cubic_box(n_w + lipid_beads(&lipids, n_lip) + n_sol_beads, 3.0)
    };
    // --lipid-area x: box of the same volume with x A^2 per lipid of a leaflet (for runs at a given
    // area without barostat; the tension then follows from --ptensor-every)
    let lbox = match a.map.get("lipid-area") {
        Some(x) => {
            let x: f64 = x.parse().expect("--lipid-area: area in A^2");
            let v0: f64 = a.map.get("bead-volume").expect("--lipid-area needs --bead-volume").parse().unwrap();
            let lx = ((x * n_lip as f64 / 2.0).sqrt() / (3.0 * v0).cbrt()) as f32;
            [lx, lx, lbox[0] * lbox[1] * lbox[2] / (lx * lx)]
        }
        None => lbox,
    };
    let sol_parts: Vec<(&MoleculeTemplate, usize)> = solute.iter().map(|t| (t, n_sol)).collect();
    let n_ion = lipid_ion_counts(a, &ions, &ff, &lipids, n_lip, &sol_parts, n_w, lbox);
    let n_imb: usize = a.get("imbalance", 0);
    let walls = a.flag("wall-z");
    assert!(n_imb == 0 || (walls && ions.mm.is_some() && ions.valence == 1), "--imbalance needs --wall-z and --ions with the monovalent cation");
    let n_w = water_after_ions(water_after_ions(n_w, n_ion), (n_imb, n_imb));
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    let zc = lbox[2] * 0.5;
    let half = b.bilayer(&mix, n_lip, zc, &mut rng);
    let free = |p: [f32; 3]| (p[2] - zc).abs() > half;
    if let Some(t) = &solute {
        let ss = b.add_species(t.clone()).unwrap();
        let m = if walls { 0.3 } else { f32::NEG_INFINITY };
        let lz = lbox[2];
        place_random(&mut b, ss, n_sol, tag::SURFACTANT, |c| c.iter().all(|&p| (p[2] - zc).abs() > half + 0.5 && p[2] > m && p[2] < lz - m), &mut rng);
    }
    b.fill(w, n_w, tag::SOLVENT, &free, &mut rng);
    let sp_ion = ions.fill(&mut b, n_ion, &free, &mut rng);
    if n_imb > 0 {
        let (s_cat, s_an) = sp_ion.unwrap();
        b.fill(s_cat, n_imb, tag::ION, |p| p[2] > zc + half, &mut rng);
        b.fill(s_an, n_imb, tag::ION, |p| p[2] < zc - half, &mut rng);
        println!("charge imbalance: {n_imb} extra cations above and {n_imb} extra anions below the membrane ({:.4} e per r_c^2)", n_imb as f32 / (lbox[0] * lbox[1]));
    }
    let out = PathBuf::from(a.s("out", &format!("runs/{}_{}", lipid.to_lowercase(), n_lip)));
    let spec = b.finish();
    let with = match &solute {
        Some(t) => format!(", {n_sol} {} in the water", t.name),
        None => String::new(),
    };
    run(a, spec, ff, out, &format!("{lipid} bilayer, {n_lip} lipids, {n_w} water{with}"));
}

/// Two bilayers with a water layer between them under osmotic stress: the pressure between two
/// bilayers against their distance, as it is measured on multilayers. The water outside the pair
/// holds marked water H2Om at the mole fraction `--marked`. H2Om is water in every pair except
/// against the chain beads, which repel it with `--marked-a`, so it cannot cross a bilayer and
/// acts as an ideal osmotic agent: Pi = -rho kT ln(1 - x). Ordinary water permeates until the
/// repulsion of the bilayers balances Pi.
///   --mix / --lipid, --lipids N   lipids of one bilayer
///   --area A                      area per lipid at the start in A^2 (sets the box edge; use
///                                 --barostat tension to let it relax)
///   --gap-water N                 water beads between the bilayers at the start
///   --water N                     beads outside (water and marked water)
fn osmotic(a: &Args) {
    let lipid = a.s("mix", &a.s("lipid", "DMPC"));
    let n_lip: usize = a.get("lipids", 500);
    let n_gap: usize = a.get("gap-water", 3000);
    let n_res: usize = a.get("water", 20_000);
    let x: f64 = a.get("marked", 0.1);
    let area: f64 = a.get("area", 60.0);
    assert!(n_lip >= 2 && n_res > 0, "osmotic needs at least two lipids per bilayer and a water reservoir");
    assert!(area.is_finite() && area > 0.0, "--area must be finite and positive");
    assert!((0.0..=1.0).contains(&x), "--marked must be a fraction between 0 and 1");
    let n_mark = (x * n_res as f64).round() as usize;
    assert!(n_mark < n_res, "--marked must leave at least one ordinary water bead outside the bilayers");
    let marked = parse_fsmiles("H2Om", "H2Om").unwrap();
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let comp = membrane_composition(&lipid).unwrap_or_else(|e| panic!("{e}"));
    let lipids: Vec<(MoleculeTemplate, f64)> = comp.iter().map(|&(n, f)| (thesis_lipid(n).unwrap().renamed(canonical), f)).collect();
    let mut all: Vec<&MoleculeTemplate> = vec![&water, &marked];
    all.extend(lipids.iter().map(|l| &l.0));
    // --ions 0: the counter-ions of charged lipids, half of each bilayer's between the bilayers
    let ions = Ions::new(a);
    assert!(ions.mm.is_none_or(|c| c == 0.0), "osmotic takes counter-ions only (--ions 0)");
    all.extend(ions.templates());
    let mut ff = set_forcefield(a, &all);
    let (m, nt) = (ff.type_index("H2Om").unwrap(), ff.ntypes());
    let a_m: f32 = a.get("marked-a", 100.0);
    let mut raised = Vec::new();
    for chain in ["Me", "Et", "Pr", "Bu", "CisButene"] {
        if let Some(t) = ff.type_index(chain) {
            ff.a[m * nt + t] = a_m;
            ff.a[t * nt + m] = a_m;
            raised.push(chain);
        }
    }
    let fr: Vec<f64> = lipids.iter().map(|l| l.1).collect();
    let counts = composition_counts(&fr, n_lip);
    let mut parts: Vec<(&MoleculeTemplate, usize)> = vec![(&water, n_gap + n_res - n_mark), (&marked, n_mark)];
    parts.extend(lipids.iter().zip(&counts).map(|(l, c)| (&l.0, 2 * *c)));
    let rc = system_rc(a, &ff, &parts);
    let q_bilayer: f32 = lipids.iter().zip(&counts).map(|(l, c)| *c as f32 * net_charge(&ff, &l.0)).sum();
    let (n_cat, n_an) = ions.counterions(q_bilayer);
    let n_ion = n_cat + n_an;
    assert!(n_ion < n_gap && n_ion + n_mark < n_res, "too little water for the counter-ions");
    let n_all = n_gap + n_res + 2 * lipid_beads(&lipids, n_lip);
    let lx = (0.5 * n_lip as f64 * area).sqrt() as f32 / rc as f32;
    let lz = n_all as f32 / (3.0 * lx * lx);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let mut b = Builder::new(ff.clone(), [lx, lx, lz]);
    let w = b.add_species(water.clone()).unwrap();
    let wm = b.add_species(marked.clone()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    let d = n_gap as f32 / (3.0 * lx * lx);
    let zc = 0.5 * lz;
    // the half thickness of the slab is the same for both bilayers; the first call gives it
    let half = b.bilayer(&mix, n_lip, 0.25 * lz, &mut rng);
    let (z1, z2) = (zc - 0.5 * d - half, zc + 0.5 * d + half);
    assert!(z1 - half > 1.0, "too little water outside the bilayers for this box");
    let shift = z1 - 0.25 * lz;
    b.shift_all_z(shift);
    b.bilayer(&mix, n_lip, z2, &mut rng);
    let inside = |p: [f32; 3]| (p[2] - zc).abs() < 0.5 * d;
    let outside = |p: [f32; 3]| p[2] < z1 - half || p[2] > z2 + half;
    if n_ion > 0 {
        // each ion takes the place of a water bead; the ions of the two facing leaflets start in the gap
        let (s_cat, s_an) = ions.fill(&mut b, (n_cat, n_an), inside, &mut rng).unwrap();
        b.fill(s_cat, n_cat, tag::ION, outside, &mut rng);
        b.fill(s_an, n_an, tag::ION, outside, &mut rng);
        println!("counter-ions: {n_cat} {} and {n_an} ClW between the bilayers, the same number outside", ions.na.name);
    }
    b.fill(w, n_gap - n_ion, tag::SOLVENT, inside, &mut rng);
    b.fill(w, n_res - n_mark - n_ion, tag::SOLVENT, outside, &mut rng);
    b.fill(wm, n_mark, tag::SOLVENT, outside, &mut rng);
    println!(
        "osmotic stress: two {lipid} bilayers of {n_lip} lipids, {n_gap} water between them ({:.2} nm), outside {} water and {n_mark} marked water (x = {:.4}, ideal osmotic pressure {:.4} kT/r_c^3 at density 3); a(H2Om, {}) = {a_m}; box {:.2} x {:.2} x {:.2} r_c, r_c = {rc:.3} A",
        d * rc as f32 / 10.0,
        n_res - n_mark,
        n_mark as f64 / n_res as f64,
        -3.0 * (1.0 - n_mark as f64 / n_res as f64).ln(),
        raised.join(", "),
        lx,
        lx,
        lz
    );
    let out = PathBuf::from(a.s("out", "runs/osmotic"));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("two {lipid} bilayers of {n_lip} lipids under osmotic stress, {n_gap} water between, marked water x = {x}"));
}

/// A drop of oil on a solid hydrophobic surface under water, with an amphiphile in the water:
/// reflecting walls in z (`--wall-z`), the surface of fixed beads at the bottom (`--wall-beads Et`),
/// `--n-oil` molecules of `--oil` (C12) as a hemisphere on the surface at the density of the
/// liquid, `--n` amphiphiles of `--mix` (e.g. "OLN" or "OLA=0.5,OLN=0.5") at random in the water,
/// counter-ions with `--ions`. Box `--edge` nm wide, its height from the bead count.
fn droplet(a: &Args) {
    let oil = thesis_lipid(&a.s("oil", "C12")).unwrap_or_else(|e| panic!("--oil: {e}")).renamed(canonical);
    let n_oil: usize = a.get("n-oil", 1500);
    let kind = a.s("mix", "OLN");
    let n_soap: usize = a.get("n", 0);
    let n_w: usize = a.get("water", 200_000);
    let ions = Ions::new(a);
    let wall = wall_template(a).expect("droplet needs --wall-beads <fragment>");
    assert!(a.flag("wall-z"), "droplet needs --wall-z");
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let comp = membrane_composition(&kind).unwrap_or_else(|e| panic!("{e}"));
    let soaps: Vec<(MoleculeTemplate, f64)> = comp.iter().map(|&(n, f)| (thesis_lipid(n).unwrap().renamed(canonical), f)).collect();
    let mut all: Vec<&MoleculeTemplate> = vec![&water, &oil, &wall];
    all.extend(soaps.iter().map(|s| &s.0));
    all.extend(ions.templates());
    let ff = set_forcefield(a, &all);
    let fr: Vec<f64> = soaps.iter().map(|s| s.1).collect();
    let counts = composition_counts(&fr, n_soap);
    let mut parts: Vec<(&MoleculeTemplate, usize)> = vec![(&water, n_w), (&oil, n_oil)];
    parts.extend(soaps.iter().zip(&counts).map(|(s, c)| (&s.0, *c)));
    let rc = system_rc(a, &ff, &parts);
    let n_all: usize = parts.iter().map(|(t, c)| t.n_beads() * c).sum();
    let lx = (a.get("edge", 20.0f64) * 10.0 / rc) as f32;
    let lz = (n_all + wall_count(lx, lx)) as f32 / (3.0 * lx * lx);
    let lbox = [lx, lx, lz];
    let q: f32 = parts.iter().map(|(t, c)| *c as f32 * net_charge(&ff, t)).sum();
    let n_ion = ions.counts(q, lbox.iter().map(|&x| x as f64).product(), rc);
    let n_w = water_after_ions(n_w, n_ion);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water.clone()).unwrap();
    let sw = b.add_species(wall).unwrap();
    let so = b.add_species(oil.clone()).unwrap();
    let ss: Vec<usize> = soaps.iter().map(|s| b.add_species(s.0.clone()).unwrap()).collect();
    let z0 = add_wall(&mut b, sw);
    // hemisphere at the density 3: (2/3) pi R^3 * 3 = number of oil beads
    // --in-oil: the amphiphiles start dissolved in the drop (a fatty acid in grease) instead of in the water
    let in_oil = a.flag("in-oil");
    let n_soap_beads: usize = if in_oil { soaps.iter().zip(&counts).map(|(s, c)| s.0.n_beads() * c).sum() } else { 0 };
    let r = ((oil.n_beads() * n_oil + n_soap_beads) as f32 / (2.0 * std::f32::consts::PI)).cbrt();
    assert!(r < 0.45 * lx && r < lz - z0 - 2.0, "the oil hemisphere (radius {r:.1} r_c) does not fit into the box {lx:.1} x {lx:.1} x {lz:.1}");
    let c = [lx * 0.5, lx * 0.5, z0];
    let d2 = |p: [f32; 3]| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
    b.bead_spacing = 0.4;
    place_random(&mut b, so, n_oil, tag::MICELLE, |conf| conf.iter().all(|&p| p[2] > z0 && d2(p) < r * r), &mut rng);
    b.bead_spacing = 0.5;
    for (k, &s) in ss.iter().enumerate() {
        if in_oil {
            b.bead_spacing = 0.4;
            place_random(&mut b, s, counts[k], tag::SURFACTANT, |conf| conf.iter().all(|&p| p[2] > z0 && d2(p) < r * r), &mut rng);
        } else {
            place_random(&mut b, s, counts[k], tag::SURFACTANT, |conf| conf.iter().all(|&p| p[2] > z0 + 0.2 && p[2] < lz - 0.2 && d2(p) > (r + 0.5).powi(2)), &mut rng);
        }
    }
    let free = |p: [f32; 3]| p[2] > z0 && d2(p) > (r + 0.3).powi(2);
    b.fill(w, n_w, tag::SOLVENT, &free, &mut rng);
    ions.fill(&mut b, n_ion, &free, &mut rng);
    println!(
        "oil drop: {n_oil} {} as a hemisphere of radius {r:.2} r_c ({:.1} nm) on the surface (liquid above z = {z0:.2}); {n_soap} amphiphiles ({kind}); box {lx:.2} x {lx:.2} x {lz:.2} r_c = {:.1} x {:.1} x {:.1} nm, r_c = {rc:.3} A",
        oil.name,
        r as f64 * rc / 10.0,
        lx as f64 * rc / 10.0,
        lx as f64 * rc / 10.0,
        lz as f64 * rc / 10.0
    );
    let out = PathBuf::from(a.s("out", "runs/droplet"));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("oil drop ({n_oil} {}) on a solid surface, {n_soap} amphiphiles ({kind}{}), {n_w} water", oil.name, if in_oil { ", in the oil" } else { "" }));
}

/// Peptides above a membrane: as `kalata`, for any peptide model (`--model`, written by
/// tools/pdb2mfd.py or tools/helix2mfd.py) and any membrane (`--mix`). `--n-pep` peptides at
/// random positions and orientations with their centres between `--layer-lo` and `--layer-hi`
/// (fractions of the box height), the membrane centre at `--membrane-z`; backbone springs
/// k_BB (`--kbb`) between the alpha-C of each stabilisation group.
fn pepmem(a: &Args) {
    let n_lip: usize = a.get("lipids", 1600);
    let n_pep: usize = a.get("n-pep", 20);
    let n_w: usize = a.get("water", 200_000);
    let k_bb: f32 = a.get("kbb", 2.0);
    let zm: f32 = a.get("membrane-z", 0.3);
    let (lo, hi): (f32, f32) = (a.get("layer-lo", 0.5), a.get("layer-hi", 0.8));
    let kind = a.s("mix", "DMPC");
    let model = read_protein(&a.s("model", "models/pexiganan.txt"));
    let pep = &model.pep;
    let ions = Ions::new(a);
    let mut extra: Vec<&MoleculeTemplate> = vec![&pep.template];
    extra.extend(ions.templates());
    let (ff, lipids) = membrane_species(a, &kind, &extra);
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let fr: Vec<f64> = lipids.iter().map(|l| l.1).collect();
    let mut parts: Vec<(&MoleculeTemplate, usize)> = lipids.iter().zip(composition_counts(&fr, n_lip)).map(|(l, c)| (&l.0, c)).collect();
    parts.push((&pep.template, n_pep));
    parts.push((&water, n_w));
    let rc = system_rc(a, &ff, &parts);
    let n_all: usize = parts.iter().map(|(t, c)| t.n_beads() * c).sum();
    let lbox = Builder::cubic_box(n_all, 3.0);
    let l = lbox[0];
    let n_ion = lipid_ion_counts(a, &ions, &ff, &lipids, n_lip, &[(&pep.template, n_pep)], n_w, lbox);
    let n_w = water_after_ions(n_w, n_ion);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water.clone()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    let sp = b.add_species(pep.template.clone()).unwrap();
    let zc = l * zm;
    let half = b.bilayer(&mix, n_lip, zc, &mut rng);
    let pots = pep.backbone_potentials_grouped(rc, k_bb, &model.group, &[]);
    let r_pep = (pep.ca_radius() / rc) as f32;
    let d_min: f32 = a.get("pdmin", 2.0 * r_pep + 1.0);
    let mut centres: Vec<[f32; 3]> = Vec::new();
    let mut beads: Vec<[f32; 3]> = Vec::new();
    let mut tries = 0usize;
    while centres.len() < n_pep {
        tries += 1;
        assert!(tries < 2_000_000, "cannot place {n_pep} peptides {d_min} r_c apart in the layer");
        let c = [rng.range(0.0, l as f64) as f32, rng.range(0.0, l as f64) as f32, rng.range((lo * l) as f64, (hi * l) as f64) as f32];
        let near = centres.iter().any(|q| {
            (0..3).map(|k| {
                let d = c[k] - q[k];
                let d = d - l * (d / l).round();
                d * d
            })
            .sum::<f32>()
                < d_min * d_min
        });
        if near {
            continue;
        }
        centres.push(c);
        let rot = random_rotation(&mut rng);
        let conf = pep.conformation(rc, c, &rot, 0.3, 0.05, &mut rng);
        beads.extend_from_slice(&conf);
        let first = b.add_molecule(sp, &conf, tag::PEPTIDE);
        if k_bb > 0.0 {
            b.add_bonds_param(first, &pots);
        }
    }
    let ex = Excluder::new(&beads, a.get("rex", 0.7), lbox, true);
    let free = |p: [f32; 3]| (p[2] - zc).abs() > half && ex.free(p);
    b.fill(w, n_w, tag::SOLVENT, &free, &mut rng);
    ions.fill(&mut b, n_ion, &free, &mut rng);
    println!(
        "peptides: {n_pep} x {} ({} residues, {} beads, charge {:+}), alpha-C radius {r_pep:.2} r_c, {} backbone springs each (k_BB = {k_bb}); layer z = {:.1}-{:.1} r_c, membrane centre z = {zc:.1} r_c (half slab {half:.2}), box {l:.2} r_c = {:.1} nm, r_c = {rc:.3} A",
        pep.template.name,
        pep.n_residues(),
        pep.template.n_beads(),
        net_charge(&ff, &pep.template),
        pots.len(),
        lo * l,
        hi * l,
        l as f64 * rc / 10.0
    );
    let out = PathBuf::from(a.s("out", "runs/pepmem"));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("{n_pep} {} on a {kind} membrane ({n_lip} lipids), {n_w} water, k_BB = {k_bb}", pep.template.name));
}

/// Spontaneous vesicle formation (6.1.4): random distribution or bilayer brick.
fn vesicle(a: &Args) {
    let lipid = a.s("mix", &a.s("lipid", "DMPC"));
    let n_lip: usize = a.get("lipids", 1800);
    let n_w: usize = a.get("water", 300_000);
    let ions = Ions::new(a);
    let (ff, lipids) = membrane_species(a, &lipid, &ions.templates());
    let mut rng = Rng::new(a.get("seed", 1u64));
    let lbox = Builder::cubic_box(n_w + lipid_beads(&lipids, n_lip), 3.0);
    let n_ion = lipid_ion_counts(a, &ions, &ff, &lipids, n_lip, &[], n_w, lbox);
    let n_w = water_after_ions(n_w, n_ion);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    let start = a.s("start", "random");
    if start == "brick" {
        let c = [lbox[0] * 0.5, lbox[1] * 0.5, lbox[2] * 0.5];
        // --brick-area: area per molecule and leaflet of the patch in r_c^2 (1.25 suits two-chain lipids)
        b.brick_area = a.get("brick-area", 1.25);
        b.brick(&mix, n_lip, c, &mut rng);
        let side = ((n_lip as f32 / 2.0) * b.brick_area).sqrt() * 0.5 + 0.5;
        let depth = mix.iter().map(|&(s, _)| b.molecule_depth(s)).max().unwrap_or(0);
        let half_z = 0.25 + depth as f32 * b.bead_spacing + 0.5;
        let free = |p: [f32; 3]| !((p[0] - c[0]).abs() < side && (p[1] - c[1]).abs() < side && (p[2] - c[2]).abs() < half_z);
        b.fill(w, n_w, tag::SOLVENT, &free, &mut rng);
        ions.fill(&mut b, n_ion, &free, &mut rng);
    } else {
        b.random_lipids(&mix, n_lip, |_| true, &mut rng);
        b.fill(w, n_w, tag::SOLVENT, |_| true, &mut rng);
        ions.fill(&mut b, n_ion, |_| true, &mut rng);
    }
    let out = PathBuf::from(a.s("out", &format!("runs/vesicle_{}_{}", lipid.to_lowercase(), start)));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("{lipid} self-assembly ({start}), {n_lip} lipids, {n_w} water"));
}

/// Fusion of a water-filled DMPC vesicle with a DMPC membrane (6.1.5): 51 nm box, 8e5 water,
/// membrane of 4000 lipids in the upper third, vesicle of 2200 (outer) + 1800 (inner) lipids
/// around 4.5e4 water ("cargo"), diameter 30 nm, directly below the membrane without contact.
/// The cargo is filled at the bulk density 3, so the lumen radius follows from its amount and
/// the inner leaflet heads sit on its surface; both leaflets are packed between the two head
/// spheres (for 30 nm and 4.5e4 water that is a normal bilayer thickness).
fn fusion(a: &Args) {
    let n_mem: usize = a.get("membrane", 4000);
    let n_out: usize = a.get("outer", 2200);
    let n_in: usize = a.get("inner", 1800);
    let n_cargo: usize = a.get("cargo", 45_000);
    let n_w: usize = a.get("water", 800_000);
    let diameter: f32 = a.get("diameter", 300.0); // Å, outer head sphere
    let gap: f32 = a.get("gap", 1.0); // head-head distance vesicle/membrane [r_c]
    // --mix: lipids of membrane and vesicle (default DMPC, the thesis system); with --ions the
    // counter-ions of the inner leaflet go into the lumen, all other ions outside
    let kind = a.s("mix", "DMPC");
    let ions = Ions::new(a);
    let (ff, lipids) = membrane_species(a, &kind, &ions.templates());
    let mut rng = Rng::new(a.get("seed", 1u64));
    let n_lip = n_mem + n_out + n_in;
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let fr: Vec<f64> = lipids.iter().map(|x| x.1).collect();
    // Builder draws the membrane and the vesicle independently. Rounding their sum
    // instead can give the wrong number of beads and the wrong total charge.
    let counts = composition_counts(&fr, n_mem).into_iter().zip(composition_counts(&fr, n_in + n_out));
    let mut parts: Vec<(&MoleculeTemplate, usize)> = lipids.iter().zip(counts).map(|(x, (m, v))| (&x.0, m + v)).collect();
    parts.push((&water, n_w + n_cargo));
    let lbox = Builder::cubic_box(parts.iter().map(|(t, c)| t.n_beads() * c).sum(), 3.0);
    let l = lbox[0];
    let rc = system_rc(a, &ff, &parts);
    let q: f32 = parts.iter().map(|(t, c)| *c as f32 * net_charge(&ff, t)).sum();
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water.clone()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    // membrane in the upper third
    let zm = l * 2.0 / 3.0;
    let half = b.bilayer(&mix, n_mem, zm, &mut rng);
    let units = Units { rc_angstrom: rc, tau_ns: 0.0, step_ns: 0.0 };
    let r_out = 0.5 * diameter / units.rc_angstrom as f32;
    let r_cargo = (n_cargo as f32 / (4.0 / 3.0 * std::f32::consts::PI * 3.0)).cbrt();
    let r_in = r_cargo + 0.4;
    let depth = mix.iter().map(|&(s, _)| b.molecule_depth(s)).max().unwrap_or(0) as f32;
    let spacing0 = b.bead_spacing;
    b.bead_spacing = ((r_out - r_in - 0.5) * 0.5 / depth).clamp(0.1, spacing0);
    let c = [l * 0.5, l * 0.5, zm - half - gap - r_out];
    b.vesicle(&mix, c, r_out, n_out, r_in, n_in, &mut rng);
    // The vesicle's composition is shuffled across both leaflets. Neutralise the
    // actual inner leaflet in the lumen and put the remaining ions outside.
    let q_in = b.charge_of_tag(tag::VESICLE_INNER);
    let n_ion_in = ions.counterions(q_in);
    let n_ion_out = ions.counts(q - q_in, lbox.iter().map(|&x| x as f64).product(), rc);
    let n_cargo_w = water_after_ions(n_cargo, n_ion_in);
    let n_w = water_after_ions(n_w, n_ion_out);
    let spacing_ves = b.bead_spacing;
    b.bead_spacing = spacing0;
    let d2 = |p: [f32; 3]| {
        (0..3).map(|k| {
            let d = p[k] - c[k];
            let d = d - lbox[k] * (d / lbox[k]).round();
            d * d
        })
        .sum::<f32>()
    };
    b.fill(w, n_cargo_w, tag::CARGO, |p| d2(p) < r_cargo * r_cargo, &mut rng);
    let outside = |p: [f32; 3]| (p[2] - zm).abs() > half && d2(p) > (r_out + 0.3).powi(2);
    b.fill(w, n_w, tag::SOLVENT, outside, &mut rng);
    if let Some((s_cat, s_an)) = ions.fill(&mut b, n_ion_out, outside, &mut rng) {
        b.fill(s_cat, n_ion_in.0, tag::ION, |p| d2(p) < r_cargo * r_cargo, &mut rng);
        b.fill(s_an, n_ion_in.1, tag::ION, |p| d2(p) < r_cargo * r_cargo, &mut rng);
        println!("ions: {} + {} outside, {} + {} in the lumen", n_ion_out.0, n_ion_out.1, n_ion_in.0, n_ion_in.1);
    }
    println!(
        "vesicle: outer heads r = {r_out:.2} r_c ({:.1} nm), inner heads r = {r_in:.2}, cargo r = {r_cargo:.2} ({:.1} nm), bead spacing {spacing_ves:.3}; \
         centre z = {:.2}, membrane z = {zm:.2} (half slab {half:.2}), box {l:.2} r_c = {:.1} nm, r_c = {:.3} A",
        r_out * units.rc_angstrom as f32 / 10.0,
        r_cargo * units.rc_angstrom as f32 / 10.0,
        c[2],
        l * units.rc_angstrom as f32 / 10.0,
        units.rc_angstrom
    );
    let out = PathBuf::from(a.s("out", "runs/fusion"));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("{kind} vesicle fusion: membrane {n_mem}, vesicle {n_out}/{n_in}, cargo {n_cargo}, water {n_w}"));
}

/// A DMPC micelle placed directly below a DMPC membrane without contact, set up like the
/// vesicle of 6.1.5 (membrane in the upper third). Chapter 6.1.3 found DMPC micelles of
/// roughly 200 lipids (600 lipids -> three micelles).
fn micelle(a: &Args) {
    let n_mem: usize = a.get("membrane", 1600);
    let n_mic: usize = a.get("micelle", 200);
    let n_w: usize = a.get("water", 200_000);
    let gap: f32 = a.get("gap", 0.0);
    let ff = force_field(a);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let bpl = parse_fsmiles("x", ccs_dpd::topology::thesis_lipids()[0].1).unwrap().n_beads();
    let lbox = Builder::cubic_box(n_w + (n_mem + n_mic) * bpl, 3.0);
    let l = lbox[0];
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let sp = lipid_species(&mut b, "DMPC");
    let zm = l * a.get("membrane-z", 2.0f32 / 3.0);
    let half = b.bilayer(&[(sp, 1.0)], n_mem, zm, &mut rng);
    let r = Builder::sphere_radius(n_mic * bpl);
    let c = [l * 0.5, l * 0.5, zm - half - gap - r];
    let r_out = b.micelle(&[(sp, 1.0)], c, n_mic, tag::MICELLE, &mut rng);
    let d2 = |p: [f32; 3]| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
    b.fill(w, n_w, tag::SOLVENT, |p| (p[2] - zm).abs() > half && d2(p) > (r_out + 0.2).powi(2), &mut rng);
    println!("micelle: {n_mic} lipids, radius {r_out:.2} r_c, centre z = {:.2}, membrane z = {zm:.2} (half slab {half:.2})", c[2]);
    let out = PathBuf::from(a.s("out", "runs/micelle"));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("DMPC micelle meets membrane: membrane {n_mem}, micelle {n_mic}, water {n_w}"));
}

/// Kalata B1 on a plasma membrane (thesis 7.4): 2e5 water, 1600 plasma-membrane lipids
/// (40 % PC split equally into DMPC/DPPC/DOPC/POPC, 20 % POPE, 5 % PIP2, 10 % PS, 25 % SM) in an
/// xy-layer in the lower third of the box (centre at 0.27 L_z, thesis Fig. 7.31), `--kb1` cyclic
/// Kalata B1 (1NB1) at random positions and orientations in a layer above the membrane (centres
/// at 0.45-0.75 L_z), backbone potentials with k_BB = 0.1 between all 406 alpha-C pairs of every
/// peptide. The thesis minimises 300 steps (`--minimize 300`).
fn kalata(a: &Args) {
    let n_lip: usize = a.get("lipids", 1600);
    let n_kb1: usize = a.get("kb1", 120);
    let n_w: usize = a.get("water", 200_000);
    let k_bb: f32 = a.get("kbb", 0.1);
    let zm: f32 = a.get("membrane-z", 0.27);
    let (lo, hi): (f32, f32) = (a.get("layer-lo", 0.45), a.get("layer-hi", 0.75));
    let d_min: f32 = a.get("kb1-dmin", 2.5);
    let r_ex: f32 = a.get("kb1-rex", 1.4);
    let kind = a.s("mix", "plasma");
    let mut rng = Rng::new(a.get("seed", 1u64));
    let kb1 = PeptideModel::kalata_b1();
    let ions = Ions::new(a);
    let mut extra: Vec<&MoleculeTemplate> = vec![&kb1.template];
    extra.extend(ions.templates());
    let (ff, lipids) = membrane_species(a, &kind, &extra);
    // composition -> box and MFsim length unit (the peptide geometry needs r_c)
    let fr: Vec<f64> = lipids.iter().map(|l| l.1).collect();
    let mut tc = vec![0usize; ff.ntypes()];
    tc[ff.type_index("H2O").unwrap()] += n_w;
    for ((t, _), c) in lipids.iter().zip(composition_counts(&fr, n_lip)) {
        for bd in &t.beads {
            tc[ff.type_index(bd).unwrap()] += c;
        }
    }
    for bd in &kb1.template.beads {
        tc[ff.type_index(bd).unwrap()] += n_kb1;
    }
    let units = physical_units(a, mfd_params::mfsim_units(&ff, &tc, a.get("dt", 0.04f32) as f64));
    let rc = units.rc_angstrom;
    let lbox = Builder::cubic_box(tc.iter().sum(), 3.0);
    let l = lbox[0];
    let n_ion = lipid_ion_counts(a, &ions, &ff, &lipids, n_lip, &[(&kb1.template, n_kb1)], n_w, lbox);
    let n_w = water_after_ions(n_w, n_ion);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    let sp_kb1 = b.add_species(kb1.template.clone()).unwrap();
    let zc = l * zm;
    let half = b.bilayer(&mix, n_lip, zc, &mut rng);
    let pots = kb1.backbone_potentials(rc, k_bb, None);
    let d2 = |p: [f32; 3], q: [f32; 3]| -> f32 {
        (0..3)
            .map(|k| {
                let d = p[k] - q[k];
                let d = d - lbox[k] * (d / lbox[k]).round();
                d * d
            })
            .sum()
    };
    let mut centres: Vec<[f32; 3]> = Vec::with_capacity(n_kb1);
    let mut tries = 0usize;
    while centres.len() < n_kb1 {
        tries += 1;
        assert!(tries < 2_000_000, "cannot place {n_kb1} KB1 with centre distance {d_min} in the layer");
        let c = [rng.range(0.0, l as f64) as f32, rng.range(0.0, l as f64) as f32, rng.range((lo * l) as f64, (hi * l) as f64) as f32];
        if centres.iter().any(|&q| d2(c, q) < d_min * d_min) {
            continue;
        }
        centres.push(c);
        let rot = random_rotation(&mut rng);
        let conf = kb1.conformation(rc, c, &rot, 0.3, 0.05, &mut rng);
        let first = b.add_molecule(sp_kb1, &conf, tag::PEPTIDE);
        b.add_bonds_param(first, &pots);
    }
    let free = |p: [f32; 3]| (p[2] - zc).abs() > half && centres.iter().all(|&q| d2(p, q) > r_ex * r_ex);
    b.fill(w, n_w, tag::SOLVENT, &free, &mut rng);
    ions.fill(&mut b, n_ion, &free, &mut rng);
    println!(
        "Kalata B1: {n_kb1} x {} beads, alpha-C radius {:.2} r_c, {} backbone potentials each (k_BB = {k_bb}); layer z = {:.1}-{:.1} r_c, membrane centre z = {zc:.1} r_c (half slab {half:.2}), box {l:.2} r_c = {:.1} nm, r_c = {rc:.3} A",
        kb1.template.n_beads(),
        kb1.ca_radius() / rc,
        pots.len(),
        lo * l,
        hi * l,
        l as f64 * rc / 10.0
    );
    let out = PathBuf::from(a.s("out", &format!("runs/kalata_{n_kb1}")));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("Kalata B1 x {n_kb1} on a {kind} membrane ({n_lip} lipids), {n_w} water, k_BB = {k_bb}"));
}

/// Methylammonium acetate in water (thesis ch. 5): 1e5 H2O and 1000 "molecules"
/// `<MeNH2P><HAcN>` (unbonded ion pairs), each pair starting at one position (anion 0.05-0.1 r_c
/// from its cation), cubic periodic box, 310 K; the effective charge (`--c-eff`) is the
/// parameter. Run with `--minimize 0 --steps 5000`.
fn ions(a: &Args) {
    let n_pairs: usize = a.get("pairs", 1000);
    let n_w: usize = a.get("water", 100_000);
    let pair = parse_fsmiles("MeNH2P_HAcN", "<MeNH2P><HAcN>").unwrap();
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let ff = set_forcefield(a, &[&water, &pair]);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let lbox = Builder::cubic_box(n_w + 2 * n_pairs, 3.0);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let sp = b.add_species(pair).unwrap();
    for _ in 0..n_pairs {
        let c = [0, 1, 2].map(|k| rng.range(0.0, lbox[k] as f64) as f32);
        let d = rng.unit_vector();
        let r = rng.range(0.05, 0.1) as f32;
        let an = [0, 1, 2].map(|k| c[k] + r * d[k] as f32);
        b.add_molecule(sp, &[c, an], tag::ION);
    }
    b.fill(w, n_w, tag::SOLVENT, |_| true, &mut rng);
    let ce = ff.elec.as_ref().map(|e| e.c_effective).unwrap_or(0.0);
    let out = PathBuf::from(a.s("out", &format!("runs/ions_c{ce}")));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("{n_pairs} methylammonium acetate ion pairs in {n_w} water, c_eff = {ce}"));
}

/// A salt of free beads in water, for the association constant of an ion pair:
/// `--cation CaW --anion DMPN --n-cation 60 --water 81000`. The number of anions follows from
/// the charges; every ion is a single unbonded bead placed at random (tag ION).
fn electrolyte(a: &Args) {
    let (cat, an) = (a.s("cation", "CaW"), a.s("anion", "DMPN"));
    let n_cat: usize = a.get("n-cation", 60);
    let n_w: usize = a.get("water", 81_000);
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let tc = parse_fsmiles(&cat, &cat).unwrap_or_else(|e| panic!("--cation {cat}: {e}"));
    let ta = parse_fsmiles(&an, &an).unwrap_or_else(|e| panic!("--anion {an}: {e}"));
    let ff = set_forcefield(a, &[&water, &tc, &ta]);
    let (qc, qa) = (net_charge(&ff, &tc), net_charge(&ff, &ta));
    assert!(qc > 0.0 && qa < 0.0, "--cation must carry a positive and --anion a negative charge (got {qc}, {qa})");
    let n_an = (n_cat as f32 * qc / -qa).round() as usize;
    assert!((n_an as f32 * qa + n_cat as f32 * qc).abs() < 1e-3, "{n_cat} {cat} cannot be neutralised by whole {an} beads");
    let mut rng = Rng::new(a.get("seed", 1u64));
    let lbox = Builder::cubic_box(n_w + n_cat + n_an, 3.0);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let sc = b.add_species(tc).unwrap();
    let sa = b.add_species(ta).unwrap();
    b.fill(sc, n_cat, tag::ION, |_| true, &mut rng);
    b.fill(sa, n_an, tag::ION, |_| true, &mut rng);
    b.fill(w, n_w, tag::SOLVENT, |_| true, &mut rng);
    let out = PathBuf::from(a.s("out", "runs/electrolyte"));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("{n_cat} {cat} and {n_an} {an} in {n_w} water"));
}

/// Non-ionic CxE6 surfactants at the water-air interface (thesis ch. 4) as a periodic double
/// slab: air | water | air along z (the two air slabs join across the periodic boundary) with
/// `--n` surfactants at each of the two interfaces. The thesis box is non-periodic in z with a
/// single interface; the double slab keeps coverage and bulk water per interface (2 x 3e5
/// water, 2 x 8e4 air beads, N2:O2 = 4:1). A surfactant is (x-1) Me, 6 DME and a terminal
/// MeOH (thesis fig. 4.3), started straight and upright at the interface (heads in the water,
/// tails in the air). DME, N2 and O2 are in none of the available particle sets: DME uses the
/// ethanol row of AA_V01 (its isomer; `--dme-proxy`), N2/O2 mix ideally with each other and
/// with methane (a = 23.03, `--me-air`) and are strongly repulsive (`--air-rep`, 50) towards water, DME
/// and methanol. 298 K. Surface tension from the pressure tensor: run with
/// `--ptensor-every 10`; gamma = Lz/2 (P_zz - (P_xx + P_yy)/2).
fn surfactant(a: &Args) {
    let x: usize = a.get("chain", 12);
    let n_s: usize = a.get("n", 400);
    let n_w: usize = a.get("water", 600_000);
    let n_n2: usize = a.get("n2", 128_000);
    let n_o2: usize = a.get("o2", 32_000);
    let edge_nm: f64 = a.get("edge", 30.0);
    let t_k: f64 = a.get("temperature", 298.0);
    let air_rep: f32 = a.get("air-rep", 50.0);
    // Me-air: not given in the thesis; ideal mixing by default (`--me-air` to make it repulsive)
    let me_air: f32 = a.get("me-air", 23.03);
    let proxy = a.s("dme-proxy", "EtOH");
    let ps = ParticleSet::active();
    let names = ["H2O", "Me", "DME", "MeOH", "N2", "O2"];
    let real = |n: &'static str| -> &str { if n == "DME" { proxy.as_str() } else { n } };
    let is_air = |n: &str| n == "N2" || n == "O2";
    let mut pairs = Vec::new();
    for (i, &p) in names.iter().enumerate() {
        for &q in &names[i..] {
            let v = if is_air(p) && is_air(q) {
                23.03
            } else if is_air(p) || is_air(q) {
                let other = if is_air(p) { q } else { p };
                match other {
                    "Me" => me_air,
                    "H2O" => a.get("water-air", air_rep),
                    "DME" => a.get("dme-air", air_rep),
                    "MeOH" => a.get("meoh-air", air_rep),
                    _ => air_rep,
                }
            } else {
                ps.a_ij(real(p), real(q), t_k).unwrap_or_else(|e| panic!("{e}"))
            };
            pairs.push((p, q, v));
        }
    }
    let kt = (t_k / mfd_params::REFERENCE_TEMPERATURE) as f32;
    let gamma = mfd_params::DPD_SIGMA * mfd_params::DPD_SIGMA / (2.0 * kt);
    let mut ff = ForceField::from_pairs(&names, &pairs, &[], gamma, BondParams { k: mfd_params::BOND_K, r0: 1.0 }, None, t_k).unwrap();
    ff.kt = kt;
    let pv = ps.fragment(&proxy).unwrap_or_else(|| panic!("unknown DME proxy {proxy}"));
    // volumes [A^3] and molar masses [g/mol]; N2 / O2: liquid molar volumes
    let data = [(119.5, 18.02), (161.3, 16.04), (pv.volume, 46.07), (189.8, 32.04), (57.6, 28.01), (46.6, 32.00)];
    for (k, (v, m)) in data.into_iter().enumerate() {
        ff.volume[k] = v;
        ff.molar_mass[k] = m;
    }
    let surf = parse_fsmiles(&format!("C{x}E6"), &format!("MeOH[START]-6DME-{}Me[END]", x - 1)).unwrap();
    let mut tc = vec![0usize; ff.ntypes()];
    tc[0] = n_w;
    tc[4] = n_n2;
    tc[5] = n_o2;
    for bd in &surf.beads {
        tc[ff.type_index(bd).unwrap()] += 2 * n_s;
    }
    let units = physical_units(a, mfd_params::mfsim_units(&ff, &tc, a.get("dt", 0.04f32) as f64));
    let lx = (edge_nm * 10.0 / units.rc_angstrom) as f32;
    let n_tot: usize = tc.iter().sum();
    let lz = n_tot as f32 / (3.0 * lx * lx);
    let lbox = [lx, lx, lz];
    let mut rng = Rng::new(a.get("seed", 1u64));
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let n2 = b.add_species(parse_fsmiles("N2", "N2").unwrap()).unwrap();
    let o2 = b.add_species(parse_fsmiles("O2", "O2").unwrap()).unwrap();
    let sp = b.add_species(surf).unwrap();
    let tw = n_w as f32 / (3.0 * lx * lx);
    let (z0, z1) = (0.5 * (lz - tw), 0.5 * (lz + tw));
    // upper interface: tails up (+z); lower interface: tails down
    for (zh, nz, off) in [(z1 - 0.5, -1.0f32, 0.0f32), (z0 + 0.5, 1.0, 0.5)] {
        for (sx, sy) in ccs_dpd::builder::lattice_sites(n_s, lx, lx, off, &mut rng) {
            let conf = b.straight_conformation(sp, [sx, sy, zh], [0.0, 0.0, nz]);
            b.add_molecule(sp, &conf, tag::SURFACTANT);
        }
    }
    b.fill(w, n_w, tag::SOLVENT, |p| p[2] >= z0 && p[2] < z1, &mut rng);
    b.fill(n2, n_n2, tag::AIR, |p| p[2] < z0 || p[2] >= z1, &mut rng);
    b.fill(o2, n_o2, tag::AIR, |p| p[2] < z0 || p[2] >= z1, &mut rng);
    println!(
        "C{x}E6: {n_s} per interface, box {lx:.3} x {lx:.3} x {lz:.3} r_c ({:.1} x {:.1} nm), water slab z = {z0:.2}-{z1:.2}, r_c = {:.3} A, DME proxy {proxy}, air repulsion {air_rep}, Me-air {me_air}",
        lx as f64 * units.rc_angstrom / 10.0,
        lz as f64 * units.rc_angstrom / 10.0,
        units.rc_angstrom
    );
    let out = PathBuf::from(a.s("out", &format!("runs/surf_c{x}_{n_s}")));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("C{x}E6 x {n_s} per interface at water-air (double slab), {n_w} water, {} air", n_n2 + n_o2));
}

/// Consistency check of the barostat virial: the diagonal virial returned by a step must
/// sum to the scalar virial of the full observables pass at the same configuration.
fn virial_check(a: &Args) {
    let n_lip: usize = a.get("lipids", 400);
    let n_w: usize = a.get("water", 40_000);
    let mut ff = force_field(a);
    let mut rng = Rng::new(1);
    let lbox = Builder::cubic_box(n_w + n_lip * 16, 3.0);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let sp = lipid_species(&mut b, "DMPC");
    let zc = lbox[2] * 0.5;
    let half = b.bilayer(&[(sp, 1.0)], n_lip, zc, &mut rng);
    b.fill(w, n_w, tag::SOLVENT, |p| (p[2] - zc).abs() > half, &mut rng);
    let spec = b.finish();
    let mut count = vec![0usize; ff.ntypes()];
    for &t in &spec.ptype {
        count[t as usize] += 1;
    }
    let units = mfd_params::mfsim_units(&ff, &count, 0.04);
    ff.set_volume_based_bond_lengths(units.rc_angstrom, 0.0);
    let params = Params { dt: 0.04, lambda: 0.65, seed: 1, simd: true, wall_z: false };
    let backend = a.s("backend", "cpu");
    let mut e = make_engine(&backend, spec, ff, params, false);
    let n_min: usize = a.get("min", 50);
    if n_min > 0 {
        e.minimize(n_min, 0.05);
    }
    for _ in 0..a.get("pre-steps", 200usize) {
        e.step();
    }
    if a.s("static", "no") == "yes" {
        // forces of the start configuration only: CPU and GPU must agree to rounding
        let o = e.observables();
        println!("{}: static W_c {:.4} W_b {:.4} W_el {:.6} u_cons {:.4}", e.backend(), o.virial_conservative, o.virial_bond, o.virial_elec, o.u_conservative);
        return;
    }
    let w = e.step_virial();
    let o = e.observables();
    let v: f64 = e.lbox().iter().map(|&l| l as f64).product();
    println!("{}: diagonal virial {:.3} {:.3} {:.3} (sum {:.3}); observables W_c + W_b + W_el = {:.3} + {:.3} + {:.3} = {:.3}",
        e.backend(), w[0], w[1], w[2], w[0] + w[1] + w[2], o.virial_conservative, o.virial_bond, o.virial_elec,
        o.virial_conservative + o.virial_bond + o.virial_elec);
    println!("pressure (observables) {:.4}, P_xx P_yy P_zz (N kT + W)/V = {:.4} {:.4} {:.4}", o.pressure,
        (e.topology().mol_of.len() as f64 * 1.04 + w[0]) / v, (e.topology().mol_of.len() as f64 * 1.04 + w[1]) / v, (e.topology().mol_of.len() as f64 * 1.04 + w[2]) / v);
    // a rescale must keep the physics: scale up and back, compare forces via the virial
    e.rescale([1.01, 1.01, 1.0 / (1.01 * 1.01)]);
    e.rescale([1.0 / 1.01, 1.0 / 1.01, 1.01 * 1.01]);
    let w2 = e.step_virial();
    println!("after rescale round trip + 1 step: {:.3} {:.3} {:.3}", w2[0], w2[1], w2[2]);
}

/// Mesh Ewald sum of the GPU engine against the exact sum: `--pairs` ion pairs (plus `--net`
/// extra cations) in water, forces on every charged bead and the virial. `--slab` tests the
/// geometry with walls in z.
#[cfg(feature = "cudarc")]
fn ewald_check(a: &Args) {
    let n_pairs: usize = a.get("pairs", 500);
    let n_net: usize = a.get("net", 0);
    let n_w: usize = a.get("water", 20_000);
    let slab = a.flag("slab");
    let pair = parse_fsmiles("MeNH2P_HAcN", "<MeNH2P><HAcN>").unwrap();
    let cat = parse_fsmiles("MeNH2P", "MeNH2P").unwrap();
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let mut ff = set_forcefield(a, &[&water, &pair]);
    let ew = GaussEwald { gamma: a.get("gamma", 1.28), sigma: a.get("charge-sigma", 0.5), h_max: a.get("h-max", 0.5) };
    ff.elec.as_mut().unwrap().ewald = Some(ew);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let mut lbox = Builder::cubic_box(n_w + 2 * n_pairs + n_net, 3.0);
    if let Some(lz) = a.map.get("lz") {
        // anisotropic box of the same volume
        let lz: f32 = lz.parse().unwrap();
        let lx = (lbox[0] * lbox[1] * lbox[2] / lz).sqrt();
        lbox = [lx, lx, lz];
    }
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let sp = b.add_species(pair).unwrap();
    let sc = b.add_species(cat).unwrap();
    let rnd = |rng: &mut Rng| [0, 1, 2].map(|k| rng.range(0.02 * lbox[k] as f64, 0.98 * lbox[k] as f64) as f32);
    for _ in 0..n_pairs {
        let (c, d) = (rnd(&mut rng), rnd(&mut rng));
        b.add_molecule(sp, &[c, d], tag::ION);
    }
    for _ in 0..n_net {
        let c = rnd(&mut rng);
        b.add_molecule(sc, &[c], tag::ION);
    }
    b.fill(w, n_w, tag::SOLVENT, |p| !slab || (p[2] > 0.5 && p[2] < lbox[2] - 0.5), &mut rng);
    let spec = b.finish();
    let types = spec.ptype.clone();
    let params = Params { dt: 0.04, lambda: 0.65, seed: 1, simd: true, wall_z: slab };
    let mut e = ccs_dpd::gpu::GpuEngine::new(spec, ff.clone(), params, 0).unwrap();
    let pos = Simulator::positions_by_id(&mut e);
    let t0 = Instant::now();
    let (f, w) = e.try_elec_forces().unwrap();
    let t_mesh = t0.elapsed().as_secs_f64();
    let ids: Vec<usize> = (0..types.len()).filter(|&i| ff.charge[types[i] as usize] != 0.0).collect();
    let p: Vec<[f64; 3]> = ids.iter().map(|&i| pos[i].map(|x| x as f64)).collect();
    let q: Vec<f64> = ids.iter().map(|&i| ff.charge[types[i] as usize] as f64).collect();
    let l = lbox.map(|x| x as f64);
    let t0 = Instant::now();
    let r = ewald::reference(&p, &q, l, ew.gamma as f64, ew.sigma as f64, slab.then_some(l[2] * 3.0));
    let t_ref = t0.elapsed().as_secs_f64();
    let (mut s2, mut d2, mut dmax) = (0.0, 0.0, 0.0f64);
    let mut net = [0.0f64; 3];
    for (s, &i) in ids.iter().enumerate() {
        for d in 0..3 {
            let df = f[i][d] as f64 - r.forces[s][d];
            s2 += r.forces[s][d] * r.forces[s][d];
            d2 += df * df;
            dmax = dmax.max(df.abs());
            net[d] += f[i][d] as f64;
        }
    }
    let other: f64 = (0..types.len()).filter(|&i| ff.charge[types[i] as usize] == 0.0).map(|i| f[i].iter().map(|x| x.abs() as f64).sum::<f64>()).fold(0.0, f64::max);
    println!(
        "{} charges (net {:+.0}) in {:.2} x {:.2} x {:.2} r_c{}, Gamma = {}, sigma = {}, mesh spacing <= {}",
        ids.len(),
        q.iter().sum::<f64>(),
        l[0],
        l[1],
        l[2],
        if slab { " (slab, walls in z)" } else { "" },
        ew.gamma,
        ew.sigma,
        ew.h_max
    );
    println!("rms force (exact) {:.5}, rms error of the mesh {:.2e} (relative {:.2e}), largest error {:.2e}", (s2 / (3 * ids.len()) as f64).sqrt(), (d2 / (3 * ids.len()) as f64).sqrt(), (d2 / s2).sqrt(), dmax);
    println!("net mesh force {:.2e} {:.2e} {:.2e}; largest |f| on an uncharged bead {:.2e}", net[0], net[1], net[2], other);
    if !slab {
        println!("virial exact {:.4} {:.4} {:.4}", r.virial[0], r.virial[1], r.virial[2]);
        println!("virial mesh  {:.4} {:.4} {:.4}", w[0], w[1], w[2]);
        // what the barostat sees: pressure P_aa = W_aa / V and tension L_z (P_zz - (P_xx + P_yy) / 2)
        let v = l[0] * l[1] * l[2];
        let e = [0, 1, 2].map(|d| w[d] - r.virial[d]);
        println!(
            "virial error {:.4} {:.4} {:.4} -> pressure error {:.2e} kT/r_c^3, tension error {:.2e} kT/r_c^2",
            e[0],
            e[1],
            e[2],
            (e[0] + e[1] + e[2]) / (3.0 * v) / ff.kt as f64,
            (e[2] - 0.5 * (e[0] + e[1])) / (l[0] * l[1]) / ff.kt as f64
        );
    }
    println!("time: exact sum {:.2} s, mesh (two force evaluations of the whole system) {:.4} s", t_ref, t_mesh);
}

#[cfg(not(feature = "cudarc"))]
fn ewald_check(_: &Args) {
    panic!("ewaldcheck needs the GPU engine (--features cudarc)");
}

/// Apply identical shell diagnostics to simulations and their direct-sum checks.
fn born_parameters(a: &Args, ff: &ForceField, rc: f64) -> (ccs_dpd::born::Born, Vec<String>) {
    let pairs = match a.s("born-pairs", "on").as_str() {
        // with the local permittivity on the mesh the mesh holds the interaction of the ions
        "on" if eps_local(a) => {
            assert!(!a.map.contains_key("born-pairs"), "--eps local has no pair term (the mesh holds the interaction): leave out --born-pairs on");
            false
        }
        "on" => true,
        "off" => false,
        o => panic!("--born-pairs on | off (got {o})"),
    };
    let (mut born, mut notes) = particle_set::born_term(ff, rc, pairs).unwrap_or_else(|e| panic!("--born local: {e}"));
    match a.s("born-shells", "both").as_str() {
        "both" => {}
        shell @ ("inner" | "outer") => {
            born.shell_scale = if shell == "inner" { [1.0, 0.0] } else { [0.0, 1.0] };
            notes.push(format!("diagnostic run: only the {shell} shell"));
        }
        shell @ ("inner-all" | "outer-all") => {
            assert!(!pairs, "--born-shells inner-all | outer-all needs --born-pairs off");
            let k = if shell == "inner-all" { 0 } else { 1 };
            born.whole_in = Some(k);
            notes.push(format!("diagnostic run: the whole Born energy in shell {}", k + 1));
        }
        o => panic!("--born-shells both | inner | outer | inner-all | outer-all (got {o})"),
    }
    (born, notes)
}

/// `--eps local`?
fn eps_local(a: &Args) -> bool {
    match a.s("eps", "water").as_str() {
        "water" | "uniform" => false,
        "local" => true,
        o => panic!("--eps water | local | uniform (got {o})"),
    }
}

/// `--eps uniform`: the solver of the local permittivity with the permittivity of water for every
/// bead. The same model as `--eps water` (the Ewald sum of the mesh, pair and Born terms as they
/// are), at the cost of the solver; it is there for the potential along z (`--eps-profile`).
fn eps_uniform(a: &Args) -> bool {
    a.s("eps", "water") == "uniform"
}

/// Parameters of the long-range sum with the local permittivity (`--eps local`): permittivities of
/// the set as for the Born term, solver from --eps-tol, --eps-maxit, --eps-background.
fn eps_parameters(a: &Args, ff: &ForceField, rc: f64) -> ccs_dpd::dielectric::Dielectric {
    assert!(ff.elec.as_ref().is_some_and(|e| e.ewald.is_some()), "--eps local needs the Ewald sum of charge clouds (--elec ewald)");
    let (born, _) = particle_set::born_term(ff, rc, false).unwrap_or_else(|e| panic!("--eps local: {e}"));
    let mut d = ccs_dpd::dielectric::Dielectric::new(born.eps.clone(), 1.0 / born.inv_eps_ref, born.coupling);
    d.tol = a.get("eps-tol", d.tol);
    d.max_iter = a.get("eps-maxit", d.max_iter);
    d.background = a.get("eps-background", d.background);
    d.precond = a.get("eps-precond", d.precond);
    d.predict = a.get("eps-predict", d.predict);
    assert!(d.tol > 0.0 && d.max_iter > 0 && d.background > 0.0, "--eps-tol, --eps-maxit and --eps-background must be positive");
    d
}

/// Long-range sum with the local permittivity of the GPU engine (`--eps local`) against the model
/// on the CPU in double precision (`dielectric::reference`): energy, forces on the charged and on
/// the uncharged beads, virial, for `--pairs` ion pairs and `--oil` alkane beads in the lower half
/// of a box of water. `--uniform`: every bead with the permittivity of water, against the mesh
/// Ewald sum of the engine. `--slab`: walls in z.
#[cfg(feature = "cudarc")]
fn eps_check(a: &Args) {
    let n_pairs: usize = a.get("pairs", 400);
    let n_oil: usize = a.get("oil", 8000);
    let n_w: usize = a.get("water", 12_000);
    let slab = a.flag("slab");
    let uniform = a.flag("uniform");
    let pair = parse_fsmiles("TriMeNP_DMPN", "<TriMeNP><DMPN>").unwrap();
    let oil = parse_fsmiles("Et", "Et").unwrap();
    let ester = parse_fsmiles("MeAc", "MeAc").unwrap();
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let mut ff = set_forcefield(a, &[&water, &oil, &ester, &pair]);
    let rc = requested_rc(a).unwrap_or_else(|| (3.0 * 68.8f64).cbrt());
    let ew = GaussEwald::physical(ff.temperature_k, rc, ff.kt as f64, a.get("charge-sigma", 0.5));
    ff.elec.as_mut().unwrap().ewald = Some(ew);
    if let Some(h) = a.map.get("h-max") {
        ff.elec.as_mut().unwrap().ewald.as_mut().unwrap().h_max = h.parse().unwrap();
    }
    let mut par = eps_parameters(a, &ff, rc);
    if uniform {
        par.eps.iter_mut().for_each(|e| *e = par.eps_ref);
    }
    let mut rng = Rng::new(a.get("seed", 1u64));
    let mut lbox = Builder::cubic_box(n_w + n_oil + n_oil / 4 + 2 * n_pairs, 3.0);
    if let Some(lz) = a.map.get("lz") {
        let lz: f32 = lz.parse().unwrap();
        let lx = (lbox[0] * lbox[1] * lbox[2] / lz).sqrt();
        lbox = [lx, lx, lz];
    }
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let so = b.add_species(oil).unwrap();
    let se = b.add_species(ester).unwrap();
    let sp = b.add_species(pair).unwrap();
    // oil and ester in the lower half of the box, ions everywhere
    let rnd = |rng: &mut Rng, top: f64| -> [f32; 3] {
        let f = [0.98, 0.98, top];
        [0, 1, 2].map(|k| rng.range(0.02 * lbox[k] as f64, f[k] * lbox[k] as f64) as f32)
    };
    for _ in 0..n_pairs {
        let (c, d) = (rnd(&mut rng, 0.98), rnd(&mut rng, 0.98));
        b.add_molecule(sp, &[c, d], tag::ION);
    }
    for k in 0..n_oil + n_oil / 4 {
        let c = rnd(&mut rng, 0.5);
        b.add_molecule(if k < n_oil { so } else { se }, &[c], tag::SOLVENT);
    }
    b.fill(w, n_w, tag::SOLVENT, |p| p[2] > 0.45 * lbox[2] && (!slab || p[2] < lbox[2] - 0.5), &mut rng);
    let spec = b.finish();
    let types = spec.ptype.clone();
    let n = types.len();
    let l = lbox.map(|x| x as f64);
    let params = Params { dt: 0.04, lambda: 0.65, seed: 1, simd: true, wall_z: slab };
    let c_eff = ff.elec.as_ref().unwrap().c_effective as f64;
    let q: Vec<f64> = types.iter().map(|&t| c_eff * ff.charge[t as usize] as f64).collect();
    let charged: Vec<bool> = q.iter().map(|&x| x != 0.0).collect();
    let n_ch = charged.iter().filter(|&&c| c).count();
    println!(
        "{} ions, {n} beads in {:.2} x {:.2} x {:.2} r_c{}; permittivities {}; Gamma_0 = {:.3}, tolerance {:e}",
        n_ch, l[0], l[1], l[2],
        if slab { " (slab, walls in z)" } else { "" },
        if uniform { format!("all {:.2} (water)", par.eps_ref) } else { ff.names.iter().zip(&par.eps).map(|(n, e)| format!("{n} {e:.2}")).collect::<Vec<_>>().join(", ") },
        par.coupling, par.tol
    );
    // the engine with the local permittivity
    let mut ffe = ff.clone();
    ffe.dielectric = Some(par.clone());
    let t0 = Instant::now();
    let mut e = ccs_dpd::gpu::GpuEngine::new(spec.clone(), ffe, params, 0).unwrap();
    let t_new = t0.elapsed().as_secs_f64();
    let pos = Simulator::positions_by_id(&mut e);
    let (k, lm) = e.elec_mesh().unwrap();
    e.try_eps_reset().unwrap();
    let (f, wv) = e.try_elec_forces().unwrap();
    let energy = e.try_elec_energy().unwrap();
    let (it_cold, res) = e.eps_last().unwrap();
    println!("mesh {} x {} x {} (spacing {:.3} {:.3} {:.3}); engine: {it_cold} iterations from zero to the residual {res:.2e} (construction of the engine {t_new:.2} s)", k[0], k[1], k[2], lm[0] / k[0] as f32, lm[1] / k[1] as f32, lm[2] / k[2] as f32);
    drop(e);
    let stats = |what: &str, f: &[[f32; 3]], r: &[[f64; 3]], sel: &dyn Fn(usize) -> bool| {
        let (mut s2, mut d2, mut dmax, mut cnt) = (0.0, 0.0, 0.0f64, 0usize);
        for i in (0..n).filter(|&i| sel(i)) {
            for d in 0..3 {
                let df = f[i][d] as f64 - r[i][d];
                s2 += r[i][d] * r[i][d];
                d2 += df * df;
                dmax = dmax.max(df.abs());
            }
            cnt += 1;
        }
        println!("  {what}: {cnt} beads, rms force {:.5}, rms difference {:.2e} (relative {:.2e}), largest difference {:.2e}", (s2 / (3 * cnt.max(1)) as f64).sqrt(), (d2 / (3 * cnt.max(1)) as f64).sqrt(), (d2 / s2.max(1e-300)).sqrt(), dmax);
    };
    let net = |f: &[[f32; 3]]| -> [f64; 3] { [0, 1, 2].map(|d| f.iter().map(|x| x[d] as f64).sum::<f64>()) };
    if uniform {
        // test 1: the mesh Ewald sum of the engine with the permittivity of water
        let mut e0 = ccs_dpd::gpu::GpuEngine::new(spec.clone(), ff.clone(), params, 0).unwrap();
        let (f0, w0) = e0.try_elec_forces().unwrap();
        let en0 = e0.try_elec_energy().unwrap();
        drop(e0);
        let r0: Vec<[f64; 3]> = f0.iter().map(|x| x.map(|v| v as f64)).collect();
        println!("uniform permittivity against the mesh Ewald sum of the engine:");
        println!("  energy {energy:.5} | Ewald mesh {en0:.5} (relative difference {:.2e})", (energy - en0) / en0);
        stats("forces on the charged beads", &f, &r0, &|i| charged[i]);
        let other = (0..n).filter(|&i| !charged[i]).map(|i| f[i].iter().map(|x| x.abs() as f64).fold(0.0, f64::max)).fold(0.0, f64::max);
        println!("  largest |f| on an uncharged bead {other:.2e}");
        println!("  virial {:.4} {:.4} {:.4} | Ewald mesh {:.4} {:.4} {:.4}", wv[0], wv[1], wv[2], w0[0], w0[1], w0[2]);
    }
    // test 2: the same model on the CPU in double precision
    let p: Vec<[f64; 3]> = pos.iter().map(|x| x.map(|v| v as f64)).collect();
    let eb: Vec<f64> = types.iter().map(|&t| par.eps[t as usize] as f64).collect();
    let lmd = lm.map(|x| x as f64);
    let dv = lmd[0] * lmd[1] * lmd[2] / (k[0] * k[1] * k[2]) as f64;
    let model = ccs_dpd::dielectric::Model {
        gamma0: par.coupling as f64,
        sigma: ew.sigma as f64,
        eps_bg: par.eps_ref as f64,
        w_bg: par.background as f64 * n as f64 * dv / (l[0] * l[1] * l[2]),
        tol: 1e-10,
        max_iter: 5000,
    };
    let t0 = Instant::now();
    let r = ccs_dpd::dielectric::reference(&model, &p, &q, &eb, l, k, slab.then_some(lmd[2]), None);
    let t_ref = t0.elapsed().as_secs_f64();
    // the engine takes the net force from the charged beads
    let mean = [0, 1, 2].map(|d| r.forces.iter().map(|x| x[d]).sum::<f64>() / n_ch as f64);
    let rf: Vec<[f64; 3]> = r.forces.iter().enumerate().map(|(i, x)| [0, 1, 2].map(|d| if charged[i] { x[d] - mean[d] } else { x[d] })).collect();
    let fd: Vec<[f32; 3]> = r.dielectric_forces.iter().map(|x| x.map(|v| v as f32)).collect();
    println!("against the reference on the CPU (double precision, {} iterations, {t_ref:.1} s; permittivity of the nodes {:.2} to {:.2}):", r.solution.iterations, r.eps.iter().cloned().fold(f64::INFINITY, f64::min), r.eps.iter().cloned().fold(0.0, f64::max));
    println!("  energy {energy:.5} | reference {:.5} (relative difference {:.2e})", r.energy, (energy - r.energy) / r.energy);
    stats("forces on the charged beads", &f, &rf, &|i| charged[i]);
    stats("forces on the uncharged beads", &f, &rf, &|i| !charged[i]);
    stats("forces on all beads", &f, &rf, &|_| true);
    stats("(part of the reference through the permittivity, against zero)", &vec![[0f32; 3]; n], &r.dielectric_forces, &|_| true);
    let _ = fd;
    let nf = net(&f);
    println!("  net force of the engine {:.1e} {:.1e} {:.1e}; of the reference before its mean is taken out {:.1e} {:.1e} {:.1e}", nf[0], nf[1], nf[2], mean[0] * n_ch as f64, mean[1] * n_ch as f64, mean[2] * n_ch as f64);
    println!("  virial {:.4} {:.4} {:.4} | reference {:.4} {:.4} {:.4}", wv[0], wv[1], wv[2], r.virial[0], r.virial[1], r.virial[2]);
    if slab {
        println!("  uniform field of the slab (reference) {:.5e}", r.solution.e0);
    }
}

#[cfg(not(feature = "cudarc"))]
fn eps_check(_: &Args) {
    panic!("epscheck needs the GPU engine (--features cudarc)");
}

/// Electrostatics with the local permittivity: the forces, the virial and the energy of the CPU
/// and the GPU engine against the direct sum of `born::reference`, for `--pairs` ion pairs and
/// `--oil` alkane beads at random places in water (`--slab`: walls in z, GPU only;
/// `--born-pairs off`: Born energy only).
fn born_check(a: &Args) {
    let n_pairs: usize = a.get("pairs", 400);
    let n_oil: usize = a.get("oil", 8000);
    let n_w: usize = a.get("water", 12_000);
    let slab = a.flag("slab");
    let pair = parse_fsmiles("TriMeNP_DMPN", "<TriMeNP><DMPN>").unwrap();
    let oil = parse_fsmiles("Et", "Et").unwrap();
    let ester = parse_fsmiles("MeAc", "MeAc").unwrap();
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let mut ff = set_forcefield(a, &[&water, &oil, &ester, &pair]);
    let rc = requested_rc(a).unwrap_or_else(|| (3.0 * 68.8f64).cbrt());
    ff.elec.as_mut().unwrap().ewald = Some(GaussEwald::physical(ff.temperature_k, rc, ff.kt as f64, a.get("charge-sigma", 0.5)));
    let (mut born, notes) = born_parameters(a, &ff, rc);
    notes.iter().for_each(|l| println!("{l}"));
    if a.map.contains_key("scale-inner") || a.map.contains_key("scale-outer") {
        assert!(!a.map.contains_key("born-shells"), "use either --born-shells or --scale-inner / --scale-outer");
        born.shell_scale = [a.get("scale-inner", 1.0), a.get("scale-outer", 1.0)];
    }
    ff.born = Some(born.clone());
    let mut rng = Rng::new(a.get("seed", 1u64));
    let mut lbox = Builder::cubic_box(n_w + n_oil + n_oil / 4 + 2 * n_pairs, 3.0);
    if let Some(lz) = a.map.get("lz") {
        let lz: f32 = lz.parse().unwrap();
        let lx = (lbox[0] * lbox[1] * lbox[2] / lz).sqrt();
        lbox = [lx, lx, lz];
    }
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let so = b.add_species(oil).unwrap();
    let se = b.add_species(ester).unwrap();
    let sp = b.add_species(pair).unwrap();
    // oil and ester in the lower half of the box, ions everywhere: all surroundings from water to oil
    let rnd = |rng: &mut Rng, top: f64| -> [f32; 3] {
        let f = [0.98, 0.98, top];
        [0, 1, 2].map(|k| rng.range(0.02 * lbox[k] as f64, f[k] * lbox[k] as f64) as f32)
    };
    for _ in 0..n_pairs {
        let (c, d) = (rnd(&mut rng, 0.98), rnd(&mut rng, 0.98));
        b.add_molecule(sp, &[c, d], tag::ION);
    }
    for k in 0..n_oil + n_oil / 4 {
        let c = rnd(&mut rng, 0.5);
        b.add_molecule(if k < n_oil { so } else { se }, &[c], tag::SOLVENT);
    }
    b.fill(w, n_w, tag::SOLVENT, |p| p[2] > 0.45 * lbox[2] && (!slab || p[2] < lbox[2] - 0.5), &mut rng);
    let spec = b.finish();
    let types = spec.ptype.clone();
    let n = types.len();
    let l = lbox.map(|x| x as f64);
    let params = Params { dt: 0.04, lambda: 0.65, seed: 1, simd: true, wall_z: slab };
    let report = |what: &str, pos: &[[f32; 3]], f: &[[f32; 3]], w: [f64; 3], energy: Option<f64>, secs: f64| {
        let p: Vec<[f64; 3]> = pos.iter().map(|x| x.map(|v| v as f64)).collect();
        let r = ccs_dpd::born::reference(&born, &p, &types, l, !slab);
        if born.pairs.is_some() {
            println!("  pair term {:.3} of the energy {:.3}", r.pair_energy, r.energy);
        }
        let (mut s2, mut d2, mut dmax, mut fmax) = (0.0, 0.0, 0.0f64, 0.0f64);
        let mut net = [0.0f64; 3];
        for i in 0..n {
            for d in 0..3 {
                let df = f[i][d] as f64 - r.forces[i][d];
                s2 += r.forces[i][d] * r.forces[i][d];
                d2 += df * df;
                dmax = dmax.max(df.abs());
                fmax = fmax.max(r.forces[i][d].abs());
                net[d] += f[i][d] as f64;
            }
        }
        println!("{what}: rms force (direct sum) {:.4}, largest {:.2}; rms error {:.2e} (relative {:.2e}), largest error {:.2e}; net force {:.1e} {:.1e} {:.1e}",
            (s2 / (3 * n) as f64).sqrt(), fmax, (d2 / (3 * n) as f64).sqrt(), (d2 / s2).sqrt(), dmax, net[0], net[1], net[2]);
        println!("  virial direct {:.3} {:.3} {:.3} | engine {:.3} {:.3} {:.3}", r.virial[0], r.virial[1], r.virial[2], w[0], w[1], w[2]);
        match energy {
            Some(e) => println!("  energy direct {:.3} | engine {:.3} ({:.2} kT per ion); time of the engine {:.4} s", r.energy, e, r.energy / (2 * n_pairs) as f64 / ff.kt as f64, secs),
            None => println!("  energy direct {:.3} ({:.2} kT per ion); time of the engine {:.4} s", r.energy, r.energy / (2 * n_pairs) as f64 / ff.kt as f64, secs),
        }
    };
    println!("{} ions, {} beads in {:.2} x {:.2} x {:.2} r_c{}", 2 * n_pairs, n, l[0], l[1], l[2], if slab { " (slab, walls in z)" } else { "" });
    if !slab {
        // CPU engine: forces with and without the term (same thermostat random numbers)
        let mut e = Engine::new(spec.clone(), ff.clone(), params);
        let pos = e.positions_by_id();
        let t0 = Instant::now();
        let with = e.recompute_forces_by_id(true);
        let secs = t0.elapsed().as_secs_f64();
        let wv = e.virial_diag();
        e.ff.born = None;
        let without = e.recompute_forces_by_id(true);
        let w0 = e.virial_diag();
        let f: Vec<[f32; 3]> = (0..n).map(|i| [0, 1, 2].map(|d| with[i][d] - without[i][d])).collect();
        report("CPU engine", &pos, &f, [0, 1, 2].map(|d| wv[d] - w0[d]), None, secs);
    }
    #[cfg(feature = "cudarc")]
    {
        let mut e = ccs_dpd::gpu::GpuEngine::new(spec, ff.clone(), params, 0).unwrap();
        let pos = Simulator::positions_by_id(&mut e);
        let t0 = Instant::now();
        let (f, w, energy) = e.try_born_forces().unwrap();
        report("GPU engine", &pos, &f, w, Some(energy), t0.elapsed().as_secs_f64());
    }
}

fn make_engine(backend: &str, spec: ccs_dpd::system::SystemSpec, ff: ForceField, params: Params, profile: bool) -> Box<dyn Simulator> {
    if backend == "gpu" {
        #[cfg(feature = "cudarc")]
        {
            match ccs_dpd::gpu::GpuEngine::new(spec.clone(), ff.clone(), params, 0) {
                Ok(mut g) => {
                    g.profile = profile;
                    return Box::new(g);
                }
                Err(err) => eprintln!("CUDA backend unavailable ({err}), falling back to the CPU"),
            }
        }
        #[cfg(not(feature = "cudarc"))]
        eprintln!("built without the `cudarc` feature, using the CPU");
    }
    let _ = profile;
    Box::new(Engine::new(spec, ff, params))
}

fn run(a: &Args, spec: ccs_dpd::system::SystemSpec, mut ff: ForceField, out: PathBuf, title: &str) {
    let mut spec = spec;
    let topology_seed = a.get("seed", 1u64);
    let mut dynamics_seed = topology_seed;
    let mut nmin = a.get("minimize", 100usize);
    if let Some(b) = &a.branch {
        if a.flag("branch-relay") {
            // a branch of a branch under a barostat: the header box of the trajectory is the box
            // the earlier branch started with, not the one the builder makes
            use std::io::Read;
            let mut h = [0u8; 24];
            std::fs::File::open(&b.traj).and_then(|mut f| f.read_exact(&mut h)).unwrap_or_else(|e| panic!("--branch-traj {}: {e}", b.traj));
            spec.lbox = [0, 1, 2].map(|k| f32::from_le_bytes(h[12 + 4 * k..16 + 4 * k].try_into().unwrap()));
        }
        load_branch_frame(std::path::Path::new(&b.traj), b.step, &mut spec).unwrap_or_else(|e| panic!("--branch-traj {}: {e}", b.traj));
        nmin = 0;
        dynamics_seed = b.seed;
        println!("branch: {} step {}, topology seed {topology_seed}, fresh velocities and noise with seed {}, local step 0", b.traj, b.step, b.seed);
    }
    std::fs::create_dir_all(&out).unwrap();
    if a.branch.is_some() {
        assert!(std::fs::read_dir(&out).unwrap().next().is_none(), "a branch needs a new or empty --out directory");
    }
    let run_json = || {
        let j = Json::default().str("title", title);
        match &a.branch {
            Some(b) => j
                .str("branch_pulse", &a.s("branch-pulse", "off"))
                .str("branch_traj", &b.traj)
                .raw("branch_step", &b.step.to_string())
                .raw("branch_seed", &b.seed.to_string())
                .raw("topology_seed", &topology_seed.to_string()),
            None => j,
        }
    };
    // unit mapping and volume based bond lengths for this composition (MFsim rule)
    let mut count = vec![0usize; ff.ntypes()];
    for &t in &spec.ptype {
        count[t as usize] += 1;
    }
    let dt: f32 = a.get("dt", 0.04);
    let units = physical_units(a, mfd_params::mfsim_units(&ff, &count, dt as f64));
    match a.s("bonds", "mfsim").as_str() {
        // MFsim rule: sum of the radii of the solvent-accessible fragment volumes
        "mfsim" => ff.set_volume_based_bond_lengths(units.rc_angstrom, a.get("min-bond", 0.0)),
        // distance of the fragment centres in the real molecule (1.27 A per heavy atom on the path)
        "geom" => ff.set_geometric_bond_lengths(units.rc_angstrom, |s| 0.5 * particle_set::PATH_STEP * particle_set::path_atoms(s)),
        o => panic!("--bonds mfsim | geom (got {o})"),
    }
    // --elec ewald: Gaussian charge clouds of width --charge-sigma (r_c) with the Bjerrum length of
    // water at this temperature, summed over all periodic images; charged-charged a_ij from the
    // uncharged parents (--charge-aij thesis keeps 50 / 1)
    if a.s("elec", "on") == "ewald" {
        let ew = GaussEwald::physical(ff.temperature_k, units.rc_angstrom, ff.kt as f64, a.get("charge-sigma", 0.5));
        if let Some(el) = ff.elec.as_mut() {
            el.ewald = Some(ew);
        }
        println!(
            "electrostatics: Gaussian charge clouds, sigma = {} r_c = {:.2} A, Bjerrum length {:.3} A (eps_r = {:.2}), Gamma = {:.4}; contact energy of an opposite pair {:.2} kT",
            ew.sigma,
            ew.sigma as f64 * units.rc_angstrom,
            ewald::bjerrum_length(ff.temperature_k),
            ewald::water_permittivity(ff.temperature_k),
            ew.gamma,
            -ew.pair_energy(0.0) / ff.kt as f64
        );
        if a.s("charge-aij", "parent") == "parent" {
            for (p, q, old, new) in particle_set::neutral_parent_repulsion(&mut ff).unwrap_or_else(|e| panic!("{e}")) {
                println!("  a({p}, {q}): {old:.2} -> {new:.2} (uncharged parents)");
            }
        }
    }
    // --born local: Born energy of every charged bead with the permittivity of the beads around it
    // (born.rs). The set must be one without a Born term in its a_ij (it then has the two sections).
    match a.s("born", "off").as_str() {
        "off" => {}
        "local" if !ff.has_charges() => println!("Born term: no charged beads with electrostatics, nothing to do"),
        "local" => {
            let (born, notes) = born_parameters(a, &ff, units.rc_angstrom);
            println!(
                "Born term with the local permittivity: shell 1 within r_c, shell 2 from r_c to 2 r_c, zero in water (eps_r = {:.2})",
                1.0 / born.inv_eps_ref
            );
            match born.pairs {
                Some(p) => println!(
                    "  charged beads interact with the mean of their two effective permittivities instead of water: full to {} r_c, switched off at {} r_c (clouds of {} r_c)",
                    p.r_on, p.r_cut, p.sigma
                ),
                None => println!("  no pair term (--born-pairs off): charged beads interact as in water"),
            }
            notes.iter().for_each(|l| println!("  {l}"));
            println!("  permittivities: {}", ff.names.iter().zip(&born.eps).map(|(n, e)| format!("{n} {e:.2}")).collect::<Vec<_>>().join(", "));
            ff.born = Some(born);
        }
        o => panic!("--born off | local (got {o})"),
    }
    // --eps local: the long-range sum with the permittivity of the beads on the mesh (dielectric.rs).
    // The mesh then holds the Born energy beyond the charge clouds and the interaction of the ions
    // in the medium: the Born term keeps the rest of its two shells and loses its pair term.
    if eps_uniform(a) && ff.has_charges() {
        let mut d = eps_parameters(a, &ff, units.rc_angstrom);
        let w = d.eps_ref;
        d.eps.iter_mut().for_each(|e| *e = w);
        println!("long-range sum by the solver of the local permittivity with eps = {w:.2} for every bead (--eps uniform): the Ewald sum of the mesh, conjugate gradients to the residual {:e}", d.tol);
        ff.dielectric = Some(d);
    }
    if eps_local(a) {
        if !ff.has_charges() {
            println!("local permittivity on the mesh: no charged beads with electrostatics, nothing to do");
        } else {
            let d = eps_parameters(a, &ff, units.rc_angstrom);
            let sigma = ff.elec.as_ref().unwrap().ewald.unwrap().sigma;
            println!(
                "long-range sum with the local permittivity: div(eps grad phi) = -4 pi rho on the mesh, eps = {:.2} where there are no beads; conjugate gradients to the residual {:e} (at most {} iterations per step)",
                d.eps_ref, d.tol, d.max_iter
            );
            match ff.born.as_mut() {
                Some(b) => {
                    b.mesh_sigma = Some(sigma);
                    for t in (0..ff.names.len()).filter(|&t| b.energy[t] != 0.0) {
                        let f = ccs_dpd::dielectric::resplit(b.radius[t] as f64, sigma as f64);
                        println!(
                            "  Born term of {}: shells keep {:.3} and {:.3} of the Born energy (without the mesh permittivity {:.3} and {:.3}); the mesh holds the part beyond the clouds",
                            ff.names[t], f[0], f[1], 1.0 - b.radius[t], b.radius[t]
                        );
                    }
                }
                None => println!("  no Born term (--born off): the charged beads have the Born energy of the charge clouds only (radius {:.2} r_c)", sigma as f64 * std::f64::consts::PI.sqrt()),
            }
            if ff.born.is_none() {
                println!("  permittivities: {}", ff.names.iter().zip(&d.eps).map(|(n, e)| format!("{n} {e:.2}")).collect::<Vec<_>>().join(", "));
            }
            ff.dielectric = Some(d);
        }
    }
    if let Some(h) = a.map.get("h-max") {
        if let Some(ew) = ff.elec.as_mut().and_then(|e| e.ewald.as_mut()) {
            ew.h_max = h.parse().unwrap();
        }
    }
    // --pair "CaW,DMPN=3.5;CaW,HAcN=0.5" or --pair @file (one `A B value` per line, # comments):
    // repulsion of single pairs, set after every rule above. For the hydrated ions, which the
    // rules treat as water (data/ion_pairs_*.txt holds values anchored on measured association
    // constants).
    if let Some(list) = a.map.get("pair") {
        let text = match list.strip_prefix('@') {
            Some(file) => std::fs::read_to_string(file).unwrap_or_else(|e| panic!("--pair @{file}: {e}")),
            None => list.replace(';', "\n"),
        };
        for ln in text.lines().map(|l| l.split('#').next().unwrap().trim()).filter(|l| !l.is_empty()) {
            let f: Vec<&str> = ln.split(|c: char| c == ',' || c == '=' || c.is_whitespace()).filter(|x| !x.is_empty()).collect();
            assert_eq!(f.len(), 3, "--pair: expected `A,B=value` or `A B value`, got '{ln}'");
            let v: f32 = f[2].parse().unwrap_or_else(|_| panic!("--pair: bad value in '{ln}'"));
            assert!(v.is_finite(), "--pair: bad value in '{ln}'");
            // a pair with a fragment that is not in this system is skipped, so one file serves all runs
            let (Some(i), Some(j)) = (fragment_index(&ff, f[0]), fragment_index(&ff, f[1])) else { continue };
            let n = ff.ntypes();
            println!("  a({}, {}): {:.2} -> {v:.2} (--pair)", ff.names[i], ff.names[j], ff.a[i * n + j]);
            ff.a[i * n + j] = v;
            ff.a[j * n + i] = v;
        }
    }
    // --a-shift x: all a_ij + x (same Flory-Huggins differences, stiffer liquid)
    if let Some(x) = a.map.get("a-shift") {
        let x: f32 = x.parse().unwrap();
        ff.a.iter_mut().for_each(|v| *v += x);
        let w = ff.type_index("H2O").unwrap_or(0);
        println!("a_ij shifted by {x}: a(H2O, H2O) = {:.2}, 1/kappa = {:.1}", ff.a(w, w), 1.0 + 0.202 * 3.0 * ff.a(w, w) / ff.kt);
    }
    // --type-volumes "Et=60.5,MeAc=93.8": real volume of single fragments in A^3. A bead of volume v
    // has the density rho_i = 3 v0 / v in its pure liquid (v0 = r_c^3 / 3) at the pressure p of the
    // water beads. Its self-repulsion follows from the equation of state p = rho kT + alpha a rho^2
    // (Groot & Warren 1997, alpha = 0.101); the cross terms keep the Flory-Huggins parameter of the
    // particle set: a_ij = sqrt(a_ii a_jj) + p chi_ij / (0.0454 (a_ii rho_i + a_jj rho_j))
    // (Kacar, Peters & de With 2013). For equal volumes this is the mapping of the set itself.
    if let Some(tv) = a.map.get("type-volumes") {
        let n = ff.ntypes();
        let (alpha, c, kt) = (0.101f32, 0.0454f32, ff.kt);
        let w = ff.type_index("H2O").expect("--type-volumes needs water as the reference liquid");
        let p = 3.0 * kt + alpha * ff.a(w, w) * 9.0;
        let v0 = units.rc_angstrom.powi(3) / 3.0;
        let mut rho = vec![3.0f32; n];
        for item in tv.split(',') {
            let (name, v) = item.split_once('=').unwrap_or_else(|| panic!("--type-volumes {item}: expected name=volume"));
            let t = fragment_index(&ff, name.trim()).unwrap_or_else(|| panic!("--type-volumes: unknown fragment {name}"));
            let volume = v.trim().parse::<f64>().unwrap();
            assert!(volume.is_finite() && volume > 0.0, "--type-volumes {item}: volume must be finite and positive");
            rho[t] = (3.0 * v0 / volume) as f32;
        }
        let old = ff.a.clone();
        let ao = |i: usize, j: usize| old[i * n + j];
        let mut aii: Vec<f32> = (0..n).map(|i| if rho[i] == 3.0 { ao(i, i) } else { (p - rho[i] * kt) / (alpha * rho[i] * rho[i]) }).collect();
        // --type-aii "Bu=80": self-repulsion set directly (e.g. from the density of the liquid of the
        // bonded chains at the pressure of water, which the equation of state of single beads misses)
        if let Some(list) = a.map.get("type-aii") {
            for item in list.split(',') {
                let (name, v) = item.split_once('=').unwrap_or_else(|| panic!("--type-aii {item}: expected name=value"));
                let t = fragment_index(&ff, name.trim()).unwrap_or_else(|| panic!("--type-aii: unknown fragment {name}"));
                aii[t] = v.trim().parse().unwrap_or_else(|_| panic!("--type-aii {item}: bad value"));
            }
        }
        assert!(aii.iter().all(|v| v.is_finite() && *v > 0.0), "--type-volumes: a volume gives invalid self-repulsion");
        // --volume-rule site: the excess a_ij - (a_ii + a_jj) / 2 of the set is a Flory-Huggins
        // parameter per bead volume v0 for both partners. In the mean field of the soft repulsion the
        // free energy of mixing per volume is 2 alpha rho_i rho_j (a_ij - sqrt(a_ii a_jj)) phi_i phi_j,
        // so the same parameter per volume needs the excess times rho_0^2 / (rho_i rho_j): a bead of
        // twice the volume carries twice the transfer free energy. The default rule (kacar) lowers
        // the excess of a larger bead instead.
        let rule = a.s("volume-rule", "kacar");
        assert!(rule == "kacar" || rule == "site", "--volume-rule kacar | site (got {rule})");
        for i in 0..n {
            for j in 0..n {
                let chi = c * 3.0 * (ao(i, i) + ao(j, j)) * (ao(i, j) - 0.5 * (ao(i, i) + ao(j, j))) / (3.0 * kt + alpha * 0.5 * (ao(i, i) + ao(j, j)) * 9.0);
                ff.a[i * n + j] = if i == j {
                    aii[i]
                } else if rule == "site" {
                    (aii[i] * aii[j]).sqrt() + (ao(i, j) - 0.5 * (ao(i, i) + ao(j, j))) * 9.0 / (rho[i] * rho[j])
                } else {
                    (aii[i] * aii[j]).sqrt() + p * chi / (c * (aii[i] * rho[i] + aii[j] * rho[j]))
                };
            }
        }
        if rule == "site" {
            println!("cross terms: Flory-Huggins parameter of the set per bead volume (--volume-rule site)");
        }
        println!("bead volumes per fragment (pressure of the water beads p = {p:.2}):");
        for i in 0..n {
            if rho[i] != 3.0 {
                println!("  {}: {:.1} A^3, pure density {:.3}, a_ii {:.2} -> {:.2}, a(H2O) {:.2} -> {:.2}", ff.names[i], 3.0 * v0 / rho[i] as f64, rho[i], ao(i, i), ff.a(i, i), ao(i, w), ff.a(i, w));
            }
        }
    }
    // --gamma-ss g: friction between two solute beads (everything but water and hydrated ions);
    // --gamma-sw g: friction between a solute bead and a water bead (default: geometric mean).
    // Water-water keeps gamma, which fixes the time unit at the self-diffusion of water.
    if let Some(g) = a.map.get("gamma-ss") {
        let g: f32 = g.parse().unwrap();
        let gsw: f32 = a.get("gamma-sw", (g * ff.gamma).sqrt());
        let n = ff.ntypes();
        let solvent: Vec<bool> = ff.names.iter().map(|s| particle_set::uncharged_parent(s) == "H2O").collect();
        for i in 0..n {
            for j in 0..n {
                let gij = match (solvent[i], solvent[j]) {
                    (true, true) => ff.gamma,
                    (false, false) => g,
                    _ => gsw,
                };
                ff.gamma_scale[i * n + j] = (gij / ff.gamma).sqrt();
            }
        }
        println!("pair friction: water-water {:.3}, solute-water {gsw:.3}, solute-solute {g:.3}", ff.gamma);
    }
    // sensitivity options: fixed bond length / spring constant, molar-mass weighted beads
    if let Some(r0) = a.map.get("bond-r0") {
        let r0: f32 = r0.parse().unwrap();
        ff.bond_r0.iter_mut().for_each(|v| *v = r0);
    }
    if let Some(k) = a.map.get("bond-k") {
        ff.bond.k = k.parse().unwrap();
    }
    // --chains FILE: bonded terms of the alkyl chains from the real chain (tools/ris_stiffness.py).
    // Lines `bond A B r0 k` and `angle A B C r0 k` with r0 in Angstrom and k in kT per A^2 at the
    // temperature of the run; an angle line is a spring between the two outer beads of a bonded
    // triple A-B-C. Bonds that carry their own parameters (peptide springs) are left as they are.
    // --pair-aij "Pr-H2O=80,Bu-H2O=95": repulsion of single pairs of fragments set directly, after
    // all other rules (trial: chain-water repulsion from the measured tension of the alkane-water
    // interface instead of the particle set)
    if let Some(list) = a.map.get("pair-aij") {
        let n = ff.ntypes();
        for item in list.split(',') {
            let (pair, v) = item.split_once('=').unwrap_or_else(|| panic!("--pair-aij {item}: expected A-B=value"));
            let (x, y) = pair.split_once('-').unwrap_or_else(|| panic!("--pair-aij {item}: expected A-B=value"));
            let v: f32 = v.trim().parse().unwrap_or_else(|_| panic!("--pair-aij {item}: bad value"));
            // a fragment that is not in the system is skipped: one list serves several lipids
            if let (Some(i), Some(j)) = (fragment_index(&ff, x.trim()), fragment_index(&ff, y.trim())) {
                println!("  a({}, {}): {:.2} -> {v:.2} (--pair-aij)", ff.names[i], ff.names[j], ff.a[i * n + j]);
                ff.a[i * n + j] = v;
                ff.a[j * n + i] = v;
            }
        }
    }
    let exclude = a.s("exclude", "none");
    let (ex12, ex13) = match exclude.as_str() {
        "none" => (false, false),
        "12" => (true, false),
        "13" => (true, true),
        o => panic!("--exclude none | 12 | 13 (got {o})"),
    };
    assert!(!ex12 || a.map.contains_key("chains"), "--exclude applies to the pairs that take their terms from --chains");
    if let Some(file) = a.map.get("chains") {
        let rc = units.rc_angstrom;
        let ks = ff.kt as f64 * rc * rc;
        let idx = |s: &str| fragment_index(&ff, s);
        let mut bond_tab: Vec<(usize, usize, f32, f32)> = Vec::new();
        let mut angle_tab: Vec<(usize, usize, usize, f32, f32)> = Vec::new();
        // bend A B C u_0 ... u_m: bending potential U / kT of the angle at B on a uniform grid of
        // cos theta from -1 (straight) to 1
        let mut bend_tab: Vec<(usize, usize, usize, u32)> = Vec::new();
        let mut bend_tables: Vec<f32> = Vec::new();
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("--chains {file}: {e}"));
        for ln in text.lines() {
            let f: Vec<&str> = ln.split('#').next().unwrap_or("").split_whitespace().collect();
            if f.is_empty() {
                continue;
            }
            let num = |s: &str| -> f64 { s.parse().unwrap_or_else(|_| panic!("--chains {file}: bad number in '{ln}'")) };
            match (f[0], f.len()) {
                ("bond", 5) => {
                    if let (Some(x), Some(y)) = (idx(f[1]), idx(f[2])) {
                        bond_tab.push((x, y, (num(f[3]) / rc) as f32, (num(f[4]) * ks) as f32));
                    }
                }
                ("angle", 6) => {
                    if let (Some(x), Some(y), Some(z)) = (idx(f[1]), idx(f[2]), idx(f[3])) {
                        angle_tab.push((x, y, z, (num(f[4]) / rc) as f32, (num(f[5]) * ks) as f32));
                    }
                }
                ("bend", m) if m >= 7 => {
                    if let (Some(x), Some(y), Some(z)) = (idx(f[1]), idx(f[2]), idx(f[3])) {
                        let u: Vec<f64> = f[4..].iter().map(|v| num(v) * ff.kt as f64).collect();
                        bend_tab.push((x, y, z, (bend_tables.len() / ccs_dpd::chain::ANGLE_TAB) as u32));
                        bend_tables.extend(ccs_dpd::chain::bend_table(&u));
                    }
                }
                _ => panic!("--chains {file}: cannot read '{ln}'"),
            }
        }
        let n = spec.n();
        let topo = &spec.topo;
        let ty = |p: usize| spec.ptype[p] as usize;
        let mut edges: Vec<(u32, u32, f32, f32, bool)> = Vec::new();
        let mut bends: Vec<[u32; 4]> = Vec::new();
        let (mut nb, mut na) = (0usize, 0usize);
        let (mut nx12, mut nx13) = (0usize, 0usize);
        for p in 0..n {
            let (e0, e1) = (topo.bond_start[p] as usize, topo.bond_start[p + 1] as usize);
            for e in e0..e1 {
                let q = topo.bond_partner[e] as usize;
                if p < q {
                    let (mut r0, mut k) = (topo.bond_r0[e], topo.bond_k[e]);
                    let mut ex = false;
                    if r0.is_nan() && k.is_nan() {
                        if let Some(t) = bond_tab.iter().find(|t| (t.0, t.1) == (ty(p), ty(q)) || (t.1, t.0) == (ty(p), ty(q))) {
                            r0 = t.2;
                            k = t.3;
                            nb += 1;
                            ex = ex12;
                            nx12 += ex as usize;
                        }
                    }
                    edges.push((p as u32, q as u32, r0, k, ex));
                }
            }
            // springs between the outer beads of the triples with p in the middle
            for e in e0..e1 {
                for g in e + 1..e1 {
                    let (x, z) = (topo.bond_partner[e] as usize, topo.bond_partner[g] as usize);
                    let plain = topo.bond_r0[e].is_nan() && topo.bond_r0[g].is_nan();
                    let joined = (topo.bond_start[x] as usize..topo.bond_start[x + 1] as usize).any(|h| topo.bond_partner[h] as usize == z);
                    if !plain || joined || x == z {
                        continue;
                    }
                    let spring = angle_tab.iter().find(|t| t.1 == ty(p) && ((t.0, t.2) == (ty(x), ty(z)) || (t.2, t.0) == (ty(x), ty(z))));
                    let bend = bend_tab.iter().find(|t| t.1 == ty(p) && ((t.0, t.2) == (ty(x), ty(z)) || (t.2, t.0) == (ty(x), ty(z))));
                    if let Some(t) = spring {
                        edges.push((x.min(z) as u32, x.max(z) as u32, t.3, t.4, ex13));
                        na += 1;
                    } else if bend.is_some() && ex13 {
                        // no spring: the pair is only excluded
                        edges.push((x.min(z) as u32, x.max(z) as u32, 1.0, 0.0, true));
                    }
                    nx13 += (ex13 && (spring.is_some() || bend.is_some())) as usize;
                    if let Some(t) = bend {
                        bends.push([x as u32, p as u32, z as u32, t.3]);
                    }
                }
            }
        }
        spec.topo.set_bonds_excl(n, &edges);
        println!("chains ({file}): {nb} bonds and {na} springs across a bonded triple with the parameters of the real chain");
        if !bends.is_empty() {
            println!("  {} bending terms from {} tables", bends.len(), bend_tab.len());
            for t in &bend_tab {
                let tab = &bend_tables[t.3 as usize * ccs_dpd::chain::ANGLE_TAB..];
                let at = |c: f64| ccs_dpd::chain::bend(tab, c).0 / ff.kt as f64;
                println!("  bend {}-{}-{}: U / kT at 180, 150, 120, 90 degrees {:.2} {:.2} {:.2} {:.2}", ff.names[t.0], ff.names[t.1], ff.names[t.2], at(-1.0), at(-0.866), at(-0.5), at(0.0));
            }
            spec.topo.angles = bends;
            spec.topo.angle_tab = bend_tables;
        }
        if ex12 {
            println!("  bead repulsion taken out of {nx12} bonded pairs and {nx13} pairs across a triple (--exclude {exclude})");
        }
        for t in &bond_tab {
            println!("  bond {}-{}: r0 = {:.4} r_c, k = {:.1}", ff.names[t.0], ff.names[t.1], t.2, t.3);
        }
        for t in &angle_tab {
            println!("  triple {}-{}-{}: r0 = {:.4} r_c, k = {:.1}", ff.names[t.0], ff.names[t.1], ff.names[t.2], t.3, t.4);
        }
    }
    if a.s("masses", "unit") == "molar" {
        let n_all: usize = count.iter().sum();
        let mbar: f64 = count.iter().enumerate().map(|(t, &c)| c as f64 * ff.molar_mass[t]).sum::<f64>() / n_all as f64;
        for t in 0..ff.ntypes() {
            if ff.molar_mass[t] > 0.0 {
                ff.mass[t] = (ff.molar_mass[t] / mbar) as f32;
            }
        }
        println!("bead masses (molar, mean 1): {:?}", ff.mass);
    }
    let write_traj = a.s("traj", "yes") != "no";
    let steps: u64 = a.get("steps", 20_000);
    let n_frames: u64 = a.get("frames", 100);
    let frame_every = (steps / n_frames.max(1)).max(1);
    let obs_every: u64 = a.get("obs-every", 100);
    assert!(obs_every > 0, "--obs-every must be positive");
    let water_stride = a.water_stride();
    let params = Params { dt, lambda: a.get("lambda", 0.65), seed: dynamics_seed, simd: a.s("kernel", "simd") != "scalar", wall_z: a.flag("wall-z") };
    let n = spec.n();
    let lbox = spec.lbox;
    let types0 = spec.ptype.clone();
    let n_charged = types0.iter().filter(|&&t| ff.charge[t as usize] != 0.0).count();
    let backend = a.s("backend", if cfg!(feature = "cudarc") { "gpu" } else { "cpu" });
    let mut e: Box<dyn Simulator> = make_engine(&backend, spec, ff.clone(), params, a.s("profile", "no") == "yes");
    // Optional short perturbation, specified in fractional box coordinates.
    if let Some(raw) = a.map.get("branch-pulse") {
        let fields = raw.split(',').collect::<Vec<_>>();
        assert_eq!(fields.len(), 7, "--branch-pulse type,x,y,z,radius,peak_in_kT,steps");
        let p = ccs_dpd::engine::LocalPulse {
            bead_type: ff.names.iter().position(|name| name == fields[0]).expect("unknown pulse target") as i32,
            fractional: [1, 2, 3].map(|i| fields[i].parse().expect("invalid pulse centre")),
            radius: fields[4].parse().expect("invalid pulse radius"),
            amplitude_kt: fields[5].parse().expect("invalid pulse strength"),
            duration: fields[6].parse().expect("invalid pulse duration"),
        };
        assert!(p.fractional.iter().all(|v| (0.0..1.0).contains(v)));
        assert!(p.radius > 0.0 && lbox.iter().all(|&l| 2.0 * p.radius < l));
        assert!(p.amplitude_kt.is_finite() && (2..=steps).contains(&p.duration));
        e.set_local_pulse(p);
        println!("external pulse {p:?}, excluded from internal energy and pressure");
    }
    let topo = e.topology().clone();
    let mut baro = Barostat::parse(&a.s("barostat", "off"));
    if let Some(b) = baro.as_mut() {
        b.p0 = a.map.get("p0").map(|v| v.parse().unwrap());
        b.tau = a.get("baro-tau", b.tau);
        b.beta = a.get("baro-beta", b.beta);
        b.sample_every = a.get("baro-sample", b.sample_every);
        b.couple_every = a.get("baro-every", b.couple_every);
        b.max_strain = a.get("baro-max", b.max_strain);
        b.p0_window = a.get("baro-p0-window", b.p0_window);
        b.start_step = a.get("baro-start", b.start_step);
        b.gamma0 = a.get("baro-gamma", b.gamma0);
        assert!(b.sample_every > 0 && b.couple_every > 0 && b.couple_every % b.sample_every == 0, "--baro-every must be a positive multiple of --baro-sample > 0");
    }
    println!("== {title}");
    println!(
        "N = {n} beads, box = {:.3} x {:.3} x {:.3} r_c ({:.1} x {:.1} x {:.1} nm), {} molecules, {} bonds, {} charged, backend = {}",
        lbox[0], lbox[1], lbox[2],
        lbox[0] as f64 * units.rc_angstrom / 10.0,
        lbox[1] as f64 * units.rc_angstrom / 10.0,
        lbox[2] as f64 * units.rc_angstrom / 10.0,
        topo.n_molecules(),
        topo.n_bonds(),
        n_charged,
        e.backend()
    );
    println!(
        "units: r_c = {:.3} A, 1 step = {:.1} ps (MFsim/thesis convention), dt = {}, lambda = {}, kT* = {:.4}, gamma = {:.3}",
        units.rc_angstrom,
        units.step_ns * 1e3,
        params.dt,
        params.lambda,
        ff.kt,
        ff.gamma
    );
    if let Some(b) = &baro {
        println!("barostat: {}", b.describe());
    }
    if nmin > 0 {
        e.minimize(nmin, 0.05);
        println!("minimised {nmin} steps");
    }
    if a.flag("chain-check") {
        // forces, virial and energy of the excluded pairs and bending terms: engine against the
        // reference in double precision (chain.rs), after a few steps
        e.run(a.get("steps", 200u64));
        let pos = e.positions_by_id();
        let l = e.lbox().map(|x| x as f64);
        let nt = ff.ntypes();
        let mut fr = vec![[0f64; 3]; n];
        let sr = ccs_dpd::chain::evaluate(&topo, &types0, |i, j| ff.a[i * nt + j] as f64, l, |i| pos[i].map(|x| x as f64), |i, f| { for d in 0..3 { fr[i][d] += f[d]; } });
        match e.chain_forces() {
            Some((f, w)) => {
                let (mut s2, mut d2, mut dmax) = (0.0, 0.0, 0.0f64);
                for i in 0..n {
                    for d in 0..3 {
                        let df = f[i][d] as f64 - fr[i][d];
                        s2 += fr[i][d] * fr[i][d];
                        d2 += df * df;
                        dmax = dmax.max(df.abs());
                    }
                }
                println!("chain check ({}): rms force of the chain terms {:.4}, rms error {:.2e} (relative {:.2e}), largest {:.2e}", e.backend(), (s2 / (3 * n) as f64).sqrt(), (d2 / (3 * n) as f64).sqrt(), (d2 / s2.max(1e-300)).sqrt(), dmax);
                println!("  excluded pairs: virial reference {:.3} {:.3} {:.3}, engine {:.3} {:.3} {:.3}; energy {:.3} | {:.3}", sr.w_excl[0], sr.w_excl[1], sr.w_excl[2], w[0], w[1], w[2], sr.u_excl, w[3]);
                println!("  bending terms:  virial reference {:.3} {:.3} {:.3}, engine {:.3} {:.3} {:.3}; energy {:.3} | {:.3}", sr.w_bend[0], sr.w_bend[1], sr.w_bend[2], w[4], w[5], w[6], sr.u_bend, w[7]);
            }
            None => println!("chain check: this engine uses the reference itself; excluded pairs energy {:.3}, bending energy {:.3}", sr.u_excl, sr.u_bend),
        }
        let o = e.observables();
        println!("  observables: kT {:.4}, u_cons {:.2}, u_bond {:.2}, W_c {:.2}, W_b {:.2}", o.temperature, o.u_conservative, o.u_bond, o.virial_conservative, o.virial_bond);
        return;
    }
    let hyd: Vec<bool> = ff.names.iter().map(|s| mfd_params::is_hydrophobic(s)).collect();
    let lipids = LipidSet::from_topology(&topo, hyd.clone());
    // trajectory: all lipid beads, all ions + every k-th solvent bead
    let sel: Vec<u32> = (0..n as u32)
        .filter(|&i| {
            let m = topo.mol_of[i as usize] as usize;
            let sp = &topo.species[topo.mol_species[m] as usize];
            sp.name != "Wall" && (sp.n_beads() > 1 || topo.mol_tag[m] == tag::CARGO || topo.mol_tag[m] == tag::ION || (i as usize) % water_stride == 0)
        })
        .collect();
    let mut traj = TrajectoryWriter::create(&out.join("traj.bin"), lbox, sel, &types0, &topo).unwrap();
    // Keep metadata consistent for tools reading a trajectory while the simulation runs.
    let write_meta = |baro: &Option<Barostat>| {
        let meta = run_json()
            .nums("box", &lbox.map(|x| x as f64))
            .strs("types", &ff.names)
            .num("rc_angstrom", units.rc_angstrom)
            .num("temperature_k", ff.temperature_k)
            .num("step_ns", units.step_ns)
            .num("frame_every", frame_every as f64)
            .num("water_stride", water_stride as f64)
            .str("barostat", &baro.as_ref().map(|b| b.describe()).unwrap_or_else(|| "off".into()))
            .build();
        std::fs::write(out.join("meta.json"), meta).unwrap();
    };
    write_meta(&baro);
    // pressure tensor (virial part) without barostat: every `ptensor-every` steps
    let pt_every: u64 = a.get("ptensor-every", 0);
    let mut pt_sum = [0f64; 3];
    let mut pt_n = 0u64;
    let mut obs_csv = Csv::create(&out.join("observables.csv"), &["step", "time_us", "kT", "pressure", "u_cons", "u_bond", "w_elec", "lx", "ly", "lz", "p_lat", "p_zz"]).unwrap();
    let mut mem_csv = Csv::create(
        &out.join("membrane.csv"),
        &["step", "time_us", "z_center", "in_other_leaflet", "transitions", "hole_fraction", "n_aggregates", "largest_aggregate"],
    )
    .unwrap();
    let pos0 = e.positions_by_id();
    let mid0 = MidSurface::compute(&pos0, &types0, &hyd, lbox, 6.0);
    // A single mid-surface cannot describe both bilayers of an osmotic run.
    // tools/osmotic_analysis.py tracks their individual positions and fluxes.
    let osmotic = a.command == "osmotic";
    let planar = !osmotic && !lipids.is_empty() && a.s("planar", if a.command == "membrane" { "yes" } else { "no" }) == "yes";
    let (mut pair_area, mut pair_frames) = (0.0, 0u64);
    let mut tracker = LeafletTracker::new(&lipids, &pos0, &mid0, lbox[2], 0.75);
    // profile range: the initial box height (planar membranes; bins outside a shrinking box are skipped)
    let mut prof = Profiles::new(lbox[2], 0.2, ff.ntypes());
    let prof_from = (steps as f64 * a.get("profile-from", 0.5)) as u64;
    if write_traj {
        traj.write_frame(0, e.lbox(), &pos0).unwrap();
    }
    // optional anchoring (`--anchor <species>`): the last bead of every molecule of that species
    // stays where it is after the minimisation, for the whole run. The rest of the molecule hangs
    // on it by its ordinary bond spring (a layer grafted to the wall).
    // The beads of a solid surface (species "Wall", `--wall-beads`) are always fixed.
    let mut anchor_names: Vec<String> = a.s("anchor", "").split(',').filter(|s| !s.is_empty()).map(String::from).collect();
    if topo.species.iter().any(|s| s.name == "Wall") && !anchor_names.iter().any(|s| s == "Wall") {
        anchor_names.push("Wall".to_string());
    }
    let mut anchored: Vec<u32> = Vec::new();
    for anchor in &anchor_names {
        let v: Vec<u32> = (0..topo.mol_species.len()).filter(|&m| &topo.species[topo.mol_species[m] as usize].name == anchor).map(|m| topo.mol_first[m + 1] - 1).collect();
        assert!(!v.is_empty(), "--anchor {anchor}: no molecule of that species");
        println!("anchored: the last bead of {} {anchor} molecules is fixed for the whole run", v.len());
        anchored.extend(v);
    }
    if !anchored.is_empty() {
        e.set_frozen(&anchored);
    }
    // optional fixed phase: beads of one molecule tag do not move for the first steps
    let freeze_steps: u64 = a.get("freeze-steps", 0);
    if freeze_steps > 0 {
        // one tag or several ("1,2,4,5": both leaflets of a membrane and of a vesicle)
        let ft: Vec<u32> = a.s("freeze-tag", &tag::PEPTIDE.to_string()).split(',').map(|t| t.trim().parse().expect("--freeze-tag: tag numbers")).collect();
        let mut ids: Vec<u32> = (0..n as u32).filter(|&i| ft.contains(&topo.mol_tag[topo.mol_of[i as usize] as usize])).collect();
        println!("fixed phase: {} beads (tags {ft:?}) frozen for {freeze_steps} steps", ids.len());
        ids.extend_from_slice(&anchored);
        e.set_frozen(&ids);
    }
    // --eps-profile N: lateral mean of the potential along z every N steps (local permittivity)
    let eps_profile: u64 = if ff.dielectric.is_some() { a.get("eps-profile", 0) } else { 0 };
    let mut pot_file: Option<std::io::BufWriter<std::fs::File>> = None;
    let mut pot_nodes: Vec<usize> = Vec::new();
    let (mut eps_sum, mut eps_face_sum, mut eps_z, mut eps_n): (Vec<f64>, Vec<f64>, Vec<f64>, u64) = (Vec::new(), Vec::new(), Vec::new(), 0);
    let (mut net2, mut net_n, mut net_m) = ([0.0f64; 3], 0u64, 0usize);
    let t0 = Instant::now();
    let mut last_report = Instant::now();
    for s in 1..=steps {
        if freeze_steps > 0 && s == freeze_steps + 1 {
            e.set_frozen(&anchored);
            println!("fixed phase ended at step {freeze_steps}");
        }
        let mut sampled = false;
        if let Some(b) = baro.as_mut() {
            if b.wants_sample(s) {
                let w = e.step_virial();
                if let Some(sc) = b.sample(s, w, e.lbox(), n, ff.kt as f64, dt as f64) {
                    e.rescale(sc);
                }
                sampled = true;
            }
        }
        if !sampled && pt_every > 0 && s % pt_every == 0 {
            let w = e.step_virial();
            let v: f64 = e.lbox().iter().map(|&l| l as f64).product();
            for k in 0..3 {
                pt_sum[k] += w[k] / v;
            }
            pt_n += 1;
            sampled = true;
        }
        if !sampled {
            e.step();
        }
        if s % obs_every == 0 || s == steps {
            let o = e.observables();
            let lb = e.lbox();
            let lp = if pt_n > 0 {
                let r = pt_sum.map(|x| x / pt_n as f64);
                pt_sum = [0.0; 3];
                pt_n = 0;
                r
            } else {
                baro.as_ref().map(|b| b.last_p).unwrap_or([f64::NAN; 3])
            };
            obs_csv
                .row(&[
                    s as f64,
                    s as f64 * units.step_ns * 1e-3,
                    o.temperature,
                    o.pressure,
                    o.u_conservative,
                    o.u_bond,
                    o.virial_elec,
                    lb[0] as f64,
                    lb[1] as f64,
                    lb[2] as f64,
                    0.5 * (lp[0] + lp[1]),
                    lp[2],
                ])
                .unwrap();
        }
        if s % frame_every == 0 || s == steps {
            let pos = e.positions_by_id();
            let lb = e.lbox();
            if write_traj {
                traj.write_frame(s, lb, &pos).unwrap();
            }
            if osmotic {
                if s >= prof_from {
                    pair_area += lb[0] as f64 * lb[1] as f64;
                    pair_frames += 1;
                }
            } else if !lipids.is_empty() {
                let mid = MidSurface::compute(&pos, &types0, &hyd, lb, 6.0);
                let other = if planar { tracker.update(&lipids, &pos, &mid, lb[2]) } else { 0 };
                let holes = if planar { analysis::hole_fraction(&pos, &types0, &hyd, lb, 2.0) } else { 0.0 };
                let agg = analysis::aggregates(&lipids, &topo, &pos, &types0, lb, 1.0);
                if planar && s >= prof_from {
                    prof.add(&pos, &types0, &mid, lb);
                }
                mem_csv
                    .row(&[
                        s as f64,
                        s as f64 * units.step_ns * 1e-3,
                        mid.z_center as f64,
                        other as f64,
                        tracker.transitions as f64,
                        holes,
                        agg.len() as f64,
                        *agg.first().unwrap_or(&0) as f64,
                    ])
                    .unwrap();
            }
        }
        if eps_profile > 0 && (s % eps_profile == 0 || s == steps) {
            if let Some(pp) = e.potential_profile() {
                use std::io::Write;
                if pot_file.is_none() {
                    // nodes of the box (the mesh of a slab goes on above it)
                    pot_nodes = (0..pp.z.len()).filter(|&i| pp.z[i] <= e.lbox()[2] as f64 + 1e-6).collect();
                    pot_nodes.sort_by(|&i, &j| pp.z[i].total_cmp(&pp.z[j]));
                    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("potential.csv")).unwrap());
                    writeln!(f, "# potential in kT/e (lateral mean) at the heights z in r_c of the header; e0: uniform field of a slab in kT/(e r_c); series: sum over the layers of h (1 / eps_face - 1 / eps_water) in r_c, eps_face the lateral mean of the faces between two layers of nodes").unwrap();
                    writeln!(f, "step,e0,series,{}", pot_nodes.iter().map(|&i| format!("{:.4}", pp.z[i])).collect::<Vec<_>>().join(",")).unwrap();
                    pot_file = Some(f);
                    eps_z = pot_nodes.iter().map(|&i| pp.z[i]).collect();
                    eps_sum = vec![0.0; pot_nodes.len()];
                    eps_face_sum = vec![0.0; pot_nodes.len()];
                }
                let f = pot_file.as_mut().unwrap();
                let eps_w = ff.dielectric.as_ref().map(|d| d.eps_ref as f64).unwrap_or(1.0);
                let hz = if pot_nodes.len() > 1 { pp.z[pot_nodes[1]] - pp.z[pot_nodes[0]] } else { 0.0 };
                let series: f64 = pot_nodes.iter().map(|&i| hz * (1.0 / pp.eps_face[i] - 1.0 / eps_w)).sum();
                writeln!(f, "{s},{:.6e},{series:.6},{}", pp.e0, pot_nodes.iter().map(|&i| format!("{:.5}", pp.phi[i])).collect::<Vec<_>>().join(",")).unwrap();
                for a in 0..3 {
                    net2[a] += pp.net_force[a] * pp.net_force[a];
                }
                net_n += 1;
                net_m = pp.charged;
                if s >= prof_from {
                    for (j, &i) in pot_nodes.iter().enumerate() {
                        eps_sum[j] += pp.eps[i];
                        eps_face_sum[j] += pp.eps_face[i];
                    }
                    eps_n += 1;
                }
            }
        }
        if last_report.elapsed().as_secs_f64() > 5.0 || s == steps {
            let el = t0.elapsed().as_secs_f64();
            println!(
                "step {s:>7}/{steps}  {:.1} steps/s  T = {:.4}  eta {:.0} s",
                s as f64 / el,
                e.temperature(),
                (steps - s) as f64 * el / s as f64
            );
            last_report = Instant::now();
        }
    }
    e.finish();
    let wall = t0.elapsed().as_secs_f64();
    let tm = e.timers().clone();
    let per = |x: f64| 1e3 * x / tm.steps.max(1) as f64;
    println!(
        "done: {steps} steps in {wall:.1} s ({:.1} steps/s, {:.1} M bead-steps/s); per step [ms]: bin {:.3} sort {:.3} gather {:.3} pair+bond {:.3} elec {:.3}",
        steps as f64 / wall,
        n as f64 * steps as f64 / wall / 1e6,
        per(tm.drift_bin),
        per(tm.sort),
        per(tm.gather),
        per(tm.pair),
        per(tm.elec)
    );
    if tm.eps_solves > 0 {
        println!(
            "local permittivity: {:.2} iterations per step, mean residual {:.2e}, {} of {} solutions stopped at the largest number of iterations",
            tm.eps_iterations as f64 / tm.eps_solves as f64,
            tm.eps_residual / tm.eps_solves as f64,
            tm.eps_unconverged,
            tm.eps_solves
        );
        if net_n > 0 {
            let r = net2.map(|x| (x / net_n as f64).sqrt());
            println!(
                "  sum of the forces of the mesh before it is taken from the {net_m} charged beads: rms {:.3} {:.3} {:.3} ({:.2e} {:.2e} {:.2e} per charged bead; {net_n} samples)",
                r[0], r[1], r[2], r[0] / net_m as f64, r[1] / net_m as f64, r[2] / net_m as f64
            );
        }
    }
    if eps_n > 0 {
        // mean permittivity of the nodes and of the faces towards the next node along z
        let mut pc = Csv::create(&out.join("permittivity.csv"), &["z_rc", "eps_node", "eps_face_z"]).unwrap();
        for j in 0..eps_z.len() {
            pc.row(&[eps_z[j], eps_sum[j] / eps_n as f64, eps_face_sum[j] / eps_n as f64]).unwrap();
        }
    }
    drop(pot_file);
    // profiles + thickness
    let mut summary = run_json()
        .num("n_beads", n as f64)
        .num("n_lipids", lipids.len() as f64)
        .nums("box_dpd", &lbox.map(|x| x as f64))
        .num("rc_angstrom", units.rc_angstrom)
        .num("temperature_k", ff.temperature_k)
        .num("step_ns", units.step_ns)
        .num("steps", steps as f64)
        .num("dt", params.dt as f64)
        .num("lambda", params.lambda as f64)
        .num("wall_seconds", wall)
        .num("steps_per_second", steps as f64 / wall)
        .num("threads", rayon::current_num_threads() as f64)
        .strs("types", &ff.names)
        .str("born", match &ff.born { Some(b) if b.pairs.is_some() => "local", Some(_) => "local, no pairs", None => "off" })
        .str("born_shells", if ff.born.is_some() { a.map.get("born-shells").map_or("both", String::as_str) } else { "off" })
        .str("backend", &e.backend());
    if let Some(d) = &ff.dielectric {
        summary = summary
            .str("eps", &a.s("eps", "local"))
            .num("eps_tolerance", d.tol as f64)
            .num("eps_iterations_per_step", tm.eps_iterations as f64 / tm.eps_solves.max(1) as f64)
            .num("eps_mean_residual", tm.eps_residual / tm.eps_solves.max(1) as f64)
            .num("eps_unconverged", tm.eps_unconverged as f64);
    }
    if pair_frames > 0 {
        // Four leaflets share the total lipid count.
        let apl = 4.0 * pair_area * units.rc_angstrom.powi(2) / (pair_frames as f64 * lipids.len() as f64);
        summary = summary.num("area_per_lipid_leaflet_A2", apl).num("area_per_lipid_thesis_A2", apl * 0.5);
    }
    if planar && prof.frames > 0 {
        let ty = |names: &[&str]| -> Vec<usize> { names.iter().filter_map(|n| ff.type_index(n)).collect() };
        let tails: Vec<usize> = (0..ff.ntypes()).filter(|&t| hyd[t]).collect();
        let heads: Vec<usize> = ty(&["TriMeNH2P", "TriMeNP", "DMPN", "MeNH2P", "HAcN"]);
        let start = ty(&["TriMeNH2P", "TriMeNP"]);
        let water = ty(&["H2O"]);
        let th = analysis::thickness(&prof, &tails, &heads, &start, &water);
        let s_a = units.rc_angstrom;
        println!(
            "thickness [A]: hydrophobic (FWHM tails) {:.1}, total (head flanks) {:.1}, head-head {:.1}, water 50% {:.1}",
            th.hydrophobic_fwhm * s_a,
            th.total_heads_outer * s_a,
            th.head_head_peaks * s_a,
            th.water_half * s_a
        );
        // mean box area of the profile frames (changes under a barostat)
        let apl = 2.0 * (prof.area_sum / prof.frames.max(1) as f64) / lipids.len() as f64;
        println!(
            "area per lipid: {:.3} r_c^2 per leaflet = {:.1} A^2  (thesis convention L^2/N: {:.1} A^2)",
            apl,
            apl * s_a * s_a,
            apl * 0.5 * s_a * s_a
        );
        println!("transmembrane exchange: {} lipids in the other leaflet, {} transitions", tracker.state.iter().zip(&tracker.initial).filter(|(x, y)| x != y).count(), tracker.transitions);
        summary = summary
            .num("hydrophobic_thickness_A", th.hydrophobic_fwhm * s_a)
            .num("total_thickness_A", th.total_heads_outer * s_a)
            .num("head_head_A", th.head_head_peaks * s_a)
            .num("water_half_A", th.water_half * s_a)
            .num("area_per_lipid_leaflet_A2", apl * s_a * s_a)
            .num("area_per_lipid_thesis_A2", apl * 0.5 * s_a * s_a)
            .num("flipflop_other_leaflet", tracker.state.iter().zip(&tracker.initial).filter(|(x, y)| x != y).count() as f64)
            .num("flipflop_transitions", tracker.transitions as f64);
        let mut pc = Csv::create(&out.join("profiles.csv"), &["z_A", "water", "TriMeNH2P", "DMPN", "MeAc", "Et", "tails"]).unwrap();
        for bi in 0..prof.nbins {
            pc.row(&[
                prof.z(bi) as f64 * s_a,
                prof.density(bi, &water),
                prof.density(bi, &start),
                prof.density(bi, &ty(&["DMPN"])),
                prof.density(bi, &ty(&["MeAc"])),
                prof.density(bi, &ty(&["Et"])),
                prof.density(bi, &tails),
            ])
            .unwrap();
        }
    }
    let pos = e.positions_by_id();
    let lb = e.lbox();
    write_final(&out.join("final.bin"), steps, lb, &types0, &topo, &pos).unwrap();
    let agg = analysis::aggregates(&lipids, &topo, &pos, &types0, lb, 1.0);
    summary = summary
        .num("final_aggregates", agg.len() as f64)
        .num("final_largest_aggregate", *agg.first().unwrap_or(&0) as f64)
        .nums("box_final", &lb.map(|x| x as f64))
        .str("barostat", &baro.as_ref().map(|b| b.describe()).unwrap_or_else(|| "off".into()));
    std::fs::write(out.join("summary.json"), summary.build()).unwrap();
    write_meta(&baro);
    println!("output written to {}", out.display());
}

/// Free amino acids at pH 7.4 (zwitterions, thesis 7.3.1) and linear His_n peptides (7.3.2).
fn amino_acid(name: &str) -> MoleculeTemplate {
    let f = match name {
        "His" => "MeNH2PBB[START](Me-Imidazole)-HAcNBB[END]",
        "Phe" => "MeNH2PBB[START](Me-Ph)-HAcNBB[END]",
        "Ala" => "MeNH2PBB[START](Me)-HAcNBB[END]",
        "Leu" => "MeNH2PBB[START](Me-Pr)-HAcNBB[END]",
        "Ile" => "MeNH2PBB[START](Et-Et)-HAcNBB[END]",
        "Trp" => "MeNH2PBB[START](Me-Pyrrole-Ph)-HAcNBB[END]",
        "Pro" => "AzolidPBB[START]-HAcNBB[END]",
        _ => panic!("amino acid {name} not modelled (His, Phe, Ala, Leu, Ile, Trp, Pro)"),
    };
    parse_fsmiles(name, f).unwrap()
}

fn his_peptide(n: usize) -> MoleculeTemplate {
    assert!(n >= 2);
    let mut f = String::from("MeNH2PBB[START](Me-Imidazole)");
    for _ in 1..n {
        f.push_str("-MeAcNHBB(Me-Imidazole)");
    }
    f.push_str("-HAcNBB[END]");
    parse_fsmiles(&format!("His{n}"), &f).unwrap()
}

/// Zinc ricinoleate Zn(Ri)2 layers (thesis 7.3.1 / 7.3.2, 310 K). Zn(Ri)2 is
/// `ZnAc(2Et-CisButene-MeOH-3Et)-2Et-CisButene-MeOH-3Et` (fig. 7.18); ZnAc is in no available
/// particle set, its a_ij are estimated from the colours of thesis fig. 3.14
/// ([`ccs_dpd::particle_set::ZNAC_ESTIMATE`]).
///   --mode single : one His above a Zn(Ri)2 layer of 1600 molecules (two faces, 800 each) in
///                   the middle of a cubic, fully periodic box with 2e5 water (thesis: 32 nm,
///                   2e4 steps = 1.7 us)
///   --mode mix    : 1000 Zn(Ri)2 at the bottom of a 28 x 28 nm box with reflecting walls in z
///                   (heads up), 1e5 water: 40 % directly above the layer, 60 % in the top layer
///                   with 100 His + 100 `--partner` (Phe, Ala, Leu, Ile, Pro, Trp) at random;
///                   run with `--freeze-steps 5000` (amino acids fixed for 440 ns), 4e4 steps
///   --mode hisn   : as mix, but 100 His_n (`--his` 6, 8, 10) as straight rods lying in a layer
///                   from 5 nm above the Zn(Ri)2 layer; 5e4 steps
/// The Zn(Ri)2 layer on the bottom wall; returns the height of its upper heads. `--layer mono`
/// (thesis): one layer, heads up. `--layer bilayer`: two leaflets, heads at the wall and towards
/// the water (what the layer needs to stay closed when a bead has its real volume).
/// Zn(Ri)2 template. `--anchor-spring`: one chain carries an extra end bead; with `--anchor ZnRi2`
/// that bead is fixed, and the chain hangs on it by its ordinary bond spring.
fn znri_template(a: &Args) -> MoleculeTemplate {
    let tail = if a.flag("anchor-spring") { "4Et" } else { "3Et" };
    parse_fsmiles("ZnRi2", &format!("ZnAc[START](2Et-CisButene-MeOH-3Et[END])-2Et-CisButene-MeOH-{tail}")).unwrap()
}

/// `--wall-beads <fragment>`: a solid surface at the bottom wall made of fixed beads of that
/// fragment (two square-lattice layers at the density of the liquid, species "Wall").
fn wall_template(a: &Args) -> Option<MoleculeTemplate> {
    a.map.get("wall-beads").map(|f| parse_fsmiles("Wall", f).unwrap_or_else(|e| panic!("--wall-beads {f}: {e}")))
}

const WALL_SPACING: f32 = 0.6934;

fn wall_cells(l: f32) -> usize {
    (l / WALL_SPACING).round() as usize
}

fn wall_count(lx: f32, ly: f32) -> usize {
    2 * wall_cells(lx) * wall_cells(ly)
}

/// Places the surface beads; returns the height above which the liquid starts.
fn add_wall(b: &mut Builder, sw: usize) -> f32 {
    let [lx, ly, _] = b.lbox;
    let (nx, ny) = (wall_cells(lx), wall_cells(ly));
    for l in 0..2 {
        let off = 0.25 + 0.5 * l as f32;
        for i in 0..nx {
            for j in 0..ny {
                let p = [(i as f32 + off) * lx / nx as f32, (j as f32 + off) * ly / ny as f32, 0.2 + l as f32 * WALL_SPACING];
                b.add_molecule(sw, &[p], tag::SOLVENT);
            }
        }
    }
    0.2 + WALL_SPACING + 0.4
}

fn zn_layer(a: &Args, b: &mut Builder, sz: usize, n_zn: usize, z0: f32, rng: &mut Rng) -> f32 {
    let depth = b.molecule_depth(sz) as f32 * b.bead_spacing;
    match a.s("layer", "mono").as_str() {
        "mono" => {
            let [lx, ly, _] = b.lbox;
            let z_head = z0 + 0.3 + depth;
            for (x, y) in lattice_sites(n_zn, lx, ly, 0.0, rng) {
                let conf = b.straight_conformation(sz, [x, y, z_head], [0.0, 0.0, 1.0]);
                b.add_molecule(sz, &conf, tag::LOWER);
            }
            z_head
        }
        "bilayer" => {
            let half = 0.25 + depth;
            let zc = z0 + 0.3 + half;
            let h = b.bilayer(&[(sz, 1.0)], n_zn, zc, rng);
            assert!((h - half).abs() < 1e-4);
            zc + half
        }
        o => panic!("--layer mono | bilayer (got {o})"),
    }
}

fn zn(a: &Args) {
    let mode = a.s("mode", "mix");
    let mut rng = Rng::new(a.get("seed", 1u64));
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let znri = znri_template(a);
    let wall = wall_template(a);
    let partner = a.s("partner", "Phe");
    let n_his: usize = a.get("his", 6);
    let (n_zn, n_w, guests): (usize, usize, Vec<(MoleculeTemplate, usize)>) = match mode.as_str() {
        "single" => (a.get("zn", 1600), a.get("water", 200_000), vec![(amino_acid("His"), 1)]),
        "mix" => (a.get("zn", 1000), a.get("water", 100_000), vec![(amino_acid("His"), a.get("n-aa", 100)), (amino_acid(&partner), a.get("n-aa", 100))]),
        "hisn" => (a.get("zn", 1000), a.get("water", 100_000), vec![(his_peptide(n_his), a.get("n-pep", 100))]),
        _ => panic!("--mode single | mix | hisn"),
    };
    let ions = Ions::new(a);
    let mut all: Vec<&MoleculeTemplate> = vec![&water, &znri];
    all.extend(guests.iter().map(|g| &g.0));
    all.extend(ions.templates());
    all.extend(wall.iter());
    let ff = set_forcefield(a, &all);
    // counts -> MFsim length unit -> box
    let mut tc = vec![0usize; ff.ntypes()];
    tc[ff.type_index("H2O").unwrap()] += n_w;
    for bd in &znri.beads {
        tc[ff.type_index(bd).unwrap()] += n_zn;
    }
    for (t, c) in &guests {
        for bd in &t.beads {
            tc[ff.type_index(bd).unwrap()] += c;
        }
    }
    let n_all: usize = tc.iter().sum();
    let units = physical_units(a, mfd_params::mfsim_units(&ff, &tc, a.get("dt", 0.04f32) as f64));
    let rc = units.rc_angstrom;
    let walls = mode != "single";
    let lbox = if walls {
        let lx = (a.get("edge", 28.0f64) * 10.0 / rc) as f32;
        let n_wall = if wall.is_some() { wall_count(lx, lx) } else { 0 };
        [lx, lx, (n_all + n_wall) as f32 / (3.0 * lx * lx)]
    } else {
        Builder::cubic_box(n_all, 3.0)
    };
    let q_guests: f32 = guests.iter().map(|(t, c)| *c as f32 * net_charge(&ff, t)).sum();
    let n_ion = ions.counts(q_guests, lbox.iter().map(|&x| x as f64).product(), rc);
    let n_w = water_after_ions(n_w, n_ion);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let sz = b.add_species(znri).unwrap();
    let sw = wall.map(|t| b.add_species(t).unwrap());
    let sg: Vec<usize> = guests.iter().map(|g| b.add_species(g.0.clone()).unwrap()).collect();
    let [lx, ly, lz] = lbox;
    let desc;
    if !walls {
        // double layer in the middle, one His 3 r_c above its upper face
        let zc = lz * 0.5;
        let half = b.bilayer(&[(sz, 1.0)], n_zn, zc, &mut rng);
        let d = rng.unit_vector();
        let c = [rng.range(0.0, lx as f64) as f32, rng.range(0.0, ly as f64) as f32, zc + half + 3.0];
        let conf = b.straight_conformation(sg[0], c, [d[0] as f32, d[1] as f32, d[2] as f32]);
        b.add_molecule(sg[0], &conf, tag::PEPTIDE);
        let free = |p: [f32; 3]| (p[2] - zc).abs() > half;
        b.fill(w, n_w, tag::SOLVENT, &free, &mut rng);
        ions.fill(&mut b, n_ion, &free, &mut rng);
        desc = format!("1 His above a Zn(Ri)2 double layer ({n_zn} molecules, half slab {half:.2} r_c)");
    } else {
        let z0 = sw.map(|s| add_wall(&mut b, s)).unwrap_or(0.0);
        let z_head = zn_layer(a, &mut b, sz, n_zn, z0, &mut rng);
        let above = z_head + 0.3;
        if mode == "mix" {
            // 40 % of the water directly above the layer, amino acids at random in the top layer
            let z1 = above + 0.4 * (lz - above);
            for (k, (_, c)) in guests.iter().enumerate() {
                for _ in 0..*c {
                    let d = rng.unit_vector();
                    let p = [rng.range(0.0, lx as f64) as f32, rng.range(0.0, ly as f64) as f32, rng.range((z1 + 1.0) as f64, (lz - 1.0) as f64) as f32];
                    let conf = b.straight_conformation(sg[k], p, [d[0] as f32, d[1] as f32, d[2] as f32]);
                    let conf: Vec<[f32; 3]> = conf.into_iter().map(|q| [q[0], q[1], q[2].clamp(z1 + 0.2, lz - 0.2)]).collect();
                    b.add_molecule(sg[k], &conf, tag::PEPTIDE);
                }
            }
            let n_lo = (n_w as f64 * 0.4).round() as usize;
            b.fill(w, n_lo, tag::SOLVENT, |p| p[2] > above && p[2] < z1, &mut rng);
            b.fill(w, n_w - n_lo, tag::SOLVENT, |p| p[2] >= z1, &mut rng);
            ions.fill(&mut b, n_ion, |p| p[2] > above, &mut rng);
            desc = format!("100 His + 100 {partner} above a Zn(Ri)2 monolayer ({n_zn}) at the bottom wall, amino acids above z = {z1:.1} r_c");
        } else {
            // straight rods lying flat (random azimuth), centres 5..12 nm above the layer
            let z_a = z_head + (50.0 / rc) as f32;
            let z_b = (z_head + (120.0 / rc) as f32).min(lz - 2.0);
            let (t, c) = &guests[0];
            let half_len = b.molecule_depth(sg[0]) as f32 * b.bead_spacing * 0.5;
            for _ in 0..*c {
                let phi = rng.range(0.0, std::f64::consts::TAU) as f32;
                let dir = [phi.cos(), phi.sin(), 0.0];
                let m = [rng.range(0.0, lx as f64) as f32, rng.range(0.0, ly as f64) as f32, rng.range(z_a as f64, z_b as f64) as f32];
                let head = [m[0] + dir[0] * half_len, m[1] + dir[1] * half_len, m[2]];
                let conf = b.straight_conformation(sg[0], head, dir);
                b.add_molecule(sg[0], &conf, tag::PEPTIDE);
            }
            b.fill(w, n_w, tag::SOLVENT, |p| p[2] > above, &mut rng);
            ions.fill(&mut b, n_ion, |p| p[2] > above, &mut rng);
            desc = format!("{c} {} ({} beads) as rods {:.1}-{:.1} r_c above a Zn(Ri)2 monolayer ({n_zn}) at the bottom wall", t.name, t.n_beads(), z_a - z_head, z_b - z_head);
        }
    }
    println!("Zn(Ri)2: {desc}; box {:.2} x {:.2} x {:.2} r_c = {:.1} x {:.1} x {:.1} nm, r_c = {rc:.3} A, walls in z: {walls}",
        lx, ly, lz, lx as f64 * rc / 10.0, ly as f64 * rc / 10.0, lz as f64 * rc / 10.0);
    let key = match mode.as_str() {
        "single" => "single".to_string(),
        "mix" => format!("mix_{}", partner.to_lowercase()),
        _ => format!("his{n_his}"),
    };
    let out = PathBuf::from(a.s("out", &format!("runs/zn_{key}")));
    let spec = b.finish();
    assert_eq!(walls, a.flag("wall-z"), "--mode {mode} needs {}--wall-z", if walls { "" } else { "no " });
    run(a, spec, ff, out, &format!("Zn(Ri)2 (thesis 7.3): {desc}"));
}

/// Protein model written by `tools/pdb2mfd.py`: fSMILES, alpha-C coordinates (Angstrom) and the
/// stabilisation group of every residue (-1 = no backbone potentials, e.g. a His tag).
struct ProteinModel {
    pep: PeptideModel,
    group: Vec<i32>,
}

fn read_protein(path: &str) -> ProteinModel {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (mut name, mut spices, mut seq) = (String::new(), String::new(), String::new());
    let (mut ca, mut group) = (Vec::new(), Vec::new());
    for ln in text.lines() {
        let t: Vec<&str> = ln.split_whitespace().collect();
        match t.first() {
            Some(&"name") => name = t[1].to_string(),
            Some(&"spices") => spices = t[1].to_string(),
            Some(&"res") => {
                seq.push_str(t[4]);
                group.push(t[5].parse().unwrap());
                ca.push([t[7].parse().unwrap(), t[8].parse().unwrap(), t[9].parse().unwrap()]);
            }
            _ => {}
        }
    }
    let pep = PeptideModel::new(&name, &seq, &spices, ca).unwrap_or_else(|e| panic!("{path}: {e}"));
    ProteinModel { pep, group }
}

/// Sequence-distance windows "1-10,93-143" (inclusive); "all" = every pair.
fn parse_ranges(s: &str) -> Vec<(usize, usize)> {
    if s == "all" || s.is_empty() {
        return Vec::new();
    }
    s.split(',')
        .map(|w| {
            let (lo, hi) = w.split_once('-').unwrap_or_else(|| panic!("--bb-range window {w}: expected lo-hi"));
            let (lo, hi): (usize, usize) = (lo.trim().parse().unwrap(), hi.trim().parse().unwrap());
            (lo.min(hi), lo.max(hi))
        })
        .collect()
}

/// Grid lookup for the solvent fill: is a point farther than `r` from every bead of a set?
/// Periodic in x and y, and in z unless there are walls.
struct Excluder {
    r2: f32,
    cell: [f32; 3],
    dims: [i32; 3],
    lbox: [f32; 3],
    pz: bool,
    grid: HashMap<(i32, i32, i32), Vec<[f32; 3]>>,
}

impl Excluder {
    fn new(pts: &[[f32; 3]], r: f32, lbox: [f32; 3], pz: bool) -> Self {
        let dims = [0, 1, 2].map(|k| ((lbox[k] / r).floor() as i32).max(1));
        let cell = [0, 1, 2].map(|k| lbox[k] / dims[k] as f32);
        let mut e = Excluder { r2: r * r, cell, dims, lbox, pz, grid: HashMap::new() };
        for &p in pts {
            let c = e.cell_of(p);
            e.grid.entry(c).or_default().push(p);
        }
        e
    }
    fn cell_of(&self, p: [f32; 3]) -> (i32, i32, i32) {
        let c = [0, 1, 2].map(|k| ((p[k] / self.cell[k]).floor() as i32).rem_euclid(self.dims[k]));
        (c[0], c[1], c[2])
    }
    fn free(&self, p: [f32; 3]) -> bool {
        let (cx, cy, cz) = self.cell_of(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let z = cz + dz;
                    if !self.pz && (z < 0 || z >= self.dims[2]) {
                        continue;
                    }
                    let key = ((cx + dx).rem_euclid(self.dims[0]), (cy + dy).rem_euclid(self.dims[1]), z.rem_euclid(self.dims[2]));
                    if let Some(v) = self.grid.get(&key) {
                        for q in v {
                            let mut d2 = 0.0;
                            for k in 0..3 {
                                let mut d = p[k] - q[k];
                                if k < 2 || self.pz {
                                    d -= self.lbox[k] * (d / self.lbox[k]).round();
                                }
                                d2 += d * d;
                            }
                            if d2 < self.r2 {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

/// Proteins from PDB structures (thesis 7.1, 7.2, 7.3.3), models from `tools/pdb2mfd.py`
/// (`--model`). Backbone stabilisation potentials (eq. 7.1): harmonic springs
/// F = -k_BB (r - r0) between the alpha-C fragments of one stabilisation group (r0 = distance in
/// the structure), optionally only for the sequence distances of `--bb-range` (thesis table 7.2,
/// e.g. "1-10,93-143"); `--kbb 0` = no potentials.
///   --mode water : the protein in the centre of a cubic periodic box with `--water` water, in the
///                  orientation of the structure (7.1 calmodulin: 5e4 water; 7.2 haemoglobin: 1e5)
///   --mode zn    : `--n` x `--model` (and `--n2` x `--model2`) with their centres `--height` nm
///                  (4) above a Zn(Ri)2 monolayer (`--zn` 1000) at the bottom wall of a 28 x 28 nm
///                  box with 1e5 water, random orientations; one molecule sits in the middle of
///                  the box, several at random lateral positions (7.3.3 insulin). Needs --wall-z.
///                  `--anchor ZnRi2` fixes the last bead (chain end) of every Zn(Ri)2 for the whole
///                  run; the anchored layer settles to about 1.1 nm, so start lower (`--height 2.9`).
fn protein(a: &Args) {
    let mode = a.s("mode", "water");
    let zn_mode = match mode.as_str() {
        "water" => false,
        "zn" => true,
        _ => panic!("--mode water | zn"),
    };
    let k_bb: f32 = a.get("kbb", 2.0);
    let ranges = parse_ranges(&a.s("bb-range", "all"));
    let mut rng = Rng::new(a.get("seed", 1u64));
    let water = parse_fsmiles("H2O", "H2O").unwrap();
    let znri = znri_template(a);
    let wall = if zn_mode { wall_template(a) } else { None };
    let mut models: Vec<(ProteinModel, usize)> = vec![(read_protein(&a.s("model", "models/cam.txt")), a.get("n", 1))];
    if let Some(m2) = a.map.get("model2") {
        models.push((read_protein(m2), a.get("n2", 1)));
    }
    let (n_zn, n_w): (usize, usize) = if zn_mode { (a.get("zn", 1000), a.get("water", 100_000)) } else { (0, a.get("water", 50_000)) };
    // --ions <mM>: counter-ions for the net charge of the proteins plus this much monovalent salt
    // (0 = counter-ions only); hydrated ions NaW / ClW take the place of water beads
    let ions = Ions::new(a);
    let mut all: Vec<&MoleculeTemplate> = vec![&water];
    if zn_mode {
        all.push(&znri);
    }
    all.extend(models.iter().map(|m| &m.0.pep.template));
    all.extend(ions.templates());
    all.extend(wall.iter());
    let ff = set_forcefield(a, &all);
    let mut tc = vec![0usize; ff.ntypes()];
    tc[ff.type_index("H2O").unwrap()] += n_w;
    if zn_mode {
        for bd in &znri.beads {
            tc[ff.type_index(bd).unwrap()] += n_zn;
        }
    }
    for (m, c) in &models {
        for bd in &m.pep.template.beads {
            tc[ff.type_index(bd).unwrap()] += c;
        }
    }
    let n_all: usize = tc.iter().sum();
    let units = physical_units(a, mfd_params::mfsim_units(&ff, &tc, a.get("dt", 0.04f32) as f64));
    let rc = units.rc_angstrom;
    let lbox = if zn_mode {
        let lx = (a.get("edge", 28.0f64) * 10.0 / rc) as f32;
        let n_wall = if wall.is_some() { wall_count(lx, lx) } else { 0 };
        [lx, lx, (n_all + n_wall) as f32 / (3.0 * lx * lx)]
    } else {
        Builder::cubic_box(n_all, 3.0)
    };
    let [lx, ly, lz] = lbox;
    // ion numbers: salt from the box volume, counter-ions from the net charge
    let q: f32 = models.iter().map(|(m, c)| *c as f32 * net_charge(&ff, &m.pep.template)).sum();
    let n_ion = ions.counts(q, lbox.iter().map(|&x| x as f64).product(), rc);
    let n_w = water_after_ions(n_w, n_ion);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let sz = if zn_mode { Some(b.add_species(znri).unwrap()) } else { None };
    let sw = wall.map(|t| b.add_species(t).unwrap());
    // --bb-inter <A>: contact springs between alpha-C of different stabilisation groups that are
    // closer than this in the structure (interfaces between the subunits); 0 = none (thesis)
    let bb_inter: f64 = a.get("bb-inter", 0.0);
    let k_inter: f32 = a.get("k-inter", k_bb);
    let sp: Vec<usize> = models.iter().map(|m| b.add_species(m.0.pep.template.clone()).unwrap()).collect();
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut protein_beads: Vec<[f32; 3]> = Vec::new();
    let mut n_pots = Vec::new();
    let place = |b: &mut Builder, k: usize, c: [f32; 3], rot: &[[f64; 3]; 3], rng: &mut Rng, out: &mut Vec<[f32; 3]>| {
        let m = &models[k].0;
        let conf = m.pep.conformation(rc, c, rot, 0.3, 0.05, rng);
        out.extend_from_slice(&conf);
        let first = b.add_molecule(sp[k], &conf, tag::PEPTIDE);
        if k_bb > 0.0 {
            let mut pots = m.pep.backbone_potentials_grouped(rc, k_bb, &m.group, &ranges);
            if bb_inter > 0.0 {
                let c = m.pep.contact_potentials(rc, k_inter, &m.group, bb_inter);
                println!("contact springs between the chains (alpha-C closer than {bb_inter} A): {}", c.len());
                pots.extend(c);
            }
            b.add_bonds_param(first, &pots);
            pots.len()
        } else {
            0
        }
    };
    let desc;
    let r_ex: f32 = a.get("rex", 0.7);
    if !zn_mode {
        let c = [lx * 0.5, ly * 0.5, lz * 0.5];
        let rot = if a.flag("rotate") { random_rotation(&mut rng) } else { identity };
        n_pots.push(place(&mut b, 0, c, &rot, &mut rng, &mut protein_beads));
        let ex = Excluder::new(&protein_beads, r_ex, lbox, true);
        b.fill(w, n_w, tag::SOLVENT, |p| ex.free(p), &mut rng);
        ions.fill(&mut b, n_ion, |p| ex.free(p), &mut rng);
        desc = format!("{} ({} residues, {} beads) in {n_w} water", models[0].0.pep.template.name, models[0].0.pep.n_residues(), models[0].0.pep.template.n_beads());
    } else {
        let sz = sz.unwrap();
        let z0 = sw.map(|s| add_wall(&mut b, s)).unwrap_or(0.0);
        let z_head = zn_layer(a, &mut b, sz, n_zn, z0, &mut rng);
        let above = z_head + 0.3;
        let zc = above + (a.get("height", 4.0f64) * 10.0 / rc) as f32;
        let mut order: Vec<usize> = models.iter().enumerate().flat_map(|(k, (_, c))| std::iter::repeat_n(k, *c)).collect();
        rng.shuffle(&mut order);
        let r_max = models.iter().map(|m| m.0.pep.ca_radius() / rc).fold(0.0, f64::max) as f32 + 1.0;
        let d_min: f32 = a.get("pdmin", 2.0 * r_max + 0.5);
        let mut centres: Vec<[f32; 3]> = Vec::new();
        let mut tries = 0usize;
        while centres.len() < order.len() {
            tries += 1;
            assert!(tries < 1_000_000, "cannot place {} proteins {d_min} r_c apart", order.len());
            let c = if order.len() == 1 { [lx * 0.5, ly * 0.5, zc] } else { [rng.range(0.0, lx as f64) as f32, rng.range(0.0, ly as f64) as f32, zc] };
            let close = centres.iter().any(|q| {
                let dx = c[0] - q[0] - lx * ((c[0] - q[0]) / lx).round();
                let dy = c[1] - q[1] - ly * ((c[1] - q[1]) / ly).round();
                dx * dx + dy * dy < d_min * d_min
            });
            if close {
                continue;
            }
            centres.push(c);
        }
        for (&k, &c) in order.iter().zip(&centres) {
            let rot = random_rotation(&mut rng);
            n_pots.push(place(&mut b, k, c, &rot, &mut rng, &mut protein_beads));
        }
        let zmin = protein_beads.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        assert!(zmin > above, "protein bead below the layer top ({zmin} < {above})");
        let ex = Excluder::new(&protein_beads, r_ex, lbox, false);
        b.fill(w, n_w, tag::SOLVENT, |p| p[2] > above && ex.free(p), &mut rng);
        ions.fill(&mut b, n_ion, |p| p[2] > above && ex.free(p), &mut rng);
        let names: Vec<String> = models.iter().map(|(m, c)| format!("{c} {}", m.pep.template.name)).collect();
        desc = format!(
            "{} with centres {:.1} r_c above a Zn(Ri)2 monolayer ({n_zn}) at the bottom wall (lowest protein bead {:.1} r_c above), {n_w} water",
            names.join(" + "),
            zc - above,
            zmin - above
        );
    }
    println!(
        "protein: {desc}; k_BB = {k_bb}, bb-range {}, potentials per molecule {:?}; box {:.2} x {:.2} x {:.2} r_c = {:.1} x {:.1} x {:.1} nm, r_c = {rc:.3} A",
        a.s("bb-range", "all"),
        n_pots,
        lx,
        ly,
        lz,
        lx as f64 * rc / 10.0,
        ly as f64 * rc / 10.0,
        lz as f64 * rc / 10.0
    );
    let out = PathBuf::from(a.s("out", &format!("runs/prot_{}", models[0].0.pep.template.name.to_lowercase())));
    let spec = b.finish();
    assert_eq!(zn_mode, a.flag("wall-z"), "--mode {mode} needs {}--wall-z", if zn_mode { "" } else { "no " });
    run(a, spec, ff, out, &format!("Protein (thesis 7): {desc}, k_BB = {k_bb}, bb-range {}", a.s("bb-range", "all")));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Args {
        Args::parse(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
    }

    #[test]
    fn branch_separates_topology_and_dynamics_seeds() {
        let a = args("membrane --seed 4 --branch-traj saved.bin --branch-step 6000 --branch-seed 1234");
        assert_eq!(a.get("seed", 1u64), 4);
        let b = a.branch.unwrap();
        assert_eq!((b.traj.as_str(), b.step, b.seed), ("saved.bin", 6000, 1234));
    }

    #[test]
    #[should_panic(expected = "together")]
    fn branch_requires_all_options() {
        args("membrane --branch-traj saved.bin --branch-step 6000");
    }

    #[test]
    #[should_panic(expected = "cannot be minimised")]
    fn branch_forbids_reminimisation() {
        args("membrane --branch-traj saved.bin --branch-step 0 --branch-seed 9 --minimize 100");
    }

    #[test]
    #[should_panic(expected = "require membrane")]
    fn branch_rejects_other_commands() {
        args("osmotic --branch-traj saved.bin --branch-step 6000 --branch-seed 9");
    }

    #[test]
    fn osmotic_records_every_water_bead_by_default() {
        assert_eq!(args("osmotic").water_stride(), 1);
        assert_eq!(args("membrane").water_stride(), 25);
        assert_eq!(args("osmotic --water-stride 3").water_stride(), 3);
    }

    #[test]
    #[should_panic(expected = "--marked must leave")]
    fn osmotic_rejects_reservoirs_that_round_to_pure_marker() {
        osmotic(&args("osmotic --water 100 --marked 0.999"));
    }

    #[test]
    #[should_panic(expected = "--water: invalid value")]
    fn invalid_counts_do_not_fall_back_to_large_defaults() {
        args("membrane --water -1").get("water", 200_000usize);
    }

    #[test]
    fn hydrated_ions_balance_solutes_and_salt() {
        let sodium = Ions::new(&args("membrane --ions 0"));
        let calcium = Ions::new(&args("membrane --ions 100 --cation CaW"));
        assert_eq!(sodium.counterions(-3.0), (3, 0));
        assert_eq!(calcium.counterions(-3.0), (2, 1));
        assert_eq!(calcium.counterions(3.0), (0, 3));
        // 10^6 A^3 at 100 mM gives 60 formula units of CaCl2.
        let counts = calcium.counts(-3.0, 1000.0, 10.0);
        assert_eq!(counts, (62, 121));
        assert_eq!(water_after_ions(1000, counts), 817);
    }

    #[test]
    #[should_panic(expected = "too little water")]
    fn reject_excess_ions_before_filling() {
        water_after_ions(10, (4, 7));
    }

    #[test]
    fn fusion_uses_the_shuffled_leaflet_charge() {
        let a = args("fusion --ions 0 --cation CaW");
        let ions = Ions::new(&a);
        let (ff, lipids) = membrane_species(&a, "DMPC=1,DMPG=1", &ions.templates());
        let mut b = Builder::new(ff, [30.0; 3]);
        let (mix, _) = add_lipids(&mut b, lipids, 12);
        let mut rng = Rng::new(1);
        b.bilayer(&mix, 5, 23.0, &mut rng);
        b.vesicle(&mix, [15.0, 15.0, 9.0], 8.0, 4, 3.0, 3, &mut rng);
        // 5 and 7 lipids rounded independently yield 2 + 3 charged DMPG, not 6.
        let inside = b.charge_of_tag(tag::VESICLE_INNER);
        let outside = b.charge_of_tag(tag::LOWER) + b.charge_of_tag(tag::UPPER) + b.charge_of_tag(tag::VESICLE_OUTER);
        assert_eq!(inside + outside, -5.0);
        for q in [inside, outside] {
            let (cat, an) = ions.counterions(q);
            assert_eq!(q + 2.0 * cat as f32 - an as f32, 0.0);
        }
    }

    #[test]
    fn chain_parameters_use_particle_set_aliases() {
        let ff = mfd_params::membrane_forcefield();
        assert_eq!(fragment_index(&ff, "TriMeNP"), ff.type_index("TriMeNH2P"));
    }
}
