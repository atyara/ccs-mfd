//! `mfd` – command line driver for the membrane studies of thesis chapter 6.
//!
//! ```text
//! mfd membrane --lipids 1600 --water 200000 --steps 20000 --out runs/dmpc_1600
//! mfd membrane --lipids 1600 --steps 50000 --minimize 300 --out runs/flipflop   (6.1.2)
//! mfd membrane --lipids 800  --steps 20000 --out runs/micelle_800              (6.1.3)
//! mfd vesicle  --lipids 1800 --water 300000 --start random --steps 200000      (6.1.4)
//! mfd fusion   --steps 40000                                                    (6.1.5)
//! mfd micelle  --membrane 1600 --micelle 200 --steps 40000   (micelle meets membrane)
//! mfd info
//! mfd ewaldcheck [--slab] [--net 25]     (mesh Ewald sum against the exact sum)
//! ```
//!
//! Options of the revised method (all runs; without them the thesis method is used):
//!
//! ```text
//! --bead-volume V   real volume per bead in A^3 -> r_c = (3 V)^(1/3)  (DMPC: 68.8, proteins: ~55)
//! --bonds geom      bond lengths from the molecular geometry (1.27 A per heavy atom on the path)
//! --elec ewald      Gaussian charge clouds, Ewald sum, Bjerrum length of water
//!                   (--charge-sigma 0.5 r_c, --charge-aij parent|thesis)
//! --ions c          counter-ions and c mmol/l salt as hydrated ions (protein runs)
//! --set file        particle set instead of AA_V01, e.g. data/AA_C01_v68.8.txt (a_ij from
//!                   COSMO-SAC, tools/cosmo_aij.py; made for one --bead-volume)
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
use ccs_dpd::io::{Csv, Json, TrajectoryWriter, write_final};
use ccs_dpd::mfd_params::{self, Units};
use ccs_dpd::rng::Rng;
use ccs_dpd::particle_set::{self, ParticleSet, canonical};
use ccs_dpd::peptide::{PeptideModel, random_rotation};
use ccs_dpd::topology::{MoleculeTemplate, membrane_composition, parse_fsmiles, thesis_lipid};

struct Args {
    map: HashMap<String, String>,
}

impl Args {
    fn parse(v: &[String]) -> Self {
        let mut map = HashMap::new();
        let mut i = 0;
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
        Args { map }
    }
    fn get<T: std::str::FromStr>(&self, k: &str, d: T) -> T {
        self.map.get(k).and_then(|s| s.parse().ok()).unwrap_or(d)
    }
    fn s(&self, k: &str, d: &str) -> String {
        self.map.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    fn flag(&self, k: &str) -> bool {
        self.map.get(k).map(|v| v != "false" && v != "no").unwrap_or(false)
    }
}


fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let cmd = argv.get(1).cloned().unwrap_or_else(|| "help".into());
    let a = Args::parse(&argv[2.min(argv.len())..]);
    if let Some(t) = a.map.get("threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().unwrap()).build_global().unwrap();
    }
    if let Some(p) = a.map.get("set") {
        select_particle_set(&a, p);
    }
    match cmd.as_str() {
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
        "vesicle" => vesicle(&a),
        "fusion" => fusion(&a),
        "micelle" => micelle(&a),
        "kalata" => kalata(&a),
        "ions" => ions(&a),
        "surfactant" => surfactant(&a),
        "zn" => zn(&a),
        "protein" => protein(&a),
        "virialcheck" => virial_check(&a),
        "ewaldcheck" => ewald_check(&a),
        _ => {
            println!("usage: mfd <membrane|vesicle|fusion|micelle|kalata|ions|surfactant|zn|protein|info> [--options]");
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
fn physical_units(a: &Args, u: Units) -> Units {
    let rc = match (a.map.get("bead-volume"), a.map.get("rc")) {
        (Some(v), _) => (mfd_params::DENSITY * v.parse::<f64>().unwrap()).cbrt(),
        (None, Some(r)) => r.parse().unwrap(),
        (None, None) => return u,
    };
    let f = rc / u.rc_angstrom;
    Units { rc_angstrom: rc, tau_ns: u.tau_ns * f, step_ns: u.step_ns * f }
}

/// `--ions <mM>`: counter-ions for the net charge of the solutes plus this much monovalent salt
/// (0 = counter-ions only) as hydrated ions NaW / ClW, which take the place of water beads.
struct Ions {
    mm: Option<f64>,
    na: MoleculeTemplate,
    cl: MoleculeTemplate,
}

impl Ions {
    fn new(a: &Args) -> Self {
        Ions { mm: a.map.get("ions").map(|v| v.parse().unwrap()), na: parse_fsmiles("NaW", "NaW").unwrap(), cl: parse_fsmiles("ClW", "ClW").unwrap() }
    }

    /// The ion species for the force field (none without `--ions`).
    fn templates(&self) -> Vec<&MoleculeTemplate> {
        if self.mm.is_some() { vec![&self.na, &self.cl] } else { Vec::new() }
    }

    /// (cations, anions) for solutes of net charge `q` in a box of `vol` r_c^3 at the length
    /// unit `rc` (A): salt from the volume, counter-ions from the charge.
    fn counts(&self, q: f32, vol: f64, rc: f64) -> (usize, usize) {
        let Some(mm) = self.mm else { return (0, 0) };
        let salt = (mm * 1e-3 * 6.022e-4 * vol * rc * rc * rc).round() as usize;
        let q = q.round() as i64;
        println!("ions: net charge of the solutes {q:+}, {salt} salt pairs ({mm} mM)");
        (salt + (-q).max(0) as usize, salt + q.max(0) as usize)
    }

    /// Adds the ion species to the builder and fills the ions into `region`.
    fn fill(&self, b: &mut Builder, n: (usize, usize), region: impl Fn([f32; 3]) -> bool, rng: &mut Rng) {
        if self.mm.is_none() {
            return;
        }
        let s_na = b.add_species(self.na.clone()).unwrap();
        let s_cl = b.add_species(self.cl.clone()).unwrap();
        b.fill(s_na, n.0, tag::ION, &region, rng);
        b.fill(s_cl, n.1, tag::ION, &region, rng);
    }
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

/// Planar bilayer in an xy-layer in the middle of the box (chapters 6.1.1-6.1.3).
fn membrane(a: &Args) {
    let lipid = a.s("mix", &a.s("lipid", "DMPC"));
    let n_lip: usize = a.get("lipids", 1600);
    let n_w: usize = a.get("water", 200_000);
    let ions = Ions::new(a);
    let (ff, lipids) = membrane_species(a, &lipid, &ions.templates());
    let mut rng = Rng::new(a.get("seed", 1u64));
    let lbox = Builder::cubic_box(n_w + lipid_beads(&lipids, n_lip), 3.0);
    let n_ion = lipid_ion_counts(a, &ions, &ff, &lipids, n_lip, &[], n_w, lbox);
    let n_w = n_w - n_ion.0 - n_ion.1;
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    let zc = lbox[2] * 0.5;
    let half = b.bilayer(&mix, n_lip, zc, &mut rng);
    let free = |p: [f32; 3]| (p[2] - zc).abs() > half;
    b.fill(w, n_w, tag::SOLVENT, &free, &mut rng);
    ions.fill(&mut b, n_ion, &free, &mut rng);
    let out = PathBuf::from(a.s("out", &format!("runs/{}_{}", lipid.to_lowercase(), n_lip)));
    let spec = b.finish();
    run(a, spec, ff, out, &format!("{lipid} bilayer, {n_lip} lipids, {n_w} water"));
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
    let n_w = n_w - n_ion.0 - n_ion.1;
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let (mix, _) = add_lipids(&mut b, lipids, n_lip);
    let start = a.s("start", "random");
    if start == "brick" {
        let c = [lbox[0] * 0.5, lbox[1] * 0.5, lbox[2] * 0.5];
        b.brick(&mix, n_lip, c, &mut rng);
        let side = ((n_lip as f32 / 2.0) * 1.25).sqrt() * 0.5 + 0.5;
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
    let ff = force_field(a);
    let mut rng = Rng::new(a.get("seed", 1u64));
    let n_lip = n_mem + n_out + n_in;
    let lbox = Builder::cubic_box(n_w + n_cargo + n_lip * 16, 3.0);
    let l = lbox[0];
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("H2O", "H2O").unwrap()).unwrap();
    let sp = lipid_species(&mut b, "DMPC");
    // membrane in the upper third
    let zm = l * 2.0 / 3.0;
    let half = b.bilayer(&[(sp, 1.0)], n_mem, zm, &mut rng);
    let dmpc = b.ff.clone();
    let units = physical_units(a, units_for(&dmpc, n_w + n_cargo, &b_template(&b, sp), n_lip, 0.04));
    let r_out = 0.5 * diameter / units.rc_angstrom as f32;
    let r_cargo = (n_cargo as f32 / (4.0 / 3.0 * std::f32::consts::PI * 3.0)).cbrt();
    let r_in = r_cargo + 0.4;
    let depth = b.molecule_depth(sp) as f32;
    let spacing0 = b.bead_spacing;
    b.bead_spacing = ((r_out - r_in - 0.5) * 0.5 / depth).clamp(0.1, spacing0);
    let c = [l * 0.5, l * 0.5, zm - half - gap - r_out];
    b.vesicle(&[(sp, 1.0)], c, r_out, n_out, r_in, n_in, &mut rng);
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
    b.fill(w, n_cargo, tag::CARGO, |p| d2(p) < r_cargo * r_cargo, &mut rng);
    b.fill(w, n_w, tag::SOLVENT, |p| (p[2] - zm).abs() > half && d2(p) > (r_out + 0.3).powi(2), &mut rng);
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
    run(a, spec, ff, out, &format!("DMPC vesicle fusion: membrane {n_mem}, vesicle {n_out}/{n_in}, cargo {n_cargo}, water {n_w}"));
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
    let n_w = n_w - n_ion.0 - n_ion.1;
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
                if other == "Me" { me_air } else { air_rep }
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

fn b_template(b: &Builder, sp: usize) -> ccs_dpd::topology::MoleculeTemplate {
    b.species_template(sp).clone()
}

fn run(a: &Args, spec: ccs_dpd::system::SystemSpec, mut ff: ForceField, out: PathBuf, title: &str) {
    std::fs::create_dir_all(&out).unwrap();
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
    if let Some(h) = a.map.get("h-max") {
        if let Some(ew) = ff.elec.as_mut().and_then(|e| e.ewald.as_mut()) {
            ew.h_max = h.parse().unwrap();
        }
    }
    // --a-shift x: all a_ij + x (same Flory-Huggins differences, stiffer liquid)
    if let Some(x) = a.map.get("a-shift") {
        let x: f32 = x.parse().unwrap();
        ff.a.iter_mut().for_each(|v| *v += x);
        let w = ff.type_index("H2O").unwrap_or(0);
        println!("a_ij shifted by {x}: a(H2O, H2O) = {:.2}, 1/kappa = {:.1}", ff.a(w, w), 1.0 + 0.202 * 3.0 * ff.a(w, w) / ff.kt);
    }
    // sensitivity options: fixed bond length / spring constant, molar-mass weighted beads
    if let Some(r0) = a.map.get("bond-r0") {
        let r0: f32 = r0.parse().unwrap();
        ff.bond_r0.iter_mut().for_each(|v| *v = r0);
    }
    if let Some(k) = a.map.get("bond-k") {
        ff.bond.k = k.parse().unwrap();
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
    let water_stride: usize = a.get("water-stride", 25);
    let params = Params { dt, lambda: a.get("lambda", 0.65), seed: a.get("seed", 1u64), simd: a.s("kernel", "simd") != "scalar", wall_z: a.flag("wall-z") };
    let n = spec.n();
    let lbox = spec.lbox;
    let types0 = spec.ptype.clone();
    let n_charged = types0.iter().filter(|&&t| ff.charge[t as usize] != 0.0).count();
    let backend = a.s("backend", if cfg!(feature = "cudarc") { "gpu" } else { "cpu" });
    let mut e: Box<dyn Simulator> = make_engine(&backend, spec, ff.clone(), params, a.s("profile", "no") == "yes");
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
        assert!(b.couple_every % b.sample_every == 0, "--baro-every must be a multiple of --baro-sample");
    }
    println!("== {title}");
    println!(
        "N = {n} beads, box = {:.3}^3 r_c ({:.1} nm), {} molecules, {} bonds, {} charged, backend = {}",
        lbox[0],
        lbox[0] as f64 * units.rc_angstrom / 10.0,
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
    let nmin: usize = a.get("minimize", 100);
    if nmin > 0 {
        e.minimize(nmin, 0.05);
        println!("minimised {nmin} steps");
    }
    let hyd: Vec<bool> = ff.names.iter().map(|s| mfd_params::is_hydrophobic(s)).collect();
    let lipids = LipidSet::from_topology(&topo, hyd.clone());
    // trajectory: all lipid beads + every k-th solvent bead
    let sel: Vec<u32> = (0..n as u32)
        .filter(|&i| {
            let m = topo.mol_of[i as usize] as usize;
            let sp = &topo.species[topo.mol_species[m] as usize];
            sp.n_beads() > 1 || topo.mol_tag[m] == tag::CARGO || (i as usize) % water_stride == 0
        })
        .collect();
    let mut traj = TrajectoryWriter::create(&out.join("traj.bin"), lbox, sel, &types0, &topo).unwrap();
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
    let planar = a.s("planar", if lipids.len() > 0 && title.contains("bilayer") { "yes" } else { "no" }) == "yes";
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
    let anchor = a.s("anchor", "");
    let anchored: Vec<u32> = if anchor.is_empty() {
        Vec::new()
    } else {
        let v: Vec<u32> = (0..topo.mol_species.len()).filter(|&m| topo.species[topo.mol_species[m] as usize].name == anchor).map(|m| topo.mol_first[m + 1] - 1).collect();
        assert!(!v.is_empty(), "--anchor {anchor}: no molecule of that species");
        println!("anchored: the last bead of {} {anchor} molecules is fixed for the whole run", v.len());
        e.set_frozen(&v);
        v
    };
    // optional fixed phase: beads of one molecule tag do not move for the first steps
    let freeze_steps: u64 = a.get("freeze-steps", 0);
    if freeze_steps > 0 {
        let ft: u32 = a.get("freeze-tag", tag::PEPTIDE);
        let mut ids: Vec<u32> = (0..n as u32).filter(|&i| topo.mol_tag[topo.mol_of[i as usize] as usize] == ft).collect();
        println!("fixed phase: {} beads (tag {ft}) frozen for {freeze_steps} steps", ids.len());
        ids.extend_from_slice(&anchored);
        e.set_frozen(&ids);
    }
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
            if !lipids.is_empty() {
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
    // profiles + thickness
    let mut summary = Json::default()
        .str("title", title)
        .num("n_beads", n as f64)
        .num("n_lipids", lipids.len() as f64)
        .nums("box_dpd", &lbox.map(|x| x as f64))
        .num("rc_angstrom", units.rc_angstrom)
        .num("step_ns", units.step_ns)
        .num("steps", steps as f64)
        .num("dt", params.dt as f64)
        .num("lambda", params.lambda as f64)
        .num("wall_seconds", wall)
        .num("steps_per_second", steps as f64 / wall)
        .num("threads", rayon::current_num_threads() as f64)
        .strs("types", &ff.names)
        .str("backend", &e.backend());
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
    // metadata for the visualisation
    let meta = Json::default()
        .str("title", title)
        .nums("box", &lbox.map(|x| x as f64))
        .strs("types", &ff.names)
        .num("rc_angstrom", units.rc_angstrom)
        .num("step_ns", units.step_ns)
        .num("frame_every", frame_every as f64)
        .num("water_stride", water_stride as f64)
        .str("barostat", &baro.as_ref().map(|b| b.describe()).unwrap_or_else(|| "off".into()))
        .build();
    std::fs::write(out.join("meta.json"), meta).unwrap();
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
fn zn_layer(a: &Args, b: &mut Builder, sz: usize, n_zn: usize, rng: &mut Rng) -> f32 {
    let depth = b.molecule_depth(sz) as f32 * b.bead_spacing;
    match a.s("layer", "mono").as_str() {
        "mono" => {
            let [lx, ly, _] = b.lbox;
            let z_head = 0.3 + depth;
            for (x, y) in lattice_sites(n_zn, lx, ly, 0.0, rng) {
                let conf = b.straight_conformation(sz, [x, y, z_head], [0.0, 0.0, 1.0]);
                b.add_molecule(sz, &conf, tag::LOWER);
            }
            z_head
        }
        "bilayer" => {
            let half = 0.25 + depth;
            let zc = 0.3 + half;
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
    let znri = parse_fsmiles("ZnRi2", "ZnAc[START](2Et-CisButene-MeOH-3Et[END])-2Et-CisButene-MeOH-3Et").unwrap();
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
        [lx, lx, n_all as f32 / (3.0 * lx * lx)]
    } else {
        Builder::cubic_box(n_all, 3.0)
    };
    let q_guests: f32 = guests.iter().map(|(t, c)| *c as f32 * net_charge(&ff, t)).sum();
    let n_ion = ions.counts(q_guests, lbox.iter().map(|&x| x as f64).product(), rc);
    let n_w = n_w - n_ion.0 - n_ion.1;
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let sz = b.add_species(znri).unwrap();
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
        let z_head = zn_layer(a, &mut b, sz, n_zn, &mut rng);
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
    let znri = parse_fsmiles("ZnRi2", "ZnAc[START](2Et-CisButene-MeOH-3Et[END])-2Et-CisButene-MeOH-3Et").unwrap();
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
        [lx, lx, n_all as f32 / (3.0 * lx * lx)]
    } else {
        Builder::cubic_box(n_all, 3.0)
    };
    let [lx, ly, lz] = lbox;
    // ion numbers: salt from the box volume, counter-ions from the net charge
    let q: f32 = models.iter().map(|(m, c)| *c as f32 * net_charge(&ff, &m.pep.template)).sum();
    let n_ion = ions.counts(q, lbox.iter().map(|&x| x as f64).product(), rc);
    let n_w = n_w - n_ion.0 - n_ion.1;
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(water).unwrap();
    let sz = if zn_mode { Some(b.add_species(znri).unwrap()) } else { None };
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
            let pots = m.pep.backbone_potentials_grouped(rc, k_bb, &m.group, &ranges);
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
        let z_head = zn_layer(a, &mut b, sz, n_zn, &mut rng);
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
