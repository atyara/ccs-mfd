//! MFD fragment set and simulation conventions of the membrane studies (thesis ch. 6).
//!
//! Sources (see README of the runs):
//! * a_ij, volumes, molar masses: MFsim particle set "Amino Acids / Biomembrane"
//!   (`ParticleSet_AA_V01.txt`, version 1.0.0.0 – the oldest public set of the
//!   MFD-FormulaOne/MFsim line). Its pair values are identical to the Jdpd DMPC test
//!   input of 2017, which also uses exactly the electrostatics of thesis table 6.3.
//!   The charged-fragment entries (like charges 50, opposite charges 1) follow the
//!   rules of thesis eqs. 3.4–3.6.
//! * Fragment volumes of this set reproduce every box size / area per lipid of thesis
//!   table 6.4 with the MFsim length unit r_c = (rho <V>)^(1/3).
//! * Bonds: harmonic, k = 4, volume based equilibrium lengths (MFsim/Jdpd rule).
//! * Thermostat: sigma = 3, kT* = T / 298 K (MFsim <= 2.2 / Jdpd), gamma = sigma^2 / 2kT*.
//! * Electrostatics: thesis eq. 3.9 with the parameters of table 6.3.
//!
//! The cationic choline fragment is called `TriMeNH2P` in thesis table 6.1
//! (MFsim: `TriMeNP`).

use crate::forcefield::{BondParams, Electrostatics, ForceField};

pub const MEMBRANE_FRAGMENTS: [&str; 5] = ["H2O", "Et", "MeAc", "DMPN", "TriMeNH2P"];

/// Temperatures of the a_ij table columns.
pub const TABLE_TEMPERATURES: [f64; 3] = [293.0, 298.0, 310.0];

/// AA_V01 pair repulsions at 293 / 298 / 310 K.
const PAIRS: [(&str, &str, [f32; 3]); 15] = [
    ("Et", "Et", [23.0300, 23.0300, 23.0300]),
    ("Et", "MeAc", [17.4798, 17.6757, 17.5721]),
    ("Et", "H2O", [38.0718, 37.5417, 38.1064]),
    ("Et", "DMPN", [43.0613, 42.1279, 42.0703]),
    ("Et", "TriMeNH2P", [34.9259, 34.2575, 34.8799]),
    ("MeAc", "MeAc", [23.0300, 23.0300, 23.0300]),
    ("MeAc", "H2O", [28.5883, 28.5191, 28.5767]),
    ("MeAc", "DMPN", [26.7906, 26.4564, 25.0390]),
    ("MeAc", "TriMeNH2P", [24.2439, 24.0365, 23.9558]),
    ("H2O", "H2O", [23.0300, 23.0300, 23.0300]),
    ("H2O", "DMPN", [13.5158, 10.0588, 10.3815]),
    ("H2O", "TriMeNH2P", [22.4119, 22.4119, 22.4119]),
    ("DMPN", "DMPN", [50.0000, 50.0000, 50.0000]),
    ("DMPN", "TriMeNH2P", [1.0000, 1.0000, 1.0000]),
    ("TriMeNH2P", "TriMeNH2P", [50.0000, 50.0000, 50.0000]),
];

/// (fragment, volume [A^3], molar mass [g/mol]) of the AA_V01 set.
const FRAGMENT_DATA: [(&str, f64, f64); 5] =
    [("H2O", 119.5, 18.02), ("Et", 216.6, 30.07), ("MeAc", 309.4, 74.08), ("DMPN", 394.3, 126.05), ("TriMeNH2P", 309.5, 59.11)];

pub const DPD_SIGMA: f32 = 3.0;
pub const REFERENCE_TEMPERATURE: f64 = 298.0;
pub const BOND_K: f32 = 4.0;
pub const DENSITY: f64 = 3.0;

pub fn is_hydrophobic(name: &str) -> bool {
    matches!(name, "Et" | "MeAc" | "Pr" | "Bu" | "CisButene" | "Me")
}

/// Thesis table 6.3 / eq. 3.9.
pub fn thesis_electrostatics() -> Electrostatics {
    Electrostatics { coupling: 1.0, c_effective: 1.0, exponent: 2.0, r_damping: 5.0, c_damping: 1.0, f_max: 100.0, r_cutoff: 5.0, ewald: None }
}

/// Membrane fragment set at temperature `t_k` (one of [`TABLE_TEMPERATURES`]).
/// Bond lengths still have to be set for the system's length unit with
/// [`ForceField::set_volume_based_bond_lengths`] (done by [`mfsim_units`] users).
pub fn membrane_forcefield_at(t_k: f64) -> ForceField {
    let col = TABLE_TEMPERATURES.iter().position(|&t| (t - t_k).abs() < 0.5).unwrap_or_else(|| panic!("a_ij only tabulated for {TABLE_TEMPERATURES:?} K"));
    let pairs: Vec<(&str, &str, f32)> = PAIRS.iter().map(|&(a, b, v)| (a, b, v[col])).collect();
    let kt = (t_k / REFERENCE_TEMPERATURE) as f32;
    let gamma = DPD_SIGMA * DPD_SIGMA / (2.0 * kt);
    let mut ff = ForceField::from_pairs(
        &MEMBRANE_FRAGMENTS,
        &pairs,
        &[("DMPN", -1.0), ("TriMeNH2P", 1.0)],
        gamma,
        BondParams { k: BOND_K, r0: 1.0 },
        Some(thesis_electrostatics()),
        t_k,
    )
    .unwrap();
    ff.kt = kt;
    for (name, v, m) in FRAGMENT_DATA {
        let k = ff.type_index(name).unwrap();
        ff.volume[k] = v;
        ff.molar_mass[k] = m;
    }
    ff
}

/// The thesis membrane force field (310 K).
pub fn membrane_forcefield() -> ForceField {
    membrane_forcefield_at(310.0)
}

/// Physical units of an MFD system (MFsim convention, as used in the thesis).
#[derive(Clone, Copy, Debug)]
pub struct Units {
    /// Length unit r_c in Angstrom: (rho <V>)^(1/3), <V> = number-averaged fragment volume.
    pub rc_angstrom: f64,
    /// Time unit tau = r_c * 100 * sqrt(<M> / (R T)) – MFsim labels this "ns" (it
    /// includes the ~1000x speed-up of the soft-core dynamics).
    pub tau_ns: f64,
    /// Time per integration step (dt * tau) in the same convention.
    pub step_ns: f64,
}

/// MFsim unit mapping for a system with `count[t]` fragments of type `t`.
pub fn mfsim_units(ff: &ForceField, count: &[usize], dt: f64) -> Units {
    const GAS_CONSTANT: f64 = 8.3144621;
    let n: usize = count.iter().sum();
    let vsum: f64 = count.iter().enumerate().map(|(t, &c)| c as f64 * ff.volume[t]).sum();
    let msum: f64 = count.iter().enumerate().map(|(t, &c)| c as f64 * ff.molar_mass[t]).sum();
    let rc = (DENSITY * vsum / n as f64).cbrt();
    let tau = rc * 100.0 * (msum / n as f64 * 1e-3 / (GAS_CONSTANT * ff.temperature_k)).sqrt();
    Units { rc_angstrom: rc, tau_ns: tau, step_ns: dt * tau }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Box sizes / areas per lipid of thesis table 6.4 (2e5 water, cubic box, L^2/N).
    #[test]
    fn reproduces_thesis_table_6_4() {
        let ff = membrane_forcefield();
        let ty = |s: &str| ff.type_index(s).unwrap();
        let expect = [(1400, 68.0), (1600, 60.5), (1700, 57.7), (1800, 55.0), (2000, 50.0), (2200, 46.0), (2400, 43.0)];
        for (nl, apl) in expect {
            let mut c = vec![0usize; ff.ntypes()];
            c[ty("H2O")] = 200_000;
            c[ty("TriMeNH2P")] = nl;
            c[ty("DMPN")] = nl;
            c[ty("MeAc")] = 2 * nl;
            c[ty("Et")] = 12 * nl;
            let u = mfsim_units(&ff, &c, 0.04);
            let n: usize = c.iter().sum();
            let l = (n as f64 / 3.0).cbrt() * u.rc_angstrom;
            let a = l * l / nl as f64;
            assert!((a - apl).abs() < 0.6, "{nl} lipids: {a:.2} vs {apl}");
            if nl == 1600 {
                // 20 000 steps = 1.7 us
                assert!((u.step_ns * 20_000.0 - 1700.0).abs() < 30.0, "{}", u.step_ns);
            }
        }
    }

    #[test]
    fn bond_lengths_match_mfsim() {
        let mut ff = membrane_forcefield();
        ff.set_volume_based_bond_lengths(7.3757, 0.0);
        let ty = |s: &str| ff.type_index(s).unwrap();
        assert!((ff.bond_length(ty("Et"), ty("Et")) - 1.010).abs() < 0.002);
        assert!((ff.bond_length(ty("Et"), ty("MeAc")) - 1.074).abs() < 0.002);
        assert!((ff.bond_length(ty("DMPN"), ty("MeAc")) - 1.186).abs() < 0.002);
        assert!((ff.bond_length(ty("DMPN"), ty("TriMeNH2P")) - 1.186).abs() < 0.002);
    }
}
