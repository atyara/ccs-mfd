//! Interaction description of an MFD simulation: fragment (bead) types, DPD
//! repulsion parameters a_ij, charges, masses, thermostat, bonds, electrostatics.
//!
//! All quantities are in reduced DPD units (r_c = 1, k_B T = 1, bead mass = 1)
//! unless stated otherwise.

use std::collections::HashMap;

/// Maximum number of fragment types the kernels support (AVX2: four permute lanes;
/// systems with at most 16 types use the faster two-lane lookup).
pub const MAX_TYPES: usize = 32;

/// Damped, capped, cut-off electrostatics of the thesis (eq. 3.9):
///
/// ```text
///          | c_damp * C q_i q_j / r^k   r <= r_damp
/// F_ij  =  |          C q_i q_j / r^k   r_damp < r < r_cut      (|F| capped at F_max)
///          | 0                           r >= r_cut
/// ```
/// with effective charges `q = c_eff * q_formal` and coupling constant `C`.
#[derive(Clone, Debug)]
pub struct Electrostatics {
    /// Coupling constant C in DPD units (force units * r_c^k / e^2).
    pub coupling: f32,
    pub c_effective: f32,
    /// Distance exponent k (2 = Coulomb).
    pub exponent: f32,
    pub r_damping: f32,
    pub c_damping: f32,
    pub f_max: f32,
    pub r_cutoff: f32,
    /// If set, the force above is replaced by the Ewald sum of Gaussian charge clouds
    /// ([`crate::ewald`]); only `c_effective` is still used.
    pub ewald: Option<crate::ewald::GaussEwald>,
}

impl Electrostatics {
    /// Signed scalar force (positive = repulsive) between charges `qi`, `qj` at
    /// distance `r`. Multiply with the unit vector r_ij/r to get the force on i.
    #[inline]
    pub fn force(&self, qi: f32, qj: f32, r: f32) -> f32 {
        if r >= self.r_cutoff || r <= 0.0 {
            return 0.0;
        }
        let q = self.coupling * self.c_effective * self.c_effective * qi * qj;
        let rk = if self.exponent == 2.0 { r * r } else { r.powf(self.exponent) };
        let mut f = q / rk;
        if r <= self.r_damping {
            f *= self.c_damping;
        }
        f.clamp(-self.f_max, self.f_max)
    }
}

/// Harmonic spring between bonded fragments: `F = -k (r - r0) r^`.
/// `r0` is the default equilibrium length; [`ForceField::bond_r0`] can override it per
/// fragment-type pair (MFsim/Jdpd: volume based lengths).
#[derive(Clone, Copy, Debug)]
pub struct BondParams {
    pub k: f32,
    pub r0: f32,
}

#[derive(Clone, Debug)]
pub struct ForceField {
    pub names: Vec<String>,
    /// Row-major `ntypes x ntypes` matrix of repulsion parameters a_ij.
    pub a: Vec<f32>,
    pub charge: Vec<f32>,
    pub mass: Vec<f32>,
    /// Friction coefficient of the dissipative force.
    pub gamma: f32,
    /// Row-major `ntypes x ntypes` factors s_ij of the pair friction: gamma_ij = gamma s_ij^2,
    /// noise sigma_ij = sigma s_ij (fluctuation-dissipation holds for every pair). 1 = uniform.
    pub gamma_scale: Vec<f32>,
    /// k_B T in DPD units (1 at the simulation temperature).
    pub kt: f32,
    pub bond: BondParams,
    /// Row-major `ntypes x ntypes` table of bond equilibrium lengths.
    pub bond_r0: Vec<f32>,
    pub elec: Option<Electrostatics>,
    /// Born energy of the charged beads with the local permittivity ([`crate::born`]).
    pub born: Option<crate::born::Born>,
    /// Long-range sum with the permittivity of the beads on the mesh ([`crate::dielectric`]);
    /// None: the permittivity of water everywhere.
    pub dielectric: Option<crate::dielectric::Dielectric>,
    /// Physical temperature the a_ij refer to.
    pub temperature_k: f64,
    /// Fragment volumes in A^3 (unit mapping, bond lengths); 0 if unknown.
    pub volume: Vec<f64>,
    /// Fragment molar masses in g/mol (time unit); 0 if unknown.
    pub molar_mass: Vec<f64>,
}

impl ForceField {
    pub fn ntypes(&self) -> usize {
        self.names.len()
    }

    pub fn type_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    #[inline]
    pub fn a(&self, i: usize, j: usize) -> f32 {
        self.a[i * self.ntypes() + j]
    }

    /// Noise amplitude from the fluctuation–dissipation theorem: sigma^2 = 2 gamma kT.
    pub fn sigma(&self) -> f32 {
        (2.0 * self.gamma * self.kt).sqrt()
    }

    #[inline]
    pub fn bond_length(&self, i: usize, j: usize) -> f32 {
        self.bond_r0[i * self.ntypes() + j]
    }

    /// Padded table of bond lengths for the kernels.
    pub fn bond_r0_table(&self) -> [[f32; MAX_TYPES]; MAX_TYPES] {
        let n = self.ntypes();
        let mut t = [[self.bond.r0; MAX_TYPES]; MAX_TYPES];
        for i in 0..n {
            for j in 0..n {
                t[i][j] = self.bond_length(i, j);
            }
        }
        t
    }

    /// MFsim rule for bond lengths: r0 = (R_i + R_j) / r_c with the sphere radius
    /// R = (3V / 4 pi)^(1/3) of each fragment volume, optionally raised to `min_len`.
    pub fn set_volume_based_bond_lengths(&mut self, rc_angstrom: f64, min_len: f64) {
        let n = self.ntypes();
        let rad: Vec<f64> = self.volume.iter().map(|&v| (3.0 * v / (4.0 * std::f64::consts::PI)).cbrt()).collect();
        for i in 0..n {
            for j in 0..n {
                self.bond_r0[i * n + j] = ((rad[i] + rad[j]) / rc_angstrom).max(min_len) as f32;
            }
        }
    }

    /// Bond lengths from the real geometry of the molecules: `r0 = (h_i + h_j) / r_c`, where
    /// `half_length(name)` is half the extent in Angstrom of a fragment along the chain.
    pub fn set_geometric_bond_lengths(&mut self, rc_angstrom: f64, half_length: impl Fn(&str) -> f64) {
        let n = self.ntypes();
        let h: Vec<f64> = self.names.iter().map(|s| half_length(s)).collect();
        for i in 0..n {
            for j in 0..n {
                self.bond_r0[i * n + j] = ((h[i] + h[j]) / rc_angstrom) as f32;
            }
        }
    }

    pub fn has_charges(&self) -> bool {
        self.elec.is_some() && self.charge.iter().any(|&q| q != 0.0)
    }

    /// Padded a_ij table for the SIMD kernel.
    pub fn a_table(&self) -> [[f32; MAX_TYPES]; MAX_TYPES] {
        let n = self.ntypes();
        assert!(n <= MAX_TYPES, "at most {MAX_TYPES} fragment types supported");
        let mut t = [[0f32; MAX_TYPES]; MAX_TYPES];
        for i in 0..n {
            for j in 0..n {
                t[i][j] = self.a(i, j);
            }
        }
        t
    }

    /// Padded table of the friction factors s_ij (1 where unused).
    pub fn gamma_scale_table(&self) -> [[f32; MAX_TYPES]; MAX_TYPES] {
        let n = self.ntypes();
        let mut t = [[1f32; MAX_TYPES]; MAX_TYPES];
        for i in 0..n {
            for j in 0..n {
                t[i][j] = self.gamma_scale[i * n + j];
            }
        }
        t
    }

    pub fn uniform_friction(&self) -> bool {
        self.gamma_scale.iter().all(|&s| s == 1.0)
    }

    /// Build from a symmetric list of pair parameters. Missing pairs are an error.
    pub fn from_pairs(
        names: &[&str],
        pairs: &[(&str, &str, f32)],
        charges: &[(&str, f32)],
        gamma: f32,
        bond: BondParams,
        elec: Option<Electrostatics>,
        temperature_k: f64,
    ) -> Result<Self, String> {
        let n = names.len();
        let idx: HashMap<&str, usize> = names.iter().enumerate().map(|(i, s)| (*s, i)).collect();
        let mut a = vec![f32::NAN; n * n];
        for &(p, q, v) in pairs {
            let i = *idx.get(p).ok_or(format!("unknown fragment {p}"))?;
            let j = *idx.get(q).ok_or(format!("unknown fragment {q}"))?;
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
        if let Some(k) = a.iter().position(|v| v.is_nan()) {
            return Err(format!("missing a_ij for pair {} / {}", names[k / n], names[k % n]));
        }
        let mut charge = vec![0f32; n];
        for &(p, q) in charges {
            charge[*idx.get(p).ok_or(format!("unknown fragment {p}"))?] = q;
        }
        Ok(ForceField {
            names: names.iter().map(|s| s.to_string()).collect(),
            a,
            charge,
            mass: vec![1.0; n],
            gamma,
            gamma_scale: vec![1.0; n * n],
            kt: 1.0,
            bond,
            bond_r0: vec![bond.r0; n * n],
            elec,
            born: None,
            dielectric: None,
            temperature_k,
            volume: vec![0.0; n],
            molar_mass: vec![0.0; n],
        })
    }

    pub fn describe(&self) -> String {
        let n = self.ntypes();
        let mut s = String::new();
        s.push_str(&format!("{:>10}", ""));
        for name in &self.names {
            s.push_str(&format!("{name:>10}"));
        }
        s.push('\n');
        for i in 0..n {
            s.push_str(&format!("{:>10}", self.names[i]));
            for j in 0..n {
                s.push_str(&format!("{:>10.2}", self.a(i, j)));
            }
            s.push_str(&format!("   q={:+.0}\n", self.charge[i]));
        }
        s
    }
}
