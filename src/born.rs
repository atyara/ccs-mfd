//! Electrostatics of charged beads with the local permittivity (`mfd --born local`).
//!
//! The Ewald sum of the engine uses the permittivity of water everywhere, and the repulsion
//! parameters count contacts only. What both leave out is how a medium of low permittivity
//! changes the electrostatics: the energy of a single charge rises (Born), and the interaction
//! between two charges gets stronger. This module adds both, relative to water.
//!
//! **Born energy.** For a charge q in a cavity of radius R
//!
//! ```text
//! U = q^2 l_B0 kT / 2 * integral_R^inf dr / (eps(r) r^2) ,   l_B0 = e^2 / (4 pi eps0 kT)
//! ```
//!
//! with eps(r) the mean of the permittivity over the directions at the distance r. That mean is
//! exact for the two simple cases: a medium layered around the ion (the layers add 1 / eps, like
//! capacitors in series) and a medium that changes with the direction only, such as an ion on a
//! planar interface (the sectors add eps, capacitors in parallel; eps = (eps_1 + eps_2) / 2 on an
//! interface). In general it is a lower bound of the energy (trial potential that depends on r
//! only). A pair potential cannot do both: added up over the neighbours it mixes 1 / eps, which is
//! right for layers only and too strong by up to eps_water / eps_X at a hydrated interface.
//!
//! Here the integral is cut into two shells, the resolution a bead model has:
//!
//! ```text
//! U_i = B_i [ f_i / eps_1(i) + (1 - f_i) / eps_2(i) - 1 / eps_water ] = B_i (s_i - w)
//! B_i = q_i^2 l_B0 kT / (2 R_i) ,   f_i = 1 - R_i / r_c          (shell 1: R_i ... r_c, shell 2: beyond)
//! eps_k(i) = sum_j w_k(r_ij) eps_j / sum_j w_k(r_ij)              (all other beads j, bonded ones included)
//! w_1(r) = (1 - r^4)^2  for r < r_c ,   w_2(r) = (16 / 81) (r^2 - 1)^2 (4 - r^2)^2  for r_c < r < 2 r_c   (r in r_c)
//! ```
//!
//! s_i is the effective inverse permittivity around ion i, w = 1 / eps_water. eps_j is the
//! permittivity of the liquid of bead j's fragment (of the uncharged parent for a charged bead),
//! all beads have the same volume, so the weighted mean is a volume average. Shell 1 are the beads
//! within the cut-off of the pair forces, the ones in contact with the ion; shell 2 is the layer
//! behind them (weight largest at 1.6 r_c); beyond 2 r_c the medium is taken as that of shell 2.
//! No bead counts in both shells: a bead of water in both would hide an alkane behind it, because
//! the mean of eps is dominated by the larger value. The weights and their slopes vanish at the
//! ends of their ranges, so the forces are continuous.
//!
//! **Interaction of two ions** (the pair term, on unless `--born-pairs off`). The Ewald sum gives
//! two charge clouds of width sigma the energy q_i q_j Gamma_0 w erf(r / 2 sigma) / r (Gamma_0 =
//! l_B0 kT / r_c). Between two ions the medium of permittivity eps_ij takes the place of water:
//!
//! ```text
//! P_ij = q_i q_j Gamma_0 (s_ij - w) S(r) erf(r / 2 sigma) / r ,   1 / s_ij = (1 / s_i + 1 / s_j) / 2
//! ```
//!
//! so eps_ij is the mean of the two effective permittivities. That is exact for both ions in the
//! same medium, for both on the same planar interface (eps_ij = (eps_1 + eps_2) / 2, the image-
//! charge solution) and for one ion on each side of an interface (the potential that passes the
//! interface is that of the mean permittivity); a mean of 1 / eps would be ten times too strong
//! there for water and oil. It is the form of the generalized Born model with the medium in place
//! of the Born radius: a neutral pair with the same surroundings loses most of its Born energy as
//! it comes together. The local permittivities describe the medium within 2 r_c of each ion, so
//! the term is full up to 2 r_c and switched off smoothly between 2 and 4 r_c (S, CHARMM switch in
//! r^2; at 4 r_c the midpoint of the pair is at the outer edge of both surroundings). Beyond, the
//! ions interact as in water.
//!
//! The term is zero in water. The forces are central pair forces whose strength depends on the
//! neighbours of the ions (a many-body term): through s_i, every pair term of ion i adds
//! dP / ds_i to the weight of its shells. They conserve momentum and enter the virial.
//!
//! Parameters: R_i and eps of the fragments come from the particle set (sections `[Born radius]`
//! and `[Permittivity]`, written by `tools/cosmo_aij.py write ... --born local`); such a set has no
//! Born term in its a_ij.

use crate::forcefield::MAX_TYPES;

/// Parameters of the pair term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pairs {
    /// Width of the charge clouds in r_c (as in the Ewald sum).
    pub sigma: f32,
    /// Full term below `r_on`, none beyond `r_cut` (r_c).
    pub r_on: f32,
    pub r_cut: f32,
}

/// Parameters of the term for the fragment types of a force field.
#[derive(Clone, Debug, PartialEq)]
pub struct Born {
    /// Relative permittivity of the liquid of each fragment type.
    pub eps: Vec<f32>,
    /// Charge of each type as the Ewald sum sees it (e).
    pub charge: Vec<f32>,
    /// Born radius of each type in r_c; 0 for types without the term (uncharged).
    pub radius: Vec<f32>,
    /// Born energy B = q^2 l_B0 kT / 2 R of each type in a vacuum (DPD energy units); 0 without the term.
    pub energy: Vec<f32>,
    /// 1 / permittivity of the reference medium (water at the temperature of the run).
    pub inv_eps_ref: f32,
    /// Gamma_0 = l_B0 kT / r_c: Coulomb energy of two unit charges at 1 r_c in a vacuum.
    pub coupling: f32,
    /// Interaction of the ions with the local permittivity; None: Born energy only.
    pub pairs: Option<Pairs>,
    /// Factors on the Born energy of shell 1 and shell 2 ([1, 1]: the model; 0 switches a shell
    /// off, to see what each one does). The pair term does not use them.
    pub shell_scale: [f32; 2],
    /// Some(k): the whole Born energy B is given to shell k (0 or 1) and none to the other, so
    /// that the term keeps its strength and has the range of that shell alone (a diagnostic, not
    /// the model; meant for runs without the pair term, which keeps the shares f and 1 - f).
    pub whole_in: Option<usize>,
    /// Some(sigma): the long-range sum is solved with the local permittivity for charge clouds of
    /// this width ([`crate::dielectric`]) and holds the part of the Born energy beyond the clouds;
    /// the shells keep the rest (shares of [`crate::dielectric::resplit`] instead of f, 1 - f).
    pub mesh_sigma: Option<f32>,
}

/// Full pair term up to this distance (r_c).
pub const PAIR_ON: f32 = 2.0;
/// No pair term beyond this distance (r_c).
pub const PAIR_CUT: f32 = 4.0;

impl Born {
    /// `charge` in e, `eps` and `radius_angstrom` per type (radius 0: no term), `kt` = k_B T in
    /// DPD energy units. No pair term (see [`Born::with_pairs`]).
    pub fn new(charge: &[f32], eps: &[f64], radius_angstrom: &[f64], t_k: f64, rc_angstrom: f64, kt: f64) -> Self {
        let lb0 = crate::ewald::vacuum_bjerrum_length(t_k);
        let n = charge.len();
        assert!(eps.len() == n && radius_angstrom.len() == n);
        assert!(eps.iter().all(|&e| e >= 1.0), "permittivities must be at least 1");
        let on = |t: usize| charge[t] != 0.0 && radius_angstrom[t] > 0.0;
        Born {
            eps: eps.iter().map(|&e| e as f32).collect(),
            charge: charge.to_vec(),
            radius: (0..n).map(|t| if on(t) { (radius_angstrom[t] / rc_angstrom) as f32 } else { 0.0 }).collect(),
            energy: (0..n).map(|t| if on(t) { (kt * (charge[t] as f64).powi(2) * lb0 / (2.0 * radius_angstrom[t])) as f32 } else { 0.0 }).collect(),
            inv_eps_ref: (1.0 / crate::ewald::water_permittivity(t_k)) as f32,
            coupling: (kt * lb0 / rc_angstrom) as f32,
            pairs: None,
            shell_scale: [1.0, 1.0],
            whole_in: None,
            mesh_sigma: None,
        }
    }

    /// The pair term for charge clouds of width `sigma` (r_c), full to [`PAIR_ON`], none beyond [`PAIR_CUT`].
    pub fn with_pairs(mut self, sigma: f32) -> Self {
        self.pairs = Some(Pairs { sigma, r_on: PAIR_ON, r_cut: PAIR_CUT });
        self
    }

    /// Born energies of the two shells of type `t` in a vacuum: B f and B (1 - f).
    pub fn shell_energies(&self, t: usize) -> [f32; 2] {
        let f = self.inner_share(t);
        match self.whole_in {
            Some(0) => [self.energy[t], 0.0],
            Some(1) => [0.0, self.energy[t]],
            Some(k) => panic!("invalid Born shell index {k}"),
            None => {
                let [f1, f2] = match self.mesh_sigma {
                    Some(s) => crate::dielectric::resplit(self.radius[t] as f64, s as f64).map(|x| x as f32),
                    None => [f, 1.0 - f],
                };
                [self.energy[t] * f1 * self.shell_scale[0], self.energy[t] * f2 * self.shell_scale[1]]
            }
        }
    }

    /// Share f of the first shell in the Born integral: 1 - R / r_c.
    pub fn inner_share(&self, t: usize) -> f32 {
        (1.0 - self.radius[t]).clamp(0.0, 1.0)
    }

    /// Table for the GPU kernels, rows of `MAX_TYPES`: eps, the two shell energies, f.
    pub fn table(&self) -> Vec<f32> {
        let mut tab = vec![0f32; 4 * MAX_TYPES];
        for t in 0..self.eps.len() {
            tab[t] = self.eps[t];
            let b = self.shell_energies(t);
            tab[MAX_TYPES + t] = b[0];
            tab[2 * MAX_TYPES + t] = b[1];
            tab[3 * MAX_TYPES + t] = self.inner_share(t);
        }
        for t in self.eps.len()..MAX_TYPES {
            tab[t] = 1.0;
        }
        tab
    }
}

/// Reach of the shells in r_c.
pub const CUTOFF: f64 = 2.0;
/// Below this sum of weights a shell counts as empty (no term, no force).
const EMPTY: f64 = 1e-6;
/// Makes the largest value of w_2 (at r^2 = 2.5) one.
const W2_NORM: f64 = 16.0 / 81.0;

/// Weights of a neighbour at the squared distance `r2` (r_c^2) in the two shells and their
/// derivatives divided by r: [w_1, w_2, w_1' / r, w_2' / r].
#[inline]
pub fn weights(r2: f64) -> [f64; 4] {
    if r2 < 1.0 {
        let a = 1.0 - r2 * r2;
        [a * a, 0.0, -8.0 * r2 * a, 0.0]
    } else if r2 < CUTOFF * CUTOFF {
        let (a, b) = (r2 - 1.0, 4.0 - r2);
        [0.0, W2_NORM * a * a * b * b, 0.0, W2_NORM * 4.0 * a * b * (5.0 - 2.0 * r2)]
    } else {
        [0.0; 4]
    }
}

/// A bead near an ion: its index, the vector from it to the ion (minimum image) and its type.
#[derive(Clone, Copy, Debug)]
pub struct Neighbour {
    pub index: u32,
    pub d: [f64; 3],
    pub t: u32,
}

/// Weighted sums over the neighbours of one ion: [S_1, E_1, S_2, E_2] (S_k sum of the weights of
/// shell k, E_k of the weights times eps).
pub fn shell_sums(born: &Born, nb: &[Neighbour]) -> [f64; 4] {
    let mut s = [0.0; 4];
    for n in nb {
        let w = weights(n.d[0] * n.d[0] + n.d[1] * n.d[1] + n.d[2] * n.d[2]);
        let e = born.eps[n.t as usize] as f64;
        s[0] += w[0];
        s[1] += w[0] * e;
        s[2] += w[1];
        s[3] += w[1] * e;
    }
    s
}

/// The surroundings of one ion.
#[derive(Clone, Copy, Debug, Default)]
pub struct IonState {
    /// Mean permittivity of the two shells (that of the reference medium for an empty shell).
    pub eps: [f64; 2],
    /// Sums of the weights of the two shells.
    pub sum: [f64; 2],
    /// Effective inverse permittivity f / eps_1 + (1 - f) / eps_2.
    pub s: f64,
}

pub fn ion_state(born: &Born, ti: usize, sums: [f64; 4]) -> IonState {
    let eps_ref = 1.0 / born.inv_eps_ref as f64;
    let mean = |s: f64, e: f64| if s > EMPTY { e / s } else { eps_ref };
    let eps = [mean(sums[0], sums[1]), mean(sums[2], sums[3])];
    let f = born.inner_share(ti) as f64;
    IonState { eps, sum: [sums[0], sums[2]], s: f / eps[0] + (1.0 - f) / eps[1] }
}

/// Born energy of an ion of type `ti` in the surroundings `st`, relative to water.
pub fn self_energy(born: &Born, ti: usize, st: &IonState) -> f64 {
    let [b1, b2] = born.shell_energies(ti).map(|x| x as f64);
    let w = born.inv_eps_ref as f64;
    b1 * (1.0 / st.eps[0] - w) + b2 * (1.0 / st.eps[1] - w)
}

/// Pair term of two ions; `d` from j to i.
#[derive(Clone, Copy, Debug)]
pub struct PairTerm {
    pub energy: f64,
    /// (dP / dr) / r at fixed surroundings: the force on i is -g d.
    pub g: f64,
    /// dP / ds_i and dP / ds_j.
    pub ds: [f64; 2],
}

/// CHARMM switch in r^2 between `uo` and `uc`: [S, dS / d(r^2)].
#[inline]
fn switch(u: f64, uo: f64, uc: f64) -> [f64; 2] {
    if u <= uo {
        [1.0, 0.0]
    } else if u >= uc {
        [0.0, 0.0]
    } else {
        let inv = 1.0 / (uc - uo).powi(3);
        [(uc - u) * (uc - u) * (uc + 2.0 * u - 3.0 * uo) * inv, -6.0 * (uc - u) * (u - uo) * inv]
    }
}

/// The pair term of ions of types `ti`, `tj` with the effective inverse permittivities `si`, `sj`
/// at the vector `d` (j to i); None beyond the cut-off or without the pair term.
pub fn pair(born: &Born, ti: usize, tj: usize, si: f64, sj: f64, d: [f64; 3]) -> Option<PairTerm> {
    let p = born.pairs?;
    let u = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let (uo, uc) = ((p.r_on as f64).powi(2), (p.r_cut as f64).powi(2));
    if u >= uc {
        return None;
    }
    let sig = p.sigma as f64;
    let sp = sig * std::f64::consts::PI.sqrt();
    // cloud kernel K = erf(r / 2 sigma) / r and K' / r
    let (k, kr) = if u < 1e-12 {
        (1.0 / sp, -1.0 / (6.0 * sig * sig * sp))
    } else {
        let r = u.sqrt();
        let k = crate::ewald::erf(r / (2.0 * sig)) / r;
        (k, ((-u / (4.0 * sig * sig)).exp() / sp - k) / u)
    };
    let [sw, dsw] = switch(u, uo, uc);
    let qq = born.coupling as f64 * born.charge[ti] as f64 * born.charge[tj] as f64;
    let sum = si + sj;
    let sij = 2.0 * si * sj / sum;
    let diff = sij - born.inv_eps_ref as f64;
    Some(PairTerm {
        energy: qq * diff * sw * k,
        g: qq * diff * (2.0 * dsw * k + sw * kr),
        ds: [qq * sw * k * 2.0 * sj * sj / (sum * sum), qq * sw * k * 2.0 * si * si / (sum * sum)],
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct IonTerm {
    /// Born energy of the ion.
    pub energy: f64,
    /// Force on the ion.
    pub force: [f64; 3],
    /// Diagonal of the virial, sum over the neighbours of F_a d_a.
    pub virial: [f64; 3],
}

/// Forces through the surroundings of one ion of type `ti`: its Born energy and, with `a` =
/// dU_pairs / ds_i, its pair terms depend on the shells. `on_neighbour(index, force)` gets the
/// force on each neighbour.
pub fn shell_forces(born: &Born, ti: usize, st: &IonState, a: f64, nb: &[Neighbour], mut on_neighbour: impl FnMut(u32, [f64; 3])) -> IonTerm {
    let [b1, b2] = born.shell_energies(ti).map(|x| x as f64);
    let f = born.inner_share(ti) as f64;
    let mut out = IonTerm { energy: self_energy(born, ti, st), ..Default::default() };
    // dU / d eps_k = -c_k S_k; c_k = (B_k + a f_k) / (eps_k^2 S_k)
    let c = |k: usize, b: f64, fk: f64| if st.sum[k] > EMPTY { (b + a * fk) / (st.eps[k] * st.eps[k] * st.sum[k]) } else { 0.0 };
    let (c1, c2) = (c(0, b1, f), c(1, b2, 1.0 - f));
    if c1 == 0.0 && c2 == 0.0 {
        return out;
    }
    for n in nb {
        let w = weights(n.d[0] * n.d[0] + n.d[1] * n.d[1] + n.d[2] * n.d[2]);
        let e = born.eps[n.t as usize] as f64;
        // g = (dU / dr) / r for this neighbour
        let g = -(c1 * (e - st.eps[0]) * w[2] + c2 * (e - st.eps[1]) * w[3]);
        if g == 0.0 {
            continue;
        }
        let fj = [g * n.d[0], g * n.d[1], g * n.d[2]];
        for a in 0..3 {
            out.force[a] -= fj[a];
            out.virial[a] -= fj[a] * n.d[a];
        }
        on_neighbour(n.index, fj);
    }
    out
}

/// The Born energy of one ion of type `ti` with its neighbours `nb` alone (no pair term).
pub fn ion_term(born: &Born, ti: usize, nb: &[Neighbour], on_neighbour: impl FnMut(u32, [f64; 3])) -> IonTerm {
    if born.energy[ti] == 0.0 {
        return IonTerm::default();
    }
    let st = ion_state(born, ti, shell_sums(born, nb));
    shell_forces(born, ti, &st, 0.0, nb, on_neighbour)
}

/// Result of [`reference`].
#[derive(Clone, Debug)]
pub struct Reference {
    pub energy: f64,
    /// Energy of the pair term alone.
    pub pair_energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub virial: [f64; 3],
}

/// Minimum-image vector from `b` to `a` (no images in z unless `periodic_z`).
fn min_image(a: [f64; 3], b: [f64; 3], lbox: [f64; 3], periodic_z: bool) -> [f64; 3] {
    let mut d = [0.0; 3];
    for k in 0..3 {
        d[k] = a[k] - b[k];
        if k < 2 || periodic_z {
            d[k] -= lbox[k] * (d[k] / lbox[k]).round();
        }
    }
    d
}

/// The whole term for all beads by direct sums (minimum image, periodic box of at least 4 r_c;
/// `periodic_z = false`: no images in z). For tests and small systems.
pub fn reference(born: &Born, pos: &[[f64; 3]], types: &[i32], lbox: [f64; 3], periodic_z: bool) -> Reference {
    let n = pos.len();
    let mut out = Reference { energy: 0.0, pair_energy: 0.0, forces: vec![[0.0; 3]; n], virial: [0.0; 3] };
    let ions: Vec<usize> = (0..n).filter(|&i| born.energy[types[i] as usize] != 0.0).collect();
    let mut nbs: Vec<Vec<Neighbour>> = Vec::with_capacity(ions.len());
    let mut states: Vec<IonState> = Vec::with_capacity(ions.len());
    for &i in &ions {
        let mut nb = Vec::new();
        for j in 0..n {
            if j == i {
                continue;
            }
            let d = min_image(pos[i], pos[j], lbox, periodic_z);
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < CUTOFF * CUTOFF {
                nb.push(Neighbour { index: j as u32, d, t: types[j] as u32 });
            }
        }
        states.push(ion_state(born, types[i] as usize, shell_sums(born, &nb)));
        nbs.push(nb);
    }
    // pairs of ions
    let mut a = vec![0.0; ions.len()];
    for x in 0..ions.len() {
        for y in x + 1..ions.len() {
            let (i, j) = (ions[x], ions[y]);
            let d = min_image(pos[i], pos[j], lbox, periodic_z);
            if let Some(p) = pair(born, types[i] as usize, types[j] as usize, states[x].s, states[y].s, d) {
                out.energy += p.energy;
                out.pair_energy += p.energy;
                a[x] += p.ds[0];
                a[y] += p.ds[1];
                for k in 0..3 {
                    out.forces[i][k] -= p.g * d[k];
                    out.forces[j][k] += p.g * d[k];
                    out.virial[k] -= p.g * d[k] * d[k];
                }
            }
        }
    }
    for (x, &i) in ions.iter().enumerate() {
        let forces = &mut out.forces;
        let term = shell_forces(born, types[i] as usize, &states[x], a[x], &nbs[x], |j, f| {
            for k in 0..3 {
                forces[j as usize][k] += f[k];
            }
        });
        out.energy += term.energy;
        for k in 0..3 {
            out.forces[i][k] += term.force[k];
            out.virial[k] += term.virial[k];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// water, alkane, ester, cation, anion
    fn model() -> Born {
        Born::new(&[0.0, 0.0, 0.0, 1.0, -1.0], &[74.2, 1.94, 7.07, 2.44, 20.6], &[0.0, 0.0, 0.0, 3.0, 3.3], 310.0, 5.91, 1.04)
    }

    fn random_system(seed: u64, n: usize, l: [f64; 3]) -> (Vec<[f64; 3]>, Vec<i32>) {
        let mut rng = Rng::new(seed);
        let pos = (0..n).map(|_| [0, 1, 2].map(|a| rng.range(0.0, l[a]))).collect();
        // one bead in ten is an ion
        let types = (0..n).map(|i| if i % 10 == 0 { 3 + (i / 10 % 2) as i32 } else { (rng.range(0.0, 3.0) as i32).min(2) }).collect();
        (pos, types)
    }

    /// Forces and virial of `reference` against central differences of its energy.
    fn check_derivatives(born: &Born, pos: &[[f64; 3]], types: &[i32], l: [f64; 3], beads: &[usize]) {
        let r = reference(born, pos, types, l, true);
        let scale = r.forces.iter().flat_map(|f| f.iter()).fold(0.0f64, |m, &x| m.max(x.abs()));
        for a in 0..3 {
            let s: f64 = r.forces.iter().map(|f| f[a]).sum();
            assert!(s.abs() < 1e-9 * scale, "net force {s}");
        }
        let h = 1e-5;
        for &i in beads {
            for a in 0..3 {
                let mut p = pos.to_vec();
                p[i][a] += h;
                let up = reference(born, &p, types, l, true).energy;
                p[i][a] -= 2.0 * h;
                let dn = reference(born, &p, types, l, true).energy;
                let num = -(up - dn) / (2.0 * h);
                assert!((num - r.forces[i][a]).abs() < 1e-6 * scale, "bead {i} axis {a}: {num} vs {}", r.forces[i][a]);
            }
        }
        // W_aa = -dU / d ln L_a under an affine scaling of axis a
        for a in 0..3 {
            let e = |s: f64| {
                let mut ls = l;
                ls[a] *= s;
                let p: Vec<[f64; 3]> = pos.iter().map(|x| { let mut y = *x; y[a] *= s; y }).collect();
                reference(born, &p, types, ls, true).energy
            };
            let num = -(e(1.0 + h) - e(1.0 - h)) / (2.0 * h);
            assert!((num - r.virial[a]).abs() < 1e-6 * r.virial[a].abs().max(1.0), "axis {a}: {num} vs {}", r.virial[a]);
        }
    }

    #[test]
    fn weights_are_smooth() {
        for &r in &[0.3, 0.8, 0.999, 1.001, 1.2, 1.6, 1.999] {
            let h = 1e-6;
            let (lo, hi, w) = (weights((r - h) * (r - h)), weights((r + h) * (r + h)), weights(r * r));
            for k in 0..2 {
                let num = (hi[k] - lo[k]) / (2.0 * h);
                assert!((num - w[2 + k] * r).abs() < 1e-6, "w{} at {r}: {num} vs {}", k + 1, w[2 + k] * r);
                assert!(w[k] >= 0.0);
            }
        }
        // value and slope vanish at the ends of the ranges; no bead counts in both shells
        for r in [0.999999f64, 1.000001, 1.999999] {
            let w = weights(r * r);
            assert!(w[0] + w[1] < 1e-10 && w[2].abs() + w[3].abs() < 1e-4, "{r}: {w:?}");
        }
        assert_eq!(weights(4.0), [0.0; 4]);
        assert!((weights(2.5)[1] - 1.0).abs() < 1e-12 && weights(2.5)[3].abs() < 1e-12);
        assert_eq!(weights(0.0), [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn uniform_media() {
        let born = model();
        let (b, ew) = (born.energy[3] as f64, born.inv_eps_ref as f64);
        // B of a unit charge with R = 3 A at 310 K: 167100.2 / 310 / 6 kT
        assert!((b / 1.04 - 167_100.2 / 310.0 / 6.0).abs() < 1e-3);
        let shell = |t: u32| -> Vec<Neighbour> {
            let mut rng = Rng::new(7);
            (0..60).map(|k| Neighbour { index: k, d: [0, 1, 2].map(|_| rng.range(-1.2, 1.2)), t }).collect()
        };
        // in water: no energy, no force
        let w = ion_term(&born, 3, &shell(0), |_, f| assert!(f.iter().all(|x| x.abs() < 1e-12)));
        assert!(w.energy.abs() < 1e-4 * b && w.force.iter().all(|x| x.abs() < 1e-12));
        // in the alkane: the full Born energy of the transfer from water
        let o = ion_term(&born, 3, &shell(1), |_, _| {});
        let [b1, b2] = born.shell_energies(3).map(|x| x as f64);
        assert!((o.energy - (b1 + b2) * (1.0 / born.eps[1] as f64 - ew)).abs() < 1e-9 * b);
        // an uncharged bead has no term
        assert_eq!(ion_term(&born, 1, &shell(0), |_, _| panic!()).energy, 0.0);
    }

    #[test]
    fn shells_add_in_series_and_sectors_in_parallel() {
        let born = model();
        let (b, f, ew) = (born.energy[3] as f64, born.inner_share(3) as f64, born.inv_eps_ref as f64);
        let [b1, b2] = born.shell_energies(3).map(|x| x as f64);
        assert!((b1 - b * f).abs() < 1e-6 * b && (b1 + b2 - b).abs() < 1e-6 * b);
        let (e_w, e_o) = (born.eps[0] as f64, born.eps[1] as f64);
        // water on one side, alkane on the other (mirror images): both shells see the mean of eps
        let mut rng = Rng::new(3);
        let mut nb = Vec::new();
        for k in 0..40 {
            let d = [rng.range(0.05, 1.3), rng.range(-1.3, 1.3), rng.range(-1.3, 1.3)];
            nb.push(Neighbour { index: 2 * k, d, t: 0 });
            nb.push(Neighbour { index: 2 * k + 1, d: [-d[0], d[1], d[2]], t: 1 });
        }
        let half = ion_term(&born, 3, &nb, |_, _| {});
        assert!((half.energy - (b1 + b2) * (2.0 / (e_w + e_o) - ew)).abs() < 1e-9 * b);
        // water in contact, alkane behind: the shells add 1 / eps, the ion keeps the outer share
        // of the Born energy in the alkane
        let mut nb = Vec::new();
        for k in 0..40u32 {
            let u = [rng.normal(), rng.normal(), rng.normal()];
            let len = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            let r = if k % 2 == 0 { rng.range(0.4, 0.95) } else { rng.range(1.1, 1.9) };
            nb.push(Neighbour { index: k, d: u.map(|x| x / len * r), t: k % 2 });
        }
        let layered = ion_term(&born, 3, &nb, |_, _| {});
        assert!((layered.energy - (b1 * (1.0 / e_w - ew) + b2 * (1.0 / e_o - ew))).abs() < 1e-9 * b);
        assert!(layered.energy > 0.99 * (1.0 - f) * b * (1.0 / e_o - ew));
        // one shell alone
        let mut inner = born.clone();
        inner.shell_scale = [1.0, 0.0];
        assert!((ion_term(&inner, 3, &nb, |_, _| {}).energy - b1 * (1.0 / e_w - ew)).abs() < 1e-9 * b);
        // Moving the full energy to either shell must agree in the reference
        // calculation and the lookup table supplied to the GPU.
        for (k, eps) in [e_w, e_o].into_iter().enumerate() {
            let mut whole = born.clone();
            whole.whole_in = Some(k);
            let tab = whole.table();
            assert_eq!(tab[(1 + k) * MAX_TYPES + 3], whole.energy[3]);
            assert_eq!(tab[(2 - k) * MAX_TYPES + 3], 0.0);
            assert!((ion_term(&whole, 3, &nb, |_, _| {}).energy - b * (1.0 / eps - ew)).abs() < 1e-9 * b);
        }
    }

    #[test]
    fn pair_term() {
        let born = model().with_pairs(0.5);
        let w = born.inv_eps_ref as f64;
        let g0 = born.coupling as f64;
        // the Ewald coupling of water is Gamma_0 w: l_B(water) kT / r_c
        let gw = crate::ewald::GaussEwald::physical(310.0, 5.91, 1.04, 0.5).gamma as f64;
        assert!((g0 * w - gw).abs() < 1e-5 * gw);
        let d = [0.9, -0.4, 0.3];
        // both in water: nothing
        let p = pair(&born, 3, 4, w, w, d).unwrap();
        assert!(p.energy.abs() < 1e-12 && p.g.abs() < 1e-12);
        // both in the same medium: the Ewald pair energy with 1 / eps in place of w
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) as f64;
        let r = r.sqrt();
        let k = crate::ewald::erf(r / 1.0) / r;
        let p = pair(&born, 3, 4, 1.0 / 7.07, 1.0 / 7.07, d).unwrap();
        assert!((p.energy - (-g0 * (1.0 / 7.07 - w) * k)).abs() < 1e-12);
        // one ion in water, one in the alkane: the mean permittivity
        let p = pair(&born, 3, 4, w, 1.0 / 1.94, d).unwrap();
        assert!((p.energy - (-g0 * (2.0 / (1.0 / w + 1.94) - w) * k)).abs() < 1e-9 * p.energy.abs());
        // switched off beyond 4 r_c, full below 2 r_c, continuous at both ends
        assert!(pair(&born, 3, 4, 0.1, 0.1, [4.0, 0.0, 0.0]).is_none());
        let e = |x: f64| pair(&born, 3, 4, 0.1, 0.1, [x, 0.0, 0.0]).map(|p| p.energy).unwrap_or(0.0);
        assert!((e(2.0 - 1e-9) - e(2.0 + 1e-9)).abs() < 1e-8 && e(4.0 - 1e-9).abs() < 1e-8);
        // derivatives of a single pair: g, ds_i, ds_j; also at r -> 0
        for &(x, si, sj) in &[(0.0, 0.2, 0.05), (1e-4, 0.2, 0.05), (0.7, 0.03, 0.4), (2.6, 0.1, 0.02), (3.9, 0.3, 0.3)] {
            let h = 1e-6;
            let p = pair(&born, 3, 4, si, sj, [x, 0.0, 0.0]).unwrap();
            if x > 1e-3 {
                let num = (e2(&born, x + h, si, sj) - e2(&born, x - h, si, sj)) / (2.0 * h);
                assert!((num - p.g * x).abs() < 1e-6, "g at {x}: {num} vs {}", p.g * x);
            }
            let dsi = (e2(&born, x, si + h, sj) - e2(&born, x, si - h, sj)) / (2.0 * h);
            let dsj = (e2(&born, x, si, sj + h) - e2(&born, x, si, sj - h)) / (2.0 * h);
            assert!((dsi - p.ds[0]).abs() < 1e-5 * dsi.abs().max(1.0) && (dsj - p.ds[1]).abs() < 1e-5 * dsj.abs().max(1.0), "ds at {x}");
        }
    }

    fn e2(born: &Born, x: f64, si: f64, sj: f64) -> f64 {
        pair(born, 3, 4, si, sj, [x, 0.0, 0.0]).map(|p| p.energy).unwrap_or(0.0)
    }

    #[test]
    fn forces_and_virial_are_derivatives() {
        let l = [5.0, 5.5, 6.0];
        let (pos, types) = random_system(11, 495, l);
        let born = model();
        assert!(reference(&born, &pos, &types, l, true).energy > 0.0);
        check_derivatives(&born, &pos, &types, l, &[0, 10, 3, 17, 101, 250, 333, 494]);
    }

    #[test]
    fn forces_and_virial_with_pairs_are_derivatives() {
        let l = [8.5, 9.0, 9.5];
        let (pos, types) = random_system(13, 2000, l);
        let born = model().with_pairs(0.5);
        let r = reference(&born, &pos, &types, l, true);
        assert!(r.pair_energy.abs() > 1.0, "pair energy {}", r.pair_energy);
        check_derivatives(&born, &pos, &types, l, &[0, 10, 20, 30, 3, 17, 101, 250, 1333, 1999]);
    }

    #[test]
    fn no_images_in_z_without_periodicity() {
        let born = model().with_pairs(0.5);
        let l = [5.0, 5.0, 5.0];
        let (pos, types) = random_system(5, 375, l);
        let per = reference(&born, &pos, &types, l, true);
        let slab = reference(&born, &pos, &types, l, false);
        assert!((per.energy - slab.energy).abs() > 1e-6);
        // far from the faces in z both agree
        let l2 = [5.0, 5.0, 50.0];
        let a = reference(&born, &pos, &types, l2, true);
        let b = reference(&born, &pos, &types, l2, false);
        assert!((a.energy - b.energy).abs() < 1e-12);
    }
}
