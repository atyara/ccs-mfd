//! Electrostatics of Gaussian charge clouds in a periodic box (Ewald sum).
//!
//! Soft DPD beads can overlap, so point charges are not usable: two opposite point charges
//! fall into each other. The physically consistent treatment gives every charged bead a
//! charge cloud of finite width,
//!
//! ```text
//! rho_i(r) = q_i (2 pi sigma^2)^(-3/2) exp(-r^2 / 2 sigma^2)
//! ```
//!
//! Two clouds of the same width interact with
//!
//! ```text
//! U_ij(r) = Gamma q_i q_j erf(r / 2 sigma) / r ,   Gamma = l_B kT / r_c
//! ```
//!
//! (the Coulomb law for r >> sigma, finite at r = 0), with the Bjerrum length l_B of water at
//! the simulation temperature. The sum over all periodic images is exactly the reciprocal part
//! of an Ewald sum with the splitting parameter alpha = 1 / (2 sigma):
//!
//! ```text
//! E = (2 pi Gamma / V) sum_{k != 0} exp(-k^2 sigma^2) / k^2 |S(k)|^2 ,  S(k) = sum_j q_j exp(i k r_j)
//! ```
//!
//! so no real-space part and no cut-off are needed. E contains the constant self energy
//! Gamma q_i^2 / (2 sigma sqrt(pi)) of every cloud; the k = 0 term is left out, which is a
//! uniform neutralising background for systems with a net charge.
//!
//! [`reference`] evaluates the sum directly (exact, O(N_charged * N_k), for tests and the CPU
//! engine); the GPU engine evaluates the same sum on a mesh (smooth particle mesh Ewald with
//! B-splines, [`bspline_moduli`], [`mesh_dims`]).

use rayon::prelude::*;
use std::f64::consts::PI;

/// e^2 / (4 pi eps_0 k_B) in Angstrom * Kelvin.
const COULOMB_ANGSTROM_KELVIN: f64 = 167_100.2;

/// Static relative permittivity of water at 1 bar (Malmberg & Maryott 1956), T in Kelvin.
pub fn water_permittivity(t_k: f64) -> f64 {
    let t = t_k - 273.15;
    87.740 - 0.40008 * t + 9.398e-4 * t * t - 1.410e-6 * t * t * t
}

/// Bjerrum length of water in Angstrom: the distance at which two unit charges have the
/// interaction energy k_B T.
pub fn bjerrum_length(t_k: f64) -> f64 {
    COULOMB_ANGSTROM_KELVIN / (water_permittivity(t_k) * t_k)
}

/// Bjerrum length in a vacuum in Angstrom, e^2 / (4 pi eps_0 k_B T).
pub fn vacuum_bjerrum_length(t_k: f64) -> f64 {
    COULOMB_ANGSTROM_KELVIN / t_k
}

/// Parameters of the Gaussian-charge Ewald sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussEwald {
    /// Coupling Gamma = l_B kT / r_c in DPD units (energy * r_c / e^2).
    pub gamma: f32,
    /// Width of the charge clouds in r_c.
    pub sigma: f32,
    /// Largest mesh spacing in r_c (GPU engine).
    pub h_max: f32,
}

impl GaussEwald {
    /// Coupling of water at `t_k` for the length unit `rc_angstrom`; `kt` = k_B T in DPD
    /// energy units. The mesh spacing follows the cloud width (the error of the mesh sum
    /// depends on h / sigma: about 5e-4 of the rms force at h = sigma).
    pub fn physical(t_k: f64, rc_angstrom: f64, kt: f64, sigma: f32) -> Self {
        GaussEwald { gamma: (bjerrum_length(t_k) / rc_angstrom * kt) as f32, sigma, h_max: sigma }
    }

    /// Pair energy of two unit clouds at distance r (without images).
    pub fn pair_energy(&self, r: f64) -> f64 {
        let (g, s) = (self.gamma as f64, self.sigma as f64);
        if r < 1e-9 { g / (s * PI.sqrt()) } else { g * erf(r / (2.0 * s)) / r }
    }
}

/// Error function (Abramowitz & Stegun 7.1.26 is too coarse here: series / continued
/// fraction to ~1e-15).
pub fn erf(x: f64) -> f64 {
    if x < 0.0 {
        return -erf(-x);
    }
    if x < 2.5 {
        // Maclaurin series
        let (mut sum, mut term, mut n) = (x, x, 0.0);
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -x * x / n;
            sum += term / (2.0 * n + 1.0);
        }
        2.0 / PI.sqrt() * sum
    } else {
        1.0 - erfc_cf(x)
    }
}

pub fn erfc(x: f64) -> f64 {
    if x < 2.5 { 1.0 - erf(x) } else { erfc_cf(x) }
}

/// erfc by its continued fraction (x >= 2).
fn erfc_cf(x: f64) -> f64 {
    let mut f = 0.0;
    for k in (1..=60).rev() {
        f = k as f64 / 2.0 / (x + f);
    }
    (-x * x).exp() / (PI.sqrt() * (x + f))
}

pub struct EwaldResult {
    /// Energy including the self energies of the clouds.
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    /// Diagonal virial W_aa = -dE / d ln L_a (cloud width fixed).
    pub virial: [f64; 3],
}

/// Direct evaluation of the Gaussian-charge Ewald sum. `slab`: only x and y are periodic, the
/// charges lie in 0 <= z <= lbox[2]; the sum is taken in a box of height `slab` (> lbox[2],
/// empty above) with the dipole correction of Yeh & Berkowitz (1999) and, for a net charge,
/// the term of Ballenegger, Arnold & Cerda (2009).
pub fn reference(pos: &[[f64; 3]], q: &[f64], lbox: [f64; 3], gamma: f64, sigma: f64, slab: Option<f64>) -> EwaldResult {
    let m = pos.len();
    let l = [lbox[0], lbox[1], slab.unwrap_or(lbox[2])];
    let v = l[0] * l[1] * l[2];
    let k_cut = (27.6f64).sqrt() / sigma; // exp(-k^2 sigma^2) < 1e-12
    let nmax = [0, 1, 2].map(|d| (k_cut * l[d] / (2.0 * PI)).ceil() as i64);
    // half space of k vectors
    let mut ks: Vec<[f64; 3]> = Vec::new();
    for nx in 0..=nmax[0] {
        for ny in -nmax[1]..=nmax[1] {
            for nz in -nmax[2]..=nmax[2] {
                if nx == 0 && (ny < 0 || (ny == 0 && nz <= 0)) {
                    continue;
                }
                let k = [2.0 * PI * nx as f64 / l[0], 2.0 * PI * ny as f64 / l[1], 2.0 * PI * nz as f64 / l[2]];
                if k[0] * k[0] + k[1] * k[1] + k[2] * k[2] <= k_cut * k_cut {
                    ks.push(k);
                }
            }
        }
    }
    let pref = 4.0 * PI * gamma / v; // 2 * (2 pi Gamma / V) for the half space
    let zero = || (0.0f64, vec![[0.0f64; 3]; m], [0.0f64; 3], vec![(0.0f64, 0.0f64); m]);
    let (energy, mut forces, mut virial, _) = ks
        .par_iter()
        .fold(zero, |(mut e, mut f, mut w, mut cs), k| {
            let (mut sr, mut si) = (0.0, 0.0);
            for j in 0..m {
                let th = k[0] * pos[j][0] + k[1] * pos[j][1] + k[2] * pos[j][2];
                let (s, c) = th.sin_cos();
                cs[j] = (c, s);
                sr += q[j] * c;
                si += q[j] * s;
            }
            let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            let a = pref * (-k2 * sigma * sigma).exp() / k2;
            let ek = a * (sr * sr + si * si);
            e += ek;
            let g = 2.0 * (1.0 / k2 + sigma * sigma);
            for d in 0..3 {
                w[d] += ek * (1.0 - g * k[d] * k[d]);
            }
            for j in 0..m {
                // Im(conj(S) exp(i k r_j))
                let im = sr * cs[j].1 - si * cs[j].0;
                let c = 2.0 * a * q[j] * im;
                f[j][0] += c * k[0];
                f[j][1] += c * k[1];
                f[j][2] += c * k[2];
            }
            (e, f, w, cs)
        })
        .reduce(zero, |(e1, mut f1, mut w1, cs), (e2, f2, w2, _)| {
            for j in 0..m {
                for d in 0..3 {
                    f1[j][d] += f2[j][d];
                }
            }
            for d in 0..3 {
                w1[d] += w2[d];
            }
            (e1 + e2, f1, w1, cs)
        });
    let mut energy = energy;
    let qt: f64 = q.iter().sum();
    match slab {
        None => {
            // neutralising background of a net charge
            let eb = background_energy(qt, gamma, sigma, v);
            energy += eb;
            for w in &mut virial {
                *w += eb;
            }
        }
        Some(_) => {
            let mz: f64 = (0..m).map(|j| q[j] * pos[j][2]).sum();
            let qz2: f64 = (0..m).map(|j| q[j] * pos[j][2] * pos[j][2]).sum();
            energy += 0.5 * pref * (mz * mz - qt * qz2 - qt * qt * lbox[2] * lbox[2] / 12.0);
            for j in 0..m {
                forces[j][2] -= pref * q[j] * (mz - qt * pos[j][2]);
            }
        }
    }
    EwaldResult { energy, forces, virial }
}

/// Energy of the clouds in the uniform neutralising background (3D periodic, net charge `qt`);
/// it scales with 1 / V, so the same value is its contribution to every W_aa.
pub fn background_energy(qt: f64, gamma: f64, sigma: f64, volume: f64) -> f64 {
    -2.0 * PI * gamma * sigma * sigma * qt * qt / volume
}

/// Cardinal B-spline M_n(u), support 0 < u < n.
pub fn bspline(n: usize, u: f64) -> f64 {
    if n == 2 {
        return (1.0 - (u - 1.0).abs()).max(0.0);
    }
    let d = (n - 1) as f64;
    u / d * bspline(n - 1, u) + (n as f64 - u) / d * bspline(n - 1, u - 1.0)
}

/// |b(m)|^2 of smooth particle mesh Ewald (Essmann et al. 1995, eq. 4.4) for a mesh of `k`
/// points and B-splines of even order.
pub fn bspline_moduli(k: usize, order: usize) -> Vec<f32> {
    assert!(order % 2 == 0, "even B-spline order required");
    let mv: Vec<f64> = (0..order - 1).map(|j| bspline(order, (j + 1) as f64)).collect();
    (0..k)
        .map(|m| {
            let (mut re, mut im) = (0.0, 0.0);
            for (j, &w) in mv.iter().enumerate() {
                let th = 2.0 * PI * (m * j) as f64 / k as f64;
                re += w * th.cos();
                im += w * th.sin();
            }
            (1.0 / (re * re + im * im)) as f32
        })
        .collect()
}

/// Smallest size >= n with only the prime factors 2, 3, 5 and 7 (fast FFT sizes), even.
pub fn nice_size(n: usize) -> usize {
    let mut k = n.max(8);
    loop {
        let mut r = k;
        for p in [2, 3, 5, 7] {
            while r % p == 0 {
                r /= p;
            }
        }
        if r == 1 && k % 2 == 0 {
            return k;
        }
        k += 1;
    }
}

/// Mesh for a box (z already extended for a slab) with spacing <= h_max.
pub fn mesh_dims(lbox: [f64; 3], h_max: f64) -> [usize; 3] {
    lbox.map(|l| nice_size((l / h_max).ceil() as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn water_constants() {
        assert!((water_permittivity(298.15) - 78.30).abs() < 0.05);
        assert!((water_permittivity(310.15) - 74.15).abs() < 0.05);
        assert!((bjerrum_length(298.15) - 7.157).abs() < 0.01);
        assert!((bjerrum_length(310.15) - 7.266).abs() < 0.01);
    }

    #[test]
    fn error_function() {
        for (x, v) in [(0.1, 0.112462916018285), (0.5, 0.520499877813047), (1.0, 0.842700792949715), (2.0, 0.995322265018953), (3.0, 0.999977909503001)] {
            assert!((erf(x) - v).abs() < 1e-13, "erf({x})");
            assert!((erfc(x) - (1.0 - v)).abs() < 1e-13, "erfc({x})");
        }
    }

    /// Rock-salt lattice: the reciprocal sum plus the short-ranged real-space remainder minus
    /// the self energy must give the Madelung constant of point charges.
    #[test]
    fn madelung_constant() {
        let n = 4usize; // ions per edge, nearest-neighbour distance 1
        let (mut pos, mut q) = (Vec::new(), Vec::new());
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    pos.push([x as f64, y as f64, z as f64]);
                    q.push(if (x + y + z) % 2 == 0 { 1.0 } else { -1.0 });
                }
            }
        }
        let l = n as f64;
        let sigma = 0.25; // alpha = 2
        let alpha = 1.0 / (2.0 * sigma);
        let r = reference(&pos, &q, [l; 3], 1.0, sigma, None);
        let mut real = 0.0;
        let m = pos.len();
        for i in 0..m {
            for j in 0..m {
                for sx in -1..=1 {
                    for sy in -1..=1 {
                        for sz in -1..=1 {
                            let d = [pos[i][0] - pos[j][0] + sx as f64 * l, pos[i][1] - pos[j][1] + sy as f64 * l, pos[i][2] - pos[j][2] + sz as f64 * l];
                            let rr = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                            if rr > 1e-9 && rr < l {
                                real += 0.5 * q[i] * q[j] * erfc(alpha * rr) / rr;
                            }
                        }
                    }
                }
            }
        }
        let e_self = alpha / PI.sqrt() * m as f64;
        let per_ion = (r.energy + real - e_self) / m as f64;
        assert!((per_ion + 1.747_564_6 / 2.0).abs() < 1e-6, "Madelung energy per ion {per_ion}");
        // forces vanish by symmetry
        assert!(r.forces.iter().all(|f| f.iter().all(|c| c.abs() < 1e-9)));
    }

    fn random_charges(m: usize, l: [f64; 3], net: f64, seed: u64) -> (Vec<[f64; 3]>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let pos: Vec<[f64; 3]> = (0..m).map(|_| [rng.range(0.0, l[0]), rng.range(0.0, l[1]), rng.range(0.0, l[2])]).collect();
        let mut q: Vec<f64> = (0..m).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        q[0] += net;
        (pos, q)
    }

    /// Forces and virial against numerical derivatives of the energy.
    #[test]
    fn forces_and_virial_are_derivatives() {
        let l = [6.0, 7.0, 5.0];
        let (pos, q) = random_charges(24, l, 3.0, 7);
        let (g, s) = (1.3, 0.5);
        let r = reference(&pos, &q, l, g, s, None);
        let h = 1e-5;
        for (i, d) in [(0usize, 0usize), (5, 1), (11, 2)] {
            let mut p = pos.clone();
            p[i][d] += h;
            let ep = reference(&p, &q, l, g, s, None).energy;
            p[i][d] -= 2.0 * h;
            let em = reference(&p, &q, l, g, s, None).energy;
            let f = -(ep - em) / (2.0 * h);
            assert!((f - r.forces[i][d]).abs() < 1e-6, "force {i},{d}: {f} vs {}", r.forces[i][d]);
        }
        for d in 0..3 {
            let scaled = |e: f64| {
                let mut ll = l;
                ll[d] *= 1.0 + e;
                let p: Vec<[f64; 3]> = pos.iter().map(|x| { let mut y = *x; y[d] *= 1.0 + e; y }).collect();
                reference(&p, &q, ll, g, s, None).energy
            };
            let w = -(scaled(h) - scaled(-h)) / (2.0 * h);
            assert!((w - r.virial[d]).abs() < 1e-5, "virial {d}: {w} vs {}", r.virial[d]);
        }
    }

    /// The periodic sum is the sum of the pair energies erf(r / 2 sigma) / r: in a large box a
    /// neutral pair must have the energy of the isolated pair plus the two self energies.
    #[test]
    fn isolated_pair_limit() {
        let ew = GaussEwald { gamma: 1.0, sigma: 0.5, h_max: 0.5 };
        let l = [40.0; 3];
        for r in [0.0, 0.4, 1.0, 2.5] {
            let pos = vec![[20.0, 20.0, 20.0], [20.0 + r, 20.0, 20.0]];
            let e = reference(&pos, &[1.0, -1.0], l, 1.0, 0.5, None).energy;
            let want = 2.0 * 0.5 * ew.pair_energy(0.0) - ew.pair_energy(r);
            // periodic images of a dipole: of the order p^2 / L^3
            assert!((e - want).abs() < 3e-4, "r = {r}: {e} vs {want}");
        }
    }

    /// Slab geometry: far above a neutral, laterally periodic layer without net dipole the
    /// field vanishes; with the correction the result does not depend on the empty height.
    #[test]
    fn slab_is_independent_of_the_gap() {
        let l = [6.0, 6.0, 4.0];
        let (pos, q) = random_charges(16, l, 1.0, 3);
        let a = reference(&pos, &q, l, 1.0, 0.5, Some(16.0));
        let b = reference(&pos, &q, l, 1.0, 0.5, Some(28.0));
        for i in 0..pos.len() {
            for d in 0..3 {
                assert!((a.forces[i][d] - b.forces[i][d]).abs() < 2e-4, "{i},{d}: {} vs {}", a.forces[i][d], b.forces[i][d]);
            }
        }
    }

    #[test]
    fn mesh_sizes() {
        assert_eq!(nice_size(85), 90);
        assert_eq!(nice_size(64), 64);
        assert_eq!(nice_size(97), 98);
        assert_eq!(mesh_dims([42.2, 42.2, 42.2], 0.5), [90, 90, 90]);
        let b = bspline_moduli(32, 6);
        assert!((b[0] - 1.0).abs() < 1e-5 && b.iter().all(|&x| x >= 1.0 - 1e-5 && x.is_finite()));
    }
}
