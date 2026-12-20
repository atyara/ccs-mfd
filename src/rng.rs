//! Random numbers.
//!
//! * The pairwise random force of DPD needs a random variable `zeta_ij` that is
//!   *symmetric* (`zeta_ij == zeta_ji`) so that momentum is conserved. Instead of a
//!   stateful generator we use a counter-based hash of `(step, min(id), max(id))`.
//!   This makes the force kernel embarrassingly parallel (both partners of a pair can
//!   evaluate the same random number independently, on any thread, in any order).
//!   The pair noise is reproducible for a given seed. Atomic floating-point sums
//!   on the GPU can still change the trajectory between runs.
//! * A small xoshiro256** generator is used for set-up work (start geometries,
//!   initial velocities).

/// 32-bit integer finalizer with very low bias ("lowbias32", C. Wellons).
#[inline(always)]
pub fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline(always)]
pub fn splitmix64(z: u64) -> u64 {
    let mut z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Per-time-step key of the pair random numbers.
#[inline]
pub fn step_key(seed: u64, step: u64) -> u32 {
    let s = splitmix64(seed ^ splitmix64(step.wrapping_add(0x1234_5678)));
    (s ^ (s >> 32)) as u32
}

pub const SQRT3: f32 = 1.732_050_8;

/// Symmetric uniform random number with zero mean and unit variance
/// (`sqrt(3) * U(-1,1)`), keyed by the step key and the (ordered) particle ids.
#[inline(always)]
pub fn pair_zeta(key: u32, id_a: u32, id_b: u32) -> f32 {
    let (lo, hi) = if id_a < id_b { (id_a, id_b) } else { (id_b, id_a) };
    let h = lowbias32(lowbias32(lo ^ key) ^ hi);
    (h >> 8) as f32 * (2.0 * SQRT3 / 16_777_216.0) - SQRT3
}

/// xoshiro256** – fast, high quality generator for set-up work.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in s.iter_mut() {
            z = splitmix64(z);
            *v = z;
        }
        Rng { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1).
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Uniform in [lo, hi).
    #[inline]
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        loop {
            let u1 = self.uniform();
            if u1 > 1e-300 {
                let u2 = self.uniform();
                return (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            }
        }
    }

    /// Random unit vector.
    pub fn unit_vector(&mut self) -> [f64; 3] {
        let z = self.range(-1.0, 1.0);
        let phi = self.range(0.0, std::f64::consts::TAU);
        let s = (1.0 - z * z).max(0.0).sqrt();
        [s * phi.cos(), s * phi.sin(), z]
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_zeta_is_symmetric_and_unit_variance() {
        let key = step_key(42, 7);
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let n = 2_000_000u32;
        for i in 0..n {
            let a = i.wrapping_mul(2_654_435_761) % 300_000;
            let b = (i ^ 0x5bd1e995) % 300_000;
            let z1 = pair_zeta(key, a, b);
            let z2 = pair_zeta(key, b, a);
            assert_eq!(z1, z2);
            sum += z1 as f64;
            sum2 += (z1 as f64) * (z1 as f64);
        }
        let mean = sum / n as f64;
        let var = sum2 / n as f64 - mean * mean;
        assert!(mean.abs() < 3e-3, "mean {mean}");
        assert!((var - 1.0).abs() < 3e-3, "var {var}");
    }

    #[test]
    fn successive_steps_uncorrelated() {
        let mut c = 0.0f64;
        let n = 500_000u32;
        let k1 = step_key(1, 100);
        let k2 = step_key(1, 101);
        for i in 0..n {
            c += (pair_zeta(k1, i, i + 17) * pair_zeta(k2, i, i + 17)) as f64;
        }
        assert!((c / n as f64).abs() < 5e-3);
    }
}
