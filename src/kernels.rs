//! Force kernels.
//!
//! Particles are kept sorted by linked cell (cell edge >= r_c), so the 27-cell
//! stencil of a cell consists of 9 rows of 3 cells that are *contiguous* in memory
//! (only split in two where a row wraps around the periodic x boundary). Each particle
//! computes the full sum over its neighbours ("full shell", every pair is evaluated
//! twice). This avoids any write conflicts between threads, and the symmetric
//! counter-based random numbers make both evaluations of a pair consistent.
//!
//! Two implementations of the DPD pair force exist: a portable scalar one and an
//! AVX2/FMA one that processes 8 neighbour candidates per instruction (a_ij lookups via
//! in-register permutes, the pair hash RNG in integer SIMD).

use crate::forcefield::MAX_TYPES;
use crate::rng::{SQRT3, lowbias32};

/// Everything the pair kernel reads. Raw pointers because the kernel runs on many
/// threads simultaneously on shared, read-only data.
#[derive(Clone, Copy)]
pub struct PairCtx {
    pub x: *const f32,
    pub y: *const f32,
    pub z: *const f32,
    /// Velocities entering the dissipative force (GW predicted velocities).
    pub vx: *const f32,
    pub vy: *const f32,
    pub vz: *const f32,
    pub t: *const i32,
    pub id: *const u32,
    pub cell_start: *const u32,
    pub nc: [usize; 3],
    pub l: [f32; 3],
    pub a: [[f32; MAX_TYPES]; MAX_TYPES],
    pub gamma: f32,
    /// sigma / sqrt(dt)
    pub sig_dt: f32,
    /// per-step key of the pair random numbers
    pub key: u32,
}
unsafe impl Send for PairCtx {}
unsafe impl Sync for PairCtx {}

/// Bonded (harmonic spring) data, indexed by particle id.
#[derive(Clone, Copy)]
pub struct BondCtx {
    pub bond_start: *const u32,
    pub partner: *const u32,
    pub idx_of: *const u32,
    /// Rest length and spring constant per CSR entry (r0 = 0: zero-length spring).
    pub r0: *const f32,
    pub k: *const f32,
}
unsafe impl Send for BondCtx {}
unsafe impl Sync for BondCtx {}

/// A contiguous run of neighbour candidates plus the periodic image shift that has
/// to be *added* to their coordinates.
#[derive(Clone, Copy, Default, Debug)]
pub struct Run {
    pub j0: u32,
    pub j1: u32,
    pub s: [f32; 3],
}

#[inline(always)]
fn wrap_cell(c: isize, n: usize, l: f32) -> (usize, f32) {
    if c < 0 {
        (n - 1, -l)
    } else if c >= n as isize {
        (0, l)
    } else {
        (c as usize, 0.0)
    }
}

/// The (at most 18) runs that make up the 27-cell stencil of cell `c`.
#[inline]
pub fn stencil_runs(ctx: &PairCtx, c: usize, out: &mut [Run; 18]) -> usize {
    let [nx, ny, nz] = ctx.nc;
    let cx = c % nx;
    let cy = (c / nx) % ny;
    let cz = c / (nx * ny);
    let cs = |cell: usize| unsafe { *ctx.cell_start.add(cell) };
    let mut k = 0;
    for dz in [-1isize, 0, 1] {
        let (zz, sz) = wrap_cell(cz as isize + dz, nz, ctx.l[2]);
        for dy in [-1isize, 0, 1] {
            let (yy, sy) = wrap_cell(cy as isize + dy, ny, ctx.l[1]);
            let row = (zz * ny + yy) * nx;
            if cx == 0 {
                out[k] = Run { j0: cs(row + nx - 1), j1: cs(row + nx), s: [-ctx.l[0], sy, sz] };
                out[k + 1] = Run { j0: cs(row), j1: cs(row + 2), s: [0.0, sy, sz] };
                k += 2;
            } else if cx == nx - 1 {
                out[k] = Run { j0: cs(row + nx - 2), j1: cs(row + nx), s: [0.0, sy, sz] };
                out[k + 1] = Run { j0: cs(row), j1: cs(row + 1), s: [ctx.l[0], sy, sz] };
                k += 2;
            } else {
                out[k] = Run { j0: cs(row + cx - 1), j1: cs(row + cx + 2), s: [0.0, sy, sz] };
                k += 1;
            }
        }
    }
    k
}

/// Scalar reference implementation of the DPD pair force on particle `i`
/// (conservative + dissipative + random).
///
/// # Safety
/// `ctx` must point to valid, sorted particle data and `runs` must be the stencil of
/// the cell of `i`.
#[inline]
pub unsafe fn pair_force_scalar(ctx: &PairCtx, i: usize, runs: &[Run]) -> [f32; 3] {
    unsafe {
        let (xi, yi, zi) = (*ctx.x.add(i), *ctx.y.add(i), *ctx.z.add(i));
        let (vxi, vyi, vzi) = (*ctx.vx.add(i), *ctx.vy.add(i), *ctx.vz.add(i));
        let ti = *ctx.t.add(i) as usize;
        let idi = *ctx.id.add(i);
        let arow = &ctx.a[ti];
        let mut f = [0f32; 3];
        for r in runs {
            let (xs, ys, zs) = (xi - r.s[0], yi - r.s[1], zi - r.s[2]);
            for j in r.j0 as usize..r.j1 as usize {
                let dx = xs - *ctx.x.add(j);
                let dy = ys - *ctx.y.add(j);
                let dz = zs - *ctx.z.add(j);
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 >= 1.0 || r2 <= 1e-10 {
                    continue;
                }
                let inv = 1.0 / r2.sqrt();
                let w = 1.0 - r2 * inv;
                let a = arow[*ctx.t.add(j) as usize];
                let rv = (dx * (vxi - *ctx.vx.add(j)) + dy * (vyi - *ctx.vy.add(j)) + dz * (vzi - *ctx.vz.add(j))) * inv;
                let idj = *ctx.id.add(j);
                let (lo, hi) = if idi < idj { (idi, idj) } else { (idj, idi) };
                let h = lowbias32(lowbias32(lo ^ ctx.key) ^ hi);
                let zeta = (h >> 8) as f32 * (2.0 * SQRT3 / 16_777_216.0) - SQRT3;
                let fs = w * (a - ctx.gamma * w * rv + ctx.sig_dt * zeta) * inv;
                f[0] += fs * dx;
                f[1] += fs * dy;
                f[2] += fs * dz;
            }
        }
        f
    }
}

/// a_ij of 8 neighbours via in-register table lookup: row `row` of the padded
/// a-table, neighbour types `tj`, type bits 3 / 4 in the sign bits of `b3` / `b4`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn a_lookup<const WIDE: bool>(
    row: *const f32,
    tj: std::arch::x86_64::__m256i,
    b3: std::arch::x86_64::__m256,
    b4: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        let lo = _mm256_blendv_ps(
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(row), tj),
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(row.add(8)), tj),
            b3,
        );
        if !WIDE {
            return lo;
        }
        let hi = _mm256_blendv_ps(
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(row.add(16)), tj),
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(row.add(24)), tj),
            b3,
        );
        _mm256_blendv_ps(lo, hi, b4)
    }
}

/// Cell-blocked AVX2 kernel: all particles `i0..i1` of one cell against the cell's
/// stencil. Each 8-wide neighbour vector is loaded once and reused for every particle
/// of the cell; consecutive inner iterations are independent (different `i`), which
/// lets the out-of-order core overlap the long hash/rsqrt dependency chains.
/// Writes the summed pair forces to `out[0..i1-i0]`.
///
/// # Safety
/// Requires AVX2 and FMA; arrays padded by >= 8; `i1 - i0 <= out.len()`.
/// `WIDE = false` for up to 16 fragment types (two in-register permutes per lookup),
/// `true` for up to 32 (four permutes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn cell_forces_avx2<const WIDE: bool>(ctx: &PairCtx, i0: usize, i1: usize, runs: &[Run], out: &mut [[f32; 3]]) {
    use std::arch::x86_64::*;
    const MAXB: usize = 24;
    unsafe {
        let ni = i1 - i0;
        if ni > MAXB {
            // very dense cell (rare): process in blocks
            let mut s = i0;
            while s < i1 {
                let e = (s + MAXB).min(i1);
                cell_forces_avx2::<WIDE>(ctx, s, e, runs, &mut out[s - i0..e - i0]);
                s = e;
            }
            return;
        }
        let one = _mm256_set1_ps(1.0);
        let tiny = _mm256_set1_ps(1e-10);
        let half = _mm256_set1_ps(0.5);
        let three_half = _mm256_set1_ps(1.5);
        let gamma = _mm256_set1_ps(ctx.gamma);
        let sigdt = _mm256_set1_ps(ctx.sig_dt);
        let zscale = _mm256_set1_ps(2.0 * SQRT3 / 16_777_216.0);
        let zoff = _mm256_set1_ps(SQRT3);
        let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let key = _mm256_set1_epi32(ctx.key as i32);
        let m1 = _mm256_set1_epi32(0x7feb_352d);
        let m2 = _mm256_set1_epi32(0x846c_a68bu32 as i32);
        let mut acc = [_mm256_setzero_ps(); 3 * MAXB];

        #[inline(always)]
        unsafe fn mix(x: __m256i, m1: __m256i, m2: __m256i) -> __m256i {
            unsafe {
                let x = _mm256_xor_si256(x, _mm256_srli_epi32::<16>(x));
                let x = _mm256_mullo_epi32(x, m1);
                let x = _mm256_xor_si256(x, _mm256_srli_epi32::<15>(x));
                let x = _mm256_mullo_epi32(x, m2);
                _mm256_xor_si256(x, _mm256_srli_epi32::<16>(x))
            }
        }

        for r in runs {
            let j1 = r.j1 as usize;
            let mut jb = r.j0 as usize;
            while jb < j1 {
                let valid = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32((j1 - jb) as i32), lane));
                // neighbour vector, shifted into the image of the central cell
                let xj = _mm256_add_ps(_mm256_loadu_ps(ctx.x.add(jb)), _mm256_set1_ps(r.s[0]));
                let yj = _mm256_add_ps(_mm256_loadu_ps(ctx.y.add(jb)), _mm256_set1_ps(r.s[1]));
                let zj = _mm256_add_ps(_mm256_loadu_ps(ctx.z.add(jb)), _mm256_set1_ps(r.s[2]));
                let vxj = _mm256_loadu_ps(ctx.vx.add(jb));
                let vyj = _mm256_loadu_ps(ctx.vy.add(jb));
                let vzj = _mm256_loadu_ps(ctx.vz.add(jb));
                let tj = _mm256_loadu_si256(ctx.t.add(jb) as *const __m256i);
                // type bits 3 and 4 moved into the sign bit (blendv selector)
                let b3 = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(tj));
                let b4 = _mm256_castsi256_ps(_mm256_slli_epi32::<27>(tj));
                let idj = _mm256_loadu_si256(ctx.id.add(jb) as *const __m256i);
                for ii in 0..ni {
                    let i = i0 + ii;
                    let dx = _mm256_sub_ps(_mm256_broadcast_ss(&*ctx.x.add(i)), xj);
                    let dy = _mm256_sub_ps(_mm256_broadcast_ss(&*ctx.y.add(i)), yj);
                    let dz = _mm256_sub_ps(_mm256_broadcast_ss(&*ctx.z.add(i)), zj);
                    let r2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
                    let m = _mm256_and_ps(
                        _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(r2, one), _mm256_cmp_ps::<_CMP_GT_OQ>(r2, tiny)),
                        valid,
                    );
                    if _mm256_movemask_ps(m) == 0 {
                        continue;
                    }
                    let y0 = _mm256_rsqrt_ps(r2);
                    let inv = _mm256_mul_ps(y0, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_mul_ps(half, r2), y0), y0, three_half));
                    let w = _mm256_fnmadd_ps(r2, inv, one);
                    let ti = *ctx.t.add(i) as usize;
                    let a = a_lookup::<WIDE>(ctx.a[ti].as_ptr(), tj, b3, b4);
                    let dvx = _mm256_sub_ps(_mm256_broadcast_ss(&*ctx.vx.add(i)), vxj);
                    let dvy = _mm256_sub_ps(_mm256_broadcast_ss(&*ctx.vy.add(i)), vyj);
                    let dvz = _mm256_sub_ps(_mm256_broadcast_ss(&*ctx.vz.add(i)), vzj);
                    let rv = _mm256_mul_ps(_mm256_fmadd_ps(dz, dvz, _mm256_fmadd_ps(dy, dvy, _mm256_mul_ps(dx, dvx))), inv);
                    let idi = _mm256_set1_epi32(*ctx.id.add(i) as i32);
                    let lo = _mm256_min_epu32(idi, idj);
                    let hi = _mm256_max_epu32(idi, idj);
                    let h = mix(_mm256_xor_si256(mix(_mm256_xor_si256(lo, key), m1, m2), hi), m1, m2);
                    let zeta = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<8>(h)), zscale, zoff);
                    let t1 = _mm256_fmadd_ps(sigdt, zeta, a);
                    let t2 = _mm256_fnmadd_ps(_mm256_mul_ps(gamma, w), rv, t1);
                    let fs = _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(w, t2), inv), m);
                    let k = 3 * ii;
                    acc[k] = _mm256_fmadd_ps(fs, dx, acc[k]);
                    acc[k + 1] = _mm256_fmadd_ps(fs, dy, acc[k + 1]);
                    acc[k + 2] = _mm256_fmadd_ps(fs, dz, acc[k + 2]);
                }
                jb += 8;
            }
        }

        #[inline(always)]
        unsafe fn hsum(v: __m256) -> f32 {
            unsafe {
                let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
                let sh = _mm_movehdup_ps(s);
                let s2 = _mm_add_ps(s, sh);
                let s3 = _mm_movehl_ps(sh, s2);
                _mm_cvtss_f32(_mm_add_ss(s2, s3))
            }
        }
        for ii in 0..ni {
            out[ii] = [hsum(acc[3 * ii]), hsum(acc[3 * ii + 1]), hsum(acc[3 * ii + 2])];
        }
    }
}

/// Harmonic bond force on particle `i` (sorted index) from all its bond partners.
///
/// # Safety
/// Valid contexts, `i < n`.
#[inline]
pub unsafe fn bond_force(pc: &PairCtx, bc: &BondCtx, i: usize) -> [f32; 3] {
    unsafe {
        let p = *pc.id.add(i) as usize;
        let b0 = *bc.bond_start.add(p) as usize;
        let b1 = *bc.bond_start.add(p + 1) as usize;
        let mut f = [0f32; 3];
        if b0 == b1 {
            return f;
        }
        let (xi, yi, zi) = (*pc.x.add(i), *pc.y.add(i), *pc.z.add(i));
        let [lx, ly, lz] = pc.l;
        for b in b0..b1 {
            let q = *bc.partner.add(b) as usize;
            let j = *bc.idx_of.add(q) as usize;
            let mut dx = xi - *pc.x.add(j);
            let mut dy = yi - *pc.y.add(j);
            let mut dz = zi - *pc.z.add(j);
            dx -= lx * (dx / lx).round();
            dy -= ly * (dy / ly).round();
            dz -= lz * (dz / lz).round();
            let (r0, k) = (*bc.r0.add(b), *bc.k.add(b));
            let fs = if r0 == 0.0 {
                -k
            } else {
                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                -k * (r - r0) / r
            };
            f[0] += fs * dx;
            f[1] += fs * dy;
            f[2] += fs * dz;
        }
        f
    }
}

/// Diagonal of the conservative pair and bond virial tensor of particle `i`,
/// sum_j r_ij,a F_ij,a for a = x, y, z (pairs counted once per particle, the caller
/// halves). Returns [W_c,xx, W_c,yy, W_c,zz, W_b,xx, W_b,yy, W_b,zz].
///
/// # Safety
/// See [`pair_force_scalar`].
pub unsafe fn virial_diag(ctx: &PairCtx, bc: &BondCtx, i: usize, runs: &[Run]) -> [f64; 6] {
    unsafe {
        let (xi, yi, zi) = (*ctx.x.add(i), *ctx.y.add(i), *ctx.z.add(i));
        let ti = *ctx.t.add(i) as usize;
        let mut w = [0f32; 6];
        for r in runs {
            let (xs, ys, zs) = (xi - r.s[0], yi - r.s[1], zi - r.s[2]);
            for j in r.j0 as usize..r.j1 as usize {
                let dx = xs - *ctx.x.add(j);
                let dy = ys - *ctx.y.add(j);
                let dz = zs - *ctx.z.add(j);
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 >= 1.0 || r2 < 1e-10 {
                    continue;
                }
                let inv = 1.0 / r2.sqrt();
                let f = ctx.a[ti][*ctx.t.add(j) as usize] * (1.0 - r2 * inv) * inv;
                w[0] += f * dx * dx;
                w[1] += f * dy * dy;
                w[2] += f * dz * dz;
            }
        }
        let p = *ctx.id.add(i) as usize;
        let b0 = *bc.bond_start.add(p) as usize;
        let b1 = *bc.bond_start.add(p + 1) as usize;
        let [lx, ly, lz] = ctx.l;
        for b in b0..b1 {
            let j = *bc.idx_of.add(*bc.partner.add(b) as usize) as usize;
            let mut dx = xi - *ctx.x.add(j);
            let mut dy = yi - *ctx.y.add(j);
            let mut dz = zi - *ctx.z.add(j);
            dx -= lx * (dx / lx).round();
            dy -= ly * (dy / ly).round();
            dz -= lz * (dz / lz).round();
            let (r0, k) = (*bc.r0.add(b), *bc.k.add(b));
            let fs = if r0 == 0.0 {
                -k
            } else {
                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                -k * (r - r0) / r
            };
            w[3] += fs * dx * dx;
            w[4] += fs * dy * dy;
            w[5] += fs * dz * dz;
        }
        w.map(|v| v as f64)
    }
}

/// Conservative energy and virial contributions of particle `i` (pairs counted
/// once per particle, i.e. caller has to halve the sums).
///
/// Returns (U_conservative, W_conservative, U_bond, W_bond).
///
/// # Safety
/// See [`pair_force_scalar`].
pub unsafe fn energy_virial(ctx: &PairCtx, bc: &BondCtx, i: usize, runs: &[Run]) -> [f64; 4] {
    unsafe {
        let (xi, yi, zi) = (*ctx.x.add(i), *ctx.y.add(i), *ctx.z.add(i));
        let ti = *ctx.t.add(i) as usize;
        let mut uc = 0f64;
        let mut wc = 0f64;
        for r in runs {
            let (xs, ys, zs) = (xi - r.s[0], yi - r.s[1], zi - r.s[2]);
            for j in r.j0 as usize..r.j1 as usize {
                let dx = xs - *ctx.x.add(j);
                let dy = ys - *ctx.y.add(j);
                let dz = zs - *ctx.z.add(j);
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 >= 1.0 || j == i {
                    continue;
                }
                let rr = r2.sqrt();
                let w = 1.0 - rr;
                let a = ctx.a[ti][*ctx.t.add(j) as usize];
                uc += (0.5 * a * w * w) as f64;
                wc += (a * w * rr) as f64;
            }
        }
        let p = *ctx.id.add(i) as usize;
        let b0 = *bc.bond_start.add(p) as usize;
        let b1 = *bc.bond_start.add(p + 1) as usize;
        let mut ub = 0f64;
        let mut wb = 0f64;
        let [lx, ly, lz] = ctx.l;
        for b in b0..b1 {
            let j = *bc.idx_of.add(*bc.partner.add(b) as usize) as usize;
            let mut dx = xi - *ctx.x.add(j);
            let mut dy = yi - *ctx.y.add(j);
            let mut dz = zi - *ctx.z.add(j);
            dx -= lx * (dx / lx).round();
            dy -= ly * (dy / ly).round();
            dz -= lz * (dz / lz).round();
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let k = *bc.k.add(b);
            let e = r - *bc.r0.add(b);
            ub += (0.5 * k * e * e) as f64;
            wb += (-k * e * r) as f64;
        }
        [uc, wc, ub, wb]
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// AVX2 cell kernel (16- and 32-type lookup) against the scalar reference.
    #[test]
    fn avx2_matches_scalar_up_to_32_types() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        for (ntypes, wide) in [(16usize, false), (32, true)] {
            let mut rng = Rng::new(7 + ntypes as u64);
            let n = 40usize;
            let pad = n + 8;
            let mut x = vec![0f32; pad];
            let mut y = vec![0f32; pad];
            let mut z = vec![0f32; pad];
            let mut vx = vec![0f32; pad];
            let mut vy = vec![0f32; pad];
            let mut vz = vec![0f32; pad];
            let mut t = vec![0i32; pad];
            let mut id = vec![0u32; pad];
            for i in 0..n {
                x[i] = rng.range(0.0, 1.2) as f32;
                y[i] = rng.range(0.0, 1.2) as f32;
                z[i] = rng.range(0.0, 1.2) as f32;
                vx[i] = rng.normal() as f32;
                vy[i] = rng.normal() as f32;
                vz[i] = rng.normal() as f32;
                t[i] = (rng.next_u64() % ntypes as u64) as i32;
                id[i] = i as u32 * 3 + 1;
            }
            let mut a = [[0f32; MAX_TYPES]; MAX_TYPES];
            for i in 0..ntypes {
                for j in 0..=i {
                    let v = rng.range(1.0, 60.0) as f32;
                    a[i][j] = v;
                    a[j][i] = v;
                }
            }
            let start = [0u32, n as u32];
            let ctx = PairCtx {
                x: x.as_ptr(),
                y: y.as_ptr(),
                z: z.as_ptr(),
                vx: vx.as_ptr(),
                vy: vy.as_ptr(),
                vz: vz.as_ptr(),
                t: t.as_ptr(),
                id: id.as_ptr(),
                cell_start: start.as_ptr(),
                nc: [1, 1, 1],
                l: [100.0; 3],
                a,
                gamma: 4.5,
                sig_dt: 15.0,
                key: 12345,
            };
            let runs = [Run { j0: 0, j1: n as u32, s: [0.0; 3] }];
            let mut out = vec![[0f32; 3]; n];
            unsafe {
                if wide {
                    cell_forces_avx2::<true>(&ctx, 0, n, &runs, &mut out);
                } else {
                    cell_forces_avx2::<false>(&ctx, 0, n, &runs, &mut out);
                }
            }
            for i in 0..n {
                let f = unsafe { pair_force_scalar(&ctx, i, &runs) };
                for d in 0..3 {
                    let tol = 2e-4 * (1.0 + f[d].abs());
                    assert!((f[d] - out[i][d]).abs() < tol, "ntypes {ntypes} i {i} d {d}: scalar {} avx2 {}", f[d], out[i][d]);
                }
            }
        }
    }
}
