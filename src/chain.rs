//! Bonded terms of chains beyond the harmonic bond (trial of 2026-12-18, `mfd --chains` with
//! `bend` lines and `mfd --exclude`): none of them is active unless asked for.
//!
//! * Excluded pairs. Two beads that are bonded (1-2) or bonded to the same bead (1-3) sit at
//!   0.4 to 0.9 r_c from each other when the bond has the length of the real chain. The soft
//!   repulsion a_ij (1 - r) between them then has no physical meaning: the bonded terms
//!   describe the pair. For a flagged pair the conservative repulsion is taken out again
//!   (the thermostat forces of the pair stay).
//! * Bending term. A potential U(cos theta) of the angle theta at the middle bead of a bonded
//!   triple, given as a table on a uniform grid of cos theta from -1 (straight) to 1. The
//!   force is the linear interpolation of dU / dcos theta between the nodes and the energy its
//!   exact integral, so that energy and force agree.
//!
//! [`evaluate`] is the reference in double precision. The CPU engine uses it directly, the GPU
//! engine has the kernel `chain_forces` (`mfd chaincheck` compares the two).

use crate::system::Topology;

/// Nodes of a bending table (cos theta = -1 + 2 k / (ANGLE_NT - 1)).
pub const ANGLE_NT: usize = 129;
/// Length of one table: dU / dcos theta at the nodes, then U at the nodes.
pub const ANGLE_TAB: usize = 2 * ANGLE_NT;

/// Table of a bending potential from `u`, its values (engine energy units) on any uniform grid
/// of cos theta from -1 to 1 (at least three values).
pub fn bend_table(u: &[f64]) -> Vec<f32> {
    assert!(u.len() >= 3, "a bending potential needs at least three values");
    let m = u.len() - 1;
    // resample to the nodes of the table
    let node = |k: usize| -> f64 {
        let x = k as f64 / (ANGLE_NT - 1) as f64 * m as f64;
        let i = (x.floor() as usize).min(m - 1);
        u[i] + (x - i as f64) * (u[i + 1] - u[i])
    };
    let v: Vec<f64> = (0..ANGLE_NT).map(node).collect();
    let h = 2.0 / (ANGLE_NT - 1) as f64;
    let mut g = vec![0f64; ANGLE_NT];
    for k in 0..ANGLE_NT {
        g[k] = match k {
            0 => (v[1] - v[0]) / h,
            k if k == ANGLE_NT - 1 => (v[k] - v[k - 1]) / h,
            k => (v[k + 1] - v[k - 1]) / (2.0 * h),
        };
    }
    // the energy that belongs to the interpolated derivative, zero at its minimum
    let mut e = vec![0f64; ANGLE_NT];
    for k in 1..ANGLE_NT {
        e[k] = e[k - 1] + 0.5 * h * (g[k - 1] + g[k]);
    }
    let e0 = e.iter().cloned().fold(f64::INFINITY, f64::min);
    g.iter().map(|&x| x as f32).chain(e.iter().map(|&x| (x - e0) as f32)).collect()
}

/// (U, dU / dcos theta) of table `tab` (one table of [`ANGLE_TAB`] values) at `c` = cos theta.
#[inline]
pub fn bend(tab: &[f32], c: f64) -> (f64, f64) {
    let x = ((c + 1.0) * 0.5 * (ANGLE_NT - 1) as f64).clamp(0.0, (ANGLE_NT - 1) as f64);
    let k = (x.floor() as usize).min(ANGLE_NT - 2);
    let t = x - k as f64;
    let h = 2.0 / (ANGLE_NT - 1) as f64;
    let (g0, g1) = (tab[k] as f64, tab[k + 1] as f64);
    (tab[ANGLE_NT + k] as f64 + h * t * (g0 + 0.5 * t * (g1 - g0)), g0 + t * (g1 - g0))
}

/// Sums of [`evaluate`]: diagonal virial and energy of the excluded pairs (the part that is
/// taken out of the bead repulsion, so negative) and of the bending terms.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChainSums {
    pub w_excl: [f64; 3],
    pub u_excl: f64,
    pub w_bend: [f64; 3],
    pub u_bend: f64,
}

impl ChainSums {
    pub fn virial(&self) -> [f64; 3] {
        [0, 1, 2].map(|d| self.w_excl[d] + self.w_bend[d])
    }
}

/// Forces of the excluded pairs and the bending terms of `topo`. `ptype` and `pos` are by bead
/// id, `a(ti, tj)` is the repulsion parameter, `add(id, f)` receives the forces.
pub fn evaluate(topo: &Topology, ptype: &[i32], a: impl Fn(usize, usize) -> f64, lbox: [f64; 3], pos: impl Fn(usize) -> [f64; 3], mut add: impl FnMut(usize, [f64; 3])) -> ChainSums {
    let mut s = ChainSums::default();
    let img = |mut d: [f64; 3]| {
        for k in 0..3 {
            d[k] -= lbox[k] * (d[k] / lbox[k]).round();
        }
        d
    };
    if !topo.bond_excl.is_empty() {
        for p in 0..topo.bond_start.len().saturating_sub(1) {
            for e in topo.bond_start[p] as usize..topo.bond_start[p + 1] as usize {
                let q = topo.bond_partner[e] as usize;
                if topo.bond_excl[e] == 0.0 || q <= p {
                    continue;
                }
                let (rp, rq) = (pos(p), pos(q));
                let d = img([rp[0] - rq[0], rp[1] - rq[1], rp[2] - rq[2]]);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 >= 1.0 || r2 <= 1e-10 {
                    continue;
                }
                let r = r2.sqrt();
                let aij = a(ptype[p] as usize, ptype[q] as usize);
                let fs = -aij * (1.0 - r) / r;
                add(p, [fs * d[0], fs * d[1], fs * d[2]]);
                add(q, [-fs * d[0], -fs * d[1], -fs * d[2]]);
                for k in 0..3 {
                    s.w_excl[k] += fs * d[k] * d[k];
                }
                s.u_excl -= 0.5 * aij * (1.0 - r) * (1.0 - r);
            }
        }
    }
    for &[ia, ic, ib, t] in &topo.angles {
        let tab = &topo.angle_tab[t as usize * ANGLE_TAB..(t as usize + 1) * ANGLE_TAB];
        let (ra, rc, rb) = (pos(ia as usize), pos(ic as usize), pos(ib as usize));
        let u = img([ra[0] - rc[0], ra[1] - rc[1], ra[2] - rc[2]]);
        let v = img([rb[0] - rc[0], rb[1] - rc[1], rb[2] - rc[2]]);
        let (uu, vv) = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2], v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        let inv = 1.0 / (uu * vv).sqrt().max(1e-12);
        let c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) * inv;
        let (e, g) = bend(tab, c);
        let (mut fa, mut fb) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            fa[k] = -g * (v[k] * inv - c * u[k] / uu.max(1e-12));
            fb[k] = -g * (u[k] * inv - c * v[k] / vv.max(1e-12));
            s.w_bend[k] += u[k] * fa[k] + v[k] * fb[k];
        }
        add(ia as usize, fa);
        add(ib as usize, fb);
        add(ic as usize, [-fa[0] - fb[0], -fa[1] - fb[1], -fa[2] - fb[2]]);
        s.u_bend += e;
    }
    s
}

/// Energy alone (for tests against finite differences).
pub fn energy(topo: &Topology, ptype: &[i32], a: impl Fn(usize, usize) -> f64, lbox: [f64; 3], pos: &[[f64; 3]]) -> f64 {
    let s = evaluate(topo, ptype, a, lbox, |i| pos[i], |_, _| {});
    s.u_excl + s.u_bend
}

/// Per bead id, the bending terms it takes part in, for the GPU kernel: CSR start and entries
/// (partner 1, partner 2, code). code & 1 = 0: the bead is the centre, the partners are the outer
/// beads; 1: the bead is an outer bead, partner 1 the centre, partner 2 the other outer bead.
/// code >> 1 is the table index.
pub fn angle_csr(topo: &Topology, n: usize) -> (Vec<u32>, Vec<u32>) {
    let mut deg = vec![0u32; n + 1];
    for &[a, c, b, _] in &topo.angles {
        deg[a as usize] += 1;
        deg[c as usize] += 1;
        deg[b as usize] += 1;
    }
    let mut start = vec![0u32; n + 1];
    for i in 0..n {
        start[i + 1] = start[i] + deg[i];
    }
    let mut fill = start.clone();
    let mut ent = vec![0u32; 3 * start[n] as usize];
    let mut put = |p: u32, e: [u32; 3]| {
        let k = fill[p as usize] as usize;
        ent[3 * k..3 * k + 3].copy_from_slice(&e);
        fill[p as usize] += 1;
    };
    for &[a, c, b, t] in &topo.angles {
        put(c, [a, b, t << 1]);
        put(a, [c, b, (t << 1) | 1]);
        put(b, [c, a, (t << 1) | 1]);
    }
    (start, ent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn system() -> (Topology, Vec<i32>, Vec<[f64; 3]>, [f64; 3]) {
        // two chains of five beads, bonds 0.45 r_c, with excluded 1-2 and 1-3 pairs and a
        // bending term on every triple (two different tables)
        let mut rng = Rng::new(11);
        let lbox = [4.0, 5.0, 6.0];
        let (mut pos, mut edges, mut topo) = (Vec::new(), Vec::new(), Topology::default());
        for c in 0..2u32 {
            let mut p = [rng.range(0.0, 4.0), rng.range(0.0, 5.0), rng.range(0.0, 6.0)];
            for k in 0..5u32 {
                let d = rng.unit_vector();
                for x in 0..3 {
                    p[x] = (p[x] + 0.45 * d[x]).rem_euclid(lbox[x]);
                }
                pos.push(p);
                let i = 5 * c + k;
                if k >= 1 {
                    edges.push((i - 1, i, 0.45f32, 150f32, true));
                }
                if k >= 2 {
                    edges.push((i - 2, i, 1.0, 0.0, true));
                    topo.angles.push([i - 2, i - 1, i, k % 2]);
                }
            }
        }
        topo.set_bonds_excl(10, &edges);
        let u1: Vec<f64> = (0..33).map(|k| { let c = -1.0 + k as f64 / 16.0; 4.0 * (1.0 + c) + 3.0 * c * c * c }).collect();
        let u2: Vec<f64> = (0..ANGLE_NT).map(|k| { let c = -1.0 + 2.0 * k as f64 / (ANGLE_NT - 1) as f64; 6.0 * (c + 0.6) * (c + 0.6) }).collect();
        topo.angle_tab = [bend_table(&u1), bend_table(&u2)].concat();
        (topo, vec![0, 1, 0, 1, 1, 0, 0, 1, 0, 1], pos, lbox)
    }

    /// Forces and virial against finite differences of the energy.
    #[test]
    fn forces_are_the_gradient() {
        let (topo, ty, pos, lbox) = system();
        let a = |i: usize, j: usize| if i == j { 23.0 } else { 37.0 };
        let mut f = vec![[0.0f64; 3]; pos.len()];
        let s = evaluate(&topo, &ty, a, lbox, |i| pos[i], |i, x| { for k in 0..3 { f[i][k] += x[k]; } });
        assert!(s.u_excl < 0.0 && s.u_bend > 0.0);
        let h = 1e-5;
        for i in 0..pos.len() {
            for k in 0..3 {
                let (mut p, mut m) = (pos.clone(), pos.clone());
                p[i][k] += h;
                m[i][k] -= h;
                let num = -(energy(&topo, &ty, a, lbox, &p) - energy(&topo, &ty, a, lbox, &m)) / (2.0 * h);
                assert!((num - f[i][k]).abs() < 2e-4 * (1.0 + num.abs()), "bead {i} axis {k}: {num} vs {}", f[i][k]);
            }
        }
        for k in 0..3 {
            assert!(f.iter().map(|x| x[k]).sum::<f64>().abs() < 1e-9);
        }
        // virial: W_kk = -dU / d ln L_k at scaled positions (pairs closer than half a box)
        let w = s.virial();
        for k in 0..3 {
            let scaled = |e: f64| {
                let mut l = lbox;
                l[k] *= 1.0 + e;
                let p: Vec<[f64; 3]> = pos.iter().map(|x| { let mut y = *x; y[k] *= 1.0 + e; y }).collect();
                energy(&topo, &ty, a, l, &p)
            };
            let num = -(scaled(h) - scaled(-h)) / (2.0 * h);
            assert!((num - w[k]).abs() < 2e-4 * (1.0 + num.abs()), "virial {k}: {num} vs {}", w[k]);
        }
    }

    #[test]
    fn table_reproduces_a_smooth_potential() {
        let u: Vec<f64> = (0..ANGLE_NT).map(|k| { let c = -1.0 + 2.0 * k as f64 / (ANGLE_NT - 1) as f64; 5.0 * (1.0 + c) * (1.0 + c) }).collect();
        let t = bend_table(&u);
        for c in [-1.0, -0.93, -0.5, 0.0, 0.37, 1.0] {
            let (e, g) = bend(&t, c);
            assert!((e - 5.0 * (1.0 + c) * (1.0 + c)).abs() < 2e-3, "{c}: {e}");
            assert!((g - 10.0 * (1.0 + c)).abs() < 0.09, "{c}: {g}");
        }
        let (topo, ..) = system();
        let (start, ent) = angle_csr(&topo, 10);
        assert_eq!(start[10] as usize, 3 * topo.angles.len());
        assert_eq!(ent.len(), 9 * topo.angles.len());
    }
}
