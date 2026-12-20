//! The MFD/DPD time-stepping engine (CPU, multi-threaded).
//!
//! Integrator: modified velocity-Verlet of Groot & Warren (GW-MVV):
//! ```text
//! r(t+dt)  = r(t) + dt v(t) + dt^2/2 f(t)/m
//! v~(t+dt) = v(t) + lambda dt f(t)/m
//! f(t+dt)  = f(r(t+dt), v~(t+dt))
//! v(t+dt)  = v(t) + dt/2 (f(t) + f(t+dt))/m
//! ```
//! Every step the particle arrays are re-sorted by linked cell (counting sort), which
//! keeps neighbour data contiguous in memory and the force loop cache friendly.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::born;
use crate::chain;
use crate::forcefield::{ForceField, MAX_TYPES};
use crate::kernels::{self, BondCtx, PairCtx, Run};
use crate::rng::{Rng, step_key};
use crate::system::{SystemSpec, Topology};

/// Padding of the particle arrays (SIMD loads may read up to 7 elements past a run).
pub const PAD: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub dt: f32,
    pub lambda: f32,
    pub seed: u64,
    /// Use the AVX2 kernel if the CPU supports it.
    pub simd: bool,
    /// Non-periodic z with reflecting walls at z = 0 and z = L_z (GPU engine only).
    pub wall_z: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params { dt: 0.04, lambda: 0.5, seed: 1, simd: true, wall_z: false }
    }
}

/// Raw pointer that may be shared between threads (writes go to disjoint indices).
#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *mut T {
        self.0
    }
}

#[derive(Default, Clone)]
pub struct Buffers {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub vz: Vec<f32>,
    pub fx: Vec<f32>,
    pub fy: Vec<f32>,
    pub fz: Vec<f32>,
    pub t: Vec<i32>,
    pub id: Vec<u32>,
}

impl Buffers {
    fn new(n: usize) -> Self {
        let f = || vec![0f32; n + PAD];
        Buffers {
            x: f(),
            y: f(),
            z: f(),
            vx: f(),
            vy: f(),
            vz: f(),
            fx: f(),
            fy: f(),
            fz: f(),
            t: vec![0; n + PAD],
            id: vec![u32::MAX; n + PAD],
        }
    }
}

/// Linked-cell grid.
#[derive(Clone, Debug)]
pub struct CellGrid {
    pub nc: [usize; 3],
    pub inv_cs: [f32; 3],
    /// Start index of each cell in the sorted arrays (length ncell + 1).
    pub start: Vec<u32>,
}

impl CellGrid {
    pub fn new(l: [f32; 3], min_cell: f32) -> Self {
        let nc = l.map(|li| (li / min_cell).floor() as usize);
        assert!(nc.iter().all(|&n| n >= 3), "box must be at least 3 cut-off radii in every direction");
        let inv_cs = [nc[0] as f32 / l[0], nc[1] as f32 / l[1], nc[2] as f32 / l[2]];
        CellGrid { nc, inv_cs, start: vec![0; nc[0] * nc[1] * nc[2] + 1] }
    }

    pub fn ncells(&self) -> usize {
        self.nc[0] * self.nc[1] * self.nc[2]
    }

    #[inline(always)]
    pub fn cell_of(&self, x: f32, y: f32, z: f32) -> u32 {
        let ix = ((x * self.inv_cs[0]) as usize).min(self.nc[0] - 1);
        let iy = ((y * self.inv_cs[1]) as usize).min(self.nc[1] - 1);
        let iz = ((z * self.inv_cs[2]) as usize).min(self.nc[2] - 1);
        ((iz * self.nc[1] + iy) * self.nc[0] + ix) as u32
    }
}

#[inline(always)]
fn wrap(mut x: f32, l: f32) -> f32 {
    if x >= l {
        x -= l;
    } else if x < 0.0 {
        x += l;
    }
    if !(0.0..l).contains(&x) {
        x = x.rem_euclid(l);
        if x >= l {
            x = 0.0;
        }
    }
    x
}

/// Wall-clock time spent in the phases of a step (seconds, accumulated).
#[derive(Default, Clone, Debug)]
pub struct Timers {
    pub drift_bin: f64,
    pub sort: f64,
    pub gather: f64,
    pub pair: f64,
    pub elec: f64,
    pub kick: f64,
    pub steps: u64,
    /// Solver of the local permittivity (`dielectric.rs`): solutions of time steps, their
    /// iterations, solutions that stopped at the largest number of iterations, and the sum of
    /// the residuals at the end.
    pub eps_solves: u64,
    pub eps_iterations: u64,
    pub eps_unconverged: u64,
    pub eps_residual: f64,
}

impl Timers {
    pub fn total(&self) -> f64 {
        self.drift_bin + self.sort + self.gather + self.pair + self.elec + self.kick
    }
}

/// Instantaneous observables.
#[derive(Clone, Debug, Default)]
pub struct Observables {
    pub step: u64,
    pub temperature: f64,
    pub pressure: f64,
    pub u_conservative: f64,
    pub u_bond: f64,
    pub virial_conservative: f64,
    pub virial_bond: f64,
    /// Electrostatic virial; with the Born term of the local permittivity, that one included.
    pub virial_elec: f64,
    pub momentum: [f64; 3],
}

/// Lateral means of the electrostatic potential and the permittivity on the mesh of the solver
/// with the local permittivity, for every node along z.
#[derive(Clone, Debug, Default)]
pub struct PotentialProfile {
    /// Height of the beads a node stands for (r_c).
    pub z: Vec<f64>,
    /// Potential in kT / e (the uniform field of a slab included).
    pub phi: Vec<f64>,
    /// Mean permittivity of the nodes.
    pub eps: Vec<f64>,
    /// Mean permittivity of the faces between this node and the next along z (at z + h / 2).
    pub eps_face: Vec<f64>,
    /// Uniform field of a slab in kT / (e r_c).
    pub e0: f64,
    /// Sum of the forces of the mesh on all beads before it is taken from the charged beads (the
    /// energy of a mesh changes a little when everything is shifted by less than a mesh spacing).
    pub net_force: [f64; 3],
    /// Number of charged beads that share it.
    pub charged: usize,
}

/// Short external field for shooting experiments. Its centre follows the box.
#[derive(Clone, Copy, Debug)]
pub struct LocalPulse {
    pub bead_type: i32,
    pub fractional: [f32; 3],
    pub radius: f32,
    pub amplitude_kt: f32,
    pub duration: u64,
}

impl LocalPulse {
    /// Smooth turn-on and turn-off with zero endpoints.
    pub fn amplitude(&self, step: u64) -> f32 {
        if step == 0 || step >= self.duration {
            return 0.0;
        }
        let t = step as f64 / self.duration as f64;
        self.amplitude_kt * (std::f64::consts::PI * t).sin().powi(2) as f32
    }
}

/// Common interface of the CPU and GPU engines.
pub trait Simulator {
    fn set_local_pulse(&mut self, _pulse: LocalPulse) {
        panic!("a local pulse requires the GPU backend");
    }
    /// One time step (the final kick may be deferred, see [`Simulator::sync`]).
    fn step(&mut self);
    /// Apply a deferred kick so that velocities refer to the current time.
    fn sync(&mut self);
    fn run(&mut self, steps: u64) {
        for _ in 0..steps {
            self.step();
        }
        self.sync();
    }
    /// Steepest-descent minimisation with the displacement capped at `max_disp`.
    fn minimize(&mut self, steps: usize, max_disp: f32);
    fn observables(&mut self) -> Observables;
    fn temperature(&mut self) -> f64;
    fn positions_by_id(&mut self) -> Vec<[f32; 3]>;
    fn velocities_by_id(&mut self) -> Vec<[f32; 3]>;
    fn types_by_id(&self) -> Vec<i32>;
    fn topology(&self) -> &Topology;
    fn timers(&self) -> &Timers;
    fn backend(&self) -> String;
    fn current_step(&self) -> u64;
    /// Current box lengths (change under a barostat).
    fn lbox(&self) -> [f32; 3];
    /// One time step that also returns the diagonal configurational virial
    /// (conservative + bond + electrostatic) of the new positions.
    fn step_virial(&mut self) -> [f64; 3];
    /// Scale box and positions per axis (barostat).
    fn rescale(&mut self, s: [f64; 3]);
    /// Freeze the beads with these ids (no motion, zero velocity); an empty list releases all.
    fn set_frozen(&mut self, ids: &[u32]) {
        assert!(ids.is_empty(), "freezing beads is only implemented in the GPU engine");
    }
    /// Potential and permittivity along z (only with the local permittivity of the GPU engine).
    fn potential_profile(&mut self) -> Option<PotentialProfile> {
        None
    }
    /// Forces of the excluded pairs and bending terms alone, by bead id, and their sums
    /// [W_c (3), U_c, W_b (3), U_b], if the engine has its own code for them (`mfd --chain-check`).
    fn chain_forces(&mut self) -> Option<(Vec<[f32; 3]>, [f64; 8])> {
        None
    }
    /// Wait for all outstanding work (GPU) – for timing.
    fn finish(&mut self) {
        self.sync();
    }
}

struct ElecScratch {
    ids: Vec<u32>,
    q: Vec<f32>,
    k: Vec<u32>,
    pos: Vec<[f32; 3]>,
    cell: Vec<u32>,
    start: Vec<u32>,
    order: Vec<u32>,
}

pub struct Engine {
    pub ff: ForceField,
    pub topo: Topology,
    pub lbox: [f32; 3],
    pub n: usize,
    pub params: Params,
    pub step: u64,
    pub cur: Buffers,
    alt: Buffers,
    vt: [Vec<f32>; 3],
    fnew: [Vec<f32>; 3],
    pub idx_of: Vec<u32>,
    pub grid: CellGrid,
    cell: Vec<u32>,
    perm: Vec<u32>,
    counts: Vec<AtomicU32>,
    inv_mass: [f32; MAX_TYPES],
    a_table: [[f32; MAX_TYPES]; MAX_TYPES],
    /// Bond rest length / spring constant per CSR entry (defaults resolved).
    bond_r0: Vec<f32>,
    bond_k: Vec<f32>,
    elec: Option<ElecScratch>,
    use_avx2: bool,
    last_elec: f64,
    /// Diagonal electrostatic virial of the last force evaluation.
    last_elec_vir: [f64; 3],
    /// Excluded pairs and bending terms ([`crate::chain`]) of the last force evaluation.
    last_chain: chain::ChainSums,
    /// Bead types by id (for the terms of [`crate::chain`]).
    ptype_id: Vec<i32>,
    /// Box scaling requested by the barostat, applied at the start of the next step
    /// (so that observables in between see a consistent box, positions and cell list).
    pending_scale: Option<[f64; 3]>,
    pending_kick: bool,
    pub timers: Timers,
}

impl Engine {
    pub fn new(spec: SystemSpec, ff: ForceField, params: Params) -> Self {
        assert!(!params.wall_z, "walls in z are only implemented in the GPU engine (--backend gpu)");
        assert!(ff.uniform_friction(), "pair-specific friction is only implemented in the GPU engine (--backend gpu)");
        assert!(ff.dielectric.is_none(), "the long-range sum with the local permittivity (--eps local) is only implemented in the GPU engine (--backend gpu)");
        let n = spec.n();
        let lbox = spec.lbox;
        assert!(ff.born.is_none() || lbox.iter().all(|&l| l >= 4.0), "the Born term with the local permittivity needs a box of at least 4 r_c");
        let mut cur = Buffers::new(n);
        let mut rng = Rng::new(params.seed ^ 0xA5A5_5A5A_1234_4321);
        let mut inv_mass = [1f32; MAX_TYPES];
        for (k, m) in ff.mass.iter().enumerate() {
            inv_mass[k] = 1.0 / m;
        }
        // Positions, Maxwell–Boltzmann velocities, ids
        let mut p = [0f64; 3];
        let mut mtot = 0f64;
        for i in 0..n {
            let [x, y, z] = spec.pos[i];
            cur.x[i] = wrap(x, lbox[0]);
            cur.y[i] = wrap(y, lbox[1]);
            cur.z[i] = wrap(z, lbox[2]);
            let t = spec.ptype[i];
            cur.t[i] = t;
            cur.id[i] = i as u32;
            let m = ff.mass[t as usize] as f64;
            let s = (ff.kt as f64 / m).sqrt();
            let v = [rng.normal() * s, rng.normal() * s, rng.normal() * s];
            cur.vx[i] = v[0] as f32;
            cur.vy[i] = v[1] as f32;
            cur.vz[i] = v[2] as f32;
            for d in 0..3 {
                p[d] += m * v[d];
            }
            mtot += m;
        }
        for i in 0..n {
            cur.vx[i] -= (p[0] / mtot) as f32;
            cur.vy[i] -= (p[1] / mtot) as f32;
            cur.vz[i] -= (p[2] / mtot) as f32;
        }
        let grid = CellGrid::new(lbox, 1.0);
        let ncell = grid.ncells();
        let elec = if ff.has_charges() {
            let ids: Vec<u32> = (0..n as u32).filter(|&i| ff.charge[spec.ptype[i as usize] as usize] != 0.0).collect();
            let q = ids.iter().map(|&i| ff.charge[spec.ptype[i as usize] as usize]).collect();
            let m = ids.len();
            Some(ElecScratch {
                ids,
                q,
                k: vec![0; m],
                pos: vec![[0.0; 3]; m],
                cell: vec![0; m],
                start: Vec::new(),
                order: vec![0; m],
            })
        } else {
            None
        };
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = params.simd && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let (bond_r0, bond_k) = spec.topo.resolved_bond_params(&spec.ptype, &ff.bond_r0_table(), ff.bond.k);
        let ptype_id = if spec.topo.has_chain_terms() { spec.ptype.clone() } else { Vec::new() };
        let mut e = Engine {
            bond_r0,
            bond_k,
            a_table: ff.a_table(),
            ff,
            topo: spec.topo,
            lbox,
            n,
            params,
            step: 0,
            cur,
            alt: Buffers::new(n),
            vt: [vec![0f32; n + PAD], vec![0f32; n + PAD], vec![0f32; n + PAD]],
            fnew: [vec![0f32; n + PAD], vec![0f32; n + PAD], vec![0f32; n + PAD]],
            idx_of: (0..n as u32).collect(),
            grid,
            cell: vec![0; n],
            perm: vec![0; n],
            counts: (0..ncell).map(|_| AtomicU32::new(0)).collect(),
            inv_mass,
            elec,
            use_avx2,
            last_elec: 0.0,
            last_elec_vir: [0.0; 3],
            last_chain: chain::ChainSums::default(),
            ptype_id,
            pending_scale: None,
            pending_kick: false,
            timers: Timers::default(),
        };
        // Initial sort and force evaluation.
        e.drift_and_bin(0.0);
        e.build_perm();
        e.gather(0.0);
        e.compute_forces(true);
        e.adopt_new_forces();
        e.timers = Timers::default();
        e
    }

    pub fn uses_avx2(&self) -> bool {
        self.use_avx2
    }

    pub fn volume(&self) -> f64 {
        self.lbox.iter().map(|&l| l as f64).product()
    }

    /// The freshly computed forces become the current forces.
    fn adopt_new_forces(&mut self) {
        std::mem::swap(&mut self.cur.fx, &mut self.fnew[0]);
        std::mem::swap(&mut self.cur.fy, &mut self.fnew[1]);
        std::mem::swap(&mut self.cur.fz, &mut self.fnew[2]);
    }

    /// One GW-MVV time step.
    ///
    /// The final velocity update ("kick") of a step is deferred and fused with the
    /// position update and cell binning of the next step (one memory pass less).
    /// [`Engine::sync`] applies a pending kick before velocities are inspected.
    pub fn step(&mut self) {
        if let Some(sc) = self.pending_scale.take() {
            self.apply_scale(sc);
        }
        let t0 = Instant::now();
        if self.pending_kick {
            self.kick_drift_bin(self.params.dt);
            self.pending_kick = false;
        } else {
            self.drift_and_bin(self.params.dt);
        }
        let t1 = Instant::now();
        self.build_perm();
        let t2 = Instant::now();
        self.gather(self.params.lambda * self.params.dt);
        let t3 = Instant::now();
        self.compute_forces(true);
        let t4 = Instant::now();
        self.pending_kick = true;
        self.step += 1;
        let tm = &mut self.timers;
        tm.drift_bin += (t1 - t0).as_secs_f64();
        tm.sort += (t2 - t1).as_secs_f64();
        tm.gather += (t3 - t2).as_secs_f64();
        tm.pair += (t4 - t3).as_secs_f64() - self.last_elec;
        tm.elec += self.last_elec;
        tm.steps += 1;
    }

    /// Apply a deferred velocity update so that velocities/forces refer to the same
    /// time as the positions.
    pub fn sync(&mut self) {
        if self.pending_kick {
            let t = Instant::now();
            self.kick();
            self.pending_kick = false;
            self.timers.kick += t.elapsed().as_secs_f64();
        }
    }

    pub fn run(&mut self, steps: u64) {
        for _ in 0..steps {
            self.step();
        }
        self.sync();
    }

    /// Kick of the previous step + drift + binning in one pass.
    fn kick_drift_bin(&mut self, dt: f32) {
        let n = self.n;
        let hdt = 0.5 * dt;
        let h = 0.5 * dt * dt;
        let [lx, ly, lz] = self.lbox;
        let im = self.inv_mass;
        let grid = &self.grid;
        let counts = &self.counts;
        let b = &mut self.cur;
        let (xp, yp, zp) = (SyncPtr(b.x.as_mut_ptr()), SyncPtr(b.y.as_mut_ptr()), SyncPtr(b.z.as_mut_ptr()));
        let (vxp, vyp, vzp) = (SyncPtr(b.vx.as_mut_ptr()), SyncPtr(b.vy.as_mut_ptr()), SyncPtr(b.vz.as_mut_ptr()));
        let (fx, fy, fz) = (&b.fx, &b.fy, &b.fz);
        let (gx, gy, gz) = (&self.fnew[0], &self.fnew[1], &self.fnew[2]);
        let t = &b.t;
        let cellp = SyncPtr(self.cell.as_mut_ptr());
        (0..n).into_par_iter().with_min_len(4096).for_each(|i| unsafe {
            let m = im[t[i] as usize];
            let c = hdt * m;
            let hm = h * m;
            let vx = *vxp.ptr().add(i) + c * (fx[i] + gx[i]);
            let vy = *vyp.ptr().add(i) + c * (fy[i] + gy[i]);
            let vz = *vzp.ptr().add(i) + c * (fz[i] + gz[i]);
            *vxp.ptr().add(i) = vx;
            *vyp.ptr().add(i) = vy;
            *vzp.ptr().add(i) = vz;
            let x = wrap(*xp.ptr().add(i) + dt * vx + hm * gx[i], lx);
            let y = wrap(*yp.ptr().add(i) + dt * vy + hm * gy[i], ly);
            let z = wrap(*zp.ptr().add(i) + dt * vz + hm * gz[i], lz);
            *xp.ptr().add(i) = x;
            *yp.ptr().add(i) = y;
            *zp.ptr().add(i) = z;
            let cc = grid.cell_of(x, y, z);
            *cellp.ptr().add(i) = cc;
            counts[cc as usize].fetch_add(1, Ordering::Relaxed);
        });
        self.adopt_new_forces();
    }

    /// Position update (if dt > 0), periodic wrapping and cell binning.
    fn drift_and_bin(&mut self, dt: f32) {
        let n = self.n;
        let h = 0.5 * dt * dt;
        let [lx, ly, lz] = self.lbox;
        let im = self.inv_mass;
        let grid = &self.grid;
        let counts = &self.counts;
        let b = &mut self.cur;
        let (xp, yp, zp) = (SyncPtr(b.x.as_mut_ptr()), SyncPtr(b.y.as_mut_ptr()), SyncPtr(b.z.as_mut_ptr()));
        let (vx, vy, vz) = (&b.vx, &b.vy, &b.vz);
        let (fx, fy, fz) = (&b.fx, &b.fy, &b.fz);
        let t = &b.t;
        let cellp = SyncPtr(self.cell.as_mut_ptr());
        (0..n).into_par_iter().with_min_len(4096).for_each(|i| unsafe {
            let (mut x, mut y, mut z) = (*xp.ptr().add(i), *yp.ptr().add(i), *zp.ptr().add(i));
            if dt > 0.0 {
                let hm = h * im[t[i] as usize];
                x = wrap(x + dt * vx[i] + hm * fx[i], lx);
                y = wrap(y + dt * vy[i] + hm * fy[i], ly);
                z = wrap(z + dt * vz[i] + hm * fz[i], lz);
                *xp.ptr().add(i) = x;
                *yp.ptr().add(i) = y;
                *zp.ptr().add(i) = z;
            }
            let c = grid.cell_of(x, y, z);
            *cellp.ptr().add(i) = c;
            counts[c as usize].fetch_add(1, Ordering::Relaxed);
        });
    }

    /// Counting sort: cell start offsets and permutation. Deterministic: inside a cell
    /// particles keep their previous relative order. Leaves `counts` zeroed.
    fn build_perm(&mut self) {
        const BLK: usize = 2048;
        let ncell = self.grid.ncells();
        let nblk = ncell.div_ceil(BLK);
        let counts = &self.counts;
        // parallel exclusive scan of the cell counts
        let block_sums: Vec<u32> = (0..nblk)
            .into_par_iter()
            .map(|b| (b * BLK..((b + 1) * BLK).min(ncell)).map(|c| counts[c].load(Ordering::Relaxed)).sum())
            .collect();
        let mut block_off = vec![0u32; nblk];
        for b in 1..nblk {
            block_off[b] = block_off[b - 1] + block_sums[b - 1];
        }
        let startp = SyncPtr(self.grid.start.as_mut_ptr());
        (0..nblk).into_par_iter().for_each(|b| unsafe {
            let mut acc = block_off[b];
            for c in b * BLK..((b + 1) * BLK).min(ncell) {
                *startp.ptr().add(c) = acc;
                let cnt = counts[c].load(Ordering::Relaxed);
                counts[c].store(acc, Ordering::Relaxed);
                acc += cnt;
            }
        });
        self.grid.start[ncell] = self.n as u32;
        let cell = &self.cell;
        let permp = SyncPtr(self.perm.as_mut_ptr());
        (0..self.n).into_par_iter().with_min_len(4096).for_each(|i| unsafe {
            let slot = counts[cell[i] as usize].fetch_add(1, Ordering::Relaxed);
            *permp.ptr().add(slot as usize) = i as u32;
        });
        let start = &self.grid.start;
        (0..ncell).into_par_iter().with_min_len(2048).for_each(|c| unsafe {
            let s = start[c] as usize;
            let e = start[c + 1] as usize;
            if e - s > 1 {
                // insertion sort of the (few) old indices of this cell
                let sl = std::slice::from_raw_parts_mut(permp.ptr().add(s), e - s);
                for a in 1..sl.len() {
                    let v = sl[a];
                    let mut k = a;
                    while k > 0 && sl[k - 1] > v {
                        sl[k] = sl[k - 1];
                        k -= 1;
                    }
                    sl[k] = v;
                }
            }
            counts[c].store(0, Ordering::Relaxed);
        });
    }

    /// Apply the permutation to all particle arrays; compute the predicted velocities
    /// v~ = v + lambda dt f / m and the id -> index map.
    fn gather(&mut self, ldt: f32) {
        let perm = &self.perm;
        let src = &self.cur;
        let im = self.inv_mass;
        let dst = &mut self.alt;
        let d = [
            SyncPtr(dst.x.as_mut_ptr()),
            SyncPtr(dst.y.as_mut_ptr()),
            SyncPtr(dst.z.as_mut_ptr()),
            SyncPtr(dst.vx.as_mut_ptr()),
            SyncPtr(dst.vy.as_mut_ptr()),
            SyncPtr(dst.vz.as_mut_ptr()),
            SyncPtr(dst.fx.as_mut_ptr()),
            SyncPtr(dst.fy.as_mut_ptr()),
            SyncPtr(dst.fz.as_mut_ptr()),
            SyncPtr(self.vt[0].as_mut_ptr()),
            SyncPtr(self.vt[1].as_mut_ptr()),
            SyncPtr(self.vt[2].as_mut_ptr()),
        ];
        let tp = SyncPtr(dst.t.as_mut_ptr());
        let idp = SyncPtr(dst.id.as_mut_ptr());
        let idxp = SyncPtr(self.idx_of.as_mut_ptr());
        (0..self.n).into_par_iter().with_min_len(4096).for_each(|k| unsafe {
            let o = perm[k] as usize;
            let t = src.t[o];
            let id = src.id[o];
            let (vx, vy, vz) = (src.vx[o], src.vy[o], src.vz[o]);
            let (fx, fy, fz) = (src.fx[o], src.fy[o], src.fz[o]);
            *d[0].ptr().add(k) = src.x[o];
            *d[1].ptr().add(k) = src.y[o];
            *d[2].ptr().add(k) = src.z[o];
            *d[3].ptr().add(k) = vx;
            *d[4].ptr().add(k) = vy;
            *d[5].ptr().add(k) = vz;
            *d[6].ptr().add(k) = fx;
            *d[7].ptr().add(k) = fy;
            *d[8].ptr().add(k) = fz;
            let c = ldt * im[t as usize];
            *d[9].ptr().add(k) = vx + c * fx;
            *d[10].ptr().add(k) = vy + c * fy;
            *d[11].ptr().add(k) = vz + c * fz;
            *tp.ptr().add(k) = t;
            *idp.ptr().add(k) = id;
            *idxp.ptr().add(id as usize) = k as u32;
        });
        std::mem::swap(&mut self.cur, &mut self.alt);
    }

    fn pair_ctx(&self, thermostat: bool) -> PairCtx {
        let b = &self.cur;
        PairCtx {
            x: b.x.as_ptr(),
            y: b.y.as_ptr(),
            z: b.z.as_ptr(),
            vx: self.vt[0].as_ptr(),
            vy: self.vt[1].as_ptr(),
            vz: self.vt[2].as_ptr(),
            t: b.t.as_ptr(),
            id: b.id.as_ptr(),
            cell_start: self.grid.start.as_ptr(),
            nc: self.grid.nc,
            l: self.lbox,
            a: self.a_table,
            gamma: if thermostat { self.ff.gamma } else { 0.0 },
            sig_dt: if thermostat { self.ff.sigma() / self.params.dt.sqrt() } else { 0.0 },
            key: step_key(self.params.seed, self.step),
        }
    }

    fn bond_ctx(&self) -> BondCtx {
        BondCtx {
            bond_start: self.topo.bond_start.as_ptr(),
            partner: self.topo.bond_partner.as_ptr(),
            idx_of: self.idx_of.as_ptr(),
            r0: self.bond_r0.as_ptr(),
            k: self.bond_k.as_ptr(),
        }
    }

    /// Forces at the current positions (and predicted velocities) into `fnew`.
    fn compute_forces(&mut self, thermostat: bool) {
        let ctx = self.pair_ctx(thermostat);
        let bc = self.bond_ctx();
        let has_bonds = !self.topo.bond_partner.is_empty();
        let use_avx2 = self.use_avx2;
        let wide = self.ff.ntypes() > 16;
        let fp = [SyncPtr(self.fnew[0].as_mut_ptr()), SyncPtr(self.fnew[1].as_mut_ptr()), SyncPtr(self.fnew[2].as_mut_ptr())];
        let start = &self.grid.start;
        let ncell = self.grid.ncells();
        (0..ncell).into_par_iter().with_min_len(64).for_each(|c| {
            let i0 = start[c] as usize;
            let i1 = start[c + 1] as usize;
            if i0 == i1 {
                return;
            }
            let mut runs = [Run::default(); 18];
            let nr = kernels::stencil_runs(&ctx, c, &mut runs);
            let runs = &runs[..nr];
            let mut fbuf = [[0f32; 3]; 64];
            let mut s = i0;
            while s < i1 {
                let e = (s + 64).min(i1);
                unsafe {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        if wide {
                            kernels::cell_forces_avx2::<true>(&ctx, s, e, runs, &mut fbuf);
                        } else {
                            kernels::cell_forces_avx2::<false>(&ctx, s, e, runs, &mut fbuf);
                        }
                    } else {
                        for i in s..e {
                            fbuf[i - s] = kernels::pair_force_scalar(&ctx, i, runs);
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for i in s..e {
                        fbuf[i - s] = kernels::pair_force_scalar(&ctx, i, runs);
                    }
                    for i in s..e {
                        let mut f = fbuf[i - s];
                        if has_bonds {
                            let fb = kernels::bond_force(&ctx, &bc, i);
                            f[0] += fb[0];
                            f[1] += fb[1];
                            f[2] += fb[2];
                        }
                        *fp[0].ptr().add(i) = f[0];
                        *fp[1].ptr().add(i) = f[1];
                        *fp[2].ptr().add(i) = f[2];
                    }
                }
                s = e;
            }
        });
        self.last_chain = self.chain_terms(true);
        let te = Instant::now();
        let el = self.electrostatics();
        let bo = self.born();
        self.last_elec_vir = [el[0] + bo[0], el[1] + bo[1], el[2] + bo[2]];
        self.last_elec = te.elapsed().as_secs_f64();
    }

    /// Excluded pairs and bending terms ([`crate::chain`]) at the current positions; with
    /// `apply` their forces are added to `fnew`.
    fn chain_terms(&mut self, apply: bool) -> chain::ChainSums {
        if !self.topo.has_chain_terms() {
            return chain::ChainSums::default();
        }
        let (b, idx_of, a) = (&self.cur, &self.idx_of, &self.a_table);
        let mut out: Vec<(usize, [f64; 3])> = Vec::new();
        let s = chain::evaluate(
            &self.topo,
            &self.ptype_id,
            |i, j| a[i][j] as f64,
            self.lbox.map(|x| x as f64),
            |id| {
                let k = idx_of[id] as usize;
                [b.x[k] as f64, b.y[k] as f64, b.z[k] as f64]
            },
            |id, f| out.push((idx_of[id] as usize, f)),
        );
        if apply {
            for (k, f) in out {
                for d in 0..3 {
                    self.fnew[d][k] += f[d] as f32;
                }
            }
        }
        s
    }

    /// Electrostatics with the local permittivity ([`crate::born`]): Born energy of the charged
    /// beads and, with the pair term, their interaction; added to `fnew`. Returns the diagonal of
    /// its virial. The pairs are a direct sum over all charged beads (the CPU engine is the
    /// reference for tests).
    fn born(&mut self) -> [f64; 3] {
        let Some(bt) = self.ff.born.as_ref() else { return [0.0; 3] };
        let Some(es) = self.elec.as_ref() else { return [0.0; 3] };
        let b = &self.cur;
        let (grid, idx_of, l) = (&self.grid, &self.idx_of, self.lbox.map(|x| x as f64));
        let nc = grid.nc;
        // cells within two cell widths (a cell is at least r_c wide); an axis with fewer than
        // five cells is taken whole
        let span = |c: usize, n: usize| if n >= 5 { (c as isize - 2, c as isize + 2) } else { (0, n as isize - 1) };
        // 1. neighbours and surroundings of every charged bead with the term
        let ions: Vec<(usize, Vec<born::Neighbour>, born::IonState)> = es
            .ids
            .par_iter()
            .with_min_len(16)
            .filter_map(|&id| {
                let k = idx_of[id as usize] as usize;
                if bt.energy[b.t[k] as usize] == 0.0 {
                    return None;
                }
                let p = [b.x[k] as f64, b.y[k] as f64, b.z[k] as f64];
                let c = grid.cell_of(b.x[k], b.y[k], b.z[k]) as usize;
                let (xr, yr, zr) = (span(c % nc[0], nc[0]), span((c / nc[0]) % nc[1], nc[1]), span(c / (nc[0] * nc[1]), nc[2]));
                let mut nb: Vec<born::Neighbour> = Vec::with_capacity(128);
                for az in zr.0..=zr.1 {
                    let zz = az.rem_euclid(nc[2] as isize) as usize;
                    for ay in yr.0..=yr.1 {
                        let yy = ay.rem_euclid(nc[1] as isize) as usize;
                        for ax in xr.0..=xr.1 {
                            let cc = (zz * nc[1] + yy) * nc[0] + ax.rem_euclid(nc[0] as isize) as usize;
                            for j in grid.start[cc] as usize..grid.start[cc + 1] as usize {
                                if j == k {
                                    continue;
                                }
                                let mut d = [p[0] - b.x[j] as f64, p[1] - b.y[j] as f64, p[2] - b.z[j] as f64];
                                for a in 0..3 {
                                    d[a] -= l[a] * (d[a] / l[a]).round();
                                }
                                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < born::CUTOFF * born::CUTOFF {
                                    nb.push(born::Neighbour { index: j as u32, d, t: b.t[j] as u32 });
                                }
                            }
                        }
                    }
                }
                let st = born::ion_state(bt, b.t[k] as usize, born::shell_sums(bt, &nb));
                Some((k, nb, st))
            })
            .collect();
        // 2. pairs of charged beads: dU / ds_i, the force on i and half the virial of each pair
        let m = ions.len();
        let pos: Vec<[f64; 3]> = ions.iter().map(|(k, _, _)| [b.x[*k] as f64, b.y[*k] as f64, b.z[*k] as f64]).collect();
        let none = (0.0, [0.0; 3], [0.0; 3]);
        let pairs: Vec<(f64, [f64; 3], [f64; 3])> = if bt.pairs.is_some() {
            (0..m)
                .into_par_iter()
                .with_min_len(16)
                .map(|i| {
                    let ti = b.t[ions[i].0] as usize;
                    let (mut a, mut f, mut w) = none;
                    for j in 0..m {
                        if j == i {
                            continue;
                        }
                        let mut d = [0.0; 3];
                        for k in 0..3 {
                            d[k] = pos[i][k] - pos[j][k];
                            d[k] -= l[k] * (d[k] / l[k]).round();
                        }
                        if let Some(p) = born::pair(bt, ti, b.t[ions[j].0] as usize, ions[i].2.s, ions[j].2.s, d) {
                            a += p.ds[0];
                            for k in 0..3 {
                                f[k] -= p.g * d[k];
                                w[k] -= 0.5 * p.g * d[k] * d[k];
                            }
                        }
                    }
                    (a, f, w)
                })
                .collect()
        } else {
            vec![none; m]
        };
        // 3. forces through the surroundings
        let terms: Vec<(born::IonTerm, Vec<(u32, [f64; 3])>)> = (0..m)
            .into_par_iter()
            .with_min_len(16)
            .map(|i| {
                let (k, nb, st) = &ions[i];
                let mut on = Vec::with_capacity(nb.len());
                let term = born::shell_forces(bt, b.t[*k] as usize, st, pairs[i].0, nb, |j, f| on.push((j, f)));
                (term, on)
            })
            .collect();
        let mut w = [0f64; 3];
        for (i, (term, on)) in terms.iter().enumerate() {
            let k = ions[i].0;
            for a in 0..3 {
                self.fnew[a][k] += (term.force[a] + pairs[i].1[a]) as f32;
                w[a] += term.virial[a] + pairs[i].2[a];
            }
            for (j, f) in on {
                for a in 0..3 {
                    self.fnew[a][*j as usize] += f[a] as f32;
                }
            }
        }
        w
    }

    /// Final velocity update; the new forces become the current forces.
    fn kick(&mut self) {
        let hdt = 0.5 * self.params.dt;
        let im = self.inv_mass;
        let b = &mut self.cur;
        let t = &b.t;
        let fnew = &self.fnew;
        let (vxp, vyp, vzp) = (SyncPtr(b.vx.as_mut_ptr()), SyncPtr(b.vy.as_mut_ptr()), SyncPtr(b.vz.as_mut_ptr()));
        let (fx, fy, fz) = (&b.fx, &b.fy, &b.fz);
        (0..self.n).into_par_iter().with_min_len(8192).for_each(|i| unsafe {
            let c = hdt * im[t[i] as usize];
            *vxp.ptr().add(i) += c * (fx[i] + fnew[0][i]);
            *vyp.ptr().add(i) += c * (fy[i] + fnew[1][i]);
            *vzp.ptr().add(i) += c * (fz[i] + fnew[2][i]);
        });
        std::mem::swap(&mut self.cur.fx, &mut self.fnew[0]);
        std::mem::swap(&mut self.cur.fy, &mut self.fnew[1]);
        std::mem::swap(&mut self.cur.fz, &mut self.fnew[2]);
    }

    /// Damped electrostatics between charged fragments, added to `fnew`.
    /// Returns the diagonal of the electrostatic virial tensor.
    fn electrostatics(&mut self) -> [f64; 3] {
        let Some(el) = self.ff.elec.clone() else { return [0.0; 3] };
        let Some(es) = self.elec.as_mut() else { return [0.0; 3] };
        let m = es.ids.len();
        if m == 0 {
            return [0.0; 3];
        }
        let b = &self.cur;
        for (s, &id) in es.ids.iter().enumerate() {
            let k = self.idx_of[id as usize];
            es.k[s] = k;
            es.pos[s] = [b.x[k as usize], b.y[k as usize], b.z[k as usize]];
        }
        let l = self.lbox;
        if let Some(ew) = el.ewald {
            // Gaussian charge clouds: exact Ewald sum (slow, for small systems and tests)
            let pos: Vec<[f64; 3]> = es.pos.iter().map(|p| p.map(|x| x as f64)).collect();
            let q: Vec<f64> = es.q.iter().map(|&x| (el.c_effective * x) as f64).collect();
            let r = crate::ewald::reference(&pos, &q, l.map(|x| x as f64), ew.gamma as f64, ew.sigma as f64, None);
            for (s, f) in r.forces.iter().enumerate() {
                let k = es.k[s] as usize;
                for d in 0..3 {
                    self.fnew[d][k] += f[d] as f32;
                }
            }
            return r.virial;
        }
        let rc = el.r_cutoff;
        let rc2 = rc * rc;
        let ncg = l.map(|li| (li / rc).floor() as usize);
        let brute = ncg.iter().any(|&c| c < 3);
        let fp = [SyncPtr(self.fnew[0].as_mut_ptr()), SyncPtr(self.fnew[1].as_mut_ptr()), SyncPtr(self.fnew[2].as_mut_ptr())];
        let pos = &es.pos;
        let q = &es.q;
        let kk = &es.k;
        let pair = |a: usize, bidx: usize, s: [f32; 3], acc: &mut [f32; 3], w: &mut [f64; 3]| {
            let dx = pos[a][0] - (pos[bidx][0] + s[0]);
            let dy = pos[a][1] - (pos[bidx][1] + s[1]);
            let dz = pos[a][2] - (pos[bidx][2] + s[2]);
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < rc2 && r2 > 1e-12 {
                let r = r2.sqrt();
                let f = el.force(q[a], q[bidx], r) / r;
                acc[0] += f * dx;
                acc[1] += f * dy;
                acc[2] += f * dz;
                w[0] += (f * dx * dx) as f64;
                w[1] += (f * dy * dy) as f64;
                w[2] += (f * dz * dz) as f64;
            }
        };
        let add3 = |a: [f64; 3], b: [f64; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        if brute {
            let w = (0..m)
                .into_par_iter()
                .map(|a| {
                    let mut acc = [0f32; 3];
                    let mut w = [0f64; 3];
                    for bidx in 0..m {
                        if bidx == a {
                            continue;
                        }
                        // minimum image
                        let mut s = [0f32; 3];
                        for d in 0..3 {
                            let dd = pos[a][d] - pos[bidx][d];
                            s[d] = l[d] * (dd / l[d]).round();
                        }
                        pair(a, bidx, s, &mut acc, &mut w);
                    }
                    unsafe {
                        let k = kk[a] as usize;
                        *fp[0].ptr().add(k) += acc[0];
                        *fp[1].ptr().add(k) += acc[1];
                        *fp[2].ptr().add(k) += acc[2];
                    }
                    w
                })
                .reduce(|| [0f64; 3], add3);
            return w.map(|v| 0.5 * v);
        }
        // coarse cell grid for the charged particles
        let nct = ncg[0] * ncg[1] * ncg[2];
        let inv = [ncg[0] as f32 / l[0], ncg[1] as f32 / l[1], ncg[2] as f32 / l[2]];
        es.start.clear();
        es.start.resize(nct + 1, 0);
        for s in 0..m {
            let p = es.pos[s];
            let ix = ((p[0] * inv[0]) as usize).min(ncg[0] - 1);
            let iy = ((p[1] * inv[1]) as usize).min(ncg[1] - 1);
            let iz = ((p[2] * inv[2]) as usize).min(ncg[2] - 1);
            let c = (iz * ncg[1] + iy) * ncg[0] + ix;
            es.cell[s] = c as u32;
            es.start[c + 1] += 1;
        }
        for c in 0..nct {
            es.start[c + 1] += es.start[c];
        }
        {
            let mut fill = es.start.clone();
            for s in 0..m {
                let c = es.cell[s] as usize;
                es.order[fill[c] as usize] = s as u32;
                fill[c] += 1;
            }
        }
        let cell = &es.cell;
        let start = &es.start;
        let order = &es.order;
        let w = (0..m)
            .into_par_iter()
            .with_min_len(16)
            .map(|a| {
                let c = cell[a] as usize;
                let cx = c % ncg[0];
                let cy = (c / ncg[0]) % ncg[1];
                let cz = c / (ncg[0] * ncg[1]);
                let mut acc = [0f32; 3];
                let mut w = [0f64; 3];
                for dz in [-1isize, 0, 1] {
                    let (zz, sz) = wrap_idx(cz as isize + dz, ncg[2], l[2]);
                    for dy in [-1isize, 0, 1] {
                        let (yy, sy) = wrap_idx(cy as isize + dy, ncg[1], l[1]);
                        for dx in [-1isize, 0, 1] {
                            let (xx, sx) = wrap_idx(cx as isize + dx, ncg[0], l[0]);
                            let cc = (zz * ncg[1] + yy) * ncg[0] + xx;
                            for o in start[cc]..start[cc + 1] {
                                let bidx = order[o as usize] as usize;
                                if bidx != a {
                                    pair(a, bidx, [sx, sy, sz], &mut acc, &mut w);
                                }
                            }
                        }
                    }
                }
                unsafe {
                    let k = kk[a] as usize;
                    *fp[0].ptr().add(k) += acc[0];
                    *fp[1].ptr().add(k) += acc[1];
                    *fp[2].ptr().add(k) += acc[2];
                }
                w
            })
            .reduce(|| [0f64; 3], add3);
        w.map(|v| 0.5 * v)
    }

    /// Steepest-descent energy minimisation (conservative + bond + electrostatic forces),
    /// with the per-step displacement capped at `max_disp`.
    pub fn minimize(&mut self, steps: usize, max_disp: f32) {
        self.sync();
        for _ in 0..steps {
            self.drift_and_bin(0.0);
            self.build_perm();
            self.gather(0.0);
            self.compute_forces(false);
            let fnew = &self.fnew;
            let b = &mut self.cur;
            let l = self.lbox;
            let (xp, yp, zp) = (SyncPtr(b.x.as_mut_ptr()), SyncPtr(b.y.as_mut_ptr()), SyncPtr(b.z.as_mut_ptr()));
            (0..self.n).into_par_iter().with_min_len(8192).for_each(|i| unsafe {
                let f = [fnew[0][i], fnew[1][i], fnew[2][i]];
                let fm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                // step length 0.01 per unit force, capped
                let s = if fm * 0.01 > max_disp { max_disp / fm } else { 0.01 };
                *xp.ptr().add(i) = wrap(*xp.ptr().add(i) + s * f[0], l[0]);
                *yp.ptr().add(i) = wrap(*yp.ptr().add(i) + s * f[1], l[1]);
                *zp.ptr().add(i) = wrap(*zp.ptr().add(i) + s * f[2], l[2]);
            });
        }
        // re-establish consistent forces for the integrator
        self.drift_and_bin(0.0);
        self.build_perm();
        self.gather(0.0);
        self.compute_forces(true);
        self.adopt_new_forces();
    }

    pub fn kinetic_energy(&mut self) -> f64 {
        self.sync();
        let b = &self.cur;
        let m = &self.ff.mass;
        (0..self.n)
            .into_par_iter()
            .with_min_len(8192)
            .map(|i| {
                let v2 = b.vx[i] * b.vx[i] + b.vy[i] * b.vy[i] + b.vz[i] * b.vz[i];
                0.5 * (m[b.t[i] as usize] * v2) as f64
            })
            .sum()
    }

    pub fn temperature(&mut self) -> f64 {
        2.0 * self.kinetic_energy() / (3.0 * self.n as f64 - 3.0)
    }

    /// Full set of observables (more expensive than a time step; call sparingly).
    pub fn observables(&mut self) -> Observables {
        self.sync();
        let ctx = self.pair_ctx(false);
        let bc = self.bond_ctx();
        let start = &self.grid.start;
        let ncell = self.grid.ncells();
        let sums = (0..ncell)
            .into_par_iter()
            .with_min_len(64)
            .map(|c| {
                let mut runs = [Run::default(); 18];
                let nr = kernels::stencil_runs(&ctx, c, &mut runs);
                let mut acc = [0f64; 4];
                for i in start[c] as usize..start[c + 1] as usize {
                    let e = unsafe { kernels::energy_virial(&ctx, &bc, i, &runs[..nr]) };
                    for k in 0..4 {
                        acc[k] += e[k];
                    }
                }
                acc
            })
            .reduce(|| [0f64; 4], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]);
        // electrostatic virial (fnew is scratch here: we add into it and discard)
        let w_el: f64 = self.electrostatics().iter().sum::<f64>() + self.born().iter().sum::<f64>();
        let ch = self.chain_terms(false);
        let ke = self.kinetic_energy();
        let b = &self.cur;
        let mut mom = [0f64; 3];
        for i in 0..self.n {
            let m = self.ff.mass[b.t[i] as usize] as f64;
            mom[0] += m * b.vx[i] as f64;
            mom[1] += m * b.vy[i] as f64;
            mom[2] += m * b.vz[i] as f64;
        }
        let (mut uc, mut wc, mut ub, mut wb) = (0.5 * sums[0], 0.5 * sums[1], 0.5 * sums[2], 0.5 * sums[3]);
        if self.topo.has_chain_terms() {
            uc += ch.u_excl;
            wc += ch.w_excl.iter().sum::<f64>();
            ub += ch.u_bend;
            wb += ch.w_bend.iter().sum::<f64>();
        }
        let v = self.volume();
        Observables {
            step: self.step,
            temperature: 2.0 * ke / (3.0 * self.n as f64 - 3.0),
            pressure: (2.0 * ke + wc + wb + w_el) / (3.0 * v),
            u_conservative: uc,
            u_bond: ub,
            virial_conservative: wc,
            virial_bond: wb,
            virial_elec: w_el,
            momentum: mom,
        }
    }

    /// Diagonal of the configurational virial tensor W_aa = sum_pairs r_a F_a
    /// (conservative + bond + electrostatic) at the current positions. The
    /// electrostatic part is the one of the last force evaluation (same positions).
    pub fn virial_diag(&mut self) -> [f64; 3] {
        let ctx = self.pair_ctx(false);
        let bc = self.bond_ctx();
        let start = &self.grid.start;
        let ncell = self.grid.ncells();
        let w = (0..ncell)
            .into_par_iter()
            .with_min_len(64)
            .map(|c| {
                let mut runs = [Run::default(); 18];
                let nr = kernels::stencil_runs(&ctx, c, &mut runs);
                let mut acc = [0f64; 6];
                for i in start[c] as usize..start[c + 1] as usize {
                    let e = unsafe { kernels::virial_diag(&ctx, &bc, i, &runs[..nr]) };
                    for k in 0..6 {
                        acc[k] += e[k];
                    }
                }
                acc
            })
            .reduce(|| [0f64; 6], |a, b| std::array::from_fn(|k| a[k] + b[k]));
        let el = self.last_elec_vir;
        if self.topo.has_chain_terms() {
            let ch = self.last_chain.virial();
            return [0.5 * (w[0] + w[3]) + el[0] + ch[0], 0.5 * (w[1] + w[4]) + el[1] + ch[1], 0.5 * (w[2] + w[5]) + el[2] + ch[2]];
        }
        [0.5 * (w[0] + w[3]) + el[0], 0.5 * (w[1] + w[4]) + el[1], 0.5 * (w[2] + w[5]) + el[2]]
    }

    /// Request a scaling of the box and all positions by `s` (affine, per axis); it is
    /// applied at the start of the next step. Used by the barostat.
    pub fn rescale(&mut self, s: [f64; 3]) {
        self.pending_scale = Some(match self.pending_scale {
            Some(p) => [p[0] * s[0], p[1] * s[1], p[2] * s[2]],
            None => s,
        });
    }

    /// Scale box and positions and rebuild the cell grid (positions are re-binned by
    /// the following drift).
    fn apply_scale(&mut self, s: [f64; 3]) {
        let l = [0, 1, 2].map(|d| (self.lbox[d] as f64 * s[d]) as f32);
        let f = s.map(|v| v as f32);
        let b = &mut self.cur;
        let (xp, yp, zp) = (SyncPtr(b.x.as_mut_ptr()), SyncPtr(b.y.as_mut_ptr()), SyncPtr(b.z.as_mut_ptr()));
        (0..self.n).into_par_iter().with_min_len(8192).for_each(|i| unsafe {
            *xp.ptr().add(i) = wrap(*xp.ptr().add(i) * f[0], l[0]);
            *yp.ptr().add(i) = wrap(*yp.ptr().add(i) * f[1], l[1]);
            *zp.ptr().add(i) = wrap(*zp.ptr().add(i) * f[2], l[2]);
        });
        self.lbox = l;
        self.grid = CellGrid::new(l, 1.0);
        let ncell = self.grid.ncells();
        if self.counts.len() != ncell {
            self.counts = (0..ncell).map(|_| AtomicU32::new(0)).collect();
        }
    }

    /// Positions in id order.
    pub fn positions_by_id(&self) -> Vec<[f32; 3]> {
        let b = &self.cur;
        (0..self.n)
            .into_par_iter()
            .map(|id| {
                let k = self.idx_of[id] as usize;
                [b.x[k], b.y[k], b.z[k]]
            })
            .collect()
    }

    pub fn velocities_by_id(&mut self) -> Vec<[f32; 3]> {
        self.sync();
        let b = &self.cur;
        (0..self.n)
            .into_par_iter()
            .map(|id| {
                let k = self.idx_of[id] as usize;
                [b.vx[k], b.vy[k], b.vz[k]]
            })
            .collect()
    }

    pub fn types_by_id(&self) -> Vec<i32> {
        let b = &self.cur;
        (0..self.n).map(|id| b.t[self.idx_of[id] as usize]).collect()
    }

    /// Current forces (sorted order) – for tests.
    pub fn forces_by_id(&mut self) -> Vec<[f32; 3]> {
        self.sync();
        let b = &self.cur;
        (0..self.n)
            .map(|id| {
                let k = self.idx_of[id] as usize;
                [b.fx[k], b.fy[k], b.fz[k]]
            })
            .collect()
    }

    /// Recompute the forces of the current configuration with the scalar or the SIMD
    /// kernel (for verification); returns forces by id.
    pub fn recompute_forces_by_id(&mut self, simd: bool) -> Vec<[f32; 3]> {
        self.sync();
        let keep = self.use_avx2;
        self.use_avx2 = simd && keep;
        self.compute_forces(true);
        self.use_avx2 = keep;
        (0..self.n)
            .map(|id| {
                let k = self.idx_of[id] as usize;
                [self.fnew[0][k], self.fnew[1][k], self.fnew[2][k]]
            })
            .collect()
    }
}

#[inline(always)]
fn wrap_idx(c: isize, n: usize, l: f32) -> (usize, f32) {
    if c < 0 {
        (n - 1, -l)
    } else if c >= n as isize {
        (0, l)
    } else {
        (c as usize, 0.0)
    }
}

impl Simulator for Engine {
    fn step(&mut self) {
        Engine::step(self)
    }
    fn sync(&mut self) {
        Engine::sync(self)
    }
    fn minimize(&mut self, steps: usize, max_disp: f32) {
        Engine::minimize(self, steps, max_disp)
    }
    fn observables(&mut self) -> Observables {
        Engine::observables(self)
    }
    fn temperature(&mut self) -> f64 {
        Engine::temperature(self)
    }
    fn positions_by_id(&mut self) -> Vec<[f32; 3]> {
        Engine::positions_by_id(self)
    }
    fn velocities_by_id(&mut self) -> Vec<[f32; 3]> {
        Engine::velocities_by_id(self)
    }
    fn types_by_id(&self) -> Vec<i32> {
        Engine::types_by_id(self)
    }
    fn topology(&self) -> &Topology {
        &self.topo
    }
    fn timers(&self) -> &Timers {
        &self.timers
    }
    fn backend(&self) -> String {
        format!("CPU ({} threads, {})", rayon::current_num_threads(), if self.use_avx2 { "AVX2/FMA" } else { "scalar" })
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn lbox(&self) -> [f32; 3] {
        self.lbox
    }
    fn step_virial(&mut self) -> [f64; 3] {
        Engine::step(self);
        let t = Instant::now();
        let w = Engine::virial_diag(self);
        self.timers.pair += t.elapsed().as_secs_f64();
        w
    }
    fn rescale(&mut self, s: [f64; 3]) {
        Engine::rescale(self, s)
    }
}
