//! CUDA backend (cargo feature `cudarc`): the complete GW-MVV time step runs on the GPU.
//!
//! The algorithm is the one of the CPU engine (see `engine.rs`): counting sort of the
//! particles by linked cell every step (deterministic order inside a cell), gather of
//! all particle data into sorted order, one thread per particle summing the full
//! 27-cell stencil (no atomics, no write conflicts) with the same symmetric
//! counter-based pair random numbers as the CPU code, bonds via an id -> slot map,
//! electrostatics of the charged fragments (thesis force on a coarse cell grid, or the Ewald
//! sum of Gaussian charge clouds on a mesh with cuFFT, see `ewald.rs`), and the final kick
//! of a step fused into the drift of the next. Kernels are compiled at run time with
//! NVRTC (`gpu_kernels.cu`); the host only transfers data for analysis frames.

use std::sync::Arc;
use std::time::Instant;

use cudarc::cufft::{CudaFft, sys as fft_sys};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::dielectric::Dielectric;
use crate::engine::{LocalPulse, Observables, Params, PotentialProfile, Simulator, Timers};
use crate::ewald::{self, GaussEwald};
use crate::forcefield::{ForceField, MAX_TYPES};
use crate::rng::{Rng, step_key};
use crate::system::{SystemSpec, Topology};

const SRC: &str = include_str!("gpu_kernels.cu");
/// Must match `BLOCK` in the CUDA source (shared-memory reductions).
const BLOCK: u32 = 128;

pub type GpuResult<T> = Result<T, String>;

fn err<E: std::fmt::Debug>(e: E) -> String {
    format!("{e:?}")
}

struct Kernels {
    local_pulse: CudaFunction,
    kick_drift_bin: CudaFunction,
    kick: CudaFunction,
    scan_blocks: CudaFunction,
    scan_bsum: CudaFunction,
    scan_add: CudaFunction,
    scatter: CudaFunction,
    cell_sort: CudaFunction,
    gather: CudaFunction,
    pair: CudaFunction,
    pair_vir: CudaFunction,
    chain: CudaFunction,
    elec_bin: CudaFunction,
    elec_forces: CudaFunction,
    pme_spread: CudaFunction,
    pme_convolve: CudaFunction,
    pme_gather: CudaFunction,
    pme_apply: CudaFunction,
    born_shells: CudaFunction,
    born_pairs: CudaFunction,
    born_forces: CudaFunction,
    eps_spread: CudaFunction,
    eps_nodes: CudaFunction,
    eps_faces: CudaFunction,
    eps_charge_k: CudaFunction,
    eps_pre_k: CudaFunction,
    eps_residual: CudaFunction,
    eps_pre_out: CudaFunction,
    eps_dir: CudaFunction,
    eps_apply: CudaFunction,
    eps_step: CudaFunction,
    eps_predict: CudaFunction,
    eps_field: CudaFunction,
    eps_bead_forces: CudaFunction,
    eps_phi_k: CudaFunction,
    eps_gather: CudaFunction,
    eps_add: CudaFunction,
    min_move: CudaFunction,
    kinetic: CudaFunction,
    scale_pos: CudaFunction,
}

/// Electrostatics with the local permittivity (see `born.rs`); needs the list of charged beads
/// of [`ElecDev`].
struct BornDev {
    /// permittivity, the Born energies of the two shells and f per type
    tab: CudaSlice<f32>,
    /// [W_xx, W_yy, W_zz, E]
    vir: CudaSlice<f64>,
    inv_eps_ref: f32,
    coupling: f32,
    pairs: Option<crate::born::Pairs>,
    /// per charged bead: (eps_1, eps_2, S_1, S_2), effective inverse permittivity, dU_pairs / ds
    state: CudaSlice<f32>,
    s_eff: CudaSlice<f32>,
    a: CudaSlice<f32>,
}

/// Excluded pairs and bending terms of chains (see `chain.rs`); only with such terms.
struct ChainDev {
    /// per CSR bond entry: 1 = repulsion of the pair taken out
    bex: CudaSlice<f32>,
    has_ex: bool,
    astart: CudaSlice<u32>,
    aent: CudaSlice<u32>,
    btab: CudaSlice<f32>,
    has_bend: bool,
}

/// Grid of the charged beads: cells at least as wide as the reach of their pair forces (the
/// thesis cut-off, or with the mesh Ewald sum the pair term of the local permittivity); a direct
/// sum over all charged beads where nothing needs the grid or it would have fewer than 3 cells.
fn ion_grid(l: [f32; 3], r_cutoff: f32, mesh: bool, pair_cut: Option<f32>) -> ([i32; 3], [f32; 3], bool) {
    let reach = if mesh { pair_cut.unwrap_or(0.0) } else { r_cutoff };
    let g = l.map(|x| if reach > 0.0 { (x / reach).floor() as i32 } else { 1 });
    let brute = reach == 0.0 || g.iter().any(|&c| c < 3);
    let g = if brute { [1, 1, 1] } else { g };
    (g, [g[0] as f32 / l[0], g[1] as f32 / l[1], g[2] as f32 / l[2]], brute)
}

struct ElecDev {
    m: usize,
    ids: CudaSlice<u32>,
    q: CudaSlice<f32>,
    cell: CudaSlice<u32>,
    count: CudaSlice<u32>,
    start: CudaSlice<u32>,
    cursor: CudaSlice<u32>,
    sorted: CudaSlice<u32>,
    pos: CudaSlice<f32>,
    k: CudaSlice<u32>,
    vir: CudaSlice<f64>,
    g: [i32; 3],
    ig: [f32; 3],
    brute: bool,
    ncell: usize,
    coupling: f32,
    exponent: f32,
    r_damping: f32,
    c_damping: f32,
    f_max: f32,
    r_cutoff: f32,
    pme: Option<PmeDev>,
    /// With the mesh sum: solve for the potential with the local permittivity instead.
    eps: Option<EpsDev>,
}

/// Long-range sum with the local permittivity on the mesh of [`PmeDev`] (`dielectric.rs`).
struct EpsDev {
    par: Dielectric,
    /// permittivity per type
    tab: CudaSlice<f32>,
    /// per node: permittivity, 1 / (sum of the weights), permittivity of the faces towards +x, +y, +z
    epc: CudaSlice<f32>,
    iden: CudaSlice<f32>,
    ex: CudaSlice<f32>,
    ey: CudaSlice<f32>,
    ez: CudaSlice<f32>,
    /// potential (kept from step to step as the start of the next solution) and the vectors of the solver
    phi: CudaSlice<f32>,
    r: CudaSlice<f32>,
    p: CudaSlice<f32>,
    ap: CudaSlice<f32>,
    /// (dU / d eps) / W of the nodes and the same times eps (`ga`: during the solution the scaling
    /// eps^-a of the preconditioner)
    ga: CudaSlice<f32>,
    gb: CudaSlice<f32>,
    /// transform of the spread charges
    cq: CudaSlice<fft_sys::float2>,
    /// potentials of the last two steps and the number that is stored (start of the next solution)
    old1: CudaSlice<f32>,
    old2: CudaSlice<f32>,
    stored: u32,
    /// means of the last three potentials
    means: [f32; 3],
    /// uniform field of a slab, its residual and search direction, the fields of the last two steps
    sc: CudaSlice<f64>,
    /// sums of every iteration (layout in the CUDA source)
    hist: CudaSlice<f64>,
    /// net force
    accf: CudaSlice<f64>,
    /// [filter part of W_xx, W_yy, W_zz, field sums T_x, T_y, T_z, (1/2) sum q phi]
    vir: CudaSlice<f64>,
    /// iterations the last time steps needed (the next one runs their maximum before it looks)
    recent: [u32; 8],
    cursor: usize,
    /// mean of the potential, taken out at the next solution
    phi_mean: f32,
    last_iterations: u32,
    last_residual: f64,
}

impl EpsDev {
    fn new(s: &Arc<CudaStream>, par: Dielectric, k: [i32; 3]) -> GpuResult<Self> {
        let nreal = (k[0] * k[1] * k[2]) as usize;
        let ncplx = (k[0] * k[1] * (k[2] / 2 + 1)) as usize;
        let z = || s.alloc_zeros::<f32>(nreal).map_err(err);
        let mut tab = vec![par.eps_ref; MAX_TYPES];
        tab[..par.eps.len()].copy_from_slice(&par.eps);
        Ok(EpsDev {
            tab: s.clone_htod(&tab).map_err(err)?,
            epc: z()?,
            iden: z()?,
            ex: z()?,
            ey: z()?,
            ez: z()?,
            phi: z()?,
            r: z()?,
            p: z()?,
            ap: z()?,
            ga: z()?,
            gb: z()?,
            cq: s.alloc_zeros::<fft_sys::float2>(ncplx).map_err(err)?,
            old1: z()?,
            old2: z()?,
            stored: 0,
            means: [0.0; 3],
            sc: s.alloc_zeros::<f64>(5).map_err(err)?,
            hist: s.alloc_zeros::<f64>(4 + 5 * (par.max_iter as usize + 2)).map_err(err)?,
            accf: s.alloc_zeros::<f64>(3).map_err(err)?,
            vir: s.alloc_zeros::<f64>(8).map_err(err)?,
            recent: [8.min(par.max_iter); 8],
            cursor: 0,
            phi_mean: 0.0,
            last_iterations: 0,
            last_residual: 0.0,
            par,
        })
    }
}

/// Must match `PME_ORDER` in the CUDA source.
const PME_ORDER: usize = 6;

/// Mesh Ewald sum of Gaussian charge clouds (see `ewald.rs`).
struct PmeDev {
    ew: GaussEwald,
    k: [i32; 3],
    r2c: CudaFft,
    c2r: CudaFft,
    mesh: CudaSlice<f32>,
    cmesh: CudaSlice<fft_sys::float2>,
    bmod: [CudaSlice<f32>; 3],
    fbuf: CudaSlice<f32>,
    /// [sum q z, sum F_x, sum F_y, sum F_z]
    acc: CudaSlice<f64>,
    /// [W_xx, W_yy, W_zz, E] of the mesh sum
    vir: CudaSlice<f64>,
    q_tot: f32,
    slab: bool,
}

/// Empty height above a slab in units of the box height (mesh box = (1 + gap) * L_z).
const SLAB_GAP: f32 = 2.0;

impl PmeDev {
    fn mesh_box(lbox: [f32; 3], slab: bool) -> [f32; 3] {
        [lbox[0], lbox[1], if slab { lbox[2] * (1.0 + SLAB_GAP) } else { lbox[2] }]
    }

    fn new(s: &Arc<CudaStream>, ew: GaussEwald, lbox: [f32; 3], slab: bool, m: usize, q_tot: f32) -> GpuResult<Self> {
        let lmesh = Self::mesh_box(lbox, slab);
        let kd = ewald::mesh_dims(lmesh.map(|x| x as f64), ew.h_max as f64);
        let k = kd.map(|x| x as i32);
        let nreal = kd[0] * kd[1] * kd[2];
        let ncplx = kd[0] * kd[1] * (kd[2] / 2 + 1);
        let up = |d: usize| s.clone_htod(&ewald::bspline_moduli(kd[d], PME_ORDER)).map_err(err);
        Ok(PmeDev {
            ew,
            k,
            r2c: CudaFft::plan_3d(k[0], k[1], k[2], fft_sys::cufftType::CUFFT_R2C, s.clone()).map_err(err)?,
            c2r: CudaFft::plan_3d(k[0], k[1], k[2], fft_sys::cufftType::CUFFT_C2R, s.clone()).map_err(err)?,
            mesh: s.alloc_zeros::<f32>(nreal).map_err(err)?,
            cmesh: s.alloc_zeros::<fft_sys::float2>(ncplx).map_err(err)?,
            bmod: [up(0)?, up(1)?, up(2)?],
            fbuf: s.alloc_zeros::<f32>(4 * m.max(1)).map_err(err)?,
            acc: s.alloc_zeros::<f64>(4).map_err(err)?,
            vir: s.alloc_zeros::<f64>(4).map_err(err)?,
            q_tot,
            slab,
        })
    }

    /// The mesh still fits a (rescaled) box if its spacing is at most 5 % above and the
    /// mesh not more than a third finer than needed.
    fn fits(&self, lbox: [f32; 3]) -> bool {
        let l = Self::mesh_box(lbox, self.slab);
        (0..3).all(|d| {
            let h = l[d] / self.k[d] as f32;
            h <= 1.05 * self.ew.h_max && h >= 0.66 * self.ew.h_max
        })
    }
}

pub struct GpuEngine {
    pub ff: ForceField,
    pub topo: Topology,
    pub lbox: [f32; 3],
    pub n: usize,
    pub params: Params,
    pub step: u64,
    /// Synchronise after every phase to fill the per-phase timers (slower).
    pub profile: bool,
    pub timers: Timers,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    k: Kernels,
    // particle data in sorted order, float4 = 4 x f32
    pos: CudaSlice<f32>,
    vel: CudaSlice<f32>,
    frc: CudaSlice<f32>,
    fnew: CudaSlice<f32>,
    pos2: CudaSlice<f32>,
    vel2: CudaSlice<f32>,
    frc2: CudaSlice<f32>,
    vt: CudaSlice<f32>,
    // cell list
    cell: CudaSlice<u32>,
    count: CudaSlice<u32>,
    start: CudaSlice<u32>,
    cursor: CudaSlice<u32>,
    bsum: CudaSlice<u32>,
    perm: CudaSlice<u32>,
    idx_of: CudaSlice<u32>,
    nc: [i32; 3],
    inv_cs: [f32; 3],
    ncell: usize,
    // topology / tables
    bstart: CudaSlice<u32>,
    bpartner: CudaSlice<u32>,
    atab: CudaSlice<f32>,
    /// bond rest length / spring constant per CSR entry
    br0: CudaSlice<f32>,
    bk: CudaSlice<f32>,
    inv_mass: CudaSlice<f32>,
    mass: CudaSlice<f32>,
    vir: CudaSlice<f64>,
    kin: CudaSlice<f64>,
    /// one byte per bead id: 1 = frozen (no motion, zero velocity)
    frozen: CudaSlice<u8>,
    /// number of frozen beads (they carry no kinetic degrees of freedom)
    n_frozen: usize,
    pulse: Option<LocalPulse>,
    elec: Option<ElecDev>,
    born: Option<BornDev>,
    chain: Option<ChainDev>,
    types_by_id: Vec<i32>,
    pending_kick: bool,
    /// Box scaling requested by the barostat, applied at the start of the next step.
    pending_scale: Option<[f64; 3]>,
    device_name: String,
    mark: Instant,
}

fn cfg(n: usize, block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: ((n as u32).div_ceil(block).max(1), 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

impl GpuEngine {
    pub fn new(spec: SystemSpec, ff: ForceField, params: Params, device: usize) -> GpuResult<Self> {
        let n = spec.n();
        let lbox = spec.lbox;
        let ctx = CudaContext::new(device).map_err(err)?;
        // single stream: no need for cudarc's per-buffer event tracking
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.default_stream();
        let device_name = ctx.name().unwrap_or_else(|_| "CUDA device".into());
        let (maj, min) = ctx.compute_capability().map_err(err)?;
        let arch: &'static str = Box::leak(format!("sm_{maj}{min}").into_boxed_str());
        let ptx = compile_ptx_with_opts(
            SRC,
            CompileOptions { arch: Some(arch), fmad: Some(true), options: vec!["-std=c++17".into()], ..Default::default() },
        )
        .map_err(|e| format!("NVRTC: {e:?}"))?;
        let module = ctx.load_module(ptx).map_err(err)?;
        let f = |name: &str| module.load_function(name).map_err(err);
        let k = Kernels {
            kick_drift_bin: f("kick_drift_bin")?,
            kick: f("kick")?,
            scan_blocks: f("scan_blocks")?,
            scan_bsum: f("scan_bsum")?,
            scan_add: f("scan_add")?,
            scatter: f("scatter")?,
            cell_sort: f("cell_sort")?,
            gather: f("gather")?,
            pair: f("pair_forces")?,
            pair_vir: f("pair_forces_virial")?,
            chain: f("chain_forces")?,
            elec_bin: f("elec_bin")?,
            elec_forces: f("elec_forces")?,
            pme_spread: f("pme_spread")?,
            pme_convolve: f("pme_convolve")?,
            pme_gather: f("pme_gather")?,
            pme_apply: f("pme_apply")?,
            born_shells: f("born_shells")?,
            born_pairs: f("born_pairs")?,
            born_forces: f("born_forces")?,
            eps_spread: f("eps_spread")?,
            eps_nodes: f("eps_nodes")?,
            eps_faces: f("eps_faces")?,
            eps_charge_k: f("eps_charge_k")?,
            eps_pre_k: f("eps_pre_k")?,
            eps_residual: f("eps_residual")?,
            eps_pre_out: f("eps_pre_out")?,
            eps_dir: f("eps_dir")?,
            eps_apply: f("eps_apply")?,
            eps_step: f("eps_step")?,
            eps_predict: f("eps_predict")?,
            eps_field: f("eps_field")?,
            eps_bead_forces: f("eps_bead_forces")?,
            eps_phi_k: f("eps_phi_k")?,
            eps_gather: f("eps_gather")?,
            eps_add: f("eps_add")?,
            min_move: f("min_move")?,
            kinetic: f("kinetic")?,
            scale_pos: f("scale_pos")?,
            local_pulse: f("local_pulse")?,
        };

        // ---- host side initial state (identical to the CPU engine)
        let mut rng = Rng::new(params.seed ^ 0xA5A5_5A5A_1234_4321);
        let mut pos = vec![0f32; 4 * n];
        let mut vel = vec![0f32; 4 * n];
        let mut p = [0f64; 3];
        let mut mtot = 0f64;
        for i in 0..n {
            let t = spec.ptype[i];
            for d in 0..3 {
                pos[4 * i + d] = if d == 2 && params.wall_z {
                    spec.pos[i][d].clamp(0.0, lbox[d] * 0.9999999)
                } else {
                    wrap(spec.pos[i][d], lbox[d])
                };
            }
            pos[4 * i + 3] = f32::from_bits(t as u32);
            let m = ff.mass[t as usize] as f64;
            let s = (ff.kt as f64 / m).sqrt();
            let v = [rng.normal() * s, rng.normal() * s, rng.normal() * s];
            for d in 0..3 {
                vel[4 * i + d] = v[d] as f32;
                p[d] += m * v[d];
            }
            vel[4 * i + 3] = f32::from_bits(i as u32);
            mtot += m;
        }
        for i in 0..n {
            for d in 0..3 {
                vel[4 * i + d] -= (p[d] / mtot) as f32;
            }
        }
        let nc = lbox.map(|l| (l / 1.0).floor() as i32);
        assert!(nc.iter().all(|&c| c >= 3), "box must be at least 3 r_c wide");
        let inv_cs = [nc[0] as f32 / lbox[0], nc[1] as f32 / lbox[1], nc[2] as f32 / lbox[2]];
        let ncell = (nc[0] * nc[1] * nc[2]) as usize;
        assert!(ncell <= 1024 * 1024, "too many cells for the two-level scan");

        let a = ff.a_table();
        let b = ff.bond_r0_table();
        let flat = |t: [[f32; MAX_TYPES]; MAX_TYPES]| -> Vec<f32> { t.iter().flatten().copied().collect() };
        let mut inv_mass = vec![1f32; MAX_TYPES];
        let mut mass = vec![1f32; MAX_TYPES];
        for (t, &m) in ff.mass.iter().enumerate() {
            inv_mass[t] = 1.0 / m;
            mass[t] = m;
        }
        let s = &stream;
        let z32 = |len: usize| s.alloc_zeros::<f32>(len.max(1)).map_err(err);
        let zu = |len: usize| s.alloc_zeros::<u32>(len.max(1)).map_err(err);
        let up_u = |v: &[u32]| if v.is_empty() { s.alloc_zeros::<u32>(1).map_err(err) } else { s.clone_htod(v).map_err(err) };

        let elec = if ff.has_charges() {
            let el = ff.elec.clone().unwrap();
            let ids: Vec<u32> = (0..n as u32).filter(|&i| ff.charge[spec.ptype[i as usize] as usize] != 0.0).collect();
            let q: Vec<f32> = ids.iter().map(|&i| el.c_effective * ff.charge[spec.ptype[i as usize] as usize]).collect();
            let m = ids.len();
            let pair_cut = ff.born.as_ref().and_then(|b| b.pairs).map(|p| p.r_cut);
            let (g, ig, brute) = ion_grid(lbox, el.r_cutoff, el.ewald.is_some(), pair_cut);
            let nce = (g[0] * g[1] * g[2]) as usize;
            let pme = match el.ewald {
                Some(ew) => Some(PmeDev::new(s, ew, lbox, params.wall_z, m, q.iter().sum())?),
                None => None,
            };
            let eps = match (&ff.dielectric, &pme) {
                (Some(par), Some(p)) => {
                    assert!(!p.slab || p.q_tot.abs() < 1e-3, "the local permittivity on the mesh needs a neutral system between walls (net charge {})", p.q_tot);
                    Some(EpsDev::new(s, par.clone(), p.k)?)
                }
                (Some(_), None) => return Err("the local permittivity on the mesh needs the mesh Ewald sum (--elec ewald)".into()),
                _ => None,
            };
            Some(ElecDev {
                m,
                ids: up_u(&ids)?,
                q: s.clone_htod(&q).map_err(err)?,
                cell: zu(m)?,
                count: zu(nce)?,
                start: zu(nce + 1)?,
                cursor: zu(nce)?,
                sorted: zu(m)?,
                pos: z32(4 * m)?,
                k: zu(m)?,
                vir: s.alloc_zeros::<f64>(3).map_err(err)?,
                g,
                ig,
                brute,
                ncell: nce,
                coupling: el.coupling,
                exponent: el.exponent,
                r_damping: el.r_damping,
                c_damping: el.c_damping,
                f_max: el.f_max,
                r_cutoff: el.r_cutoff,
                pme,
                eps,
            })
        } else {
            None
        };

        let born = match (&ff.born, &elec) {
            (Some(bt), Some(e)) => {
                assert!(lbox.iter().all(|&l| l >= 4.0), "the Born term with the local permittivity needs a box of at least 4 r_c");
                assert!(bt.pairs.is_none() || e.pme.is_some(), "the pair term of the local permittivity needs --elec ewald");
                Some(BornDev {
                    tab: s.clone_htod(&bt.table()).map_err(err)?,
                    vir: s.alloc_zeros::<f64>(4).map_err(err)?,
                    inv_eps_ref: bt.inv_eps_ref,
                    coupling: bt.coupling,
                    pairs: bt.pairs,
                    state: z32(4 * e.m)?,
                    s_eff: z32(e.m)?,
                    a: z32(e.m)?,
                })
            }
            _ => None,
        };

        let (br0, bk) = spec.topo.resolved_bond_params(&spec.ptype, &b, ff.bond.k);
        let up_f = |v: &[f32]| if v.is_empty() { s.alloc_zeros::<f32>(1).map_err(err) } else { s.clone_htod(v).map_err(err) };
        let chain = if spec.topo.has_chain_terms() {
            let (astart, aent) = crate::chain::angle_csr(&spec.topo, n);
            Some(ChainDev {
                bex: up_f(&spec.topo.bond_excl)?,
                has_ex: !spec.topo.bond_excl.is_empty(),
                astart: up_u(&astart)?,
                aent: up_u(&aent)?,
                btab: up_f(&spec.topo.angle_tab)?,
                has_bend: !spec.topo.angles.is_empty(),
            })
        } else {
            None
        };
        let mut e = GpuEngine {
            pos: s.clone_htod(&pos).map_err(err)?,
            vel: s.clone_htod(&vel).map_err(err)?,
            frc: z32(4 * n)?,
            fnew: z32(4 * n)?,
            pos2: z32(4 * n)?,
            vel2: z32(4 * n)?,
            frc2: z32(4 * n)?,
            vt: z32(4 * n)?,
            cell: zu(n)?,
            count: zu(ncell)?,
            start: zu(ncell + 1)?,
            cursor: zu(ncell)?,
            bsum: zu(1024)?,
            perm: zu(n)?,
            idx_of: zu(n)?,
            nc,
            inv_cs,
            ncell,
            bstart: up_u(&spec.topo.bond_start)?,
            bpartner: up_u(&spec.topo.bond_partner)?,
            atab: s.clone_htod(&[flat(a), flat(ff.gamma_scale_table())].concat()).map_err(err)?,
            br0: up_f(&br0)?,
            bk: up_f(&bk)?,
            inv_mass: s.clone_htod(&inv_mass).map_err(err)?,
            frozen: s.alloc_zeros::<u8>(n.max(1)).map_err(err)?,
            n_frozen: 0,
            pulse: None,
            mass: s.clone_htod(&mass).map_err(err)?,
            vir: s.alloc_zeros::<f64>(8).map_err(err)?,
            kin: s.alloc_zeros::<f64>(4).map_err(err)?,
            elec,
            born,
            chain,
            types_by_id: spec.ptype.clone(),
            topo: spec.topo,
            ff,
            lbox,
            n,
            params,
            step: 0,
            profile: false,
            timers: Timers::default(),
            _ctx: ctx.clone(),
            stream: stream.clone(),
            k,
            pending_kick: false,
            pending_scale: None,
            device_name,
            mark: Instant::now(),
        };
        // initial sort + forces
        e.bin_and_sort(0.0, false)?;
        e.gather(0.0)?;
        e.forces(true, false, false)?;
        std::mem::swap(&mut e.frc, &mut e.fnew);
        e.stream.synchronize().map_err(err)?;
        Ok(e)
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Exclusive scan of `count[0..len]` into `start` (+ `start[len] = total`) and `cursor`.
    fn scan(stream: &Arc<CudaStream>, k: &Kernels, len: usize, count: &CudaSlice<u32>, start: &mut CudaSlice<u32>, cursor: &mut CudaSlice<u32>, bsum: &mut CudaSlice<u32>, total: u32) -> GpuResult<()> {
        let nb = len.div_ceil(1024);
        let len_i = len as i32;
        let nb_i = nb as i32;
        let c1024 = LaunchConfig { grid_dim: (nb as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&k.scan_blocks).arg(&len_i).arg(count).arg(&mut *start).arg(&mut *bsum).launch(c1024).map_err(err)?;
            stream
                .launch_builder(&k.scan_bsum)
                .arg(&nb_i)
                .arg(&mut *bsum)
                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 })
                .map_err(err)?;
            stream.launch_builder(&k.scan_add).arg(&len_i).arg(&mut *start).arg(&*bsum).arg(&mut *cursor).arg(&total).launch(c1024).map_err(err)?;
        }
        Ok(())
    }

    /// (Kick +) drift + binning + counting sort into `perm` and cell `start`.
    fn bin_and_sort(&mut self, dt: f32, do_kick: bool) -> GpuResult<()> {
        let s = self.stream.clone();
        s.memset_zeros(&mut self.count).map_err(err)?;
        let n = self.n as i32;
        let dk = do_kick as i32;
        let wallz = self.params.wall_z as i32;
        let [lx, ly, lz] = self.lbox;
        let [nx, ny, nz] = self.nc;
        let [icx, icy, icz] = self.inv_cs;
        unsafe {
            s.launch_builder(&self.k.kick_drift_bin)
                .arg(&n)
                .arg(&mut self.pos)
                .arg(&mut self.vel)
                .arg(&self.frc)
                .arg(&self.fnew)
                .arg(&self.inv_mass)
                .arg(&dt)
                .arg(&dk)
                .arg(&lx)
                .arg(&ly)
                .arg(&lz)
                .arg(&nx)
                .arg(&ny)
                .arg(&nz)
                .arg(&icx)
                .arg(&icy)
                .arg(&icz)
                .arg(&mut self.cell)
                .arg(&mut self.count)
                .arg(&wallz)
                .arg(&self.frozen)
                .launch(cfg(self.n, 256))
                .map_err(err)?;
        }
        if do_kick {
            std::mem::swap(&mut self.frc, &mut self.fnew);
        }
        Self::phase(self.profile, &self.stream, &mut self.mark, &mut self.timers, 0)?;
        Self::scan(&s, &self.k, self.ncell, &self.count, &mut self.start, &mut self.cursor, &mut self.bsum, self.n as u32)?;
        let nce = self.ncell as i32;
        unsafe {
            s.launch_builder(&self.k.scatter).arg(&n).arg(&self.cell).arg(&mut self.cursor).arg(&mut self.perm).launch(cfg(self.n, 256)).map_err(err)?;
            s.launch_builder(&self.k.cell_sort).arg(&nce).arg(&self.start).arg(&mut self.perm).launch(cfg(self.ncell, 128)).map_err(err)?;
        }
        Self::phase(self.profile, &self.stream, &mut self.mark, &mut self.timers, 1)
    }

    /// Permute all particle data into cell order; predicted velocities.
    fn gather(&mut self, ldt: f32) -> GpuResult<()> {
        let n = self.n as i32;
        unsafe {
            self.stream
                .launch_builder(&self.k.gather)
                .arg(&n)
                .arg(&self.perm)
                .arg(&self.pos)
                .arg(&self.vel)
                .arg(&self.frc)
                .arg(&mut self.pos2)
                .arg(&mut self.vel2)
                .arg(&mut self.frc2)
                .arg(&mut self.vt)
                .arg(&mut self.idx_of)
                .arg(&self.inv_mass)
                .arg(&ldt)
                .arg(&self.frozen)
                .launch(cfg(self.n, 256))
                .map_err(err)?;
        }
        std::mem::swap(&mut self.pos, &mut self.pos2);
        std::mem::swap(&mut self.vel, &mut self.vel2);
        std::mem::swap(&mut self.frc, &mut self.frc2);
        Self::phase(self.profile, &self.stream, &mut self.mark, &mut self.timers, 2)
    }

    /// Pair + bond (+ electrostatic) forces into `fnew` (or, with `scratch`, into a
    /// scratch buffer); with `virial` energies and the diagonal virial are accumulated in
    /// `vir` (and the electrostatic one in `elec.vir`).
    fn forces(&mut self, thermostat: bool, virial: bool, scratch: bool) -> GpuResult<()> {
        let s = self.stream.clone();
        let n = self.n as i32;
        let [lx, ly, lz] = self.lbox;
        let [nx, ny, nz] = self.nc;
        let [icx, icy, icz] = self.inv_cs;
        // with walls in z there are no periodic images in z: a huge image length makes every
        // shift in z move the partner out of range
        let lz = if self.params.wall_z { 1.0e9f32 } else { lz };
        let gamma = if thermostat { self.ff.gamma } else { 0.0 };
        let sigdt = if thermostat { self.ff.sigma() / self.params.dt.sqrt() } else { 0.0 };
        let key = step_key(self.params.seed, self.step);
        if virial {
            s.memset_zeros(&mut self.vir).map_err(err)?;
        }
        let fout = if scratch { &mut self.frc2 } else { &mut self.fnew };
        let func = if virial { &self.k.pair_vir } else { &self.k.pair };
        unsafe {
            s.launch_builder(func)
                .arg(&n)
                .arg(&self.pos)
                .arg(&self.vt)
                .arg(&self.start)
                .arg(&nx)
                .arg(&ny)
                .arg(&nz)
                .arg(&icx)
                .arg(&icy)
                .arg(&icz)
                .arg(&lx)
                .arg(&ly)
                .arg(&lz)
                .arg(&self.atab)
                .arg(&gamma)
                .arg(&sigdt)
                .arg(&key)
                .arg(&self.bstart)
                .arg(&self.bpartner)
                .arg(&self.idx_of)
                .arg(&self.bk)
                .arg(&self.br0)
                .arg(&mut *fout)
                .arg(&mut self.vir)
                .launch(cfg(self.n, BLOCK))
                .map_err(err)?;
        }
        if let Some(c) = self.chain.as_ref() {
            let (has_ex, has_bend, want) = (c.has_ex as i32, c.has_bend as i32, virial as i32);
            unsafe {
                s.launch_builder(&self.k.chain)
                    .arg(&n)
                    .arg(&self.pos)
                    .arg(&self.vt)
                    .arg(&self.idx_of)
                    .arg(&lx)
                    .arg(&ly)
                    .arg(&lz)
                    .arg(&self.atab)
                    .arg(&self.bstart)
                    .arg(&self.bpartner)
                    .arg(&c.bex)
                    .arg(&has_ex)
                    .arg(&c.astart)
                    .arg(&c.aent)
                    .arg(&c.btab)
                    .arg(&has_bend)
                    .arg(&mut *fout)
                    .arg(&mut self.vir)
                    .arg(&want)
                    .launch(cfg(self.n, 256))
                    .map_err(err)?;
            }
        }
        Self::phase(self.profile, &self.stream, &mut self.mark, &mut self.timers, 3)?;
        if let Some(e) = self.elec.as_mut() {
            let m = e.m as i32;
            s.memset_zeros(&mut e.count).map_err(err)?;
            if virial {
                s.memset_zeros(&mut e.vir).map_err(err)?;
            }
            let [gx, gy, gz] = e.g;
            let [igx, igy, igz] = e.ig;
            unsafe {
                s.launch_builder(&self.k.elec_bin)
                    .arg(&m)
                    .arg(&e.ids)
                    .arg(&e.q)
                    .arg(&self.idx_of)
                    .arg(&self.pos)
                    .arg(&gx)
                    .arg(&gy)
                    .arg(&gz)
                    .arg(&igx)
                    .arg(&igy)
                    .arg(&igz)
                    .arg(&mut e.cell)
                    .arg(&mut e.count)
                    .arg(&mut e.pos)
                    .arg(&mut e.k)
                    .launch(cfg(e.m, 128))
                    .map_err(err)?;
            }
            if e.eps.is_some() {
                Self::eps_forces(&s, &self.k, e, &self.pos, &mut *fout, self.n, self.lbox, virial, scratch, &mut self.timers)?;
            } else if let Some(p) = e.pme.as_mut() {
                // Gaussian charge clouds: spread, transform, multiply with the influence
                // function, transform back, interpolate the forces
                let [kx, ky, kz] = p.k;
                let lm = PmeDev::mesh_box(self.lbox, p.slab);
                let sc = [kx as f32 / lm[0], ky as f32 / lm[1], kz as f32 / lm[2]];
                let vol = lm[0] * lm[1] * lm[2];
                let pref = 4.0 * std::f32::consts::PI * p.ew.gamma / vol;
                let sig2 = p.ew.sigma * p.ew.sigma;
                let slab_pref = if p.slab { pref } else { 0.0 };
                let want = virial as i32;
                s.memset_zeros(&mut p.mesh).map_err(err)?;
                s.memset_zeros(&mut p.acc).map_err(err)?;
                if virial {
                    s.memset_zeros(&mut p.vir).map_err(err)?;
                }
                let ncplx = (kx * ky * (kz / 2 + 1)) as usize;
                unsafe {
                    s.launch_builder(&self.k.pme_spread)
                        .arg(&m)
                        .arg(&e.pos)
                        .arg(&kx)
                        .arg(&ky)
                        .arg(&kz)
                        .arg(&sc[0])
                        .arg(&sc[1])
                        .arg(&sc[2])
                        .arg(&mut p.mesh)
                        .arg(&mut p.acc)
                        .launch(cfg(e.m, 64))
                        .map_err(err)?;
                }
                p.r2c.exec_r2c(&p.mesh, &mut p.cmesh).map_err(err)?;
                unsafe {
                    s.launch_builder(&self.k.pme_convolve)
                        .arg(&kx)
                        .arg(&ky)
                        .arg(&kz)
                        .arg(&mut p.cmesh)
                        .arg(&p.bmod[0])
                        .arg(&p.bmod[1])
                        .arg(&p.bmod[2])
                        .arg(&lm[0])
                        .arg(&lm[1])
                        .arg(&lm[2])
                        .arg(&pref)
                        .arg(&sig2)
                        .arg(&want)
                        .arg(&mut p.vir)
                        .launch(cfg(ncplx, 256))
                        .map_err(err)?;
                }
                p.c2r.exec_c2r(&mut p.cmesh, &mut p.mesh).map_err(err)?;
                unsafe {
                    s.launch_builder(&self.k.pme_gather)
                        .arg(&m)
                        .arg(&e.pos)
                        .arg(&kx)
                        .arg(&ky)
                        .arg(&kz)
                        .arg(&sc[0])
                        .arg(&sc[1])
                        .arg(&sc[2])
                        .arg(&p.mesh)
                        .arg(&slab_pref)
                        .arg(&p.q_tot)
                        .arg(&mut p.fbuf)
                        .arg(&mut p.acc)
                        .launch(cfg(e.m, 64))
                        .map_err(err)?;
                    s.launch_builder(&self.k.pme_apply).arg(&m).arg(&p.fbuf).arg(&p.acc).arg(&e.k).arg(&mut *fout).launch(cfg(e.m, 128)).map_err(err)?;
                }
            } else {
                if !e.brute {
                    Self::scan(&s, &self.k, e.ncell, &e.count, &mut e.start, &mut e.cursor, &mut self.bsum, e.m as u32)?;
                    let nce = e.ncell as i32;
                    unsafe {
                        s.launch_builder(&self.k.scatter).arg(&m).arg(&e.cell).arg(&mut e.cursor).arg(&mut e.sorted).launch(cfg(e.m, 128)).map_err(err)?;
                        s.launch_builder(&self.k.cell_sort).arg(&nce).arg(&e.start).arg(&mut e.sorted).launch(cfg(e.ncell, 128)).map_err(err)?;
                    }
                }
                let brute = e.brute as i32;
                let want = virial as i32;
                unsafe {
                    s.launch_builder(&self.k.elec_forces)
                        .arg(&m)
                        .arg(&brute)
                        .arg(&e.pos)
                        .arg(&e.cell)
                        .arg(&e.start)
                        .arg(&e.sorted)
                        .arg(&e.k)
                        .arg(&gx)
                        .arg(&gy)
                        .arg(&gz)
                        .arg(&lx)
                        .arg(&ly)
                        .arg(&lz)
                        .arg(&e.coupling)
                        .arg(&e.exponent)
                        .arg(&e.r_damping)
                        .arg(&e.c_damping)
                        .arg(&e.f_max)
                        .arg(&e.r_cutoff)
                        .arg(&mut *fout)
                        .arg(&mut e.vir)
                        .arg(&want)
                        .launch(cfg(e.m * 32, BLOCK))
                        .map_err(err)?;
                }
            }
            if let Some(b) = self.born.as_mut() {
                // electrostatics with the local permittivity: surroundings, pairs, forces
                let want = virial as i32;
                if virial {
                    s.memset_zeros(&mut b.vir).map_err(err)?;
                }
                let grid = (e.m * 32, BLOCK);
                unsafe {
                    s.launch_builder(&self.k.born_shells)
                        .arg(&m)
                        .arg(&e.k)
                        .arg(&self.pos)
                        .arg(&self.start)
                        .arg(&nx)
                        .arg(&ny)
                        .arg(&nz)
                        .arg(&icx)
                        .arg(&icy)
                        .arg(&icz)
                        .arg(&lx)
                        .arg(&ly)
                        .arg(&lz)
                        .arg(&b.tab)
                        .arg(&b.inv_eps_ref)
                        .arg(&mut b.state)
                        .arg(&mut b.s_eff)
                        .launch(cfg(grid.0, grid.1))
                        .map_err(err)?;
                }
                if let Some(p) = b.pairs {
                    // the grid of charged beads (with the mesh sum nothing else sorts it)
                    if !e.brute {
                        Self::scan(&s, &self.k, e.ncell, &e.count, &mut e.start, &mut e.cursor, &mut self.bsum, e.m as u32)?;
                        let nce = e.ncell as i32;
                        unsafe {
                            s.launch_builder(&self.k.scatter).arg(&m).arg(&e.cell).arg(&mut e.cursor).arg(&mut e.sorted).launch(cfg(e.m, 128)).map_err(err)?;
                            s.launch_builder(&self.k.cell_sort).arg(&nce).arg(&e.start).arg(&mut e.sorted).launch(cfg(e.ncell, 128)).map_err(err)?;
                        }
                    }
                    let brute = e.brute as i32;
                    unsafe {
                        s.launch_builder(&self.k.born_pairs)
                            .arg(&m)
                            .arg(&brute)
                            .arg(&e.pos)
                            .arg(&e.cell)
                            .arg(&e.start)
                            .arg(&e.sorted)
                            .arg(&e.k)
                            .arg(&gx)
                            .arg(&gy)
                            .arg(&gz)
                            .arg(&lx)
                            .arg(&ly)
                            .arg(&lz)
                            .arg(&b.s_eff)
                            .arg(&b.coupling)
                            .arg(&p.sigma)
                            .arg(&p.r_on)
                            .arg(&p.r_cut)
                            .arg(&b.inv_eps_ref)
                            .arg(&mut b.a)
                            .arg(&mut *fout)
                            .arg(&mut b.vir)
                            .arg(&want)
                            .launch(cfg(grid.0, grid.1))
                            .map_err(err)?;
                    }
                }
                let use_a = b.pairs.is_some() as i32;
                unsafe {
                    s.launch_builder(&self.k.born_forces)
                        .arg(&m)
                        .arg(&e.k)
                        .arg(&self.pos)
                        .arg(&self.start)
                        .arg(&nx)
                        .arg(&ny)
                        .arg(&nz)
                        .arg(&icx)
                        .arg(&icy)
                        .arg(&icz)
                        .arg(&lx)
                        .arg(&ly)
                        .arg(&lz)
                        .arg(&b.tab)
                        .arg(&b.inv_eps_ref)
                        .arg(&b.state)
                        .arg(&b.a)
                        .arg(&use_a)
                        .arg(&mut *fout)
                        .arg(&mut b.vir)
                        .arg(&want)
                        .launch(cfg(grid.0, grid.1))
                        .map_err(err)?;
                }
            }
            Self::phase(self.profile, &self.stream, &mut self.mark, &mut self.timers, 4)?;
        }
        // forces() follows drift, and the step counter increments afterwards.
        // Never add the external force to scratch evaluations for diagnostics.
        if let Some(p) = self.pulse.filter(|_| thermostat && !scratch) {
            let amp = p.amplitude(self.step + 1) * self.ff.kt;
            if amp != 0.0 {
                let [x, y, z] = p.fractional;
                let inv = 1.0 / (p.radius * p.radius);
                unsafe {
                    s.launch_builder(&self.k.local_pulse)
                        .arg(&n).arg(&p.bead_type).arg(&self.pos).arg(&mut *fout)
                        .arg(&lx).arg(&ly).arg(&lz)
                        .arg(&(x * lx)).arg(&(y * ly)).arg(&(z * lz))
                        .arg(&inv).arg(&amp)
                        .launch(cfg(self.n, 256)).map_err(err)?;
                }
            }
        }
        Ok(())
    }

    /// Long-range electrostatics with the local permittivity (`dielectric.rs`): charges and
    /// permittivity onto the mesh, conjugate gradients for the potential from the one of the last
    /// step, forces on the charges and through the permittivity on all beads into `fout`. Needs the
    /// charged beads binned (`e.pos`, `e.k`). `scratch`: a second evaluation of the same positions
    /// (not counted in the statistics of the solver).
    #[allow(clippy::too_many_arguments)]
    fn eps_forces(s: &Arc<CudaStream>, k: &Kernels, e: &mut ElecDev, pos: &CudaSlice<f32>, fout: &mut CudaSlice<f32>, n: usize, lbox: [f32; 3], virial: bool, scratch: bool, timers: &mut Timers) -> GpuResult<()> {
        let m = e.m as i32;
        let (Some(p), Some(d)) = (e.pme.as_mut(), e.eps.as_mut()) else { return Err("no mesh for the local permittivity".into()) };
        let [kx, ky, kz] = p.k;
        let lm = PmeDev::mesh_box(lbox, p.slab);
        let sc = [kx as f32 / lm[0], ky as f32 / lm[1], kz as f32 / lm[2]];
        let h = [lm[0] / kx as f32, lm[1] / ky as f32, lm[2] / kz as f32];
        let (hx2, hy2, hz2) = (1.0 / (h[0] * h[0]), 1.0 / (h[1] * h[1]), 1.0 / (h[2] * h[2]));
        let (hxi, hyi, hzi) = (1.0 / h[0], 1.0 / h[1], 1.0 / h[2]);
        let nreal = (kx * ky * kz) as usize;
        let ncplx = (kx * ky * (kz / 2 + 1)) as usize;
        let (nm, ni) = (nreal as i32, n as i32);
        let dv = h[0] as f64 * h[1] as f64 * h[2] as f64;
        let slab = p.slab as i32;
        let want = virial as i32;
        let sig2 = p.ew.sigma * p.ew.sigma;
        let g0 = d.par.coupling;
        let (cm, ck) = (cfg(nreal, 256), cfg(ncplx, 256));
        let pi = std::f64::consts::PI;
        // charges: spread, filter in k space -> right-hand side 4 pi Q / dV
        s.memset_zeros(&mut p.mesh).map_err(err)?;
        s.memset_zeros(&mut p.acc).map_err(err)?;
        s.memset_zeros(&mut d.epc).map_err(err)?;
        s.memset_zeros(&mut d.iden).map_err(err)?;
        s.memset_zeros(&mut d.hist).map_err(err)?;
        s.memset_zeros(&mut d.accf).map_err(err)?;
        if virial {
            s.memset_zeros(&mut d.vir).map_err(err)?;
        }
        unsafe {
            s.launch_builder(&k.pme_spread).arg(&m).arg(&e.pos).arg(&kx).arg(&ky).arg(&kz).arg(&sc[0]).arg(&sc[1]).arg(&sc[2]).arg(&mut p.mesh).arg(&mut p.acc).launch(cfg(e.m, 64)).map_err(err)?;
        }
        p.r2c.exec_r2c(&p.mesh, &mut p.cmesh).map_err(err)?;
        let scale = (4.0 * pi / (dv * nreal as f64)) as f32;
        unsafe {
            s.launch_builder(&k.eps_charge_k)
                .arg(&kx).arg(&ky).arg(&kz).arg(&mut p.cmesh).arg(&mut d.cq)
                .arg(&p.bmod[0]).arg(&p.bmod[1]).arg(&p.bmod[2])
                .arg(&lm[0]).arg(&lm[1]).arg(&lm[2]).arg(&hx2).arg(&hy2).arg(&hz2).arg(&sig2).arg(&scale)
                .launch(ck).map_err(err)?;
        }
        p.c2r.exec_c2r(&mut p.cmesh, &mut p.mesh).map_err(err)?;
        // permittivity of nodes and faces
        let vol: f64 = lbox.iter().map(|&x| x as f64).product();
        let wbg = (d.par.background as f64 * n as f64 * dv / vol) as f32;
        unsafe {
            s.launch_builder(&k.eps_spread).arg(&ni).arg(pos).arg(&d.tab).arg(&kx).arg(&ky).arg(&kz).arg(&sc[0]).arg(&sc[1]).arg(&sc[2]).arg(&mut d.epc).arg(&mut d.iden).launch(cfg(n, 128)).map_err(err)?;
            s.launch_builder(&k.eps_nodes).arg(&nm).arg(&mut d.epc).arg(&mut d.iden).arg(&wbg).arg(&d.par.eps_ref).launch(cm).map_err(err)?;
            s.launch_builder(&k.eps_faces).arg(&kx).arg(&ky).arg(&kz).arg(&d.epc).arg(&mut d.ex).arg(&mut d.ey).arg(&mut d.ez).arg(&mut d.ga).arg(&d.par.precond).arg(&mut d.hist).launch(cm).map_err(err)?;
            // start: the potential of the last step or its continuation from the last two or three
            if !scratch {
                let c: [f32; 3] = match d.par.predict.min(d.stored.saturating_sub(1)) {
                    0 => [1.0, 0.0, 0.0],
                    1 => [2.0, -1.0, 0.0],
                    _ => [3.0, -3.0, 1.0],
                };
                s.launch_builder(&k.eps_predict).arg(&nm).arg(&mut d.phi).arg(&mut d.old1).arg(&mut d.old2).arg(&mut d.sc).arg(&c[0]).arg(&c[1]).arg(&c[2]).launch(cm).map_err(err)?;
                d.means = [d.phi_mean, d.means[0], d.means[1]];
                d.phi_mean = c[0] * d.means[0] + c[1] * d.means[1] + c[2] * d.means[2];
                d.stored = (d.stored + 1).min(3);
            }
            // residual of the start
            s.launch_builder(&k.eps_residual)
                .arg(&kx).arg(&ky).arg(&kz).arg(&hx2).arg(&hy2).arg(&hz2).arg(&hzi)
                .arg(&d.ex).arg(&d.ey).arg(&d.ez).arg(&d.ga).arg(&d.phi).arg(&mut p.mesh).arg(&mut d.r).arg(&d.sc).arg(&mut d.hist).arg(&slab)
                .launch(cm).map_err(err)?;
        }
        // smallest eigenvalue of the stencil for eps = 1 other than zero
        let k0 = (0..3).map(|a| { let x = (std::f32::consts::PI / p.k[a] as f32).sin() / h[a]; 4.0 * x * x }).fold(f32::INFINITY, f32::min);
        let inv_n = 1.0 / nreal as f32;
        let mzfac = -4.0 * pi / dv;
        let (tol, max_iter) = (d.par.tol as f64, d.par.max_iter);
        let tol2 = tol * tol;
        let mut done = 0u32;
        let mut target = if scratch { 0 } else { d.recent.iter().copied().max().unwrap_or(0).min(max_iter) };
        let (needed, resid) = loop {
            for it in done..target {
                let iti = it as i32;
                let shift = if it == 0 { d.phi_mean } else { 0.0 };
                p.r2c.exec_r2c(&p.mesh, &mut p.cmesh).map_err(err)?;
                unsafe {
                    s.launch_builder(&k.eps_pre_k).arg(&kx).arg(&ky).arg(&kz).arg(&mut p.cmesh).arg(&hx2).arg(&hy2).arg(&hz2).arg(&k0).arg(&inv_n).launch(ck).map_err(err)?;
                }
                p.c2r.exec_c2r(&mut p.cmesh, &mut p.mesh).map_err(err)?;
                unsafe {
                    s.launch_builder(&k.eps_pre_out).arg(&nm).arg(&mut p.mesh).arg(&d.ga).arg(&d.r).arg(&mut d.sc).arg(&mut d.hist).arg(&p.acc).arg(&mzfac).arg(&iti).arg(&slab).launch(cm).map_err(err)?;
                    s.launch_builder(&k.eps_dir).arg(&nm).arg(&p.mesh).arg(&mut d.p).arg(&mut d.sc).arg(&d.hist).arg(&iti).arg(&slab).launch(cm).map_err(err)?;
                    s.launch_builder(&k.eps_apply)
                        .arg(&kx).arg(&ky).arg(&kz).arg(&hx2).arg(&hy2).arg(&hz2).arg(&hzi)
                        .arg(&d.ex).arg(&d.ey).arg(&d.ez).arg(&d.p).arg(&mut d.ap).arg(&d.sc).arg(&mut d.hist).arg(&iti).arg(&slab)
                        .launch(cm).map_err(err)?;
                    s.launch_builder(&k.eps_step)
                        .arg(&nm).arg(&d.p).arg(&d.ap).arg(&mut d.phi).arg(&mut d.r).arg(&mut p.mesh).arg(&d.ga).arg(&mut d.sc).arg(&mut d.hist).arg(&shift).arg(&tol2).arg(&iti).arg(&slab)
                        .launch(cm).map_err(err)?;
                }
            }
            done = target;
            let hst = s.clone_dtoh(&d.hist).map_err(err)?;
            let mut norm2 = hst[0];
            if p.slab && done > 0 && hst[1] > 0.0 {
                norm2 += hst[3] * hst[3] / hst[1];
            }
            if !(norm2 > 0.0) {
                break (0, 0.0);
            }
            let rr = |j: u32| hst[4 + 5 * j as usize + 3];
            let res = |j: u32| (rr(j) / norm2).sqrt();
            if done > 0 {
                d.phi_mean = (hst[4 + 5 * done as usize + 4] / nreal as f64) as f32;
            }
            if !res(done).is_finite() {
                return Err(format!("the solver of the local permittivity diverged after {done} iterations"));
            }
            // the same test as in the kernel eps_step, which leaves a solution within the tolerance as it is
            if let Some(j) = (0..=done).find(|&j| rr(j) <= tol2 * norm2) {
                break (j, res(j));
            }
            if done >= max_iter {
                if !scratch {
                    timers.eps_unconverged += 1;
                }
                break (done, res(done));
            }
            target = (done + 2).min(max_iter);
        };
        d.last_iterations = done;
        d.last_residual = resid;
        if !scratch {
            d.recent[d.cursor % d.recent.len()] = needed;
            d.cursor += 1;
            timers.eps_solves += 1;
            timers.eps_iterations += done as u64;
            timers.eps_residual += resid;
        }
        // forces through the permittivity on all beads, forces on the charges from the filtered potential
        let pref = (g0 as f64 * dv / (8.0 * pi)) as f32;
        let scale = g0 / nreal as f32;
        unsafe {
            s.launch_builder(&k.eps_field)
                .arg(&kx).arg(&ky).arg(&kz).arg(&hxi).arg(&hyi).arg(&hzi)
                .arg(&d.ex).arg(&d.ey).arg(&d.ez).arg(&d.epc).arg(&d.iden).arg(&d.phi).arg(&d.sc)
                .arg(&mut d.ga).arg(&mut d.gb).arg(&mut p.mesh).arg(&pref).arg(&slab).arg(&want).arg(&mut d.vir)
                .launch(cm).map_err(err)?;
            s.launch_builder(&k.eps_bead_forces)
                .arg(&ni).arg(pos).arg(&d.tab).arg(&kx).arg(&ky).arg(&kz).arg(&sc[0]).arg(&sc[1]).arg(&sc[2])
                .arg(&d.ga).arg(&d.gb).arg(&mut *fout).arg(&mut d.accf)
                .launch(cfg(n, 256)).map_err(err)?;
        }
        p.r2c.exec_r2c(&p.mesh, &mut p.cmesh).map_err(err)?;
        unsafe {
            s.launch_builder(&k.eps_phi_k)
                .arg(&kx).arg(&ky).arg(&kz).arg(&mut p.cmesh).arg(&d.cq)
                .arg(&p.bmod[0]).arg(&p.bmod[1]).arg(&p.bmod[2])
                .arg(&lm[0]).arg(&lm[1]).arg(&lm[2]).arg(&hx2).arg(&hy2).arg(&hz2).arg(&sig2).arg(&scale).arg(&want).arg(&mut d.vir)
                .launch(ck).map_err(err)?;
        }
        p.c2r.exec_c2r(&mut p.cmesh, &mut p.mesh).map_err(err)?;
        unsafe {
            s.launch_builder(&k.eps_gather)
                .arg(&m).arg(&e.pos).arg(&kx).arg(&ky).arg(&kz).arg(&sc[0]).arg(&sc[1]).arg(&sc[2])
                .arg(&p.mesh).arg(&d.sc).arg(&g0).arg(&slab).arg(&mut p.fbuf).arg(&mut d.accf).arg(&want).arg(&mut d.vir)
                .launch(cfg(e.m, 64)).map_err(err)?;
            s.launch_builder(&k.eps_add).arg(&m).arg(&p.fbuf).arg(&e.k).arg(&d.accf).arg(&mut *fout).launch(cfg(e.m, 128)).map_err(err)?;
        }
        Ok(())
    }

    fn apply_kick(&mut self) -> GpuResult<()> {
        let n = self.n as i32;
        let hdt = 0.5 * self.params.dt;
        unsafe {
            self.stream
                .launch_builder(&self.k.kick)
                .arg(&n)
                .arg(&self.pos)
                .arg(&mut self.vel)
                .arg(&self.frc)
                .arg(&self.fnew)
                .arg(&self.inv_mass)
                .arg(&hdt)
                .launch(cfg(self.n, 256))
                .map_err(err)?;
        }
        std::mem::swap(&mut self.frc, &mut self.fnew);
        Ok(())
    }

    /// Profiling: wait for the GPU and book the elapsed time to a phase.
    fn phase(profile: bool, stream: &CudaStream, mark: &mut Instant, timers: &mut Timers, phase: usize) -> GpuResult<()> {
        if profile {
            stream.synchronize().map_err(err)?;
            let now = Instant::now();
            let dt = (now - *mark).as_secs_f64();
            match phase {
                0 => timers.drift_bin += dt,
                1 => timers.sort += dt,
                2 => timers.gather += dt,
                3 => timers.pair += dt,
                4 => timers.elec += dt,
                _ => timers.kick += dt,
            }
            *mark = now;
        }
        Ok(())
    }

    pub fn try_step(&mut self) -> GpuResult<()> {
        if let Some(sc) = self.pending_scale.take() {
            self.apply_scale(sc)?;
        }
        if self.profile {
            self.stream.synchronize().map_err(err)?;
            self.mark = Instant::now();
        }
        let dt = self.params.dt;
        if self.pending_kick {
            self.bin_and_sort(dt, true)?;
        } else {
            self.bin_and_sort(dt, false)?;
        }
        self.gather(self.params.lambda * dt)?;
        self.forces(true, false, false)?;
        self.pending_kick = true;
        self.step += 1;
        self.timers.steps += 1;
        Ok(())
    }

    /// A time step whose force evaluation also accumulates the diagonal virial;
    /// returns [W_xx, W_yy, W_zz] (conservative + bond + electrostatic + Born).
    pub fn try_step_virial(&mut self) -> GpuResult<[f64; 3]> {
        if let Some(sc) = self.pending_scale.take() {
            self.apply_scale(sc)?;
        }
        let dt = self.params.dt;
        let kick = self.pending_kick;
        self.bin_and_sort(dt, kick)?;
        self.gather(self.params.lambda * dt)?;
        self.forces(true, true, false)?;
        self.pending_kick = true;
        self.step += 1;
        self.timers.steps += 1;
        let w = self.stream.clone_dtoh(&self.vir).map_err(err)?;
        let el = self.elec_virial()?;
        let bo = self.born_virial()?;
        Ok([0, 1, 2].map(|d| 0.5 * (w[d] + w[4 + d]) + el[d] + bo[d]))
    }

    /// [W_xx, W_yy, W_zz, E] of the Born term of the last force evaluation with `virial`.
    fn born_virial(&self) -> GpuResult<[f64; 4]> {
        match &self.born {
            Some(b) if self.elec.is_some() => {
                let v = self.stream.clone_dtoh(&b.vir).map_err(err)?;
                Ok([v[0], v[1], v[2], v[3]])
            }
            _ => Ok([0.0; 4]),
        }
    }

    /// Diagonal electrostatic virial [W_xx, W_yy, W_zz] of the last force evaluation with
    /// `virial`.
    fn elec_virial(&self) -> GpuResult<[f64; 3]> {
        let Some(e) = &self.elec else { return Ok([0.0; 3]) };
        match &e.pme {
            Some(p) => {
                // neutralising background of a net charge (periodic boxes)
                let vol: f64 = self.lbox.iter().map(|&x| x as f64).product();
                let bg = if p.slab { 0.0 } else { ewald::background_energy(p.q_tot as f64, p.ew.gamma as f64, p.ew.sigma as f64, vol) };
                if let Some(d) = &e.eps {
                    // local permittivity: filter part and field sums, W_aa = -(F_a + T - 2 T_a)
                    let v = self.stream.clone_dtoh(&d.vir).map_err(err)?;
                    let t = v[3] + v[4] + v[5];
                    return Ok([0, 1, 2].map(|a| -(v[a] + t - 2.0 * v[3 + a]) + bg));
                }
                let v = self.stream.clone_dtoh(&p.vir).map_err(err)?;
                Ok([v[0] + bg, v[1] + bg, v[2] + bg])
            }
            None => {
                let v = self.stream.clone_dtoh(&e.vir).map_err(err)?;
                Ok([0.5 * v[0], 0.5 * v[1], 0.5 * v[2]])
            }
        }
    }

    /// Electrostatic forces alone at the current positions, by bead id, and the
    /// electrostatic virial (for tests of the mesh sum).
    pub fn try_elec_forces(&mut self) -> GpuResult<(Vec<[f32; 3]>, [f64; 3])> {
        self.try_sync()?;
        let prof = self.profile;
        self.profile = false;
        let born = self.born.take();
        self.forces(false, true, true)?;
        let with = self.stream.clone_dtoh(&self.frc2).map_err(err)?;
        let w = self.elec_virial()?;
        let saved = self.elec.take();
        self.forces(false, false, true)?;
        self.elec = saved;
        self.born = born;
        self.profile = prof;
        let without = self.stream.clone_dtoh(&self.frc2).map_err(err)?;
        let idx = self.stream.clone_dtoh(&self.idx_of).map_err(err)?;
        let f = (0..self.n).map(|i| { let k = 4 * idx[i] as usize; [with[k] - without[k], with[k + 1] - without[k + 1], with[k + 2] - without[k + 2]] }).collect();
        Ok((f, w))
    }

    /// Energy of the mesh sum of the last force evaluation with `virial` (after
    /// [`GpuEngine::try_elec_forces`]): with the local permittivity the stationary value of the
    /// functional, else the Ewald sum of the mesh (for a slab with the term of the dipole).
    pub fn try_elec_energy(&self) -> GpuResult<f64> {
        let Some(p) = self.elec.as_ref().and_then(|e| e.pme.as_ref()) else { return Ok(0.0) };
        let acc = self.stream.clone_dtoh(&p.acc).map_err(err)?;
        if let Some(d) = self.elec.as_ref().and_then(|e| e.eps.as_ref()) {
            let v = self.stream.clone_dtoh(&d.vir).map_err(err)?;
            let sc = self.stream.clone_dtoh(&d.sc).map_err(err)?;
            let dip = if p.slab { d.par.coupling as f64 * sc[0] * acc[0] } else { 0.0 };
            return Ok(2.0 * v[6] - dip + v[3] + v[4] + v[5]);
        }
        let v = self.stream.clone_dtoh(&p.vir).map_err(err)?;
        let lm = PmeDev::mesh_box(self.lbox, p.slab);
        let vol = lm[0] as f64 * lm[1] as f64 * lm[2] as f64;
        Ok(v[3] + if p.slab { 2.0 * std::f64::consts::PI * p.ew.gamma as f64 * acc[0] * acc[0] / vol } else { 0.0 })
    }

    /// Iterations and residual of the last solution with the local permittivity.
    pub fn eps_last(&self) -> Option<(u32, f64)> {
        self.elec.as_ref().and_then(|e| e.eps.as_ref()).map(|d| (d.last_iterations, d.last_residual))
    }

    /// Forget the potential of the last step (the next solution starts from zero).
    pub fn try_eps_reset(&mut self) -> GpuResult<()> {
        if let Some(d) = self.elec.as_mut().and_then(|e| e.eps.as_mut()) {
            self.stream.memset_zeros(&mut d.phi).map_err(err)?;
            self.stream.memset_zeros(&mut d.sc).map_err(err)?;
            d.phi_mean = 0.0;
            d.stored = 0;
            d.means = [0.0; 3];
        }
        Ok(())
    }

    /// Mesh of the long-range sum: nodes and box (z extended for a slab).
    pub fn elec_mesh(&self) -> Option<([usize; 3], [f32; 3])> {
        self.elec.as_ref().and_then(|e| e.pme.as_ref()).map(|p| (p.k.map(|x| x as usize), PmeDev::mesh_box(self.lbox, p.slab)))
    }

    /// Lateral means of the potential and the permittivity of the last force evaluation with the
    /// local permittivity, per node along z.
    pub fn try_potential_profile(&mut self) -> GpuResult<Option<PotentialProfile>> {
        let Some(e) = &self.elec else { return Ok(None) };
        let (Some(p), Some(d)) = (&e.pme, &e.eps) else { return Ok(None) };
        let phi = self.stream.clone_dtoh(&d.phi).map_err(err)?;
        let epc = self.stream.clone_dtoh(&d.epc).map_err(err)?;
        let ez = self.stream.clone_dtoh(&d.ez).map_err(err)?;
        let sc = self.stream.clone_dtoh(&d.sc).map_err(err)?;
        let [kx, ky, kz] = p.k.map(|x| x as usize);
        let lm = PmeDev::mesh_box(self.lbox, p.slab);
        let hz = lm[2] as f64 / kz as f64;
        let e0 = if p.slab { sc[0] } else { 0.0 };
        let unit = d.par.coupling as f64 / self.ff.kt as f64;
        let accf = self.stream.clone_dtoh(&d.accf).map_err(err)?;
        let mut out = PotentialProfile { z: vec![0.0; kz], phi: vec![0.0; kz], eps: vec![0.0; kz], eps_face: vec![0.0; kz], e0: e0 * unit, net_force: [accf[0], accf[1], accf[2]], charged: e.m };
        for (i, ((f, e), z)) in phi.iter().zip(&epc).zip(&ez).enumerate() {
            let iz = i % kz;
            out.phi[iz] += *f as f64;
            out.eps[iz] += *e as f64;
            out.eps_face[iz] += *z as f64;
        }
        let inv = 1.0 / (kx * ky) as f64;
        for iz in 0..kz {
            // the splines shift the mesh by three nodes against the beads
            let z = if p.slab { (iz + 3) as f64 * hz } else { ((iz + 3) % kz) as f64 * hz };
            out.z[iz] = z;
            out.phi[iz] = (out.phi[iz] * inv - e0 * z) * unit;
            out.eps[iz] *= inv;
            out.eps_face[iz] *= inv;
        }
        Ok(Some(out))
    }

    /// Forces of the excluded pairs and bending terms alone at the current positions, by bead id,
    /// and their sums as [W_c (3), U_c, W_b (3), U_b] (for `mfd chaincheck` against `chain::evaluate`).
    pub fn try_chain_forces(&mut self) -> GpuResult<(Vec<[f32; 3]>, [f64; 8])> {
        self.try_sync()?;
        let prof = self.profile;
        self.profile = false;
        self.forces(false, true, true)?;
        let with = self.stream.clone_dtoh(&self.frc2).map_err(err)?;
        let w1 = self.stream.clone_dtoh(&self.vir).map_err(err)?;
        let saved = self.chain.take();
        self.forces(false, true, true)?;
        self.chain = saved;
        self.profile = prof;
        let without = self.stream.clone_dtoh(&self.frc2).map_err(err)?;
        let w0 = self.stream.clone_dtoh(&self.vir).map_err(err)?;
        let idx = self.stream.clone_dtoh(&self.idx_of).map_err(err)?;
        let f = (0..self.n).map(|i| { let k = 4 * idx[i] as usize; [with[k] - without[k], with[k + 1] - without[k + 1], with[k + 2] - without[k + 2]] }).collect();
        Ok((f, std::array::from_fn(|q| 0.5 * (w1[q] - w0[q]))))
    }

    /// Forces of the Born term alone at the current positions, by bead id, its virial and its
    /// energy (for tests against `born::reference`).
    pub fn try_born_forces(&mut self) -> GpuResult<(Vec<[f32; 3]>, [f64; 3], f64)> {
        self.try_sync()?;
        let prof = self.profile;
        self.profile = false;
        self.forces(false, true, true)?;
        let with = self.stream.clone_dtoh(&self.frc2).map_err(err)?;
        let w = self.born_virial()?;
        let saved = self.born.take();
        self.forces(false, false, true)?;
        self.born = saved;
        self.profile = prof;
        let without = self.stream.clone_dtoh(&self.frc2).map_err(err)?;
        let idx = self.stream.clone_dtoh(&self.idx_of).map_err(err)?;
        let f = (0..self.n).map(|i| { let k = 4 * idx[i] as usize; [with[k] - without[k], with[k + 1] - without[k + 1], with[k + 2] - without[k + 2]] }).collect();
        Ok((f, [w[0], w[1], w[2]], w[3]))
    }

    /// Request a scaling of box and positions per axis (barostat); applied at the start
    /// of the next step so that observables in between stay consistent.
    pub fn try_rescale(&mut self, sc: [f64; 3]) -> GpuResult<()> {
        self.pending_scale = Some(match self.pending_scale {
            Some(p) => [p[0] * sc[0], p[1] * sc[1], p[2] * sc[2]],
            None => sc,
        });
        Ok(())
    }

    /// Scale box and positions and rebuild the cell grids (re-binned by the next drift).
    fn apply_scale(&mut self, sc: [f64; 3]) -> GpuResult<()> {
        let l = [0, 1, 2].map(|d| (self.lbox[d] as f64 * sc[d]) as f32);
        let f = sc.map(|v| v as f32);
        let n = self.n as i32;
        unsafe {
            self.stream
                .launch_builder(&self.k.scale_pos)
                .arg(&n)
                .arg(&mut self.pos)
                .arg(&f[0])
                .arg(&f[1])
                .arg(&f[2])
                .arg(&l[0])
                .arg(&l[1])
                .arg(&l[2])
                .launch(cfg(self.n, 256))
                .map_err(err)?;
        }
        self.lbox = l;
        let nc = l.map(|x| x.floor() as i32);
        assert!(nc.iter().all(|&c| c >= 3), "box must be at least 3 r_c wide");
        assert!(self.born.is_none() || l.iter().all(|&x| x >= 4.0), "the Born term with the local permittivity needs a box of at least 4 r_c");
        let ncell = (nc[0] * nc[1] * nc[2]) as usize;
        assert!(ncell <= 1024 * 1024, "too many cells for the two-level scan");
        self.nc = nc;
        self.inv_cs = [nc[0] as f32 / l[0], nc[1] as f32 / l[1], nc[2] as f32 / l[2]];
        if ncell != self.ncell {
            let s = &self.stream;
            self.count = s.alloc_zeros::<u32>(ncell).map_err(err)?;
            self.start = s.alloc_zeros::<u32>(ncell + 1).map_err(err)?;
            self.cursor = s.alloc_zeros::<u32>(ncell).map_err(err)?;
            self.ncell = ncell;
        }
        if let (Some(e), Some(el)) = (self.elec.as_mut(), self.ff.elec.as_ref()) {
            let pair_cut = self.born.as_ref().and_then(|b| b.pairs).map(|p| p.r_cut);
            let (g, ig, brute) = ion_grid(l, el.r_cutoff, e.pme.is_some(), pair_cut);
            let nce = (g[0] * g[1] * g[2]) as usize;
            e.g = g;
            e.ig = ig;
            e.brute = brute;
            if nce != e.ncell {
                let s = &self.stream;
                e.count = s.alloc_zeros::<u32>(nce).map_err(err)?;
                e.start = s.alloc_zeros::<u32>(nce + 1).map_err(err)?;
                e.cursor = s.alloc_zeros::<u32>(nce).map_err(err)?;
                e.ncell = nce;
            }
            if e.pme.as_ref().is_some_and(|p| !p.fits(l)) {
                let p = e.pme.take().unwrap();
                let new = PmeDev::new(&self.stream, p.ew, l, p.slab, e.m, p.q_tot)?;
                if let Some(d) = e.eps.take() {
                    // new mesh: the solver starts again from zero
                    e.eps = Some(EpsDev::new(&self.stream, d.par, new.k)?);
                }
                e.pme = Some(new);
            }
        }
        Ok(())
    }

    pub fn try_sync(&mut self) -> GpuResult<()> {
        if self.pending_kick {
            self.apply_kick()?;
            self.pending_kick = false;
        }
        Ok(())
    }

    fn kinetic(&mut self) -> GpuResult<[f64; 4]> {
        self.try_sync()?;
        let n = self.n as i32;
        self.stream.memset_zeros(&mut self.kin).map_err(err)?;
        unsafe {
            self.stream
                .launch_builder(&self.k.kinetic)
                .arg(&n)
                .arg(&self.pos)
                .arg(&self.vel)
                .arg(&self.mass)
                .arg(&mut self.kin)
                .launch(cfg(self.n, BLOCK))
                .map_err(err)?;
        }
        let v = self.stream.clone_dtoh(&self.kin).map_err(err)?;
        Ok([v[0], v[1], v[2], v[3]])
    }

    pub fn try_observables(&mut self) -> GpuResult<Observables> {
        self.try_sync()?;
        let prof = self.profile;
        self.profile = false;
        self.forces(false, true, true)?;
        self.profile = prof;
        let w = self.stream.clone_dtoh(&self.vir).map_err(err)?;
        let bo = self.born_virial()?;
        let w_el: f64 = self.elec_virial()?.iter().sum::<f64>() + bo[0] + bo[1] + bo[2];
        let kin = self.kinetic()?;
        let (wc, uc, wb, ub) = (0.5 * (w[0] + w[1] + w[2]), 0.5 * w[3], 0.5 * (w[4] + w[5] + w[6]), 0.5 * w[7]);
        let v: f64 = self.lbox.iter().map(|&l| l as f64).product();
        let ke = kin[0];
        Ok(Observables {
            step: self.step,
            temperature: 2.0 * ke / (3.0 * (self.n - self.n_frozen) as f64 - 3.0),
            pressure: (2.0 * ke + wc + wb + w_el) / (3.0 * v),
            u_conservative: uc,
            u_bond: ub,
            virial_conservative: wc,
            virial_bond: wb,
            virial_elec: w_el,
            momentum: [kin[1], kin[2], kin[3]],
        })
    }

    pub fn try_minimize(&mut self, steps: usize, max_disp: f32) -> GpuResult<()> {
        self.try_sync()?;
        let prof = self.profile;
        self.profile = false;
        let n = self.n as i32;
        let wallz = self.params.wall_z as i32;
        let [lx, ly, lz] = self.lbox;
        for _ in 0..steps {
            self.bin_and_sort(0.0, false)?;
            self.gather(0.0)?;
            self.forces(false, false, false)?;
            unsafe {
                self.stream
                    .launch_builder(&self.k.min_move)
                    .arg(&n)
                    .arg(&mut self.pos)
                    .arg(&self.fnew)
                    .arg(&max_disp)
                    .arg(&lx)
                    .arg(&ly)
                    .arg(&lz)
                    .arg(&wallz)
                    .launch(cfg(self.n, 256))
                    .map_err(err)?;
            }
        }
        self.bin_and_sort(0.0, false)?;
        self.gather(0.0)?;
        self.forces(true, false, false)?;
        std::mem::swap(&mut self.frc, &mut self.fnew);
        self.profile = prof;
        self.stream.synchronize().map_err(err)
    }

    pub fn try_positions_by_id(&mut self) -> GpuResult<Vec<[f32; 3]>> {
        let pos = self.stream.clone_dtoh(&self.pos).map_err(err)?;
        let idx = self.stream.clone_dtoh(&self.idx_of).map_err(err)?;
        Ok((0..self.n)
            .map(|id| {
                let k = idx[id] as usize;
                [pos[4 * k], pos[4 * k + 1], pos[4 * k + 2]]
            })
            .collect())
    }

    pub fn try_velocities_by_id(&mut self) -> GpuResult<Vec<[f32; 3]>> {
        self.try_sync()?;
        let vel = self.stream.clone_dtoh(&self.vel).map_err(err)?;
        let idx = self.stream.clone_dtoh(&self.idx_of).map_err(err)?;
        Ok((0..self.n)
            .map(|id| {
                let k = idx[id] as usize;
                [vel[4 * k], vel[4 * k + 1], vel[4 * k + 2]]
            })
            .collect())
    }
}

#[inline]
fn wrap(x: f32, l: f32) -> f32 {
    let y = x.rem_euclid(l);
    if y >= l { 0.0 } else { y }
}

impl Simulator for GpuEngine {
    fn set_local_pulse(&mut self, pulse: LocalPulse) {
        assert_eq!(self.step, 0);
        assert!(!self.params.wall_z);
        self.pulse = Some(pulse);
    }
    fn step(&mut self) {
        self.try_step().expect("GPU step failed");
    }
    fn sync(&mut self) {
        self.try_sync().expect("GPU sync failed");
    }
    fn minimize(&mut self, steps: usize, max_disp: f32) {
        self.try_minimize(steps, max_disp).expect("GPU minimisation failed");
    }
    fn observables(&mut self) -> Observables {
        self.try_observables().expect("GPU observables failed")
    }
    fn temperature(&mut self) -> f64 {
        let k = self.kinetic().expect("GPU kinetic energy failed");
        2.0 * k[0] / (3.0 * (self.n - self.n_frozen) as f64 - 3.0)
    }
    fn positions_by_id(&mut self) -> Vec<[f32; 3]> {
        self.try_positions_by_id().expect("GPU download failed")
    }
    fn velocities_by_id(&mut self) -> Vec<[f32; 3]> {
        self.try_velocities_by_id().expect("GPU download failed")
    }
    fn types_by_id(&self) -> Vec<i32> {
        self.types_by_id.clone()
    }
    fn topology(&self) -> &Topology {
        &self.topo
    }
    fn timers(&self) -> &Timers {
        &self.timers
    }
    fn backend(&self) -> String {
        format!("CUDA ({})", self.device_name)
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn lbox(&self) -> [f32; 3] {
        self.lbox
    }
    fn step_virial(&mut self) -> [f64; 3] {
        self.try_step_virial().expect("GPU step failed")
    }
    fn rescale(&mut self, s: [f64; 3]) {
        assert!(!self.params.wall_z, "the barostat needs periodic boundaries in z");
        self.try_rescale(s).expect("GPU rescale failed")
    }
    fn set_frozen(&mut self, ids: &[u32]) {
        let mut f = vec![0u8; self.n.max(1)];
        for &i in ids {
            f[i as usize] = 1;
        }
        self.try_sync().expect("GPU sync failed");
        self.stream.memcpy_htod(&f, &mut self.frozen).expect("GPU upload failed");
        self.n_frozen = f.iter().filter(|&&x| x != 0).count();
    }
    fn potential_profile(&mut self) -> Option<PotentialProfile> {
        self.try_potential_profile().unwrap()
    }
    fn chain_forces(&mut self) -> Option<(Vec<[f32; 3]>, [f64; 8])> {
        self.chain.is_some().then(|| self.try_chain_forces().expect("GPU chain forces failed"))
    }
    fn finish(&mut self) {
        self.try_sync().expect("GPU sync failed");
        self.stream.synchronize().expect("GPU synchronize failed");
    }
}
