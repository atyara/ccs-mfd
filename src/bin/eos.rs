//! Validation + benchmark: pure DPD fluid (rho = 3, a = 25). Groot & Warren (1997)
//! report p = 23.65 and k_B T = 1 for dt = 0.04 / lambda = 0.65 ... 0.5.
//!
//! `eos [N] [steps] [simd|scalar|gpu|gpu-profile]`
use ccs_dpd::builder::Builder;
use ccs_dpd::engine::{Engine, Params, Simulator};
use ccs_dpd::forcefield::{BondParams, ForceField};
use ccs_dpd::rng::Rng;
use ccs_dpd::topology::parse_fsmiles;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(24_000);
    let steps: u64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(2000);
    let mode = args.get(3).cloned().unwrap_or_else(|| "simd".into());
    let ff = ForceField::from_pairs(&["W"], &[("W", "W", 25.0)], &[], 4.5, BondParams { k: 4.0, r0: 0.0 }, None, 298.0).unwrap();
    let lbox = Builder::cubic_box(n, 3.0);
    let mut b = Builder::new(ff.clone(), lbox);
    let w = b.add_species(parse_fsmiles("W", "W").unwrap()).unwrap();
    let mut rng = Rng::new(7);
    b.fill(w, n, 0, |_| true, &mut rng);
    let spec = b.finish();
    let params = Params { dt: 0.04, lambda: 0.65, seed: 11, simd: mode != "scalar", wall_z: false };
    let mut e: Box<dyn Simulator> = if mode.starts_with("gpu") {
        #[cfg(feature = "cudarc")]
        {
            let mut g = ccs_dpd::gpu::GpuEngine::new(spec, ff, params, 0).expect("CUDA initialisation failed");
            g.profile = mode == "gpu-profile";
            Box::new(g)
        }
        #[cfg(not(feature = "cudarc"))]
        panic!("built without the `cudarc` feature")
    } else {
        Box::new(Engine::new(spec, ff, params))
    };
    println!("N = {n}, L = {:.3}, backend = {}", lbox[0], e.backend());
    e.run(500);
    e.finish();
    let t0 = Instant::now();
    let mut acc_t = 0.0;
    let mut acc_p = 0.0;
    let mut k = 0;
    let mut t_obs = 0.0;
    for s in 0..steps {
        e.step();
        if s % 20 == 0 {
            let to = Instant::now();
            let o = e.observables();
            t_obs += to.elapsed().as_secs_f64();
            acc_t += o.temperature;
            acc_p += o.pressure;
            k += 1;
        }
    }
    e.finish();
    let el = t0.elapsed().as_secs_f64();
    println!("<kT> = {:.4}   <p> = {:.3}", acc_t / k as f64, acc_p / k as f64);
    let o = e.observables();
    println!("momentum = {:?}", o.momentum);
    println!("validation run: {steps} steps + {k} observable evaluations in {el:.2} s ({t_obs:.2} s waiting in observables)");
    // pure timing run (no host synchronisation inside)
    let t1 = Instant::now();
    e.run(steps);
    e.finish();
    let el_steps = t1.elapsed().as_secs_f64();
    println!(
        "timing run: {steps} steps in {el_steps:.3} s -> {:.1} steps/s, {:.1} M particle-steps/s",
        steps as f64 / el_steps,
        n as f64 * steps as f64 / el_steps / 1e6
    );
    let tm = e.timers().clone();
    let per = |x: f64| 1e3 * x / tm.steps.max(1) as f64;
    println!(
        "per step [ms]: drift+bin {:.3}  sort {:.3}  gather {:.3}  pair {:.3}  elec {:.3}  kick {:.3}  total {:.3}",
        per(tm.drift_bin),
        per(tm.sort),
        per(tm.gather),
        per(tm.pair),
        per(tm.elec),
        per(tm.kick),
        per(tm.total())
    );
}
