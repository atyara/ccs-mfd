//! Weak-coupling (Berendsen) barostat for the MFD/DPD engines.
//!
//! The configurational virial is sampled every `sample_every` steps (inside the force
//! evaluation of that step, so it costs almost nothing on the GPU); every
//! `couple_every` steps the box and all positions are scaled affinely according to the
//! averaged pressure tensor diagonal
//!
//! ```text
//! P_aa = (N kT + W_aa) / V        (kinetic part from the thermostat temperature)
//! ```
//!
//! Modes:
//! * `tension` – isochoric and tension free: L_x = L_y grow when the lateral pressure
//!   exceeds the normal one, L_z shrinks so that the volume (and the bead density of 3,
//!   for which the a_ij were derived) stays constant. A planar membrane in the xy plane
//!   relaxes to zero surface tension, gamma = L_z (P_zz - P_lat) -> 0.
//! * `semi` – semi-isotropic NPT: lateral and normal direction are coupled separately to
//!   the same target pressure p0 (zero tension at constant normal pressure).
//! * `iso` – isotropic NPT.
//!
//! Scaling per update (Berendsen): ln mu = beta dt_c / (3 tau) (P - P0), capped at
//! `max_strain`. Berendsen coupling gives the right averages, not the right
//! fluctuations; it is meant for equilibrating box shape and area.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BaroMode {
    Tension,
    Semi,
    Iso,
}

#[derive(Clone, Debug)]
pub struct Barostat {
    pub mode: BaroMode,
    /// Target pressure (semi/iso); `None`: the mean pressure of the first
    /// `p0_window` steps is taken (no coupling during that window).
    pub p0: Option<f64>,
    /// Coupling time in DPD time units.
    pub tau: f64,
    /// Compressibility in r_c^3 / kT (DPD water at rho = 3, a = 25: 0.02).
    pub beta: f64,
    pub sample_every: u64,
    pub couple_every: u64,
    /// Largest |ln mu| per update.
    pub max_strain: f64,
    pub p0_window: u64,
    /// First step with coupling (e.g. switch the barostat on after an event).
    pub start_step: u64,
    /// Target surface tension of the (single) membrane in the xy plane, kT / r_c^2
    /// (`tension` mode; 0 = tension free). The box relaxes to
    /// L_z (P_zz - P_lat) = gamma0.
    pub gamma0: f64,
    acc: [f64; 3],
    nsamp: u64,
    p0_acc: f64,
    p0_n: u64,
    /// Last averaged pressure tensor diagonal (for logging).
    pub last_p: [f64; 3],
}

impl Barostat {
    pub fn new(mode: BaroMode) -> Self {
        Barostat {
            mode,
            p0: None,
            tau: 0.5,
            beta: 0.02,
            sample_every: 10,
            couple_every: 100,
            max_strain: 2e-3,
            p0_window: 1000,
            start_step: 0,
            gamma0: 0.0,
            acc: [0.0; 3],
            nsamp: 0,
            p0_acc: 0.0,
            p0_n: 0,
            last_p: [0.0; 3],
        }
    }

    pub fn parse(mode: &str) -> Option<Self> {
        match mode {
            "tension" => Some(Self::new(BaroMode::Tension)),
            "semi" => Some(Self::new(BaroMode::Semi)),
            "iso" => Some(Self::new(BaroMode::Iso)),
            "off" | "no" | "none" => None,
            _ => panic!("unknown barostat mode {mode} (tension | semi | iso | off)"),
        }
    }

    /// Does step `step` (1-based, about to be computed) need the virial?
    pub fn wants_sample(&self, step: u64) -> bool {
        step >= self.start_step && step % self.sample_every == 0
    }

    /// Add the virial sampled at `step`; returns the box scaling factors when an
    /// update is due.
    pub fn sample(&mut self, step: u64, w: [f64; 3], lbox: [f32; 3], n: usize, kt: f64, dt: f64) -> Option<[f64; 3]> {
        let v: f64 = lbox.iter().map(|&l| l as f64).product();
        let p = w.map(|wa| (n as f64 * kt + wa) / v);
        let needs_p0 = self.mode != BaroMode::Tension && self.p0.is_none();
        if needs_p0 && step <= self.start_step + self.p0_window {
            self.p0_acc += (p[0] + p[1] + p[2]) / 3.0;
            self.p0_n += 1;
            if step + self.sample_every > self.start_step + self.p0_window {
                self.p0 = Some(self.p0_acc / self.p0_n.max(1) as f64);
            }
            return None;
        }
        for d in 0..3 {
            self.acc[d] += p[d];
        }
        self.nsamp += 1;
        if step % self.couple_every != 0 || self.nsamp == 0 {
            return None;
        }
        let pm = self.acc.map(|x| x / self.nsamp as f64);
        self.acc = [0.0; 3];
        self.nsamp = 0;
        self.last_p = pm;
        let c = self.beta * self.couple_every as f64 * dt / (3.0 * self.tau);
        let cap = |x: f64| x.clamp(-self.max_strain, self.max_strain);
        let lat = 0.5 * (pm[0] + pm[1]);
        let eps = match self.mode {
            BaroMode::Tension => {
                // gamma = L_z (P_zz - P_lat); the lateral box grows while gamma < gamma0
                let e = cap(c * (lat - pm[2] + self.gamma0 / lbox[2] as f64));
                [e, e, -2.0 * e]
            }
            BaroMode::Semi => {
                let p0 = self.p0.unwrap_or(lat);
                let e = cap(c * (lat - p0));
                [e, e, cap(c * (pm[2] - p0))]
            }
            BaroMode::Iso => {
                let p0 = self.p0.unwrap_or(lat);
                let e = cap(c * ((pm[0] + pm[1] + pm[2]) / 3.0 - p0));
                [e, e, e]
            }
        };
        Some(eps.map(f64::exp))
    }

    pub fn describe(&self) -> String {
        format!(
            "{:?}{}, tau = {} (DPD time), beta = {}, virial every {} steps, box update every {} steps{}",
            self.mode,
            if self.start_step > 0 { format!(" from step {}", self.start_step) } else { String::new() },
            self.tau,
            self.beta,
            self.sample_every,
            self.couple_every,
            match (self.mode, self.p0) {
                (BaroMode::Tension, _) if self.gamma0 != 0.0 => format!(", gamma0 = {} kT/r_c^2", self.gamma0),
                (BaroMode::Tension, _) => String::new(),
                (_, Some(p)) => format!(", p0 = {p:.4}"),
                (_, None) => format!(", p0 = mean of the first {} steps", self.p0_window),
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tension_mode_is_isochoric_and_expands_under_lateral_pressure() {
        let mut b = Barostat::new(BaroMode::Tension);
        b.couple_every = 10;
        b.sample_every = 10;
        let lbox = [10.0f32, 10.0, 10.0];
        // lateral virial larger than normal -> expand laterally
        let s = b.sample(10, [100.0, 100.0, 0.0], lbox, 3000, 1.0, 0.04).unwrap();
        assert!(s[0] > 1.0 && s[1] > 1.0 && s[2] < 1.0);
        assert!((s[0] * s[1] * s[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn semi_mode_measures_p0_first() {
        let mut b = Barostat::new(BaroMode::Semi);
        b.p0_window = 20;
        b.sample_every = 10;
        b.couple_every = 10;
        let lbox = [10.0f32, 10.0, 10.0];
        assert!(b.sample(10, [0.0; 3], lbox, 3000, 1.0, 0.04).is_none());
        assert!(b.sample(20, [0.0; 3], lbox, 3000, 1.0, 0.04).is_none());
        assert!((b.p0.unwrap() - 3.0).abs() < 1e-12);
        // pressure above p0 -> expand
        let s = b.sample(30, [1000.0; 3], lbox, 3000, 1.0, 0.04).unwrap();
        assert!(s.iter().all(|&x| x > 1.0));
    }
}
