//! Long-range electrostatics with a position-dependent permittivity (`mfd --eps local`).
//!
//! The mesh Ewald sum of [`crate::ewald`] takes the permittivity of water in the whole box. Here
//! the potential of the same Gaussian charge clouds is the solution of
//!
//! ```text
//! div( eps(r) grad phi ) = -4 pi rho(r)          (energies in Gamma_0 = l_B0 kT / r_c, lengths in r_c)
//! ```
//!
//! on the mesh, every step, with eps(r) made from the permittivities of the beads (the values of
//! the section `[Permittivity]` of the particle set that the Born term uses; water by the
//! engine's formula; a charged bead counts with its uncharged parent).
//!
//! **Energy.** The potential is the stationary point (a maximum) of
//!
//! ```text
//! U[phi] = Gamma_0 { int rho phi dV  -  (1 / 8 pi) int eps |grad phi|^2 dV }
//! ```
//!
//! and U at that point is the electrostatic energy (1/2) int rho phi. Because U is stationary in
//! phi, the forces are the partial derivatives at fixed phi:
//!
//! ```text
//! on a charge i:        F_i = -Gamma_0 int (d rho / d r_i) phi dV
//! on any bead j:        F_j = +Gamma_0 (1 / 8 pi) int (d eps / d r_j) |grad phi|^2 dV
//! ```
//!
//! The second is the force on the dielectric: a bead whose permittivity is above that of its
//! surroundings is drawn to where the field is strong (water to an ion, water into a charged
//! membrane), one below is pushed out. With the permittivity of water everywhere it is zero.
//!
//! **Discrete model** (all derivatives are taken of this, so forces and virial are exact
//! derivatives of the discrete energy once the solver has converged):
//!
//! * mesh of K_x K_y K_z nodes with spacings h_d = L_d / K_d (the mesh of the Ewald sum);
//! * the permittivity of the cell around node m is the mean over the beads near it,
//!   `eps_m = (w_0 eps_w + sum_j w_m(r_j) eps_j) / (w_0 + sum_j w_m(r_j))`, with the cubic
//!   B-spline of the mesh as weight w_m (a bead counts in the 4 x 4 x 4 nodes around it; the
//!   averaging volume is (2.1 h)^3, at h = r_c / 2 one bead and its nearest neighbours). All
//!   beads have the same volume, so this is the volume average of the Born term. The small
//!   weight w_0 (1e-6 of the mean weight of a node) only defines eps where there are no beads at
//!   all (beyond a wall): the medium there is water without ions, as the Ewald sum has it;
//! * the permittivity of the face between two cells is the harmonic mean of the two (two half
//!   cells in series: the flux through layers normal to an axis is then exact);
//! * `(A phi)_m = sum over the 6 faces of eps_f (phi_m - phi_neighbour) / h_d^2` (finite volumes,
//!   7-point stencil), symmetric and positive;
//! * the charges are spread with the B-splines of the Ewald sum (order 6) and filtered in Fourier
//!   space with `D(k) = exp(-k^2 sigma^2 / 2) |b(k)| sqrt(K(k) / k^2)`, K(k) the eigenvalue of the
//!   stencil for eps = 1; the potential at the charges is taken back through the same filter.
//!   exp(-k^2 sigma^2 / 2) is the Gaussian cloud, |b| the correction of the B-splines, and the last
//!   factor makes up for the difference between the stencil and the exact Laplacian: with one
//!   permittivity in the whole box the energy is, term by term, that of the mesh Ewald sum.
//!
//! ```text
//! U = Gamma_0 { sum_m Q_m phi_m - (dV / 8 pi) sum_faces eps_f E_f^2 - E_0 M_z } ,   E_f = -(phi_m' - phi_m) / h_d (+ E_0 along z)
//! A phi + E_0 b = 4 pi Q / dV ,   b_m = (eps_z[m] - eps_z[m - z]) / h_z                       (Gauss)
//! ```
//!
//! **Slab** (walls in z). The mesh box is higher than the box (empty above, as for the Ewald
//! sum). The periodic potential is completed by a uniform field E_0 along z, a further unknown
//! of the same variational problem. Its stationarity condition, `sum_z-faces eps_f E_f =
//! -4 pi M_z / dV`, says that the mean displacement field of the layer is that of an isolated
//! slab: no field outside. With one permittivity this is the dipole correction of Yeh and
//! Berkowitz. The slab must be neutral.
//!
//! **Solver.** Conjugate gradients on the mesh, preconditioned with `eps^(-a) L^(-1) eps^(-a)`,
//! L the stencil for eps = 1, inverted with one pair of Fourier transforms (exact for one
//! permittivity), a = 1/4 ([`PRECONDITIONER`]). The solution starts from the potential of the
//! last step, continued linearly from the one before ([`PREDICTOR`]), and ends at the residual
//! `|rhs - A phi| <= tol |rhs|` ([`TOLERANCE`]). A bilayer of 532 lipids needs 14 iterations per
//! step for 1e-4 and 9 for 1e-3 (periodic box; 22 between walls), each two Fourier transforms and
//! four passes over the mesh. The start from the last step saves about a third only, because
//! every bead moves the permittivity of its nodes in every step.
//!
//! **Total force.** The forces are derivatives of an energy that does not change when all beads
//! are shifted together by a whole mesh spacing, but, as in every mesh sum, by less it does: the
//! sum of all forces is small, not zero. The engine takes this sum from the charged beads, by
//! their mass, as it does for the mesh Ewald sum.
//!
//! **Virial** W_aa = -dU / d ln L_a at fixed scaled positions and fixed phi. The weights of
//! the beads are those of the mesh, which scales with the box, so eps_m does not change; what
//! changes is the stencil (the Maxwell stress) and the filter of the charges. For a slab the
//! term of the uniform field needs no part of its own: E_0 is stationary like phi, M_z scales
//! with L_z as the faces do, and the sum over the faces contains E_0. (The mesh Ewald sum of the
//! engine leaves the term of the dipole out of its virial of a slab: its W_xx and W_yy lack
//! +U_dipole, its W_zz -U_dipole, U_dipole = 2 pi Gamma M_z^2 / V. With one permittivity the
//! virial here differs from it by just that.)
//!
//! ```text
//! W_aa = -Gamma_0 { (1 / N) sum_k D(k) Re[S(k) phi(k)*] (k_a^2 sigma^2 + k_a^2 / k^2 - K_a / K)  +  T - 2 T_a }
//! T_a = -(dV / 8 pi) sum_faces normal to a of eps_f E_f^2 ,   T = T_x + T_y + T_z
//! ```
//!
//! (S(k) the transform of the spread charges, K_a the part of K from axis a.)
//!
//! **What the mesh contains, and what stays explicit** (the re-split of the Born term). The
//! energy of one cloud alone in a medium that depends on the distance from its centre only is
//!
//! ```text
//! U_mesh = (q^2 l_B0 kT / 2) int_0^inf g(r)^2 dr / (eps(r) r^2) ,   g(r) = erf(r / sqrt(2) sigma) - sqrt(2 / pi) (r / sigma) exp(-r^2 / 2 sigma^2)
//! ```
//!
//! (g is the share of the cloud within r); in a uniform medium this is the Born energy of an ion
//! of radius R_c = sqrt(pi) sigma (0.886 r_c for sigma = r_c / 2), and the interaction of two
//! clouds is q_i q_j Gamma_0 erf(r / 2 sigma) / (eps r). The Born energy of the real ion of radius
//! R_i < R_c is `(q^2 l_B0 kT / 2) int_R^inf dr / (eps r^2)`. So the mesh holds all pair
//! interactions with the local permittivity, and of the Born energy everything but
//!
//! ```text
//! U_i' = (q_i^2 l_B0 kT / 2) int_0^inf [theta(r - R_i) - g(r)^2] dr / (eps(r) r^2)
//!      = B_i [ f_1 / eps_1 + f_2 / eps_2 ] ,   B_i = q_i^2 l_B0 kT / (2 R_i)
//! f_1 = 1 - R_i / r_c - R_i I ,   f_2 = R_i (1 / r_c - 1 / R_c + I) ,   I = int_0^r_c g^2 dr / r^2 ,   f_1 + f_2 = 1 - R_i / R_c
//! ```
//!
//! with the two shells of [`crate::born`] (eps_1 from the beads within r_c, eps_2 from those
//! between r_c and 2 r_c). For sigma = r_c / 2: I = 0.2120 / r_c, and for R_i = r_c / 2 the shares
//! are f_1 = 0.394 and f_2 = 0.042 where the term without the mesh has 0.5 and 0.5: the outer
//! shell is all but gone, the inner shell shrinks. With `--eps local` the engine therefore takes
//! the Born term with these shares ([`resplit`]) and without its pair term. In a uniform medium
//! the sum of the mesh and the explicit term is exactly B_i / eps, pair interactions are counted
//! once.
//!
//! **Limits of the model** (tests `across_an_interface`, `no_double_counting`).
//!
//! * The charges are clouds of width sigma = r_c / 2, and the field energy of a cloud is counted
//!   with the permittivity where the field is. A cloud within about 2 sigma of a sharp boundary
//!   to oil has part of its near field in the oil, where it weighs eps_water / eps_oil times
//!   more: at the distance 2 sigma from a boundary 74 | 2 the interaction of two ions across it
//!   is 45 % above that of two point charges (the same on a mesh of half the spacing, so this is
//!   the cloud and not the mesh). At 4 sigma the mesh of the engine (h = sigma) is 8 % below the
//!   point charges, a mesh of half the spacing 0.4 %.
//! * The permittivity of a node is a mean over (2.1 h)^3, and the mesh of the engine follows
//!   the box (h <= sigma): a boundary is about one r_c wide, and the result depends weakly on
//!   the spacing of the mesh.
//! * In a periodic box of low permittivity the mesh also holds the interaction of an ion with
//!   its own images and the neutralising background, with the local permittivity; the Born term
//!   of the engine without the mesh does not. For one ion alone in a box of 8 r_c filled
//!   with eps = 2, this lowers the energy by 19 % of its Born energy; in water by 37 times less.
//! * A residual of the solver is a force that is not the derivative of the energy. With 1e-4
//!   the forces are within 3e-5 (rms, relative) of the converged ones, with 1e-3 within 3e-4.
//!
//! [`reference`] is the model on the CPU in double precision with a slow Fourier transform (for
//! tests and small systems); the GPU engine implements the same equations (`gpu.rs`, kernels
//! `eps_*`).

use rayon::prelude::*;
use std::f64::consts::PI;

/// Order of the B-splines of the charges (as in the mesh Ewald sum of the GPU engine).
pub const CHARGE_ORDER: usize = 6;
/// Order of the B-splines that spread the permittivity of the beads.
pub const EPS_ORDER: usize = 4;
/// Default weight of the background (water) in the permittivity of a node, relative to the mean
/// weight of a node. It only has to decide the nodes that no bead reaches; in a node of oil it
/// raises the permittivity by this weight times eps_water / eps_oil (1e-4 gave 0.4 %).
pub const BACKGROUND: f64 = 1e-6;

/// Exponent a of the preconditioner eps^-a L^-1 eps^-a (L: the stencil for eps = 1, inverted by
/// Fourier transform). a = 1/2 fits the operator where eps varies (short waves), a = 0 the long
/// waves, for which the scaled potential of a = 1/2 is rough; 1/4 needs the fewest iterations
/// (test `solver_iterations`: 17 instead of 26 for a layer of oil in a box of 16 x 16 x 20 r_c).
pub const PRECONDITIONER: f64 = 0.25;
/// Default of the order of the start of a solution (`--eps-predict`): 0 the potential of the last
/// step, 1 and 2 its linear and quadratic continuation from the last two and three steps.
pub const PREDICTOR: u32 = 1;
/// Default of the largest residual of the solver (`--eps-tol`).
pub const TOLERANCE: f32 = 1e-4;
/// Default of the largest number of iterations of one solution (`--eps-maxit`).
pub const MAX_ITER: u32 = 200;

/// Parameters of the solver for the types of a force field (engine side).
#[derive(Clone, Debug, PartialEq)]
pub struct Dielectric {
    /// Relative permittivity of each fragment type.
    pub eps: Vec<f32>,
    /// Permittivity where there are no beads (water at the temperature of the run).
    pub eps_ref: f32,
    /// Gamma_0 = l_B0 kT / r_c.
    pub coupling: f32,
    /// Largest residual |A phi - 4 pi rho| / |4 pi rho| of the solver.
    pub tol: f32,
    pub max_iter: u32,
    /// Weight of the background relative to the mean weight of a node.
    pub background: f32,
    /// Exponent of the preconditioner ([`PRECONDITIONER`]).
    pub precond: f32,
    /// Order of the start of a solution ([`PREDICTOR`]).
    pub predict: u32,
}

impl Dielectric {
    /// `eps` per type, `eps_ref` where there are no beads, `coupling` = Gamma_0; default solver.
    pub fn new(eps: Vec<f32>, eps_ref: f32, coupling: f32) -> Self {
        assert!(eps.iter().all(|&e| e >= 1.0) && eps_ref >= 1.0, "permittivities must be at least 1");
        Dielectric { eps, eps_ref, coupling, tol: TOLERANCE, max_iter: MAX_ITER, background: BACKGROUND as f32, precond: PRECONDITIONER as f32, predict: PREDICTOR }
    }
}

/// Shares (f_1, f_2) of the Born energy B = q^2 l_B0 kT / 2R of an ion of radius `radius` that
/// the mesh solution with clouds of width `sigma` does not hold, in the shell within r_c and
/// beyond it (all lengths in r_c). See the module text.
pub fn resplit(radius: f64, sigma: f64) -> [f64; 2] {
    if radius <= 0.0 {
        return [0.0, 0.0];
    }
    // I = int_0^1 g(r)^2 / r^2 dr by Simpson's rule (the integrand is ~ r^4 at the origin)
    let g = |r: f64| crate::ewald::erf(r / (2f64.sqrt() * sigma)) - (2.0 / PI).sqrt() * (r / sigma) * (-r * r / (2.0 * sigma * sigma)).exp();
    let f = |r: f64| if r < 1e-9 { 0.0 } else { (g(r) / r).powi(2) };
    let n = 2000;
    let h = 1.0 / n as f64;
    let mut s = f(0.0) + f(1.0);
    for i in 1..n {
        s += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    let i1 = s * h / 3.0;
    let rc_cloud = PI.sqrt() * sigma;
    [1.0 - radius - radius * i1, radius * (1.0 - 1.0 / rc_cloud + i1)]
}

/// The mesh: nodes per axis and edge lengths of the mesh box (z extended for a slab).
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub k: [usize; 3],
    pub l: [f64; 3],
}

impl Grid {
    pub fn n(&self) -> usize {
        self.k[0] * self.k[1] * self.k[2]
    }
    pub fn h(&self) -> [f64; 3] {
        [self.l[0] / self.k[0] as f64, self.l[1] / self.k[1] as f64, self.l[2] / self.k[2] as f64]
    }
    pub fn dv(&self) -> f64 {
        let h = self.h();
        h[0] * h[1] * h[2]
    }
    #[inline]
    pub fn idx(&self, i: [usize; 3]) -> usize {
        (i[0] * self.k[1] + i[1]) * self.k[2] + i[2]
    }
    #[inline]
    fn split(&self, m: usize) -> [usize; 3] {
        [m / (self.k[1] * self.k[2]), (m / self.k[2]) % self.k[1], m % self.k[2]]
    }
    /// Index of the neighbour of node `m` one step along axis `d` (`up`: towards larger index).
    #[inline]
    fn step(&self, m: usize, d: usize, up: bool) -> usize {
        let mut i = self.split(m);
        i[d] = if up { (i[d] + 1) % self.k[d] } else { (i[d] + self.k[d] - 1) % self.k[d] };
        self.idx(i)
    }
    /// Wave vector of mode `n`.
    fn kvec(&self, n: [usize; 3]) -> [f64; 3] {
        [0, 1, 2].map(|d| 2.0 * PI * (if n[d] <= self.k[d] / 2 { n[d] as f64 } else { n[d] as f64 - self.k[d] as f64 }) / self.l[d])
    }
    /// Eigenvalue of the stencil for eps = 1 at mode `n`, per axis.
    fn stencil(&self, n: [usize; 3]) -> [f64; 3] {
        let h = self.h();
        [0, 1, 2].map(|d| (2.0 - 2.0 * (2.0 * PI * n[d] as f64 / self.k[d] as f64).cos()) / (h[d] * h[d]))
    }
}

/// B-spline weights of order N for the fractional part `w` and their derivatives with respect
/// to the mesh coordinate (the recursion of the GPU kernel `pme_bspline`).
pub fn bspline_weights<const N: usize>(w: f64) -> ([f64; N], [f64; N]) {
    let mut th = [0.0; N];
    let mut dth = [0.0; N];
    th[1] = w;
    th[0] = 1.0 - w;
    for k in 3..N {
        let div = 1.0 / (k as f64 - 1.0);
        th[k - 1] = div * w * th[k - 2];
        for l in 1..=k - 2 {
            th[k - l - 1] = div * ((w + l as f64) * th[k - l - 2] + (k as f64 - l as f64 - w) * th[k - l - 1]);
        }
        th[0] *= div * (1.0 - w);
    }
    dth[0] = -th[0];
    for k in 1..N {
        dth[k] = th[k - 1] - th[k];
    }
    let div = 1.0 / (N as f64 - 1.0);
    th[N - 1] = div * w * th[N - 2];
    for l in 1..=N - 2 {
        th[N - l - 1] = div * ((w + l as f64) * th[N - l - 2] + (N as f64 - l as f64 - w) * th[N - l - 1]);
    }
    th[0] *= div * (1.0 - w);
    (th, dth)
}

/// Nodes and weights of a bead at `p` for splines of order N: per axis the first node (not
/// wrapped), the weights and their derivatives with respect to the position. Both orders are
/// shifted by the same three nodes against the bead (the convention of the Ewald kernels).
fn stencil_of<const N: usize>(g: &Grid, p: [f64; 3]) -> ([i64; 3], [[f64; N]; 3], [[f64; N]; 3]) {
    let mut base = [0i64; 3];
    let mut w = [[0.0; N]; 3];
    let mut dw = [[0.0; N]; 3];
    for d in 0..3 {
        let sc = g.k[d] as f64 / g.l[d];
        let u = p[d] * sc;
        let fl = u.floor();
        let (t, dt) = bspline_weights::<N>(u - fl);
        base[d] = fl as i64 - (N as i64 / 2 - 1) - 3;
        w[d] = t;
        dw[d] = dt.map(|x| x * sc);
    }
    (base, w, dw)
}

#[inline]
fn wrap(i: i64, k: usize) -> usize {
    i.rem_euclid(k as i64) as usize
}

#[derive(Clone, Copy, Debug, Default)]
struct C {
    re: f64,
    im: f64,
}

#[derive(Clone, Copy)]
struct Ptr<T>(*mut T);
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}
impl<T> Ptr<T> {
    #[inline(always)]
    fn at(self, i: usize) -> *mut T {
        unsafe { self.0.add(i) }
    }
}

/// Discrete Fourier transform of a mesh in place, one axis after the other, each line by the
/// direct sum (any size, O(N K); the reference does not need to be fast).
fn dft3(data: &mut [C], k: [usize; 3], inverse: bool) {
    let sign = if inverse { 1.0 } else { -1.0 };
    let strides = [k[1] * k[2], k[2], 1];
    for axis in 0..3 {
        let n = k[axis];
        let tw: Vec<C> = (0..n).map(|j| { let a = sign * 2.0 * PI * j as f64 / n as f64; C { re: a.cos(), im: a.sin() } }).collect();
        let (o1, o2) = ((axis + 1) % 3, (axis + 2) % 3);
        let p = Ptr(data.as_mut_ptr());
        (0..k[o1] * k[o2]).into_par_iter().for_each(|line| {
            let start = (line / k[o2]) * strides[o1] + (line % k[o2]) * strides[o2];
            let st = strides[axis];
            let src: Vec<C> = (0..n).map(|j| unsafe { *p.at(start + j * st) }).collect();
            for m in 0..n {
                let (mut re, mut im) = (0.0, 0.0);
                for (j, s) in src.iter().enumerate() {
                    let t = tw[(j * m) % n];
                    re += s.re * t.re - s.im * t.im;
                    im += s.re * t.im + s.im * t.re;
                }
                unsafe { *p.at(start + m * st) = C { re, im } };
            }
        });
    }
    if inverse {
        let inv = 1.0 / data.len() as f64;
        data.par_iter_mut().for_each(|c| { c.re *= inv; c.im *= inv; });
    }
}

fn to_c(x: &[f64]) -> Vec<C> {
    x.iter().map(|&re| C { re, im: 0.0 }).collect()
}

/// Real field -> multiply its transform with the real factor `f` -> real field.
fn filter(g: &Grid, x: &[f64], f: &[f64]) -> Vec<f64> {
    let mut c = to_c(x);
    dft3(&mut c, g.k, false);
    c.iter_mut().zip(f).for_each(|(c, &f)| { c.re *= f; c.im *= f; });
    dft3(&mut c, g.k, true);
    c.iter().map(|c| c.re).collect()
}

/// Per mode: the filter D of the charges, the eigenvalue K of the stencil and its parts per
/// axis, the squared wave vector per axis.
struct Modes {
    d: Vec<f64>,
    k_fd: Vec<f64>,
    k_fd_axis: Vec<[f64; 3]>,
    k2_axis: Vec<[f64; 3]>,
}

fn modes(g: &Grid, sigma: f64) -> Modes {
    let b: Vec<Vec<f32>> = (0..3).map(|d| crate::ewald::bspline_moduli(g.k[d], CHARGE_ORDER)).collect();
    let n = g.n();
    let mut m = Modes { d: vec![0.0; n], k_fd: vec![0.0; n], k_fd_axis: vec![[0.0; 3]; n], k2_axis: vec![[0.0; 3]; n] };
    for i in 0..n {
        let ix = g.split(i);
        let kv = g.kvec(ix);
        let st = g.stencil(ix);
        let k2 = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2];
        let kf = st[0] + st[1] + st[2];
        m.k_fd[i] = kf;
        m.k_fd_axis[i] = st;
        m.k2_axis[i] = kv.map(|x| x * x);
        if i > 0 {
            let bm = b[0][ix[0]] as f64 * b[1][ix[1]] as f64 * b[2][ix[2]] as f64;
            m.d[i] = (-0.5 * k2 * sigma * sigma).exp() * (bm * kf / k2).sqrt();
        }
    }
    m
}

/// Harmonic mean and its derivative with respect to the first argument.
#[inline]
fn harmonic(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (2.0 * a * b / s, 2.0 * b * b / (s * s))
}

/// Permittivity of the three faces of every node towards larger indices.
pub fn face_permittivity(g: &Grid, eps: &[f64]) -> [Vec<f64>; 3] {
    [0, 1, 2].map(|d| (0..g.n()).into_par_iter().map(|m| harmonic(eps[m], eps[g.step(m, d, true)]).0).collect())
}

/// (A x)_m of the stencil with the face permittivities `ef`.
fn apply(g: &Grid, ef: &[Vec<f64>; 3], x: &[f64]) -> Vec<f64> {
    let h = g.h();
    (0..g.n())
        .into_par_iter()
        .map(|m| {
            let mut s = 0.0;
            for d in 0..3 {
                let (up, dn) = (g.step(m, d, true), g.step(m, d, false));
                s += (ef[d][m] * (x[m] - x[up]) + ef[d][dn] * (x[m] - x[dn])) / (h[d] * h[d]);
            }
            s
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.par_iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Potential of the mesh problem.
#[derive(Clone, Debug)]
pub struct Solution {
    pub phi: Vec<f64>,
    /// Uniform field along z (slab), else 0.
    pub e0: f64,
    pub iterations: usize,
    /// |residual| / |right-hand side| at the end.
    pub residual: f64,
}

/// Solve `A phi + E_0 b = rhs` (and, with `slab_rhs` = -4 pi M_z / dV, the equation of E_0) by
/// preconditioned conjugate gradients. `eps` per node, `rhs` = 4 pi Q / dV with zero mean.
pub fn solve(g: &Grid, eps: &[f64], rhs: &[f64], slab_rhs: Option<f64>, tol: f64, max_iter: usize, start: Option<(&[f64], f64)>) -> Solution {
    let n = g.n();
    let h = g.h();
    let ef = face_permittivity(g, eps);
    let slab = slab_rhs.is_some();
    // b = d eps_z / dz on the nodes, c = sum of the z faces
    let b: Vec<f64> = if slab { (0..n).map(|m| (ef[2][m] - ef[2][g.step(m, 2, false)]) / h[2]).collect() } else { vec![0.0; n] };
    let c: f64 = ef[2].iter().sum();
    // inverse of the stencil for eps = 1 (the constant mode takes the value of the smallest other one)
    let mut inv_k: Vec<f64> = (0..n).map(|i| { let s = g.stencil(g.split(i)); s[0] + s[1] + s[2] }).collect();
    let kmin = inv_k.iter().skip(1).cloned().fold(f64::INFINITY, f64::min);
    inv_k[0] = kmin;
    inv_k.iter_mut().for_each(|x| *x = 1.0 / *x);
    let isq: Vec<f64> = eps.iter().map(|e| e.powf(-PRECONDITIONER)).collect();
    let precond = |r: &[f64]| -> Vec<f64> {
        let s: Vec<f64> = r.iter().zip(&isq).map(|(a, b)| a * b).collect();
        let t = filter(g, &s, &inv_k);
        t.iter().zip(&isq).map(|(a, b)| a * b).collect()
    };
    let op = |x: &[f64], xe: f64| -> (Vec<f64>, f64) {
        let mut y = apply(g, &ef, x);
        if slab {
            y.iter_mut().zip(&b).for_each(|(y, b)| *y += xe * b);
            (y, dot(&b, x) + c * xe)
        } else {
            (y, 0.0)
        }
    };
    let (mut x, mut xe) = match start {
        Some((p, e)) => (p.to_vec(), if slab { e } else { 0.0 }),
        None => (vec![0.0; n], 0.0),
    };
    let (ax, axe) = op(&x, xe);
    let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(a, b)| a - b).collect();
    let mut re = slab_rhs.map_or(0.0, |v| v - axe);
    let norm = (dot(rhs, rhs) + slab_rhs.map_or(0.0, |v| v * v / c)).sqrt().max(1e-300);
    let res = |r: &[f64], re: f64| (dot(r, r) + if slab { re * re / c } else { 0.0 }).sqrt() / norm;
    let mut z = precond(&r);
    let mut ze = if slab { re / c } else { 0.0 };
    let (mut p, mut pe) = (z.clone(), ze);
    let mut rz = dot(&r, &z) + re * ze;
    let mut it = 0;
    let mut resid = res(&r, re);
    while resid > tol && it < max_iter {
        let (ap, ape) = op(&p, pe);
        let alpha = rz / (dot(&p, &ap) + pe * ape);
        x.iter_mut().zip(&p).for_each(|(x, p)| *x += alpha * p);
        r.iter_mut().zip(&ap).for_each(|(r, a)| *r -= alpha * a);
        xe += alpha * pe;
        re -= alpha * ape;
        it += 1;
        resid = res(&r, re);
        if resid <= tol {
            break;
        }
        z = precond(&r);
        ze = if slab { re / c } else { 0.0 };
        let rz_new = dot(&r, &z) + re * ze;
        let beta = rz_new / rz;
        rz = rz_new;
        p.iter_mut().zip(&z).for_each(|(p, z)| *p = z + beta * *p);
        pe = ze + beta * pe;
    }
    Solution { phi: x, e0: xe, iterations: it, residual: resid }
}

/// Parameters of [`reference`].
#[derive(Clone, Copy, Debug)]
pub struct Model {
    /// Gamma_0 = l_B0 kT / r_c (energy of two unit charges at 1 r_c in a vacuum).
    pub gamma0: f64,
    /// Width of the charge clouds in r_c.
    pub sigma: f64,
    /// Permittivity where there are no beads.
    pub eps_bg: f64,
    /// Weight of the background per node (absolute).
    pub w_bg: f64,
    pub tol: f64,
    pub max_iter: usize,
}

/// Result of [`reference`].
#[derive(Clone, Debug)]
pub struct Reference {
    pub energy: f64,
    /// Forces on all beads (on the charges and on the dielectric).
    pub forces: Vec<[f64; 3]>,
    /// The part of `forces` that acts through the permittivity.
    pub dielectric_forces: Vec<[f64; 3]>,
    /// W_aa = -dU / d ln L_a (for a slab: box, heights of the beads and mesh box scaled together).
    pub virial: [f64; 3],
    pub solution: Solution,
    /// Permittivity of the nodes.
    pub eps: Vec<f64>,
    /// Filtered charge per node Q_m.
    pub charge: Vec<f64>,
    pub grid: Grid,
}

/// Spread the charges with splines of order 6 (unfiltered).
pub fn spread_charges(g: &Grid, pos: &[[f64; 3]], q: &[f64]) -> Vec<f64> {
    let mut mesh = vec![0.0; g.n()];
    for (p, &qi) in pos.iter().zip(q) {
        if qi == 0.0 {
            continue;
        }
        let (base, w, _) = stencil_of::<CHARGE_ORDER>(g, *p);
        for a in 0..CHARGE_ORDER {
            let ix = wrap(base[0] + a as i64, g.k[0]);
            for b in 0..CHARGE_ORDER {
                let iy = wrap(base[1] + b as i64, g.k[1]);
                for c in 0..CHARGE_ORDER {
                    let iz = wrap(base[2] + c as i64, g.k[2]);
                    mesh[g.idx([ix, iy, iz])] += qi * w[0][a] * w[1][b] * w[2][c];
                }
            }
        }
    }
    mesh
}

/// Permittivity of the nodes from the beads and the sum of the weights of each node (the
/// background included).
pub fn node_permittivity(g: &Grid, pos: &[[f64; 3]], eps_bead: &[f64], eps_bg: f64, w_bg: f64) -> (Vec<f64>, Vec<f64>) {
    let n = g.n();
    let (mut num, mut den) = (vec![w_bg * eps_bg; n], vec![w_bg; n]);
    for (p, &e) in pos.iter().zip(eps_bead) {
        let (base, w, _) = stencil_of::<EPS_ORDER>(g, *p);
        for a in 0..EPS_ORDER {
            let ix = wrap(base[0] + a as i64, g.k[0]);
            for b in 0..EPS_ORDER {
                let iy = wrap(base[1] + b as i64, g.k[1]);
                for c in 0..EPS_ORDER {
                    let m = g.idx([ix, iy, wrap(base[2] + c as i64, g.k[2])]);
                    let wt = w[0][a] * w[1][b] * w[2][c];
                    num[m] += wt * e;
                    den[m] += wt;
                }
            }
        }
    }
    num.iter_mut().zip(&den).for_each(|(n, d)| *n /= d);
    (num, den)
}

/// Field energy sums -(dV / 8 pi) sum eps_f E_f^2 per axis and dU / d eps of every node (both
/// without Gamma_0).
fn field_terms(g: &Grid, eps: &[f64], ef: &[Vec<f64>; 3], phi: &[f64], e0: f64) -> ([f64; 3], Vec<f64>) {
    let h = g.h();
    let pref = g.dv() / (8.0 * PI);
    let e2 = |m: usize, d: usize| -> f64 {
        let e = -(phi[g.step(m, d, true)] - phi[m]) / h[d] + if d == 2 { e0 } else { 0.0 };
        e * e
    };
    let mut t = [0.0; 3];
    for d in 0..3 {
        t[d] = -pref * (0..g.n()).into_par_iter().map(|m| ef[d][m] * e2(m, d)).sum::<f64>();
    }
    let grad: Vec<f64> = (0..g.n())
        .into_par_iter()
        .map(|m| {
            let mut s = 0.0;
            for d in 0..3 {
                let dn = g.step(m, d, false);
                // d eps_f / d eps_m of a harmonic mean: eps_f^2 / (2 eps_m^2)
                s += e2(m, d) * ef[d][m] * ef[d][m] + e2(dn, d) * ef[d][dn] * ef[d][dn];
            }
            -pref * s / (2.0 * eps[m] * eps[m])
        })
        .collect();
    (t, grad)
}

/// The model on the CPU: energy, forces on all beads and virial. `q` and `eps_bead` per bead (q
/// = 0 for uncharged beads), `k` the mesh, `slab`: height of the mesh box for a system with
/// walls in z (beads in 0 <= z <= lbox[2]), None for a periodic box. `start`: potential to start
/// the solver from.
pub fn reference(model: &Model, pos: &[[f64; 3]], q: &[f64], eps_bead: &[f64], lbox: [f64; 3], k: [usize; 3], slab: Option<f64>, start: Option<(&[f64], f64)>) -> Reference {
    let g = Grid { k, l: [lbox[0], lbox[1], slab.unwrap_or(lbox[2])] };
    let n = g.n();
    let dv = g.dv();
    let md = modes(&g, model.sigma);
    // charges
    let raw = spread_charges(&g, pos, q);
    let mut raw_k = to_c(&raw);
    dft3(&mut raw_k, g.k, false);
    let mut qk = raw_k.clone();
    qk.iter_mut().zip(&md.d).for_each(|(c, &f)| { c.re *= f; c.im *= f; });
    dft3(&mut qk, g.k, true);
    let charge: Vec<f64> = qk.iter().map(|c| c.re).collect();
    let rhs: Vec<f64> = charge.iter().map(|x| 4.0 * PI * x / dv).collect();
    let mz: f64 = pos.iter().zip(q).map(|(p, q)| q * p[2]).sum();
    if slab.is_some() {
        let qt: f64 = q.iter().sum();
        assert!(qt.abs() < 1e-6 * q.iter().map(|x| x.abs()).sum::<f64>().max(1.0), "a slab with the local permittivity must be neutral");
    }
    // permittivity
    let (eps, den) = node_permittivity(&g, pos, eps_bead, model.eps_bg, model.w_bg);
    let ef = face_permittivity(&g, &eps);
    let sol = solve(&g, &eps, &rhs, slab.map(|_| -4.0 * PI * mz / dv), model.tol, model.max_iter, start);
    let (phi, e0) = (&sol.phi, sol.e0);
    let (t, grad) = field_terms(&g, &eps, &ef, phi, e0);
    let energy = model.gamma0 * (dot(&charge, phi) - e0 * mz + t[0] + t[1] + t[2]);
    // forces on the charges: the potential back through the filter
    let mut phi_k = to_c(phi);
    dft3(&mut phi_k, g.k, false);
    let mut pf = phi_k.clone();
    pf.iter_mut().zip(&md.d).for_each(|(c, &f)| { c.re *= f; c.im *= f; });
    dft3(&mut pf, g.k, true);
    let mut forces = vec![[0.0; 3]; pos.len()];
    for (i, (p, &qi)) in pos.iter().zip(q).enumerate() {
        if qi == 0.0 {
            continue;
        }
        let (base, w, dw) = stencil_of::<CHARGE_ORDER>(&g, *p);
        let mut s = [0.0; 3];
        for a in 0..CHARGE_ORDER {
            let ix = wrap(base[0] + a as i64, g.k[0]);
            for b in 0..CHARGE_ORDER {
                let iy = wrap(base[1] + b as i64, g.k[1]);
                for c in 0..CHARGE_ORDER {
                    let v = pf[g.idx([ix, iy, wrap(base[2] + c as i64, g.k[2])])].re;
                    s[0] += dw[0][a] * w[1][b] * w[2][c] * v;
                    s[1] += w[0][a] * dw[1][b] * w[2][c] * v;
                    s[2] += w[0][a] * w[1][b] * dw[2][c] * v;
                }
            }
        }
        forces[i] = [-model.gamma0 * qi * s[0], -model.gamma0 * qi * s[1], -model.gamma0 * qi * (s[2] - e0)];
    }
    // forces on the dielectric: F_j = -sum_m dU/d eps_m (eps_j - eps_m) grad w_m / den_m
    let mut dielectric_forces = vec![[0.0; 3]; pos.len()];
    for (j, (p, &e)) in pos.iter().zip(eps_bead).enumerate() {
        let (base, w, dw) = stencil_of::<EPS_ORDER>(&g, *p);
        let mut s = [0.0; 3];
        for a in 0..EPS_ORDER {
            let ix = wrap(base[0] + a as i64, g.k[0]);
            for b in 0..EPS_ORDER {
                let iy = wrap(base[1] + b as i64, g.k[1]);
                for c in 0..EPS_ORDER {
                    let m = g.idx([ix, iy, wrap(base[2] + c as i64, g.k[2])]);
                    let v = grad[m] * (e - eps[m]) / den[m];
                    s[0] += dw[0][a] * w[1][b] * w[2][c] * v;
                    s[1] += w[0][a] * dw[1][b] * w[2][c] * v;
                    s[2] += w[0][a] * w[1][b] * dw[2][c] * v;
                }
            }
        }
        dielectric_forces[j] = s.map(|x| -model.gamma0 * x);
        for d in 0..3 {
            forces[j][d] += dielectric_forces[j][d];
        }
    }
    // virial
    let mut virial = [0.0; 3];
    {
        let tt = t[0] + t[1] + t[2];
        for a in 0..3 {
            let mut s = 0.0;
            for i in 1..n {
                let re = raw_k[i].re * phi_k[i].re + raw_k[i].im * phi_k[i].im;
                let k2 = md.k2_axis[i][0] + md.k2_axis[i][1] + md.k2_axis[i][2];
                s += md.d[i] * re * (md.k2_axis[i][a] * model.sigma * model.sigma + md.k2_axis[i][a] / k2 - md.k_fd_axis[i][a] / md.k_fd[i]);
            }
            virial[a] = -model.gamma0 * (s / n as f64 + tt - 2.0 * t[a]);
        }
    }
    Reference { energy, forces, dielectric_forces, virial, solution: sol, eps, charge, grid: g }
}

/// Mean of a mesh field over x and y for every z node.
pub fn lateral_mean(g: &Grid, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; g.k[2]];
    for (m, v) in x.iter().enumerate() {
        out[m % g.k[2]] += v;
    }
    out.iter_mut().for_each(|v| *v /= (g.k[0] * g.k[1]) as f64);
    out
}

/// z of the beads that mesh node `iz` stands for (the splines shift the mesh by three nodes).
pub fn node_height(iz: usize, kz: usize, l_mesh: f64) -> f64 {
    (iz + 3) as f64 * l_mesh / kz as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn model(gamma0: f64) -> Model {
        Model { gamma0, sigma: 0.5, eps_bg: 74.0, w_bg: 1e-4 * 0.375, tol: 1e-11, max_iter: 2000 }
    }

    /// Beads at random; one in `every` carries a charge (alternating sign). Types: water 74, oil 2 in the
    /// lower part of the box (z < `oil_top`), ester 7 mixed in.
    fn system(seed: u64, n: usize, l: [f64; 3], every: usize, oil_top: f64) -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let pos: Vec<[f64; 3]> = (0..n).map(|_| [0, 1, 2].map(|a| rng.range(0.0, l[a]))).collect();
        let q: Vec<f64> = (0..n).map(|i| if i % every == 0 { if (i / every) % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 }).collect();
        let eps: Vec<f64> = pos.iter().map(|p| if p[2] < oil_top { if rng.uniform() < 0.2 { 7.0 } else { 2.0 } } else { 74.0 }).collect();
        (pos, q, eps)
    }

    #[test]
    fn spline_weights() {
        for &w in &[0.0, 0.3, 0.77] {
            let (t4, d4) = bspline_weights::<4>(w);
            let want = [(1.0 - w).powi(3) / 6.0, (3.0 * w.powi(3) - 6.0 * w * w + 4.0) / 6.0, (-3.0 * w.powi(3) + 3.0 * w * w + 3.0 * w + 1.0) / 6.0, w.powi(3) / 6.0];
            for j in 0..4 {
                assert!((t4[j] - want[j]).abs() < 1e-14);
            }
            assert!(d4.iter().sum::<f64>().abs() < 1e-14);
            let (t6, d6) = bspline_weights::<6>(w);
            assert!((t6.iter().sum::<f64>() - 1.0).abs() < 1e-14 && d6.iter().sum::<f64>().abs() < 1e-14);
            for j in 0..6 {
                assert!((t6[j] - crate::ewald::bspline(6, w + 5.0 - j as f64)).abs() < 1e-14);
            }
            let h = 1e-6;
            let (up, _) = bspline_weights::<6>(w + h);
            let (dn, _) = bspline_weights::<6>((w - h).max(0.0));
            if w > 0.0 {
                for j in 0..6 {
                    assert!(((up[j] - dn[j]) / (2.0 * h) - d6[j]).abs() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn transform_round_trip() {
        let k = [6, 10, 8];
        let mut rng = Rng::new(1);
        let x: Vec<f64> = (0..480).map(|_| rng.range(-1.0, 1.0)).collect();
        let mut c = to_c(&x);
        dft3(&mut c, k, false);
        // Parseval
        let s: f64 = c.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f64>() / 480.0;
        assert!((s - x.iter().map(|v| v * v).sum::<f64>()).abs() < 1e-10);
        dft3(&mut c, k, true);
        assert!(c.iter().zip(&x).all(|(c, x)| (c.re - x).abs() < 1e-12 && c.im.abs() < 1e-12));
    }

    /// Test 1: with one permittivity the model is the Ewald sum of charge clouds; the difference
    /// from the exact sum is the error of the mesh (B-splines of order 6 at h = sigma).
    #[test]
    fn uniform_permittivity_is_the_ewald_sum() {
        let l = [6.0, 7.0, 5.0];
        let (pos, q, _) = system(7, 60, l, 2, 0.0);
        let eps = vec![74.0; pos.len()];
        let k = [12, 14, 10];
        let r = reference(&model(74.0 * 1.3), &pos, &q, &eps, l, k, None, None);
        let pc: Vec<[f64; 3]> = pos.iter().zip(&q).filter(|(_, q)| **q != 0.0).map(|(p, _)| *p).collect();
        let qc: Vec<f64> = q.iter().cloned().filter(|q| *q != 0.0).collect();
        let ex = crate::ewald::reference(&pc, &qc, l, 1.3, 0.5, None);
        assert!((r.energy - ex.energy).abs() < 2e-3 * ex.energy.abs(), "energy {} vs {}", r.energy, ex.energy);
        let (mut s2, mut d2) = (0.0, 0.0);
        let mut c = 0;
        for i in 0..pos.len() {
            if q[i] == 0.0 {
                assert!(r.forces[i].iter().all(|f| f.abs() < 1e-9), "force on an uncharged bead in a uniform medium");
                continue;
            }
            for d in 0..3 {
                s2 += ex.forces[c][d].powi(2);
                d2 += (r.forces[i][d] - ex.forces[c][d]).powi(2);
            }
            c += 1;
        }
        assert!((d2 / s2).sqrt() < 3e-3, "relative rms force error {}", (d2 / s2).sqrt());
        for d in 0..3 {
            assert!((r.virial[d] - ex.virial[d]).abs() < 5e-3 * ex.energy.abs(), "virial {d}: {} vs {}", r.virial[d], ex.virial[d]);
        }
    }

    fn check_derivatives(slab: bool) {
        let l = [5.0, 6.0, 5.5];
        let (pos, q, eps) = system(11, 500, l, 10, 2.5);
        let k = [10, 12, if slab { 33 } else { 11 }];
        let sl = slab.then_some(16.5);
        let m = model(90.0);
        let r = reference(&m, &pos, &q, &eps, l, k, sl, None);
        assert!(r.solution.residual < 1e-10);
        let scale = r.forces.iter().flat_map(|f| f.iter()).fold(0.0f64, |m, &x| m.max(x.abs()));
        assert!(r.dielectric_forces.iter().flat_map(|f| f.iter()).fold(0.0f64, |m, &x| m.max(x.abs())) > 0.01 * scale, "no dielectric forces in the test system");
        let h = 1e-5;
        for &i in &[0usize, 10, 250, 3, 17, 101, 333, 499] {
            for a in 0..3 {
                let mut p = pos.clone();
                p[i][a] += h;
                let up = reference(&m, &p, &q, &eps, l, k, sl, Some((&r.solution.phi, r.solution.e0))).energy;
                p[i][a] -= 2.0 * h;
                let dn = reference(&m, &p, &q, &eps, l, k, sl, Some((&r.solution.phi, r.solution.e0))).energy;
                let num = -(up - dn) / (2.0 * h);
                assert!((num - r.forces[i][a]).abs() < 2e-6 * scale, "bead {i} axis {a}: {num} vs {} (scale {scale})", r.forces[i][a]);
            }
        }
        for a in 0..3 {
            let e = |s: f64| {
                let mut ls = l;
                ls[a] *= s;
                let p: Vec<[f64; 3]> = pos.iter().map(|x| { let mut y = *x; y[a] *= s; y }).collect();
                reference(&m, &p, &q, &eps, ls, k, sl.map(|v| if a == 2 { v * s } else { v }), Some((&r.solution.phi, r.solution.e0))).energy
            };
            let num = -(e(1.0 + h) - e(1.0 - h)) / (2.0 * h);
            assert!((num - r.virial[a]).abs() < 1e-6 * r.energy.abs().max(1.0), "virial {a}: {num} vs {}", r.virial[a]);
        }
    }

    /// Test 2: forces on charged and uncharged beads and the virial are the derivatives of the energy.
    #[test]
    fn forces_and_virial_are_derivatives() {
        check_derivatives(false);
    }

    #[test]
    fn slab_forces_are_derivatives() {
        check_derivatives(true);
    }

    /// Nodes of a laterally uniform sheet of charge at height z (one charge per lateral node).
    fn sheet(g: &Grid, z: f64, q: f64, pos: &mut Vec<[f64; 3]>, qs: &mut Vec<f64>) {
        let h = g.h();
        for ix in 0..g.k[0] {
            for iy in 0..g.k[1] {
                pos.push([ix as f64 * h[0], iy as f64 * h[1], z]);
                qs.push(q);
            }
        }
    }

    /// Test 3a: a layer of low permittivity between two sheets of opposite charge. Isolated slab:
    /// potential difference 4 pi s sum d / eps (capacitors in series), no field outside.
    #[test]
    fn layers_in_series() {
        let (lz, kz, gap) = (12.0, 24usize, 3.0);
        let g = Grid { k: [4, 4, (kz as f64 * gap) as usize], l: [2.0, 2.0, lz * gap] };
        let h = g.h()[2];
        // node iz holds the beads at z = (iz + 3) h: oil in the 7 cells around z = 4.5 ... 7.5 (4.25 to 7.75)
        let mut eps = vec![74.0; g.n()];
        for m in 0..g.n() {
            let z = node_height(m % g.k[2], g.k[2], g.l[2]);
            if z > 4.25 && z < 7.75 {
                eps[m] = 2.0;
            }
        }
        let (mut pos, mut q) = (Vec::new(), Vec::new());
        let s = 0.01; // charge per lateral node
        sheet(&g, 1.5, -s, &mut pos, &mut q);
        sheet(&g, 10.5, s, &mut pos, &mut q);
        let md = modes(&g, 0.5);
        let charge = filter(&g, &spread_charges(&g, &pos, &q), &md.d);
        let dv = g.dv();
        let rhs: Vec<f64> = charge.iter().map(|x| 4.0 * PI * x / dv).collect();
        let mz: f64 = pos.iter().zip(&q).map(|(p, q)| q * p[2]).sum();
        let sol = solve(&g, &eps, &rhs, Some(-4.0 * PI * mz / dv), 1e-13, 5000, None);
        let prof = lateral_mean(&g, &sol.phi);
        // total potential Phi = phi - E_0 z at two heights outside the sheets
        let iz = |z: f64| ((z / h).round() as i64 - 3).rem_euclid(g.k[2] as i64) as usize;
        let (z1, z2) = (-2.0, 14.0);
        let dphi = prof[iz(z2)] - prof[iz(z1)] - sol.e0 * (z2 - z1);
        // series capacitor: charge per area s / (h_x h_y); between the sheets 9 r_c, of which 3.5 of oil
        let sig = s / (g.h()[0] * g.h()[1]);
        let want = 4.0 * PI * sig * (3.5 / 2.0 + 5.5 / 74.0);
        // the field points from the positive sheet (above) to the negative one: Phi is higher above
        assert!((dphi - want).abs() < 1e-5 * want, "potential difference {dphi} vs {want}");
        // no field outside
        let out = prof[iz(14.0)] - prof[iz(13.5)] - sol.e0 * 0.5;
        assert!(out.abs() < 1e-6 * want, "field outside {out}");
        // energy: (1/2) Q dPhi of sharp sheets less the part inside the two clouds, where the field
        // builds up over their width: mean |z| of two clouds folded, 2 sigma / sqrt(pi), in water
        let u = 0.5 * (dot(&charge, &sol.phi) - sol.e0 * mz);
        let want_u = 0.5 * s * 16.0 * 4.0 * PI * sig * (3.5 / 2.0 + 5.5 / 74.0 - 2.0 * 0.5 / PI.sqrt() / 74.0);
        assert!((u - want_u).abs() < 1e-5 * want_u, "energy {u} vs {want_u}");
        // with water everywhere: 4 pi s d / eps_w
        let sol_w = solve(&g, &vec![74.0; g.n()], &rhs, Some(-4.0 * PI * mz / dv), 1e-13, 5000, None);
        let pw = lateral_mean(&g, &sol_w.phi);
        let dw = pw[iz(z2)] - pw[iz(z1)] - sol_w.e0 * (z2 - z1);
        assert!((dw - 4.0 * PI * sig * 9.0 / 74.0).abs() < 1e-5 * dw, "uniform {dw}");
        // periodic box of the height of the layer (no gap): the mean field is zero, D is +-D_1 between
        // and D_2 outside the sheets with D_1 - D_2 = 4 pi s and D_1 (3.5 / 2 + 5.5 / 74) + D_2 3 / 74 = 0
        let gp = Grid { k: [4, 4, kz], l: [2.0, 2.0, lz] };
        let mut eps_p = vec![74.0; gp.n()];
        for m in 0..gp.n() {
            let z = node_height(m % kz, kz, lz);
            if z > 4.25 && z < 7.75 {
                eps_p[m] = 2.0;
            }
        }
        let mdp = modes(&gp, 0.5);
        let cp = filter(&gp, &spread_charges(&gp, &pos, &q), &mdp.d);
        let rp: Vec<f64> = cp.iter().map(|x| 4.0 * PI * x / gp.dv()).collect();
        let sp = solve(&gp, &eps_p, &rp, None, 1e-13, 5000, None);
        let pp = lateral_mean(&gp, &sp.phi);
        let (a_in, a_out) = (3.5 / 2.0 + 5.5 / 74.0, 3.0 / 74.0);
        let d1 = 4.0 * PI * sig * a_out / (a_in + a_out);
        // between z = 4 (below the oil) and z = 8 (above it): 3.5 of oil and 0.5 of water
        let izp = |z: f64| ((z / h).round() as i64 - 3).rem_euclid(kz as i64) as usize;
        let drop = pp[izp(8.0)] - pp[izp(4.0)];
        assert!((drop - d1 * (3.5 / 2.0 + 0.5 / 74.0)).abs() < 1e-4 * drop.abs(), "periodic: {drop} vs {}", d1 * (3.5 / 2.0 + 0.5 / 74.0));
    }

    /// Uniform medium of permittivity `e`: energy of point configurations against the exact Ewald sum
    /// with Gamma_0 / e.
    fn uniform_energy(pos: &[[f64; 3]], q: &[f64], e: f64, l: [f64; 3], k: [usize; 3]) -> f64 {
        let g = Grid { k, l };
        let md = modes(&g, 0.5);
        let charge = filter(&g, &spread_charges(&g, pos, q), &md.d);
        let rhs: Vec<f64> = charge.iter().map(|x| 4.0 * PI * x / g.dv()).collect();
        let sol = solve(&g, &vec![e; g.n()], &rhs, None, 1e-12, 2000, None);
        0.5 * dot(&charge, &sol.phi)
    }

    /// Tests 3b and 3c: one ion and two ions in uniform media (energies in Gamma_0).
    #[test]
    fn ions_in_uniform_media() {
        let l = [12.0; 3];
        let k = [24; 3];
        let c = [6.1, 5.9, 6.2];
        // one ion: the self energy of the cloud is the Born energy of the radius sqrt(pi) sigma in the
        // medium (minus the term of the periodic images, which the exact sum has too)
        // (the exact sum adds the energy of the neutralising background, which the mesh leaves out)
        let exact1 = crate::ewald::reference(&[c], &[1.0], l, 1.0, 0.5, None).energy - crate::ewald::background_energy(1.0, 1.0, 0.5, l[0] * l[1] * l[2]);
        let born_c = 1.0 / (2.0 * PI.sqrt() * 0.5);
        for e in [74.0, 20.0, 2.0] {
            let u = uniform_energy(&[c], &[1.0], e, l, k);
            assert!((u - exact1 / e).abs() < 5e-4 * exact1 / e, "self energy at eps {e}: {u} vs {}", exact1 / e);
        }
        // transfer water -> oil with the explicit rest of the Born term: B (1 / eps - 1 / eps_w)
        let radius = 0.55; // r_c
        let [f1, f2] = resplit(radius, 0.5);
        assert!((f1 + f2 - (1.0 - radius / (PI.sqrt() * 0.5))).abs() < 1e-9);
        let b = 1.0 / (2.0 * radius);
        let images = born_c - exact1; // same in both media up to 1 / eps
        let transfer = |e: f64| uniform_energy(&[c], &[1.0], e, l, k) + images / e + b * (f1 + f2) / e;
        let (t_w, t_o) = (transfer(74.0), transfer(2.0));
        let want = b * (1.0 / 2.0 - 1.0 / 74.0);
        assert!((t_o - t_w - want).abs() < 5e-4 * want, "transfer {} vs {want}", t_o - t_w);
        // two ions at r: q1 q2 erf(r / 2 sigma) / (eps r) (difference of two distances, images by the exact sum)
        for e in [74.0, 2.0] {
            for r in [0.4, 1.0, 2.0] {
                let p2 = [c[0] + r * 0.6, c[1] + r * 0.8, c[2]];
                let u = uniform_energy(&[c, p2], &[1.0, -1.0], e, l, k);
                let ex = crate::ewald::reference(&[c, p2], &[1.0, -1.0], l, 1.0, 0.5, None).energy / e;
                assert!((u - ex).abs() < 2e-3 * ex.abs(), "pair at {r}, eps {e}: {u} vs {ex}");
                // against the isolated pair: 2 self energies - erf(r / 2 sigma) / r, images of a dipole small
                let iso = (2.0 * born_c - crate::ewald::erf(r) / r) / e;
                assert!((u - iso).abs() < 0.02 * iso.abs(), "pair at {r}, eps {e}: {u} vs isolated {iso}");
            }
        }
    }

    /// Iterations of the solver for a layer of oil in water with ions (printed with --nocapture).
    #[test]
    fn solver_iterations() {
        let l = [8.0, 8.0, 10.0];
        let (pos, q, eps) = system(5, 1920, l, 40, 4.0);
        let k = [16, 16, 20];
        let mut m = model(90.0);
        for tol in [1e-3, 1e-4, 1e-5, 1e-6, 1e-8] {
            m.tol = tol;
            let cold = reference(&m, &pos, &q, &eps, l, k, None, None);
            // one time step later: every bead moved by about 0.03 r_c
            let mut rng = Rng::new(9);
            let p2: Vec<[f64; 3]> = pos.iter().map(|p| [0, 1, 2].map(|a| (p[a] + 0.03 * rng.normal()).rem_euclid(l[a]))).collect();
            let warm = reference(&m, &p2, &q, &eps, l, k, None, Some((&cold.solution.phi, 0.0)));
            let sl = reference(&m, &pos, &q, &eps, l, [16, 16, 60], Some(30.0), None);
            // a box of twice the edge
            let l2 = [16.0, 16.0, 20.0];
            let (p3, q3, e3) = system(6, 15360, l2, 40, 8.0);
            let big = reference(&m, &p3, &q3, &e3, l2, [32, 32, 40], None, None).solution.iterations;
            let big_slab = reference(&m, &p3, &q3, &e3, l2, [32, 32, 120], Some(60.0), None).solution.iterations;
            println!("tol {tol:e}, box 16 x 16 x 20: cold {big} iterations, slab {big_slab}");
            println!("tol {tol:e}: cold {} iterations, warm {} (periodic), slab cold {}; eps min {:.2} max {:.2}", cold.solution.iterations, warm.solution.iterations, sl.solution.iterations,
                cold.eps.iter().cloned().fold(f64::INFINITY, f64::min), cold.eps.iter().cloned().fold(0.0, f64::max));
            assert!(cold.solution.residual <= tol && warm.solution.iterations <= cold.solution.iterations);
        }
    }

    /// Test 3d: an ion in water above a planar interface to oil. On the other side the potential is
    /// that of the charge in a medium of the mean permittivity, 2 q / ((eps_1 + eps_2) r) (image
    /// charges). Compared is the difference of the potential felt by a cloud at two points of the
    /// same depth in the oil: it is free of the neutralising background, and the lateral images of
    /// the ion add the same expression at their distances (summed here). With ion and points 4 sigma
    /// from the interface the mesh of spacing sigma / 2 gives the image-charge solution, the mesh of
    /// the engine (spacing sigma) is 8 % below it (1.5e-4 Gamma_0). At 2 sigma the clouds reach
    /// into the oil, where a part of a cloud counts eps_water / eps_oil times more: 45 % above the
    /// solution for point charges on either mesh. Printed with --nocapture.
    #[test]
    fn across_an_interface() {
        let (e_oil, e_w, sg) = (2.0, 74.0, 0.5);
        let l = [16.0; 3];
        let mut dev = Vec::new();
        for k in [[32usize; 3], [64; 3]] {
            let g = Grid { k, l };
            let zi = l[2] / 2.0;
            // oil below the interface: node iz holds the beads at (iz + 3) h, the faces lie at the half steps
            let hh = g.h()[2] / 2.0;
            let eps: Vec<f64> = (0..g.n()).map(|m| if node_height(m % k[2], k[2], l[2]).rem_euclid(l[2]) < zi - hh { e_oil } else { e_w }).collect();
            let md = modes(&g, sg);
            let at = |pf: &[f64], p: [f64; 3]| {
                let (base, w, _) = stencil_of::<CHARGE_ORDER>(&g, p);
                let mut s = 0.0;
                for a in 0..CHARGE_ORDER {
                    for b in 0..CHARGE_ORDER {
                        for c in 0..CHARGE_ORDER {
                            s += w[0][a] * w[1][b] * w[2][c] * pf[g.idx([wrap(base[0] + a as i64, k[0]), wrap(base[1] + b as i64, k[1]), wrap(base[2] + c as i64, k[2])])];
                        }
                    }
                }
                s
            };
            for (d, sft) in [(2.0, 4.0), (1.0, 2.0)] {
                let ion = [l[0] / 2.0, l[1] / 2.0, zi + d - hh];
                let charge = filter(&g, &spread_charges(&g, &[ion], &[1.0]), &md.d);
                let rhs: Vec<f64> = charge.iter().map(|x| 4.0 * PI * x / g.dv()).collect();
                let sol = solve(&g, &eps, &rhs, None, 1e-12, 5000, None);
                let pf = filter(&g, &sol.phi, &md.d);
                let (p1, p2) = ([ion[0], ion[1], zi - d - hh], [ion[0] + sft, ion[1], zi - d - hh]);
                let got = at(&pf, p1) - at(&pf, p2);
                // image-charge solution with the lateral images of the ion
                let kern = |r: f64| crate::ewald::erf(r / (2.0 * sg)) / r;
                let mut sum = 0.0;
                let nmax = 300i64;
                for i in -nmax..=nmax {
                    for j in -nmax..=nmax {
                        let (x, y) = (i as f64 * l[0], j as f64 * l[1]);
                        sum += kern((x * x + y * y + 4.0 * d * d).sqrt()) - kern(((x - sft) * (x - sft) + y * y + 4.0 * d * d).sqrt());
                    }
                }
                let want = 2.0 / (e_oil + e_w) * sum;
                println!(
                    "mesh spacing {}, ion {d} r_c above the interface: potential difference in the oil {got:.6} vs image charges {want:.6} ({:+.2} %), {} iterations",
                    g.h()[0], 100.0 * (got / want - 1.0), sol.iterations
                );
                dev.push(got / want - 1.0);
            }
        }
        assert!(dev[2].abs() < 0.02, "fine mesh, 4 sigma from the interface: {:+.4}", dev[2]);
        assert!(dev[0].abs() < 0.12, "mesh of the engine, 4 sigma from the interface: {:+.4}", dev[0]);
        assert!((dev[1] - dev[3]).abs() < 0.01, "2 sigma from the interface: the two meshes differ, {:+.4} {:+.4}", dev[1], dev[3]);
    }

    /// Test 5: nothing counted twice. In a uniform medium the model without the mesh permittivity
    /// (Ewald sum of water, Born term with the shares f and 1 - f, pair term) is exact. The mesh with
    /// the permittivity of the medium plus the Born term with the shares of [`resplit`] and without
    /// pair term must give the same energy, up to the periodic images of the ions, which the mesh
    /// now also scales with 1 / eps (printed with --nocapture).
    #[test]
    fn no_double_counting() {
        use crate::born;
        let l = [8.0; 3];
        let k = [16; 3];
        let (t_k, rc, kt) = (310.0, 5.91, 1.0);
        let charge = [0.0f32, 1.0, -1.0];
        let radius = [0.0, 3.3, 3.0];
        let mut rng = Rng::new(3);
        let c = [4.1, 3.9, 4.2];
        for eps_m in [2.0, 20.0] {
            let eps_t = [eps_m; 3];
            let old = born::Born::new(&charge, &eps_t, &radius, t_k, rc, kt).with_pairs(0.5);
            let mut new = born::Born::new(&charge, &eps_t, &radius, t_k, rc, kt);
            new.mesh_sigma = Some(0.5);
            let eps_w = 1.0 / old.inv_eps_ref as f64;
            let g0 = old.coupling as f64;
            let m = Model { gamma0: g0, sigma: 0.5, eps_bg: eps_w, w_bg: BACKGROUND * 0.375, tol: 1e-11, max_iter: 2000 };
            for (what, ions) in [("one cation", vec![(c, 1)]), ("pair at 0.8 r_c", vec![(c, 1), ([c[0] + 0.48, c[1] + 0.64, c[2]], 2)]), ("pair at 1.8 r_c", vec![(c, 1), ([c[0] + 1.08, c[1], c[2] + 1.44], 2)])] {
                let mut pos: Vec<[f64; 3]> = ions.iter().map(|x| x.0).collect();
                let mut types: Vec<i32> = ions.iter().map(|x| x.1).collect();
                for _ in 0..1536 - ions.len() {
                    pos.push([0, 1, 2].map(|a| rng.range(0.0, l[a])));
                    types.push(0);
                }
                let q: Vec<f64> = types.iter().map(|&t| charge[t as usize] as f64).collect();
                let eb = vec![eps_m; pos.len()];
                let ip: Vec<[f64; 3]> = ions.iter().map(|x| x.0).collect();
                let iq: Vec<f64> = ions.iter().map(|x| charge[x.1 as usize] as f64).collect();
                let qt: f64 = iq.iter().sum();
                // Ewald sum for unit coupling without the background of a net charge
                let unit = crate::ewald::reference(&ip, &iq, l, 1.0, 0.5, None).energy - crate::ewald::background_energy(qt, 1.0, 0.5, 512.0);
                let mesh_new = reference(&m, &pos, &q, &eb, l, k, None, None).energy;
                let (b_old, b_new) = (born::reference(&old, &pos, &types, l, true), born::reference(&new, &pos, &types, l, true));
                let total_old = g0 / eps_w * unit + b_old.energy;
                let total_new = mesh_new + b_new.energy;
                // isolated ions: self energies of the clouds and their pair energy
                let mut iso = iq.iter().map(|q| q * q / (2.0 * PI.sqrt() * 0.5)).sum::<f64>();
                if ions.len() == 2 {
                    let r = (0..3).map(|a| (ip[0][a] - ip[1][a]).powi(2)).sum::<f64>().sqrt();
                    iso += iq[0] * iq[1] * crate::ewald::erf(r) / r;
                }
                let images = g0 * (1.0 / eps_m - 1.0 / eps_w) * (unit - iso);
                // exact for the isolated ions: Born energies and the pair energy with 1 / eps, relative to the clouds in water
                let b: f64 = ions.iter().map(|x| old.energy[x.1 as usize] as f64).sum();
                let exact = g0 / eps_w * unit + (1.0 / eps_m - 1.0 / eps_w) * (b + if ions.len() == 2 { g0 * (iso - iq.iter().map(|q| q * q / (2.0 * PI.sqrt() * 0.5)).sum::<f64>()) } else { 0.0 });
                println!(
                    "eps {eps_m}, {what}: mesh {mesh_new:.4} + Born {:.4} = {total_new:.4} | water mesh {:.4} + Born {:.4} (pairs {:.4}) = {total_old:.4} | exact {exact:.4} | new - old {:.4}, of which images {images:.4}",
                    b_new.energy, g0 / eps_w * unit, b_old.energy, b_old.pair_energy, total_new - total_old
                );
                assert!((total_old - exact).abs() < 1e-3 * exact.abs(), "the model without the mesh permittivity is not exact here: {total_old} vs {exact}");
                assert!((total_new - total_old - images).abs() < 2e-3 * total_old.abs(), "{what} at eps {eps_m}: {total_new} vs {total_old} + {images}");
            }
        }
    }

    #[test]
    fn resplit_shares() {
        let [f1, f2] = resplit(0.5, 0.5);
        assert!((f1 - 0.394).abs() < 2e-3 && (f2 - 0.042).abs() < 2e-3, "{f1} {f2}");
        assert_eq!(resplit(0.0, 0.5), [0.0, 0.0]);
    }
}
