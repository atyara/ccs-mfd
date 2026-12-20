//! Start-geometry construction ("compartments" of the thesis): water fill, lipid
//! bilayers in an xy-layer, random lipid distributions, bricks and vesicles.
//! Lipids are oriented with their START (head) and END (tail) fragments.

use std::collections::HashMap;

use crate::forcefield::ForceField;
use crate::rng::Rng;
use crate::system::{SystemSpec, Topology};
use crate::topology::MoleculeTemplate;

pub struct Builder {
    pub ff: ForceField,
    pub lbox: [f32; 3],
    pos: Vec<[f32; 3]>,
    ptype: Vec<i32>,
    /// (a, b, r0, k); NaN = force-field default
    bonds: Vec<(u32, u32, f32, f32)>,
    topo: Topology,
    species_idx: HashMap<String, usize>,
    /// Bead spacing used for straight start conformations.
    pub bead_spacing: f32,
    /// Area per molecule and leaflet of a [`Builder::brick`] in r_c^2.
    pub brick_area: f32,
}

/// Molecule tags used by analysis and rendering.
pub mod tag {
    pub const SOLVENT: u32 = 0;
    pub const LOWER: u32 = 1;
    pub const UPPER: u32 = 2;
    pub const FREE: u32 = 3;
    pub const VESICLE_OUTER: u32 = 4;
    pub const VESICLE_INNER: u32 = 5;
    pub const CARGO: u32 = 6;
    pub const MICELLE: u32 = 7;
    pub const PEPTIDE: u32 = 8;
    pub const SURFACTANT: u32 = 9;
    pub const ION: u32 = 10;
    pub const AIR: u32 = 11;
}

impl Builder {
    pub fn new(ff: ForceField, lbox: [f32; 3]) -> Self {
        let topo = Topology { mol_first: vec![0], ..Default::default() };
        Builder {
            ff,
            lbox,
            pos: Vec::new(),
            ptype: Vec::new(),
            bonds: Vec::new(),
            topo,
            species_idx: HashMap::new(),
            bead_spacing: 0.5,
            brick_area: 1.25,
        }
    }

    /// Cubic box for `n_beads` at number density `rho`.
    pub fn cubic_box(n_beads: usize, rho: f64) -> [f32; 3] {
        let l = (n_beads as f64 / rho).cbrt() as f32;
        [l, l, l]
    }

    pub fn add_species(&mut self, t: MoleculeTemplate) -> Result<usize, String> {
        for b in &t.beads {
            if self.ff.type_index(b).is_none() {
                return Err(format!("species {}: fragment {b} not in force field", t.name));
            }
        }
        let k = self.topo.species.len();
        self.species_idx.insert(t.name.clone(), k);
        self.topo.species.push(t);
        Ok(k)
    }

    pub fn species_template(&self, sp: usize) -> &MoleculeTemplate {
        &self.topo.species[sp]
    }

    pub fn species(&self, name: &str) -> Option<usize> {
        self.species_idx.get(name).copied()
    }

    pub fn n_particles(&self) -> usize {
        self.pos.len()
    }

    /// Formal charge of the molecules actually placed with this tag (e.g. one leaflet).
    pub fn charge_of_tag(&self, tag: u32) -> f32 {
        self.ptype.iter().zip(&self.topo.mol_of)
            .filter(|&(_, &m)| self.topo.mol_tag[m as usize] == tag)
            .map(|(&t, _)| self.ff.charge[t as usize])
            .sum()
    }

    /// Adds one molecule; returns the id of its first bead.
    pub fn add_molecule(&mut self, sp: usize, positions: &[[f32; 3]], tag: u32) -> u32 {
        let t = &self.topo.species[sp];
        assert_eq!(positions.len(), t.n_beads());
        let first = self.pos.len() as u32;
        let m = self.topo.mol_species.len() as u32;
        for (k, b) in t.beads.iter().enumerate() {
            self.pos.push(positions[k]);
            self.ptype.push(self.ff.type_index(b).unwrap() as i32);
            self.topo.mol_of.push(m);
        }
        for &(a, b) in &t.bonds {
            self.bonds.push((first + a, first + b, f32::NAN, f32::NAN));
        }
        self.topo.mol_species.push(sp as u32);
        self.topo.mol_tag.push(tag);
        self.topo.mol_first.push(self.pos.len() as u32);
        first
    }

    /// Extra springs with their own rest length and force constant (e.g. backbone
    /// potentials of peptides); bead indices relative to `first`.
    pub fn add_bonds_param(&mut self, first: u32, bonds: &[(u32, u32, f32, f32)]) {
        for &(a, b, r0, k) in bonds {
            self.bonds.push((first + a, first + b, r0, k));
        }
    }

    /// Straight conformation: the START->END path along `-normal` starting at `head`,
    /// side branches displaced laterally (perpendicular to `normal`).
    pub fn straight_conformation(&self, sp: usize, head: [f32; 3], normal: [f32; 3]) -> Vec<[f32; 3]> {
        let t = &self.topo.species[sp];
        let nb = t.n_beads();
        if nb == 1 {
            return vec![head];
        }
        let b = self.bead_spacing;
        let root = t.start.unwrap_or(0);
        let depth = t.bfs_depth(root);
        let path = t.start_end_path().unwrap_or_else(|| vec![root]);
        // lateral lanes: path = lane 0, every new side branch gets its own lane
        let mut lane = vec![u32::MAX; nb];
        for &p in &path {
            lane[p as usize] = 0;
        }
        let neigh = t.neighbors();
        let mut next_lane = 1u32;
        let mut queue: std::collections::VecDeque<u32> = path.iter().copied().collect();
        while let Some(v) = queue.pop_front() {
            let mut children = 0;
            for &w in &neigh[v as usize] {
                if lane[w as usize] == u32::MAX {
                    lane[w as usize] = if lane[v as usize] == 0 || children > 0 {
                        next_lane += 1;
                        next_lane - 1
                    } else {
                        lane[v as usize]
                    };
                    children += 1;
                    queue.push_back(w);
                }
            }
        }
        // orthonormal basis (u, w) perpendicular to normal
        let n = normalize(normal);
        let helper = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let u = normalize(cross(n, helper));
        let w = cross(n, u);
        let lateral = 0.55f32;
        (0..nb)
            .map(|k| {
                let d = depth[k].min(64) as f32 * b;
                let (ou, ow) = if lane[k] == 0 {
                    (0.0, 0.0)
                } else {
                    let ang = (lane[k] - 1) as f32 * std::f32::consts::TAU / 6.0;
                    (lateral * ang.cos(), lateral * ang.sin())
                };
                [
                    head[0] - n[0] * d + u[0] * ou + w[0] * ow,
                    head[1] - n[1] * d + u[1] * ou + w[1] * ow,
                    head[2] - n[2] * d + u[2] * ou + w[2] * ow,
                ]
            })
            .collect()
    }

    /// Longest START-based depth (number of bonds from the head to the farthest bead).
    pub fn molecule_depth(&self, sp: usize) -> u32 {
        let t = &self.topo.species[sp];
        t.bfs_depth(t.start.unwrap_or(0)).into_iter().filter(|&d| d != u32::MAX).max().unwrap_or(0)
    }

    /// Lipid bilayer in an xy-layer centred at `z_c`: `n_lipids` split evenly into two
    /// leaflets (heads outwards). `mix` lists (species, fraction) for mixed membranes.
    /// Returns the half thickness of the occupied slab.
    pub fn bilayer(&mut self, mix: &[(usize, f64)], n_lipids: usize, z_c: f32, rng: &mut Rng) -> f32 {
        let [lx, ly, _] = self.lbox;
        let depth = mix.iter().map(|&(s, _)| self.molecule_depth(s)).max().unwrap_or(0) as f32;
        let gap = 0.5f32;
        let half = gap * 0.5 + depth * self.bead_spacing;
        let species_list = self.species_draw(mix, n_lipids, rng);
        let n_up = n_lipids / 2;
        let n_lo = n_lipids - n_up;
        let mut it = species_list.into_iter();
        for (leaflet, nl) in [(tag::UPPER, n_up), (tag::LOWER, n_lo)] {
            let sites = lattice_sites(nl, lx, ly, if leaflet == tag::UPPER { 0.0 } else { 0.5 }, rng);
            for (x, y) in sites {
                let sp = it.next().unwrap();
                let (zh, nz) = if leaflet == tag::UPPER { (z_c + half, 1.0) } else { (z_c - half, -1.0) };
                let conf = self.straight_conformation(sp, [x, y, zh], [0.0, 0.0, nz]);
                self.add_molecule(sp, &conf, leaflet);
            }
        }
        half
    }

    /// Moves everything placed so far along z (no wrapping: the caller keeps it inside the box).
    pub fn shift_all_z(&mut self, dz: f32) {
        for p in &mut self.pos {
            p[2] += dz;
        }
    }

    /// Lipids distributed randomly (random position and orientation) in the box.
    pub fn random_lipids(&mut self, mix: &[(usize, f64)], n: usize, region: impl Fn([f32; 3]) -> bool, rng: &mut Rng) {
        let list = self.species_draw(mix, n, rng);
        for sp in list {
            loop {
                let c = self.random_point(rng);
                if !region(c) {
                    continue;
                }
                let d = rng.unit_vector();
                let conf = self.straight_conformation(sp, c, [d[0] as f32, d[1] as f32, d[2] as f32]);
                self.add_molecule(sp, &conf, tag::FREE);
                break;
            }
        }
    }

    /// Bilayer "brick" (finite bilayer patch) centred in the box, no contact to the walls.
    pub fn brick(&mut self, mix: &[(usize, f64)], n_lipids: usize, center: [f32; 3], rng: &mut Rng) {
        let depth = mix.iter().map(|&(s, _)| self.molecule_depth(s)).max().unwrap_or(0) as f32;
        let half = 0.25 + depth * self.bead_spacing;
        let list = self.species_draw(mix, n_lipids, rng);
        let n_up = n_lipids / 2;
        // lateral extent from the area per lipid (1.25 r_c^2 unless set)
        let side = ((n_up as f32) * self.brick_area).sqrt();
        let mut it = list.into_iter();
        for (leaflet, nl, off) in [(tag::UPPER, n_up, 0.0), (tag::LOWER, n_lipids - n_up, 0.5)] {
            let sites = lattice_sites(nl, side, side, off, rng);
            for (x, y) in sites {
                let sp = it.next().unwrap();
                let (zh, nz) = if leaflet == tag::UPPER { (center[2] + half, 1.0) } else { (center[2] - half, -1.0) };
                let head = [center[0] - side * 0.5 + x, center[1] - side * 0.5 + y, zh];
                let conf = self.straight_conformation(sp, head, [0.0, 0.0, nz]);
                self.add_molecule(sp, &conf, leaflet);
            }
        }
    }

    /// Spherical bilayer vesicle: outer leaflet heads at `r_outer`, inner leaflet heads
    /// at `r_inner` (tails pointing towards the bilayer mid-surface).
    pub fn vesicle(&mut self, mix: &[(usize, f64)], center: [f32; 3], r_outer: f32, n_outer: usize, r_inner: f32, n_inner: usize, rng: &mut Rng) {
        let list = self.species_draw(mix, n_outer + n_inner, rng);
        let mut it = list.into_iter();
        for (r, n, outward, tg) in [(r_outer, n_outer, true, tag::VESICLE_OUTER), (r_inner, n_inner, false, tag::VESICLE_INNER)] {
            for d in fibonacci_sphere(n, rng) {
                let sp = it.next().unwrap();
                let head = [center[0] + r * d[0], center[1] + r * d[1], center[2] + r * d[2]];
                let normal = if outward { d } else { [-d[0], -d[1], -d[2]] };
                let conf = self.straight_conformation(sp, head, normal);
                self.add_molecule(sp, &conf, tg);
            }
        }
    }

    /// Outer radius of a spherical aggregate of `n_beads` beads at density 3.
    pub fn sphere_radius(n_beads: usize) -> f32 {
        (n_beads as f32 / (4.0 * std::f32::consts::PI)).cbrt()
    }

    /// Spherical micelle: `n` lipids with the heads on a sphere and the tails pointing to
    /// the centre (no water inside). The size follows from the bead count at density 3.
    /// Returns the outer radius.
    pub fn micelle(&mut self, mix: &[(usize, f64)], center: [f32; 3], n: usize, tg: u32, rng: &mut Rng) -> f32 {
        let list = self.species_draw(mix, n, rng);
        let beads: usize = list.iter().map(|&s| self.topo.species[s].n_beads()).sum();
        let r_out = Self::sphere_radius(beads);
        let r_head = (r_out - 0.5).max(1.0);
        for (d, sp) in fibonacci_sphere(n, rng).into_iter().zip(list) {
            let head = [center[0] + r_head * d[0], center[1] + r_head * d[1], center[2] + r_head * d[2]];
            let conf = self.straight_conformation(sp, head, d);
            self.add_molecule(sp, &conf, tg);
        }
        r_out
    }

    /// Fill `count` single-bead molecules of species `sp` uniformly into `region`.
    pub fn fill(&mut self, sp: usize, count: usize, tag: u32, region: impl Fn([f32; 3]) -> bool, rng: &mut Rng) {
        assert_eq!(self.topo.species[sp].n_beads(), 1, "fill() is for single-fragment molecules");
        let mut placed = 0;
        let mut tries = 0usize;
        while placed < count {
            let p = self.random_point(rng);
            tries += 1;
            assert!(tries < 1000 * count + 1_000_000, "region too small for fill()");
            if region(p) {
                self.add_molecule(sp, &[p], tag);
                placed += 1;
            }
        }
    }

    fn random_point(&self, rng: &mut Rng) -> [f32; 3] {
        [
            rng.range(0.0, self.lbox[0] as f64) as f32,
            rng.range(0.0, self.lbox[1] as f64) as f32,
            rng.range(0.0, self.lbox[2] as f64) as f32,
        ]
    }

    /// Species sequence with the requested composition (largest-remainder rounding,
    /// [`composition_counts`]), randomly shuffled.
    fn species_draw(&self, mix: &[(usize, f64)], n: usize, rng: &mut Rng) -> Vec<usize> {
        let fr: Vec<f64> = mix.iter().map(|m| m.1).collect();
        let mut list = Vec::with_capacity(n);
        for (&(s, _), c) in mix.iter().zip(composition_counts(&fr, n)) {
            list.extend(std::iter::repeat_n(s, c));
        }
        rng.shuffle(&mut list);
        list
    }

    /// Number of beads per fragment type placed so far.
    pub fn type_counts(&self) -> Vec<usize> {
        let mut c = vec![0usize; self.ff.ntypes()];
        for &t in &self.ptype {
            c[t as usize] += 1;
        }
        c
    }

    pub fn finish(mut self) -> SystemSpec {
        let n = self.pos.len();
        self.topo.set_bonds_param(n, &self.bonds);
        SystemSpec { lbox: self.lbox, pos: self.pos, ptype: self.ptype, topo: self.topo }
    }
}

/// Integer counts for `n` molecules with the given (unnormalised) fractions: floor of the
/// exact share, the remainder distributed by largest fractional part (stable order).
pub fn composition_counts(fractions: &[f64], n: usize) -> Vec<usize> {
    let total: f64 = fractions.iter().sum();
    let exact: Vec<f64> = fractions.iter().map(|f| f / total * n as f64).collect();
    let mut c: Vec<usize> = exact.iter().map(|e| e.floor() as usize).collect();
    let mut order: Vec<usize> = (0..c.len()).collect();
    order.sort_by(|&a, &b| (exact[b] - exact[b].floor()).partial_cmp(&(exact[a] - exact[a].floor())).unwrap());
    let mut assigned: usize = c.iter().sum();
    let mut k = 0;
    while assigned < n {
        c[order[k % order.len()]] += 1;
        assigned += 1;
        k += 1;
    }
    c
}

/// `n` lattice sites on an `lx x ly` rectangle (near-square lattice, surplus sites
/// removed at random, small jitter).
pub fn lattice_sites(n: usize, lx: f32, ly: f32, offset: f32, rng: &mut Rng) -> Vec<(f32, f32)> {
    if n == 0 {
        return Vec::new();
    }
    let nx = ((n as f32 * lx / ly).sqrt().round() as usize).max(1);
    let ny = n.div_ceil(nx);
    let (dx, dy) = (lx / nx as f32, ly / ny as f32);
    let mut sites = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let jx = (rng.uniform() as f32 - 0.5) * 0.1 * dx;
            let jy = (rng.uniform() as f32 - 0.5) * 0.1 * dy;
            sites.push((((i as f32 + 0.5 + offset) * dx + jx).rem_euclid(lx), ((j as f32 + 0.5 + offset) * dy + jy).rem_euclid(ly)));
        }
    }
    rng.shuffle(&mut sites);
    sites.truncate(n);
    sites
}

/// Quasi-uniform directions on the unit sphere (randomly rotated Fibonacci lattice).
pub fn fibonacci_sphere(n: usize, rng: &mut Rng) -> Vec<[f32; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let rot = rng.range(0.0, std::f64::consts::TAU);
    (0..n)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let phi = golden * i as f64 + rot;
            [(r * phi.cos()) as f32, (r * phi.sin()) as f32, z as f32]
        })
        .collect()
}

#[inline]
pub fn normalize(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / n, v[1] / n, v[2] / n]
}

#[inline]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
