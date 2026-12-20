//! Membrane analysis: density profiles, bilayer thicknesses, leaflet assignment
//! (transmembrane exchange / flip-flop), aggregate (cluster) statistics.

use crate::system::Topology;

/// Minimum image of a 1-D distance.
#[inline]
pub fn min_img(d: f32, l: f32) -> f32 {
    d - l * (d / l).round()
}

/// Circular mean of coordinates in a periodic interval [0, l).
pub fn circular_mean(vals: impl Iterator<Item = f32>, l: f32) -> f32 {
    let (mut s, mut c) = (0f64, 0f64);
    for v in vals {
        let a = v as f64 / l as f64 * std::f64::consts::TAU;
        s += a.sin();
        c += a.cos();
    }
    let a = s.atan2(c);
    ((a / std::f64::consts::TAU).rem_euclid(1.0) * l as f64) as f32
}

/// Description of the lipids of a system for analysis.
pub struct LipidSet {
    pub mols: Vec<usize>,
    /// Head (START) bead id per lipid.
    pub head: Vec<u32>,
    /// Is a fragment type hydrophobic (tail)?
    pub hydrophobic: Vec<bool>,
}

impl LipidSet {
    /// All molecules with more than one bead are lipids (except peptides).
    pub fn from_topology(topo: &Topology, hydrophobic: Vec<bool>) -> Self {
        let mut mols = Vec::new();
        let mut head = Vec::new();
        for m in 0..topo.n_molecules() {
            let sp = &topo.species[topo.mol_species[m] as usize];
            if sp.n_beads() > 1 && !matches!(topo.mol_tag[m], crate::builder::tag::PEPTIDE | crate::builder::tag::ION) {
                mols.push(m);
                head.push(topo.mol_first[m] + sp.start.unwrap_or(0));
            }
        }
        LipidSet { mols, head, hydrophobic }
    }

    pub fn len(&self) -> usize {
        self.mols.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mols.is_empty()
    }
}

/// Local bilayer mid-surface z(x, y) on a coarse grid (handles undulations).
pub struct MidSurface {
    pub z_center: f32,
    pub g: usize,
    pub dz: Vec<f32>,
    pub lx: f32,
    pub ly: f32,
}

impl MidSurface {
    pub fn compute(pos: &[[f32; 3]], types: &[i32], hydrophobic: &[bool], lbox: [f32; 3], patch: f32) -> Self {
        let [lx, ly, lz] = lbox;
        let tails: Vec<usize> = (0..pos.len()).filter(|&i| hydrophobic[types[i] as usize]).collect();
        let zc = circular_mean(tails.iter().map(|&i| pos[i][2]), lz);
        let g = ((lx / patch).floor() as usize).max(1);
        let mut sum = vec![0f64; g * g];
        let mut cnt = vec![0u32; g * g];
        for &i in &tails {
            let p = pos[i];
            let gx = ((p[0] / lx * g as f32) as usize).min(g - 1);
            let gy = ((p[1] / ly * g as f32) as usize).min(g - 1);
            sum[gy * g + gx] += min_img(p[2] - zc, lz) as f64;
            cnt[gy * g + gx] += 1;
        }
        let dz = (0..g * g).map(|k| if cnt[k] > 0 { (sum[k] / cnt[k] as f64) as f32 } else { 0.0 }).collect();
        MidSurface { z_center: zc, g, dz, lx, ly }
    }

    /// Signed distance of a point from the mid-surface (minimum image in z).
    pub fn height(&self, p: [f32; 3], lz: f32) -> f32 {
        let gx = ((p[0] / self.lx * self.g as f32) as usize).min(self.g - 1);
        let gy = ((p[1] / self.ly * self.g as f32) as usize).min(self.g - 1);
        min_img(p[2] - self.z_center - self.dz[gy * self.g + gx], lz)
    }
}

/// Leaflet tracking with hysteresis: a lipid changes leaflet only when its head
/// crosses the mid-surface by more than `margin`.
pub struct LeafletTracker {
    pub initial: Vec<i8>,
    pub state: Vec<i8>,
    pub transitions: u64,
    pub margin: f32,
}

impl LeafletTracker {
    pub fn new(lipids: &LipidSet, pos: &[[f32; 3]], mid: &MidSurface, lz: f32, margin: f32) -> Self {
        let initial: Vec<i8> = lipids.head.iter().map(|&h| if mid.height(pos[h as usize], lz) >= 0.0 { 1 } else { -1 }).collect();
        LeafletTracker { state: initial.clone(), initial, transitions: 0, margin }
    }

    /// Update; returns the number of lipids currently in the leaflet opposite to their
    /// initial one.
    pub fn update(&mut self, lipids: &LipidSet, pos: &[[f32; 3]], mid: &MidSurface, lz: f32) -> usize {
        for (k, &h) in lipids.head.iter().enumerate() {
            let s = mid.height(pos[h as usize], lz);
            if s > self.margin && self.state[k] < 0 {
                self.state[k] = 1;
                self.transitions += 1;
            } else if s < -self.margin && self.state[k] > 0 {
                self.state[k] = -1;
                self.transitions += 1;
            }
        }
        self.state.iter().zip(&self.initial).filter(|(a, b)| a != b).count()
    }
}

/// Accumulated density profiles along z (relative to the bilayer centre), per type.
pub struct Profiles {
    pub nbins: usize,
    pub bin: f32,
    pub ntypes: usize,
    pub hist: Vec<f64>,
    pub frames: u32,
    /// Sum of the box areas of all added frames (the box may change under a barostat).
    pub area_sum: f64,
    /// Per bin: sum of the box areas of the frames in which the bin lay inside the box.
    pub cover: Vec<f64>,
}

impl Profiles {
    /// Bins of width ~`bin` covering +-range/2 around the mid-surface.
    pub fn new(range: f32, bin: f32, ntypes: usize) -> Self {
        let nbins = (range / bin).round() as usize;
        Profiles { nbins, bin: range / nbins as f32, ntypes, hist: vec![0.0; nbins * ntypes], frames: 0, area_sum: 0.0, cover: vec![0.0; nbins] }
    }

    /// Add a frame; z is measured relative to the local mid-surface. Bins outside the
    /// current box (it may shrink under a barostat) are not counted for this frame.
    pub fn add(&mut self, pos: &[[f32; 3]], types: &[i32], mid: &MidSurface, lbox: [f32; 3]) {
        let half = self.nbins as f32 * self.bin * 0.5;
        // A partially covered edge bin must be skipped in both the particle
        // count and its normalisation when the barostat shrinks the box.
        let bin = self.bin;
        let covered = |b: usize| ((b as f32 + 0.5) * bin - half).abs() + 0.5 * bin <= 0.5 * lbox[2];
        for (i, p) in pos.iter().enumerate() {
            let h = mid.height(*p, lbox[2]);
            let x = (h + half) / self.bin;
            if x >= 0.0 && x < self.nbins as f32 && covered(x as usize) {
                self.hist[x as usize * self.ntypes + types[i] as usize] += 1.0;
            }
        }
        let area = (lbox[0] * lbox[1]) as f64;
        for b in 0..self.nbins {
            if covered(b) {
                self.cover[b] += area;
            }
        }
        self.frames += 1;
        self.area_sum += area;
    }

    pub fn z(&self, b: usize) -> f32 {
        (b as f32 + 0.5) * self.bin - self.nbins as f32 * self.bin * 0.5
    }

    /// Number density of a set of types in bin b.
    pub fn density(&self, b: usize, types: &[usize]) -> f64 {
        if self.cover[b] <= 0.0 {
            return f64::NAN;
        }
        let s: f64 = types.iter().map(|&t| self.hist[b * self.ntypes + t]).sum();
        s / (self.cover[b] * self.bin as f64)
    }

    pub fn series(&self, types: &[usize]) -> Vec<f64> {
        (0..self.nbins).map(|b| self.density(b, types)).collect()
    }
}

/// Bilayer thickness measures (DPD units) from averaged profiles.
#[derive(Debug, Clone, Default)]
pub struct Thickness {
    /// FWHM of the hydrophobic (tail) density.
    pub hydrophobic_fwhm: f64,
    /// Distance between the half-maximum points of the head-group density (outer flanks).
    pub total_heads_outer: f64,
    /// Distance between the head (START fragment) density peaks.
    pub head_head_peaks: f64,
    /// Distance between the points where water reaches 50% of its bulk density.
    pub water_half: f64,
}

pub fn thickness(prof: &Profiles, tail_types: &[usize], head_types: &[usize], start_types: &[usize], water: &[usize]) -> Thickness {
    let n = prof.nbins;
    let c = n / 2;
    let tail = smooth(&prof.series(tail_types));
    let head = smooth(&prof.series(head_types));
    let start = smooth(&prof.series(start_types));
    let w = smooth(&prof.series(water));
    let z = |b: f64| (b + 0.5) * prof.bin as f64 - n as f64 * prof.bin as f64 * 0.5;
    // A profile edge is not a half-maximum crossing. A missing flank makes
    // the width undefined, e.g. for micelles dispersed throughout the box.
    let cross = |s: &[f64], from: usize, dir: isize, level: f64| -> f64 {
        let mut k = from as isize;
        while k + dir >= 0 && ((k + dir) as usize) < n {
            let (a, b) = (s[k as usize], s[(k + dir) as usize]);
            if (a - level) * (b - level) <= 0.0 && a != b {
                let t = (a - level) / (a - b);
                return z(k as f64 + t * dir as f64);
            }
            k += dir;
        }
        f64::NAN
    };
    let key = |x: f64| if x.is_nan() { f64::NEG_INFINITY } else { x };
    let argmax = |s: &[f64], lo: usize, hi: usize| (lo..hi).max_by(|&a, &b| key(s[a]).total_cmp(&key(s[b]))).unwrap_or(lo);
    // hydrophobic FWHM around the central maximum
    let tmax_i = argmax(&tail, c - n / 8, c + n / 8);
    let tmax = tail[tmax_i];
    let hyd = cross(&tail, tmax_i, 1, 0.5 * tmax) - cross(&tail, tmax_i, -1, 0.5 * tmax);
    // head groups: peaks on each side, outer half-maximum points
    let hl = argmax(&head, c.saturating_sub(n / 4), c);
    let hr = argmax(&head, c, (c + n / 4).min(n));
    let total = if head[hl] > 0.0 && head[hr] > 0.0 {
        cross(&head, hr, 1, 0.5 * head[hr]) - cross(&head, hl, -1, 0.5 * head[hl])
    } else {
        f64::NAN
    };
    let sl = argmax(&start, c.saturating_sub(n / 4), c);
    let sr = argmax(&start, c, (c + n / 4).min(n));
    // An absent marker (e.g. choline in DMPE) gives an all-zero profile.
    // Its two arbitrary argmax indices would imply a distance of Lz / 4.
    let hh = if start[sl] > 0.0 && start[sr] > 0.0 { z(sr as f64) - z(sl as f64) } else { f64::NAN };
    // water: bulk density from the outer 30 % of the box
    let outer: Vec<f64> = (0..n).filter(|&b| (b as isize - c as isize).unsigned_abs() > (n * 35 / 100) && w[b].is_finite()).map(|b| w[b]).collect();
    let bulk = outer.iter().sum::<f64>() / outer.len().max(1) as f64;
    let water_half = if bulk > 0.0 && w[c] < 0.5 * bulk {
        cross(&w, c, 1, 0.5 * bulk) - cross(&w, c, -1, 0.5 * bulk)
    } else {
        f64::NAN
    };
    Thickness { hydrophobic_fwhm: hyd, total_heads_outer: total, head_head_peaks: hh, water_half }
}

fn smooth(s: &[f64]) -> Vec<f64> {
    let n = s.len();
    (0..n)
        .map(|i| {
            let a = s[(i + n - 1) % n];
            let b = s[i];
            let c = s[(i + 1) % n];
            0.25 * a + 0.5 * b + 0.25 * c
        })
        .collect()
}

/// Lipid aggregates: two lipids belong to the same aggregate if hydrophobic beads of
/// both are closer than `rcut`. Returns aggregate sizes (descending).
pub fn aggregates(lipids: &LipidSet, topo: &Topology, pos: &[[f32; 3]], types: &[i32], lbox: [f32; 3], rcut: f32) -> Vec<usize> {
    let nl = lipids.len();
    let mut parent: Vec<usize> = (0..nl).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    // collect hydrophobic beads with their lipid index
    let mut beads: Vec<(usize, [f32; 3])> = Vec::new();
    for (k, &m) in lipids.mols.iter().enumerate() {
        for id in topo.mol_ids(m) {
            if lipids.hydrophobic[types[id] as usize] {
                beads.push((k, pos[id]));
            }
        }
    }
    let nc = lbox.map(|l| ((l / rcut).floor() as usize).max(1));
    let cell_of = |p: [f32; 3]| {
        let c: Vec<usize> = (0..3).map(|d| ((p[d] / lbox[d] * nc[d] as f32) as usize).min(nc[d] - 1)).collect();
        (c[2] * nc[1] + c[1]) * nc[0] + c[0]
    };
    let ncell = nc[0] * nc[1] * nc[2];
    let mut head = vec![usize::MAX; ncell];
    let mut next = vec![usize::MAX; beads.len()];
    for (b, &(_, p)) in beads.iter().enumerate() {
        let c = cell_of(p);
        next[b] = head[c];
        head[c] = b;
    }
    let rc2 = rcut * rcut;
    for (b, &(kb, p)) in beads.iter().enumerate() {
        let c = [0, 1, 2].map(|d| ((p[d] / lbox[d] * nc[d] as f32) as isize).min(nc[d] as isize - 1));
        for dz in -1..=1isize {
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    let cc = [c[0] + dx, c[1] + dy, c[2] + dz];
                    let w = [0, 1, 2].map(|d| cc[d].rem_euclid(nc[d] as isize) as usize);
                    let mut o = head[(w[2] * nc[1] + w[1]) * nc[0] + w[0]];
                    while o != usize::MAX {
                        if o > b {
                            let (ko, q) = beads[o];
                            if ko != kb {
                                let d2: f32 = (0..3).map(|d| min_img(p[d] - q[d], lbox[d]).powi(2)).sum();
                                if d2 < rc2 {
                                    let (ra, rb) = (find(&mut parent, kb), find(&mut parent, ko));
                                    if ra != rb {
                                        parent[ra] = rb;
                                    }
                                }
                            }
                        }
                        o = next[o];
                    }
                }
            }
        }
    }
    let mut size = std::collections::HashMap::new();
    for k in 0..nl {
        *size.entry(find(&mut parent, k)).or_insert(0usize) += 1;
    }
    let mut v: Vec<usize> = size.into_values().collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v
}

/// Fraction of mid-surface grid patches (size `patch`) that contain no hydrophobic
/// bead – a simple pore / rupture indicator for planar membranes.
pub fn hole_fraction(pos: &[[f32; 3]], types: &[i32], hydrophobic: &[bool], lbox: [f32; 3], patch: f32) -> f64 {
    let g = ((lbox[0] / patch).floor() as usize).max(1);
    let mut occ = vec![false; g * g];
    for (i, p) in pos.iter().enumerate() {
        if hydrophobic[types[i] as usize] {
            let gx = ((p[0] / lbox[0] * g as f32) as usize).min(g - 1);
            let gy = ((p[1] / lbox[1] * g as f32) as usize).min(g - 1);
            occ[gy * g + gx] = true;
        }
    }
    occ.iter().filter(|&&o| !o).count() as f64 / (g * g) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_bins_do_not_add_particles_without_volume() {
        let mut p = Profiles::new(4.0, 1.0, 1);
        let mid = MidSurface { z_center: 0.0, g: 1, dz: vec![0.0], lx: 2.0, ly: 2.0 };
        for lz in [4.0, 3.0] {
            p.add(&[[0.0, 0.0, 1.25], [0.0, 0.0, 0.25]], &[0, 0], &mid, [2.0, 2.0, lz]);
        }
        assert_eq!(p.density(2, &[0]), 0.25);
        assert_eq!(p.density(3, &[0]), 0.25);
    }

    #[test]
    fn missing_marker_does_not_produce_a_head_distance() {
        let mut p = Profiles::new(20.0, 1.0, 1);
        p.cover.fill(1.0);
        p.hist[7] = 4.0;
        p.hist[12] = 4.0;
        assert!(thickness(&p, &[0], &[0], &[], &[0]).head_head_peaks.is_nan());
        assert_eq!(thickness(&p, &[0], &[0], &[0], &[0]).head_head_peaks, 5.0);
    }

    #[test]
    fn missing_flanks_do_not_give_the_box_width() {
        let mut p = Profiles::new(20.0, 1.0, 2);
        p.cover.fill(1.0);
        p.hist.fill(1.0);
        let th = thickness(&p, &[0], &[0], &[0], &[1]);
        assert!(th.hydrophobic_fwhm.is_nan() && th.total_heads_outer.is_nan() && th.water_half.is_nan());
        for b in 7..13 {
            p.hist[2 * b + 1] = 0.0;
        }
        assert_eq!(thickness(&p, &[0], &[0], &[0], &[1]).water_half, 6.0);
        for b in 13..20 {
            p.hist[2 * b + 1] = 0.0;
        }
        assert!(thickness(&p, &[0], &[0], &[0], &[1]).water_half.is_nan());
    }
}
