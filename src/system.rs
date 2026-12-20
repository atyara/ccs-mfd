//! Static description of a simulation system (topology) and its initial state.

use crate::topology::MoleculeTemplate;

/// Molecular topology, indexed by particle id. Particle ids of one molecule are
/// contiguous: molecule `m` owns ids `mol_first[m] .. mol_first[m+1]`.
#[derive(Clone, Debug, Default)]
pub struct Topology {
    pub species: Vec<MoleculeTemplate>,
    pub mol_species: Vec<u32>,
    /// Length = number of molecules + 1.
    pub mol_first: Vec<u32>,
    /// Free-form tag per molecule (e.g. 0 = lower leaflet, 1 = upper leaflet,
    /// 2 = vesicle, ...), set by the builder and used by analysis/visualisation.
    pub mol_tag: Vec<u32>,
    pub mol_of: Vec<u32>,
    /// CSR adjacency of the bond graph: partners of id `p` are
    /// `bond_partner[bond_start[p] .. bond_start[p+1]]`.
    pub bond_start: Vec<u32>,
    pub bond_partner: Vec<u32>,
    /// Per CSR entry: rest length and force constant of the bond; NaN = default
    /// (type-pair table of the force field, global spring constant).
    pub bond_r0: Vec<f32>,
    pub bond_k: Vec<f32>,
    /// Per CSR entry: 1 = the conservative bead repulsion of this pair is taken out (the bonded
    /// terms describe the pair, `mfd --exclude`); empty = no pair is excluded.
    pub bond_excl: Vec<f32>,
    /// Bending terms of bonded triples (`bend` lines of `mfd --chains`): outer bead, centre
    /// bead, outer bead, table index.
    pub angles: Vec<[u32; 4]>,
    /// Tables of the bending potentials ([`crate::chain::bend_table`]), one after the other.
    pub angle_tab: Vec<f32>,
}

impl Topology {
    pub fn n_molecules(&self) -> usize {
        self.mol_species.len()
    }

    pub fn n_bonds(&self) -> usize {
        self.bond_partner.len() / 2
    }

    pub fn mol_ids(&self, m: usize) -> std::ops::Range<usize> {
        self.mol_first[m] as usize..self.mol_first[m + 1] as usize
    }

    /// Build the CSR bond table from an edge list (default bond parameters).
    pub fn set_bonds(&mut self, n_particles: usize, bonds: &[(u32, u32)]) {
        let b: Vec<(u32, u32, f32, f32)> = bonds.iter().map(|&(a, b)| (a, b, f32::NAN, f32::NAN)).collect();
        self.set_bonds_param(n_particles, &b);
    }

    /// Build the CSR bond table from (a, b, r0, k); NaN r0/k = force-field default.
    pub fn set_bonds_param(&mut self, n_particles: usize, bonds: &[(u32, u32, f32, f32)]) {
        let b: Vec<(u32, u32, f32, f32, bool)> = bonds.iter().map(|&(a, b, r0, k)| (a, b, r0, k, false)).collect();
        self.set_bonds_excl(n_particles, &b);
    }

    /// As [`Topology::set_bonds_param`] with a flag per pair: true = the conservative bead
    /// repulsion of the pair is taken out. A pair that is only excluded has k = 0.
    pub fn set_bonds_excl(&mut self, n_particles: usize, bonds: &[(u32, u32, f32, f32, bool)]) {
        let mut deg = vec![0u32; n_particles + 1];
        for &(a, b, _, _, _) in bonds {
            deg[a as usize] += 1;
            deg[b as usize] += 1;
        }
        let mut start = vec![0u32; n_particles + 1];
        for i in 0..n_particles {
            start[i + 1] = start[i] + deg[i];
        }
        let mut fill = start.clone();
        let m = start[n_particles] as usize;
        let mut partner = vec![0u32; m];
        let mut r0 = vec![f32::NAN; m];
        let mut k = vec![f32::NAN; m];
        let mut ex = vec![0f32; m];
        for &(a, b, br, bk, bx) in bonds {
            for (x, y) in [(a, b), (b, a)] {
                let e = fill[x as usize] as usize;
                partner[e] = y;
                r0[e] = br;
                k[e] = bk;
                ex[e] = bx as u8 as f32;
                fill[x as usize] += 1;
            }
        }
        self.bond_start = start;
        self.bond_partner = partner;
        self.bond_r0 = r0;
        self.bond_k = k;
        self.bond_excl = if ex.iter().any(|&x| x != 0.0) { ex } else { Vec::new() };
    }

    /// Whether the topology has terms of [`crate::chain`] (excluded pairs, bending terms).
    pub fn has_chain_terms(&self) -> bool {
        !self.bond_excl.is_empty() || !self.angles.is_empty()
    }

    /// Per CSR entry (r0, k) with the defaults resolved: r0 from the type-pair table,
    /// k from the global spring constant.
    pub fn resolved_bond_params(&self, ptype: &[i32], r0_table: &[[f32; crate::forcefield::MAX_TYPES]; crate::forcefield::MAX_TYPES], k: f32) -> (Vec<f32>, Vec<f32>) {
        let m = self.bond_partner.len();
        let mut r0 = vec![0f32; m];
        let mut kk = vec![0f32; m];
        for p in 0..self.bond_start.len().saturating_sub(1) {
            for e in self.bond_start[p] as usize..self.bond_start[p + 1] as usize {
                let q = self.bond_partner[e] as usize;
                let br = self.bond_r0.get(e).copied().unwrap_or(f32::NAN);
                let bk = self.bond_k.get(e).copied().unwrap_or(f32::NAN);
                r0[e] = if br.is_nan() { r0_table[ptype[p] as usize][ptype[q] as usize] } else { br };
                kk[e] = if bk.is_nan() { k } else { bk };
            }
        }
        (r0, kk)
    }
}

/// Initial state in id order, as produced by the builder.
#[derive(Clone, Debug)]
pub struct SystemSpec {
    pub lbox: [f32; 3],
    pub pos: Vec<[f32; 3]>,
    pub ptype: Vec<i32>,
    pub topo: Topology,
}

impl SystemSpec {
    pub fn n(&self) -> usize {
        self.pos.len()
    }
}
