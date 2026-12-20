//! # ccs-dpd
//!
//! A high-performance re-implementation of the Molecular Fragment Dynamics (MFD)
//! engine – a dissipative particle dynamics (DPD) variant in which every bead is a
//! concrete molecule or molecular fragment, molecules are built from fSMILES and
//! bonded by harmonic springs, and charged fragments interact through a damped
//! electrostatic force – as described in A. Truszkowski, "Simulation von Peptiden,
//! Proteinen und Biomembranen mit Molekularer Fragmentdynamik (MFD)", Dissertation,
//! Universität Duisburg-Essen, 2014.

pub mod analysis;
pub mod barostat;
pub mod born;
pub mod builder;
pub mod chain;
pub mod dielectric;
pub mod engine;
pub mod ewald;
pub mod forcefield;
#[cfg(feature = "cudarc")]
pub mod gpu;
pub mod io;
pub mod kernels;
pub mod mfd_params;
pub mod particle_set;
pub mod peptide;
pub mod rng;
pub mod system;
pub mod topology;
