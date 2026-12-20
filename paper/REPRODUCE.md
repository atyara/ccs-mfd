# Molecular Fragment Dynamics revisited

The [article](main.pdf) and [interactive results in German](../viz_f/index.html)
use the analysis of 18 December 2026. Extract the complete ZIP before opening
the viewer. The directory `viz_f/local` supplies the 3D snapshots on a local disk.
The distribution also contains the TeX sources, figures, derived data, engine
sources and analysis scripts. It omits the original dissertation, executables
and full simulation trajectories.

## Check the distribution without a GPU

Run commands from the project root unless a directory change is shown. Check
the supplied files before rebuilding, since a new PDF or a changed line ending
may change a checksum.

```
python tools/check_evidence.py
```

This standard-library check verifies `SHA256SUMS` when present. It recomputes
onset times from the recorded membrane series, checks the local opening rule,
repeats the paired tests by source trajectory, checks the weighting of the four
split sites and compares the numerical summaries with the results page. It
does not reconstruct the projection grid or the water graph from coordinates.

The second check uses the supplied coordinates for all 80 local energy frames.

```
python tools/bridge_energy.py --check-crops thesis2/bridge_energy_crops.npz
```

This command uses NumPy and SciPy. The archive stores minimum-image displacements
in cut-off units and species names indexed by noise key and step. Each cube
extends six cut-off radii on either side of the site. The initial cylinder and
all neighbours entering the two reported local terms fit inside it.

## Rebuild the article and results page

A TeX installation with pdfLaTeX, Biber, KOMA-Script, biblatex and the packages
in `paper/preamble.tex` is required. The supplied figures and tables suffice.
For the same typography install New PX and zi4. Use `latexmk main.tex` in
`paper` or run the following sequence.

```
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
biber main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cd ..
```

The German results page can be rebuilt with `python tools/export_f.py`.
Its inputs include the stored experimental summaries in `runs/f0` through
`runs/f7`, the viewer template in `viz_rest` and the supplied snapshots.
Running the exporter without the stored results can produce an incomplete page.
For the composition panel use `python tools/paper_composition.py`. The analysis
environment used Python 3.11.5, NumPy 2.2.1, SciPy 1.17.1 and Matplotlib 3.10.7.
The sources use UTF-8. Exact rendering can vary with fonts and software versions.

## Interpret the records

| File in `thesis2` | Scope |
|---|---|
| `run_audit.json` | Original archive before the repeat series. Final steps and system checks for the original runs. |
| `recheck_osmotic.json` | Comparison of all 28,829 saved frames of 29 osmotic series. |
| `oleate_long.json` | Four earlier trajectories and seeds 4–11 in separate tension-controlled and fixed-box groups. |
| `bridge_sites.json` | Path episode onsets. The 21 eligible onsets at zero target tension supply the restart series. |
| `bridge_trials.csv` | One row per branch, including the 42 earlier controls. Within a site, replica and start time, the field conditions share a noise key. |
| `bridge_results.json` | Path counts, paired comparisons, group means and site-level summaries. |
| `bridge_energy.json` | Two local energy contributions in units of thermal energy, individual values and equal-site means. |
| `oleate_composition.csv` | One row per 150,000-step window. Empty onset fields mean the duration criterion was not met. |
| `oleate_composition.json` | The same 32 windows, unshifted grid histories, endpoint checks, path episodes and exact binomial intervals. |
| `oleate_composition_crops.npz` | Cross-sections for the two illustrated counterexamples. Lateral and vertical displacements in nm and bead species for eight saved sections. |

The primary criterion is more than 1 percent empty cells in ten successive
samples, 1,000 steps apart. The reported onset is the first of those samples,
with all ten required inside the window. An unconfirmed event is right-censored.
The 24 new trajectories at ratios 3, 5 and 6 are separate from the eight windows
reused at ratio 4. Older sheets at lower ratios have different system sizes.
The controls and restarts are not independent additions to these denominators.

## Reanalyse the complete local simulation archive

Use the full working tree for this section. The large `traj.bin` files are
excluded from version control. The original, repeat and fixed-box runs and the
branch histories with `local.npz` must remain in their recorded locations.
No executable build is needed for these steps.

```
python tools/check_archived_runs.py
python tools/recheck_osmotic.py
python tools/osmotic_residence.py
python tools/repeat_membranes.py --analyse
python tools/repeat_membranes.py --oleate --analyse
python tools/oleate_analysis.py
python tools/bridge_analysis.py
python tools/bridge_energy.py
python tools/composition_analysis.py
python tools/export_f.py
python tools/paper_oleate.py
python tools/paper_bridges.py
python tools/paper_composition.py
```

For the pressure tables and curves set `MFD_Q_ANALYSIS` to `runs/recheck/q`.
Appendix A lists the scripts for the rest of the study. For the archived
branches preserve the site file byte-for-byte, including line endings, since
its SHA-256 digest is part of every manifest. The compact energy input is
generated by `export_crops` in `tools/bridge_energy.py`.

## Run new simulations

Use a fresh working tree without the archived output folders. The distribution
contains compact records in the same relative directories as the simulation
output. Reusing these directories would mix old measurements with new ones.
Retain the complete distribution for comparison.

The engine uses Rust 2024. The recorded GPU was an NVIDIA RTX A4000 with
CUDA 12.1. The particle set for the oleate series is `data/AA_C08_v68.8.txt`.
The following commands target the oleate comparison. The first two Bash
batches also prepare the fatty-acid sheets checked by the repeat script.

```
cargo build --locked --release --features cudarc --bin mfd
bash runs/run_f.sh b
bash runs/run_f.sh e
python tools/x_analysis.py sheet runs/f4/oln_r4
python tools/repeat_membranes.py --group sheets
python tools/x_analysis.py sheet runs/recheck/oln_r4
python tools/repeat_membranes.py --oleate
python tools/run_oleate.py
python tools/run_oleate.py --fixed
python tools/oleate_analysis.py
python tools/run_composition.py
python tools/composition_analysis.py
```

The parent runs used one binary throughout. The later branch build includes
the local pulse. Use the separate branch target to avoid replacing the parent
binary. The command manifests and their hashes accompany the corresponding
runs. `MFD` overrides the parent executable and `MFD_BRANCH` the branch
executable. No binary with a matching digest is supplied.

```
cargo build --locked --release --features cudarc --bin mfd --target-dir target/branch
python tools/bridge_sites.py
python tools/run_bridges.py
python tools/run_bridges.py --before
```

These last commands implement the published design with 21 eligible episodes.
Review the generated site list before running the branches. Parallel floating
point summation makes individual outcomes sensitive to tiny perturbations,
even with a fixed seed. A new series may produce a different number of episodes
or no split at the illustrated site. The publication scripts deliberately
check the archived design and use a particular split site for the cross-sections.
New data may therefore require a new selection and labelled figures.
There is no guarantee of bitwise reproduction from new GPU trajectories.

## Options of the section "Three open points built into the engine"

The calcium pairs, the local permittivity in the long-range sum and the chain
variants are options of the engine. Without them the engine gives the model of
the other sections. The commands below start the runs of that section and
rebuild its tables and figures. `MFD` names the engine binary.

```
cargo test --release --features cudarc
bash runs/ca_base.sh
bash runs/ca_check.sh
python tools/ion_assoc.py runs/ca/base_* runs/ca/fit_*
bash runs/ca_mem.sh
bash runs/ca_adh2.sh
bash runs/ca_adh2_seeds.sh new
bash runs/ca_adh2_seeds.sh old
bash runs/ca_adh2_seeds.sh na
bash runs/ca_adh2_eps.sh
bash runs/ca_adh2_eps2.sh a
bash runs/ca_adh2_eps2.sh b
bash runs/ca_fus.sh
bash runs/run_eps.sh check
bash runs/run_eps.sh m2
python tools/ris_chain.py --write data/chains_bend_k_310.txt
bash runs/run_chain_lip.sh lip PW "1 2" DMPC3 DPPC3 DMPE3
bash runs/run_chain_scan.sh PW DPPC3
MFD_LANG=en python tools/paper_built.py
python tools/p_snaps.py built
MFD_LANG=en python tools/paper_plates_c08.py b_chains b_bilayers

# revision of 2026-12-19: pictures of the proteins, peptides and insulin, and the overview figures
python tools/p_snaps.py c08/cam c08/hb v01/cam v01/hb
MFD_LANG=en python tools/paper_plates_old.py old_proteins old_zinc old_insulin
MFD_LANG=en python tools/paper_plates_c08.py p_proteins
MFD_LANG=en python tools/paper_overview.py            # fragments, set_compare, partition
```

The scripts of this section were written while the options were built. Several
name intermediate binaries and the working directory of the authoring machine;
set `MFD` and adjust the `cd` line. Runs with earlier states of the solver are
marked in the capacitance table. Their sources are not kept. The record
`thesis2/built.json` holds every number of the section with the folder of its
run. The trajectories are not part of the distribution.
