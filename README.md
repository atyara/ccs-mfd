# Molecular Fragment Dynamics revisited

[Read the paper (PDF, 42 MB)](paper/main.pdf) · [Reproduction guide](paper/REPRODUCE.md) · [Data guide in German](thesis2/material.md)

Molecular Fragment Dynamics (MFD) is a form of dissipative particle dynamics
in which each bead represents a molecule or a chemical fragment. This
repository contains the Rust simulation engine with optional CUDA support,
the particle sets, and the measurements and analysis behind the study.

The study revisits 13 experiments from a 2014 dissertation. With the original
parameters, the new engine reproduced three results quantitatively and nine
in trend. It did not reproduce the lipid flip-flop rate. The paper also
tests a revised model and a new particle set calibrated against measured
activity coefficients.

<img src="paper/fig/bild_old_fusion.png" width="600" alt="Six simulation snapshots show a DMPC vesicle fusing with a flat membrane and releasing its water through the opening.">

*The original simulation box held the membrane under about 24 mN/m of
tension. When the researchers relaxed that tension, the vesicle and membrane
did not fuse within the simulated time.*

## Explore the results

After cloning the repository or extracting the full ZIP, open
[`viz_f/index.html`](viz_f/index.html) in a browser. This interactive viewer
is in German. Keep [`viz_f/local/`](viz_f/local/) alongside the HTML file
so the 3D snapshots load.

## Check the saved measurements

Run the following command from the repository root with Python 3. It uses
only the standard library and runs without a GPU.

```sh
python tools/check_evidence.py
```

The script recomputes membrane opening times, checks paired restarts at
water paths, and compares the numerical summaries with the results page.
With NumPy and SciPy installed, you can also verify the local energy
calculations for all 80 saved frames.

```sh
python tools/bridge_energy.py --check-crops thesis2/bridge_energy_crops.npz
```

## Try the engine on CPU

Use Rust with support for the 2024 edition and run these commands from the
repository root.

```sh
cargo run --locked --release --bin mfd -- info
cargo run --locked --release --bin eos -- 3000 200
```

The first command prints the default fragment interactions, units, and bond
lengths. The second runs a 3,000-particle fluid benchmark. Look for a mean
temperature near 1 and pressure near 23.65 in reduced units.

For new simulations, see the [engine options](src/bin/mfd.rs) and the
[CUDA build and run instructions](paper/REPRODUCE.md#run-new-simulations).
Use a separate working tree without archived output folders so new runs
do not overwrite saved measurements.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`paper/`](paper/) | Article, LaTeX sources, figures, and tables |
| [`src/`](src/) | Rust engine, CUDA kernels, and command-line programs |
| [`data/`](data/) | Particle sets, chain parameters, and molecular surface charge profiles |
| [`runs/`](runs/) | Simulation scripts, run records, and measurements |
| [`thesis2/`](thesis2/) | Derived results, trial tables, and selected local coordinates |
| [`tools/`](tools/) | Python scripts for analysis, verification, and figure generation |

Git excludes full simulation trajectories, restart checkpoints, and local
branch coordinates. Reanalysing complete trajectories requires the original
simulation archive.
