#!/bin/bash
# Open points, part b (2026-12-09): vesicle formation from a random start (6.1.4), plasma membrane:
# control without charges (tests whether electrostatic repulsion keeps the micelles apart) and a
# run five times as long.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m4.exe
C="vesicle --mix Plasma --lipids 1800 --water 300000 --start random --water-stride 50 --bead-volume 68.8 --bonds geom"
$B $C --elec off --steps 200000 --frames 200 --out runs/m3/ves_plasma_random_q0 > runs/m3/log_ves_plasma_random_q0.txt 2>&1
python tools/morph_analysis.py runs/m3/ves_plasma_random_q0 >> runs/m3/log_ves_plasma_random_q0.txt 2>&1
$B $C --elec ewald --ions 150 --steps 1000000 --frames 250 --out runs/m3/ves_plasma_random_long > runs/m3/log_ves_plasma_random_long.txt 2>&1
python tools/morph_analysis.py runs/m3/ves_plasma_random_long >> runs/m3/log_ves_plasma_random_long.txt 2>&1
echo ves2 >> runs/m3/parts_done.txt
