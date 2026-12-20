#!/bin/bash
# Open points, part k (2026-12-09): plasma membrane lipids from a random start, 1 000 000 steps
# (repeat: the first attempt stopped at 681 000 steps with a GPU error, kept as ..._part)
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
C="vesicle --mix Plasma --lipids 1800 --water 300000 --start random --water-stride 50 --bead-volume 68.8 --bonds geom"
$B $C --elec ewald --ions 150 --steps 1000000 --frames 250 --out runs/m3/ves_plasma_random_long > runs/m3/log_ves_plasma_random_long.txt 2>&1
python tools/morph_analysis.py runs/m3/ves_plasma_random_long >> runs/m3/log_ves_plasma_random_long.txt 2>&1
echo ves3 >> runs/m3/parts_done.txt
