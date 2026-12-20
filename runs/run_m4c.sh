#!/bin/bash
# Method revision, part 3c (2026-12-09): fusion with the revised method at a prescribed membrane
# tension (barostat) and a longer run in the fixed box with the pressure tensor recorded.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m4.exe
F="--frames 400 --water-stride 200 --backend gpu --diameter 240.4 --bead-volume 68.8 --bonds geom --elec ewald"
fus() { n=$1; shift; $B fusion $F "$@" --out runs/m3/fus_$n > runs/m3/log_fus_$n.txt 2>&1; python tools/vesicle_analysis.py runs/m3/fus_$n > runs/m3/fus_$n/analysis.txt 2>&1; }
fus g15 --steps 40000 --barostat tension --baro-gamma 1.5
fus g2 --steps 40000 --barostat tension --baro-gamma 2.0
fus long --steps 120000 --ptensor-every 10
echo fus2 >> runs/m3/parts_done.txt
