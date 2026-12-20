#!/bin/bash
# Open points, part d (2026-12-09): surface tension of a liquid of single beads against the air
# beads as a function of their repulsion a (calibration curve for the air parameters), small box.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
for a in 27 30 35 40 50 75 100 130 170; do
  $B surfactant --chain 12 --n 0 --edge 15 --water 150000 --n2 32000 --o2 8000 --water-air $a --bead-volume 45 --bonds geom --steps 30000 --ptensor-every 10 --frames 20 --water-stride 100 --out runs/m5/air_a$a > runs/m5/log_air_a$a.txt 2>&1
done
echo m5d >> runs/m5/parts_done.txt
