#!/bin/bash
# Open points, part g (2026-12-09): CxE6 at the water-air interface with the air parameters
# calibrated on measured surface tensions (calibration runs/m5/air_a*, 1 kT/r_c^2 = 15.63 mN/m):
#   water 72.0 mN/m -> a(H2O, air) = 140.3;  alkane 24 mN/m -> a(Me, air) = 43.9;
#   1,2-dimethoxyethane 24.6 -> a(DME, air) = 44.3;  methanol 22.3 -> a(MeOH, air) = 42.7
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
AIR="--water-air 140.3 --me-air 43.9 --dme-air 44.3 --meoh-air 42.7"
run() { x=$1; n=$2; st=$3; out=runs/m5/surf_c${x}_$n
  $B surfactant --chain $x --n $n $AIR --bead-volume 45 --bonds geom --steps $st --ptensor-every 10 --frames 20 --water-stride 100 --out $out > runs/m5/log_surf_c${x}_$n.txt 2>&1
  python tools/surf_analysis.py $out >> runs/m5/log_surf_c${x}_$n.txt 2>&1; }
run 12 0 20000
for n in 400 1000 1500; do run 12 $n 20000; done
for n in 2000 2500 3000; do run 12 $n 40000; done
for x in 6 16; do for n in 400 1000 1500; do run $x $n 20000; done; done
echo m5g >> runs/m5/parts_done.txt
