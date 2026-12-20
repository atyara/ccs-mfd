#!/bin/bash
# Experiment 6, second pass: vesicle below a membrane, lipid numbers from the tension-free area of
# DMPS with the same counter-ion (runs/x6/dmps_CaW 2.155 r_c^2, dmps_NaW 2.300 r_c^2; the first
# pass used the numbers of DMPC, 1.80 to 1.94 r_c^2). usage: run_x6c.sh CaW 4498 2758 1284
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x7.exe
O="--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local"
k=$1
out=runs/x6/fus2_$k
[ -f $out/summary.json ] || $B fusion --mix DMPS --membrane $2 --outer $3 --inner $4 --diameter 262 --gap 1.0 --ions 0 --cation $k $O \
   --steps 100000 --frames 100 --water-stride 400 --out $out > runs/x6/log_fus2_$k.txt 2>&1
echo fus2_$k >> runs/x6/parts_done.txt
