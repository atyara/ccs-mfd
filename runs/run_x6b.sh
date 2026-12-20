#!/bin/bash
# Experiment 6, second pass: tension-free area of a DMPS bilayer with its counter-ions only
# (the first vesicles were built with the area of DMPC and lost their shape at once).
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x7.exe
O="--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local"
k=$1
out=runs/x6/dmps_$k
[ -f $out/summary.json ] || $B membrane --mix DMPS --lipids 2000 --water 200000 --barostat tension --ions 0 --cation $k $O \
   --steps 100000 --frames 100 --water-stride 100 --out $out > runs/x6/log_dmps_$k.txt 2>&1
echo dmps_$k >> runs/x6/parts_done.txt
