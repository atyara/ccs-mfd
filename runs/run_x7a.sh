#!/bin/bash
# Gap 3 (PS head too wide), diagnosis: tension-free DMPS bilayer with Na+ under variants of the electrostatics.
# usage: run_x7a.sh <key> <set> <extra flags...>
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x7.exe
k=$1; set=$2; shift 2
out=runs/x7/$k
[ -f $out/summary.json ] || $B membrane --mix ${MIX:-DMPS} --lipids 2000 --water 200000 --barostat tension --ions 0 --cation ${CAT:-NaW} --set $set --bead-volume 68.8 --bonds geom --elec ewald "$@" \
   --steps ${STEPS:-100000} --frames 100 --water-stride 100 --out $out > runs/x7/log_$k.txt 2>&1
echo $k >> runs/x7/parts_done.txt
