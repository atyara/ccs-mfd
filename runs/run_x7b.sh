#!/bin/bash
# Checks of a new particle set (2026-12-10, the three gaps): one run per call.
# usage: run_x7b.sh <key> <set file> <subcommand and its options ...>
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=${MFD:-runs/bin/mfd_x7.exe}
k=$1; set=$2; shift 2
out=runs/x7/$k
[ -f $out/summary.json ] || $B "$@" --set $set --bead-volume 68.8 --bonds geom --elec ewald --born local --out $out > runs/x7/log_$k.txt 2>&1
echo $k >> runs/x7/parts_done.txt
