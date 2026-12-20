#!/bin/bash
# The salt is placed at random on both sides of the membrane, so the net charge of the water above it
# is not the number given to --imbalance. One step each: which (imbalance, seed) gives which charge.
# usage: runs/eps/scan_q.sh <imbalance>:<seed> [...]     output: runs/eps/scan_q.txt (appended)
set -eo pipefail
cd -- "$(dirname -- "$0")/../.."
export MFD=${MFD:-runs/bin/mfd_eps8.exe}
for pair in "$@"; do
  n=${pair%:*}; s=${pair#*:}
  k=q_${n}_$s
  bash runs/eps/run.sh $k membrane --lipids 532 --water 20350 --wall-z --ions 150 --frames 1 --water-stride 100 --imbalance $n --seed $s --steps 1
  echo "imbalance $n seed $s: $(python tools/x_analysis.py imbalance runs/eps/$k | grep -o 'net charge above the membrane [-+0-9]*')" >> runs/eps/scan_q.txt
  rm -rf runs/eps/$k runs/eps/log_$k.txt
done
