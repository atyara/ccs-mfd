#!/bin/bash
# Speed of the present model and of the local permittivity, alternating (the card is shared with
# other jobs, so only runs made one after the other compare). 532 lipids, 1000 steps each.
# usage: runs/eps/bench.sh [binary]     output: runs/eps/bench.txt
set -eo pipefail
cd -- "$(dirname -- "$0")/../.."
export MFD=${1:-runs/bin/mfd_eps5.exe}
S=(membrane --lipids 532 --water 20350 --barostat tension --steps 1000 --frames 2 --water-stride 100)
: > runs/eps/bench.txt
for i in 1 2 3; do
  for m in ref tol1e-4 tol1e-3; do
    k=bench_${m}_$i
    case $m in
      ref) bash runs/eps/run.sh $k "${S[@]}" ;;
      *) bash runs/eps/run.sh $k "${S[@]}" --eps local --eps-tol ${m#tol} ;;
    esac
    echo "$k $(grep '^done' runs/eps/log_$k.txt | cut -d';' -f1) | $(grep '^local permittivity:' runs/eps/log_$k.txt)" >> runs/eps/bench.txt
    rm -rf runs/eps/$k runs/eps/log_$k.txt
  done
done
