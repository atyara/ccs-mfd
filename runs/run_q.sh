#!/bin/bash
# Pressure between two DMPC bilayers against the water between them (osmotic stress, mfd osmotic):
# two bilayers of 500 lipids, tension-free, the water outside with marked water at the mole
# fraction x. Evaluation: tools/osmotic_analysis.py (water content and the pressure from the flux).
#   q_<model>_w<waters per lipid at the start>_x<1000 x>[_s<seed>]
#   models: c08 (AA_C08, complete), noborn (AA_C08 without the Born term), v01 (original repulsions)
#   controls on the range of the repulsion (2026-12-16, not the model): inner / outer (one Born shell
#   alone), nopair (Born energy without the pair term), innernopair (inner shell, no pair term)
#   innerall / outerall (the whole Born energy in one shell, no pair term)
#   pnstiff (complete model with a stiff bond between phosphate and choline, data/chains_pn_stiff.txt)
# Usage: bash runs/run_q.sh <model> <waters per lipid> <x> <steps> [<seed>]
# The seed defaults to 1 for a single run. Supply all five values per run in a batch.
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
Q=runs/q
if (( $# == 4 )); then set -- "$@" 1; fi
(( $# > 0 && $# % 5 == 0 )) || { echo "usage: run_q.sh <model> <waters per lipid> <x> <steps> [seed]" >&2; exit 2; }
mkdir -p $Q
while [ $# -ge 5 ]; do
  m=$1; nw=$2; x=$3; steps=$4; s=$5; shift 5
  case $m in
    c08) O="--set data/AA_C08_v68.8.txt --born local" ;;
    noborn) O="--set data/AA_C08_v68.8.txt --born off" ;;
    inner) O="--set data/AA_C08_v68.8.txt --born local --born-shells inner" ;;
    outer) O="--set data/AA_C08_v68.8.txt --born local --born-shells outer" ;;
    nopair) O="--set data/AA_C08_v68.8.txt --born local --born-pairs off" ;;
    innernopair) O="--set data/AA_C08_v68.8.txt --born local --born-shells inner --born-pairs off" ;;
    innerall) O="--set data/AA_C08_v68.8.txt --born local --born-shells inner-all --born-pairs off" ;;
    outerall) O="--set data/AA_C08_v68.8.txt --born local --born-shells outer-all --born-pairs off" ;;
    pnstiff) O="--set data/AA_C08_v68.8.txt --born local --chains data/chains_pn_stiff.txt" ;;
    v01) O="" ;;
    *) echo "unknown model $m"; exit 1 ;;
  esac
  [[ $steps =~ ^[1-9][0-9]*$ && $steps -ge 2 && $s =~ ^[0-9]+$ ]] || { echo "expected at least two steps and an integer seed" >&2; exit 2; }
  gap=$(python -c 'import sys; print(round(float(sys.argv[1]) * 500 / (68.8 / 30.0)))' "$nw")
  k=q_${m}_w${nw}_x$(python -c 'import sys; print(round(1000 * float(sys.argv[1])))' "$x")_s$s
  [ -f $Q/$k/q_done ] && continue
  if [ ! -f $Q/$k/summary.json ]; then
    "$B" osmotic --lipids 500 --area 60 --gap-water "$gap" --water 10000 --marked "$x" --seed "$s" $O --bead-volume 68.8 --bonds geom --elec ewald \
      --barostat tension --backend gpu --steps "$steps" --frames $((steps < 5000 ? 2 : steps / 2500)) --water-stride 1 --ptensor-every 10 --out $Q/$k > $Q/log_$k.txt 2>&1
  fi
  python tools/osmotic_analysis.py $Q/$k >> $Q/log_$k.txt 2>&1
  touch $Q/$k/q_done
done
