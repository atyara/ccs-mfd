#!/bin/bash
# Which part of the Born term keeps the vesicle closed? The stretch runs of run_p.sh (AA_C08, 55 %
# strain) with one part of the term at a time. Diagnostic runs, not the model.
#   fus_nopair_s<seed>  Born energy of both shells, no pair term (--born-pairs off)
#   fus_inner_s<seed>   Born energy of shell 1 only, pair term on (--born-shells inner)
#   fus_outer_s<seed>   Born energy of shell 2 only, pair term on (--born-shells outer)
#   fus_nopair_inner_s<seed>, fus_nopair_outer_s<seed>   one shell, no pair term
# Usage: bash runs/run_p3.sh <seed>      (one chain per seed)
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
P=runs/p
mkdir -p "$P"
s=${1:-1}
[[ $# -le 1 && $s =~ ^[0-9]+$ ]] || { echo "usage: run_p3.sh [seed]" >&2; exit 2; }
F="--frames 400 --water-stride 200 --backend gpu --diameter 240.4 --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local"
fus() {
  n=$1; shift
  [ -f $P/fus_$n/p_done ] && return
  [ -f $P/fus_$n/summary.json ] || "$B" fusion $F "$@" --steps 40000 --membrane 3535 --outer 1947 --inner 1593 --ptensor-every 10 --seed $s --out $P/fus_$n > $P/log_fus_$n.txt 2>&1
  python tools/vesicle_analysis.py $P/fus_$n > $P/fus_$n/analysis.txt 2>&1
  touch $P/fus_$n/p_done
}
fus nopair_s$s --born-pairs off
fus inner_s$s --born-shells inner
fus outer_s$s --born-shells outer
# the two shells without the pair term (with it, half the Born energy does not balance the attraction of the pairs)
fus nopair_inner_s$s --born-pairs off --born-shells inner
fus nopair_outer_s$s --born-pairs off --born-shells outer
echo "seed $s done" >> $P/p3_done.txt
