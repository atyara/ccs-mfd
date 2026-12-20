#!/bin/bash
# Edge (line) tension of a DMPC bilayer: so few lipids in the fixed box that the bilayer keeps a
# hole or becomes a ribbon; the lateral tension of the box then is the pull of the edge.
#   edge_c08_<n>_s<seed>     AA_C08 with the Born term (the model)
#   edge_noborn_<n>_s<seed>  AA_C08 without the Born term
#   edge_v01_<n>_s<seed>     original repulsions, revised model
# Usage: bash runs/run_p4.sh <lipids> <seed> [<lipids> <seed> ...]; evaluation: tools/edge_tension.py
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
P=runs/p
mkdir -p "$P"
NEW="--bead-volume 68.8 --bonds geom --elec ewald"
run() { # name options...
  k=$1; shift
  [ -f $P/$k/p_done ] && return
  "$B" membrane --water 200000 --steps 100000 --frames 100 --ptensor-every 10 $NEW "$@" --out $P/$k > $P/log_$k.txt 2>&1
  touch $P/$k/p_done
}
(( $# > 0 && $# % 2 == 0 )) || { echo "usage: run_p4.sh <lipids> <seed> ..." >&2; exit 2; }
while [ $# -ge 2 ]; do
  n=$1; s=$2; shift 2
  [[ $n =~ ^[0-9]+$ && $s =~ ^[0-9]+$ ]] || { echo "expected integer lipids and seed" >&2; exit 2; }
  run edge_c08_${n}_s$s --lipids $n --seed $s --set data/AA_C08_v68.8.txt --born local
  run edge_noborn_${n}_s$s --lipids $n --seed $s --set data/AA_C08_v68.8.txt --born off
  run edge_v01_${n}_s$s --lipids $n --seed $s
  echo "$n $s done" >> $P/p4_done.txt
done
