#!/bin/bash
# The checks of the engine as it was (ewaldcheck, borncheck) with the binary before the change
# (twice: single precision sums on the card do not repeat to the last digit) and with the new one.
# usage: runs/eps/regress.sh <old binary> <new binary>     output: runs/eps/reg_*.txt
set -eo pipefail
cd -- "$(dirname -- "$0")/../.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
O=(--set data/AA_C08_v68.8.txt --bead-volume 68.8)
for c in "ewaldcheck" "ewaldcheck --slab" "borncheck"; do
  n=$(echo "$c" | tr -d ' -')
  "$1" $c "${O[@]}" > runs/eps/reg_${n}_ref.txt 2>&1
  "$1" $c "${O[@]}" > runs/eps/reg_${n}_ref2.txt 2>&1
  "$2" $c "${O[@]}" > runs/eps/reg_${n}_new.txt 2>&1
  echo "$c: $(wc -l < runs/eps/reg_${n}_ref.txt) lines; old/old differ in $(diff runs/eps/reg_${n}_ref.txt runs/eps/reg_${n}_ref2.txt | grep -c '^<' || true) lines, old/new in $(diff runs/eps/reg_${n}_ref.txt runs/eps/reg_${n}_new.txt | grep -c '^<' || true)"
done
