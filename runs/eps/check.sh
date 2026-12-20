#!/bin/bash
# Acceptance tests 1 and 2 of the long-range sum with the local permittivity on the GPU
# (mfd epscheck): uniform permittivity against the mesh Ewald sum, and the engine against the
# reference on the CPU, periodic box and slab, for several tolerances of the solver.
# usage: runs/eps/check.sh [binary]     output: runs/eps/check_*.txt
set -eo pipefail
cd -- "$(dirname -- "$0")/../.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${1:-runs/bin/mfd_eps2.exe}
O=(--set data/AA_C08_v68.8.txt --bead-volume 68.8)
"$B" epscheck "${O[@]}" --uniform > runs/eps/check_uniform.txt 2>&1
"$B" epscheck "${O[@]}" --uniform --slab > runs/eps/check_uniform_slab.txt 2>&1
for tol in 1e-3 1e-4 1e-5 1e-6; do
  "$B" epscheck "${O[@]}" --eps-tol $tol > runs/eps/check_tol$tol.txt 2>&1
  "$B" epscheck "${O[@]}" --eps-tol $tol --slab > runs/eps/check_slab_tol$tol.txt 2>&1
done
grep -H -v "^particle set\|^ZnAc" runs/eps/check_*.txt
