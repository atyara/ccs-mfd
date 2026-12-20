#!/bin/bash
# Runs with the local permittivity in the long-range sum (mfd --eps local): DMPC, 532 lipids, 20350 water,
# 310 K, reference model (AA_C08, Ewald sum, Born term). Output in runs/eps/<key>, log beside it; a run whose
# summary.json exists is skipped.
# usage: bash runs/run_eps.sh check|a|b|c|d|m2 [binary]
#   check  mfd epscheck: uniform permittivity against the mesh Ewald sum, engine against the reference on the
#          CPU, periodic box and slab, for several tolerances of the solver (runs/eps/check_*.txt)
#   a, b   charge imbalance between two walls (fixed box, 150 mM salt): potential step, crossings
#   c      tension-free bilayer: present model, local permittivity, the same with the residual 1e-3
#   d      as a, b with a chosen net charge (the salt is placed at random, so the charge of the water above the
#          membrane is not the number given to --imbalance; found with one-step runs), and the present model
#          through the new solver (--eps uniform) for its potential step
#   m2     the runs the paper reports, repeated with the engine as distributed (keys m2_*)
# As run on 2026-12-18 and 19: a, b, c with an earlier state of the solver code (binary mfd_eps7), d with the
# next state (mfd_eps8: a solution already within the tolerance is kept as it is), m2 with the merged engine
# (mfd_m2 = the sources of the distribution). The earlier states are not kept as sources.
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${2:-${MFD:-target/release/mfd}}
REF=(--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local)
W=(membrane --lipids 532 --water 20350 --wall-z --ions 150 --frames 100 --water-stride 100 --eps-profile 20)
T=(membrane --lipids 532 --water 20350 --barostat tension --frames 100 --water-stride 100)
run() { k=$1; shift; [ -f runs/eps/$k/summary.json ] || "$B" "$@" "${REF[@]}" --out runs/eps/$k > runs/eps/log_$k.txt 2>&1; }
wall() { k=$1; shift; run $k "${W[@]}" "$@"; python tools/x_analysis.py imbalance runs/eps/$k >> runs/eps/log_$k.txt 2>&1; }
mkdir -p runs/eps
case $1 in
check)
  O=(--set data/AA_C08_v68.8.txt --bead-volume 68.8)
  "$B" epscheck "${O[@]}" --uniform > runs/eps/check_uniform.txt 2>&1
  "$B" epscheck "${O[@]}" --uniform --slab > runs/eps/check_uniform_slab.txt 2>&1
  for tol in 1e-3 1e-4 1e-5 1e-6; do
    "$B" epscheck "${O[@]}" --eps-tol $tol > runs/eps/check_tol$tol.txt 2>&1
    "$B" epscheck "${O[@]}" --eps-tol $tol --slab > runs/eps/check_slab_tol$tol.txt 2>&1
  done ;;
a) for n in 4 0 8; do wall imb_$n --imbalance $n --eps local --steps 40000; done ;;
b) for n in 2 6 10; do wall imb_$n --imbalance $n --eps local --steps 40000; done ;;
c) run dmpc_ref "${T[@]}" --steps 100000
   run dmpc_eps "${T[@]}" --eps local --steps 100000
   run dmpc_eps_tol3 "${T[@]}" --eps local --eps-tol 1e-3 --steps 30000 ;;
d) wall thr_6 --imbalance 5 --seed 1 --eps local --steps 40000    # +6 e
   wall thr_7 --imbalance 2 --seed 6 --eps local --steps 40000    # -7 e
   wall thr_8 --imbalance 0 --seed 6 --eps local --steps 40000    # -8 e
   wall uni8_20 --frames 50 --imbalance 20 --eps uniform --steps 12000 ;;
m2) wall m2_imb_0 --imbalance 0 --eps local --steps 40000              # -2 e
    wall m2_imb_2 --imbalance 2 --eps local --steps 40000              # +4 e
    wall m2_imb_4 --imbalance 4 --eps local --steps 40000              # +5 e
    wall m2_uni_20 --frames 50 --imbalance 20 --eps uniform --steps 12000
    wall m2_thr_6 --imbalance 5 --seed 1 --eps local --steps 40000     # +6 e
    wall m2_thr_7 --imbalance 2 --seed 6 --eps local --steps 40000     # -7 e
    run m2_dmpc_ref "${T[@]}" --steps 100000
    run m2_dmpc_eps "${T[@]}" --eps local --steps 100000 ;;
*) echo "usage: bash runs/run_eps.sh check|a|b|c|d|m2 [binary]"; exit 1 ;;
esac
