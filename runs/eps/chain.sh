#!/bin/bash
# Runs with the local permittivity in the long-range sum (DMPC, 532 lipids, 20350 water, 310 K).
# usage: runs/eps/chain.sh a|b|c [binary]
#   a, b  charge imbalance between two walls (fixed box, 150 mM salt): potential step, crossings, pores
#   c     tension-free bilayer: present model, local permittivity, the same with the residual 1e-3
#   d     as a, b with a chosen net charge (runs/eps/scan_q.sh: the salt is placed at random, the charge
#         of the water above the membrane is not the number given to --imbalance), and the model
#         without the option through the new solver (--eps uniform) for its potential step
# Finished runs (summary.json) are skipped.
# As run on 2026-12-18: a, b, c with runs/bin/mfd_eps7.exe, d with mfd_eps8.exe. The run uni_20 of b
# is deleted: mfd_eps7 could spoil a solution of the uniform case that was already at the rounding
# error (fixed in mfd_eps8: a solution within the tolerance stays as it is); uni8_20 of d replaces it.
set -eo pipefail
cd -- "$(dirname -- "$0")/../.."
export MFD=${2:-runs/bin/mfd_eps7.exe}
W=(membrane --lipids 532 --water 20350 --wall-z --ions 150 --frames 100 --water-stride 100 --eps-profile 20)
T=(membrane --lipids 532 --water 20350 --barostat tension --frames 100 --water-stride 100)
imb() { bash runs/eps/run.sh imb_$1 "${W[@]}" --imbalance $1 --eps local --steps 40000; }
case $1 in
a) for n in 4 0 8; do imb $n; done ;;
b) for n in 2 6 10; do imb $n; done
   bash runs/eps/run.sh uni_20 "${W[@]}" --imbalance 20 --eps uniform --steps 20000 ;;
c) bash runs/eps/run.sh dmpc_ref "${T[@]}" --steps 100000
   bash runs/eps/run.sh dmpc_eps "${T[@]}" --eps local --steps 100000
   bash runs/eps/run.sh dmpc_eps_tol3 "${T[@]}" --eps local --eps-tol 1e-3 --steps 30000 ;;
d) bash runs/eps/run.sh thr_6 "${W[@]}" --imbalance 5 --seed 1 --eps local --steps 40000    # +6 e
   bash runs/eps/run.sh thr_7 "${W[@]}" --imbalance 2 --seed 6 --eps local --steps 40000    # -7 e
   bash runs/eps/run.sh thr_8 "${W[@]}" --imbalance 0 --seed 6 --eps local --steps 40000    # -8 e
   bash runs/eps/run.sh uni8_20 "${W[@]}" --frames 50 --imbalance 20 --eps uniform --steps 12000 ;;
esac
echo "chain $1 done" >> runs/eps/chains_done.txt
