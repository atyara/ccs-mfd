#!/bin/bash
# The runs of runs/eps/chain.sh that the paper reports, repeated with the merged engine (runs/bin/mfd_m2.exe):
# charge imbalance between two walls with the local permittivity in the long-range sum, the present model
# through the same solver, and the tension-free bilayer with and without the option. Keys m2_*.
cd /c/Projects/ccs-dpd
export MFD=runs/bin/mfd_m2.exe
W=(membrane --lipids 532 --water 20350 --wall-z --ions 150 --frames 100 --water-stride 100 --eps-profile 20)
T=(membrane --lipids 532 --water 20350 --barostat tension --frames 100 --water-stride 100)
w() { k=$1; shift; bash runs/eps/run.sh $k "${W[@]}" "$@"; python tools/x_analysis.py imbalance runs/eps/$k >> runs/eps/log_$k.txt 2>&1; }
w m2_imb_0 --imbalance 0 --eps local --steps 40000              # -2 e
w m2_imb_2 --imbalance 2 --eps local --steps 40000              # +4 e
w m2_imb_4 --imbalance 4 --eps local --steps 40000              # +5 e
w m2_uni_20 --frames 50 --imbalance 20 --eps uniform --steps 12000
w m2_thr_6 --imbalance 5 --seed 1 --eps local --steps 40000     # +6 e
w m2_thr_7 --imbalance 2 --seed 6 --eps local --steps 40000     # -7 e
bash runs/eps/run.sh m2_dmpc_ref "${T[@]}" --steps 100000
bash runs/eps/run.sh m2_dmpc_eps "${T[@]}" --eps local --steps 100000
echo done > runs/eps/m2_done
