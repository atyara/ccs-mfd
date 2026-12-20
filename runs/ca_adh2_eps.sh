#!/bin/bash
# The calcium run of runs/ca_adh2.sh with the local permittivity in the long-range sum (--eps local), 300000 steps.
cd /c/Projects/ccs-dpd
until [ -f runs/ca/adh2_done ]; do sleep 30; done
B=runs/bin/mfd_m2.exe
gap=$(python -c 'print(round(12 * 500 / (68.8 / 30.0)))')
k=eps_adh2_dmpsz_Ca_new
[ -f runs/ca/$k/summary.json ] || $B osmotic --mix DMPSZ --lipids 500 --area 62 --gap-water $gap --water 14000 --marked 0 --ions 0 --cation CaW \
  --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --eps local --barostat tension --backend gpu \
  --steps 300000 --frames 60 --water-stride 1 --pair @data/ion_pairs_ca.txt --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
python tools/ca_gap.py runs/ca/$k >> runs/ca/log_$k.txt 2>&1
echo done > runs/ca/adh2_eps_done
