#!/bin/bash
# Experiment 2 (2026-12-10): DMPC membrane between two reflecting walls, 150 mM salt, N extra
# cations above and N extra anions below (charge imbalance). 2010 lipids fill the fixed box
# without tension (62.9 A^2 per lipid with AA_C04). Control: the same without the Born term.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x2.exe
M="--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald"
for n in 200 0 75 600 25 400; do
  out=runs/x2/imb_$n
  [ -f $out/summary.json ] && continue
  $B membrane --lipids 2010 --water 200000 --wall-z --ions 150 --imbalance $n $M --born local \
     --steps 150000 --frames 150 --water-stride 100 --out $out > runs/x2/log_imb_$n.txt 2>&1
done
for n in 200 0; do
  out=runs/x2/noborn_$n
  [ -f $out/summary.json ] && continue
  $B membrane --lipids 2010 --water 200000 --wall-z --ions 150 --imbalance $n $M --born off \
     --steps 150000 --frames 150 --water-stride 100 --out $out > runs/x2/log_noborn_$n.txt 2>&1
done
echo x2 >> runs/x2/parts_done.txt
