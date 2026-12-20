#!/bin/bash
# Experiment 4, addition: C12E6 with the ethylene oxide unit EO of AA_C06 (waits for the chain run_x346.sh)
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
until grep -q x6 runs/x6/parts_done.txt 2>/dev/null; do sleep 30; done
B=runs/bin/mfd_x5.exe
M6="--set data/AA_C06_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local"
for r in 2 1; do
  tot=$( [ $r = 2 ] && echo 2400 || echo 2134 )
  out=runs/x4/c12eo6_r$r
  [ -f $out/summary.json ] || $B membrane --mix "DMPC=1,C12EO6=$r" --lipids $tot --water 200000 --barostat tension $M6 \
     --steps 150000 --frames 150 --water-stride 100 --out $out > runs/x4/log_c12eo6_r$r.txt 2>&1
done
# 800 C12EO6 alone in water from a random start: micelles?
out=runs/x4/c12eo6_water
[ -f $out/summary.json ] || $B vesicle --mix C12EO6 --lipids 800 --water 200000 --start random $M6 \
   --steps 200000 --frames 100 --water-stride 100 --out $out > runs/x4/log_c12eo6_water.txt 2>&1
echo x4b >> runs/x4/parts_done.txt
