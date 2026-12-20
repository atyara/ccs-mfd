#!/bin/bash
# Thesis ch. 4: CxE6 at the water-air interface, 100..1500 molecules per interface (double slab),
# 2e4 steps each, pressure tensor every 10 steps.
cd /c/Projects/ccs-dpd
BIN=runs/bin/mfd_surf.exe
for x in 16 6 10 12; do
  for n in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500; do
    out=runs/surf_c${x}_$n
    if [ -f $out/surf.json ]; then continue; fi
    $BIN surfactant --chain $x --n $n --steps 20000 --ptensor-every 10 --frames 20 --water-stride 100 --out $out > runs/log_surf_c${x}_$n.txt 2>&1
    python tools/surf_analysis.py $out >> runs/log_surf_c${x}_$n.txt 2>&1
  done
done
echo done > runs/surf_done.txt
