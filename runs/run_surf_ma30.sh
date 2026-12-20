#!/bin/bash
# Thesis ch. 4 variant: chains and air repel each other (Me-air a = 30 instead of ideal mixing,
# the thesis gives no value). Same runs as run_surf.sh; C6E6 1000 first (calibration point).
cd /c/Projects/ccs-dpd
BIN=runs/bin/mfd_surf3.exe
one() {
  x=$1; n=$2; out=runs/surfma30_c${x}_$n
  if [ -f $out/surf.json ]; then return; fi
  $BIN surfactant --chain $x --n $n --me-air 30 --steps 20000 --ptensor-every 10 --frames 20 --water-stride 100 --out $out > runs/log_surfma30_c${x}_$n.txt 2>&1
  python tools/surf_analysis.py $out >> runs/log_surfma30_c${x}_$n.txt 2>&1
}
one 6 1000
for x in 16 10 12 6; do
  for n in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500; do one $x $n; done
done
echo done > runs/surf_ma30_done.txt
