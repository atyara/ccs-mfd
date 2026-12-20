#!/bin/bash
# Probe: Me-air 26.5, halfway between ideal mixing (23.03) and the variant (30); 4 loadings per chain
# plus the C6E6 1000 calibration point. Runs after the a = 36.8 probe.
cd /c/Projects/ccs-dpd
while [ ! -f runs/surf_ma37_done.txt ]; do sleep 15; done
BIN=runs/bin/mfd_surf3.exe
one() {
  out=runs/surfma26_c$1_$2
  [ -f $out/surf.json ] && return
  $BIN surfactant --chain $1 --n $2 --me-air 26.5 --steps 20000 --ptensor-every 10 --frames 20 --water-stride 100 --out $out > runs/log_surfma26_c$1_$2.txt 2>&1
  python tools/surf_analysis.py $out >> runs/log_surfma26_c$1_$2.txt 2>&1
}
one 6 1000
for x in 16 10 12 6; do for n in 400 800 1200 1500; do one $x $n; done; done
echo done > runs/surf_ma26_done.txt
