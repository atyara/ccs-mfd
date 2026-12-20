#!/bin/bash
# Test: Me-air repulsive (thesis gives no value; default is ideal mixing, 23.03)
cd /c/Projects/ccs-dpd
BIN=runs/bin/mfd_surf2.exe
for spec in "16 1500 30" "10 1500 30"; do
  set -- $spec; x=$1; n=$2; ma=$3
  out=runs/surfma${ma}_c${x}_$n
  $BIN surfactant --chain $x --n $n --me-air $ma --steps 20000 --ptensor-every 10 --frames 20 --water-stride 100 --out $out > runs/log_surfma${ma}_c${x}_$n.txt 2>&1
  python tools/surf_analysis.py $out >> runs/log_surfma${ma}_c${x}_$n.txt 2>&1
done
echo done > runs/surf_test_done.txt
