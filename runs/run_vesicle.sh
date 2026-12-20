#!/bin/bash
# Water-filled DMPC vesicle + DMPC membrane (thesis 6.1.5): 3.4 us = 40000 steps
cd /c/Projects/ccs-dpd
M=./target/release/mfd.exe
{
echo "== vesicle (seed 1)";   $M fusion --steps 40000 --frames 400 --water-stride 200 --backend gpu --out runs/vesicle    > runs/log_vesicle.txt 2>&1; tail -3 runs/log_vesicle.txt
echo "== vesicle_s2 (seed 2)"; $M fusion --steps 40000 --frames 400 --water-stride 200 --backend gpu --seed 2 --out runs/vesicle_s2 > runs/log_vesicle_s2.txt 2>&1; tail -3 runs/log_vesicle_s2.txt
echo "== vesicle_r05 (bond r0 0.5)"; $M fusion --steps 40000 --frames 400 --water-stride 200 --backend gpu --bond-r0 0.5 --out runs/vesicle_r05 > runs/log_vesicle_r05.txt 2>&1; tail -3 runs/log_vesicle_r05.txt
echo ALLDONE
} > runs/log_vesicle_all.txt 2>&1
