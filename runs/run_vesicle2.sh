#!/bin/bash
cd /c/Projects/ccs-dpd
M=./target/release/mfd.exe
{
echo "== vesicle_r05_s2"; $M fusion --steps 40000 --frames 400 --water-stride 200 --backend gpu --bond-r0 0.5 --seed 2 --out runs/vesicle_r05_s2 > runs/log_vesicle_r05_s2.txt 2>&1; tail -2 runs/log_vesicle_r05_s2.txt
python tools/vesicle_analysis.py runs/vesicle_r05_s2 > runs/vesicle_r05_s2/analysis.txt
echo "== vesicle_r04"; $M fusion --steps 40000 --frames 400 --water-stride 200 --backend gpu --bond-r0 0.4 --out runs/vesicle_r04 > runs/log_vesicle_r04.txt 2>&1; tail -2 runs/log_vesicle_r04.txt
python tools/vesicle_analysis.py runs/vesicle_r04 > runs/vesicle_r04/analysis.txt
echo ALLDONE
} > runs/log_vesicle2_all.txt 2>&1
