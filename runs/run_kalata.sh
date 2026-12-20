#!/bin/bash
# Thesis 7.4: Kalata B1 on a plasma membrane (1600 lipids, 2e5 water), 4e5 steps each,
# plus the pore run (1450 lipids, 216 KB1, 3e5 steps).
cd /c/Projects/ccs-dpd
BIN=runs/bin/mfd_kb1.exe
for n in 24 144 264 350 48 72 96 120 168 192 216 240 288 312 336; do
  $BIN kalata --kb1 $n --steps 400000 --minimize 300 --frames 400 --water-stride 50 --out runs/kalata_$n > runs/log_kalata_$n.txt 2>&1
  python tools/kalata_analysis.py runs/kalata_$n >> runs/log_kalata_$n.txt 2>&1
done
$BIN kalata --kb1 216 --lipids 1450 --steps 300000 --minimize 300 --frames 300 --water-stride 50 --out runs/kalata_pore > runs/log_kalata_pore.txt 2>&1
python tools/kalata_analysis.py runs/kalata_pore >> runs/log_kalata_pore.txt 2>&1
echo done > runs/kalata_done.txt
