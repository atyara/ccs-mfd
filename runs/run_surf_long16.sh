#!/bin/bash
# Kinetics test: C16E6 1500 per interface, five times as long as the series (1e5 steps), default model
cd /c/Projects/ccs-dpd
while [ ! -f runs/surf_ma30_done.txt ]; do sleep 20; done
out=runs/surf_c16_1500_long
runs/bin/mfd_surf3.exe surfactant --chain 16 --n 1500 --steps 100000 --ptensor-every 10 --frames 50 --water-stride 100 --out $out > runs/log_surf_c16_1500_long.txt 2>&1
python tools/surf_analysis.py $out >> runs/log_surf_c16_1500_long.txt 2>&1
echo done > runs/surf_long16_done.txt
