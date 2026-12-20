#!/bin/bash
# Kinetics test: C6E6 1500 per interface, five times as long as the series (1e5 steps), default model
cd /c/Projects/ccs-dpd
while [ ! -f runs/surf_test_done.txt ]; do sleep 20; done
out=runs/surf_c6_1500_long
runs/bin/mfd_surf2.exe surfactant --chain 6 --n 1500 --steps 100000 --ptensor-every 10 --frames 50 --water-stride 100 --out $out > runs/log_surf_c6_1500_long.txt 2>&1
python tools/surf_analysis.py $out >> runs/log_surf_c6_1500_long.txt 2>&1
echo done > runs/surf_long_done.txt
