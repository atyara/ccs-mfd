#!/bin/sh
M=./runs/bin/mfd_scan.exe
$M fusion --steps 40000 --frames 200 --water-stride 200 --backend gpu --barostat tension --baro-gamma 1.5 --out runs/vesicle_g15 > runs/log_vesicle_g15.txt 2>&1
$M fusion --steps 40000 --frames 200 --water-stride 200 --backend gpu --barostat tension --baro-gamma 2.0 --seed 2 --out runs/vesicle_g2_s2 > runs/log_vesicle_g2_s2.txt 2>&1
