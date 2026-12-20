#!/bin/sh
M=./runs/bin/mfd_scan.exe
$M fusion --steps 40000 --frames 200 --water-stride 200 --backend gpu --barostat tension --baro-gamma 1.0 --out runs/vesicle_g1 > runs/log_vesicle_g1.txt 2>&1
$M fusion --steps 40000 --frames 200 --water-stride 200 --backend gpu --barostat tension --baro-gamma 2.0 --out runs/vesicle_g2 > runs/log_vesicle_g2.txt 2>&1
$M fusion --steps 120000 --frames 300 --water-stride 200 --backend gpu --barostat tension --out runs/vesicle_baro_long > runs/log_vesicle_baro_long.txt 2>&1
