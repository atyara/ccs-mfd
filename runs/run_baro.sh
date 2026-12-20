#!/bin/sh
# Barostat studies: tension in the thesis box, vesicle fusion with a tension-free membrane.
cd "$(dirname "$0")/.."
M=./target/release/mfd
# membrane tension in the fixed thesis box (barostat only measures: huge tau)
$M membrane --lipids 1600 --steps 20000 --frames 50 --barostat tension --baro-tau 1e12 --backend gpu --out runs/tension_dmpc_1600 > runs/log_tension_dmpc_1600.txt 2>&1
# fusion: barostat switched on after the pore has opened (12000 steps = 1.02 us)
$M fusion --steps 40000 --frames 400 --water-stride 200 --backend gpu --barostat tension --baro-start 12000 --out runs/vesicle_baro_late > runs/log_vesicle_baro_late.txt 2>&1
# fusion: tension-free membrane from the start
$M fusion --steps 40000 --frames 400 --water-stride 200 --backend gpu --barostat tension --out runs/vesicle_baro > runs/log_vesicle_baro.txt 2>&1
