#!/bin/bash
# Open points, part j (2026-12-09): repeats of three runs that stopped with a GPU error when other
# GPU processes were ended by force at 18:49 (not a fault of the runs themselves).
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
NEW="--bonds geom --elec ewald"
$B membrane --backend gpu --frames 50 --bead-volume 68.8 $NEW --ptensor-every 10 --lipids 1200 --steps 60000 --out runs/m5/mem_n1200 > runs/m5/log_mem_n1200.txt 2>&1
$B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 --bead-volume 60 $NEW --ions 150 --zn 1000 --water 270000 --wall-beads Et --height 2.9 --model models/ins_his8.txt --seed 5 --out runs/m5/prot/insw_his8_s5 > runs/m5/prot/log_insw_his8_s5.txt 2>&1
$B membrane --lipids 1600 --backend gpu --barostat tension --frames 50 --bead-volume 68.8 $NEW --gamma-ss 100 --dt 0.01 --steps 200000 --out runs/m5/mem_gs100 > runs/m5/log_mem_gs100.txt 2>&1
echo m5j >> runs/m5/parts_done.txt
