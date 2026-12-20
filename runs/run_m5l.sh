#!/bin/bash
# Open points, part l (2026-12-09): repeat of haemoglobin with contact springs up to 8 A
# (the first attempt stopped at 325 000 steps with CUDA out of memory while 7 jobs shared the GPU)
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
$B protein --model models/hb.txt --mode water --water 100000 --kbb 2 --bb-inter 8 --steps 1000000 --frames 2000 --water-stride 1000 --bead-volume 55 --bonds geom --elec ewald --ions 150 --out runs/m5/prot/hb_c8 > runs/m5/prot/log_hb_c8.txt 2>&1
python tools/protein_analysis.py runs/m5/prot/hb_c8 > runs/m5/prot/log_hb8_analysis.txt 2>&1
echo m5l >> runs/m5/parts_done.txt
