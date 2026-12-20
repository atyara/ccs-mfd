#!/bin/bash
# Method revision, part 3d (2026-12-09): fusion with the revised method at the relative stretch of
# the thesis box (area per lipid 1.57 times the tension-free one): fewer lipids in the same box.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m4.exe
F="--steps 40000 --frames 400 --water-stride 200 --backend gpu --diameter 240.4 --bead-volume 68.8 --bonds geom --elec ewald --membrane 3409 --outer 1877 --inner 1536 --ptensor-every 10"
for s in 1 2; do
  $B fusion $F --seed $s --out runs/m3/fus_stretch_s$s > runs/m3/log_fus_stretch_s$s.txt 2>&1
  python tools/vesicle_analysis.py runs/m3/fus_stretch_s$s > runs/m3/fus_stretch_s$s/analysis.txt 2>&1
done
echo fus3 >> runs/m3/parts_done.txt
