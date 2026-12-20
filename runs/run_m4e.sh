#!/bin/bash
# Method revision, part 3e (2026-12-09): second seeds of the two Kalata B1 runs above the threshold.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m4.exe
run() { n=$1
  $B kalata --kb1 $n --seed 2 --steps 400000 --minimize 300 --frames 400 --water-stride 50 --bead-volume 68.8 --bonds geom --elec ewald --ions 150 --out runs/m3/kalata_${n}_s2 > runs/m3/log_kalata_${n}_s2.txt 2>&1
  MFD_KB1_A=7.5 python tools/kalata_analysis.py runs/m3/kalata_${n}_s2 >> runs/m3/log_kalata_${n}_s2.txt 2>&1
}
run 350 &
run 264 &
wait
echo kb2 >> runs/m3/parts_done.txt
