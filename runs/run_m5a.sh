#!/bin/bash
# Open points, part a (2026-12-09): further seeds of Kalata B1 (7.4) with the revised method.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m4.exe
C="--minimize 300 --water-stride 50 --bead-volume 68.8 --bonds geom --elec ewald --ions 150"
run() { n=$1; s=$2
  $B kalata --kb1 $n --seed $s --steps 400000 --frames 400 $C --out runs/m3/kalata_${n}_s$s > runs/m3/log_kalata_${n}_s$s.txt 2>&1
  MFD_KB1_A=7.5 python tools/kalata_analysis.py runs/m3/kalata_${n}_s$s >> runs/m3/log_kalata_${n}_s$s.txt 2>&1
  python tools/kalata_clusters.py runs/m3/kalata_${n}_s$s >> runs/m3/log_kalata_${n}_s$s.txt 2>&1
}
pore() { s=$1
  $B kalata --kb1 216 --lipids 1450 --seed $s --steps 300000 --frames 300 $C --out runs/m3/kalata_pore_s$s > runs/m3/log_kalata_pore_s$s.txt 2>&1
  MFD_KB1_A=7.5 python tools/kalata_analysis.py runs/m3/kalata_pore_s$s >> runs/m3/log_kalata_pore_s$s.txt 2>&1
  python tools/kalata_clusters.py runs/m3/kalata_pore_s$s >> runs/m3/log_kalata_pore_s$s.txt 2>&1
}
(run 144 2; run 264 3; pore 2) &
(run 350 3; run 144 3; pore 3) &
wait
echo kb3 >> runs/m3/parts_done.txt
