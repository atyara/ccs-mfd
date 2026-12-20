#!/bin/bash
# Cross-check: two variant runs that ran on the CPU backend, repeated on the GPU
cd /c/Projects/ccs-dpd
while [ ! -f runs/surf_long16_done.txt ]; do sleep 20; done
for spec in "6 1000" "16 1500"; do
  set -- $spec; out=runs/surfma30_c$1_$2_gpu
  runs/bin/mfd_surf3.exe surfactant --chain $1 --n $2 --me-air 30 --steps 20000 --ptensor-every 10 --frames 20 --water-stride 100 --out $out > runs/log_surfma30_c$1_$2_gpu.txt 2>&1
  python tools/surf_analysis.py $out >> runs/log_surfma30_c$1_$2_gpu.txt 2>&1
done
echo done > runs/surf_check_done.txt
