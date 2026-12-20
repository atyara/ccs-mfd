#!/bin/bash
# Repeat the chapter-4 runs that ran on the CPU backend on the GPU (as the rest of the series),
# plus two extra seeds at 1500 to see how path-dependent the overloaded layer is
cd /c/Projects/ccs-dpd
BIN=runs/bin/mfd_surf3.exe
mkdir -p runs/cpu_runs
for d in surfma30_c10_1500 surfma30_c16_1500 surfma30_c6_1000 surf_c6_1500_long surfma30_c16_100 surfma30_c16_200 surfma30_c16_300 surfma30_c16_400 surfma30_c16_500 surfma30_c16_600 surfma30_c16_700 surfma30_c16_800; do
  [ -d runs/$d ] && mv runs/$d runs/cpu_runs/$d
  [ -f runs/log_$d.txt ] && mv runs/log_$d.txt runs/cpu_runs/log_$d.txt
done
# the GPU cross-check runs replace two of them
for d in surfma30_c6_1000 surfma30_c16_1500; do mv runs/${d}_gpu runs/$d; mv runs/log_${d}_gpu.txt runs/log_$d.txt; done
one() {  # chain n me-air seed out steps frames
  $BIN surfactant --chain $1 --n $2 --me-air $3 --seed $4 --steps $6 --ptensor-every 10 --frames $7 --water-stride 100 --out runs/$5 > runs/log_$5.txt 2>&1
  python tools/surf_analysis.py runs/$5 >> runs/log_$5.txt 2>&1
}
for n in 100 200 300 400 500 600 700 800; do one 16 $n 30 1 surfma30_c16_$n 20000 20; done
one 10 1500 30 1 surfma30_c10_1500 20000 20
for s in 2 3; do
  one 16 1500 30 $s surfma30_c16_1500_s$s 20000 20
  one 10 1500 30 $s surfma30_c10_1500_s$s 20000 20
  one 16 1500 23.03 $s surf_c16_1500_s$s 20000 20
  one 6 1500 23.03 $s surf_c6_1500_s$s 20000 20
done
one 6 1500 23.03 1 surf_c6_1500_long 100000 50
echo done > runs/surf_gpufix_done.txt
