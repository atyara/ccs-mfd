#!/bin/bash
# Thesis ch. 5: 1e5 water + 1000 methylammonium acetate ion pairs, 5000 steps, c_eff scan (CPU).
cd /c/Projects/ccs-dpd
for c in 0.0 0.1 1.0 2.0 3.0 4.0 5.0; do
  runs/bin/mfd_cpu.exe ions --c-eff $c --steps 5000 --minimize 0 --frames 250 --water-stride 50 --backend cpu --threads 16 --out runs/ions_c$c > runs/log_ions_c$c.txt 2>&1
done
echo done > runs/ions_done.txt
