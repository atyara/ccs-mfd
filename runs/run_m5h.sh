#!/bin/bash
# Open points, part h (2026-12-09)
#   gam2: lipid friction high enough for the measured lateral diffusion, with the time step
#         shortened so that gamma*dt stays near 1 (gamma 60 at dt 0.04 heats the system)
#   ins0: insulin on Zn(Ri)2 on the hydrophobic surface without added salt (counter-ions only)
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
M="membrane --lipids 1600 --backend gpu --barostat tension --frames 50 --bead-volume 68.8 --bonds geom --elec ewald"
for part in "$@"; do
case $part in
gam2)
  $B $M --gamma-ss 100 --dt 0.01 --steps 200000 --out runs/m5/mem_gs100 > runs/m5/log_mem_gs100.txt 2>&1
  $B $M --gamma-ss 250 --dt 0.004 --steps 500000 --out runs/m5/mem_gs250 > runs/m5/log_mem_gs250.txt 2>&1
  ;;
ins0)
  ZN="--bead-volume 60 --bonds geom --elec ewald --ions 0 --zn 1000 --water 270000 --wall-beads Et --height 2.9"
  for s in 1 2 3; do for m in wt his8; do
    $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 $ZN --model models/ins_$m.txt --seed $s --out runs/m5/prot/insw0_${m}_s$s > runs/m5/prot/log_insw0_${m}_s$s.txt 2>&1
  done; done
  MFD_CONTACT_A=7.5 python tools/protein_analysis.py runs/m5/prot/insw0_* > runs/m5/prot/log_insw0_analysis.txt 2>&1
  ;;
esac
echo "m5h_$part" >> runs/m5/parts_done.txt
done
