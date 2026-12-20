#!/bin/bash
# Open points, part i (2026-12-09): DMPC with bead volumes per fragment from the measured structure
# (Kucerka et al. 2005, 30 C: lipid volume 1101 A^3, area 60.6 A^2, chain thickness 2 D_C = 25.4 A
#  -> chains C2..C14: 770 A^3 = 28 methylene units (CH3 counted as 2) of 27.5 A^3;
#  the 12 Et beads are C3..C14 = 26 units = 714.7 A^3 -> 59.6 A^3 each; the other 4 beads 96.6 A^3)
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
M="membrane --lipids 1600 --backend gpu --barostat tension --frames 50 --bead-volume 68.8 --bonds geom --elec ewald --steps 100000"
V="--type-volumes Et=59.6,MeAc=96.6,DMPN=96.6,TriMeNH2P=96.6"
for s in 1 2 3; do $B $M $V --seed $s --out runs/m5/mem_volk_s$s > runs/m5/log_mem_volk_s$s.txt 2>&1; done
echo m5i >> runs/m5/parts_done.txt
