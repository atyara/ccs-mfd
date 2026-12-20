#!/bin/bash
# Open points, part c (2026-12-09): DMPC membrane, tension-free, revised method.
#   vol_*: bead volume per fragment from the measured component volumes (Nagle & Tristram-Nagle 2000:
#          lipid 1101 A^3, head group 319 A^3; chains C3..C14 = 726 A^3 in 12 beads, rest in 4)
#   gs*  : friction between solute beads raised (time scale of the lipids)
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
M="membrane --lipids 1600 --backend gpu --barostat tension --frames 50 --bead-volume 68.8 --bonds geom --elec ewald --steps 100000"
V="--type-volumes Et=60.5,MeAc=93.75,DMPN=93.75,TriMeNH2P=93.75"
mem() { n=$1; shift; $B $M "$@" --out runs/m5/mem_$n > runs/m5/log_mem_$n.txt 2>&1; }
for part in "$@"; do
case $part in
vol) mem vol_s1 $V; mem vol_s2 $V --seed 2; mem vol_s3 $V --seed 3 ;;
gam) for g in 20 60 150; do mem gs$g --gamma-ss $g; done ;;
esac
echo "m5c_$part" >> runs/m5/parts_done.txt
done
