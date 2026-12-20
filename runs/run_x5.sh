#!/bin/bash
# Experiment 5 (2026-12-10): a drop of dodecane on a solid surface under water, without
# amphiphile, with oleate (charged) and with oleic acid (uncharged). Surfaces of fixed beads:
# Et (polyethylene-like), MeAc (polyester-like), EtOH (hydroxyl surface, cotton-like).
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x2.exe
M="--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --temperature 298"
for wall in EtOH MeAc Et; do
  for soap in none OLN OLA; do
    out=runs/x5/drop_${wall}_${soap}
    [ -f $out/summary.json ] && continue
    if [ $soap = none ]; then S="--n 0"; else S="--mix $soap --n 600"; fi
    $B droplet --oil C12 --n-oil 1500 $S --water 200000 --wall-z --wall-beads $wall --ions 0 --edge 22 $M \
       --steps 150000 --frames 150 --water-stride 100 --out $out > runs/x5/log_drop_${wall}_${soap}.txt 2>&1
  done
done
echo x5 >> runs/x5/parts_done.txt
