#!/bin/bash
# Experiment 5, second design: the fatty acid starts dissolved in the oil drop (grease with fatty
# acid), as oleic acid (acidic water) or as oleate (basic water). Waits for the chain run_x5.sh.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
until grep -q x5 runs/x5/parts_done.txt 2>/dev/null; do sleep 30; done
B=runs/bin/mfd_x6.exe
M="--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --temperature 298"
for wall in EtOH MeAc; do
  for soap in OLN OLA; do
    out=runs/x5/drop_${wall}_${soap}in
    [ -f $out/summary.json ] && continue
    $B droplet --oil C12 --n-oil 1500 --mix $soap --n 600 --in-oil --water 200000 --wall-z --wall-beads $wall --ions 0 --edge 22 $M \
       --steps 200000 --frames 200 --water-stride 100 --out $out > runs/x5/log_drop_${wall}_${soap}in.txt 2>&1
  done
done
echo x5b >> runs/x5/parts_done.txt
