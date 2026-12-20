#!/bin/bash
# Experiment 1 (2026-12-10): oleic acid / oleate in water at five fixed charge fractions,
# from a random start (chain "random") and from a bilayer patch (chain "brick").
# Particle set AA_C04 (COSMO-SAC a_ij, Born term with the local permittivity), 298 K.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x1.exe
M="--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --temperature 298"
start=$1
for f in 0.5 1.0 0.0 0.25 0.75; do
  g=$(python -c "print(1-$f)")
  tagf=$(python -c "print('%03d' % round(100*$f))")
  out=runs/x1/ol_${start}_f${tagf}
  [ -f $out/summary.json ] && continue
  $B vesicle --mix "OLA=$g,OLN=$f" --lipids 1500 --water 250000 --start $start --brick-area 0.9 --ions 0 $M \
     --steps 400000 --frames 200 --water-stride 200 --out $out > runs/x1/log_ol_${start}_f${tagf}.txt 2>&1
done
echo x1_$start >> runs/x1/parts_done.txt
