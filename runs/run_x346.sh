#!/bin/bash
# Experiments 3, 4 and 6 (2026-12-10), particle set AA_C04 (AA_C05 where the ether fragment DME
# is needed), 310 K.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x4.exe
M="--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local"
M5="--set data/AA_C05_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local"

# 3: 32 pexiganan (+10 each) above a DMPC membrane and above DMPC/DMPG 3:1, 150 mM salt
for mix in "DMPC=0.75,DMPG=0.25" "DMPC"; do
  key=$( [ "$mix" = DMPC ] && echo pc || echo pcpg )
  for seed in 1 2; do
    out=runs/x3/pex_${key}_s$seed
    [ -f $out/summary.json ] && continue
    $B pepmem --model models/pexiganan.txt --n-pep 32 --mix "$mix" --lipids 2010 --water 200000 --ions 150 \
       --layer-lo 0.47 --layer-hi 0.62 --kbb 2 --seed $seed $M --steps 300000 --frames 150 --water-stride 100 \
       --out $out > runs/x3/log_pex_${key}_s$seed.txt 2>&1
  done
done
echo x3 >> runs/x3/parts_done.txt

# 4: mixed bilayers DMPC + detergent at the mole ratio R (detergent / lipid), tension-free
run4() { # key mix total set extra
  out=runs/x4/$1
  [ -f $out/summary.json ] && return
  $B membrane --mix "$2" --lipids $3 --water 200000 --barostat tension $4 $5 \
     --steps 150000 --frames 150 --water-stride 100 --out $out > runs/x4/log_$1.txt 2>&1
}
run4 lmpc_r2   "DMPC=1,LMPC=2"   2400 "$M"
run4 lmpc_r1   "DMPC=1,LMPC=1"   2134 "$M"
run4 lmpc_r4   "DMPC=1,LMPC=4"   2666 "$M"
run4 lmpc_r05  "DMPC=1,LMPC=0.5" 1920 "$M"
run4 oln_r2    "DMPC=1,OLN=2"    2400 "$M" "--ions 0"
run4 oln_r1    "DMPC=1,OLN=1"    2134 "$M" "--ions 0"
run4 oln_r4    "DMPC=1,OLN=4"    2666 "$M" "--ions 0"
run4 c12e6_r2  "DMPC=1,C12E6=2"  2400 "$M5"
# the detergent comes from the water: 3200 LMPC around a membrane of 1600 DMPC
out=runs/x4/lmpc_water
[ -f $out/summary.json ] || $B membrane --lipids 1600 --water 250000 --solute LMPC --n-solute 3200 --barostat tension $M \
   --steps 300000 --frames 200 --water-stride 100 --out $out > runs/x4/log_lmpc_water.txt 2>&1
echo x4 >> runs/x4/parts_done.txt

# 6: DMPS vesicle below a DMPS membrane, both relaxed, counter-ions sodium or calcium
for cat in CaW NaW; do
  out=runs/x6/fus_$cat
  [ -f $out/summary.json ] && continue
  $B fusion --mix DMPS --membrane 5000 --outer 3300 --inner 1536 --diameter 262 --gap 1.0 --ions 0 --cation $cat $M \
     --steps 150000 --frames 150 --water-stride 400 --out $out > runs/x6/log_fus_$cat.txt 2>&1
done
echo x6 >> runs/x6/parts_done.txt
