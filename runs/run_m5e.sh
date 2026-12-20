#!/bin/bash
# Open points, part e (2026-12-09), revised method, binary mfd_m6.
#   znw1 : His8 peptides above Zn(Ri)2 on a hydrophobic surface of fixed Et beads (--wall-beads Et)
#   hb   : haemoglobin with contact springs between the subunits (--bb-inter 8 A)
#   mech : DMPC membrane under tension (barostat) and stretched in a fixed box
#   salt : calmodulin with counter-ions only, 150 mM and 500 mM NaCl
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
NEW="--bonds geom --elec ewald"
ZN="--bead-volume 60 $NEW --ions 150 --zn 1000 --water 270000"
mkdir -p runs/m5/prot
for part in "$@"; do
case $part in
znw1)
  $B zn --mode hisn --his 8 --wall-z $ZN --wall-beads Et --steps 50000 --minimize 300 --frames 250 --water-stride 20 --out runs/m5/znw_his8 > runs/m5/log_znw_his8.txt 2>&1
  $B zn --mode hisn --his 8 --wall-z $ZN --anchor-spring --anchor ZnRi2 --steps 50000 --minimize 300 --frames 250 --water-stride 20 --out runs/m5/zns_his8 > runs/m5/log_zns_his8.txt 2>&1
  MFD_CONTACT_A=7.5 python tools/zn_analysis.py runs/m5/znw_his8 runs/m5/zns_his8 > runs/m5/log_zn1_analysis.txt 2>&1
  python tools/zn_layer.py runs/m5/znw_his8 runs/m5/zns_his8 > runs/m5/log_zn1_layer.txt 2>&1
  ;;
hb)
  for c in 8 10; do
    $B protein --model models/hb.txt --mode water --water 100000 --kbb 2 --bb-inter $c --steps 1000000 --frames 2000 --water-stride 1000 --bead-volume 55 $NEW --ions 150 --out runs/m5/prot/hb_c$c > runs/m5/prot/log_hb_c$c.txt 2>&1
  done
  python tools/protein_analysis.py runs/m5/prot/hb_c* > runs/m5/prot/log_hb_analysis.txt 2>&1
  ;;
mech)
  M="membrane --backend gpu --frames 50 --bead-volume 68.8 $NEW --ptensor-every 10"
  for g in 0.5 1.0 1.5 2.0 2.5 3.0 4.0; do
    $B $M --lipids 1600 --barostat tension --baro-gamma $g --steps 60000 --out runs/m5/mem_g$g > runs/m5/log_mem_g$g.txt 2>&1
  done
  for n in 1500 1400 1300 1200 1100; do
    $B $M --lipids $n --steps 60000 --out runs/m5/mem_n$n > runs/m5/log_mem_n$n.txt 2>&1
  done
  ;;
salt)
  for k in 0 2; do for c in 0 150 500; do for s in 1 2 3; do
    $B protein --model models/cam.txt --mode water --kbb $k --bb-range all --steps 20000 --frames 400 --water-stride 1000 --seed $s --bead-volume 54.4 $NEW --ions $c --out runs/m5/prot/cam_k${k}_i${c}_s$s > runs/m5/prot/log_cam_k${k}_i${c}_s$s.txt 2>&1
  done; done; done
  python tools/protein_analysis.py runs/m5/prot/cam_k* > runs/m5/prot/log_cam_analysis.txt 2>&1
  ;;
esac
echo "m5e_$part" >> runs/m5/parts_done.txt
done
