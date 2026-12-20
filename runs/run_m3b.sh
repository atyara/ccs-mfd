#!/bin/bash
# Method revision, part 2 continued: fusion, Kalata B1, calmodulin, haemoglobin, surfactants and
# the thesis-method check of the thermostat fix for frozen beads.
# usage: bash runs/run_m3b.sh <part> ...   parts: fus kb1 cam hb fix surf
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m3b.exe
NEW="--bonds geom --elec ewald"
LIP="--bead-volume 68.8 $NEW"
mkdir -p runs/m3/prot
for part in "$@"; do
case $part in
fus) # 6.1.5: same numbers of molecules and the same geometry in r_c as the thesis box
  F="--steps 40000 --frames 400 --water-stride 200 --backend gpu --diameter 240.4 $LIP"
  fus() { n=$1; shift; $B fusion $F "$@" --out runs/m3/fus_$n > runs/m3/log_fus_$n.txt 2>&1; python tools/vesicle_analysis.py runs/m3/fus_$n > runs/m3/fus_$n/analysis.txt 2>&1; }
  fus fixed
  fus fixed_s2 --seed 2
  fus free --barostat tension
  ;;
kb1) # 7.4: Kalata B1 on the plasma membrane
  for n in 24 144 264 350; do
    $B kalata --kb1 $n --steps 400000 --minimize 300 --frames 400 --water-stride 50 $LIP --ions 150 --out runs/m3/kalata_$n > runs/m3/log_kalata_$n.txt 2>&1
    python tools/kalata_analysis.py runs/m3/kalata_$n >> runs/m3/log_kalata_$n.txt 2>&1
  done
  $B kalata --kb1 216 --lipids 1450 --steps 300000 --minimize 300 --frames 300 --water-stride 50 $LIP --ions 150 --out runs/m3/kalata_pore > runs/m3/log_kalata_pore.txt 2>&1
  python tools/kalata_analysis.py runs/m3/kalata_pore >> runs/m3/log_kalata_pore.txt 2>&1
  ;;
cam) # 7.1: calmodulin, strength of the backbone potentials
  for k in 0 0.01 0.1 1 2 3 4 5 10; do for s in 1 2 3; do
    $B protein --model models/cam.txt --mode water --kbb $k --bb-range all --steps 20000 --frames 400 --water-stride 1000 --seed $s --bead-volume 54.4 $NEW --ions 150 --out runs/m3/prot/cam_k${k}_s$s > runs/m3/prot/log_cam_k${k}_s$s.txt 2>&1
  done; done
  python tools/protein_analysis.py runs/m3/prot/cam_k* > runs/m3/prot/log_cam_analysis.txt 2>&1
  ;;
hb) # 7.2: haemoglobin
  $B protein --model models/hb.txt --mode water --water 100000 --kbb 2 --steps 1000000 --frames 2000 --water-stride 1000 --bead-volume 55 $NEW --ions 150 --out runs/m3/prot/hb > runs/m3/prot/log_hb.txt 2>&1
  python tools/protein_analysis.py runs/m3/prot/hb > runs/m3/prot/log_hb_analysis.txt 2>&1
  ;;
fix) # thesis method, frozen amino acids with the corrected thermostat (compare runs/zn_mix_Phe)
  $B zn --mode mix --partner Phe --wall-z --steps 40000 --freeze-steps 5000 --minimize 300 --frames 200 --water-stride 20 --out runs/m3/zn_mix_Phe_thesis > runs/m3/log_zn_mix_Phe_thesis.txt 2>&1
  python tools/zn_analysis.py runs/m3/zn_mix_Phe_thesis > runs/m3/log_zn_fix_analysis.txt 2>&1
  ;;
surf) # ch. 4: CxE6 at the water-air interface (non-ionic: new unit and bond lengths only)
  $B surfactant --chain 12 --n 0 --me-air 30 --bead-volume 45 --bonds geom --steps 20000 --ptensor-every 10 --frames 20 --water-stride 100 --out runs/m3/surf_water > runs/m3/log_surf_water.txt 2>&1
  for x in 6 12 16; do for n in 400 1000 1500; do
    out=runs/m3/surf_c${x}_$n
    $B surfactant --chain $x --n $n --me-air 30 --bead-volume 45 --bonds geom --steps 20000 --ptensor-every 10 --frames 20 --water-stride 100 --out $out > runs/m3/log_surf_c${x}_$n.txt 2>&1
    python tools/surf_analysis.py $out >> runs/m3/log_surf_c${x}_$n.txt 2>&1
  done; done
  ;;
esac
echo $part >> runs/m3/parts_done.txt
done
