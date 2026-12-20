#!/bin/bash
# Open points, part f (2026-12-09): Zn(Ri)2 (1000 molecules, 28 x 28 nm) held physically.
#   wall  : on a hydrophobic surface of fixed Et beads (--wall-beads Et), nothing else fixed
#   spring: one chain end per molecule bound by its ordinary bond spring to a fixed bead
# usage: bash runs/run_m5f.sh <height nm for wall> <height nm for spring> <part> ...
#   parts: wins wzn sins
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m6.exe
HW=$1; HS=$2; shift 2
ZN="--bead-volume 60 --bonds geom --elec ewald --ions 150 --zn 1000 --water 270000"
W="$ZN --wall-beads Et"
S="$ZN --anchor-spring --anchor ZnRi2"
mkdir -p runs/m5/prot
ins() { n=$1; shift; $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 "$@" --out runs/m5/prot/$n > runs/m5/prot/log_$n.txt 2>&1; }
for part in "$@"; do
case $part in
wins)
  for s in 1 2 3 4 5; do
    ins insw_wt_s$s $W --height $HW --model models/ins_wt.txt --seed $s
    ins insw_his8_s$s $W --height $HW --model models/ins_his8.txt --seed $s
  done
  for s in 1 2 3; do ins insw_his6_s$s $W --height $HW --model models/ins_his6.txt --seed $s; done
  ins insw_mix_s1 $W --height $HW --model models/ins_wt.txt --n 5 --model2 models/ins_his8.txt --n2 5
  MFD_CONTACT_A=7.5 python tools/protein_analysis.py runs/m5/prot/insw_* > runs/m5/prot/log_insw_analysis.txt 2>&1
  python tools/zn_layer.py runs/m5/prot/insw_* > runs/m5/prot/log_insw_layer.txt 2>&1
  ;;
wzn)
  for p in Phe Ala Leu Ile Pro Trp; do
    $B zn --mode mix --partner $p --wall-z $W --steps 40000 --freeze-steps 5000 --minimize 300 --frames 200 --water-stride 20 --out runs/m5/znw_mix_$p > runs/m5/log_znw_mix_$p.txt 2>&1
  done
  for n in 6 10; do
    $B zn --mode hisn --his $n --wall-z $W --steps 50000 --minimize 300 --frames 250 --water-stride 20 --out runs/m5/znw_his$n > runs/m5/log_znw_his$n.txt 2>&1
  done
  MFD_CONTACT_A=7.5 python tools/zn_analysis.py runs/m5/znw_mix_* runs/m5/znw_his6 runs/m5/znw_his8 runs/m5/znw_his10 > runs/m5/log_znw_analysis.txt 2>&1
  python tools/zn_layer.py runs/m5/znw_mix_* runs/m5/znw_his6 runs/m5/znw_his8 runs/m5/znw_his10 > runs/m5/log_znw_layer.txt 2>&1
  ;;
sins)
  for s in 1 2 3; do
    ins inss_wt_s$s $S --height $HS --model models/ins_wt.txt --seed $s
    ins inss_his8_s$s $S --height $HS --model models/ins_his8.txt --seed $s
  done
  MFD_CONTACT_A=7.5 python tools/protein_analysis.py runs/m5/prot/inss_* > runs/m5/prot/log_inss_analysis.txt 2>&1
  python tools/zn_layer.py runs/m5/prot/inss_* > runs/m5/prot/log_inss_layer.txt 2>&1
  ;;
esac
echo "m5f_$part" >> runs/m5/parts_done.txt
done
