#!/bin/bash
# Method revision, part 2 (2026-12-09): the remaining thesis experiments with the revised method
# (real bead volume, geometric bonds, Gaussian-charge Ewald sum, counter-ions + 150 mM salt).
# usage: bash runs/run_m3.sh <part> ...   parts: ins zn mem mic ves fus kb1 cam hb
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m3.exe
NEW="--bonds geom --elec ewald"
LIP="--bead-volume 68.8 $NEW"
ZN="--bead-volume 60 $NEW --ions 150 --zn 2360 --water 270000"
mkdir -p runs/m3/prot
for part in "$@"; do
case $part in
ins) # 7.3.3: insulin on a Zn(Ri)2 film of the thesis thickness (2360 molecules on 28 x 28 nm)
  ins() { n=$1; shift; $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 $ZN "$@" --out runs/m3/prot/ins_$n > runs/m3/prot/log_ins_$n.txt 2>&1; }
  for s in 1 2 3 4 5; do
    ins wt_s$s --model models/ins_wt.txt --seed $s
    ins his8_s$s --model models/ins_his8.txt --seed $s
  done
  ins his6_s1 --model models/ins_his6.txt
  ins mix_s1 --model models/ins_wt.txt --n 5 --model2 models/ins_his8.txt --n2 5
  python tools/protein_analysis.py runs/m3/prot/ins_* > runs/m3/prot/log_ins_analysis.txt 2>&1
  python tools/zn_layer.py runs/m3/prot/ins_* > runs/m3/prot/log_ins_layer.txt 2>&1
  ;;
zn) # 7.3.1 / 7.3.2: amino acids and His_n peptides on the Zn(Ri)2 film
  $B zn --mode single --bead-volume 60 $NEW --ions 150 --steps 20000 --minimize 300 --frames 200 --water-stride 20 --out runs/m3/zn_single > runs/m3/log_zn_single.txt 2>&1
  for p in Phe Ala Leu Ile Pro Trp; do
    $B zn --mode mix --partner $p --wall-z $ZN --steps 40000 --freeze-steps 5000 --minimize 300 --frames 200 --water-stride 20 --out runs/m3/zn_mix_$p > runs/m3/log_zn_mix_$p.txt 2>&1
  done
  for n in 6 8 10; do
    $B zn --mode hisn --his $n --wall-z $ZN --steps 50000 --minimize 300 --frames 250 --water-stride 20 --out runs/m3/zn_his$n > runs/m3/log_zn_his$n.txt 2>&1
  done
  python tools/zn_analysis.py runs/m3/zn_single runs/m3/zn_mix_* runs/m3/zn_his6 runs/m3/zn_his8 runs/m3/zn_his10 > runs/m3/log_zn_analysis.txt 2>&1
  python tools/zn_layer.py runs/m3/zn_mix_* runs/m3/zn_his6 runs/m3/zn_his8 runs/m3/zn_his10 > runs/m3/log_zn_layer.txt 2>&1
  ;;
mem) # 6.1.1: DMPC in the fixed thesis box, number of lipids varied
  for n in 1600 1800 2000 2200 2400; do
    $B membrane --lipids $n --water 200000 --steps 20000 --frames 100 $LIP --out runs/m3/dmpc_$n > runs/m3/log_dmpc_$n.txt 2>&1
  done
  ;;
mic) # 6.1.3: micelle formation
  for kind in DMPC ER Mito Plasma; do
    k=$(echo $kind | tr A-Z a-z)
    ion="--ions 150"; [ $kind = DMPC ] && ion=""
    for n in 1200 1000 800 600 400; do
      $B membrane --mix $kind --lipids $n --water 200000 --steps 20000 --frames 100 $LIP $ion --out runs/m3/mic_${k}_$n > runs/m3/log_mic_${k}_$n.txt 2>&1
      python tools/morph_analysis.py runs/m3/mic_${k}_$n >> runs/m3/log_mic_${k}_$n.txt 2>&1
    done
  done
  ;;
ves) # 6.1.4: vesicle formation
  for kind in DMPC Plasma Mito ER; do
    k=$(echo $kind | tr A-Z a-z)
    ion="--ions 150"; [ $kind = DMPC ] && ion=""
    for start in random brick; do
      $B vesicle --mix $kind --lipids 1800 --water 300000 --start $start --steps 200000 --frames 200 --water-stride 50 $LIP $ion --out runs/m3/ves_${k}_$start > runs/m3/log_ves_${k}_$start.txt 2>&1
      python tools/morph_analysis.py runs/m3/ves_${k}_$start >> runs/m3/log_ves_${k}_$start.txt 2>&1
    done
  done
  ;;
esac
echo $part >> runs/m3/parts_done.txt
done
