#!/bin/bash
# Method revision, part 3 (2026-12-09): Zn(Ri)2 experiments with the amount of the thesis (1000
# molecules) anchored to the bottom wall (--anchor ZnRi2: the end bead of one chain is fixed).
# usage: bash runs/run_m4.sh <part> ...   parts: ins zn
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m4.exe
NEW="--bonds geom --elec ewald"
ZN="--bead-volume 60 $NEW --ions 150 --zn 1000 --water 270000 --anchor ZnRi2"
mkdir -p runs/m4/prot
for part in "$@"; do
case $part in
ins)
  ins() { n=$1; shift; $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 $ZN "$@" --out runs/m4/prot/ins_$n > runs/m4/prot/log_ins_$n.txt 2>&1; }
  for s in 1 2 3 4 5; do
    ins wt_s$s --model models/ins_wt.txt --seed $s
    ins his8_s$s --model models/ins_his8.txt --seed $s
  done
  ins his6_s1 --model models/ins_his6.txt
  ins mix_s1 --model models/ins_wt.txt --n 5 --model2 models/ins_his8.txt --n2 5
  python tools/protein_analysis.py runs/m4/prot/ins_* > runs/m4/prot/log_ins_analysis.txt 2>&1
  python tools/zn_layer.py runs/m4/prot/ins_* > runs/m4/prot/log_ins_layer.txt 2>&1
  ;;
zn)
  for p in Phe Ala Leu Ile Pro Trp; do
    $B zn --mode mix --partner $p --wall-z $ZN --steps 40000 --freeze-steps 5000 --minimize 300 --frames 200 --water-stride 20 --out runs/m4/zn_mix_$p > runs/m4/log_zn_mix_$p.txt 2>&1
  done
  for n in 6 8 10; do
    $B zn --mode hisn --his $n --wall-z $ZN --steps 50000 --minimize 300 --frames 250 --water-stride 20 --out runs/m4/zn_his$n > runs/m4/log_zn_his$n.txt 2>&1
  done
  python tools/zn_analysis.py runs/m4/zn_mix_* runs/m4/zn_his6 runs/m4/zn_his8 runs/m4/zn_his10 > runs/m4/log_zn_analysis.txt 2>&1
  python tools/zn_layer.py runs/m4/zn_mix_* runs/m4/zn_his6 runs/m4/zn_his8 runs/m4/zn_his10 > runs/m4/log_zn_layer.txt 2>&1
  ;;
esac
echo $part >> runs/m4/parts_done.txt
done
