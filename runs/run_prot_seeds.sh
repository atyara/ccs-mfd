#!/bin/bash
# repeats of 7.3.3 (other seeds = other start orientations and velocities)
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_prot.exe
ins() { n=$1; shift; $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 "$@" --out runs/prot/ins_$n > runs/prot/log_ins_$n.txt 2>&1; }
for s in 2 3 4 5; do
  ins wt_s$s --model models/ins_wt.txt --seed $s
  ins his6_s$s --model models/ins_his6.txt --seed $s
  ins his8_s$s --model models/ins_his8.txt --seed $s
done
for s in 2 3; do ins mix_s$s --model models/ins_wt.txt --n 5 --model2 models/ins_his8.txt --n2 5 --seed $s; done
echo done > runs/prot/ins_seeds_done.txt
