#!/bin/bash
# Experiment 4, C12E6 (replaces run_x4b.sh and the c12e6 run of run_x346.sh, which stopped at the
# ZnAc estimate of the extended set): head of dimethyl ether beads (AA_C05) and of ethylene oxide
# beads (AA_C06). Waits for the chain run_x346.sh.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_x7.exe
O="--bead-volume 68.8 --bonds geom --elec ewald --born local"
run4() { # key mix total set
  out=runs/x4/$1
  [ -f $out/summary.json ] && return
  $B membrane --mix "$2" --lipids $3 --water 200000 --barostat tension --set $4 $O \
     --steps 150000 --frames 150 --water-stride 100 --out $out > runs/x4/log_$1.txt 2>&1
}
run4 c12eo6_r2 "DMPC=1,C12EO6=2" 2400 data/AA_C06_v68.8.txt
run4 c12eo6_r1 "DMPC=1,C12EO6=1" 2134 data/AA_C06_v68.8.txt
run4 c12e6_r2  "DMPC=1,C12E6=2"  2400 data/AA_C05_v68.8.txt
# 800 C12E6 (ethylene oxide head) alone in water from a random start: micelles?
out=runs/x4/c12eo6_water
[ -f $out/summary.json ] || $B vesicle --mix C12EO6 --lipids 800 --water 200000 --start random --set data/AA_C06_v68.8.txt $O \
   --steps 200000 --frames 100 --water-stride 100 --out $out > runs/x4/log_c12eo6_water.txt 2>&1
echo x4c >> runs/x4/parts_done.txt
