#!/bin/bash
# Improved method (2026-12-09): physical length unit, geometric bond lengths, Gaussian-charge Ewald sum
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=target/release/mfd.exe
NEW="--bonds geom --elec ewald"
mkdir -p runs/m2/prot
# DMPC, tension-free: thesis method, new unit + bonds, full new method
mem() { n=$1; shift; $B membrane --lipids 1600 --backend gpu --barostat tension --steps 100000 --frames 50 "$@" --out runs/m2/mem_$n > runs/m2/log_mem_$n.txt 2>&1; }
mem thesis
mem geom --bead-volume 68.8 --bonds geom
mem new --bead-volume 68.8 $NEW
mem new_s2 --bead-volume 68.8 $NEW --seed 2
# insulin on Zn(Ri)2: same physical box (28 x 28 x 21.8 nm), counter-ions + 150 mM salt
ins() { n=$1; shift; $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 --bead-volume 60 $NEW --ions 150 --water 270000 "$@" --out runs/m2/prot/ins_$n > runs/m2/prot/log_ins_$n.txt 2>&1; }
for s in 1 2 3 4 5; do
  ins wt_s$s --model models/ins_wt.txt --seed $s
  ins his8_s$s --model models/ins_his8.txt --seed $s
done
echo done > runs/m2/done.txt
