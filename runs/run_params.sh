#!/bin/bash
# Sensitivity study for the deviations from the thesis (1600 DMPC, flip-flop protocol of 6.1.2)
# + micelle meets membrane (two seeds)
cd "$(dirname "$0")/.."
B="./target/release/mfd.exe membrane --lipids 1600 --steps 50000 --minimize 300 --frames 250 --traj no"
run() { name=$1; shift; echo "== $name $*"; $B "$@" --out runs/pv_$name > runs/log_pv_$name.txt 2>&1; grep -E "thickness|transmembrane|done:" runs/log_pv_$name.txt; }
run seed2 --seed 2
run seed3 --seed 3
run kt1 --kt 1.0
run T298 --temperature 298
run lambda05 --lambda 0.5
run r0zero --bond-r0 0
run masses --masses molar
run kt12 --kt 1.2
echo "== micelle"
./target/release/mfd.exe micelle --gap 1.0 --steps 40000 --frames 200 --out runs/micelle > runs/log_micelle.txt 2>&1
grep -E "micelle:|done:" runs/log_micelle.txt
./target/release/mfd.exe micelle --gap 1.0 --steps 40000 --frames 100 --seed 2 --out runs/micelle_s2 > runs/log_micelle_s2.txt 2>&1
grep -E "micelle:|done:" runs/log_micelle_s2.txt
echo ALLDONE
