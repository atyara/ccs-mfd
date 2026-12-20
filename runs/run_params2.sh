#!/bin/bash
# bond-length scan (flip-flop protocol) + lipid series with r0 = 0
cd "$(dirname "$0")/.."
B="./target/release/mfd.exe membrane --lipids 1600 --steps 50000 --minimize 300 --frames 250 --traj no"
for r in 0.25 0.5 0.75; do
  n=pv_r0_${r/./}
  echo "== $n"; $B --bond-r0 $r --out runs/$n > runs/log_$n.txt 2>&1
  grep -E "thickness|transmembrane" runs/log_$n.txt
done
for n in 1400 1600 1700 1800 2000 2200 2400; do
  echo "== r0zero series $n"
  ./target/release/mfd.exe membrane --lipids $n --water 200000 --steps 20000 --frames 10 --traj no --bond-r0 0 --out runs/r0zero_dmpc_$n > runs/log_r0zero_dmpc_$n.txt 2>&1
  grep -E "thickness" runs/log_r0zero_dmpc_$n.txt
done
echo ALLDONE
