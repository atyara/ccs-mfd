#!/bin/bash
# r0 = 0.4 flip-flop + lipid series with r0 = 0.5
cd "$(dirname "$0")/.."
echo "== pv_r0_04"
./target/release/mfd.exe membrane --lipids 1600 --steps 50000 --minimize 300 --frames 250 --traj no --bond-r0 0.4 --out runs/pv_r0_04 > runs/log_pv_r0_04.txt 2>&1
grep -E "thickness|transmembrane" runs/log_pv_r0_04.txt
for n in 1400 1600 1700 1800 2000 2200 2400; do
  echo "== r0half series $n"
  ./target/release/mfd.exe membrane --lipids $n --water 200000 --steps 20000 --frames 10 --traj no --bond-r0 0.5 --out runs/r0half_dmpc_$n > runs/log_r0half_dmpc_$n.txt 2>&1
  grep -E "thickness|transmembrane" runs/log_r0half_dmpc_$n.txt
done
echo ALLDONE
