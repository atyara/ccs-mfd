#!/bin/bash
# Thesis chapter 6.1.1 lipid series + 6.1.2 flip-flop (GPU)
cd "$(dirname "$0")/.."
for n in 1400 1700 1800 2000 2200 2400; do
  ./target/release/mfd.exe membrane --lipids $n --water 200000 --steps 20000 --frames 100 --out runs/dmpc_$n > runs/log_dmpc_$n.txt 2>&1
done
./target/release/mfd.exe membrane --lipids 1600 --water 200000 --steps 50000 --minimize 300 --frames 250 --out runs/flipflop_1600 > runs/log_flipflop.txt 2>&1
echo ALLDONE
