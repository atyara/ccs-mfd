#!/bin/bash
# re-run with final.bin output (deterministic: identical trajectories) + benchmarks + sensitivity
cd "$(dirname "$0")/.."
for n in 1600 1400 1700 1800 2000 2200 2400; do
  ./target/release/mfd.exe membrane --lipids $n --water 200000 --steps 20000 --frames 100 --out runs/dmpc_$n > runs/log_dmpc_$n.txt 2>&1
done
./target/release/mfd.exe membrane --lipids 1600 --steps 50000 --minimize 300 --frames 250 --elec off --out runs/flipflop_1600_noelec > runs/log_flipflop_noelec.txt 2>&1
./target/release/mfd.exe membrane --lipids 1600 --steps 20000 --frames 1 --obs-every 10000000 --out runs/bench_gpu > runs/log_bench_gpu.txt 2>&1
./target/release/mfd.exe membrane --lipids 1600 --steps 2000 --frames 1 --obs-every 10000000 --backend cpu --out runs/bench_cpu > runs/log_bench_cpu.txt 2>&1
./target/release/eos.exe 225600 2000 simd > runs/log_eos_cpu.txt 2>&1
./target/release/eos.exe 225600 2000 gpu > runs/log_eos_gpu.txt 2>&1
./target/release/eos.exe 225600 1000 gpu-profile > runs/log_eos_gpu_profile.txt 2>&1
echo ALLDONE
