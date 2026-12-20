#!/bin/bash
# Method revision, open points (2026-12-09): width of the charge clouds, liquid stiffness
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=target/release/mfd.exe
mkdir -p runs/m3
for s in 0.25 0.35 0.5 0.7 1.0; do
  $B ions --bead-volume 68.8 --bonds geom --elec ewald --charge-sigma $s --steps 40000 --minimize 0 --frames 200 --water-stride 50 --out runs/m3/ions_s$s > runs/m3/log_ions_s$s.txt 2>&1
done
# the same without charges on the mesh (a_ij of the parents only): reference for g(r)
$B ions --bead-volume 68.8 --bonds geom --elec ewald --c-eff 0 --steps 40000 --minimize 0 --frames 200 --water-stride 50 --out runs/m3/ions_q0 > runs/m3/log_ions_q0.txt 2>&1
python tools/ions_gr.py runs/m3/ions_gr.json runs/m3/ions_s0.25 runs/m3/ions_s0.35 runs/m3/ions_s0.5 runs/m3/ions_s0.7 runs/m3/ions_s1.0 runs/m3/ions_q0 > runs/m3/log_ions_gr.txt 2>&1
mem() { n=$1; shift; $B membrane --lipids 1600 --backend gpu --barostat tension --steps 60000 --frames 30 --bead-volume 68.8 --bonds geom --elec ewald "$@" --out runs/m3/mem_$n > runs/m3/log_mem_$n.txt 2>&1; }
mem s035 --charge-sigma 0.35
mem s07 --charge-sigma 0.7
mem a60 --a-shift 37.6
mem a60_dt02 --a-shift 37.6 --dt 0.02 --steps 120000
mem dt02 --dt 0.02 --steps 120000
echo done > runs/m3/sigma_done.txt
