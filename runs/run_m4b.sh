#!/bin/bash
# Method revision, part 3b (2026-12-09): insulin on the anchored Zn(Ri)2 film (1000 molecules),
# start height lowered by the 1.1 nm the film sinks (--height 2.9): the protein centre is then
# 4 nm above the film as in the thesis. More seeds than in run_m4.sh.
cd /c/Projects/ccs-dpd
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin:$PATH"
B=runs/bin/mfd_m4.exe
ZN="--bead-volume 60 --bonds geom --elec ewald --ions 150 --zn 1000 --water 270000 --anchor ZnRi2 --height 2.9"
ins() { n=$1; shift; $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 $ZN "$@" --out runs/m4/prot/insh_$n > runs/m4/prot/log_insh_$n.txt 2>&1; }
for s in 1 2 3 4 5 6 7 8; do
  ins wt_s$s --model models/ins_wt.txt --seed $s
  ins his8_s$s --model models/ins_his8.txt --seed $s
done
for s in 1 2 3; do ins his6_s$s --model models/ins_his6.txt --seed $s; done
ins mix_s1 --model models/ins_wt.txt --n 5 --model2 models/ins_his8.txt --n2 5
MFD_CONTACT_A=7.5 python tools/protein_analysis.py runs/m4/prot/insh_* > runs/m4/prot/log_insh_analysis.txt 2>&1
python tools/zn_layer.py runs/m4/prot/insh_* > runs/m4/prot/log_insh_layer.txt 2>&1
echo insh >> runs/m4/parts_done.txt
