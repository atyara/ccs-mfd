#!/bin/bash
# Two flat bilayers of the PS lipid of the paper (engine name DMPSZ, 500 lipids each) with their counter-ions,
# 12 waters per lipid between them at the start, no osmotic agent: does the water layer shrink (adhesion) or swell?
# As runs/ca_adh.sh, with more water outside (the box of that script is too short for this lipid) and the merged engine.
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_m2.exe
gap=$(python -c 'print(round(12 * 500 / (68.8 / 30.0)))')
q() { k=$1; cat=$2; shift 2
  [ -f runs/ca/$k/summary.json ] || $B osmotic --mix DMPSZ --lipids 500 --area 62 --gap-water $gap --water 14000 --marked 0 --ions 0 --cation $cat \
    --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --barostat tension --backend gpu \
    --steps ${STEPS:-1000000} --frames 100 --water-stride 1 "$@" --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
  python tools/ca_gap.py runs/ca/$k >> runs/ca/log_$k.txt 2>&1
}
q adh2_dmpsz_Ca_new CaW --pair @data/ion_pairs_ca.txt
q adh2_dmpsz_Ca_old CaW
q adh2_dmpsz_Na NaW
echo done > runs/ca/adh2_done
