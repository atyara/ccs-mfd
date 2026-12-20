#!/bin/bash
# Flat tension-free PS membranes with calcium as the only counter-ion, with and without the calcium pair values
# (310 K, as runs/f6/dmps_CaW, which is the DMPSZ run without them); then tools/ca_binding.py
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_ca2.exe
m() { k=$1; mix=$2; cat=$3; shift 3
  [ -f runs/ca/$k/summary.json ] || $B membrane --mix $mix --lipids 2000 --water 200000 --barostat tension --ions 0 --cation $cat \
    --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --steps 100000 --frames 100 --water-stride 100 \
    "$@" --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
  python tools/ca_binding.py runs/ca/$k >> runs/ca/log_$k.txt 2>&1
}
m mem_dmpsz_Ca_new DMPSZ CaW --pair @data/ion_pairs_ca.txt
m mem_dmps_Ca_new DMPS CaW --pair @data/ion_pairs_ca.txt
m mem_dmps_Ca_old DMPS CaW
m mem_dmps_Na DMPS NaW
echo done > runs/ca/mem_done
