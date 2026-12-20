#!/bin/bash
# Two flat PS bilayers (500 lipids each) with their counter-ions, 12 waters per lipid between them at the
# start, no osmotic agent: does the water layer shrink (adhesion) or swell?
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_ca2.exe
gap=$(python -c 'print(round(12 * 500 / (68.8 / 30.0)))')
q() { k=$1; mix=$2; cat=$3; shift 3
  [ -f runs/ca/$k/summary.json ] || $B osmotic --mix $mix --lipids 500 --area 65 --gap-water $gap --water 10000 --marked 0 --ions 0 --cation $cat \
    --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --barostat tension --backend gpu \
    --steps ${STEPS:-1000000} --frames 200 --water-stride 1 "$@" --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
}
q adh_dmps_Ca_new DMPS CaW --pair @data/ion_pairs_ca.txt
q adh_dmps_Ca_old DMPS CaW
q adh_dmps_Na DMPS NaW
q adh_dmpsz_Ca_new DMPSZ CaW --pair @data/ion_pairs_ca.txt
q adh_dmpsz_Ca_old DMPSZ CaW
q adh_dmpsz_Na DMPSZ NaW
echo done > runs/ca/adh_done
