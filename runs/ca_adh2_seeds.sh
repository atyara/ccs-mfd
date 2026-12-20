#!/bin/bash
# Repeats of runs/ca_adh2.sh with other seeds (two DMPSZ bilayers, uniform permittivity, 300000 steps each):
# how often does a chain connection between the two bilayers form, and does it depend on the counter-ion?
#   bash runs/ca_adh2_seeds.sh new|old|na     anchored calcium pairs | calcium with the values of the set | sodium
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_m2.exe
gap=$(python -c 'print(round(12 * 500 / (68.8 / 30.0)))')
run() {   # run KEY CATION [options]
  k=$1; cat=$2; shift 2
  [ -f runs/ca/$k/summary.json ] || $B osmotic --mix DMPSZ --lipids 500 --area 62 --gap-water $gap --water 14000 --marked 0 --ions 0 --cation $cat \
    --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --barostat tension --backend gpu \
    --steps 300000 --frames 60 --water-stride 1 "$@" --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
  python tools/ca_gap.py runs/ca/$k >> runs/ca/log_$k.txt 2>&1
}
for s in ${SEEDS:-2 3 4 5 6 7 8}; do
  case $1 in
  new) run adh2_dmpsz_Ca_new_s$s CaW --pair @data/ion_pairs_ca.txt --seed $s ;;
  old) run adh2_dmpsz_Ca_old_s$s CaW --seed $s ;;
  na)  run adh2_dmpsz_Na_s$s NaW --seed $s ;;
  esac
done
echo done > runs/ca/adh2_seeds_$1_done
