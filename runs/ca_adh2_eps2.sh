#!/bin/bash
# Controls for runs/ca_adh2_eps.sh (two DMPSZ bilayers with the local permittivity in the long-range sum, 300000 steps):
#   bash runs/ca_adh2_eps2.sh a     sodium, then the anchored calcium pairs with a second seed
#   bash runs/ca_adh2_eps2.sh b     calcium with the values of the set, then sodium with a second seed
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_m2.exe
gap=$(python -c 'print(round(12 * 500 / (68.8 / 30.0)))')
run() {   # run KEY CATION [options]
  k=$1; cat=$2; shift 2
  [ -f runs/ca/$k/summary.json ] || $B osmotic --mix DMPSZ --lipids 500 --area 62 --gap-water $gap --water 14000 --marked 0 --ions 0 --cation $cat \
    --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --eps local --barostat tension --backend gpu \
    --steps 300000 --frames 60 --water-stride 1 "$@" --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
  python tools/ca_gap.py runs/ca/$k >> runs/ca/log_$k.txt 2>&1
}
case $1 in
a) run eps_adh2_dmpsz_Na NaW
   run eps_adh2_dmpsz_Ca_new_s2 CaW --pair @data/ion_pairs_ca.txt --seed 2 ;;
b) run eps_adh2_dmpsz_Ca_old CaW
   run eps_adh2_dmpsz_Na_s2 NaW --seed 2 ;;
esac
echo done > runs/ca/adh2_eps2_$1_done
