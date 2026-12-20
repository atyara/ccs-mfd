#!/bin/bash
# Association of the hydrated cations with single-bead anions in water (set AA_C08, 298 K):
#   bash runs/run_ca.sh <key> <cation> <anion> <n cation> [extra options]
cd /c/Projects/ccs-dpd
B=${MFD:-runs/bin/mfd_ca1.exe}
k=$1; cat=$2; an=$3; n=$4; shift 4
[ -f runs/ca/$k/summary.json ] && exit 0
$B electrolyte --cation $cat --anion $an --n-cation $n --water ${W:-81000} \
  --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local \
  --temperature ${T:-298} --steps ${STEPS:-100000} --frames 500 --water-stride 1000 \
  --seed ${SEED:-1} "$@" --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
