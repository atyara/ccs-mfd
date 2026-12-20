#!/bin/bash
# Supplement to run_p.sh (2026-12-11): fusion with AA_C08 at two stretches between the thesis box
# (area per lipid of the flat membrane 82.4 A^2, no pore) and the stretch of run_p.sh (92.3 A^2,
# the flat membrane ruptures). Vesicle as in the stretch runs; only the number of lipids in the
# flat membrane changes. Same flags, same output rules as run_p.sh.
# usage: bash runs/run_p2.sh
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
P=runs/p
mkdir -p "$P"
NEW="--bonds geom --elec ewald"
LIP="--set data/AA_C08_v68.8.txt --bead-volume 68.8 $NEW"
F="--frames 400 --water-stride 200 --backend gpu --diameter 240.4 $LIP"
fus() {
  local n=$1 born=$2; shift 2
  [ -f $P/fus_$n/p_done ] && return 0
  [ -f $P/fus_$n/summary.json ] || "$B" fusion $F --born "$born" "$@" --out $P/fus_$n > $P/log_fus_$n.txt 2>&1
  python tools/vesicle_analysis.py $P/fus_$n > $P/fus_$n/analysis.txt 2>&1
  touch $P/fus_$n/p_done
}
for m in 3750 3650; do
  for s in 1 2; do
    fus mid${m}_s$s local --steps 40000 --membrane $m --outer 1947 --inner 1593 --ptensor-every 10 --seed $s
  done
done
# Controls added the same day (started by hand with these commands):
# the stretch runs of run_p.sh without the Born term
for s in 1 2; do
  fus noborn_s$s off --steps 40000 --membrane 3535 --outer 1947 --inner 1593 --ptensor-every 10 --seed $s
done
# the 1450-lipid membrane of the kalata pore run without peptides
for s in 1 2; do
  k=kalata_pore0_s$s
  [ -f $P/$k/p_done ] && continue
  [ -f $P/$k/summary.json ] || "$B" kalata --kb1 0 --lipids 1450 --steps 100000 --minimize 300 --frames 100 --water-stride 50 --seed $s $LIP --born local --ions 150 --out $P/$k > $P/log_$k.txt 2>&1
  MFD_KB1_A=7.5 python tools/kalata_analysis.py $P/$k >> $P/log_$k.txt 2>&1
  touch $P/$k/p_done
done
echo done > $P/p2_done.txt
