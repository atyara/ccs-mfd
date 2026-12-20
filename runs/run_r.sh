#!/bin/bash
# Runs of 2026-12-14 for section "Four steps towards a more realistic model" of the paper.
# Usage: bash runs/run_r.sh <part> ...     parts: chain kb1 cam
# Output: runs/r/<run>, log_<run>.txt beside it; a run whose folder holds r_done is skipped.
# The long two-bilayer runs of the pressure curve are in runs/run_q.sh:
#   bash runs/run_q.sh c08 16 0 6000000 1 c08 22 0 6000000 1 c08 11.5 0.09 2000000 1 c08 19 0 4000000 2
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
R=runs/r
[ "$#" -gt 0 ] || { echo "usage: run_r.sh <part> ..." >&2; exit 2; }
mkdir -p $R
NEW="--bonds geom --elec ewald --born local"
r() { # run-name subcommand options...
  local k=$1; shift
  [ -f $R/$k/r_done ] && return 0
  [ -f $R/$k/summary.json ] || "$B" "$@" --out $R/$k > $R/log_$k.txt 2>&1
  if [ "$1" = kalata ]; then
    MFD_KB1_A=7.5 python tools/kalata_analysis.py $R/$k >> $R/log_$k.txt 2>&1
  fi
  touch $R/$k/r_done
}
for part in "$@"; do
case $part in
chain) # real chain geometry in the DMPC bilayer
  M="membrane --lipids 2000 --water 200000 --set data/AA_C08_v68.8.txt --bead-volume 68.8 $NEW --barostat tension --backend gpu --seed 1"
  for k in 4 150 600; do r t_k$k $M --steps 20000 --frames 20 --bond-k $k; done
  r c1 $M --steps 20000 --frames 20 --chains data/chains_ris_310.txt
  r c2 $M --steps 30000 --frames 30 --chains data/chains_ris_310.txt --type-volumes Et=59.6,MeAc=96.6,DMPN=96.6,TriMeNH2P=96.6
  python tools/chain_stats.py $R/t_k4 $R/t_k150 $R/c1 $R/c2 > $R/log_chain_stats.txt 2>&1 ;;
kb1) # kalata B1 with the set AA_C09 (alcohol-alkyl pairs anchored), as part kb1 of run_p.sh
  for n in 24 144; do
    r kalata9_$n kalata --kb1 $n --steps 400000 --minimize 300 --frames 400 --water-stride 50 --set data/AA_C09_v68.8.txt --bead-volume 68.8 $NEW --ions 150
  done ;;
cam) # calmodulin without backbone springs with AA_C09, as part cam of run_p.sh with k = 0
  for s in 1 2 3; do
    r cam9_k0_s$s protein --model models/cam.txt --mode water --kbb 0 --bb-range all --steps 20000 --frames 400 --water-stride 1000 --seed $s \
      --set data/AA_C09_v54.4.txt --bead-volume 54.4 $NEW --ions 150
  done
  python tools/protein_analysis.py $R/cam9_k0_s1 $R/cam9_k0_s2 $R/cam9_k0_s3 > $R/log_cam9_analysis.txt 2>&1 ;;
*) echo "unknown part: $part" >&2; exit 2 ;;
esac
done
