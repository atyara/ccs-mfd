#!/bin/bash
# Counter-test of experiment 4 (2026-12-11): does a detergent dissolve a DMPC bilayer when the
# bilayer has a free edge, and what forms from a random start? Same set and options as run_f.sh.
# usage: run_g2.sh f     controls added later (own file: run_g.sh was still being executed)
#   patch_<det>_r<R>  bilayer patch of 1200 molecules (DMPC : detergent = 1 : R) with free edges in
#                     water; area per molecule from the periodic sheet of the same mixture (runs/f4)
#   rand_<det>_r<R>   the same 1200 molecules at random in the water
# Output: runs/f7/<key>, log_<key>.txt beside it. A run whose summary.json exists is skipped.
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
S=${S:-data/AA_C08_v68.8.txt}
O=(--set "$S" --bead-volume 68.8 --bonds geom --elec ewald --born local)
r() { # key options...
  local k=$1; shift
  mkdir -p runs/f7
  [ -f runs/f7/$k/summary.json ] || "$B" "$@" "${O[@]}" --out runs/f7/$k > runs/f7/log_$k.txt 2>&1
}
patch() { # key mix area [extra]
  r patch_$1 vesicle --mix "$2" --lipids 1200 --water 250000 --start brick --brick-area $3 $4 --steps 200000 --frames 100 --water-stride 200
}
rand() { # key mix [extra]
  r rand_$1 vesicle --mix "$2" --lipids 1200 --water 250000 --start random $3 --steps 300000 --frames 150 --water-stride 200
}
case $1 in
f) # controls: the detergent alone as a patch (does a patch fall apart at all within the run?)
   patch lmpc_only "LMPC" 1.25
   patch c12eo6_only "C12EO6" 1.30 ;;
*) echo "chain f"; exit 1 ;;
esac
echo $1 >> runs/g_chains_done.txt
