#!/bin/bash
# Last runs of the long chains a and e of run_f.sh, started ahead so that the chains end together.
# The chains skip a run whose summary.json exists. usage: run_f_tail.sh a|e|c1|c2
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
S=${S:-data/AA_C08_v68.8.txt}
O=(--set "$S" --bead-volume 68.8 --bonds geom --elec ewald)
# c1, c2: the two controls without the Born term, the end of chain c
r() { local x=$1 k=$2; shift 2; mkdir -p runs/f$x; [ -f runs/f$x/$k/summary.json ] || "$B" "$@" "${O[@]}" --out runs/f$x/$k > runs/f$x/log_$k.txt 2>&1; }
case $1 in
a) r 1 ol_random_f075 vesicle --mix "OLA=0.25,OLN=0.75" --lipids 1500 --water 250000 --start random --ions 0 --born local --temperature 298 --steps 400000 --frames 200 --water-stride 200 ;;
e) r 4 lmpc_water membrane --lipids 1600 --water 250000 --solute LMPC --n-solute 3200 --barostat tension --born local --steps 300000 --frames 200 --water-stride 100
   r 4 c12eo6_water vesicle --mix C12EO6 --lipids 800 --water 200000 --start random --born local --steps 200000 --frames 100 --water-stride 100 ;;
c1) r 2 noborn_0 membrane --lipids ${NL:-2128} --water 200000 --wall-z --ions 150 --imbalance 0 --born off --steps 150000 --frames 150 --water-stride 100 ;;
c2) r 2 noborn_200 membrane --lipids ${NL:-2128} --water 200000 --wall-z --ions 150 --imbalance 200 --born off --steps 150000 --frames 150 --water-stride 100 ;;
*) echo "usage: run_f_tail.sh a|e|c1|c2" >&2; exit 2 ;;
esac
