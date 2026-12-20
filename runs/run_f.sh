#!/bin/bash
# Final pass of the six experiments (2026-12-10/11) with one particle set for everything.
# usage: run_f.sh <chain>     chains: a b c d e f g, z for the base membranes
#   S     particle set (default data/AA_C08_v68.8.txt)
#   MFD   engine binary (cargo build --release --features cudarc --bin mfd)
#   NL    DMPC lipids that fill the fixed box of experiments 2 and 3 without tension
#         (2128 for AA_C08)
# Output: runs/f1 ... runs/f6, one folder per run, log_<key>.txt beside it. A run whose
# summary.json exists is skipped, so a chain can be started again.
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-target/release/mfd}  # Git Bash also resolves mfd.exe
S=${S:-data/AA_C08_v68.8.txt}
NL=${NL:-2128}
O=(--set "$S" --bead-volume 68.8 --bonds geom --elec ewald)
r() { # experiment key options...
  local x=$1 k=$2; shift 2
  mkdir -p runs/f$x
  [ -f runs/f$x/$k/summary.json ] || "$B" "$@" "${O[@]}" --out runs/f$x/$k > runs/f$x/log_$k.txt 2>&1
}
frac() { python -c "print('%03d' % round(100*$1))"; }
case $1 in
a) # 1: oleic acid / oleate from a random start, 1500 molecules
  for f in 0.5 1.0 0.0 0.25 0.75; do
    r 1 ol_random_f$(frac $f) vesicle --mix "OLA=$(python -c "print(1-$f)"),OLN=$f" --lipids 1500 --water 250000 --start random --ions 0 \
      --born local --temperature 298 --steps 400000 --frames 200 --water-stride 200
  done ;;
b) # 1: the same as a periodic bilayer of 3600 molecules held free of tension; 5: fatty acid dissolved in the oil
  for f in 0.5 1.0 0.0 0.25 0.75; do
    r 1 ol_sheet_f$(frac $f) membrane --mix "OLA=$(python -c "print(1-$f)"),OLN=$f" --lipids 3600 --water 200000 --barostat tension --ions 0 \
      --born local --temperature 298 --steps 150000 --frames 150 --water-stride 100
  done
  for wall in EtOH MeAc; do for soap in OLN OLA; do
    r 5 drop_${wall}_${soap}in droplet --oil C12 --n-oil 1500 --mix $soap --n 600 --in-oil --water 200000 --wall-z --wall-beads $wall --ions 0 --edge 22 \
      --born local --temperature 298 --steps 200000 --frames 200 --water-stride 100
  done; done ;;
c) # 2: charge imbalance across a DMPC membrane between two walls; control without the Born term
  for n in 200 0 75 600 25 400; do
    r 2 imb_$n membrane --lipids $NL --water 200000 --wall-z --ions 150 --imbalance $n --born local --steps 150000 --frames 150 --water-stride 100
  done
  for n in 200 0; do
    r 2 noborn_$n membrane --lipids $NL --water 200000 --wall-z --ions 150 --imbalance $n --born off --steps 150000 --frames 150 --water-stride 100
  done ;;
d) # 3: 32 pexiganan above DMPC/DMPG 3:1 and above DMPC
  for mix in "DMPC=0.75,DMPG=0.25" "DMPC"; do
    key=$( [ "$mix" = DMPC ] && echo pc || echo pcpg )
    for seed in 1 2; do
      r 3 pex_${key}_s$seed pepmem --model models/pexiganan.txt --n-pep 32 --mix "$mix" --lipids $NL --water 200000 --ions 150 \
        --layer-lo 0.47 --layer-hi 0.62 --kbb 2 --seed $seed --born local --steps 300000 --frames 150 --water-stride 100
    done
  done ;;
e) # 4: DMPC + detergent at the ratio R, tension-free; detergent from the water; C12E6 alone
  m4() { r 4 $1 membrane --mix "$2" --lipids $3 --water 200000 --barostat tension $4 --born local --steps 150000 --frames 150 --water-stride 100; }
  m4 lmpc_r2 "DMPC=1,LMPC=2" 2400
  m4 c12eo6_r2 "DMPC=1,C12EO6=2" 2400
  m4 oln_r2 "DMPC=1,OLN=2" 2400 "--ions 0"
  m4 lmpc_r1 "DMPC=1,LMPC=1" 2134
  m4 c12eo6_r1 "DMPC=1,C12EO6=1" 2134
  m4 oln_r1 "DMPC=1,OLN=1" 2134 "--ions 0"
  m4 lmpc_r4 "DMPC=1,LMPC=4" 2666
  m4 c12eo6_r4 "DMPC=1,C12EO6=4" 2666
  m4 oln_r4 "DMPC=1,OLN=4" 2666 "--ions 0"
  m4 lmpc_r05 "DMPC=1,LMPC=0.5" 1920
  r 4 c12eo6_water vesicle --mix C12EO6 --lipids 800 --water 200000 --start random --born local --steps 200000 --frames 100 --water-stride 100
  r 4 lmpc_water membrane --lipids 1600 --water 250000 --solute LMPC --n-solute 3200 --barostat tension --born local --steps 300000 --frames 200 --water-stride 100 ;;
f) # 5: dodecane drop on a solid surface, amphiphile in the water
  for wall in EtOH MeAc Et; do for soap in none OLN OLA; do
    if [ $soap = none ]; then A="--n 0"; else A="--mix $soap --n 600"; fi
    r 5 drop_${wall}_${soap} droplet --oil C12 --n-oil 1500 $A --water 200000 --wall-z --wall-beads $wall --ions 0 --edge 22 \
      --born local --temperature 298 --steps 150000 --frames 150 --water-stride 100
  done; done ;;
g) # 6: DMPS (serine part as one bead): tension-free areas, then a vesicle below a membrane with
   # the lipids held until the ions have settled
  ar() { r 6 dmps_$1 membrane --mix DMPSZ --lipids 2000 --water 200000 --barostat tension --ions $2 --cation $3 --born local --steps 100000 --frames 100 --water-stride 100; }
  ar NaW 0 NaW; ar CaW 0 CaW; ar Ca50 50 CaW
  fu() { # key salt cation: lipid numbers from the area just measured (scaled from 5206 / 3201 / 1490 at 1.858 r_c^2)
    [ -f runs/f6/fus_$1/summary.json ] && return 0
    a=$(grep "^area per lipid" runs/f6/log_dmps_$1.txt | tail -n 1 | sed 's/area per lipid: *\([0-9.]*\).*/\1/')
    n=($(python -c 'import sys; print(*[round(x*1.858/float(sys.argv[1])) for x in (5206, 3201, 1490)])' "$a"))
    r 6 fus_$1 fusion --mix DMPSZ --membrane ${n[0]} --outer ${n[1]} --inner ${n[2]} --diameter 262 --gap 1.0 --ions $2 --cation $3 --born local \
      --freeze-steps 4000 --freeze-tag 1,2,4,5 --steps 100000 --frames 100 --water-stride 400
  }
  fu CaW 0 CaW; fu NaW 0 NaW; fu Ca50 50 CaW ;;
z) # 0: base membranes without tension (DMPC gives NL for the chains c and d)
  r 0 dmpc membrane --lipids 1600 --water 200000 --barostat tension --born local --steps 100000 --frames 100 --water-stride 100
  r 0 dmpc_dmpg membrane --mix "DMPC=0.75,DMPG=0.25" --lipids 1600 --water 200000 --barostat tension --ions 150 --born local --steps 100000 --frames 100 --water-stride 100
  r 0 dmpe membrane --mix DMPE --lipids 1600 --water 200000 --barostat tension --born local --steps 100000 --frames 100 --water-stride 100 ;;
*) echo "chain a ... g, z"; exit 1 ;;
esac
echo $1 >> runs/f_chains_done.txt
