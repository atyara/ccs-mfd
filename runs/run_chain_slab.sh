#!/bin/bash
# Chain geometry trial of 2026-12-18: dodecane slabs in water, for the interfacial tension and the
# density of the chain liquid in each variant (tools/slab_tension.py). No barostat.
# usage: bash runs/run_chain_slab.sh      from the root of the checkout
set -u
MFD=${MFD:-./runs/bin/mfd_chain2.exe}
OUT=runs/chain
REF="--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --backend gpu --seed 1 --frames 10 --water-stride 1 --ptensor-every 10"
BEND="--chains data/chains_bend_310.txt --exclude 13"
mkdir -p $OUT

slab() {    # slab NAME args...
    local name=$1; shift
    [ -f $OUT/$name/summary.json ] && return
    $MFD membrane $REF "$@" --out $OUT/$name > $OUT/$name.log 2>&1
    grep -q "backend = CUDA" $OUT/$name.log || echo "$name: NOT on CUDA"
    grep -h "panicked" $OUT/$name.log | sed "s/^/$name: /"
}

# the same volume of oil in every decomposition: 1200 dodecane molecules
slab g_et --lipid C12 --lipids 1200 --water 12000 --steps 20000
slab g_et_ris --lipid C12 --lipids 1200 --water 12000 --steps 20000 --chains data/chains_ris_310.txt
slab g_et_bend --lipid C12 --lipids 1200 --water 12000 --steps 80000 --dt 0.01 $BEND
slab g_pr --lipid C12P --lipids 1200 --water 12000 --steps 20000 $BEND
slab g_bu --lipid C12B --lipids 1200 --water 12000 --steps 20000 $BEND
slab g_et_bend_v --lipid C12 --lipids 1200 --water 12000 --steps 80000 --dt 0.01 $BEND --type-volumes Et=59.6 --volume-rule site --box-by-volume
slab g_pr_k --lipid C12P --lipids 1200 --water 12000 --steps 20000 $BEND --type-volumes Pr=89.4 --box-by-volume
slab g_bu_k --lipid C12B --lipids 1200 --water 12000 --steps 20000 $BEND --type-volumes Bu=119.2 --box-by-volume
slab g_pr_v --lipid C12P --lipids 1200 --water 12000 --steps 20000 $BEND --type-volumes Pr=89.4 --volume-rule site --box-by-volume
slab g_bu_v --lipid C12B --lipids 1200 --water 12000 --steps 20000 $BEND --type-volumes Bu=119.2 --volume-rule site --box-by-volume
python tools/slab_tension.py $OUT/g_et $OUT/g_et_ris $OUT/g_et_bend $OUT/g_pr $OUT/g_bu $OUT/g_et_bend_v $OUT/g_pr_k $OUT/g_bu_k $OUT/g_pr_v $OUT/g_bu_v
