#!/bin/bash
# Chain geometry trial of 2026-12-18: dodecane slabs in water at the pressure of water of density 3
# (isotropic barostat, p0 = 24.05), bonds with the stiffness of the real chain (time step 0.02).
# Two calibrations on the liquid alkane, none on a membrane:
#   --type-aii   self-repulsion of the chain bead from the volume per carbon in the slab
#   --pair-aij   chain-water repulsion from the tension of the interface (dodecane / water: about
#                51 mN/m at 310 K); a trial to find the cause, it leaves the particle set
# usage: bash runs/run_chain_cal3.sh <stage>     (tools/slab_tension.py prints the results)
set -u
MFD=${MFD:-./runs/bin/mfd_chain4.exe}
OUT=runs/chain
REF="--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --backend gpu --seed 1 --frames 10 --water-stride 1 --barostat iso --p0 24.05"
BENDK="--chains data/chains_bend_k_310.txt --exclude 13"
names=""
slab() {    # slab NAME args...
    local name=$1; shift
    names="$names $OUT/$name"
    [ -f $OUT/$name/summary.json ] && return
    $MFD membrane $REF --lipids 1200 --water 12000 "$@" --out $OUT/$name > $OUT/$name.log 2>&1
    grep -h "panicked" $OUT/$name.log | sed "s/^/$name: /"
}
PR="--lipid C12P --steps 40000 --dt 0.02 $BENDK --type-volumes Pr=89.4 --volume-rule site --box-by-volume"
BU="--lipid C12B --steps 40000 --dt 0.02 $BENDK --type-volumes Bu=119.2 --volume-rule site --box-by-volume"
ET="--lipid C12 --steps 80000 --dt 0.01 $BENDK --type-volumes Et=59.6 --volume-rule site --box-by-volume"
case ${1:-} in
pr)
    for a in 80 92 104; do slab k_pr_$a $PR --type-aii Pr=$a; done
    for w in 100 130 160; do slab k_pr_92_w$w $PR --type-aii Pr=92 --pair-aij Pr-H2O=$w; done
    ;;
bu)
    for a in 150 190; do slab k_bu_$a $BU --type-aii Bu=$a; done
    for w in 140 180 220; do slab k_bu_190_w$w $BU --type-aii Bu=190 --pair-aij Bu-H2O=$w; done
    ;;
et)
    for a in 30 36; do slab k_et_$a $ET --type-aii Et=$a; done
    ;;
pr2)    # second round, values from the first
    shift
    for x in "$@"; do slab k_pr_${x/:/_w} $PR --type-aii Pr=${x%%:*} --pair-aij Pr-H2O=${x##*:}; done
    ;;
bu2)
    shift
    for x in "$@"; do slab k_bu_${x/:/_w} $BU --type-aii Bu=${x%%:*} --pair-aij Bu-H2O=${x##*:}; done
    ;;
et2)
    shift
    for x in "$@"; do slab k_et_${x/:/_w} $ET --type-aii Et=${x%%:*} --pair-aij Et-H2O=${x##*:}; done
    ;;
ref2)   # the reference model (Et beads of the set volume, k = 4) with another Et-water repulsion
    shift
    for w in "$@"; do slab k_ref_w$w --lipid C12 --steps 20000 --pair-aij Et-H2O=$w; done
    ;;
esac
python tools/slab_tension.py $names
