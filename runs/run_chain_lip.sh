#!/bin/bash
# Chain geometry trial of 2026-12-18: the lipids in the reference model and in the variants with
# chains of Pr (and Et) beads derived from the liquid alkane (temperature scans: runs/run_chain_scan.sh).
# usage: bash runs/run_chain_lip.sh <stage>      from the root of the checkout
# Variants (chain beads only; the head beads stay those of the set):
#   R   reference: Et beads of the set volume, bonds k = 4, tension-free at constant volume
#   P   Pr beads of 89.4 A^3, self-repulsion from the density of the dodecane slab (PR_A), cross
#       terms per bead volume (--volume-rule site), bonds and bending potential of the real chain
#       (data/chains_bend_k_*.txt), 1-2 and 1-3 repulsion excluded, time step 0.02, box from the
#       bead volumes (--box-by-volume), tension-free at constant volume like the reference
#       (--barostat semi with its default coupling oscillates between two boxes and does not
#       relax the area, so it is not used)
#   PW  P with the Pr-water repulsion from the tension of the dodecane / water interface (PR_W)
#   E, EW  the same with Et beads of 59.6 A^3 (ET_A, ET_W), time step 0.01; lipids DMPC2, DPPC2, DMPE2
# A run that has its summary.json is skipped; create runs/chain/STOP to end after the run in progress.
set -u
MFD=${MFD:-./runs/bin/mfd_chain4.exe}
OUT=runs/chain
REFE="--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --backend gpu"
SYS="--lipids 512 --water 20480 --frames 20 --water-stride 1"
PR_A=${PR_A:-70}; PR_W=${PR_W:-210}; ET_A=${ET_A:-28}; ET_W=${ET_W:-113}
mkdir -p $OUT

run() {     # run NAME args...
    local name=$1; shift
    [ -f $OUT/STOP ] && { echo "STOP: skip $name"; return; }
    [ -f $OUT/$name/summary.json ] && return
    $MFD membrane $REFE $SYS "$@" --out $OUT/$name > $OUT/$name.log 2>&1
    grep -q "backend = CUDA" $OUT/$name.log || echo "$name: NOT on CUDA"
    grep -h "panicked\|area per lipid" $OUT/$name.log | sed "s/^/$name: /"
}

chainfile() {   # chain file for kT
    case $1 in
    1.0403) echo data/chains_bend_k_310.txt ;;
    0.9) echo data/chains_bend_k_268.txt ;;
    0.75) echo data/chains_bend_k_224.txt ;;
    0.6) echo data/chains_bend_k_179.txt ;;
    0.45) echo data/chains_bend_k_134.txt ;;
    0.3) echo data/chains_bend_k_89.txt ;;
    esac
}

variant() {     # variant V LIPID KT -> arguments of the model
    local v=$1 lipid=$2 kt=$3 vols aii pair="" ktarg="--kt $3" dt=0.02
    [ $kt = 1.0403 ] && ktarg=""        # 310 K is the temperature of the set
    case $v in
    R) echo "--lipid $lipid --barostat tension $ktarg"; return ;;
    P|PW) vols="Pr=89.4"; aii="Pr=$PR_A"; [ $v = PW ] && pair="--pair-aij Pr-H2O=$PR_W"
        case $lipid in DPPC3) vols="$vols,Et=59.6"; aii="$aii,Et=$ET_A" ;; esac ;;
    E|EW) vols="Et=59.6"; aii="Et=$ET_A"; dt=0.01; [ $v = EW ] && pair="--pair-aij Et-H2O=$ET_W" ;;
    esac
    echo "--lipid $lipid --dt $dt --barostat tension $ktarg --chains $(chainfile $kt) --exclude 13 --type-volumes $vols --type-aii $aii --volume-rule site --box-by-volume $pair"
}

case ${1:-} in
ref)    # reference model: second seed, the other lipids, the other barostat
    run a0_s2 --seed 2 --steps 20000 $(variant R DMPC 1.0403)
    run r_dppc2 --seed 1 --steps 20000 $(variant R DPPC2 1.0403)
    run r_dppc2_s2 --seed 2 --steps 20000 $(variant R DPPC2 1.0403)
    run r_dppc --seed 1 --steps 20000 $(variant R DPPC 1.0403)
    run r_dmpe --seed 1 --steps 20000 $(variant R DMPE 1.0403)
    run r_dmpe_s2 --seed 2 --steps 20000 $(variant R DMPE 1.0403)
    ;;
lip)    # lip V SEEDS LIPID...: e.g. lip PW "1 2" DMPC3 DPPC3 DMPE3
    v=$2; seeds=$3; shift 3
    case $v in E|EW) steps=80000 ;; *) steps=40000 ;; esac
    for l in "$@"; do
        for s in $seeds; do
            run ${v}_${l}_s$s --seed $s --steps $steps $(variant $v $l 1.0403)
        done
    done
    ;;
*)
    echo "unknown stage '${1:-}'"
    ;;
esac
