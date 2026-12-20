#!/bin/bash
# Chain geometry trial of 2026-12-18: temperature scans. The thermostat temperature (--kt, in units
# of k_B 298 K) goes down in steps and up again, each run from the last frame of the one before
# (--branch-traj, --branch-relay); the repulsions stay those of 310 K, the bonded terms of the
# variants P and PW are those of the real chain at T = 298 K * kT (tools/ris_chain.py --t T).
# usage: bash runs/run_chain_scan.sh <variant R|P|PW> <lipid> [steps per temperature]
#        LEGS="c0.9 c0.85 c0.8 c0.75 h0.8 h0.85 h0.9" SUFFIX=_f bash runs/run_chain_scan.sh PW DPPC3
#        (c: cooling, h: heating, the number is kT; SUFFIX names a second scan of the same lipid)
# Variants as in runs/run_chain_lip.sh. Create runs/chain/STOP to end after the run in progress.
set -u
MFD=${MFD:-./runs/bin/mfd_chain4.exe}
OUT=runs/chain
REFE="--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --backend gpu"
SYS="--lipids 512 --water 20480 --frames 10 --water-stride 1"
PR_A=${PR_A:-70}; PR_W=${PR_W:-210}; ET_A=${ET_A:-28}
LEGS=${LEGS:-"c0.75 c0.6 c0.45 c0.3 h0.45 h0.6 h0.75 h1.0403"}

run() {     # run NAME args...
    local name=$1; shift
    [ -f $OUT/STOP ] && { echo "STOP: skip $name"; return; }
    [ -f $OUT/$name/summary.json ] && return
    rm -rf $OUT/$name
    $MFD membrane $REFE $SYS "$@" --out $OUT/$name > $OUT/$name.log 2>&1
    grep -q "backend = CUDA" $OUT/$name.log || echo "$name: NOT on CUDA"
    grep -h "panicked\|area per lipid" $OUT/$name.log | sed "s/^/$name: /"
}

chainfile() {   # chain file for kT
    case $1 in
    1.0403) echo data/chains_bend_k_310.txt ;;
    0.95) echo data/chains_bend_k_283.txt ;;
    0.9) echo data/chains_bend_k_268.txt ;;
    0.85) echo data/chains_bend_k_253.txt ;;
    0.8) echo data/chains_bend_k_238.txt ;;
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
    P|PW) vols="Pr=89.4"; aii="Pr=$PR_A"; [ $v = PW ] && pair="--pair-aij Pr-H2O=$PR_W" ;;
    esac
    case $lipid in DPPC3) vols="$vols,Et=59.6"; aii="$aii,Et=$ET_A" ;; esac
    echo "--lipid $lipid --dt $dt --barostat tension $ktarg --chains $(chainfile $kt) --exclude 13 --type-volumes $vols --type-aii $aii --volume-rule site --box-by-volume $pair"
}

v=$1; lipid=$2; steps=${3:-20000}
tag=s_${v}_${lipid}${SUFFIX:-}
prev=$tag
relay=""
run $tag --seed 1 --steps $steps $(variant $v $lipid 1.0403)
for leg in $LEGS; do
    name=${tag}_$leg
    run $name --seed 1 --steps $steps $(variant $v $lipid ${leg:1}) --branch-traj $OUT/$prev/traj.bin --branch-step $steps --branch-seed 7 --minimize 0 $relay
    prev=$name
    relay="--branch-relay"
done
