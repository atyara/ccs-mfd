#!/bin/bash
# Chain geometry trial of 2026-12-18: runs under runs/chain/ (see tools/chain_order.py for the analysis).
# usage: bash runs/run_chain.sh <stage>      from the root of the checkout
# A run that has its summary.json is skipped. Never kill mfd: remove runs/chain/STOP to go on,
# create it to let the script end after the run in progress.
set -u
MFD=${MFD:-./runs/bin/mfd_chain2.exe}
OUT=runs/chain
REF="--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --barostat tension --backend gpu"
SYS="--lipids 512 --water 20480 --frames 20 --water-stride 1"
VOL="Et=59.6,Pr=89.4,Bu=119.2,MeAc=96.6,DMPN=96.6,TriMeNP=96.6,TriMeNH2P=96.6,MeNH2P=68.8"
mkdir -p $OUT

run() {     # run NAME args...
    local name=$1; shift
    [ -f $OUT/STOP ] && { echo "STOP: skip $name"; return; }
    [ -f $OUT/$name/summary.json ] && return
    $MFD membrane $REF $SYS "$@" --out $OUT/$name > $OUT/$name.log 2>&1
    grep -q "backend = CUDA" $OUT/$name.log || echo "$name: NOT on CUDA"
    grep -h "panicked\|area per lipid" $OUT/$name.log | sed "s/^/$name: /"
}

kt() {      # short stability test: kT of the first and last rows of observables.csv
    local name=$1; shift
    $MFD membrane $REF --lipids 128 --water 5000 --frames 2 --water-stride 50 --seed 1 "$@" --out $OUT/$name > $OUT/$name.log 2>&1
    python -c "
import sys, numpy as np
o = np.genfromtxt('$OUT/$name/observables.csv', delimiter=',', names=True)
print('$name', 'kT', ' '.join('%.3f' % x for x in o['kT'][[0, 1, 2, len(o) // 2, -1]]), 'max %.3f' % o['kT'].max(), 'u_bond %.0f' % o['u_bond'][-1])"
}

BEND="--chains data/chains_bend_310.txt --exclude 13"
case ${1:-} in
kt)
    kt t_base --steps 2000
    kt t_ris --steps 2000 --chains data/chains_ris_310.txt
    kt t_ex12 --steps 2000 --chains data/chains_bond_310.txt --exclude 12
    kt t_spr --steps 2000 --chains data/chains_spring_310.txt --exclude 13
    kt t_bend --steps 2000 $BEND
    kt t_bend02 --steps 4000 --dt 0.02 $BEND
    kt t_bend01 --steps 4000 --dt 0.01 $BEND
    kt t_pr --steps 2000 --lipid DMPC3 $BEND
    kt t_bu --steps 2000 --lipid DMPC4 $BEND
    ;;
kt2)
    kt t_s05 --steps 2000 --chains data/chains_bend_s05_310.txt --exclude 13
    kt t_s05b --steps 4000 --dt 0.02 --chains data/chains_bend_s05_310.txt --exclude 13
    ;;
h1)     # DMPC with Et chains at 310 K: reference, the trial of the paper, excluded pairs, bending potential
    S="--seed 1 --steps 20000"
    run a0 $S
    run a1 $S --chains data/chains_ris_310.txt
    run h1a $S --chains data/chains_bond_310.txt --exclude 12
    run h1b $S --chains data/chains_spring_310.txt --exclude 13
    run h3s --seed 1 --steps 40000 --dt 0.02 --chains data/chains_bend_s05_310.txt --exclude 13
    run h3e --seed 1 --steps 60000 --dt 0.01 $BEND
    ;;
h2)     # chains of Pr and Bu beads: beads of the set volume, with real volumes (both cross-term rules)
    S="--seed 1 --steps 20000"
    VH="MeAc=96.6,DMPN=96.6"
    run p3a $S --lipid DMPC3 $BEND
    run b4a $S --lipid DMPC4 $BEND
    run p3k $S --lipid DMPC3 $BEND --type-volumes Pr=89.4,$VH,TriMeNP=96.6 --box-by-volume
    run b4k $S --lipid DMPC4 $BEND --type-volumes Bu=119.2,$VH,TriMeNP=96.6 --box-by-volume
    run p3v $S --lipid DMPC3 $BEND --type-volumes Pr=89.4,$VH,TriMeNP=96.6 --box-by-volume --volume-rule site
    run b4v $S --lipid DMPC4 $BEND --type-volumes Bu=119.2,$VH,TriMeNP=96.6 --box-by-volume --volume-rule site
    run e2v --seed 1 --steps 60000 --dt 0.01 $BEND --type-volumes Et=59.6,$VH,TriMeNH2P=96.6 --box-by-volume --volume-rule site
    run e2k --seed 1 --steps 60000 --dt 0.01 $BEND --type-volumes Et=59.6,$VH,TriMeNH2P=96.6 --box-by-volume
    ;;
*)
    echo "unknown stage '${1:-}'"
    ;;
esac
