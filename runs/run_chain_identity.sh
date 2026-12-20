#!/bin/bash
# Chain geometry trial of 2026-12-18: without the new options the engine gives the output of the
# binary built from the unchanged sources (runs/bin/mfd_chain0.exe), bit for bit. Checked where a
# run repeats itself bit for bit: GPU without electrostatics, CPU with Ewald sum and Born term
# (the GPU run with the Ewald sum differs from its own repetition, in the old binary as well).
# usage: bash runs/run_chain_identity.sh [new binary]
set -u
OLD=./runs/bin/mfd_chain0.exe
NEW=${1:-./runs/bin/mfd_chain4.exe}
OUT=runs/chain/identity
rm -rf $OUT
mkdir -p $OUT
C="membrane --lipids 128 --water 6000 --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --barostat tension --seed 1 --steps 600 --frames 3 --water-stride 20"
i=0
for bin in $OLD $NEW; do
    $bin $C --backend gpu --out $OUT/gpu$i > $OUT/gpu$i.log 2>&1
    $bin $C --backend gpu --chains data/chains_ris_310.txt --out $OUT/gpuc$i > $OUT/gpuc$i.log 2>&1
    $bin $C --backend gpu --chains data/chains_ris_310.txt --type-volumes Et=59.6,MeAc=96.6,DMPN=96.6,TriMeNH2P=96.6 --out $OUT/gpuv$i > $OUT/gpuv$i.log 2>&1
    $bin $C --backend cpu --elec ewald --born local --out $OUT/cpu$i > $OUT/cpu$i.log 2>&1
    i=1
done
for k in gpu gpuc gpuv cpu; do
    for f in observables.csv membrane.csv profiles.csv final.bin traj.bin; do
        cmp -s $OUT/${k}0/$f $OUT/${k}1/$f && echo "$k $f identical" || echo "$k $f DIFFERS"
    done
done
grep -o "backend = [A-Za-z]*" $OUT/gpu1.log $OUT/cpu1.log
