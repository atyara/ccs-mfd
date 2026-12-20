#!/bin/bash
# Chain geometry trial of 2026-12-18: self-repulsion of the chain beads from the density of the
# chain liquid. Dodecane slabs in water at the pressure of water of density 3 (isotropic barostat,
# p0 = 3 kT + 0.101 * 23.03 * 9 = 24.05) with --type-aii; tools/slab_tension.py gives the volume
# per carbon in the slab. Target: the fragment volume of --type-volumes (29.8 A^3 per carbon).
# usage: bash runs/run_chain_cal2.sh <tag> <lipid> <unit> <volume> <steps> <dt> a1 a2 ...
set -u
MFD=${MFD:-./runs/bin/mfd_chain3.exe}
OUT=runs/chain
REF="--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --backend gpu --seed 1 --frames 10 --water-stride 1 --barostat iso --p0 24.05"
BEND="--chains data/chains_bend_310.txt --exclude 13"
tag=$1; lipid=$2; unit=$3; vol=$4; steps=$5; dt=$6; shift 6
names=""
for a in "$@"; do
    name=d_${tag}_$a
    names="$names $OUT/$name"
    [ -f $OUT/$name/summary.json ] && continue
    if [ "$a" = "ref" ]; then       # the reference model: beads of the set volume, k = 4
        $MFD membrane $REF --lipid $lipid --lipids 1200 --water 12000 --steps $steps --dt $dt --out $OUT/$name > $OUT/$name.log 2>&1
    else
        $MFD membrane $REF --lipid $lipid --lipids 1200 --water 12000 --steps $steps --dt $dt $BEND --type-volumes $unit=$vol --type-aii $unit=$a --volume-rule site --box-by-volume --out $OUT/$name > $OUT/$name.log 2>&1
    fi
    grep -h "panicked" $OUT/$name.log | sed "s/^/$name: /"
done
python tools/slab_tension.py $names
