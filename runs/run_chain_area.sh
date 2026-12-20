#!/bin/bash
# Chain geometry trial of 2026-12-18: DMPC in the variant PW (see runs/run_chain_lip.sh) at given
# areas per lipid, without barostat (--lipid-area, --ptensor-every): tension of the membrane
# L_z (P_zz - P_lat) and chain order as functions of the area; area modulus from the slope.
# usage: bash runs/run_chain_area.sh <lipid> area1 area2 ...      (tools/chain_order.py for the order)
set -u
MFD=${MFD:-./runs/bin/mfd_chain4.exe}
OUT=runs/chain
REFE="--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --backend gpu"
PR_A=${PR_A:-70}; PR_W=${PR_W:-210}; ET_A=${ET_A:-28}
lipid=$1; shift
vols="Pr=89.4"; aii="Pr=$PR_A"
case $lipid in DPPC3) vols="$vols,Et=59.6"; aii="$aii,Et=$ET_A" ;; esac
for area in "$@"; do
    name=f_PW_${lipid}_$area
    if [ ! -f $OUT/$name/summary.json ]; then
        $MFD membrane $REFE --lipids 288 --water 11520 --frames 20 --water-stride 1 --seed 1 --steps 30000 --lipid $lipid --dt 0.02 \
            --chains data/chains_bend_k_310.txt --exclude 13 --type-volumes $vols --type-aii $aii --volume-rule site --box-by-volume \
            --pair-aij Pr-H2O=$PR_W --lipid-area $area --ptensor-every 10 --out $OUT/$name > $OUT/$name.log 2>&1
    fi
    python -c "
import numpy as np, json
o = np.genfromtxt('$OUT/$name/observables.csv', delimiter=',', names=True)
o = o[len(o) // 3:]
rc = json.load(open('$OUT/$name/meta.json'))['rc_angstrom']
g = o['lz'] * (o['p_zz'] - o['p_lat'])
conv = 1.380649e-23 * 298.0 / (rc * 1e-10) ** 2 * 1e3
b = [x.mean() for x in np.array_split(g, 5)]
print('$name  tension %7.2f +- %.2f mN/m   pressure %.2f  kT %.3f' % (g.mean() * conv, np.std(b) / 2 * conv, o['pressure'].mean(), o['kT'].mean()))"
done
