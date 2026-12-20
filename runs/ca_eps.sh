#!/bin/bash
# Calcium with the local permittivity in the long-range sum (--eps local, merged binary): ion pairing of
# the small molecules, then the two-bilayer test of runs/ca_adh.sh.
cd /c/Projects/ccs-dpd
export MFD=runs/bin/mfd_m1.exe STEPS=60000
bash runs/run_ca.sh eps_fit_Ca_DMPN CaW DMPN 60 --eps local --pair @data/ion_pairs_ca.txt
bash runs/run_ca.sh eps_base_Ca_DMPN CaW DMPN 60 --eps local
bash runs/run_ca.sh eps_base_Na_DMPN NaW DMPN 300 --eps local
bash runs/run_ca.sh eps_fit_Ca_HAcN CaW HAcN 60 --eps local --pair @data/ion_pairs_ca.txt
echo done > runs/ca/eps_pairs_done
gap=$(python -c 'print(round(12 * 500 / (68.8 / 30.0)))')
k=eps_adh_dmps_Ca_new
[ -f runs/ca/$k/summary.json ] || $MFD osmotic --mix DMPS --lipids 500 --area 65 --gap-water $gap --water 10000 --marked 0 --ions 0 --cation CaW \
  --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --eps local --barostat tension --backend gpu \
  --steps 300000 --frames 60 --water-stride 1 --pair @data/ion_pairs_ca.txt --out runs/ca/$k > runs/ca/log_$k.txt 2>&1
echo done > runs/ca/eps_done
