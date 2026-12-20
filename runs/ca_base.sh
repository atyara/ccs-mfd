#!/bin/bash
# baseline (set AA_C08 as it is) and a scan of the cation-anion repulsion, 298 K
cd /c/Projects/ccs-dpd
export STEPS=200000
bash runs/run_ca.sh base_Ca_DMPN CaW DMPN 60
bash runs/run_ca.sh base_Ca_HAcN CaW HAcN 60
bash runs/run_ca.sh base_Na_DMPN NaW DMPN 300
bash runs/run_ca.sh base_Na_HAcN NaW HAcN 300
for a in 5 0 -5 -10 -15; do bash runs/run_ca.sh scan_Ca_DMPN_a$a CaW DMPN 60 --pair "CaW,DMPN=$a"; done
for a in 0 -5 -10 -15; do bash runs/run_ca.sh scan_Ca_HAcN_a$a CaW HAcN 60 --pair "CaW,HAcN=$a"; done
echo done > runs/ca/base_done
