#!/bin/bash
# reduced check chain (the card is shared): second seed for acetate, two dilutions, two sodium points
cd /c/Projects/ccs-dpd
export STEPS=200000 MFD=runs/bin/mfd_ca2.exe
until [ -f runs/ca/fit_Ca_DMPN_s2/summary.json ]; do sleep 20; done
SEED=2 bash runs/run_ca.sh fit_Ca_HAcN_s2 CaW HAcN 60 --pair @data/ion_pairs_ca.txt
bash runs/run_ca.sh fit_Ca_DMPN_n20 CaW DMPN 20 --pair @data/ion_pairs_ca.txt
bash runs/run_ca.sh fit_Ca_DMPN_n180 CaW DMPN 180 --pair @data/ion_pairs_ca.txt
bash runs/run_ca.sh scan_Na_DMPN_a30 NaW DMPN 300 --pair "NaW,DMPN=30"
bash runs/run_ca.sh scan_Na_DMPN_a40 NaW DMPN 300 --pair "NaW,DMPN=40"
echo done > runs/ca/check_done
