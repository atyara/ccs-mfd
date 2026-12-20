#!/bin/bash
cd /c/Projects/ccs-dpd
export STEPS=200000 MFD=runs/bin/mfd_ca2.exe
for s in 1 2; do
  SEED=$s bash runs/run_ca.sh fit_Ca_DMPN_s$s CaW DMPN 60 --pair @data/ion_pairs_ca.txt
  SEED=$s bash runs/run_ca.sh fit_Ca_HAcN_s$s CaW HAcN 60 --pair @data/ion_pairs_ca.txt
done
SEED=2 bash runs/run_ca.sh base_Ca_DMPN_s2 CaW DMPN 60
# dilution: the constant must not depend on the concentration
bash runs/run_ca.sh fit_Ca_DMPN_n20 CaW DMPN 20 --pair @data/ion_pairs_ca.txt
bash runs/run_ca.sh fit_Ca_DMPN_n180 CaW DMPN 180 --pair @data/ion_pairs_ca.txt
for a in 15 23.03 30 40; do
  bash runs/run_ca.sh scan_Na_DMPN_a$a NaW DMPN 300 --pair "NaW,DMPN=$a"
  bash runs/run_ca.sh scan_Na_HAcN_a$a NaW HAcN 300 --pair "NaW,HAcN=$a"
done
echo done > runs/ca/check_done
