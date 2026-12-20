#!/bin/bash
# Thesis 6.1.3 (micelle formation: 1200..400 lipids, 2e5 water, 20000 steps) and
# 6.1.4 (vesicle formation: 1800 lipids, 3e5 water, random / brick start, 2e5 steps)
# for DMPC, ER, mitochondrial and plasma membranes.
cd /c/Projects/ccs-dpd
BIN=runs/bin/mfd_mix.exe
for kind in DMPC ER Mito Plasma; do
  k=$(echo $kind | tr A-Z a-z)
  for n in 1200 1000 800 600 400; do
    $BIN membrane --mix $kind --lipids $n --water 200000 --steps 20000 --frames 100 --out runs/mic_${k}_$n > runs/log_mic_${k}_$n.txt 2>&1
    python tools/morph_analysis.py runs/mic_${k}_$n >> runs/log_mic_${k}_$n.txt 2>&1
  done
done
for kind in DMPC Mito ER Plasma; do
  k=$(echo $kind | tr A-Z a-z)
  for start in random brick; do
    $BIN vesicle --mix $kind --lipids 1800 --water 300000 --start $start --steps 200000 --frames 200 --water-stride 50 --out runs/ves_${k}_$start > runs/log_ves_${k}_$start.txt 2>&1
    python tools/morph_analysis.py runs/ves_${k}_$start >> runs/log_ves_${k}_$start.txt 2>&1
  done
done
echo done > runs/morph_done.txt
