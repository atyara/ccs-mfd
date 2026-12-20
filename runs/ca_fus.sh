#!/bin/bash
# The calcium experiment of the paper (DMPSZ vesicle under a DMPSZ membrane, runs/f6/fus_CaW) with the calcium
# pair values; lipid numbers from the area of runs/ca/mem_dmpsz_Ca_new as in runs/run_f.sh chain g
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_ca2.exe
until [ -f runs/ca/mem_done ]; do sleep 30; done
a=$(grep "^area per lipid" runs/ca/log_mem_dmpsz_Ca_new.txt | tail -n 1 | sed 's/area per lipid: *\([0-9.]*\).*/\1/')
n=($(python -c 'import sys; print(*[round(x*1.858/float(sys.argv[1])) for x in (5206, 3201, 1490)])' "$a"))
[ -f runs/ca/fus_dmpsz_Ca_new/summary.json ] || $B fusion --mix DMPSZ --membrane ${n[0]} --outer ${n[1]} --inner ${n[2]} --diameter 262 --gap 1.0 --ions 0 --cation CaW \
  --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --pair @data/ion_pairs_ca.txt \
  --freeze-steps 4000 --freeze-tag 1,2,4,5 --steps 100000 --frames 100 --water-stride 400 --out runs/ca/fus_dmpsz_Ca_new > runs/ca/log_fus_dmpsz_Ca_new.txt 2>&1
python tools/x_analysis.py dock runs/ca/fus_dmpsz_Ca_new >> runs/ca/log_fus_dmpsz_Ca_new.txt 2>&1
echo done > runs/ca/fus_done
