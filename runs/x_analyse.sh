#!/bin/bash
# analysis (tools/x_analysis.py) of every finished run of runs/x1 ... x6 that has no x.json yet, then the films
cd /c/Projects/ccs-dpd
todo() { for d in "$@"; do [ -f $d/summary.json ] && [ ! -f $d/x.json ] && echo $d; done; }
a() { cmd=$1; shift; r=$(todo "$@"); [ -n "$r" ] && python tools/x_analysis.py $cmd $r 2>&1 | grep -v Warning; }
a soap runs/x1/ol_* runs/x4/c12eo6_water
a imbalance runs/x2/imb_* runs/x2/noborn_*
a peptide runs/x3/pex_*
a sheet runs/x4/lmpc_r* runs/x4/oln_r* runs/x4/c12e6_r* runs/x4/c12eo6_r* runs/x4/lmpc_water
a drop runs/x5/drop_*
a dock runs/x6/fus_*
python tools/x_snaps.py
