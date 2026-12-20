#!/bin/bash
# Analysis and snapshots of the finished runs of the final pass (runs/f1 ... runs/f6); can be repeated.
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
an() { # analysis, run folders...
  local a=$1; shift
  for r in "$@"; do
    [ -f "$r/summary.json" ] || continue
    [ -f "$r/x.json" ] && [ "$r/x.json" -nt "$r/summary.json" ] && continue
    python tools/x_analysis.py "$a" "$r" 2>&1 | tail -n 1 | cut -c1-260
  done
}
an soap runs/f1/ol_random_f* runs/f1/ol_sheet_f*
an imbalance runs/f2/imb_* runs/f2/noborn_*
an peptide runs/f3/pex_*
an sheet runs/f4/*_r* runs/f4/*_water
an drop runs/f5/drop_*
an dock runs/f6/fus_*
X_PASS=f X_OUT=viz_f/data python tools/x_snaps.py "$@"
