#!/bin/bash
# One run of the reference model (AA_C08, Ewald sum, Born term) into runs/eps/<key>, log beside it.
# usage: runs/eps/run.sh <key> <subcommand> [options ...]
#   MFD   engine binary (default runs/bin/mfd_eps2.exe)
# A run whose summary.json exists is skipped.
set -eo pipefail
cd -- "$(dirname -- "$0")/../.."
if [[ $OSTYPE == msys* && -n $CUDA_PATH ]]; then export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"; fi
B=${MFD:-runs/bin/mfd_eps2.exe}
k=$1; shift
[ -f runs/eps/$k/summary.json ] || "$B" "$@" --set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local --out runs/eps/$k > runs/eps/log_$k.txt 2>&1
