#!/usr/bin/env bash
set -euo pipefail
DATA="$(cd "$1" && pwd)"
cd "$(dirname "$0")"
if [ ! -d results ]; then echo 'Run bash run.sh first.' >&2; exit 2; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NTHREADS=1 MPLBACKEND=Agg
OUT=results/extension
if [ -e "$OUT" ]; then echo 'Use a fresh output directory.' >&2; exit 2; fi
mkdir -p "$OUT"
export DATA_127="$DATA"
python extension/newmask.py results "$OUT/remask"
python extension/adapter.py "$DATA" --root . --results results --output "$OUT/development"
python extension/adapter.py "$DATA" --root . --results results --fresh "$OUT/remask" --output "$OUT/shift"
python extension/blocked.py results "$OUT/blocked"
python extension/route.py results "$OUT/shift" "$OUT/remask" "$OUT/route"
python extension/intervals.py "$OUT/blocked" "$OUT/route"
