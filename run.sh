#!/usr/bin/env bash
set -euo pipefail
DATA="$(cd "${1:?Pass the extracted data directory}" && pwd)"
cd "$(dirname "$0")"
if [ -e results ]; then echo "Use a fresh copy to avoid mixing outputs." >&2; exit 2; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p results/figures
export DATA_127="$DATA"
unset EXTRA_EXPERT SEED_OFFSET
cd src
python -B build_val.py afm_height 6
python -B build_val.py pfm_amplitude 6
python -B build_val.py topography 3
python -B build_val.py kpfm 3
python -B build_val.py stem 3
python -B fit.py
python -B blend6.py run 6
python -B blend6.py summary
python -B blend6.py figure
python -B blend6.py check
cd ..
python -B check.py results
