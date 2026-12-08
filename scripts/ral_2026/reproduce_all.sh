#!/bin/bash
# Reproduce all results of the RAL 2026 paper (see README.md, "Reproducing the paper"), from the repository root:
#     bash scripts/ral_2026/reproduce_all.sh               # results of the paper
#     bash scripts/ral_2026/reproduce_all.sh --supplementary  # also the supplementary results
# The scripts train the models they need if they are not saved in data/models yet. Table IV (run times) is measured
# last, on an otherwise idle machine.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MPLBACKEND=Agg

run() {
    echo "=== $(date +%T) $1"
    python "scripts/ral_2026/$1"
}

run table1_quadcopters.py
run fig3_tilt.py
run sec5a_fit_centerline.py
run table2_openfoam.py
run fig4_metrics_vs_freestream.py
run table3_piv.py
run fig5_piv_fields.py
run sec5a3_eckert_comparison.py
run sec5d2_pitch_validation.py
run sec5d1_cross_validation.py
if [ "${1:-}" = "--supplementary" ]; then
    run supplementary/openfoam_fields.py
    run supplementary/region_tables.py
    run supplementary/cross_validation.py
fi
run table4_runtime_memory.py
echo "=== $(date +%T) done: data/results/ral_2026"
