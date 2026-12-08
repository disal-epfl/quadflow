"""
Velocity fields at y = 0 of CF-BL, SL and SD from OpenFOAM and every model of Table II (not in the paper).

Run from the repository root:
    python scripts/ral_2026/supplementary/openfoam_fields.py
Configuration: quadflow_configs/ral_2026/supplementary/openfoam_fields.yaml
Output: data/results/ral_2026/supplementary/openfoam_fields_<drone>.png
The models are trained if they are not saved in data/models yet.
"""
import os
import sys
import logging

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.experiment import run_experiment



CONFIGS_FILE = "quadflow_configs/ral_2026/supplementary/openfoam_fields.yaml"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    run_experiment(configs_file=CONFIGS_FILE)


if __name__ == "__main__":
    main()
