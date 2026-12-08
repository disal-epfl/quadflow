"""
Table II of the paper: the models compared with the OpenFOAM test data of CF-BL, SL and SD (RMSE, MAG and COS over the
3D domain, averaged over the test freestream speeds and the drones).

Run from the repository root:
    python scripts/ral_2026/table2_openfoam.py
Configuration: quadflow_configs/ral_2026/table2_openfoam.yaml
Output: data/results/ral_2026/table2_openfoam.txt (LaTeX) and .pdf
The models are trained if they are not saved in data/models yet.
"""
import os
import sys
import logging

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.experiment import run_experiment
from scripts.ral_2026.utilities.latex_table import create_latex_table



CONFIGS_FILE = "quadflow_configs/ral_2026/table2_openfoam.yaml"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    run_experiment(
        configs_file=CONFIGS_FILE,
        create_tables=create_latex_table,
    )


if __name__ == "__main__":
    main()
