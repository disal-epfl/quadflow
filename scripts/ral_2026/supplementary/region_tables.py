"""
Table II per drone, and Tables II and III per region: near field, far field and above the drone (not in the paper).

Run from the repository root:
    python scripts/ral_2026/supplementary/region_tables.py
Configuration: quadflow_configs/ral_2026/supplementary/region_tables.yaml
Output: data/results/ral_2026/supplementary/table2_openfoam_drones, table2_openfoam_regions and table3_piv_regions
(.txt and .pdf)
The models are trained if they are not saved in data/models yet.
"""
import os
import sys
import logging

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.experiment import run_experiment
from scripts.ral_2026.utilities.latex_table import create_latex_table



CONFIGS_FILE = "quadflow_configs/ral_2026/supplementary/region_tables.yaml"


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
