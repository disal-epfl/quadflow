"""
Fig. 5 of the paper: velocity fields of the CF drone at y = 0 from the OpenFOAM simulation, the PIV experiment and
the model, with the centerline (4).

Run from the repository root:
    python scripts/ral_2026/fig5_piv_fields.py
Configuration: quadflow_configs/ral_2026/fig5_piv_fields.yaml
Output: data/results/ral_2026/fig5_piv_fields.png
The models are trained if they are not saved in data/models yet.
"""
import os
import sys
import logging

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.experiment import run_experiment



CONFIGS_FILE = "quadflow_configs/ral_2026/fig5_piv_fields.yaml"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    run_experiment(configs_file=CONFIGS_FILE)


if __name__ == "__main__":
    main()
