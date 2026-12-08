"""
Fig. 4 of the paper: RMSE, MAG and COS of the proposed model as a function of the freestream speed for the entire
region, the near field, the far field and above the drone, for CF-BL, SL and SD (trained on all drones, LOO and
individually).

Run from the repository root:
    python scripts/ral_2026/fig4_metrics_vs_freestream.py
Configuration: quadflow_configs/ral_2026/fig4_metrics_vs_freestream.yaml
Output: data/results/ral_2026/fig4_metrics_vs_freestream.png
The models are trained if they are not saved in data/models yet.
"""
import os
import sys
import logging

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.experiment import run_experiment



CONFIGS_FILE = "quadflow_configs/ral_2026/fig4_metrics_vs_freestream.yaml"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    run_experiment(configs_file=CONFIGS_FILE)


if __name__ == "__main__":
    main()
