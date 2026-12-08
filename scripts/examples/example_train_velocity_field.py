"""
Example: train the complete model of the paper (model_complete) on the OpenFOAM simulations of the Crazyflie
Brushless (CF-BL), the Starling (SL) and the Helipal (SD), and save it.

Run from the repository root (takes about 5 min):
    python scripts/examples/example_train_velocity_field.py
Output: data/models/examples/velocity_params_example.npz, used by example_predict_velocity_field.py
"""
import os
import sys
import logging

import numpy as np

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from quadflow_python_interface import QuadFlow
from scripts.utilities.load_data import load_configs, load_dataset_drone



DRONES = ["CrazyflieBrushless", "Starling", "Helipal"]      # drones of quadflow_configs/constants.yaml
CROSSFLOWS = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]           # training freestream speeds [m/s]
CENTERLINE_PARAMS = {"a": 0.485, "b": 0.625, "c": 1.280}    # alpha, beta, gamma of the centerline (Sec. V-A)
SAVE_PATH = "data/models/examples/velocity_params_example.npz"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # Model hyper-parameters (grid, polynomial order, scaling, ...) and drone constants of the paper
    configs, consts = load_configs(
        configs_file="quadflow_configs/ral_2026/common.yaml",
        consts_file="quadflow_configs/constants.yaml",
    )
    model = QuadFlow(configs=configs, consts=consts)

    # Training data: the velocity fields of every drone at the training freestream speeds,
    # from data/velocity_fields/<drone>/<case>/{xyz,uvw}.npy, each [N_freestream, Nx, Ny, Nz, 3]
    dataset_train = {}
    for drone in DRONES:
        data = load_dataset_drone(crossflows=CROSSFLOWS, drone_type=drone, data_types=["xyz", "uvw"])
        dataset_train[drone] = {
            "xyzs": data["xyz"],                    # positions [m]
            "uvws": data["uvw"],                    # velocities [m/s], NaN where there is no data
            "crossflows": np.array(data["wind_vels"]),
        }

    # Fit the velocity model on the grid in centerline coordinates
    model.optimize(
        dataset_train=dataset_train,
        time_record={},
        centerline_params=CENTERLINE_PARAMS,
    )
    model.save_velocity_params(SAVE_PATH, centerline_params=CENTERLINE_PARAMS)
    logging.info(f"Saved the model to {SAVE_PATH}")


if __name__ == "__main__":
    main()
