"""
Example: predict the velocity field around the Crazyflie Brushless (CF-BL) at a freestream speed that was not used for
training (1.5 m/s) with the model trained by example_train_velocity_field.py, and compare it with OpenFOAM.

Run from the repository root:
    python scripts/examples/example_predict_velocity_field.py
Output: the RMSE in the terminal and data/results/examples/example_predict_velocity_field.png
(velocity magnitude at y = 0 of OpenFOAM and the model)
To use the model of the paper instead, set MODEL_PATH = "data/models/velocity_params.npz".
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from quadflow_python_interface import QuadFlow
from scripts.utilities.load_data import load_configs, load_dataset_drone



MODEL_PATH = "data/models/examples/velocity_params_example.npz"
DRONE = "CrazyflieBrushless"    # any drone of quadflow_configs/constants.yaml
CROSSFLOW = 1.5                 # freestream speed [m/s]
SAVE_PATH = "data/results/examples/example_predict_velocity_field.png"


def main():
    # Model hyper-parameters and drone constants of the paper, and the trained model
    configs, consts = load_configs(
        configs_file="quadflow_configs/ral_2026/common.yaml",
        consts_file="quadflow_configs/constants.yaml",
    )
    model = QuadFlow(configs=configs, consts=consts)
    velocity_params = model.load_velocity_params(MODEL_PATH)
    a, b, c = np.load(MODEL_PATH)["centerline_abc"]     # centerline parameters the model was trained with

    # Positions at which to predict: here the grid of the OpenFOAM simulation, [1, Nx, Ny, Nz, 3] in m, relative to
    # the drone's center (x: flight direction, z: up; the freestream blows in -x)
    data = load_dataset_drone(crossflows=[CROSSFLOW], drone_type=DRONE, data_types=["xyz", "uvw"])
    xyzs, uvws_openfoam = data["xyz"], data["uvw"]

    uvws_pred, _ = model.predict(
        xyzs=xyzs,
        crossflows=np.array([CROSSFLOW]),
        rs_velocity_params=velocity_params,
        drone_type=DRONE,
        time_record={},
        centerline_params={"a": a, "b": b, "c": c},
    ) # [1, Nx, Ny, Nz, 3] in m/s

    # Error of the velocity vector where OpenFOAM has data
    error = np.linalg.norm(uvws_pred - uvws_openfoam, axis=-1)
    print(f"{DRONE} at {CROSSFLOW} m/s: RMSE = {np.sqrt(np.nanmean(error**2)):.3f} m/s")

    # Velocity magnitude in the plane y = 0
    iy = np.argmin(np.abs(xyzs[0, 0, :, 0, 1]))
    x, z = xyzs[0, :, iy, :, 0], xyzs[0, :, iy, :, 2]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, uvws, title in zip(axs, [uvws_openfoam, uvws_pred], ["OpenFOAM", "QuadFlow"]):
        mesh = ax.pcolormesh(x, z, np.linalg.norm(uvws[0, :, iy], axis=-1), vmin=0, vmax=4, cmap="viridis")
        ax.set(title=title, xlabel="x [m]", aspect="equal")
    axs[0].set_ylabel("z [m]")
    fig.colorbar(mesh, ax=axs, label="|U| [m/s]")
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    fig.savefig(SAVE_PATH, dpi=150)
    print(f"Saved {SAVE_PATH}")


if __name__ == "__main__":
    main()
