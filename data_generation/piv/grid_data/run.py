"""
Grid the PIV measurements of the CF drone for the model: the time average of the instantaneous PIV fields (plane y = 0)
of every case is interpolated onto the regular grid of the CF simulations.

Run from the repository root:
    python data_generation/piv/grid_data/run.py
Configuration: data_generation/piv/grid_data/params.yaml
Output (save_dir):
    <case>/xyz.npy: grid coordinates [m], (Nx, Ny, Nz, 3)
    <case>/uvw.npy: time-averaged velocity [m/s], (Nx, Ny, Nz, 3), NaN outside the measured plane and for v
    wind_fields.png: velocity fields at y = 0
"""
import os
import sys
import logging
import yaml
import numpy as np
import matplotlib.pyplot as plt

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.piv.grid_data.load_data import (
    load_instant_data,
    case_dir2wind_vel,
)
from scripts.utilities.plotting import (
    plot_field_slices,
    plot_cbar,
)
from scripts.utilities.grid_data import grid_uvws



DRONE = "CrazyfliePIV"



def main():
    # load parameters
    with open(os.path.join(os.getcwd(), "data_generation", "piv", "grid_data", "params.yaml"), "r") as f:
        params = yaml.safe_load(f)

    # Determine wind velocities for all case dirs
    wind_vels = []
    for case_dir in params[DRONE]["data"]["case_names"]:
        wind_vel = case_dir2wind_vel(
            case_dir=case_dir,
        )
        wind_vels.append(wind_vel)

    # Initialize plot
    plot_quantities = ["U", "V", "W", "mag"]
    fig, axes = plt.subplots(
        nrows=len(plot_quantities), 
        ncols=len(params[DRONE]["data"]["case_names"])+1, 
        figsize=(3*len(params[DRONE]["data"]["case_names"])+1, 3*len(plot_quantities)),  # 3 in per panel
        width_ratios=[1]*len(params[DRONE]["data"]["case_names"])+[0.05],
    )

    for i, (case_dir, wind_vel) in enumerate(zip(params[DRONE]["data"]["case_names"], wind_vels)):
        case_path = os.path.join(params[DRONE]["data"]["case_dir"], case_dir)
        save_path = os.path.join(params[DRONE]["data"]["save_dir"], case_dir)
        print(f"\nProcessing case: {case_path}")
        logging.info(f"Processing case: {case_path}")

        # Load data
        xyz, uvws = load_instant_data(
            case_path=case_path,
        ) # xyz: [Nx, Ny, Nz, 3], uvws: [Nt, Nx, Ny, Nz, 3]
        uvw_avg = np.nanmean(uvws, axis=0, dtype=np.float32)   # [Nx, Ny, Nz, 3]
        del uvws

        # grid data
        xyz_grid, uvws_grid_avg = grid_uvws(
            xyzs=xyz.reshape(1, -1, 3),
            uvws=uvw_avg.reshape(1, -1, 3),
            resolution=params[DRONE]["gridding"]["resolution"],
            x_min_max=params[DRONE]["gridding"]["x_min_max"],
            y_min_max=params[DRONE]["gridding"]["y_min_max"],
            z_min_max=params[DRONE]["gridding"]["z_min_max"],
            dist_threshold=params[DRONE]["gridding"]["dist_threshold"],
        ) # xyz: [Nx, Ny, Nz, 3], uvw_avg_grid: [1, Nx, Ny, Nz, 3]
        uvw = uvws_grid_avg[0].astype(np.float32)  # [Nx, Ny, Nz, 3]

        # Save the grid and the velocity field as .npy files
        os.makedirs(save_path, exist_ok=True)
        np.save(os.path.join(save_path, "xyz.npy"), xyz_grid.astype(np.float32))
        np.save(os.path.join(save_path, "uvw.npy"), uvw)

        # Plot wind field slices (magnitude of the measured components u and w; v is not measured)
        uvw_mag = np.sqrt(np.nansum(uvw**2, axis=-1))   # [Nx, Ny, Nz]
        plot_field_slices(
            fig=fig,
            axes=axes[:, i],
            plot_quantities=plot_quantities,
            xyz=xyz_grid,
            uvw=uvw,
            uvw_mag=uvw_mag,
            title=fr'$\mathbf{{Wind: {wind_vels[i]:.2f} m/s}}$',
            slice_normal='y',
            plot_y_label=(i==0),
        )

    # Add a single colorbar in the last axis
    for ax, plot_q in zip(axes[:, -1], plot_quantities):
        plot_cbar(
            fig=fig,
            ax=ax,
            plot_quantity=plot_q,
        )

    plt.tight_layout()
    plt.savefig(os.path.join(os.getcwd(), params[DRONE]["data"]["save_dir"], "wind_fields.png"), dpi=300)
    plt.show()


if __name__ == "__main__":
    main()