"""
Grid the OpenFOAM simulations of all drones (DRONE_TYPES) for the model: the velocity field of the last saved time
step of every case is rotated by the measured pitch angle of the drone and interpolated onto a regular grid.

Run from the repository root:
    python data_generation/openfoam/grid_data/run.py
Configuration: data_generation/openfoam/grid_data/params.yaml
Output (save_dir of every drone type, e.g. data/velocity_fields/Crazyflie):
    <case>/xyz.npy: grid coordinates [m], (Nx, Ny, Nz, 3)
    <case>/uvw.npy: velocity [m/s], (Nx, Ny, Nz, 3), NaN where no mesh point is within dist_threshold
    (<case>: Crosswind_XXX or Hovering_000 after the wind velocity, e.g. Crosswind_const_thrust_050 -> Crosswind_050)
    wind_fields.png: velocity fields at y = 0
"""
import os
import sys
import yaml
import numpy as np
import matplotlib.pyplot as plt

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.openfoam.grid_data.load_data import (
    load_vtk_data,
    case_dir2wind_vel,
    wind_vel2case_dir,
)
from scripts.utilities.grid_data import grid_uvws
from scripts.utilities.rotate_data import rotate_data
from scripts.utilities.plotting import (
    plot_field_slices,
    plot_cbar,
)
from data_generation.drone_characterization.utilities.load_constants import load_constants
from data_generation.drone_characterization.fit.fit_wind import FitWind
from data_generation.drone_characterization.fit.fit_tilt import FitTilt



# Simulations to grid (entries of params.yaml): the four drones (Table II-IV, Fig. 4-5) and the CF with constant thrust
# and without pitch (Sec. V-D.2)
DRONE_TYPES = [
    "Crazyflie",
    "CrazyflieBrushless",
    "Starling",
    "Helipal",
    "Crazyflie_const_thrust",
    "Crazyflie_no_tilt",
]

# Drone of the measured pitch angle by which the simulations are rotated (None: no rotation)
TILT_DRONES = {
    "Crazyflie": "Crazyflie",
    "Crazyflie_const_thrust": "Crazyflie",
    "Crazyflie_no_tilt": None,
    "CrazyflieBrushless": "CrazyflieBrushless",
    "Starling": "Starling",
    "Helipal": "Helipal",
}



def grid_drone_type(
    drone_type: str,
    params: dict,
) -> None:
    """
    Grid all cases of one simulation set and plot their velocity fields at y = 0.
    Args:
        drone_type: entry of params.yaml, e.g. "Crazyflie"
        params: parameters of the entry (data: case_dir, case_names, save_dir; gridding)
    """
    if drone_type not in TILT_DRONES:
        raise ValueError(f"Unsupported drone type: {drone_type}. Supported types are {list(TILT_DRONES)}.")
    case_names = params["data"]["case_names"]
    save_dir = os.path.join(os.getcwd(), params["data"]["save_dir"])

    # Fit of the pitch angle over the wind velocity
    fit_tilt_cross = None
    if TILT_DRONES[drone_type] is not None:
        general = load_constants("general")
        tilt_constants = load_constants(TILT_DRONES[drone_type])['tilt']
        fit_wind = FitWind(
            data_dir=general['wind']['dir'],
            files=general['wind']['files'],
        )
        fit_tilt_cross = FitTilt(
            data_dir=tilt_constants['dir'],
            files=tilt_constants['files'],
            heading_config='cross',
            fit_wind=fit_wind,
        )

    # Initialize plot
    plot_quantities = ["U", "V", "W", "mag"]
    fig, axes = plt.subplots(
        nrows=len(plot_quantities), 
        ncols=len(case_names)+1, 
        figsize=(3*len(case_names)+1, 3*len(plot_quantities)),  # 3 in per panel
        width_ratios=[1]*len(case_names)+[0.05],
    )

    for i, case_name in enumerate(case_names):
        case_path = os.path.join(os.getcwd(), params["data"]["case_dir"], case_name)

        # Determine wind velocity and inclination angle
        wind_vel = case_dir2wind_vel(case_name)
        tilt = 0.0
        if fit_tilt_cross is not None:
            tilt = fit_tilt_cross.predict(
                x_vals=np.array([wind_vel]),
            )[0]
        # Output folder named after the wind velocity, as loaded by scripts/utilities/load_data.py
        # (e.g. Crosswind_const_thrust_050 -> Crosswind_050)
        save_path = os.path.join(save_dir, wind_vel2case_dir(wind_vel))

        print(f"{drone_type}, case: {case_name}, wind velocity: {wind_vel:.2f} m/s, tilt: {tilt:.2f} °.")

        # Load the last time step
        _, xyzs_mesh, uvws_mesh = load_vtk_data(
            case_path=case_path,
            last_time_step=True,
        ) # xyzs: (1, Ncells, 3), uvws: (1, Ncells, 3)

        # Rotate data
        xyzs_mesh = rotate_data(
            data=xyzs_mesh, 
            angle=np.radians(tilt),
        )
        uvws_mesh = rotate_data(
            data=uvws_mesh, 
            angle=np.radians(tilt),
        )

        # Grid data
        xyz, uvws = grid_uvws(
            xyzs=xyzs_mesh,
            uvws=uvws_mesh,
            resolution=params["gridding"]["resolution"],
            x_min_max=params["gridding"]["x_min_max"],
            y_min_max=params["gridding"]["y_min_max"],
            z_min_max=params["gridding"]["z_min_max"],
            dist_threshold=params["gridding"]["dist_threshold"],
        ) # xyz: (Nx, Ny, Nz, 3), uvws: (1, Nx, Ny, Nz, 3)
        uvw = uvws[0] # (Nx, Ny, Nz, 3)

        # Save the grid and the velocity field as .npy files
        os.makedirs(save_path, exist_ok=True)
        np.save(os.path.join(save_path, "xyz.npy"), xyz)
        np.save(os.path.join(save_path, "uvw.npy"), uvw)

        # Plot wind field slices
        plot_field_slices(
            fig=fig,
            axes=axes[:, i],
            plot_quantities=plot_quantities,
            xyz=xyz,
            uvw=uvw,
            uvw_mag=np.linalg.norm(uvw, axis=-1),
            title=fr'$\mathbf{{Wind: {wind_vel:.2f} m/s}}$',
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

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "wind_fields.png"), dpi=300)
    plt.close(fig)


def main():
    # load parameters
    with open(os.path.join(os.getcwd(), "data_generation", "openfoam", "grid_data", "params.yaml"), "r") as f:
        params = yaml.safe_load(f)

    for drone_type in DRONE_TYPES:
        grid_drone_type(
            drone_type=drone_type,
            params=params[drone_type],
        )



if __name__ == "__main__":
    main()
