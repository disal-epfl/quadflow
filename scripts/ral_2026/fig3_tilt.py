"""
Fig. 3 of the paper: pitch angle of every quadcopter in the wind tunnel over the freestream speed, with the linear fit
through the origin of every drone (slope and R^2 in the legend).
The pitch angle is computed from the mean accelerometer reading (FitTilt in
data_generation/drone_characterization/fit/fit_tilt.py) and the freestream speed from the fan setting of the wind
tunnel (FitWind).

Run from the repository root:
    python scripts/ral_2026/fig3_tilt.py
Configuration: quadflow_configs/ral_2026/fig3_tilt.yaml
Output: data/results/ral_2026/fig3_tilt.png
The log gives the fitted slopes and the pitch angles at the freestream speeds of the OpenFOAM simulations.
"""
import os
import sys
import logging
import yaml
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.utilities.load_constants import load_constants
from data_generation.drone_characterization.fit.fit_wind import FitWind
from data_generation.drone_characterization.fit.fit_tilt import FitTilt



CONFIGS_FILE = "quadflow_configs/ral_2026/fig3_tilt.yaml"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    with open(CONFIGS_FILE, "r") as f:
        cfgs = yaml.safe_load(f)['tilt_figure']
    if len(cfgs['drones']) != len(cfgs['names']):
        raise ValueError("drones and names must have the same length.")

    # Fit the pitch angle over the freestream speed
    general = load_constants("general")
    fit_wind = FitWind(
        data_dir=general['wind']['dir'],
        files=general['wind']['files'],
    )
    fits = {}
    for drone, name in zip(cfgs['drones'], cfgs['names']):
        tilt_constants = load_constants(drone)['tilt']
        fits[name] = FitTilt(
            data_dir=tilt_constants['dir'],
            files=tilt_constants['files'],
            heading_config='cross',
            fit_wind=fit_wind,
        )
        logging.info(f"{name:<6} pitch = {fits[name].params[0]:.5f} deg/(m/s) * U (R^2 = {fits[name].r_squared:.5f})")

    # Plot the measurements and the fits
    fig, ax = plt.subplots(figsize=cfgs['figsize'], tight_layout=True)
    for fit in fits.values():
        fit.plot(
            ax=ax,
            plot_std=False,
            plot_percentiles=False,
        )
    ax.set_title(cfgs['title'] or "")
    ax.set_xlabel(cfgs['x_label'])
    ax.set_ylabel(cfgs['y_label'])
    ax.grid(True)   # FitBase.plot toggles the grid at every call

    # Merge the data marker and the fit line of each drone into one legend entry
    handles, _ = ax.get_legend_handles_labels()
    pairs = [(handles[2*i], handles[2*i+1]) for i in range(len(fits))]  # (data, fit) per drone
    labels = [f"{name}: {fit.params[0]:.3g}x (R²={fit.r_squared:.3f})" for name, fit in fits.items()]
    legend_kwargs = dict(
        handler_map={tuple: HandlerTuple(ndivide=None)},
        fontsize='small',
        handlelength=3,
        labelspacing=0.3,
        borderpad=0.3,
    )
    n_upper_left = cfgs['legend_upper_left']
    ax.add_artist(ax.legend(pairs[:n_upper_left], labels[:n_upper_left], loc='upper left', **legend_kwargs))
    ax.legend(pairs[n_upper_left:], labels[n_upper_left:], loc='lower right', **legend_kwargs)

    os.makedirs(os.path.dirname(cfgs['save_path']), exist_ok=True)
    fig.savefig(cfgs['save_path'], dpi=cfgs['dpi'])
    plt.close(fig)
    logging.info(f"Saved {cfgs['save_path']}")

    # Pitch angles and OpenFOAM inputs (freestream vector in the body frame, pitch angle) at the simulated speeds
    speeds = np.array(cfgs['freestream_speeds'], dtype=float)
    for name, fit in fits.items():
        tilts = fit.predict(x_vals=speeds)
        lines = [f"{name}: OpenFOAM inputs"]
        for speed, tilt in zip(speeds, tilts):
            lines.append(f"// internalField uniform (-{np.round(speed*np.cos(np.deg2rad(tilt)), 6):.6f} 0.0 "
                         f"-{np.round(speed*np.sin(np.deg2rad(tilt)), 6):.6f});   // {speed:.2f} m/s, {tilt:.3f} deg")
        for speed, tilt in zip(speeds, tilts):
            lines.append(f"// p.theta = {np.round(tilt, 3):.3f}; \t\t// {speed:.2f} m/s crosswind")
        logging.info("\n".join(lines))


if __name__ == "__main__":
    main()
