import os
import sys
import numpy as np
import pandas as pd
from typing import List, Tuple

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.fit.fit_base import FitBase
from data_generation.drone_characterization.utilities.functions_polynomial import (
    poly1_bias000,
)




class FitTilt(FitBase):
    """
    Fit tilt data.
    """

    def __init__(
        self,
        data_dir: str,
        files: List[str],
        heading_config: str,
        fit_wind: FitBase,
    ):
        """
        Args:
            data_dir: str, directory containing the data files
            files: List[str], list of data files
            heading_config: str, 'cross' or 'plus' configuration
            fit_wind: 
        """
        color = None
        plot_label_data = None
        if heading_config == 'cross' and "Brushless" in data_dir:
            color = 'tab:blue'
            plot_label_data = 'Crazyflie BL'
        elif heading_config == 'cross' and "Crazyflie" in data_dir:
            color = 'tab:red'
            plot_label_data = 'Crazyflie'
        elif heading_config == 'cross' and "Starling" in data_dir:
            color = 'tab:orange'
            plot_label_data = 'Starling'
        elif heading_config == 'plus' and "Brushless" in data_dir:
            color = 'tab:purple'
            plot_label_data = 'Crazyflie BL (plus)'
        elif heading_config == 'plus' and "Crazyflie" in data_dir:
            color = 'tab:brown'
            plot_label_data = 'Crazyflie (plus)'
        elif heading_config == 'plus' and "Starling" in data_dir:
            color = 'tab:pink'
            plot_label_data = 'Starling (plus)'
        elif heading_config == 'cross' and "Helipal" in data_dir:
            color = 'tab:green'
            plot_label_data = 'Storm Drone'
        elif heading_config == 'plus' and "Helipal" in data_dir:
            color = 'tab:olive'
            plot_label_data = 'Storm Drone (plus)'
        else:
            raise ValueError(f"Invalid heading_config {heading_config} or data_dir {data_dir}")
        
        super().__init__(
            fit_func=poly1_bias000,
            plot_title='Tilt Fit',
            plot_x_label='Wind [m/s]',
            plot_y_label='Pitch [deg]',
            plot_label_data=plot_label_data,
            plot_color=color,
            plot_x_lims=(-0.2, 4.2),
            plot_y_lims=(0, 7.5),
            plot_mapping_fct = None,
            plot_mapping_fct_inv = None,
            plot_second_y_label = None,
        )

        # Load data
        self.heading_config = heading_config
        self.fit_wind = fit_wind
        self.x_vals, self.y_vals, self.y_lows, self.y_highs = self.load_data(
            data_dir=data_dir,
            files=files,
        )

        # Fit parameters
        self.params, self.r_squared = self.fit_params(
            x_vals=self.x_vals,
            y_vals=self.y_vals,
        )

    def load_data(
        self,
        data_dir: str,
        files: List[str],
        min_samples: int = 50,
        filter_window: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load tilt data from files.
        Args:
            data_dir: str, directory containing the data files
            files: List[str], list of data files
            min_samples: int, minimum number of samples required per file
            filter_window: int, window size for moving average filter (if > 1)
        Returns:
            x_vals: np.ndarray, wind speeds (N_wind,)
            y_vals: np.ndarray, mean pitch angles in degrees (N_wind,)
            y_lows: np.ndarray, 5th percentile pitch angles in degrees (N_wind,)
            y_highs: np.ndarray, 95th percentile pitch angles in degrees (N_wind,)
        """
        # Define headings to include based on configuration
        if self.heading_config == 'cross':
            headings = [0.0, np.pi/2, np.pi, 3*np.pi/2]
        elif self.heading_config == 'plus':
            headings = [np.pi/4, 3*np.pi/4, 5*np.pi/4, 7*np.pi/4]
        else:
            raise ValueError("heading_config must be 'cross' or 'plus'")

        wind_speeds = sorted(list(set(int(f[4:7]) for f in files)))
        ax_all: List[List[float]] = [[] for _ in range(len(wind_speeds))]
        ay_all: List[List[float]] = [[] for _ in range(len(wind_speeds))]
        az_all: List[List[float]] = [[] for _ in range(len(wind_speeds))]
        for f in files:
            f_path = os.path.join(data_dir, f)
            wind_speed = int(f[4:7])
            idx_wind = wind_speeds.index(wind_speed)

            # Column names without their unit, e.g. "ax [g]" -> "ax" (the tilt only depends on the direction of
            # the acceleration, so g and m/s^2 give the same result)
            df = pd.read_csv(f_path).rename(columns=lambda c: c.split(" [")[0])

            # Keep only samples whose heading matches one of the target headings
            heading_mask = np.zeros(len(df), dtype=bool)
            for h in headings:
                heading_mask |= np.isclose(df['heading'].to_numpy(), h, atol=np.pi/16)
            df = df[heading_mask]
            if len(df) < min_samples:
                raise ValueError(f"File {f_path} contains only {len(df)} samples at the target headings, expected at least {min_samples}.")

            ax_b = df['ax'].to_numpy()
            ay_b = df['ay'].to_numpy()
            az_b = df['az'].to_numpy()
            psi = df['heading'].to_numpy()

            # Rotate body-frame acceleration to world frame (yaw rotation only).
            c, s = np.cos(psi), np.sin(psi)
            ax_w = c * ax_b - s * ay_b
            ay_w = s * ax_b + c * ay_b
            az_w = az_b

            ax_all[idx_wind].extend(ax_w.tolist())
            ay_all[idx_wind].extend(ay_w.tolist())
            az_all[idx_wind].extend(az_w.tolist())



        ax_all = [np.array(axs) for axs in ax_all]
        ay_all = [np.array(ays) for ays in ay_all]
        az_all = [np.array(azs) for azs in az_all]

        if filter_window > 1:
            kernel = np.ones(filter_window) / filter_window
            ax_all = [np.convolve(axs, kernel, mode='same') for axs in ax_all]
            ay_all = [np.convolve(ays, kernel, mode='same') for ays in ay_all]
            az_all = [np.convolve(azs, kernel, mode='same') for azs in az_all]

        pitch_samples = [np.arctan2(-axs, np.sqrt(ays**2 + azs**2)) for axs, ays, azs in zip(ax_all, ay_all, az_all)]
        pitch_means = [np.arctan2(-axs.mean(), np.sqrt(ays.mean()**2 + azs.mean()**2)) for axs, ays, azs in zip(ax_all, ay_all, az_all)]
        pitch_lows = [np.percentile(p, 10) for p in pitch_samples]
        pitch_highs = [np.percentile(p, 90) for p in pitch_samples]

        x_vals = self.fit_wind.predict(x_vals=np.array(wind_speeds))
        y_vals  = np.rad2deg(pitch_means)
        y_lows  = np.rad2deg(pitch_lows)
        y_highs = np.rad2deg(pitch_highs)

        return x_vals, y_vals, y_lows, y_highs

            
            





