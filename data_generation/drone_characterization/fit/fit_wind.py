import os
import sys
import numpy as np
import pandas as pd
from typing import List, Tuple

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.fit.fit_base import FitBase
from data_generation.drone_characterization.utilities.functions_polynomial import (
    poly1,
)




class FitWind(FitBase):
    """
    Fit wind data.
    """

    def __init__(
        self,
        data_dir: str,
        files: List[str],
    ):
        """
        Args:
            data_dir: str, directory containing the data files
            files: List[str], list of data files
        """
        super().__init__(
            fit_func=poly1,
            plot_title='Wind Fit',
            plot_x_label='Rotor Command [rpm]',
            plot_y_label='Wind [m/s]',
            plot_label_data='Measurements',
            plot_color='tab:purple',
            plot_x_lims=(0, None),
            plot_y_lims=(0, None),
            plot_mapping_fct = None,
            plot_mapping_fct_inv = None,
            plot_second_y_label = None,
        )

        # Load data
        self.x_vals, self.y_vals = self.load_data(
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
    )-> Tuple[np.ndarray, np.ndarray]:
        """
        Load wind data from files.
        Args:
            data_dir: str, directory containing the data files
            files: List[str], list of data files
        Returns:
            x_vals: np.ndarray, wind tunnel rotor commands [rpm] (N_wind,)
            y_vals: np.ndarray, wind velocities in [m/s] (N_wind,)
        """
        file_path = os.path.join(data_dir, files[0])
        # Column names without their unit, e.g. "wind_velocity [m/s]" -> "wind_velocity"
        df = pd.read_csv(file_path).rename(columns=lambda c: c.split(" [")[0])

        x_vals = df['rotor_command'].to_numpy()
        y_vals = df['wind_velocity'].to_numpy()

        return x_vals, y_vals
    
    def predict(
        self,
        x_vals: np.ndarray,
    ):
        """
        Overwrite predict function to set zero rotor command to zero wind.
        Args:
            x_vals (np.array): x data (N,)
        Returns:
            y_preds (np.array): predicted y data (N,)
        """
        if self.params is None:
            raise ValueError("Fit parameters are not set. Please fit the data first.")
        y_preds = self.fit_func(x_vals, *self.params)

        # Set wind to zero if rotor command is zero
        y_preds[x_vals==0.0] = 0.0
        
        return y_preds