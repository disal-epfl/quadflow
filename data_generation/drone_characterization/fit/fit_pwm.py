import os
import sys
import numpy as np
import pandas as pd
from typing import List, Tuple

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.utilities.load_constants import load_constants
from data_generation.drone_characterization.fit.fit_base import FitBase
from data_generation.drone_characterization.utilities.functions_polynomial import (
    poly0,
    poly1_bias689,
)




class FitPWM(FitBase):
    """
    Fit PMW data.
    """

    def __init__(
        self,
        data_dir: str,
        files: List[str],
        heading_config: str,
        motor_config: str,
        fit_wind: FitBase,
    ):
        """
        Args:
            data_dir: str, directory containing the data files
            files: List[str], list of data files
            heading_config: str, 'cross' or 'plus' configuration
            motor_config: str, 'front' or 'rear' if heading_config=cross
                        'front', 'center', 'rear' if heading_config=plus
            fit_wind: 
        """
        color = None
        plot_label_data = None
        if motor_config == 'front':
            color = 'tab:red'
            plot_label_data = 'Front motors'
            fit_func = poly1_bias689
        elif motor_config == 'rear':
            color = 'tab:green'
            plot_label_data = 'Rear motors'
            fit_func = poly1_bias689
        elif motor_config == 'center':
            color = 'tab:blue'
            plot_label_data = 'Center motors'
            fit_func = poly0
        elif motor_config == 'all':
            color = 'black'
            plot_label_data = 'All motors'
            fit_func = poly0
        else:
            raise ValueError
        
        super().__init__(
            fit_func=fit_func,
            plot_title='PWM Fit',
            plot_x_label='Wind [m/s]',
            plot_y_label='PWM [%]',
            plot_label_data=plot_label_data,
            plot_color=color,
            plot_x_lims=(None, None),
            plot_y_lims=(0.5, 0.8),
            plot_mapping_fct = None,
            plot_mapping_fct_inv = None,
            plot_second_y_label = None,
        )

        # Load data
        self.heading_config = heading_config
        self.motor_config = motor_config
        self.fit_wind = fit_wind
        self.x_vals, self.y_vals, self.y_stds = self.load_data(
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
    )-> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load tilt data from files.
        Args:
            data_dir: str, directory containing the data files
            files: List[str], list of data files
        Returns:
            x_vals: np.ndarray, wind speeds (N_wind,)
            y_vals: np.ndarray, tilt angles in degrees (N_wind,)
            y_stds: np.ndarray, standard deviation of tilt angles in degrees (N_wind,)
        """
        
        # Define headings [deg] based on configuration
        if self.heading_config == 'cross':
            headings = [0, 90, 180, 270]
        elif self.heading_config == 'plus':
            headings = [45, 135, 225, 315]
        else:
            raise ValueError("heading_config must be 'cross' or 'plus'")
        motor_positions = load_constants("general")['motor_positions']  # heading [deg] -> front/center/rear motors
        
        # Motor name assignment
        motor_names = {
            'm1': 0,
            'm2': 1,
            'm3': 2,
            'm4': 3,
        }
        
        # Get unique wind speeds
        wind_speeds = sorted(list(set(int(f[4:7]) for f in files)))
        meas_ids = sorted(list(set(int(f[8]) for f in files)))

        # Load data
        pwms = np.zeros((len(wind_speeds), len(meas_ids), len(headings), 4)) # (N_wind, N_meas, N_headings, N_motors)
        for f in files:
            f_path = os.path.join(data_dir, f)
            wind_speed = int(f[4:7])
            meas_id = int(f[8])

            idx_wind = wind_speeds.index(wind_speed)
            idx_meas = meas_ids.index(meas_id)

            # Column names without their unit, e.g. "m1 [PWM 0-65535]" -> "m1"
            df = pd.read_csv(f_path).rename(columns=lambda c: c.split(" [")[0])
            for idx_heading, heading in enumerate(headings):
                df_heading = df[np.isclose(df['heading'], np.deg2rad(heading))]
                pwms[idx_wind, idx_meas, idx_heading, motor_names['m1']] = df_heading['m1'].mean()
                pwms[idx_wind, idx_meas, idx_heading, motor_names['m2']] = df_heading['m2'].mean()
                pwms[idx_wind, idx_meas, idx_heading, motor_names['m3']] = df_heading['m3'].mean()
                pwms[idx_wind, idx_meas, idx_heading, motor_names['m4']] = df_heading['m4'].mean()

        # print indices of nan
        nan_indices = np.argwhere(np.isnan(pwms))
        if nan_indices.size > 0:
            print("NaN values found at indices:", nan_indices)

        # Calculate mean PWM either for front, rear, center, or all motors
        pwms_temp_mean = None
        pwms_temp_stds = None
        if self.motor_config == 'all':
            pwms_temp_mean = np.mean(pwms, axis=(1,2,3)) # (N_wind,)
            pwms_temp_stds = np.std(pwms, axis=(1,2,3)) # (N_wind,)
        else:
            pwms_temp = []
            for idx_heading, heading in enumerate(headings):

                for m in motor_positions[heading][self.motor_config]:
                    pwms_temp.append(pwms[:, :, idx_heading, motor_names[m]])

            pwms_temp = np.array(pwms_temp) # (N_motors_conf, N_wind, N_meas)
            pwms_temp_mean = np.mean(pwms_temp, axis=(0,2)) # (N_wind,)
            pwms_temp_stds = np.std(pwms_temp, axis=(0,2)) # (N_wind,)

        # Convert wind speed commands to wind velocities
        x_vals = self.fit_wind.predict(
            x_vals=np.array(wind_speeds),
        )

        # Convert uint16 to PWM [0, 1]
        y_vals = pwms_temp_mean / (2**16 - 1) 
        y_stds = pwms_temp_stds / (2**16 - 1)

        return x_vals, y_vals, y_stds

