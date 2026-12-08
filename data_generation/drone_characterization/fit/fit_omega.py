import os
import sys
import numpy as np
from typing import List, Tuple

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.fit.fit_base import FitBase
from data_generation.drone_characterization.utilities.functions_polynomial import (
    poly2_sqrt,
)
from data_generation.drone_characterization.utilities.functions_convert import (
    gf2newton,
    rad2rpm,
    rpm2rad,
    pwm2duty_cycle,
)



class FitOmega(FitBase):
    """
    Fit omega (rotational speed) data.
    """

    def __init__(
        self,
        data_dir: str,
        files: List[str],
    ):
        super().__init__(
            fit_func=poly2_sqrt,
            plot_title='Omega Fit',
            plot_x_label='PWM [%]',
            plot_y_label='Rotational Speed [rad/s]',
            plot_label_data='Measured Data',
            plot_color='tab:red',
            plot_x_lims=(0, None),
            plot_y_lims=(0, None),
            plot_mapping_fct = rad2rpm,
            plot_mapping_fct_inv = rpm2rad,
            plot_second_y_label = 'Rotational Speed [rpm]',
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
        Load the rcbenchmark data from the json file.
        Args:
            data_dir (str): string indicating the folder containing the files
            files (list): list of json files to load data from
        Returns:
            pwms (np.ndarray): pwm values
            rot_speeds (np.ndarray): rotor speed values in rad/s
        """
        pwms = []
        thrusts = []
        rot_speed = []
        for f in files:
            file_path = os.path.join(data_dir, f)
            pwm_str = f[-9:-4]
            pwms.append(int(pwm_str))

            arr = np.genfromtxt(file_path, delimiter=',')
            thrusts.append(np.mean(arr[1:, 9]))
            rot_speed.append(np.mean(arr[1:, 13]))

        # sort pwms, thrusts, and rot_speeds according to accending order of pwms
        pwms = np.array(pwms)
        thrusts = np.array(thrusts)
        rot_speed = np.array(rot_speed)
        indices = np.argsort(pwms)
        pwms = pwms[indices]
        thrusts = thrusts[indices]
        rot_speed = rot_speed[indices]

        pwms = pwm2duty_cycle(pwms)
        thrusts = gf2newton(thrusts) # convert to newton
        omegas = rpm2rad(rot_speed) # convert to rad/s

        # thrust is not correct!
        return pwms, omegas

