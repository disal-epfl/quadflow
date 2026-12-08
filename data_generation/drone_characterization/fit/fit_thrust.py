import os
import sys
import json
import numpy as np
from typing import List, Tuple

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.fit.fit_base import FitBase
from data_generation.drone_characterization.utilities.functions_polynomial import (
    poly1_bias000,
)
from data_generation.drone_characterization.utilities.functions_convert import (
    newton2gf,
    gf2newton,
    pwm2duty_cycle,
)




class FitThrust(FitBase):
    """
    Fit thrust data.
    """

    def __init__(
        self,
        data_dir: str,
        files: List[str],
    ):
        super().__init__(
            fit_func=poly1_bias000,
            plot_title='Thrust Fit',
            plot_x_label='PWM [%]',
            plot_y_label='Thrust [N]',
            plot_label_data='Measured Data',
            plot_color='tab:red',
            plot_x_lims=(0, None),
            plot_y_lims=(0, None),
            plot_mapping_fct = newton2gf,
            plot_mapping_fct_inv = gf2newton,
            plot_second_y_label = 'Thrust [gf]',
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
        Plot the thrust data.
        Args:
            data_dir (str): string indicating the folder containing the files
            files (list): list of json files to load data from
        Returns:
            pwms (np.ndarray): pwm values
            thrusts (np.ndarray): thrust values in newton
        """
        pwms = np.full((13,len(files)), np.nan)
        thrusts = np.full((13,len(files)), np.nan)
        for i, file in enumerate(files):
            with open(os.path.join(data_dir, file), 'r') as f:
                data = json.load(f)
                pwm = data['scale']['pwms']
                thrust = data['scale']['thrusts'] # in gram force

            pwms[:len(pwm), i] = pwm2duty_cycle(pwm)
            thrusts[:len(thrust), i] = gf2newton(thrust) # convert to newton

        # average the data
        pwms = np.nanmean(pwms, axis=1)
        thrusts = np.nanmean(thrusts, axis=1)
        
        return pwms, thrusts

