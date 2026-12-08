"""
Characterization of the Crazyflie (CF) in the wind tunnel and on the test bench: fits of the wind speed over the fan
setting of the wind tunnel, the thrust and the rotor speed over the PWM, the pitch angle over the wind speed and the PWM
over the wind speed (X- and +-configuration).
The pitch angles of all four drones (Fig. 3 of the RAL 2026 paper) are plotted by scripts/ral_2026/fig3_tilt.py.

Run from the repository root:
    python data_generation/drone_characterization/run_fit_crazyflie.py
Output: data/results/drone_characterization/fit_crazyflie_results.png
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.utilities.load_constants import load_constants
from data_generation.drone_characterization.fit.fit_thrust import FitThrust
from data_generation.drone_characterization.fit.fit_omega import FitOmega
from data_generation.drone_characterization.fit.fit_wind import FitWind
from data_generation.drone_characterization.fit.fit_tilt import FitTilt
from data_generation.drone_characterization.fit.fit_pwm import FitPWM



SAVE_PATH = "data/results/drone_characterization/fit_crazyflie_results.png"


def main():
    general = load_constants("general")
    crazyflie = load_constants("Crazyflie")

    # ------ FIT DATA ------
    fit_wind = FitWind(
        data_dir=general['wind']['dir'],
        files=general['wind']['files'],
    )

    fit_thrust = FitThrust(
        data_dir=crazyflie['thrust']['dir'],
        files=crazyflie['thrust']['files'],
    )

    fit_omega = FitOmega(
        data_dir=crazyflie['omega']['dir'],
        files=crazyflie['omega']['files'],
    )

    fit_tilt_cross = FitTilt(
        data_dir=crazyflie['tilt']['dir'],
        files=crazyflie['tilt']['files'],
        heading_config='cross',
        fit_wind=fit_wind,
    )

    # PWM over wind speed per heading configuration and motor group
    fits_pwm = {
        heading_config: {
            motor_config: FitPWM(
                data_dir=crazyflie['pwm']['dir'],
                files=crazyflie['pwm']['files'],
                heading_config=heading_config,
                motor_config=motor_config,
                fit_wind=fit_wind,
            )
            for motor_config in motor_configs
        }
        for heading_config, motor_configs in [
            ('cross', ['all', 'front', 'rear']),
            ('plus', ['all', 'front', 'rear', 'center']),
        ]
    }


    # ------ PLOT DATA ------
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(24, 10), tight_layout=True)
    axes = np.array([axes]).flatten()

    fit_wind.plot(
        ax=axes[0],
    )
    fit_thrust.plot(
        ax=axes[1],
    )
    fit_omega.plot(
        ax=axes[2],
    )
    fit_tilt_cross.plot(
        ax=axes[3],
        plot_std=False,
        plot_percentiles=False,
    )
    for ax, heading_config in zip(axes[4:], ['cross', 'plus']):
        for motor_config, fit_pwm in fits_pwm[heading_config].items():
            fit_pwm.plot(
                ax=ax,
                plot_std=(motor_config != 'all'),
            )

    axes[5].legend()
    plt.savefig(SAVE_PATH, dpi=900)
    plt.show()



if __name__ == "__main__":
    main()
