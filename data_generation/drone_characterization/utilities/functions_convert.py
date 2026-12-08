import os
import sys
import numpy as np

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.utilities.load_constants import load_constants


GRAVITY_ACCELERATION = load_constants("general")['gravity_acceleration']  # m/s^2


def pwm2duty_cycle(
    pwms: np.ndarray,
    pwm_min_max: tuple = (0, 2**16 - 1),
    duty_cycle_min_max: tuple = (0.0, 1.0)
) -> np.ndarray:
    """
    Convert pwm values to duty cycle values.
    Args:
        pwms (np.ndarray): pwm values
        pwm_min_max (tuple): min and max value of pwm
        duty_cycle_min_max (tuple): min and max value of duty cycle
    Returns:
        (np.ndarray): duty cycle values
    """
    pwms = np.array(pwms).copy()
    return (pwms - pwm_min_max[0]) / (pwm_min_max[1] - pwm_min_max[0]) * (duty_cycle_min_max[1] - duty_cycle_min_max[0]) + duty_cycle_min_max[0]

def gf2newton(
    thrusts: np.ndarray,
):
    """"
    Convert thrust values in gram force to newton.
    Args:
        thrusts (np.ndarray): thrust values in gram force
    Returns:
       (np.ndarray): thrust values in newton
    """
    thrusts = np.array(thrusts).copy()
    return thrusts * GRAVITY_ACCELERATION / 1000 # convert to newton

def newton2gf(
    thrusts: np.ndarray,
):
    """"
    Convert thrust values in newton to gram force.
    Args:
        thrusts (np.ndarray): thrust values in newton
    Returns:
       (np.ndarray): thrust values in gram force
    """
    thrusts = np.array(thrusts).copy()
    return thrusts * 1000 / GRAVITY_ACCELERATION # convert to gram force

def rpm2rad(
    speeds: np.ndarray,
):
    """
    Convert speed values in rpm to rad/s.
    Args:
        speed (np.ndarray): speed values in rpm
    Returns:
         (np.ndarray): speed values in rad/s
     """
    speeds = np.array(speeds).copy()
    return speeds * 2 * np.pi / 60 # convert to rad/s

def rad2rpm(
    speeds: np.ndarray,
):
    """
    Convert speed values in rad/s to rpm.
    Args:
        speed (np.ndarray): speed values in rad/s
    Returns:
         (np.ndarray): speed values in rpm
    """
    speeds = np.array(speeds).copy()
    return speeds * 60 / (2 * np.pi)