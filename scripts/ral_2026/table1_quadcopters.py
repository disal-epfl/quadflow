"""
Table I of the paper: mass, rotor diameter, length scale D (diagonal motor-to-motor distance) and initial rotor-induced
velocity Ui of Eq. (3) of every quadcopter, as used by the model (quadflow_configs/constants.yaml).

Run from the repository root:
    python scripts/ral_2026/table1_quadcopters.py
Configuration: quadflow_configs/ral_2026/table1_quadcopters.yaml
Output: data/results/ral_2026/table1_quadcopters.txt (LaTeX) and .pdf
"""
import os
import sys
import logging

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.load_data import load_configs
from scripts.ral_2026.utilities.latex_table import create_quadcopter_table
from quadflow_python_interface import QuadFlow



CONFIGS_FILE = "quadflow_configs/ral_2026/table1_quadcopters.yaml"
CONSTANTS_FILE = "quadflow_configs/constants.yaml"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    configs, consts = load_configs(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
    )
    cfgs = configs['quadcopters_table']
    if not (len(cfgs['drones']) == len(cfgs['names']) == len(cfgs['urls']) == len(cfgs['manufacturers'])):
        raise ValueError("drones, names, urls and manufacturers must have the same length.")
    quadflow = QuadFlow(
        configs=configs,
        consts=consts,
    )

    rows = []
    for drone, name, url, manufacturer in zip(cfgs['drones'], cfgs['names'], cfgs['urls'], cfgs['manufacturers']):
        drone_consts = consts['drones'][drone]
        rows.append({
            "name": name,
            "url": url,
            "manufacturer": manufacturer,
            "mass": 1e3 * drone_consts['mass'],
            "rotor_diameter": 1e3 * drone_consts['rotor_diameter'],
            "length_scale": 1e3 * drone_consts['motor2motor_distance'],
            "induced_vel": float(quadflow.calc_induced_vel(drone_type=drone)),
        })
        logging.info(f"{name:<16} mass {rows[-1]['mass']:.1f} g, rotor diameter {rows[-1]['rotor_diameter']:.1f} mm, "
                     f"D {rows[-1]['length_scale']:.1f} mm, Ui {rows[-1]['induced_vel']:.5f} m/s")
    logging.info(f"Ui = sqrt(m g / (2 rho pi (D/2)^2)) (Eq. (3)) with rho = {consts['physics']['air_density']} kg/m^3 "
                 f"and g = {consts['physics']['gravity']} m/s^2.")

    create_quadcopter_table(
        rows=rows,
        table_cfgs=cfgs,
    )


if __name__ == "__main__":
    main()
