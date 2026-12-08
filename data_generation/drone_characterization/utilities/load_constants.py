"""
Load the constants of the drone characterization: the YAML files in data_generation/drone_characterization/constants
(data folders and files of the measurements, wind tunnel calibration, motor positions). Paths in the files are relative
to the repository root.
"""
import os
from typing import Any, Dict

import yaml


CONSTANTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "constants")

# Constants file of every name: "general" or a drone (names of quadflow_configs/constants.yaml)
CONSTANTS_FILES = {
    "general": "general.yaml",
    "Crazyflie": "crazyflie.yaml",
    "CrazyflieBrushless": "crazyflie_brushless.yaml",
    "Starling": "starling.yaml",
    "Helipal": "helipal.yaml",
}


def load_constants(name: str) -> Dict[str, Any]:
    """
    Load the constants of the drone characterization.
    Args:
        name: "general" or a drone: "Crazyflie", "CrazyflieBrushless", "Starling" or "Helipal"
    Returns:
        constants: e.g. {'tilt': {'dir': ..., 'files': [...]}, ...} for a drone
    """
    if name not in CONSTANTS_FILES:
        raise ValueError(f"Unknown constants {name}, expected one of {list(CONSTANTS_FILES)}.")
    with open(os.path.join(CONSTANTS_DIR, CONSTANTS_FILES[name]), "r") as f:
        return yaml.safe_load(f)
