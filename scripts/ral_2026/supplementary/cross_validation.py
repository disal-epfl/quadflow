"""
Cross-validation of the velocity scales (U0 vs. Uinf) and of the extrapolation of the parameters (not in the paper),
as in Sec. V-D.1 (scripts/ral_2026/sec5d1_cross_validation.py).

Run from the repository root:
    python scripts/ral_2026/supplementary/cross_validation.py
Configuration: quadflow_configs/ral_2026/supplementary/cross_validation.yaml
Output:
    data/results/ral_2026/supplementary/cross_validation.txt: mean errors and sign tests of every subject
    data/results/ral_2026/supplementary/cross_validation/<subject>_<value>_<drone>.png: held-out velocity fields
"""
import os
import sys

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.ral_2026 import sec5d1_cross_validation



CONFIGS_FILE = "quadflow_configs/ral_2026/supplementary/cross_validation.yaml"


def main() -> None:
    sec5d1_cross_validation.CONFIGS_FILE = CONFIGS_FILE
    sec5d1_cross_validation.main()


if __name__ == "__main__":
    main()
