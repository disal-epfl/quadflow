"""
Sec. V-D.1 of the paper: cross-validation of model choices on the training data of the model trained on all drones.
One training freestream speed is left out at a time (3 drones x 6 folds = 18 comparisons); a sign test compares the
values of each subject: the length scale D (motor-to-motor distance) vs. the rotor diameter (two-sided), and the
polynomial order 0, 1, 2 of the regression (one-sided).

Run from the repository root:
    python scripts/ral_2026/sec5d1_cross_validation.py
Configuration: quadflow_configs/ral_2026/sec5d1_cross_validation.yaml
Output:
    data/results/ral_2026/sec5d1_cross_validation.txt: mean errors and sign tests of every subject
    data/results/ral_2026/supplementary/sec5d1_cross_validation/<subject>_<value>_<drone>.png: held-out velocity fields
    data/models/ral_2026/cross_validation/velocity_params_<training model>_<subject>_<value>_fold_<fold>.npz: model of every
        subject value and fold (loaded instead of trained if saved with the same centerline parameters)
"""
import os
import io
import sys
import logging
import contextlib
from pathlib import Path
from typing import Dict, Any, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy
from scipy.stats import binom

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.load_data import load_configs, load_dataset
from scripts.ral_2026.utilities.latex_table import strict_mean
from scripts.utilities.plotting import plot_uvws, centerline_plot
from quadflow_python_interface import QuadFlow
from scripts.utilities.metrics import Metrics
from scripts.utilities.centerline_fitting import extract_trajectory, fit_centerline_coarse_to_fine





CONFIGS_FILE = "quadflow_configs/ral_2026/sec5d1_cross_validation.yaml"
CONSTANTS_FILE = "quadflow_configs/constants.yaml"

# Slice of the velocity fields in the figures: the x-z plane of the centerline
SLICE_NORMAL = 'y'
SLICE_VALUE = 0.0
_SLICE_AXIS = {'x': 0, 'y': 1, 'z': 2}


def _none(value: Any) -> Any:
    """
    Args:
        value: value of the configuration file.
    Returns:
        value: None if the value is None or 'None', otherwise the value itself.
    """
    return None if value in (None, 'None') else value


def key_str(
    key: Any,
) -> str:
    """
    Args:
        key: value of a cross-validated subject, e.g. 1, 'rotor_diameter' or ('U0', 'U0', 'U0').
    Returns:
        key_str: value as used in file names, e.g. "1", "rotor_diameter" or "U0-U0-U0".
    """
    return "-".join(str(k) for k in key) if isinstance(key, tuple) else str(key)


def length_scale_conversion_factor(
    configs: dict,
    consts: dict,
    drones: List[str],
) -> float:
    """
    Factor from motor-to-motor-distance units to rotor-diameter units.
    Args:
        configs: dict, the hyper-parameters loaded from the YAML file.
        consts: dict, the constants loaded from the YAML file.
        drones: list of the drones of the cross-validated training model.
    Returns:
        factor: configs['cross_validation']['length_scale']['conversion_factor'], or if None, the mean of
            motor2motor_distance / rotor_diameter over the drones.
    """
    factor = _none(configs['cross_validation']['length_scale'].get('conversion_factor'))
    if factor is not None:
        return float(factor)
    ratios = [consts['drones'][d]['motor2motor_distance'] / consts['drones'][d]['rotor_diameter'] for d in drones]
    return float(np.mean(ratios))


def rotor_diameter_configs(
    configs: dict,
    factor: float,
) -> dict:
    """
    Configuration with length_scale = rotor_diameter, derived from a configuration with
    length_scale = motor2motor_distance by multiplying every scaled length by the conversion factor.
    Index-based quantities (grid sizes, centerline search steps) are kept.
    Args:
        configs: dict, the hyper-parameters with length_scale = motor2motor_distance.
        factor: float, conversion factor from motor-to-motor-distance units to rotor-diameter units.
    Returns:
        configs_rotor: dict, the hyper-parameters with length_scale = rotor_diameter.
    """
    if configs['model']['scale_configs']['length_scale'] != 'motor2motor_distance':
        raise ValueError(f"Expected length_scale 'motor2motor_distance' in the base configuration, got "
                         f"'{configs['model']['scale_configs']['length_scale']}'.")

    configs_rotor = deepcopy(configs)
    configs_rotor['model']['scale_configs']['length_scale'] = 'rotor_diameter'

    grid_cfgs = configs_rotor['model']['grid_configs']
    for key in ('s_min', 's_max', 'r_min', 'r_max', 't_min', 't_max'):
        grid_cfgs[key] = grid_cfgs[key] * factor

    configs_rotor['model']['centerline_configs']['min_zc'] *= factor

    optimize_cfgs = configs_rotor['model']['optimize_configs']
    if _none(optimize_cfgs['extrapolation_sigma']) is not None:
        optimize_cfgs['extrapolation_sigma'] = optimize_cfgs['extrapolation_sigma'] * factor

    configs_rotor['evaluation']['near_far_field_threshold'] *= factor
    configs_rotor['evaluation']['near_above_field_threshold'] *= factor

    extract_bounds = configs_rotor['wake_trajectory_fitting']['extract_bounds']
    extract_bounds['min_xc'] *= factor
    extract_bounds['min_zc'] *= factor

    return configs_rotor


def configs_poly_order(
    configs: dict,
):
    """
    Build the set of configurations to cross-validate once (same for every fold).
    Args:
        configs: dict, the hyper-parameters loaded from the YAML file.
    Returns:
        configs_cv: dict, the configurations for each polynomial order to cross-validate.
    """
    configs_cv = {}
    for poly_order in configs['cross_validation']['poly_order']['values']:
        configs_temp = deepcopy(configs)
        configs_temp['model']['velocity_configs']['poly_order'] = poly_order
        configs_cv[poly_order] = configs_temp
    return configs_cv

def configs_length_scale(
    configs: dict,
    consts: dict,
    drones: List[str],
):
    """
    Build the set of configurations to cross-validate once (same for every fold).
    Args:
        configs: dict, the hyper-parameters loaded from the YAML file (length_scale = motor2motor_distance).
        consts: dict, the constants loaded from the YAML file.
        drones: list of the drones of the cross-validated training model.
    Returns:
        configs_cv: dict, the configurations for each length scale to cross-validate.
    """
    configs_cv = {}
    for length_scale in configs['cross_validation']['length_scale']['values']:

        if length_scale == "motor2motor_distance":
            configs_temp = deepcopy(configs)
        elif length_scale == "rotor_diameter":
            factor = length_scale_conversion_factor(
                configs=configs,
                consts=consts,
                drones=drones,
            )
            logging.info(f"Conversion factor from motor-to-motor-distance to rotor-diameter units: {factor:.4f}")
            configs_temp = rotor_diameter_configs(
                configs=configs,
                factor=factor,
            )
        else:
            raise ValueError(f"Length scale {length_scale} not implemented.")

        configs_cv[length_scale] = configs_temp
    return configs_cv


def configs_u_scale(
    configs: dict,
):
    """
    Build the set of configurations to cross-validate once (same for every fold).
    Args:
        configs: dict, the hyper-parameters loaded from the YAML file.
    Returns:
        configs_cv: dict keyed by tuple(U_scale, V_scale, W_scale).
    """
    configs_cv = {}
    for uvw_scales in configs['cross_validation']['U_scale']['values']:
        u_scale, v_scale, w_scale = uvw_scales
        configs_temp = deepcopy(configs)
        configs_temp['model']['scale_configs']['U_scale'] = u_scale
        configs_temp['model']['scale_configs']['V_scale'] = v_scale
        configs_temp['model']['scale_configs']['W_scale'] = w_scale
        configs_cv[tuple(uvw_scales)] = configs_temp
    return configs_cv


def configs_extrapolation_sigma(
    configs: dict,
):
    """
    Build the set of configurations to cross-validate once (same for every fold).
    Args:
        configs: dict, the hyper-parameters loaded from the YAML file.
    Returns:
        configs_cv: dict keyed by extrapolation_sigma value (float).
    """
    configs_cv = {}
    for sigma in configs['cross_validation']['extrapolation_sigma']['values']:
        configs_temp = deepcopy(configs)
        configs_temp['model']['optimize_configs']['extrapolation_sigma'] = sigma
        configs_cv[sigma] = configs_temp
    return configs_cv


def extract_trajectories(
    configs: dict,
    consts: dict,
    dataset_train: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[float, np.ndarray]]:
    """
    Extract the wake trajectory of every drone and crossflow in the scaled coordinates of the configuration.
    Args:
        configs: dict, the hyper-parameters (defines the length scale and the extraction bounds).
        consts: dict, the constants loaded from the YAML file.
        dataset_train: dataset_train[drone] = {"xyzs": [Nw, Nx, Ny, Nz, 3], "uvws": [Nw, Nx, Ny, Nz, 3],
            "crossflows": [Nw]}, unscaled.
    Returns:
        trajectories: trajectories[drone][crossflow] = (Npoints, 2) array of extracted (x, z) points.
    """
    quadflow = QuadFlow(configs=configs, consts=consts)
    trajectories: Dict[str, Dict[float, np.ndarray]] = {}
    for drone_type, data in dataset_train.items():
        trajectories[drone_type] = {}
        for crossflow, xyzs, uvws in zip(data['crossflows'], data['xyzs'], data['uvws']):
            pts = extract_trajectory(
                xyzs=quadflow.scale_xyzs(xyzs=xyzs, drone_type=drone_type),
                uvws=uvws,
                configs=configs,
            )
            if pts.shape[0] == 0:
                logging.warning(f"No trajectory points extracted for {drone_type} at crossflow {crossflow}.")
                continue
            trajectories[drone_type][float(crossflow)] = pts
    return trajectories


def sign_test_one_sided(diffs: list[float]) -> tuple[int, int, float]:
    """One-sided sign test: H1 = median of diffs > 0 (positive diff = second value is better).

    Exact ties (d == 0) are discarded, reducing the effective sample size n.
    Returns (k, n, p_value) where k is the number of positive differences and
    p_value = P(X >= k) for X ~ Binomial(n, 0.5).
    """
    diffs = [d for d in diffs if d != 0.0]
    n = len(diffs)
    k = sum(1 for d in diffs if d > 0)
    p_value = float(binom.sf(k - 1, n, 0.5)) if n > 0 else float('nan')
    return k, n, p_value


def sign_test_two_sided(diffs: list[float]) -> tuple[int, int, float]:
    """Two-sided sign test: H1 = median of diffs != 0.

    Exact ties (d == 0) are discarded, reducing the effective sample size n.
    Returns (k, n, p_value) where k is the number of positive differences and
    p_value = 2 * min(P(X >= k), P(X <= k)) for X ~ Binomial(n, 0.5), capped at 1.
    """
    diffs = [d for d in diffs if d != 0.0]
    n = len(diffs)
    k = sum(1 for d in diffs if d > 0)
    if n == 0:
        return k, n, float('nan')
    p_right = float(binom.sf(k - 1, n, 0.5))   # P(X >= k)
    p_left = float(binom.cdf(k, n, 0.5))         # P(X <= k)
    p_value = min(1.0, 2.0 * min(p_right, p_left))
    return k, n, p_value


_SIGN_TESTS = {
    'sign_test_one_sided': sign_test_one_sided,
    'sign_test_two_sided': sign_test_two_sided,
}


def analyze_results(results_cv: dict, configs: dict, drone_types: List[str], subject: str) -> None:
    """Print sign-test results comparing adjacent values of the cross-validated subject.

    Samples are (fold_crossflow, drone_type) pairs — each comes from an independent
    simulation, so all n = n_folds * n_drones samples are treated as independent.
    Non-finite (NaN) samples are skipped. A per-drone breakdown is also printed for interpretability.
    """
    subject_cfg = configs['cross_validation'][subject]
    # Convert list values to tuples so they can be used as dict keys.
    subject_values = [tuple(sv) if isinstance(sv, list) else sv
                      for sv in subject_cfg['values']]
    test_fn = _SIGN_TESTS[subject_cfg['statistical_test']]
    metric = configs['cross_validation']['metric']

    # Print average metric per subject value.
    col_w = max(16, max(len(str(v)) for v in subject_values) + 4)
    header = f"  {'':24}" + "".join(f"{str(v):>{col_w}}" for v in subject_values)
    print(f"\n=== Average {metric} per {subject} ===")
    print(header)

    for row_label, row_drone_types in [("Global", drone_types)] + [(dt, [dt]) for dt in drone_types]:
        row = []
        for sv in subject_values:
            vals = []
            for fold_results in results_cv.values():
                for dt in row_drone_types:
                    try:
                        vals.append(fold_results[sv][dt][metric])
                    except KeyError:
                        continue
            row.append(f"{strict_mean(vals):{col_w}.6f}")
        print(f"  {row_label:<24}" + "".join(row))

    is_one_sided = subject_cfg['statistical_test'] == 'sign_test_one_sided'
    for p_low, p_high in zip(subject_values[:-1], subject_values[1:]):
        if is_one_sided:
            h1 = f"H1: {p_high} has lower {metric}"
        else:
            h1 = f"H1: {p_low} and {p_high} differ in {metric}"
        print(f"\n=== Sign test ({subject_cfg['statistical_test']}): "
              f"{subject} {p_high} vs {p_low}  ({h1}) ===")

        for row_label, row_drone_types in [("Global", drone_types)] + [(dt, [dt]) for dt in drone_types]:
            diffs = []
            for fold_results in results_cv.values():
                for drone_type in row_drone_types:
                    try:
                        e_low  = fold_results[p_low][drone_type][metric]
                        e_high = fold_results[p_high][drone_type][metric]
                    except KeyError:
                        continue
                    if np.isfinite(e_low) and np.isfinite(e_high):
                        diffs.append(e_low - e_high)

            k, n, p = test_fn(diffs)
            pct = 100.0 * k / n if n > 0 else float('nan')
            print(f"  {row_label:<24} (n={n:2d}):  {pct:5.1f}% {p_high} better,  p = {p:.4f}")


def slice_slab(
    xyzs: np.ndarray,
    fields: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Keep only the grid layer closest to the plotted slice (SLICE_NORMAL, SLICE_VALUE), so that the fields of all
    folds can be kept in memory for plotting.
    Args:
        xyzs: [Nx, Ny, Nz, 3] scaled coordinates.
        fields: list of [Nx, Ny, Nz, 3] velocity fields.
    Returns:
        xyzs_slab: scaled coordinates with the normal axis reduced to length 1.
        fields_slab: velocity fields with the normal axis reduced to length 1.
    """
    axis = _SLICE_AXIS[SLICE_NORMAL]
    coords = np.moveaxis(xyzs[..., axis], axis, 0).reshape(xyzs.shape[axis], -1)[:, 0]   # [N_normal]
    idx = int(np.argmin(np.abs(coords - SLICE_VALUE)))
    take = lambda a: np.take(a, [idx], axis=axis)
    return take(xyzs), [take(f) for f in fields]


def plot_cv_fields(
    plot_data: Dict[Any, Dict[str, Dict[str, list]]],
    configs_cv: Dict[Any, dict],
    consts: dict,
    subject: str,
    save_path: str,
) -> None:
    """
    One figure per subject value and drone: one column per fold showing the held-out crossflow, the OpenFOAM
    velocity field in the first row and the prediction of the model trained without it, with its centerline,
    in the second row.
    Args:
        plot_data: plot_data[key][drone] = {"folds", "xyzs", "uvws_gt", "uvws_pred", "centerline_params"}, lists with
            one entry per fold (slabs from slice_slab()).
        configs_cv: configs_cv[key] = configuration of the subject value (defines the length scale of the centerline).
        consts: dict, the constants loaded from the YAML file.
        subject: cross-validated hyper-parameter.
        save_path: directory of the figures.
    """
    os.makedirs(save_path, exist_ok=True)
    for key, per_drone in plot_data.items():
        for drone_type, data in per_drone.items():
            folds = data['folds']
            fig, axes = plt.subplots(
                nrows=2,
                ncols=len(folds) + 1,                       # + colorbar column (plot_uvws fills it)
                figsize=(3 * len(folds) + 0.1, 6),
                width_ratios=[3] * len(folds) + [0.1],
                squeeze=False, tight_layout=True,
            )
            for row, (uvws_key, name) in enumerate((('uvws_gt', "OpenFOAM"), ('uvws_pred', "Prediction"))):
                plot_uvws(
                    xyzs=np.stack(data['xyzs']),
                    uvws=np.stack(data[uvws_key]),
                    crossflows=folds,
                    fig=fig,
                    axes=axes[row:row + 1, :],
                    plot_quantities=['mag'],
                    slice_normal=SLICE_NORMAL,
                    slice_value=SLICE_VALUE,
                    add_crossflow=False,
                    arrows=True,
                    scaled_xyz=True,
                    y_label=rf'$\mathbf{{{name}}}$',
                    plot_title=(row == 0),
                    plot_xlabel=(row == 1),
                )

            # Centerline of every fold on the prediction
            for ci, (fold, centerline_params) in enumerate(zip(folds, data['centerline_params'])):
                centerline_plot(
                    ax=axes[1, ci],
                    crossflow=float(fold),
                    drone_type=drone_type,
                    configs=configs_cv[key],
                    consts=consts,
                    centerline_params=centerline_params,
                    label="Centerline",
                )

            fig.suptitle(f"{drone_type}, {subject} = {key}", fontsize=16)
            fig_path = os.path.join(save_path, f"{subject}_{key_str(key)}_{drone_type}.png")
            fig.savefig(fig_path, dpi=600)
            plt.close(fig)
            logging.info(f"Saved figure to {fig_path}")


def print_centerlines(
    centerlines: Dict[Tuple[str, float], Dict[str, float]],
    reference: Dict[str, float],
    training_model: str,
) -> None:
    """
    Print the centerline parameters fitted in every fold.
    Args:
        centerlines: centerlines[(length_scale, fold)] = {"a", "b", "c", "rmse"}.
        reference: {"a", "b", "c"} configured for the training model (fitted on all training crossflows).
        training_model: name of the training model.
    """
    print(f"\n=== Centerline parameters per fold ===")
    print(f"  {'LENGTH SCALE':<24} {'FOLD':>6} {'A':>8} {'B':>8} {'C':>8} {'RMSE':>8}")
    for (length_scale, fold), res in centerlines.items():
        rmse = res.get('rmse', float('nan'))
        print(f"  {length_scale:<24} {fold:>6.2f} {res['a']:>8.4f} {res['b']:>8.4f} {res['c']:>8.4f} {rmse:>8.4f}")
    print(f"  {'configured (' + training_model + ')':<31} "
          f"{reference['a']:>8.4f} {reference['b']:>8.4f} {reference['c']:>8.4f}")


class Tee(io.TextIOBase):
    """Text stream that writes to several streams, e.g. to print a summary and keep it."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def cross_validate(
    subject: str,
    configs: Dict[str, Any],
    consts: Dict[str, Any],
    dataset_train: Dict[str, Dict[str, np.ndarray]],
    drones: List[str],
    crossflows: np.ndarray,
    folds: List[float],
    metrics_obj: Metrics,
) -> str:
    """
    Cross-validate one hyper-parameter (subject): leave one training crossflow out per fold, train with every value of
    the subject on the other crossflows, and compare the values on the held-out crossflow with a sign test.
    Args:
        subject: Cross-validated hyper-parameter, an entry of configs['cross_validation'] (e.g. length_scale).
        configs: Configuration dictionary.
        consts: Constants dictionary.
        dataset_train: Training data of the cross-validated training model, dataset_train[drone] (not modified).
        drones: Drones of the training model.
        crossflows: Training crossflows shared by all drones.
        folds: Held-out crossflows.
        metrics_obj: Metrics of the evaluation.
    Returns:
        summary: Printed summary of the subject (centerlines per fold and sign tests).
    """
    cv_cfgs = configs['cross_validation']
    metric = cv_cfgs['metric']
    training_model = cv_cfgs['training_model']
    logging.info(f"Cross-validating {subject}")

    # Build the set of configurations to cross-validate.
    if subject == 'poly_order':
        configs_cv = configs_poly_order(
            configs=configs,
        )
    elif subject == 'length_scale':
        configs_cv = configs_length_scale(
            configs=configs,
            consts=consts,
            drones=drones,
        )
    elif subject == 'U_scale':
        configs_cv = configs_u_scale(
            configs=configs,
        )
    elif subject == 'extrapolation_sigma':
        configs_cv = configs_extrapolation_sigma(
            configs=configs,
        )
    else:
        raise ValueError(f"Cross-validation subject {subject} not implemented.")


    # Centerline parameters: refitted in every fold for every length scale, or those of the training model
    reference_centerline = QuadFlow(configs=configs, consts=consts).training_centerline_params(training_model)
    refit_centerline = cv_cfgs[subject]['refit_centerline']
    if refit_centerline and 'centerline_search' not in cv_cfgs[subject]:
        raise ValueError(f"cross_validation.{subject}.centerline_search is required if refit_centerline is true.")
    if not refit_centerline and subject == 'length_scale':
        raise ValueError("refit_centerline must be true for subject length_scale: the centerline parameters "
                         "depend on the length scale.")

    trajectories: Dict[str, Dict[str, Dict[float, np.ndarray]]] = {}     # trajectories[length_scale]
    if refit_centerline:
        for configs_temp in configs_cv.values():
            length_scale = configs_temp['model']['scale_configs']['length_scale']
            if length_scale not in trajectories:
                logging.info(f"Extracting wake trajectories ({length_scale})")
                trajectories[length_scale] = extract_trajectories(
                    configs=configs_temp,
                    consts=consts,
                    dataset_train=dataset_train,
                )
    centerlines: Dict[Tuple[str, float], Dict[str, float]] = {}



    # Cross-validation loop: leave one crossflow out per fold.
    results_cv = {}
    plot_data: Dict[Any, Dict[str, Dict[str, list]]] = {
        key: {drone_type: {'folds': [], 'xyzs': [], 'uvws_gt': [], 'uvws_pred': [], 'centerline_params': []}
              for drone_type in drones}
        for key in configs_cv
    }
    for fold in folds:

        # Split dataset: train on all crossflows except fold_crossflow, test on fold_crossflow.
        dataset_train_cv = {}
        dataset_test_cv = {}
        for drone_type in drones:
            test_mask = np.isclose(dataset_train[drone_type]['crossflows'], fold)
            train_mask = ~test_mask
            dataset_train_cv[drone_type] = {
                'xyzs': dataset_train[drone_type]['xyzs'][train_mask].copy(),
                'crossflows': dataset_train[drone_type]['crossflows'][train_mask].copy(),
                'uvws': dataset_train[drone_type]['uvws'][train_mask].copy(),
            }
            dataset_test_cv[drone_type] = {
                'xyzs': dataset_train[drone_type]['xyzs'][test_mask].copy(),
                'crossflows': dataset_train[drone_type]['crossflows'][test_mask].copy(),
                'uvws': dataset_train[drone_type]['uvws'][test_mask].copy(),
            }
        train_crossflows = [float(cf) for cf in crossflows if not np.isclose(cf, fold)]

        # Optimize and predict with every configuration
        uvws_preds: Dict[Any, Dict[str, np.ndarray]] = {}
        for key, configs_temp in configs_cv.items():
            length_scale = configs_temp['model']['scale_configs']['length_scale']

            quadflow = QuadFlow(
                configs=configs_temp,
                consts=consts,
            )

            # Centerline of this fold (shared by all configurations with the same length scale)
            if refit_centerline:
                if (length_scale, fold) not in centerlines:
                    centerlines[(length_scale, fold)] = fit_centerline_coarse_to_fine(
                        group_name=f"{training_model} fold {fold} ({length_scale})",
                        group_cfg={'drones': drones, 'crossflows': train_crossflows},
                        trajectories=trajectories[length_scale],
                        quadflow=quadflow,
                        search=cv_cfgs[subject]['centerline_search'],
                    )
                centerline_params = centerlines[(length_scale, fold)]
                if centerline_params is None:
                    raise ValueError(f"No trajectory points to fit the centerline in fold {fold} ({length_scale}).")
            else:
                centerline_params = reference_centerline

            # Optimization, or loaded if saved with the same centerline parameters (configs['model']['load_model']),
            # saved in <model.save_path>/<cross_validation.save_subdir> (configs['model']['save_model'])
            rs_velocity_params, _ = quadflow.optimize(
                dataset_train=dataset_train_cv,
                time_record={},
                centerline_params=centerline_params,
                save_path=os.path.join(configs['model']['save_path'], cv_cfgs['save_subdir']),
                configs_name=Path(CONFIGS_FILE).stem,
                group_name=f"{training_model}_{subject}_{key_str(key)}_fold_{fold:g}",
            )

            # Prediction of the held-out crossflow
            uvws_preds[key] = {}
            for drone_type in drones:
                if len(dataset_test_cv[drone_type]['crossflows']) == 0:
                    continue
                uvws_preds[key][drone_type], _ = quadflow.predict(
                    xyzs=dataset_test_cv[drone_type]['xyzs'],
                    crossflows=dataset_test_cv[drone_type]['crossflows'],
                    rs_velocity_params=rs_velocity_params,
                    drone_type=drone_type,
                    time_record={},
                    centerline_params=centerline_params,
                ) # [Nw_eval, Nx, Ny, Nz, 3]

                # Slice of the held-out crossflow (one per fold) in the scaled coordinates of this configuration
                xyzs_slab, (uvws_gt_slab, uvws_pred_slab) = slice_slab(
                    xyzs=quadflow.scale_xyzs(xyzs=dataset_test_cv[drone_type]['xyzs'][0], drone_type=drone_type),
                    fields=[dataset_test_cv[drone_type]['uvws'][0], uvws_preds[key][drone_type][0]],
                )
                plot_data[key][drone_type]['folds'].append(fold)
                plot_data[key][drone_type]['xyzs'].append(xyzs_slab)
                plot_data[key][drone_type]['uvws_gt'].append(uvws_gt_slab)
                plot_data[key][drone_type]['uvws_pred'].append(uvws_pred_slab)
                plot_data[key][drone_type]['centerline_params'].append(centerline_params)

        # Evaluation on the points predicted by every configuration, so that all configurations are
        # compared on the same points (e.g. the grids of the length scales cover different regions)
        results_cv[fold] = {key: {} for key in configs_cv}
        for drone_type in drones:
            if len(dataset_test_cv[drone_type]['crossflows']) == 0:
                continue
            uvws_gt = dataset_test_cv[drone_type]['uvws']
            gt_valid = np.isfinite(uvws_gt).all(axis=-1)                                     # [Nw_eval, Nx, Ny, Nz]
            pred_valid = {key: np.isfinite(uvws_preds[key][drone_type]).all(axis=-1) for key in configs_cv}
            common_valid = np.logical_and.reduce(list(pred_valid.values()))                  # [Nw_eval, Nx, Ny, Nz]

            n_gt = max(int(gt_valid.sum()), 1)
            logging.info(f"Fold {fold}, {drone_type}: valid predictions "
                         + ", ".join(f"{key}: {(pred_valid[key] & gt_valid).sum() / n_gt:.3f}" for key in configs_cv)
                         + f", common: {(common_valid & gt_valid).sum() / n_gt:.3f}")

            for key in configs_cv:
                uvws_pred = np.where(common_valid[..., None], uvws_preds[key][drone_type], np.nan)
                results_temp = metrics_obj(
                    uvws_pred=uvws_pred,
                    uvws_gt=uvws_gt,
                    metric_list=[metric],
                    region_list=["all"],
                ) # {metric: {"all": [Nw_eval]}}
                # Average over wind speeds in the whole domain
                results_cv[fold][key][drone_type] = {metric: strict_mean(results_temp[metric]["all"])}

                # Print results for this fold, subject value, and drone_type
                print(f"Fold: {fold}, subject value: {key}, drone type: {drone_type}: "
                      f"{metric} = {results_cv[fold][key][drone_type][metric]:.6f}")

    summary = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, summary)):
        if refit_centerline:
            print_centerlines(
                centerlines=centerlines,
                reference=reference_centerline,
                training_model=training_model,
            )
        analyze_results(results_cv, configs, drones, subject)

    logging.info("Plotting results...")
    plot_cv_fields(
        plot_data=plot_data,
        configs_cv=configs_cv,
        consts=consts,
        subject=subject,
        save_path=cv_cfgs['save_path'],
    )

    return summary.getvalue()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Load hyper-parameters and the training data of the cross-validated training model
    configs, consts = load_configs(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
    )
    cv_cfgs = configs['cross_validation']
    training_model = cv_cfgs['training_model']
    if configs['data']['training'][training_model]['model_type'] != 'quadflow':
        raise ValueError(f"Training model '{training_model}' must have model_type 'quadflow'.")
    drones = list(configs['data']['training'][training_model]['drones'])
    unknown = [s for s in cv_cfgs['subjects'] if s not in ('poly_order', 'length_scale', 'U_scale', 'extrapolation_sigma')]
    if unknown:
        raise ValueError(f"Cross-validation subjects {unknown} not implemented.")

    datasets_train, _, _, _ = load_dataset(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
        training_models=[training_model],
        load_testing=False,
    )
    dataset_train = datasets_train[training_model]



    # Get unique crossflow speeds shared by all drone types.
    crossflows = None
    for drone_type in drones:

        if len(dataset_train[drone_type]['crossflows']) == 0:
            continue

        cf = np.sort(np.unique(dataset_train[drone_type]['crossflows']))
        if crossflows is None:
            crossflows = cf
            continue

        if not np.array_equal(crossflows, cf):
            raise ValueError(f"Crossflow speeds for drone type {drone_type} do not match the first drone type.")

    # Held-out crossflows (folds)
    folds = _none(cv_cfgs.get('folds'))
    folds = [float(cf) for cf in crossflows] if folds is None else [float(cf) for cf in folds]
    for fold in folds:
        if not np.any(np.isclose(crossflows, fold)):
            raise ValueError(f"Fold {fold} is not a training crossflow of {training_model}: {crossflows.tolist()}.")


    metrics_obj = Metrics(
        near_far_field_threshold=configs['evaluation']['near_far_field_threshold'],
        near_above_field_threshold=configs['evaluation']['near_above_field_threshold'],
        min_percentage_valid_velocities=configs['evaluation']['min_percentage_valid_velocities'],
    )

    # Cross-validate every subject on the same folds, and save the summaries
    summaries = []
    for subject in cv_cfgs['subjects']:
        summaries.append(f"##### {subject} #####\n" + cross_validate(
            subject=subject,
            configs=configs,
            consts=consts,
            dataset_train=dataset_train,
            drones=drones,
            crossflows=crossflows,
            folds=folds,
            metrics_obj=metrics_obj,
        ))
    os.makedirs(os.path.dirname(cv_cfgs['summary_path']), exist_ok=True)
    with open(cv_cfgs['summary_path'], 'w') as f:
        f.write("\n\n".join(summaries))
    logging.info(f"Saved the summary to {cv_cfgs['summary_path']}")


if __name__ == "__main__":
    main()
