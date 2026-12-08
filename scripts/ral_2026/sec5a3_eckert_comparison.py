"""
Sec. V-A.3 of the paper: comparison with the hover model of Eckert et al. [12] above the drone. Eckert et al. report
the error of their model on the maximum velocity magnitude in the horizontal planes 0.5 m, 1.0 m and 1.5 m above the
rotors (recomputed here from Table IV and Eq. (7) of [12]). The proposed model is evaluated in the same way: the error
of the velocity magnitude at the point of maximum OpenFOAM velocity of every plane above CF-BL, SL and SD, averaged
over the test freestream speeds and the drones, at the planes equivalent to 0.5 m, 1.0 m and 1.5 m with the length
scale D = 894 mm of the DJI Matrice 300.

Run from the repository root:
    python scripts/ral_2026/sec5a3_eckert_comparison.py
Configuration: quadflow_configs/ral_2026/sec5a3_eckert_comparison.yaml
Output:
    data/results/ral_2026/sec5a3_eckert_comparison.txt: errors of the hover model of [12] and of the proposed model
    data/results/ral_2026/sec5a3_mag_above_drone.png: error of the proposed model as a function of the height
The model is trained if it is not saved in data/models yet.
"""
import os
import sys
import math
import logging
import warnings
from typing import Dict, Any, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.load_data import load_configs, load_dataset_drone
from scripts.ral_2026.utilities.latex_table import strict_mean
from quadflow_python_interface import QuadFlowBase
from scripts.utilities.metrics import Metrics
from scripts.utilities.experiment import load_model
from scripts.utilities.plotting import get_figsize



CONFIGS_FILE = "quadflow_configs/ral_2026/sec5a3_eckert_comparison.yaml"
CONSTANTS_FILE = "quadflow_configs/constants.yaml"


# ===================================================================================================================
# Hover model of Eckert et al. [12]:
#     C. Eckert, F. Tong, D. P. Harrison, and B. P. Kelaher, "Quantifying drone propeller-induced flow for optimal
#     aerosol sensor placement," Physics of Fluids 38, 015179 (2026).
# Page numbers below refer to the article pages 015179-X of that paper.
# ===================================================================================================================
# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

# Gravitational acceleration [m/s^2].
# Source: text after Eq. (1), p. 015179-2 ("g = 9.81 m s^-2").
G = 9.81

# Air density used in the model [kg/m^3].
# Source: text after Eq. (1), p. 015179-2 ("rho is the air density, assumed to
# be 1.225 kg m^-3").
# Note: the CFD simulations themselves used 1.196 kg/m^3 (p. 015179-4).
RHO = 1.225

# ---------------------------------------------------------------------------
# Model constants of Eq. (7)
# ---------------------------------------------------------------------------

# V_i = ALPHA * V_p * (L_i / (N * D_p))^(-BETA)
# Source: Eq. (7), Results section, p. 015179-8.
ALPHA = 0.0326
BETA = 0.966

# ---------------------------------------------------------------------------
# Heights above the propeller plane [m]
# ---------------------------------------------------------------------------

# Source: Results, p. 015179-8 ("30 induced velocity magnitude values were
# extracted ... at 0.5, 1.0, and 1.5 m above the propeller plane (Table IV)").
HEIGHTS = [0.5, 1.0, 1.5]

# ---------------------------------------------------------------------------
# Drone parameters
# ---------------------------------------------------------------------------

DRONES = {
    "M300": {
        # Number of rotors. Source: Introduction, p. 015179-2
        # ("a M300 (quadcopter)"); also Table I (p. 015179-2, "4") and
        # Table V (p. 015179-12, motors M1-M4).
        "n_rotors": 4,
        # Propeller diameter [m]. Source: Discussion, p. 015179-10
        # ("the quadcopter M300 (payload 2.6 kg, D = 0.533 m)").
        "d_prop": 0.533,
        # Drone mass without payload [kg]. Source: end of Materials and
        # Methods, p. 015179-5 ("measured at 6.35 kg, 10.25 kg and 32.05 kg
        # for M300, M600, and T30, respectively").
        "mass": 6.35,
    },
    "M600": {
        # Source: Introduction, p. 015179-2 ("a M600 (hexacopter)");
        # also Table I (p. 015179-2, "6") and Table V (motors M1-M6).
        "n_rotors": 6,
        # Source: Discussion, p. 015179-10
        # ("the hexacopter M600 (payload 6 kg, D = 0.533 m)").
        "d_prop": 0.533,
        # Source: p. 015179-5 (see above).
        "mass": 10.25,
    },
    "T30": {
        # Source: Introduction, p. 015179-2 ("the hexacopter Agras T30");
        # also Table V (motors M1-M6).
        "n_rotors": 6,
        # Source: Discussion, p. 015179-10
        # ("the T30 (payload 13 kg, D = 0.965 m)").
        "d_prop": 0.965,
        # Source: p. 015179-5 (see above).
        "mass": 32.05,
    },
}

# ---------------------------------------------------------------------------
# CFD maximum velocity magnitudes [m/s] per payload and height
# ---------------------------------------------------------------------------

# Source: Table IV, p. 015179-8, columns "0.5 m", "1 m", "1.5 m" of
# "Maximum velocity magnitude at [horizontal] plane above spinning propellers".
# Payloads: "Load (kg)" column of Table IV; also p. 015179-5 ("additional
# weights were used: 1, 2, and 2.6 kg for the M300; 2, 4, and 6 kg for the
# M600; and 6, 8, 13, and 18 kg for the T30").
# Format: {drone: {payload [kg]: [V(0.5 m), V(1.0 m), V(1.5 m)]}}
TABLE_IV = {
    "M300": {
        1.0: [0.85, 0.40, 0.23],
        2.0: [1.01, 0.46, 0.25],
        2.6: [1.06, 0.48, 0.27],
    },
    "M600": {
        2.0: [1.37, 0.68, 0.40],
        4.0: [1.47, 0.73, 0.43],
        6.0: [1.56, 0.78, 0.45],
    },
    "T30": {
        6.0: [1.88, 0.94, 0.61],
        8.0: [1.95, 0.98, 0.64],
        13.0: [2.09, 1.05, 0.68],
        18.0: [2.23, 1.12, 0.73],
    },
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def propeller_velocity(total_mass, n_rotors, d_prop):
    """V_p of Eq. (1): sqrt(W / (2 rho N A_p)), with W = m g including payload
    and A_p = pi D_p^2 / 4 (disk area, cf. Eq. (3))."""
    weight = total_mass * G
    disk_area = math.pi * d_prop**2 / 4.0
    return math.sqrt(weight / (2.0 * RHO * n_rotors * disk_area))


def eckert_model(height, total_mass, n_rotors, d_prop):
    """V_i of Eq. (7)."""
    v_p = propeller_velocity(total_mass, n_rotors, d_prop)
    return ALPHA * v_p * (height / (n_rotors * d_prop)) ** (-BETA)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def eckert_comparison() -> List[str]:
    """
    Errors of the hover model of Eckert et al., Eq. (7), against the maximum velocity magnitudes of their CFD
    (Table IV of [12]): per instance, per height (RMSE, MAE and maximum error) and over all instances.
    Returns:
        lines (List[str]): Printed tables.
    """
    lines = []
    rows = []  # (drone, payload, height, v_cfd, v_model, error)
    for drone, params in DRONES.items():
        for payload, v_cfd_heights in TABLE_IV[drone].items():
            total_mass = params["mass"] + payload
            for height, v_cfd in zip(HEIGHTS, v_cfd_heights):
                v_model = eckert_model(
                    height, total_mass, params["n_rotors"], params["d_prop"]
                )
                rows.append((drone, payload, height, v_cfd, v_model, v_model - v_cfd))

    # Per-instance table
    lines.append(f"{'Drone':<6}{'Load':>6}{'L':>6}{'CFD':>8}{'Model':>8}{'Error':>8}{'Rel.':>8}")
    lines.append(f"{'':<6}{'[kg]':>6}{'[m]':>6}{'[m/s]':>8}{'[m/s]':>8}{'[m/s]':>8}{'[%]':>8}")
    for drone, payload, height, v_cfd, v_model, err in rows:
        lines.append(
            f"{drone:<6}{payload:>6.1f}{height:>6.1f}{v_cfd:>8.2f}"
            f"{v_model:>8.3f}{err:>8.3f}{100 * err / v_cfd:>8.1f}"
        )

    # Per-height statistics
    lines.append("\nPer height:")
    lines.append(f"{'L [m]':>6}{'RMSE':>8}{'MAE':>8}{'Max|e|':>8}")
    for height in HEIGHTS:
        errs = [r[5] for r in rows if r[2] == height]
        rmse = math.sqrt(sum(e**2 for e in errs) / len(errs))
        mae = sum(abs(e) for e in errs) / len(errs)
        lines.append(f"{height:>6.1f}{rmse:>8.3f}{mae:>8.3f}{max(abs(e) for e in errs):>8.3f}")

    # Overall RMSE over all 30 instances
    errs = [r[5] for r in rows]
    rmse_all = math.sqrt(sum(e**2 for e in errs) / len(errs))
    mae_all = sum(abs(e) for e in errs) / len(errs)
    lines.append(f"\nAll {len(errs)} instances: RMSE = {rmse_all:.3f} m/s, MAE = {mae_all:.3f} m/s")
    return lines


# ===================================================================================================================
# Proposed model: error in the horizontal planes above the drone
# ===================================================================================================================
# Point-wise metrics of Metrics (errors in m/s, the larger the worse) and their names in the figure
METRIC_NAMES = {"rmse": "RMSE", "rmse_mag": "MAG", "mae": "MAE", "mae_mag": "MAE (magnitude)"}
# Regions of Metrics with points above the drone ("far" is below the drone only)
REGIONS = ["all", "near", "above"]


def strict_max(
    values: np.ndarray,
) -> float:
    """
    Maximum that propagates missing values, as strict_mean: NaN if any value is NaN (or there are no values).
    Args:
        values (np.ndarray): Values, may contain NaN.
    Returns:
        maximum (float): Maximum of all values, or NaN (without warning) if any value is NaN or there are no values.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return float('nan')
    return float(values.max())


# Reductions of the errors of a plane over the crossflows or the drones and their names in the figure
REDUCTIONS = {"mean": (strict_mean, "Mean"), "max": (strict_max, "Max.")}
# Reductions of the point-wise errors over the points of a plane: label of the error ({metric}: metric name) and
# title of the position subplot (None: no position subplot)
PLANE_REDUCTIONS = {
    "max": ("Max. {metric}", "Position of the max. {metric}"),
    "mean": ("Mean {metric}", None),
    "max_pos": ("{metric} at the max. velocity", "Position of the max. velocity magnitude"),
}


def plane_error_above(
    model: QuadFlowBase,
    rs_velocity_params: Any,
    centerline_params: Dict[str, float],
    drone_type: str,
    crossflows: List[float],
    metric: str,
    region: str,
    components: List[int],
    horizontal_range: float,
    far_field_threshold: float,
    near_far_field_threshold: float,
    plane_reduction: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Point-wise error between the prediction and the OpenFOAM data of every horizontal plane above the drone
    (scaled z > 0), for every crossflow, reduced over the plane. The point-wise error of a grid point is the metric of
    Metrics evaluated at that point only (e.g. rmse: sqrt(mean_c((pred_c - gt_c)^2)) over the components c, rmse_mag:
    |‖pred‖ - ‖gt‖|). The reduction is taken over the points of the plane in the region and within the horizontal range
    with valid (finite) prediction and ground truth:
        max: maximum error, at the point with the maximum error.
        mean: mean error, at the point with the maximum error.
        max_pos: error at the point with the maximum OpenFOAM velocity magnitude ‖gt‖ (all three components).
    Also returns the scaled position of that point.
    Args:
        model (QuadFlowBase): Model.
        rs_velocity_params (Any): Model parameters.
        centerline_params (Dict[str, float]): {"a", "b", "c"} of the training model, or None.
        drone_type (str): Drone type.
        crossflows (List[float]): Crossflows [Nw].
        metric (str): Point-wise metric of Metrics, one of METRIC_NAMES.
        region (str): Region of Metrics in which the points are evaluated, one of REGIONS.
        components (List[int]): Components of the point-wise error (0: U, 1: V, 2: W).
        horizontal_range (float): Only the points with scaled |x| <= horizontal_range and |y| <= horizontal_range
            are evaluated.
        far_field_threshold (float): Scaled distance to the drone separating the near and far field above the drone
            (near_above_field_threshold of Metrics), only used by the regions near and above.
        near_far_field_threshold (float): near_far_field_threshold of Metrics (only used below the drone).
        plane_reduction (str): Reduction over the points of a plane, one of PLANE_REDUCTIONS.
    Returns:
        zs_scaled (np.ndarray): Scaled heights of the planes above the drone [Nz_above].
        plane_error (np.ndarray): Reduced point-wise error of every crossflow and plane in m/s [Nw, Nz_above],
            NaN for planes without valid points.
        xys_scaled (np.ndarray): Scaled x and y position of the point with the maximum error (max, mean) or the
            maximum velocity magnitude (max_pos) [Nw, Nz_above, 2], NaN for planes without valid points.
    """
    dataset_drone = load_dataset_drone(
        crossflows=crossflows,
        drone_type=drone_type,
        data_types=["xyz", "uvw"],
    )
    xyzs = dataset_drone["xyz"]                                         # [Nw, Nx, Ny, Nz, 3]
    uvws_gt = dataset_drone["uvw"]                                      # [Nw, Nx, Ny, Nz, 3]
    if any(not np.array_equal(xyzs[0], xyzs[i]) for i in range(1, len(xyzs))):
        raise ValueError(f"The crossflows of {drone_type} have different grids.")

    # Planes above the drone, cropped to the horizontal range (same grid for every crossflow)
    xs_scaled = model.scale_xyzs(xyzs=xyzs[0, :, 0, 0], drone_type=drone_type)[:, 0]  # [Nx]
    ys_scaled = model.scale_xyzs(xyzs=xyzs[0, 0, :, 0], drone_type=drone_type)[:, 1]  # [Ny]
    zs_scaled = model.scale_xyzs(xyzs=xyzs[0, 0, 0], drone_type=drone_type)[:, 2]     # [Nz]
    above = zs_scaled > 0                                               # [Nz]
    sel = np.ix_(np.abs(xs_scaled) <= horizontal_range, np.abs(ys_scaled) <= horizontal_range, above)
    xyzs_above = xyzs[:, sel[0], sel[1], sel[2]]                        # [Nw, Nx_range, Ny_range, Nz_above, 3]
    uvws_gt_above = uvws_gt[:, sel[0], sel[1], sel[2]]                  # [Nw, Nx_range, Ny_range, Nz_above, 3]

    uvws_pred, _ = model.predict(
        xyzs=xyzs_above,
        crossflows=dataset_drone["wind_vels"],
        rs_velocity_params=rs_velocity_params,
        drone_type=drone_type,
        time_record={},
        centerline_params=centerline_params,
    )                                                                   # [Nw, Nx, Ny, Nz_above, 3]

    # Point-wise error of the valid points in the region, NaN elsewhere: every point is passed to Metrics as a separate
    # velocity field [N, 1, 1, 1, 3], so that it returns one value per point
    Nw, Nx, Ny, Nz_above, _ = xyzs_above.shape
    xyzs_above_scaled = model.scale_xyzs(xyzs=xyzs_above, drone_type=drone_type)  # [Nw, Nx, Ny, Nz_above, 3]
    metrics = Metrics(
        near_far_field_threshold=near_far_field_threshold,
        near_above_field_threshold=far_field_threshold,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # nanmean of the points outside the region
        error = metrics(
            uvws_pred=uvws_pred.reshape(-1, 1, 1, 1, 3),
            uvws_gt=uvws_gt_above.reshape(-1, 1, 1, 1, 3),
            metric_list=[metric],
            region_list=[region],
            xyzs=xyzs_above_scaled.reshape(-1, 1, 1, 1, 3),
            components=components,
        )[metric][region].reshape(Nw, Nx, Ny, Nz_above)           # [Nw, Nx, Ny, Nz_above]
    valid = np.isfinite(error)                                          # [Nw, Nx, Ny, Nz_above]

    # Point with the maximum error, or the maximum OpenFOAM velocity magnitude (max_pos), of every crossflow and plane
    # (index into the flattened x-y plane)
    error_flat = np.where(valid, error, -np.inf).reshape(Nw, Nx * Ny, Nz_above)  # [Nw, Nx*Ny, Nz_above]
    if plane_reduction == "max_pos":
        speed_gt = np.linalg.norm(uvws_gt_above, axis=-1)               # [Nw, Nx, Ny, Nz_above]
        select_flat = np.where(valid, speed_gt, -np.inf).reshape(Nw, Nx * Ny, Nz_above)  # [Nw, Nx*Ny, Nz_above]
    else:
        select_flat = error_flat
    idx_max = np.argmax(select_flat, axis=1)[:, None]                   # [Nw, 1, Nz_above]
    xys_flat = xyzs_above_scaled[..., :2].reshape(Nw, Nx * Ny, Nz_above, 2)
    xys_scaled = np.take_along_axis(xys_flat, idx_max[..., None], axis=1)[:, 0]  # [Nw, Nz_above, 2]

    if plane_reduction in ("max", "max_pos"):
        plane_error = np.take_along_axis(error_flat, idx_max, axis=1)[:, 0]     # [Nw, Nz_above]
    elif plane_reduction == "mean":
        num_valid = valid.sum(axis=(1, 2))                              # [Nw, Nz_above]
        plane_error = np.where(valid, error, 0.0).sum(axis=(1, 2)) / np.maximum(num_valid, 1)  # [Nw, Nz_above]
    else:
        raise ValueError(f"Unknown plane_reduction '{plane_reduction}'. Options: {list(PLANE_REDUCTIONS)}.")

    no_valid = ~valid.any(axis=(1, 2))                                  # [Nw, Nz_above] planes without valid points
    plane_error[no_valid] = np.nan
    xys_scaled[no_valid] = np.nan
    return zs_scaled[above], plane_error, xys_scaled


def interp_strict(
    zs_common: np.ndarray,
    zs: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """
    Linear interpolation that propagates missing values: NaN where a neighbouring value is NaN.
    Args:
        zs_common (np.ndarray): Heights to interpolate at, within [zs.min(), zs.max()] [M].
        zs (np.ndarray): Increasing heights of the values [N].
        values (np.ndarray): Values, may contain NaN [N].
    Returns:
        values_common (np.ndarray): Interpolated values [M].
    """
    missing = np.isnan(values)
    values_common = np.interp(zs_common, zs, np.where(missing, 0.0, values))     # [M]
    values_common[np.interp(zs_common, zs, missing.astype(np.float64)) > 0] = np.nan
    return values_common


def plane_error_figure(
    fig_name: str,
    fig_cfg: Dict[str, Any],
    configs: Dict[str, Any],
    consts: Dict[str, Any],
    length_label: str,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Figure of the point-wise error of every horizontal plane above the drone, reduced over the plane, the
    crossflows and the drones, as a function of the height (configs['plotting']['rmse_height'][fig_name]).
    Args:
        fig_name (str): Name of the figure.
        fig_cfg (Dict[str, Any]): Configuration of the figure.
        configs (Dict[str, Any]): Configuration dictionary.
        consts (Dict[str, Any]): Constants dictionary.
        length_label (str): Symbol of the length scale, e.g. D.
    Returns:
        zs_common (np.ndarray): [Nz_common] heights z/l of the curve reduced over the drones.
        error_drones (np.ndarray): [Nz_common] error reduced over the drones [m/s].
        error_label (str): Name of the error.
    """
    drones = fig_cfg['drones']
    if not (len(drones) == len(fig_cfg['names']) == len(fig_cfg['colors']) == len(fig_cfg['markers'])):
        raise ValueError(f"drones, names, colors and markers must have the same length in figure '{fig_name}'.")
    metric = fig_cfg['metric']
    if metric not in METRIC_NAMES:
        raise ValueError(f"Unknown metric '{metric}' in figure '{fig_name}'. Options: {list(METRIC_NAMES)}.")
    metric_name = METRIC_NAMES[metric]
    region = fig_cfg['region']
    if region not in REGIONS:
        raise ValueError(f"Region '{region}' in figure '{fig_name}' has no points above the drone. Options: {REGIONS}.")
    crossflow_reduction = fig_cfg['crossflow_reduction']
    if crossflow_reduction not in REDUCTIONS:
        raise ValueError(f"Unknown crossflow_reduction '{crossflow_reduction}' in figure '{fig_name}'. "
                         f"Options: {list(REDUCTIONS)}.")
    reduce_crossflows, reduction_name = REDUCTIONS[crossflow_reduction]
    drone_reduction = fig_cfg['drone_reduction']
    if drone_reduction not in REDUCTIONS:
        raise ValueError(f"Unknown drone_reduction '{drone_reduction}' in figure '{fig_name}'. "
                         f"Options: {list(REDUCTIONS)}.")
    reduce_drones, drone_reduction_name = REDUCTIONS[drone_reduction]
    plane_reduction = fig_cfg['plane_reduction']
    if plane_reduction not in PLANE_REDUCTIONS:
        raise ValueError(f"Unknown plane_reduction '{plane_reduction}' in figure '{fig_name}'. "
                         f"Options: {list(PLANE_REDUCTIONS)}.")
    error_label, positions_title = (s.format(metric=metric_name) if s else s
                                    for s in PLANE_REDUCTIONS[plane_reduction])
    plot_positions = positions_title is not None

    model, rs_velocity_params, centerline_params = load_model(
        name=fig_cfg['training_model'],
        configs=configs,
        consts=consts,
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
    )

    horizontal_range = fig_cfg['horizontal_range']
    if plot_positions:
        fig, (ax_error, ax_pos) = plt.subplots(ncols=2, figsize=get_figsize(fig_cfg, default=(11, 4.5)),
                                               layout='constrained')
    else:
        fig, ax_error = plt.subplots(figsize=get_figsize(fig_cfg, default=(5.5, 4.5)), layout='constrained')
    positions: List[Tuple[np.ndarray, np.ndarray]] = []    # per drone: positions [M, 2] and error [M]
    curves: List[Tuple[np.ndarray, np.ndarray]] = []       # per drone: heights [Nz_above] and error [Nz_above]
    for drone_type, name, color, marker in zip(drones, fig_cfg['names'], fig_cfg['colors'], fig_cfg['markers']):
        zs_scaled, plane_error, xys_scaled = plane_error_above(
            model=model,
            rs_velocity_params=rs_velocity_params,
            centerline_params=centerline_params,
            drone_type=drone_type,
            crossflows=fig_cfg['crossflows'],
            metric=metric,
            region=region,
            components=fig_cfg['components'],
            horizontal_range=horizontal_range,
            far_field_threshold=fig_cfg['far_field_threshold'],
            near_far_field_threshold=configs['evaluation']['near_far_field_threshold'],
            plane_reduction=plane_reduction,
        )                                                           # [Nz_above], [Nw, Nz_above], [Nw, Nz_above, 2]

        # Mean or maximum over the crossflows (NaN if any crossflow has no valid point in the plane)
        plane_error_reduced = np.array([reduce_crossflows(plane_error[:, k]) for k in range(len(zs_scaled))])  # [Nz_above]
        if np.isnan(plane_error_reduced).any():
            logging.warning(f"{drone_type}: no {crossflow_reduction} over the crossflows for the planes at "
                            f"z/{length_label} = {np.round(zs_scaled[np.isnan(plane_error_reduced)], 3).tolist()} "
                            f"(NaN for some crossflows)")
        logging.info(f"{drone_type}: {len(zs_scaled)} planes above the drone, {crossflow_reduction} over the "
                     f"crossflows of the {error_label} [m/s] per z/{length_label}:")
        for z, value in zip(zs_scaled, plane_error_reduced):
            logging.info(f"    z/{length_label} = {z:.3f}: {value:.4f}")

        ax_error.plot(zs_scaled, plane_error_reduced, color=color, marker=marker, markersize=4, linewidth=1.5,
                      label=name)
        curves.append((zs_scaled, plane_error_reduced))

        # Positions of the maximum errors (or velocities) of all crossflows in the planes of the plotted curve
        plotted = np.isfinite(plane_error_reduced)                               # [Nz_above]
        positions.append((
            xys_scaled[:, plotted].reshape(-1, 2),                               # [Nw*Nz_plotted, 2]
            plane_error[:, plotted].reshape(-1),                                 # [Nw*Nz_plotted]
        ))

    # Mean or maximum over the drones (NaN if any drone is NaN). The drones have different scaled planes, so every
    # curve is linearly interpolated onto a common grid over the heights covered by all drones, with the finest
    # plane spacing of the drones.
    z_min = max(zs.min() for zs, _ in curves)
    z_max = min(zs.max() for zs, _ in curves)
    dz = min(np.diff(zs).min() for zs, _ in curves)
    zs_common = z_min + dz * np.arange(int(np.floor((z_max - z_min) / dz + 1e-9)) + 1)  # [Nz_common]
    errors_common = np.stack([interp_strict(zs_common, zs, errors) for zs, errors in curves])  # [Nd, Nz_common]
    error_drones = np.array([reduce_drones(errors_common[:, k]) for k in range(len(zs_common))])  # [Nz_common]
    logging.info(f"{drone_reduction} over the drones of the {error_label} [m/s] per z/{length_label}:")
    for z, value in zip(zs_common, error_drones):
        logging.info(f"    z/{length_label} = {z:.3f}: {value:.4f}")
    ax_error.plot(zs_common, error_drones, color='black', linewidth=2.0,
                  label=f"{drone_reduction_name} over the drones")

    ax_error.set_xlabel(f"$z/{length_label}$")
    ax_error.set_ylabel(f"{error_label} [m/s]")
    ax_error.set_title(f"{reduction_name} over the freestream speeds")
    ax_error.set_xlim(left=0)
    ax_error.set_ylim(bottom=0)
    ax_error.grid(True, alpha=0.3)
    ax_error.legend()

    if plot_positions:
        # Positions of the maximum errors (or velocities): marker area proportional to the error at that position
        # (same scale for all drones)
        max_size = 100                                              # marker area of the largest error
        error_ref = max(values.max() for _, values in positions)
        for (xys_plotted, values), name, color in zip(positions, fig_cfg['names'], fig_cfg['colors']):
            ax_pos.scatter(xys_plotted[:, 0], xys_plotted[:, 1], s=max_size * values / error_ref, color=color,
                           marker='o', alpha=0.5, linewidths=0, label=name)
        size_values = [v for v in MaxNLocator(nbins=4).tick_values(0, error_ref) if 0 < v <= error_ref]
        size_handles = [ax_pos.scatter([], [], s=max_size * v / error_ref, color='gray', marker='o', alpha=0.5,
                                       linewidths=0) for v in size_values]
        # Figure legend outside the axes: the constrained layout reserves its space within the figure size
        fig.legend(size_handles, [f"{v:g}" for v in size_values], title=f"{error_label}\n[m/s]",
                   loc='outside right center', labelspacing=1.2, frameon=False)

        ax_pos.set_xlabel(f"$x/{length_label}$")
        ax_pos.set_ylabel(f"$y/{length_label}$")
        ax_pos.set_xlim(-horizontal_range, horizontal_range)
        ax_pos.set_ylim(-horizontal_range, horizontal_range)
        ax_pos.set_aspect('equal')
        ax_pos.set_title(positions_title)
        ax_pos.grid(True, alpha=0.3)
        drone_legend = ax_pos.legend(loc='upper right')
        for handle in drone_legend.legend_handles:
            handle.set_sizes([30])                                  # identity only, not the error

    save_path = fig_cfg['save_path']
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=600)
    logging.info(f"Saved figure to {save_path}")
    plt.close(fig)
    del model, rs_velocity_params
    return zs_common, error_drones, error_label


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    configs, consts = load_configs(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
    )
    length_scale = configs['model']['scale_configs']['length_scale']
    length_label = {'motor2motor_distance': 'D', 'rotor_diameter': 'd'}[length_scale]
    cmp_cfgs = configs['eckert_comparison']

    # Hover model of Eckert et al. against their CFD
    summary = ["Hover model of Eckert et al. [12], Eq. (7), against the maximum velocity magnitude of their CFD "
               "(Table IV of [12]):"]
    eckert_lines = eckert_comparison()
    print("\n".join(eckert_lines))
    summary += eckert_lines

    # Proposed model: error of the velocity magnitude at the maximum velocity of every plane above the drone
    curves = {}
    for fig_name, fig_cfg in configs['plotting']['rmse_height'].items():
        curves[fig_name] = plane_error_figure(
            fig_name=fig_name,
            fig_cfg=fig_cfg,
            configs=configs,
            consts=consts,
            length_label=length_label,
        )

    # Proposed model at the planes equivalent to the heights of [12]: the plane of the curve (reduced over the drones)
    # closest to height / length scale of the drone of [12]
    zs_common, error_drones, error_label = curves[cmp_cfgs['figure']]
    summary += ["", f"Proposed model ({error_label}, {cmp_cfgs['figure']}), at the planes equivalent to the heights "
                f"of [12] ({length_label} = {1e3 * cmp_cfgs['length_scale']:g} mm), nearest plane of the curve:",
                f"{'L [m]':>6}{f'z/{length_label}':>8}{'plane':>8}{'error':>8}"]
    for height in cmp_cfgs['heights']:
        z = height / cmp_cfgs['length_scale']
        k = int(np.argmin(np.abs(zs_common - z)))
        summary.append(f"{height:>6.1f}{z:>8.3f}{zs_common[k]:>8.3f}{error_drones[k]:>8.3f}")
    logging.info("\n" + "\n".join(summary))

    os.makedirs(os.path.dirname(cmp_cfgs['save_path']), exist_ok=True)
    with open(cmp_cfgs['save_path'], 'w') as f:
        f.write("\n".join(summary) + "\n")
    logging.info(f"Saved the summary to {cmp_cfgs['save_path']}")


if __name__ == "__main__":
    main()
