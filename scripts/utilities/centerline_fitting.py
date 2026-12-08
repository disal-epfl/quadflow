"""
Fitting of the centerline parameters a, b, c (alpha, beta, gamma in Eq. (4) of the paper) to the wake trajectories
extracted from the training data (see scripts/ral_2026/sec5a_fit_centerline.py and scripts/ral_2026/sec5d1_cross_validation.py).
"""
import os
import sys
import logging
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brute

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from quadflow_python_interface import QuadFlow

def vorticity(uvw, x1, y1, z1):
    """3D curl of uvw [Nx, Ny, Nz, 3] on a grid with axes (x=0, y=1, z=2).

    x1, y1, z1 are the 1D coordinate vectors (lengths Nx, Ny, Nz); they may be
    non-uniformly spaced. Returns omega of shape [Nx, Ny, Nz, 3].
    """
    u, v, w = uvw[..., 0], uvw[..., 1], uvw[..., 2]

    # np.gradient(field, c0, c1, c2) -> [d/dx, d/dy, d/dz], one per axis.
    ux, uy, uz = np.gradient(u, x1, y1, z1)
    vx, vy, vz = np.gradient(v, x1, y1, z1)
    wx, wy, wz = np.gradient(w, x1, y1, z1)

    return np.stack([wy - vz,   # omega_x
                     uz - wx,   # omega_y
                     vx - uy],  # omega_z
                    axis=-1)


def extract_trajectory_cvp(
    xyzs: np.ndarray,
    uvws: np.ndarray,
    configs: Dict[str, Any]
) -> np.ndarray:
    """
    Extract trajectory for a given 2D slice.
    Args:
        xyzs: (Nx, Ny, Nz, 3) array of xyz coordinates on the slice.
        uvws: (Nx, Ny, Nz, 3) array of uvw velocities on the slice.
        configs: Dictionary containing configuration parameters, including bounds for extraction.
    Returns:
        points: (Npoints, 2) array of (x, z) coordinates of the extracted trajectory.
    """
    xc_min = configs['wake_trajectory_fitting']['extract_bounds']['min_xc']
    zc_min = configs['wake_trajectory_fitting']['extract_bounds']['min_zc']

    omega = vorticity(uvws, xyzs[:, 0, 0, 0], xyzs[0, :, 0, 1], xyzs[0, 0, :, 2])  # [Nx, Ny, Nz, 3]
    omega_norm = np.linalg.norm(omega, axis=-1)  # [Nx, Ny, Nz]

    # for every z (for every xy-plane), calculate x value of max vorticity norm
    Nz = xyzs.shape[2]
    points = []
    pos_log = True
    neg_log = True
    for k in range(Nz)[::-1]:  # iterate from largest z to smallest z

        if xyzs[0, 0, k, 2] > -2.5:  # only consider z < -2.5
            continue

        plane = omega_norm[:, :, k]  # [Nx, Ny] xy-plane at this z
        if not np.any(np.isfinite(plane)):
            continue

        mask_y_pos = xyzs[:, :, k, 1] > 0.0 # [Nx, Ny]
        mask_y_neg = xyzs[:, :, k, 1] < 0.0 # [Nx, Ny]

        half_plane_pos = np.where(mask_y_pos, plane, np.nan)
        half_plane_neg = np.where(mask_y_neg, plane, np.nan)

        # (i, j) of the maximum vorticity norm in this xy-plane (the CVP core).
        i_pos, j_pos = np.unravel_index(np.nanargmax(half_plane_pos), half_plane_pos.shape)
        i_neg, j_neg = np.unravel_index(np.nanargmax(half_plane_neg), half_plane_neg.shape)

        if (xyzs[i_pos, j_pos, k, 0] < xc_min) or (xyzs[i_pos, j_pos, k, 2] < zc_min):
            pos_log = False
        if (xyzs[i_neg, j_neg, k, 0] < xc_min) or (xyzs[i_neg, j_neg, k, 2] < zc_min):
            neg_log = False

        if pos_log and xyzs[i_pos, j_pos, k, 0] < 0.0:
            points.append((xyzs[i_pos, j_pos, k, 0], xyzs[i_pos, j_pos, k, 2]))  # (x, z) of the core
        if neg_log and xyzs[i_neg, j_neg, k, 0] < 0.0:
            points.append((xyzs[i_neg, j_neg, k, 0], xyzs[i_neg, j_neg, k, 2]))  # (x, z) of the core

        if (not pos_log) and (not neg_log):
            break

    return np.array(points) if points else np.empty((0, 2))

def extract_trajectory_velocity(
    xyzs: np.ndarray,
    uvws: np.ndarray,
    configs: Dict[str, Any]
) -> np.ndarray:
    """
    Extract trajectory by finding the maximum velocity norm in each y half-plane at each z-level.
    Args:
        xyzs: (Nx, Ny, Nz, 3) array of xyz coordinates.
        uvws: (Nx, Ny, Nz, 3) array of uvw velocities.
        configs: Dictionary containing configuration parameters, including bounds for extraction.
    Returns:
        points: (Npoints, 2) array of (x, z) coordinates of the extracted trajectory.
    """
    xc_min = configs['wake_trajectory_fitting']['extract_bounds']['min_xc']
    zc_min = configs['wake_trajectory_fitting']['extract_bounds']['min_zc']
    near_far_field_threshold = configs['evaluation']['near_far_field_threshold']

    vel_norm = np.linalg.norm(uvws, axis=-1)  # [Nx, Ny, Nz]

    Nz = xyzs.shape[2]
    points = []
    for k in range(Nz)[::-1]:

        if xyzs[0, 0, k, 2] > 0.0:
            continue

        plane = vel_norm[:, :, k]  # [Nx, Ny]
        if not np.any(np.isfinite(plane)):
            continue

        i, j = np.unravel_index(np.nanargmax(plane), plane.shape)

        # consider only far field
        if np.sqrt(xyzs[i, j, k, 0]**2 + xyzs[i, j, k, 1]**2 + xyzs[i, j, k, 2]**2) < near_far_field_threshold: 
            continue

        # stop if jet exits the domain
        if (xyzs[i, j, k, 0] < xc_min) or (xyzs[i, j, k, 2] < zc_min):
            break

        points.append((xyzs[i, j, k, 0], xyzs[i, j, k, 2]))

    return np.array(points) if points else np.empty((0, 2))


def extract_trajectory(
    xyzs: np.ndarray,
    uvws: np.ndarray,
    configs: Dict[str, Any],
) -> np.ndarray:
    method = configs['wake_trajectory_fitting']['method']
    if method == "cvp":
        return extract_trajectory_cvp(xyzs, uvws, configs)
    if method == "velocity":
        return extract_trajectory_velocity(xyzs, uvws, configs)

    raise NotImplementedError(f"Method {method} not implemented.")

def model_centerline_curve(
    zcs: np.ndarray,
    induced_vels: np.ndarray,
    wind_vels: np.ndarray,
    a: float,
    b: float,
    c: float,
) -> np.ndarray:

    scale = (induced_vels / wind_vels) ** c
    xcs = - np.power(-zcs / (scale * a), (1.0 / b))
    return xcs



def objective(
    params: np.ndarray,
    samples: np.ndarray,
    xcs: np.ndarray,
    w: np.ndarray,
    num_samples: int = 512,
    min_zc: float = -15.0,
) -> float:
    """Weighted mean squared point-to-curve distance.

    For every (induced_vel, wind_vel) group, a dense centerline lookup table is
    built; each measurement point in that group is matched to its closest table
    point, and the residual is that minimal (perpendicular) distance.

    Args:
        params: (a, b, c) centerline parameters being optimized.
        samples: (N, 3) array of [zc, induced_vel, wind_vel] per ground-truth point.
        xcs: (N,) ground-truth xc for each sample.
        w: (N,) per-sample weights.
        num_samples: number of points in each dense centerline lookup table.
        min_zc: most-negative zc sampled for the lookup tables.
    Returns:
        Weighted mean squared closest-point distance (penalty if params invalid).
    """
    a, b, c = params
    if a <= 1e-3 or b <= 1e-3 or b > 2.0 or c < 0.0:
        raise ValueError(f"Invalid parameters: a={a}, b={b}, c={c}")

    zcs = samples[:, 0]
    induced_vel = samples[:, 1]
    wind_vel = samples[:, 2]

    # Dense zc grid for the lookup tables (same sampling as the Rust model).
    step = min_zc / num_samples
    zc_table = np.arange(1, num_samples + 1) * step  # (num_samples,), in [min_zc, 0)

    d2_min = np.empty_like(xcs, dtype=float)
    for ivk, wvk in np.unique(np.stack([induced_vel, wind_vel], axis=1), axis=0):
        m = (induced_vel == ivk) & (wind_vel == wvk)

        # 1) dense centerline lookup table for this (induced_vel, wind_vel) group.
        xc_table = model_centerline_curve(
            zcs=zc_table, induced_vels=ivk, wind_vels=wvk, a=a, b=b, c=c,
        )
        if not np.all(np.isfinite(xc_table)):
            raise ValueError(f"Invalid parameters: a={a}, b={b}, c={c}")

        # 2) squared distance from each measurement (xc, zc) to the closest table point.
        dx = xcs[m][:, None] - xc_table[None, :]
        dz = zcs[m][:, None] - zc_table[None, :]
        d2_min[m] = np.min(dx * dx + dz * dz, axis=1)

    # 3) weighted residual from the minimal distances (mean squared distance).
    return float(np.sum(w * d2_min) / np.sum(w))


def centerline_plot(
    ax: plt.Axes,
    a: float,
    b: float,
    c: float,
    induced_vel: float,
    wind_vel: float,
    min_zc: float,
    num_samples: int,
    x_min: float,
    z_max: float,
    label: str = "Rust centerline",
    color: str = "black",
    **plot_kwargs,
) -> None:
    """Plot the Rust centerline on the given axis (in normalized coordinates).

    Args:
        ax: Matplotlib axis to draw on (x-axis = x, y-axis = z).
        a: Power-law coefficient (``CenterlineParams.a``).
        b: Power-law exponent (``CenterlineParams.b``).
        c: Velocity-ratio exponent of the scale factor (``CenterlineParams.c``).
        induced_vel: Induced (jet-exit) velocity ``v_i`` [m/s]. Use the same value
            as the Rust prediction, i.e. ``centerline.vel_induced()``.
        wind_vel: Free-stream wind velocity ``v_w`` [m/s] for this slice.
        min_zc: Most-negative ``zc`` sampled (``CenterlineConfigs.min_zc``).
        num_samples: Number of samples for the negative branch
            (``CenterlineConfigs.num_samples``).
        x_min: Left edge of the plotting region; the negative branch is clipped to
            ``xc >= x_min`` so it does not blow up the axis limits.
        z_max: Top of the positive (vertical) branch.
        label: Legend label.
        color: Line color.
        **plot_kwargs: Forwarded to ``ax.plot`` (e.g. ``linestyle``).
    """

    step = min_zc / num_samples
    zc_neg = np.arange(1, num_samples + 1) * step

    xc_neg = model_centerline_curve(
        zcs=zc_neg,
        induced_vels=induced_vel,
        wind_vels=wind_vel,
        a=a,
        b=b,
        c=c,
    )

    # Keep only the part inside the plotting region (curve runs off to -inf in x).
    keep = xc_neg >= x_min
    xc_neg = xc_neg[keep]
    zc_neg = zc_neg[keep]

    # Positive branch: vertical line xc = 0 for zc in [0, z_max] (`pos_centerline`).
    zc_pos = np.linspace(0.0, z_max, 100)
    xc_pos = np.zeros_like(zc_pos)

    # Stitch into a single path from the deepest point up to z_max
    # (reverse the negative branch so zc runs from min_zc up to 0).
    xc = np.concatenate([xc_neg[::-1], xc_pos])
    zc = np.concatenate([zc_neg[::-1], zc_pos])

    # Draw without letting the centerline rescale the velocity-field axes.
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.plot(xc, zc, label=label, **plot_kwargs, color=color, linewidth=1.5)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)



def merge_drone_data(
    datasets_train: Dict[str, Dict[str, Dict[str, np.ndarray]]],
) -> Dict[str, Dict[float, Dict[str, np.ndarray]]]:
    """
    Merge the training data of all training groups per drone and crossflow.
    The same drone can appear in several groups; its data for a given crossflow is identical in all of them.
    Args:
        datasets_train: datasets_train[group][drone] = {"xyzs": [Nw, Nx, Ny, Nz, 3], "uvws": [Nw, Nx, Ny, Nz, 3],
            "crossflows": [Nw]}.
    Returns:
        drone_data: drone_data[drone][crossflow] = {"xyzs": [Nx, Ny, Nz, 3], "uvws": [Nx, Ny, Nz, 3]},
            crossflows sorted in increasing order.
    """
    drone_data: Dict[str, Dict[float, Dict[str, np.ndarray]]] = {}
    for group in datasets_train.values():
        for drone_type, data in group.items():
            drone_data.setdefault(drone_type, {})
            for crossflow, xyzs, uvws in zip(data['crossflows'], data['xyzs'], data['uvws']):
                drone_data[drone_type].setdefault(float(crossflow), {"xyzs": xyzs, "uvws": uvws})

    return {
        drone_type: dict(sorted(per_cf.items()))
        for drone_type, per_cf in drone_data.items()
    }


def centerline_bounds_group(
    configs: Dict[str, Any],
    group_idx: int,
) -> Dict[str, float]:
    """
    Search bounds of the centerline parameters for one training group.
    Each entry of configs['wake_trajectory_fitting']['centerline_bounds'] is either a scalar (same value for
    every group) or a list with one value per group in configs['wake_trajectory_fitting']['training_models'].
    Args:
        configs: configuration dictionary.
        group_idx: index of the group in configs['wake_trajectory_fitting']['training_models'].
    Returns:
        bounds: {"a_min", "a_max", "a_step", "b_min", ..., "c_step"} for this group.
    """
    training_models = configs['wake_trajectory_fitting']['training_models']
    bounds = {}
    for key, value in configs['wake_trajectory_fitting']['centerline_bounds'].items():
        if isinstance(value, (list, tuple)):
            if len(value) != len(training_models):
                raise ValueError(f"centerline_bounds.{key} has {len(value)} values, but training_models has "
                                 f"{len(training_models)} groups.")
            value = value[group_idx]
        bounds[key] = float(value)
    return bounds


def fit_centerline_group(
    group_name: str,
    group_cfg: Dict[str, Any],
    trajectories: Dict[str, Dict[float, np.ndarray]],
    quadflow: QuadFlow,
    bounds: Dict[str, float],
    workers: int = 1,
) -> Dict[str, float] | None:
    """
    Fit the centerline parameters a, b, c to the extracted trajectories of one training group.
    Every drone has the same total weight, and within a drone every crossflow has the same weight.
    Args:
        group_name: name of the training group.
        group_cfg: configuration of the training group (configs['data']['training'][group_name]).
        trajectories: trajectories[drone][crossflow] = (Npoints, 2) array of extracted (x, z) points.
        quadflow: QuadFlow object used to compute the induced velocities.
        bounds: search bounds of this group (see centerline_bounds_group()).
        workers: number of processes of the brute-force search (-1: all cores).
    Returns:
        results: {"a", "b", "c", "rmse", "inside_bounds"} of the best parameters (inside_bounds: False if a parameter
            lies on the first or last grid point of its search range), or None if the group has no trajectory points.
    """
    # Trajectories of this group: drones and crossflows of the group that have extracted points
    group_crossflows = [float(cf) for cf in group_cfg['crossflows']]
    group_traj = {}
    for drone_type in group_cfg['drones']:
        pts_per_cf = {
            cf: trajectories[drone_type][cf]
            for cf in group_crossflows
            if cf in trajectories.get(drone_type, {})
        }
        if len(pts_per_cf) > 0:
            group_traj[drone_type] = pts_per_cf

    if len(group_traj) == 0:
        logging.warning(f"{group_name}: no trajectory points extracted. Skipping this group.")
        return None

    # Flatten trajectories and weights for the optimization
    n_drones = len(group_traj)
    samples = [] # [zc, induced_vel, wind_vel]
    xcs = [] # xc
    w = [] # weights
    for drone_type, pts_per_cf in group_traj.items():
        induced_vel = quadflow.calc_induced_vel(
            drone_type=drone_type,
        )
        for crossflow, pts in pts_per_cf.items():
            n_pts = pts.shape[0]
            samples.append(np.column_stack((
                pts[:, 1],                          # zc
                np.full(n_pts, induced_vel),        # induced_vel
                np.full(n_pts, crossflow),          # wind_vel
            )))
            xcs.append(pts[:, 0])  # xc
            # One weight per sample (broadcast the trajectory weight to its points).
            w.append(np.full(n_pts, 1.0 / (n_pts * len(pts_per_cf) * n_drones)))

    samples = np.concatenate(samples, axis=0)
    xcs = np.concatenate(xcs, axis=0)
    w = np.concatenate(w, axis=0)

    # Optimize the hyper-parameters a, b, c
    bc = bounds
    for p in ("a", "b", "c"):
        if not bc[f'{p}_min'] < bc[f'{p}_max']:
            raise ValueError(f"{group_name}: {p}_min={bc[f'{p}_min']} must be smaller than {p}_max={bc[f'{p}_max']}.")
    logging.info(f"{group_name}: search a in [{bc['a_min']}, {bc['a_max']}), b in [{bc['b_min']}, {bc['b_max']}), "
                 f"c in [{bc['c_min']}, {bc['c_max']})")
    ranges = (
        slice(bc['a_min'], bc['a_max'], bc['a_step']),
        slice(bc['b_min'], bc['b_max'], bc['b_step']),
        slice(bc['c_min'], bc['c_max'], bc['c_step']),
    )
    logging.info(f"{group_name}: fitting centerline to {samples.shape[0]} points "
                 f"({n_drones} drones: {list(group_traj)})")
    # Lookup tables sampled like the Rust model (min_zc is in the units of the configured length scale)
    centerline_cfgs = quadflow.configs['model']['centerline_configs']
    objective_args = (samples, xcs, w, centerline_cfgs['num_samples'], centerline_cfgs['min_zc'])
    res = brute(objective, ranges, args=objective_args, finish=None, workers=workers)

    # Warn if the optimum lies on the border of the search range, i.e. on the first or last searched grid point of a
    # parameter (the grid of brute(), np.mgrid, may or may not include max because of floating-point rounding)
    inside_bounds = True
    for name, value, rng in zip(("a", "b", "c"), res, ranges):
        grid = np.mgrid[rng]
        if abs(value - grid[0]) < 0.5 * rng.step or abs(value - grid[-1]) < 0.5 * rng.step:
            inside_bounds = False
            logging.warning(f"{group_name}: best {name}={value:.4f} lies on the border of the search range "
                            f"[{rng.start}, {rng.stop}) (searched {grid[0]:.4f} to {grid[-1]:.4f}). "
                            f"Consider widening centerline_bounds.")

    return {
        "a": float(res[0]),
        "b": float(res[1]),
        "c": float(res[2]),
        "rmse": float(np.sqrt(objective(res, *objective_args))),
        "inside_bounds": inside_bounds,
    }


def fit_centerline_coarse_to_fine(
    group_name: str,
    group_cfg: Dict[str, Any],
    trajectories: Dict[str, Dict[float, np.ndarray]],
    quadflow: QuadFlow,
    search: Dict[str, float],
    workers: int = -1,
    max_fine_iterations: int = 5,
) -> Dict[str, float] | None:
    """
    Fit the centerline parameters a, b, c with a coarse brute-force search over the whole search range, followed by
    a fine one over +- one coarse step around the coarse optimum (clipped to the search range). The fine search is
    re-centered and repeated while its optimum lies on the border of its window.
    Args:
        group_name: name of the training group (for logging).
        group_cfg: {"drones", "crossflows"} of the training data to fit.
        trajectories: trajectories[drone][crossflow] = (Npoints, 2) array of extracted (x, z) points.
        quadflow: QuadFlow object used to compute the induced velocities.
        search: {"a_min", "a_max", "b_min", "b_max", "c_min", "c_max", "coarse_step", "fine_step"}.
        workers: number of processes of the brute-force search (-1: all cores).
        max_fine_iterations: maximum number of fine searches.
    Returns:
        results: {"a", "b", "c", "rmse"} of the best parameters, or None if there are no trajectory points.
    """
    coarse_step = float(search['coarse_step'])
    fine_step = float(search['fine_step'])

    bounds_coarse = {}
    for p in ("a", "b", "c"):
        bounds_coarse[f'{p}_min'] = float(search[f'{p}_min'])
        bounds_coarse[f'{p}_max'] = float(search[f'{p}_max'])
        bounds_coarse[f'{p}_step'] = coarse_step
    res_coarse = fit_centerline_group(
        group_name=f"{group_name} (coarse)",
        group_cfg=group_cfg,
        trajectories=trajectories,
        quadflow=quadflow,
        bounds=bounds_coarse,
        workers=workers,
    )
    if res_coarse is None:
        return None

    # The objective is flat along a ridge in (a, b, c), so the coarse optimum can be more than one coarse step away
    # from the fine one: re-center the fine search while its optimum lies on the border of the fine window
    # (but not on the border of the search range).
    res = res_coarse
    for i in range(max_fine_iterations):
        bounds_fine = {}
        for p in ("a", "b", "c"):
            bounds_fine[f'{p}_min'] = max(res[p] - coarse_step, bounds_coarse[f'{p}_min'])
            bounds_fine[f'{p}_max'] = min(res[p] + coarse_step + fine_step, bounds_coarse[f'{p}_max'])
            bounds_fine[f'{p}_step'] = fine_step
        res = fit_centerline_group(
            group_name=f"{group_name} (fine {i})",
            group_cfg=group_cfg,
            trajectories=trajectories,
            quadflow=quadflow,
            bounds=bounds_fine,
            workers=workers,
        )
        on_window_border = any(
            (res[p] <= bounds_fine[f'{p}_min'] + 0.5 * fine_step and bounds_fine[f'{p}_min'] > bounds_coarse[f'{p}_min'])
            or (res[p] >= bounds_fine[f'{p}_max'] - 1.5 * fine_step and bounds_fine[f'{p}_max'] < bounds_coarse[f'{p}_max'])
            for p in ("a", "b", "c")
        )
        if not on_window_border:
            return res
    logging.warning(f"{group_name}: fine search did not converge within {max_fine_iterations} iterations.")
    return res
