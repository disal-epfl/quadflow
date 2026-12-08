"""
Centerline parameters a, b, c (alpha, beta and gamma in Eq. (4) of the paper) of every training model, fitted to the
wake trajectories (points of maximum velocity norm) of the training data with a grid search (Sec. III-B and V-A).

Run from the repository root:
    python scripts/ral_2026/sec5a_fit_centerline.py
Configuration: quadflow_configs/ral_2026/sec5a_fit_centerline.yaml
Output:
    data/results/ral_2026/sec5a_centerline_params.yaml: fitted parameters of every training model and the parameters
        configured in quadflow_configs/ral_2026/common.yaml, which the other scripts use (the values of the paper)
    data/results/ral_2026/supplementary/sec5a_centerline_params/<drone>.png: velocity fields with the fitted centerlines
"""
import os
import sys
import logging
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.load_data import load_configs, load_dataset
from scripts.utilities.plotting import plot_uvws
from scripts.utilities.centerline_fitting import (
    extract_trajectory,
    centerline_plot,
    merge_drone_data,
    centerline_bounds_group,
    fit_centerline_group,
)
from quadflow_python_interface import QuadFlow



CONFIGS_FILE = "quadflow_configs/ral_2026/sec5a_fit_centerline.yaml"
CONSTANTS_FILE = "quadflow_configs/constants.yaml"


def save_fitted_centerlines(
    results: Dict[str, Dict[str, float]],
    configs: Dict[str, Any],
    save_path: str,
) -> None:
    """
    Save the fitted centerline parameters of every training group and the configured ones (centerline_params of the
    training group), and log whether they agree (rounded to the step of the search) and whether the fitted parameters
    lie inside their search range (not on its border).
    Args:
        results (Dict[str, Dict[str, float]]): results[group] = {"a", "b", "c", "rmse"} of the fit.
        configs (Dict[str, Any]): Configuration dictionary.
        save_path (str): Destination .yaml file.
    """
    bounds = configs['wake_trajectory_fitting']['centerline_bounds']
    out = {}
    logging.info(f"    {'GROUP':<28} {'FITTED A, B, C':>24} {'CONFIGURED A, B, C':>24}")
    for group_name, res in results.items():
        fitted = {k: round(float(res[k]), 6) for k in ("a", "b", "c")}
        configured = configs['data']['training'][group_name].get('centerline_params')
        configured = None if configured is None else {k: float(configured[k]) for k in ("a", "b", "c")}
        agree = configured is not None and all(
            abs(fitted[k] - configured[k]) <= 0.5 * float(bounds[f"{k}_step"]) for k in ("a", "b", "c"))
        out[group_name] = {
            "fitted": fitted,
            "rmse": round(float(res["rmse"]), 6),
            "configured": configured,
            "fitted_equals_configured": bool(agree),
            # False if a fitted parameter lies on the border of its search range (centerline_bounds of common.yaml):
            # the optimum may then lie outside of it
            "fitted_inside_bounds": bool(res["inside_bounds"]),
        }
        logging.info(f"    {group_name:<28} {fitted['a']:>8.3f}{fitted['b']:>8.3f}{fitted['c']:>8.3f} "
                     + (f"{configured['a']:>8.3f}{configured['b']:>8.3f}{configured['c']:>8.3f}"
                        if configured is not None else f"{'-':>24}")
                     + ("" if agree else "  (differ)")
                     + ("" if res["inside_bounds"] else "  (on the border of the search range)"))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    logging.info(f"Saved the centerline parameters to {save_path}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Hyper-parameters and training groups to optimize
    configs, consts = load_configs(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
    )
    training_models = configs['wake_trajectory_fitting']['training_models']
    unknown = [g for g in training_models if g not in configs['data']['training']]
    if unknown:
        raise ValueError(f"wake_trajectory_fitting.training_models contains unknown training groups {unknown}. "
                         f"Available: {list(configs['data']['training'])}.")

    # Training data of the training groups
    datasets_train, _, _, _ = load_dataset(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
        training_models=training_models,
        load_testing=False,
    )

    quadflow = QuadFlow(configs=configs, consts=consts)

    bounds_groups = {
        group_name: centerline_bounds_group(configs, group_idx)
        for group_idx, group_name in enumerate(training_models)
    }


    # Merge the training data of the selected groups per drone and scale xyzs
    drone_data = merge_drone_data({g: datasets_train[g] for g in training_models})
    for drone_type, per_cf in drone_data.items():
        for data in per_cf.values():
            data['xyzs'] = quadflow.scale_xyzs(
                xyzs=data['xyzs'],
                drone_type=drone_type,
            )


    # Extract trajectories for each drone type and crossflow (independent of the training group)
    trajectories: Dict[str, Dict[float, np.ndarray]] = {}
    for drone_type, per_cf in drone_data.items():
        trajectories[drone_type] = {}
        for crossflow, data in per_cf.items():
            pts = extract_trajectory(
                xyzs=data['xyzs'],
                uvws=data['uvws'],
                configs=configs,
            )
            if pts.shape[0] == 0:
                logging.warning(f"No trajectory points extracted for {drone_type} at crossflow {crossflow}. Skipping this case.")
                continue
            trajectories[drone_type][crossflow] = pts


    # Optimize the centerline parameters for each selected training group separately
    results: Dict[str, Dict[str, float]] = {}
    for group_name in training_models:
        res = fit_centerline_group(
            group_name=group_name,
            group_cfg=configs['data']['training'][group_name],
            trajectories=trajectories,
            quadflow=quadflow,
            bounds=bounds_groups[group_name],
        )
        if res is not None:
            results[group_name] = res


    # Print results
    logging.info("Number of trajectory points per drone type and crossflow:")
    for drone_type, pts_per_cf in trajectories.items():
        logging.info(f"  {drone_type}: " + ", ".join(f"{cf} m/s: {pts.shape[0]}" for cf, pts in pts_per_cf.items()))

    logging.info(f"Optimization results using method: {configs['wake_trajectory_fitting']['method']}")
    logging.info(f"    {'GROUP':<28} {'A':>8} {'B':>8} {'C':>8} {'RMSE':>8}")
    for group_name, res in results.items():
        logging.info(f"    {group_name:<28} {res['a']:>8.4f} {res['b']:>8.4f} {res['c']:>8.4f} {res['rmse']:>8.4f}")


    # Save the fitted centerline parameters next to the configured ones (used by the other scripts)
    save_fitted_centerlines(
        results=results,
        configs=configs,
        save_path=configs['wake_trajectory_fitting']['save_path'],
    )

    # Plotting: velocity fields of each drone with the centerline of each training group
    logging.info("Plotting results...")
    plot_cfg = configs['wake_trajectory_fitting']['plotting']
    quantities = plot_cfg['quantities']
    group_colors = {group_name: f"C{i}" for i, group_name in enumerate(results)}
    for drone_type, per_cf in drone_data.items():
        crossflows = list(per_cf)
        fig, axes = plot_uvws(
            xyzs=np.stack([per_cf[cf]['xyzs'] for cf in crossflows]),
            uvws=np.stack([per_cf[cf]['uvws'] for cf in crossflows]),
            crossflows=crossflows,
            plot_quantities=quantities,
            slice_normal=plot_cfg['slice_normal'],
            slice_value=plot_cfg['slice_value'],
            add_crossflow=False,
            figure_title=f"{drone_type}",
            scaled_xyz=True,
        )

        induced_vel = float(quadflow.calc_induced_vel(drone_type=drone_type))
        x_min = float(min(np.nanmin(per_cf[cf]['xyzs'][..., 0]) for cf in crossflows))
        z_max = float(max(np.nanmax(per_cf[cf]['xyzs'][..., 2]) for cf in crossflows))
        for qi in range(len(quantities)):
            for ci, crossflow in enumerate(crossflows):
                ax = axes[qi, ci]

                # Centerline of each training group
                for group_name, res in results.items():
                    centerline_plot(
                        ax=ax,
                        a=res["a"],
                        b=res["b"],
                        c=res["c"],
                        induced_vel=induced_vel,
                        wind_vel=float(crossflow),
                        min_zc=configs['model']['centerline_configs']['min_zc'],
                        num_samples=configs['model']['centerline_configs']['num_samples'],
                        x_min=x_min,
                        z_max=z_max,
                        label=group_name,
                        color=group_colors[group_name],
                    )

                # Extracted trajectory points
                if crossflow in trajectories[drone_type]:
                    pts = trajectories[drone_type][crossflow]
                    ax.scatter(pts[:, 0], pts[:, 1], facecolors='none', edgecolors='black', s=10, label="Samples")

        axes[0, 0].legend(fontsize='small')

        fig_path = os.path.join(plot_cfg['save_path'], f"{drone_type}.png")
        os.makedirs(plot_cfg['save_path'], exist_ok=True)
        fig.savefig(fig_path, dpi=600)
        plt.close(fig)
        logging.info(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
