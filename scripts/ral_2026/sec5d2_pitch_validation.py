"""
Sec. V-D.2 of the paper: effect of the measured pitch angle in the OpenFOAM simulation. The CF drone simulated with
the measured pitch (nominal) and without pitch (no tilt) is compared with the PIV measurements (RMSE, MAG and COS).
The simulation with a constant thrust is compared as well (supplementary, not in the paper).

Run from the repository root:
    python scripts/ral_2026/sec5d2_pitch_validation.py
Configuration: quadflow_configs/ral_2026/sec5d2_pitch_validation.yaml
Output:
    data/results/ral_2026/sec5d2_pitch_validation.txt: metrics of the nominal and unpitched simulation against PIV
    data/results/ral_2026/sec5d2_pitch_validation_nominal.png and _no_tilt.png: velocity fields of PIV and simulation
    data/results/ral_2026/supplementary/constant_thrust_validation/constant_thrust_validation.txt and .png: the same
        for the simulation with constant thrust
"""

import os
import sys
import logging

import matplotlib.pyplot as plt
import numpy as np

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.load_data import load_dataset
from scripts.utilities.plotting import plot_uvws
from scripts.utilities.metrics import Metrics
from scripts.ral_2026.utilities.latex_table import strict_mean
from scripts.utilities.grid_data import querry_tree




CONFIGS_FILE = "quadflow_configs/ral_2026/sec5d2_pitch_validation.yaml"
CONSTANTS_FILE = "quadflow_configs/constants.yaml"




def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Load dataset and hyper-parameters
    _, datasets_test, configs, consts = load_dataset(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
    )
    xyzs_const_thrust = datasets_test['group_const_thrust']['Crazyflie_const_thrust']['xyzs']   # [Nw, Nx, Ny, Nz, 3]
    uvws_const_thrust = datasets_test['group_const_thrust']['Crazyflie_const_thrust']['uvws']   # [Nw, Nx, Ny, Nz, 3]
    xyzs_no_tilt = datasets_test['group_no_tilt']['Crazyflie_no_tilt']['xyzs']                  # [Nw, Nx, Ny, Nz, 3]
    uvws_no_tilt = datasets_test['group_no_tilt']['Crazyflie_no_tilt']['uvws']                  # [Nw, Nx, Ny, Nz, 3]
    xyzs_nominal = datasets_test['group_nominal']['Crazyflie']['xyzs']                          # [Nw, Nx, Ny, Nz, 3]
    uvws_nominal = datasets_test['group_nominal']['Crazyflie']['uvws']                          # [Nw, Nx, Ny, Nz, 3]
    xyzs_piv = datasets_test['group_const_thrust']['CrazyfliePIV']['xyzs']                      
    uvws_piv = datasets_test['group_const_thrust']['CrazyfliePIV']['uvws']                      
    
    

    # Sample PIV data for comparison at the same crossflow locations as the simulation data
    uvws_const_thrust_gt = []
    for xyz_piv, uvw_piv, xyz in zip(xyzs_piv, uvws_piv, xyzs_const_thrust):
        uvw_gridded = querry_tree(
            xyz=xyz_piv.reshape(-1, 3),
            uvw=uvw_piv.reshape(-1, 3),
            xyz_grid=xyz.reshape(-1, 3),
            dist_threshold=0.1,
        ) # (Ngrid, 3)
        uvws_const_thrust_gt.append(uvw_gridded.reshape(uvws_const_thrust.shape[1:])) # (Nx, Ny, Nz, 3)
    uvws_const_thrust_gt = np.array(uvws_const_thrust_gt) # (Nw, Nx, Ny, Nz, 3)

    uvws_no_tilt_gt = []
    for xyz_piv, uvw_piv, xyz in zip(xyzs_piv, uvws_piv, xyzs_no_tilt):
        uvw_gridded = querry_tree(
            xyz=xyz_piv.reshape(-1, 3),
            uvw=uvw_piv.reshape(-1, 3),
            xyz_grid=xyz.reshape(-1, 3),
            dist_threshold=0.1,
        ) # (Ngrid, 3)
        uvws_no_tilt_gt.append(uvw_gridded.reshape(uvws_no_tilt.shape[1:])) # (Nx, Ny, Nz, 3)
    uvws_no_tilt_gt = np.array(uvws_no_tilt_gt) # (Nw, Nx, Ny, Nz, 3)

    uvws_nominal_gt = []
    for xyz_piv, uvw_piv, xyz in zip(xyzs_piv, uvws_piv, xyzs_nominal):
        uvw_gridded = querry_tree(
            xyz=xyz_piv.reshape(-1, 3),
            uvw=uvw_piv.reshape(-1, 3),
            xyz_grid=xyz.reshape(-1, 3),
            dist_threshold=0.1,
        ) # (Ngrid, 3)
        uvws_nominal_gt.append(uvw_gridded.reshape(uvws_nominal.shape[1:])) # (Nx, Ny, Nz, 3)
    uvws_nominal_gt = np.array(uvws_nominal_gt) # (Nw, Nx, Ny, Nz, 3)


    # Comparison of the simulations with PIV: every metric in every region, one value per crossflow speed
    metrics = Metrics(
        near_far_field_threshold=configs['evaluation']['near_far_field_threshold'],
        near_above_field_threshold=configs['evaluation']['near_above_field_threshold'],
    )

    def per_crossflow_metrics(uvws_pred, uvws_gt, xyzs, group):
        """Values of every metric and region per crossflow speed, as {"<metric>[_<region>]": [Nw]} (region all: <metric>)."""
        results = metrics(
            uvws_pred=uvws_pred,
            uvws_gt=uvws_gt,
            metric_list=configs['evaluation']['metrics'],
            region_list=configs['evaluation']['regions'],
            xyzs=xyzs,
            components=configs['data']['testing'][group]['evaluation_components'],
        ) # results[metric][region] = [Nw]
        return {
            metric if region == 'all' else f"{metric}_{region}": np.asarray(results[metric][region])
            for metric in configs['evaluation']['metrics']
            for region in configs['evaluation']['regions']
        }

    per_cf_const_thrust = per_crossflow_metrics(uvws_const_thrust, uvws_const_thrust_gt, xyzs_const_thrust, 'group_const_thrust')
    per_cf_no_tilt      = per_crossflow_metrics(uvws_no_tilt,      uvws_no_tilt_gt,      xyzs_no_tilt,      'group_no_tilt')
    per_cf_nominal      = per_crossflow_metrics(uvws_nominal,      uvws_nominal_gt,      xyzs_nominal,      'group_nominal')
    metric_list = list(per_cf_nominal)

    # Summaries of the comparison, logged and saved: Sec. V-D.2 (no tilt) and supplementary (constant thrust)
    summaries = {"paper": [], "const_thrust": []}
    def report(text: str, summary: str) -> None:
        logging.info(text)
        summaries[summary].append(text)

    # Results averaged over the crossflow speeds (NaN if the metric is NaN at any speed)
    for summary, simulations in [
        ("paper", [(per_cf_no_tilt, "Crazyflie (no tilt)"), (per_cf_nominal, "Crazyflie (nominal)")]),
        ("const_thrust", [(per_cf_const_thrust, "Crazyflie (constant thrust)"), (per_cf_nominal, "Crazyflie (nominal)")]),
    ]:
        report("Evaluation results (mean over the crossflow speeds):", summary)
        for per_cf, name in simulations:
            report(f"  {name}:", summary)
            for metric, values in per_cf.items():
                report(f"     {metric.upper():<14} {strict_mean(values):.5f}", summary)


    # ------------------------------------------------------------------
    # How often does the nominal Crazyflie outperform the simplified models?
    # ------------------------------------------------------------------
    # All three simulations are scored against the SAME PIV ground truth, so
    # for every crossflow speed we get a matched pair of scores. We simply
    # count, per metric, in how many of the crossflow speeds the nominal model
    # is closer to PIV than the simplified (const-thrust / no-tilt) model.
    # "Better" means a lower score, except for the cos_sim family where higher
    # is better. Ties and NaN pairs are dropped from the count.
    higher_is_better = {"cos_sim", "cos_sim_near", "cos_sim_far", "cos_sim_above"}

    def count_wins(scores_a, scores_b, metric):
        """Count crossflow speeds in which model A beats model B.

        Returns (n_wins_a, n_effective). Ties and NaN pairs are excluded.
        """
        diff = np.asarray(scores_a) - np.asarray(scores_b)   # A - B
        if metric not in higher_is_better:
            diff = -diff                                     # flip so >0 == A wins
        diff = diff[np.isfinite(diff)]
        wins = int(np.sum(diff > 0))
        losses = int(np.sum(diff < 0))
        return wins, wins + losses                           # ties dropped

    for summary, alt_name, per_cf_alt in [("paper", "no tilt", per_cf_no_tilt), ("const_thrust", "constant thrust", per_cf_const_thrust)]:
        report("How often is the nominal Crazyflie closer to PIV than the simplified model:", summary)
        report(f"  nominal vs {alt_name}:", summary)
        for m in metric_list:
            wins, n = count_wins(per_cf_nominal[m], per_cf_alt[m], m)
            report(f"     {m.upper():<14} nominal better in {wins}/{n} crossflow speeds", summary)
    for summary, path in [("paper", configs['summary_path']), ("const_thrust", configs['const_thrust_summary_path'])]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write("\n".join(summaries[summary]) + "\n")
        logging.info(f"Saved the summary to {path}")


    # Plotting (config-driven: one matplotlib figure per entry in `plotting`)
    logging.info("Plotting results...")
    for fig_name, fig_cfg in configs['plotting'].items():
        if not isinstance(fig_cfg, dict):   # skip leftover global scalars/lists
            continue

        group        = fig_cfg['group']
        crossflows   = fig_cfg['crossflows']
        drones       = fig_cfg['drones']
        splits       = fig_cfg['splits']
        names        = fig_cfg['names']
        quantities   = fig_cfg['quantities']
        slice_normal = fig_cfg['slice_normal']
        slice_value  = fig_cfg['slice_value']

        n_rows = len(drones) * len(quantities)
        n_cols = len(crossflows) + 1                 # + colorbar column (plot_uvws fills it)
        fig, axes = plt.subplots(
            nrows=n_rows, ncols=n_cols,
            figsize=(3 * len(crossflows) + 1, 3 * n_rows),
            width_ratios=[1] * len(crossflows) + [0.05],
            squeeze=False, tight_layout=True,
        )

        for e, (drone, split, name) in enumerate(zip(drones, splits, names)):

            # Resolve the data source for this (split, drone). This script only
            # holds the test datasets, so only the 'test' split is supported.
            if split == 'test':
                src = datasets_test[group][drone]
                src_xyzs = src['xyzs']
                components = configs['data']['testing'][group]['evaluation_components']
            else:
                raise ValueError(f"Invalid split '{split}' in figure '{fig_name}'.")

            # Select the requested crossflow columns
            cf_arr = np.asarray(src['crossflows'])
            idx = []
            for c in crossflows:
                matches = np.where(np.isclose(cf_arr, c))[0]
                if len(matches) == 0:
                    raise ValueError(f"Crossflow {c} not available for {drone}/{split} in figure '{fig_name}'.")
                idx.append(int(matches[0]))

            xyzs_sel = src_xyzs[idx]
            uvws_sel = src['uvws'][idx]
            uvws_mag = np.linalg.norm(uvws_sel[..., components], axis=-1)   # mask cmps (PIV has NaN in V)

            row_axes = axes[e * len(quantities):(e + 1) * len(quantities), :]
            plot_uvws(
                xyzs=xyzs_sel,
                uvws=uvws_sel,
                uvws_mag=uvws_mag,
                crossflows=crossflows,
                fig=fig,
                axes=row_axes,
                plot_quantities=quantities,
                slice_normal=slice_normal,
                slice_value=slice_value,
                add_crossflow=False,
                arrows=True,
                y_label=(rf'$\mathbf{{{name}}}$').replace(" ", r"\ "),
                plot_title=(e == 0),
                plot_xlabel=(e == len(drones) - 1),
                figure_title=fig_name,
            )

        fig.suptitle(fig_name, fontsize=16)
        save_path = fig_cfg['save_path']
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=600)
        plt.close(fig)
        logging.info(f"Saved figure to {save_path}")



if __name__ == "__main__":
    main()