"""
Experiment shared by the scripts that reproduce the results of a paper (e.g. scripts/ral_2026, see README.md):
train (or load) the models, predict and evaluate the testing groups, and create the tables (with the table function
of the paper, see run_experiment()), flow-field figures and metric figures defined in the configuration.

The testing groups are evaluated one after another and only the results (and the slices of the plotted velocity
fields) are kept, so that many groups fit into memory. The results of a group do not depend on the other groups.
"""
import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Callable

import matplotlib.pyplot as plt
import numpy as np

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.load_data import load_configs, load_dataset
from scripts.utilities.plotting import plot_uvws, centerline_plot, plot_metrics, get_figsize
from scripts.utilities.metrics import Metrics
from quadflow_python_interface import QuadFlowBase, QuadFlow, HoverModel, FreestreamModel



CONSTANTS_FILE = "quadflow_configs/constants.yaml"

# Axis of the normal of a slice of the velocity field
SLICE_AXES = {'x': 0, 'y': 1, 'z': 2}


def training_model(
    name: str,
    configs: Dict[str, Any],
    consts: Dict[str, Any],
    quadflow: QuadFlow,
) -> QuadFlowBase:
    """
    Model of a training group, selected by configs['data']['training'][name]['model_type']:
        quadflow:    proposed model (the instance shared by all quadflow training groups).
        hover_model: hover baseline (Bauersfeld) with the optional group keys
                     `bent` (default: True) and `add_freestream` (default: True).
        crossflow:   baseline that predicts only the freestream (see FreestreamModel).
    Args:
        name (str): Training group.
        configs (Dict[str, Any]): Configuration dictionary.
        consts (Dict[str, Any]): Constants dictionary.
        quadflow (QuadFlow): Proposed model shared by all quadflow training groups.
    Returns:
        model (QuadFlowBase): Model of the training group.
    """
    group_cfgs = configs['data']['training'][name]
    if group_cfgs['model_type'] == 'quadflow':
        return quadflow
    if group_cfgs['model_type'] == 'hover_model':
        return HoverModel(
            configs=configs,
            consts=consts,
            bent=group_cfgs.get('bent', True),
            add_freestream=group_cfgs.get('add_freestream', True),
        )
    if group_cfgs['model_type'] == 'crossflow':
        return FreestreamModel(
            configs=configs,
            consts=consts,
        )
    raise ValueError(f"Unknown model_type '{group_cfgs['model_type']}' of training group '{name}'. "
                     f"Options: quadflow, hover_model, crossflow.")


def group_centerline_params(
    name: str,
    configs: Dict[str, Any],
    quadflow: QuadFlow,
) -> Optional[Dict[str, float]]:
    """
    Args:
        name (str): Training group.
        configs (Dict[str, Any]): Configuration dictionary.
        quadflow (QuadFlow): Proposed model, used to resolve the centerline parameters.
    Returns:
        centerline_params (Optional[Dict[str, float]]): {"a", "b", "c"} of the training group,
            or None if the group has none (e.g. the hover model with a vertical jet).
    """
    if 'centerline_params' not in configs['data']['training'][name]:
        return None
    return quadflow.training_centerline_params(name)


def model_save_path(
    name: str,
    configs: Dict[str, Any],
) -> str:
    """
    Args:
        name (str): Training group (configs['data']['training'][name]).
        configs (Dict[str, Any]): Configuration dictionary.
    Returns:
        save_path (str): Directory of the saved model of the training group: configs['model']['save_path'], or its
            subdirectory configs['data']['training'][name]['save_subdir'] if the group defines one
            (e.g. data/models/ral_2026/individual).
    """
    save_subdir = configs['data']['training'][name].get('save_subdir')
    if save_subdir is None:
        return configs['model']['save_path']
    return os.path.join(configs['model']['save_path'], save_subdir)


def train_or_load(
    name: str,
    configs: Dict[str, Any],
    consts: Dict[str, Any],
    quadflow: QuadFlow,
    configs_file: str,
    consts_file: str = CONSTANTS_FILE,
) -> Tuple[QuadFlowBase, Any]:
    """
    Model of a training group with its parameters: loaded from model_save_path() if a saved model with the
    same centerline parameters exists (and configs['model']['load_model'] is set), otherwise optimized on the training
    data of the group (and saved if configs['model']['save_model'] is set). The training data is only loaded if the
    model is optimized.
    Args:
        name (str): Training group (configs['data']['training'][name]).
        configs (Dict[str, Any]): Configuration dictionary.
        consts (Dict[str, Any]): Constants dictionary.
        quadflow (QuadFlow): Proposed model shared by all quadflow training groups.
        configs_file (str): Configuration file, from which the training data is loaded.
        consts_file (str): Constants file.
    Returns:
        model (QuadFlowBase): Model of the training group.
        rs_velocity_params (Any): Model parameters to pass to the predictor, None if the model has no parameters.
    """
    model = training_model(
        name=name,
        configs=configs,
        consts=consts,
        quadflow=quadflow,
    )
    model_args = dict(
        centerline_params=group_centerline_params(name, configs, quadflow),
        save_path=model_save_path(name, configs),
        configs_name=Path(configs_file).stem,
        group_name=name,
    )
    dataset_train = {}
    if model.requires_optimization(**model_args):
        logging.info(f"Loading training data of {name}")
        datasets_train, _, _, _ = load_dataset(
            configs_file=configs_file,
            consts_file=consts_file,
            training_models=[name],
            load_testing=False,
        )
        dataset_train = datasets_train[name]
        del datasets_train
    rs_velocity_params, _ = model.optimize(
        dataset_train=dataset_train,
        time_record={},
        **model_args,
    )
    return model, rs_velocity_params


def load_model(
    name: str,
    configs: Dict[str, Any],
    consts: Dict[str, Any],
    configs_file: str,
    consts_file: str = CONSTANTS_FILE,
) -> Tuple[QuadFlowBase, Any, Optional[Dict[str, float]]]:
    """
    Model of a training group with its own QuadFlow instance and its parameters (see train_or_load()).
    Args:
        name (str): Training model (configs['data']['training'][name]).
        configs (Dict[str, Any]): Configuration dictionary.
        consts (Dict[str, Any]): Constants dictionary.
        configs_file (str): Configuration file, from which the training data is loaded if the model is trained.
        consts_file (str): Constants file.
    Returns:
        model (QuadFlowBase): Model, with its own parameters.
        rs_velocity_params (Any): Model parameters to pass to the predictor, None if the model has no parameters.
        centerline_params (Dict[str, float]): {"a", "b", "c"} of the training model, None if it has none.
    """
    quadflow = QuadFlow(
        configs=configs,
        consts=consts,
    )
    model, rs_velocity_params = train_or_load(
        name=name,
        configs=configs,
        consts=consts,
        quadflow=quadflow,
        configs_file=configs_file,
        consts_file=consts_file,
    )
    return model, rs_velocity_params, group_centerline_params(name, configs, quadflow)


def slice_layers(
    data: Dict[str, np.ndarray],
    xyzs: np.ndarray,
    slice_normal: str,
    slice_value: float,
) -> Dict[str, np.ndarray]:
    """
    Keep only the grid layers along the slice normal that contain the plotted slice of every crossflow, i.e. the layer
    closest to slice_value as selected by slice_3D_to_2D(), so that the plotted slices of many velocity fields fit into
    memory. The plotted slice of the returned data is the same as the one of the full data.
    Args:
        data (Dict[str, np.ndarray]): "xyzs" and "uvws" [Nw, Nx, Ny, Nz, 3] and "crossflows" [Nw].
        xyzs (np.ndarray): [Nw, Nx, Ny, Nz, 3] coordinates in which the slice is selected (as plotted).
        slice_normal (str): Normal of the slice ('x', 'y' or 'z').
        slice_value (float): Position of the slice along the normal.
    Returns:
        data_sliced (Dict[str, np.ndarray]): "xyzs" (the given coordinates) and "uvws" reduced to the layers of the
            slices along the normal axis, and "crossflows".
    """
    axis = SLICE_AXES[slice_normal]
    idxs = []
    for xyz in xyzs:                                                    # [Nx, Ny, Nz, 3] per crossflow
        coords = xyz[(0,) * axis + (slice(None),) + (0,) * (2 - axis) + (axis,)]  # as in slice_3D_to_2D
        idxs.append(int(np.argmin(np.abs(coords - slice_value))))
    layers = np.arange(min(idxs), max(idxs) + 1)
    return {
        "xyzs": np.take(xyzs, layers, axis=axis + 1),
        "uvws": np.take(data["uvws"], layers, axis=axis + 1),
        "crossflows": data["crossflows"],
    }


def run_experiment(
    configs_file: str,
    consts_file: str = CONSTANTS_FILE,
    create_tables: Optional[Callable[..., Any]] = None,
) -> Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]]:
    """
    Train (or load) every training model of configs['data']['training'], evaluate every testing group of
    configs['data']['testing'] with its training model, and create the tables (configs['latex_tables']), the
    flow-field figures (configs['plotting']['flow_fields']) and the metric figures (configs['plotting']['metrics']).
    Args:
        configs_file (str): Configuration file.
        consts_file (str): Constants file.
        create_tables (Optional[Callable[..., Any]]): Function of the paper that creates the tables of
            configs['latex_tables'], called as create_tables(results=results, configs=configs) after the evaluation,
            e.g. scripts.ral_2026.utilities.latex_table.create_latex_table. Required if the configuration defines
            latex_tables.
    Returns:
        results (Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]]): results[group][drone][metric][region] = [Nw]
            per-crossflow values.
    """
    configs, consts = load_configs(
        configs_file=configs_file,
        consts_file=consts_file,
    )
    if configs.get('latex_tables') and create_tables is None:
        raise ValueError(f"{configs_file} defines latex_tables, but run_experiment() got no create_tables function.")
    plotting_cfgs = configs.get('plotting') or {}
    flow_field_cfgs: Dict[str, Dict[str, Any]] = plotting_cfgs.get('flow_fields') or {}
    metric_fig_cfgs: Dict[str, Dict[str, Any]] = plotting_cfgs.get('metrics') or {}

    quadflow = QuadFlow(
        configs=configs,
        consts=consts,
    )

    # Train or load the model of every training group (one after another, so that only the training data of one
    # model is in memory)
    models: Dict[str, Tuple[QuadFlowBase, Any]] = {}     # models[training group] = (model, velocity params)
    for name in configs['data']['training']:
        models[name] = train_or_load(
            name=name,
            configs=configs,
            consts=consts,
            quadflow=quadflow,
            configs_file=configs_file,
            consts_file=consts_file,
        )

    # Slices of the velocity fields plotted in the flow-field figures: (group, drone, split) -> [(normal, value)]
    plotted_slices: Dict[Tuple[str, str, str], List[Tuple[str, float]]] = {}
    for fig_name, fig_cfg in flow_field_cfgs.items():
        if len(fig_cfg['groups']) != len(fig_cfg['drones']):
            raise ValueError(f"groups and drones must have the same length in figure '{fig_name}', "
                             f"got {len(fig_cfg['groups'])} and {len(fig_cfg['drones'])}.")
        for group, drone, split in zip(fig_cfg['groups'], fig_cfg['drones'], fig_cfg['splits']):
            if split not in ('train', 'test', 'pred'):
                raise ValueError(f"Invalid split '{split}' in figure '{fig_name}'.")
            plotted_slices.setdefault((group, drone, split), []).append(
                (fig_cfg['slice_normal'], fig_cfg['slice_value']))
    figure_data: Dict[Tuple[str, str, str, str, float], Dict[str, np.ndarray]] = {}



    # Evaluation, one testing group after another
    metrics = Metrics(
        near_far_field_threshold=configs['evaluation']['near_far_field_threshold'],
        near_above_field_threshold=configs['evaluation']['near_above_field_threshold'],
        min_percentage_valid_velocities=configs['evaluation']['min_percentage_valid_velocities'],
    )
    results: Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]] = {}
    crossflows_test: Dict[str, Dict[str, np.ndarray]] = {}
    for name in configs['data']['testing']:
        logging.info(f"Evaluating {name}")
        _, datasets_test, _, _ = load_dataset(
            configs_file=configs_file,
            consts_file=consts_file,
            training_models=[],
            testing_groups=[name],
        )
        dataset_test = datasets_test[name]
        del datasets_test

        training_model_name = configs['data']['testing'][name]['training_model']
        model, rs_velocity_params = models[training_model_name]
        centerline_params = group_centerline_params(training_model_name, configs, quadflow)

        results[name] = {}
        crossflows_test[name] = {}
        for drone_type in configs['data']['testing'][name]['drones']:

            # Predict velocity fields in Rust with the model of the training group
            uvws_pred, _ = model.predict(
                xyzs=dataset_test[drone_type]['xyzs'],
                crossflows=dataset_test[drone_type]['crossflows'],
                rs_velocity_params=rs_velocity_params,
                drone_type=drone_type,
                time_record={},
                centerline_params=centerline_params,
            ) # [Nw_eval, Nx, Ny, Nz, 3], dict
            uvws_pred = uvws_pred.astype(np.float32)    # store as float32 like the ground truth to save memory

            # Scaled xyzs are shared by the test and prediction data
            xyzs_scaled = quadflow.scale_xyzs(
                xyzs=dataset_test[drone_type]['xyzs'],
                drone_type=drone_type,
            ).astype(np.float32)
            dataset_test[drone_type]['xyzs'] = xyzs_scaled
            dataset_pred = {
                "xyzs": xyzs_scaled,
                "uvws": uvws_pred,
                "crossflows": dataset_test[drone_type]['crossflows'],
            }

            # Evaluate predictions (one value per wind speed for each metric and region)
            results[name][drone_type] = metrics(
                uvws_pred=dataset_pred['uvws'],
                uvws_gt=dataset_test[drone_type]['uvws'],
                metric_list=configs['evaluation']['metrics'],
                region_list=configs['evaluation']['regions'],
                xyzs=dataset_test[drone_type]['xyzs'],
                components=configs['data']['testing'][name]['evaluation_components'],
            ) # {metric: {region: [Nw_eval]}}
            crossflows_test[name][drone_type] = dataset_test[drone_type]['crossflows']

            # Keep the plotted slices
            for split, data in (('test', dataset_test[drone_type]), ('pred', dataset_pred)):
                for slice_normal, slice_value in plotted_slices.get((name, drone_type, split), []):
                    figure_data[(name, drone_type, split, slice_normal, slice_value)] = slice_layers(
                        data=data,
                        xyzs=data['xyzs'],
                        slice_normal=slice_normal,
                        slice_value=slice_value,
                    )
            del uvws_pred, xyzs_scaled, dataset_pred
        del dataset_test

    # Training data plotted in flow-field figures (split 'train', in scaled coordinates)
    for (group, drone, split), slices in plotted_slices.items():
        if split != 'train':
            continue
        train_group = configs['data']['testing'][group]['training_model']
        datasets_train, _, _, _ = load_dataset(
            configs_file=configs_file,
            consts_file=consts_file,
            training_models=[train_group],
            load_testing=False,
        )
        if drone not in datasets_train[train_group]:
            raise ValueError(f"Drone '{drone}' is not in training group '{train_group}'.")
        src = datasets_train[train_group][drone]
        src_xyzs = quadflow.scale_xyzs(xyzs=src['xyzs'], drone_type=drone)   # train xyzs are unscaled
        for slice_normal, slice_value in slices:
            figure_data[(group, drone, split, slice_normal, slice_value)] = slice_layers(
                data=src,
                xyzs=src_xyzs,
                slice_normal=slice_normal,
                slice_value=slice_value,
            )
        del datasets_train, src, src_xyzs



    if configs.get('latex_tables'):
        logging.info("Creating tables...")
        create_tables(
            results=results,
            configs=configs,
        )



    # Flow field plots (one figure per entry in `plotting.flow_fields`)
    if flow_field_cfgs:
        logging.info("Plotting flow fields...")
    for fig_name, fig_cfg in flow_field_cfgs.items():

        groups       = fig_cfg['groups']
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
            nrows=n_rows,
            ncols=n_cols,
            figsize=get_figsize(fig_cfg, default=(3 * len(crossflows) + 0.1, 3 * n_rows)),
            width_ratios=[3] * len(crossflows) + [0.1],
            squeeze=False, tight_layout=True,
        )

        for e, (group, drone, split, name) in enumerate(zip(groups, drones, splits, names)):

            # Data source of this (split, drone): xyzs are scaled by the length scale
            src = figure_data[(group, drone, split, slice_normal, slice_value)]
            src_xyzs = src['xyzs']
            if split == 'train':
                components = [0, 1, 2]
            else:
                components = configs['data']['testing'][group]['evaluation_components']

            # Select the requested crossflow columns
            cf_arr = np.asarray(src['crossflows'])
            if not (len(cf_arr) == len(src['xyzs']) == len(src['uvws'])):
                raise ValueError(f"Inconsistent data for {drone}/{split} in figure '{fig_name}': "
                                 f"{len(cf_arr)} crossflows, {len(src['xyzs'])} xyzs, {len(src['uvws'])} uvws.")
            idx = []
            for c in crossflows:
                matches = np.where(np.isclose(cf_arr, c))[0]
                if len(matches) == 0:
                    raise ValueError(f"Crossflow {c} not available for {drone}/{split} in figure '{fig_name}'. "
                                     f"Available: {cf_arr.tolist()}.")
                idx.append(int(matches[0]))
            if not np.allclose(cf_arr[idx], crossflows):
                raise ValueError(f"Selected crossflows {cf_arr[idx].tolist()} do not match the requested crossflows "
                                 f"{list(crossflows)} for {drone}/{split} in figure '{fig_name}'.")

            xyzs_sel = src_xyzs[idx]
            uvws_sel = src['uvws'][idx]
            uvws_mag = np.linalg.norm(uvws_sel[..., components], axis=-1)   # mask cmps (PIV has NaN in V)

            row_axes = axes[e * len(quantities):(e + 1) * len(quantities), :]
            plot_uvws(
                xyzs=xyzs_sel,
                uvws=uvws_sel,
                uvws_mag=uvws_mag,
                crossflows=cf_arr[idx],         # titles from the data actually plotted
                fig=fig,
                axes=row_axes,
                plot_quantities=quantities,
                slice_normal=slice_normal,
                slice_value=slice_value,
                add_crossflow=False,
                arrows=True,
                scaled_xyz=True,                # xyzs are scaled by the length scale
                # The label is already in math mode: drop math delimiters of the name, e.g. 'Hover + $U_{\infty}$'
                y_label=(rf'$\mathbf{{{name.replace("$", "")}}}$').replace(" ", r"\ "),
                plot_title=(e == 0),
                plot_xlabel=(e == len(drones) - 1),
                figure_title=fig_name,
            )

            # Centerline on every subplot (each quantity-row, each crossflow column), if the training group has one
            figure_centerline_params = group_centerline_params(
                configs['data']['testing'][group]['training_model'], configs, quadflow,
            )
            for qi in range(len(quantities)):
                for ci, c in enumerate(crossflows):
                    if figure_centerline_params is None:
                        continue
                    centerline_plot(
                        ax=row_axes[qi, ci],
                        crossflow=float(c),
                        drone_type=drone,
                        configs=configs,
                        consts=consts,
                        centerline_params=figure_centerline_params,
                        label="Centerline",
                    )

        fig.suptitle(fig_name, fontsize=16)
        save_path = fig_cfg['save_path']
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=600)
        plt.close(fig)
        logging.info(f"Saved figure to {save_path}")

    # Metric plots (one figure per entry in `plotting.metrics`)
    for fig_name, fig_cfg in metric_fig_cfgs.items():
        fig, _ = plot_metrics(
            results=results,
            crossflows=crossflows_test,
            region_list=configs['evaluation']['regions'],
            fig_cfg=fig_cfg,
        )
        fig.suptitle(fig_name, fontsize=16)
        save_path = fig_cfg['save_path']
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=600)
        plt.close(fig)
        logging.info(f"Saved figure to {save_path}")

    return results
