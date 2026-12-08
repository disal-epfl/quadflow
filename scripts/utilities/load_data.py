import os
import sys
import logging
import yaml
import numpy as np
from typing import Tuple, List, Dict, Any


if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.openfoam.grid_data.load_data import wind_vel2case_dir






def load_dataset_drone(
    crossflows:list,
    drone_type:str,
    data_types:list,
) -> dict:
    """
    Load dataset from .npy files. The data is expected to be stored in the following structure:
    data/velocity_fields/{drone_type}/{case_name}/{data_type}.npy (OpenFOAM simulations and PIV measurements, written by
    data_generation/openfoam/grid_data/run.py and data_generation/piv/grid_data/run.py)
    Args:
        crossflows: list of wind velocities to load, e.g. [0.0, 1.0, 2.0]
        drone_type: type of drone
        data_types: list of data types to load: "xyz" (grid coordinates) and/or "uvw" (velocity), each
                (Nx, Ny, Nz, 3) per case
    Returns:
        dict: a dictionary containing the loaded data for each data type, with shape (n_wind, ...)
                where n_wind is the number of cases (wind velocities) loaded.
    """
    dataset_drone = {
        "wind_vels": [],
    }
    for d_type in data_types:
        dataset_drone[d_type] = []

    case_names = [wind_vel2case_dir(wind_vel) for wind_vel in crossflows]

    for case_name, crossflow in zip(case_names, crossflows):
        dataset_drone["wind_vels"].append(crossflow)

        for d_type in data_types:
            data_path = os.path.join(os.getcwd(), "data", "velocity_fields", drone_type, case_name, f"{d_type}.npy")
            dataset_drone[d_type].append(np.load(data_path))

    for d_type in data_types:
        dataset_drone[d_type] = np.stack(dataset_drone[d_type], axis=0) # (n_wind, ...)

    return dataset_drone




def split_dataset(
    xyzs: np.ndarray,
    uvws: np.ndarray,
    wind_vels: np.ndarray,
    winds_train: List[float],
    winds_test: List[float]
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Split the dataset into training and evaluation sets.
    Args:
        xyzs (np.ndarray): positions [Nw, Nx, Ny, Nz, 3]
        uvws (np.ndarray): velocities [Nw, Nx, Ny, Nz, 3]
        wind_vels (np.ndarray): wind velocities corresponding to uvws [Nw].
        winds_train (List[float]): list of wind velocities to include in the training set.
        winds_test (List[float]): list of wind velocities to include in the test set.
    Returns:
        dataset_drone_train (Dict[str, np.ndarray]): dictionary containing the training dataset with keys "xyz", "uvws", "wind_vels".
        dataset_drone_test (Dict[str, np.ndarray]): dictionary containing the test dataset with keys "xyz", "uvws", "wind_vels".
    """
    xyzs_train = np.array([xyzs[i].copy() for i, w in enumerate(wind_vels) if w in winds_train]) # [Nw_train, Nx, Ny, Nz, 3]
    uvws_train = np.array([uvws[i].copy() for i, w in enumerate(wind_vels) if w in winds_train]) # [Nw_train, Nx, Ny, Nz, 3]
    wind_vels_train = np.array([w for w in wind_vels if w in winds_train]) # [Nw_train]
    dataset_drone_train = {
        "xyzs": xyzs_train,
        "uvws": uvws_train,
        "wind_vels": wind_vels_train,
    }

    xyzs_test = np.array([xyzs[i].copy() for i, w in enumerate(wind_vels) if w in winds_test]) # [Nw_test, Nx, Ny, Nz, 3]
    uvws_test = np.array([uvws[i].copy() for i, w in enumerate(wind_vels) if w in winds_test]) # [Nw_test, Nx, Ny, Nz, 3]
    wind_vels_test = np.array([w for w in wind_vels if w in winds_test]) # [Nw_test]
    dataset_drone_test = {
        "xyzs": xyzs_test,
        "uvws": uvws_test,
        "wind_vels": wind_vels_test,
    }

    return dataset_drone_train, dataset_drone_test



def crop_data(
    xyzs: np.ndarray,
    uvws: np.ndarray,
    range_x: List[float],
    range_y: List[float],
    range_z: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop the dataset to the specified ranges in x, y, and z directions.

    The data is assumed to live on a structured, axis-aligned grid where axis 1 varies x,
    axis 2 varies y and axis 3 varies z (i.e. `xyzs[w, ix, iy, iz] == [x(ix), y(iy), z(iz)]`).
    The same grid is shared across all wind indices, so the per-axis coordinate vectors are
    read from the first wind index. A `None` range keeps the full extent along that axis.
    Range bounds are inclusive.
    Args:
        xyzs (np.ndarray): positions [Nw, Nx, Ny, Nz, 3]
        uvws (np.ndarray): velocities [Nw, Nx, Ny, Nz, 3]
        range_x (List[float]): range in x direction to keep, e.g. [-10.5, 3.5]
        range_y (List[float]): range in y direction to keep, e.g. [-3.5, 3.5]
        range_z (List[float]): range in z direction to keep, e.g. [-10.5, 3.5]
    Returns:
        xyzs_cropped (np.ndarray): cropped positions [Nw, Nx_cropped, Ny_cropped, Nz_cropped, 3]
        uvws_cropped (np.ndarray): cropped velocities [Nw, Nx_cropped, Ny_cropped, Nz_cropped, 3]
    """
    x_coords = xyzs[0, :, 0, 0, 0]  # [Nx]
    y_coords = xyzs[0, 0, :, 0, 1]  # [Ny]
    z_coords = xyzs[0, 0, 0, :, 2]  # [Nz]

    def axis_mask(coords: np.ndarray, rng: List[float]) -> np.ndarray:
        if rng is None:
            return np.ones(coords.shape[0], dtype=bool)
        lo, hi = min(rng), max(rng)
        tol = 0.5 * np.min(np.diff(coords)) if coords.shape[0] > 1 else 0.0
        return (coords >= lo - tol) & (coords <= hi + tol)

    mask_x = axis_mask(x_coords, range_x)
    mask_y = axis_mask(y_coords, range_y)
    mask_z = axis_mask(z_coords, range_z)

    # Crop each spatial axis independently
    sel = np.ix_(mask_x, mask_y, mask_z)
    xyzs_cropped = xyzs[:, sel[0], sel[1], sel[2], :]
    uvws_cropped = uvws[:, sel[0], sel[1], sel[2], :]

    return xyzs_cropped, uvws_cropped

def load_configs(
    configs_file:str,
    consts_file:str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Load the hyper-parameters and the constants.
    A configuration file may build on a base configuration with the top-level key `base: <path of the base file>`
    (see read_configs()).
    Args:
        configs_file (str): path to the configuration file (YAML) containing the dataset split information.
        consts_file (str): path to the constants file (YAML) containing the physical and drone constants.
    Returns:
        configs (dict): configuration dictionary loaded from the configs_file.
        consts (dict): constants dictionary loaded from the consts_file.
    """
    logging.info(f"Loading hyperparameters from {configs_file}...")
    configs = read_configs(configs_file)

    consts_path = os.path.join(os.getcwd(), consts_file)
    with open(consts_path, 'r') as f:
        consts = yaml.safe_load(f)

    return configs, consts


def read_configs(
    configs_file: str,
) -> Dict[str, Any]:
    """
    Read a configuration file. If it has the top-level key `base`, the file is merged into the base configuration
    (read recursively, paths relative to the working directory) with merge_configs().
    Args:
        configs_file (str): path to the configuration file (YAML).
    Returns:
        configs (dict): configuration dictionary.
    """
    with open(os.path.join(os.getcwd(), configs_file), 'r') as f:
        configs = yaml.safe_load(f) or {}
    base_file = configs.pop('base', None)
    if base_file is None:
        return configs
    return merge_configs(
        base=read_configs(base_file),
        override=configs,
    )


def merge_configs(
    base: Dict[str, Any],
    override: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merge a configuration into its base configuration:
        - a dictionary is merged recursively into the dictionary of the base,
        - a list of names in place of a dictionary of the base selects these entries of the base, in this order
          (e.g. `training: [model_complete]` selects the training model model_complete of the base),
        - any other value replaces the value of the base.
    Args:
        base (Dict[str, Any]): Base configuration.
        override (Dict[str, Any]): Configuration merged into the base.
    Returns:
        configs (Dict[str, Any]): Merged configuration (the inputs are not modified).
    """
    configs = dict(base)
    for key, value in override.items():
        base_value = base.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            configs[key] = merge_configs(base=base_value, override=value)
        elif isinstance(base_value, dict) and isinstance(value, list) and all(isinstance(v, str) for v in value):
            unknown = [name for name in value if name not in base_value]
            if unknown:
                raise ValueError(f"Unknown entries {unknown} of '{key}'. Available: {list(base_value)}.")
            configs[key] = {name: base_value[name] for name in value}
        else:
            configs[key] = value
    return configs


def load_dataset(
    configs_file:str,
    consts_file:str,
    training_models:List[str] = None,
    load_testing:bool = True,
    testing_groups:List[str] = None,
):
    """
    Load the dataset for all drone types specified in the configuration file.
    Args:
        configs_file (str): path to the configuration file (YAML) containing the dataset split information.
        consts_file (str): path to the constants file (YAML) containing the physical and drone constants.
        training_models (List[str], optional): training groups whose training data is loaded, e.g. only the groups
                whose model has to be optimized. The other training groups get an empty dataset.
                If None, the training data of all training groups is loaded.
        load_testing (bool, optional): whether to load the testing data. If False, datasets_test is empty.
        testing_groups (List[str], optional): testing groups whose testing data is loaded (if load_testing), e.g. one
                group at a time to save memory. The data of a group does not depend on the other groups.
                If None, the testing data of all testing groups is loaded.
    Returns:
        datasets_train (Dict[str, Dict[str, np.ndarray]]): dictionary containing the training dataset for each
                group and drone type with keys "xyz", "uvws", "wind_vels".
        datasets_test (Dict[str, Dict[str, np.ndarray]]): dictionary containing the test dataset for each
                group and drone type with keys "xyz", "uvws", "wind_vels".
        configs (dict): configuration dictionary loaded from the configs_file.
        consts (dict): constants dictionary loaded from the consts_file.
    """

    # Load hyper-parameters
    configs, consts = load_configs(
        configs_file=configs_file,
        consts_file=consts_file,
    )
    if training_models is None:
        training_models = list(configs['data']['training'])
    unknown = [group for group in training_models if group not in configs['data']['training']]
    if unknown:
        raise ValueError(f"Unknown training groups {unknown}. Available: {list(configs['data']['training'])}.")


    # Load all data that is used for training and testing
    # (training groups of models without trainable parameters, e.g. the hover model, have no drones)
    all_crossflows:Dict[str, List[float]] = {}
    for group in training_models:
        for drone in configs['data']['training'][group].get('drones', []):
            if drone not in all_crossflows:
                all_crossflows[drone] = configs['data']['training'][group]['crossflows']
            else:
                all_crossflows[drone] = sorted(set(all_crossflows[drone] + configs['data']['training'][group]['crossflows']))

    if testing_groups is None:
        testing_groups = list(configs['data']['testing'])
    unknown = [group for group in testing_groups if group not in configs['data']['testing']]
    if unknown:
        raise ValueError(f"Unknown testing groups {unknown}. Available: {list(configs['data']['testing'])}.")
    testing_groups = {group: configs['data']['testing'][group] for group in testing_groups} if load_testing else {}
    for group in testing_groups:
        for drone in configs['data']['testing'][group]['drones']:
            if drone not in all_crossflows:
                all_crossflows[drone] = configs['data']['testing'][group]['crossflows']
            else:
                all_crossflows[drone] = sorted(set(all_crossflows[drone] + configs['data']['testing'][group]['crossflows']))

    dataset = {}
    for drone, crossflows in all_crossflows.items():

        # Load data
        dataset_drone = load_dataset_drone(
            crossflows=crossflows,
            drone_type=drone,
            data_types=["xyz", "uvw"],
        )
        dataset[drone] = {
            "xyzs": dataset_drone["xyz"],                       # [Nw, Nx, Ny, Nz, 3]
            "uvws": dataset_drone["uvw"],                       # [Nw, Nx, Ny, Nz, 3]
            "wind_vels": np.array(dataset_drone["wind_vels"]),  # [Nw]
        }

    # Training data
    datasets_train:Dict[str, Dict[str, np.ndarray]] = {}
    for name, group in configs['data']['training'].items():

        datasets_train[name] = {}
        if name not in training_models:
            continue
        for drone_type in group.get('drones', []):
            all_xyzs = dataset[drone_type]["xyzs"]                                                       # [Nw, Nx, Ny, Nz, 3]
            all_uvws = dataset[drone_type]["uvws"]                                                       # [Nw, Nx, Ny, Nz, 3]
            all_crossflows = dataset[drone_type]["wind_vels"]                                            # [Nw]

            train_crossflows = configs['data']['training'][name]['crossflows']                                  # [Nw_train]
            xyzs = np.array([xyz for w, xyz in zip(all_crossflows, all_xyzs) if w in train_crossflows])   # [Nw_train, Nx, Ny, Nz, 3]
            uvws = np.array([uvw for w, uvw in zip(all_crossflows, all_uvws) if w in train_crossflows])   # [Nw_train, Nx, Ny, Nz, 3]
            crossflows = np.array([w for w in all_crossflows if w in train_crossflows])                   # [Nw_train], row-consistent
            datasets_train[name][drone_type] = {
                "xyzs": xyzs,
                "uvws": uvws,
                "crossflows": crossflows,
            }


    # Testing data
    datasets_test:Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    xyz_scaled_lower = {}
    xyz_scaled_upper = {}
    for name, group in testing_groups.items():
        
        datasets_test[name] = {}
        xyz_scaled_lower[name] = np.array([-np.inf, -np.inf, -np.inf])
        xyz_scaled_upper[name] = np.array([np.inf, np.inf, np.inf])
        for drone_type in group['drones']:
            all_xyzs = dataset[drone_type]["xyzs"]                                                  # [Nw, Nx, Ny, Nz, 3]
            all_uvws = dataset[drone_type]["uvws"]                                                  # [Nw, Nx, Ny, Nz, 3]
            all_crossflows = dataset[drone_type]["wind_vels"]                                       # [Nw]

            group_crossflows = group['crossflows']    # [Nw_test]
            xyzs = np.array([xyz for w, xyz in zip(all_crossflows, all_xyzs) if w in group_crossflows])   # [Nw_test, Nx, Ny, Nz, 3]
            uvws = np.array([uvw for w, uvw in zip(all_crossflows, all_uvws) if w in group_crossflows])   # [Nw_test, Nx, Ny, Nz, 3]
            crossflows = np.array([w for w in all_crossflows if w in group_crossflows])                   # [Nw_test], row-consistent
            datasets_test[name][drone_type] = {
                "xyzs": xyzs,
                "uvws": uvws,
                "crossflows": crossflows,
            }

            components = configs['data']['testing'][name]['evaluation_components']
            mask = ~np.isnan(datasets_test[name][drone_type]["uvws"][..., components]).any(axis=-1) # [Nw_test, Nx, Ny, Nz]
            xyz_not_nan = datasets_test[name][drone_type]["xyzs"][mask]                             # [N_valid, 3]
            xyz_min = np.min(xyz_not_nan, axis=0)                                                   # [3]
            xyz_max = np.max(xyz_not_nan, axis=0)                                                   # [3] 

            length_scale = consts['drones'][drone_type][configs['model']['scale_configs']['length_scale']]
            xyz_scaled_lower[name] = np.maximum(xyz_scaled_lower[name], xyz_min / length_scale)
            xyz_scaled_upper[name] = np.minimum(xyz_scaled_upper[name], xyz_max / length_scale)


    # Crop testing data
    for name, group in testing_groups.items():
        for drone_type in group['drones']:

            length_scale = consts['drones'][drone_type][configs['model']['scale_configs']['length_scale']]
            xyzs, uvws = crop_data(
                xyzs=datasets_test[name][drone_type]["xyzs"],
                uvws=datasets_test[name][drone_type]["uvws"],
                range_x=(xyz_scaled_lower[name][0] * length_scale, xyz_scaled_upper[name][0] * length_scale),
                range_y=(xyz_scaled_lower[name][1] * length_scale, xyz_scaled_upper[name][1] * length_scale),
                range_z=(xyz_scaled_lower[name][2] * length_scale, xyz_scaled_upper[name][2] * length_scale),
            ) # [Nw, Nx_cropped, Ny_cropped, Nz_cropped, 3], [Nw, Nx_cropped, Ny_cropped, Nz_cropped, 3]
            datasets_test[name][drone_type]["xyzs"] = xyzs
            datasets_test[name][drone_type]["uvws"] = uvws


    return datasets_train, datasets_test, configs, consts