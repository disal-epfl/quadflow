import os
import logging
import time
import functools
from typing import Dict, Any, Optional, Tuple, Callable

import numpy as np

import quadflow_py as qf

from quadflow_python_interface.quadflow_base import QuadFlowBase



class QuadFlow(QuadFlowBase):
    """
    Proposed model: velocity field regressed per cell of a grid in the bent-Cartesian
    coordinates (s, r, t) of the centerline.
    """
    _TIME_PREFIX = "rust"


    def __init__(
        self,
        configs: Dict[str, Any],
        consts: Dict[str, Any]
    ):
        super().__init__(
            configs=configs,
            consts=consts,
        )

        self.grid_configs = self._grid_configs()
        self.velocity_configs = self._velocity_configs()

        # Raw velocity-model arrays from the most recent optimize()/load, used for saving.
        # qf.VelocityParams is opaque (no getters), so we keep the arrays here.
        self._srts = None
        self._opqs_params = None

    def _grid_configs(
        self,
    ):
        """
        Returns:
            qf.GridConfigs: Grid configuration object.
        """
        return qf.GridConfigs(
            s_num = self.configs['model']['grid_configs']['s_num'],
            s_min = self.configs['model']['grid_configs']['s_min'],
            s_max = self.configs['model']['grid_configs']['s_max'],
            r_num = self.configs['model']['grid_configs']['r_num'],
            r_min = self.configs['model']['grid_configs']['r_min'],
            r_max = self.configs['model']['grid_configs']['r_max'],
            t_num = self.configs['model']['grid_configs']['t_num'],
            t_min = self.configs['model']['grid_configs']['t_min'],
            t_max = self.configs['model']['grid_configs']['t_max'],
        )

    def _velocity_configs(
        self,
    ):
        """
        Returns:
            qf.VelocityConfigs: Velocity configuration object.
        """
        return qf.VelocityConfigs(
            poly_order = self.configs['model']['velocity_configs']['poly_order'],
            num_threads = self.configs['model']['velocity_configs']['num_threads'],
        )

    def _optimize_configs(
        self,
        dataset_train: Dict[str, Dict[str, np.ndarray]],
    ):
        """
        Build the optimization configuration for the given training group.
        If min_num_drones or min_num_crossflows is None, it is set to the number of drones or the
        number of unique crossflows in the training group, respectively.
        Args:
            dataset_train (Dict[str, Dict[str, np.ndarray]]): Training dataset of one training group,
                dataset_train[drone_type]['crossflows'] = [Nw].
        Returns:
            qf.OptimizeConfigs: Optimization configuration object.
        """
        optimize_cfgs = self.configs['model']['optimize_configs']

        extrapolation_sigma = optimize_cfgs['extrapolation_sigma']
        if extrapolation_sigma in (None, 'None'):
            extrapolation_sigma = None

        min_num_drones = optimize_cfgs['min_num_drones']
        if min_num_drones in (None, 'None'):
            min_num_drones = len(dataset_train)

        min_num_crossflows = optimize_cfgs['min_num_crossflows']
        if min_num_crossflows in (None, 'None'):
            all_crossflows = [np.asarray(d['crossflows']) for d in dataset_train.values()]
            min_num_crossflows = len(np.unique(np.concatenate(all_crossflows))) if all_crossflows else 0

        return qf.OptimizeConfigs(
            num_threads = optimize_cfgs['num_threads'],
            min_num_crossflows = int(min_num_crossflows),
            min_samples_per_crossflow = optimize_cfgs['min_samples_per_crossflow'],
            min_num_drones = int(min_num_drones),
            extrapolation_sigma = extrapolation_sigma,
        )

    def save_velocity_params(
        self,
        path: str,
        centerline_params: Dict[str, float],
    ) -> None:
        """
        Save the optimized velocity model parameters to a .npz file.
        The parameters from the most recent optimize()/load_velocity_params() call are saved.
        Args:
            path (str): Destination .npz path.
            centerline_params (Dict[str, float]): {"a", "b", "c"} used to optimize the parameters.
                Stored in the file so that loading can check that the model matches the centerline.
        """
        if self._srts is None or self._opqs_params is None:
            raise RuntimeError(
                "No velocity params to save. Call optimize() or load_velocity_params() first."
            )

        abc = self._resolve_centerline_params(centerline_params)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            srts=self._srts,
            opqs_params=self._opqs_params,
            centerline_abc=np.array([abc['a'], abc['b'], abc['c']]),
        )

    def saved_centerline_params(
        self,
        path: str,
    ) -> Dict[str, float] | None:
        """
        Centerline parameters stored in a saved model.
        Args:
            path (str): .npz path (as written by save_velocity_params()).
        Returns:
            Dict[str, float] | None: {"a", "b", "c"} used to optimize the saved model, or None if the file
                does not contain them (saved before the centerline parameters were stored).
        """
        with np.load(path) as data:
            if 'centerline_abc' not in data:
                return None
            a, b, c = data['centerline_abc']
        return {"a": float(a), "b": float(b), "c": float(c)}

    def load_velocity_params(
        self,
        path: str,
    ) -> qf.VelocityParams:
        """
        Load velocity model parameters from a .npz file and reconstruct a qf.VelocityParams.
        Args:
            path (str): Source .npz path (as written by save_velocity_params()).
        Returns:
            qf.VelocityParams: Reconstructed velocity model parameters.
        """
        data = np.load(path)
        self._srts = data['srts']
        self._opqs_params = data['opqs_params']

        return qf.VelocityParams(
            srts=self._srts,
            opqs_params=self._opqs_params,
        )

    def _model_path(
        self,
        save_path: str,
        configs_name: str,
        group_name: str,
    ) -> Optional[str]:
        """
        Args:
            save_path (str): base directory of the saved models, e.g. "data/models".
            configs_name (str): name of the configuration file without extension, e.g. "params". It is not part of
                the path, but the model is neither loaded nor saved if it is None.
            group_name (str): name of the training group, e.g. "group_all".
        Returns:
            model_path (Optional[str]): <save_path>/<file name>, the file name being
                configs['data']['training'][group_name]['save_name'] if the training group defines one
                (e.g. "velocity_params.npz"), otherwise velocity_params_<group_name>.npz;
                or None if any of the arguments is None.
        """
        if save_path is None or configs_name is None or group_name is None:
            return None
        group_cfgs = self.configs.get('data', {}).get('training', {}).get(group_name) or {}
        return os.path.join(save_path, group_cfgs.get('save_name', f"velocity_params_{group_name}.npz"))

    def _loadable_model_path(
        self,
        centerline_params: Dict[str, float],
        save_path: str,
        configs_name: str,
        group_name: str,
        log: bool = True,
    ) -> Optional[str]:
        """
        Saved model that is loaded instead of optimizing: configs['model']['load_model'] is set and the model
        at _model_path() exists and was optimized with the same centerline parameters.
        Args:
            centerline_params (Dict[str, float]): {"a", "b", "c"} of the training group.
            save_path (str): base directory of the saved models, e.g. "data/models".
            configs_name (str): name of the configuration file without extension, e.g. "params".
            group_name (str): name of the training group, e.g. "group_all".
            log (bool): Log why a saved model cannot be loaded.
        Returns:
            model_path (Optional[str]): Path of the saved model, or None if the model has to be optimized.
        """
        model_path = self._model_path(
            save_path=save_path,
            configs_name=configs_name,
            group_name=group_name,
        )
        if not self.configs.get('model', {}).get('load_model', False) or model_path is None:
            return None

        centerline_params = self._resolve_centerline_params(centerline_params)
        if not os.path.exists(model_path):
            if log:
                logging.warning(f"No velocity params found at {model_path}, optimizing instead")
            return None
        saved_abc = self.saved_centerline_params(model_path)
        if saved_abc is None:
            if log:
                logging.warning(f"Velocity params at {model_path} do not store their centerline parameters, "
                                f"optimizing instead")
            return None
        if not all(np.isclose(saved_abc[k], centerline_params[k]) for k in ("a", "b", "c")):
            if log:
                logging.warning(f"Velocity params at {model_path} were optimized with centerline parameters "
                                f"{saved_abc}, but {centerline_params} are configured, optimizing instead")
            return None
        return model_path

    def requires_optimization(
        self,
        centerline_params: Dict[str, float],
        save_path: str = None,
        configs_name: str = None,
        group_name: str = None,
    ) -> bool:
        """
        Whether optimize() optimizes the parameters, i.e. needs the training data, instead of loading a saved model.
        See QuadFlowBase.requires_optimization().
        """
        return self._loadable_model_path(
            centerline_params=centerline_params,
            save_path=save_path,
            configs_name=configs_name,
            group_name=group_name,
            log=False,
        ) is None

    def optimize(
        self,
        dataset_train: Dict[str, Dict[str, np.ndarray]],
        time_record: Dict[str, float],
        centerline_params: Dict[str, float],
        save_path: str = None,
        configs_name: str = None,
        group_name: str = None,
    ) -> Tuple[qf.VelocityParams, Dict[str, float]]:
        """
        Optimize velocity model parameters in Rust for the given training data and centerline parameters.
        The velocity params are loaded from/saved to _model_path(), e.g. <save_path>/velocity_params_<group_name>.npz.
        A saved model is only loaded if it was optimized with the same centerline parameters.
        Args:
            dataset_train (Dict[str, Dict[str, np.ndarray]]): Training dataset containing XYZ coordinates, UVW velocities, and wind speeds for each quadcopter type.
            time_record (Dict[str, float]): Dictionary to record timing information for optimization and prediction.
            centerline_params (Dict[str, float]): {"a", "b", "c"} of the training group
                (see training_centerline_params()).
            save_path (str, optional): base directory of the saved models, e.g. "data/models".
            configs_name (str, optional): name of the configuration file without extension, e.g. "params".
            group_name (str, optional): name of the training group, e.g. "group_all".
                If any of save_path, configs_name or group_name is None, the model is neither loaded nor saved.
        Returns:
            velocity_params (qf.VelocityParams): Optimized velocity model parameters containing SRTs, OPQs bias, and OPQs slope.
            time_record (Dict[str, float]): Updated timing information after optimization.
        """
        # Load a previously-saved model instead of optimizing, or save after optimizing,
        # according to the `model` config (keys are optional; default to no save/load).
        save_model = self.configs.get('model', {}).get('save_model', False)
        model_path = self._model_path(
            save_path=save_path,
            configs_name=configs_name,
            group_name=group_name,
        )

        centerline_params = self._resolve_centerline_params(centerline_params)

        loadable_path = self._loadable_model_path(
            centerline_params=centerline_params,
            save_path=save_path,
            configs_name=configs_name,
            group_name=group_name,
        )
        if loadable_path is not None:
            logging.info(f"Loading velocity params from {loadable_path}")
            return self.load_velocity_params(loadable_path), time_record

        start_time_py = time.perf_counter()

        optimize_configs = self._optimize_configs(dataset_train)
        logging.info(f"Optimizing {group_name if group_name is not None else 'training group'}: "
                     f"min_num_drones={optimize_configs.min_num_drones}, "
                     f"min_num_crossflows={optimize_configs.min_num_crossflows}, "
                     f"centerline_params={centerline_params}")

        # Convert data to Rust-compatible formats
        rs_list_uvws: list[np.ndarray] = []
        rs_list_xyzs: list[np.ndarray] = []
        rs_list_centerline_params = []
        rs_list_scale_params = []
        rs_list_drone_indices: list[int] = []
        for drone_idx, drone_type in enumerate(dataset_train):
            xyzs = dataset_train[drone_type]['xyzs'] # [Nw, Nx, Ny, Nz, 3]
            uvws = dataset_train[drone_type]['uvws'] # [Nw, Nx, Ny, Nz, 3]
            crossflows = dataset_train[drone_type]['crossflows'] # [Nw]

            for crossflow, xyz, uvw in zip(crossflows, xyzs, uvws):

                xyz_temp = np.asarray(xyz, dtype=self._dtype).reshape(-1, 3)
                uvw_temp = np.asarray(uvw, dtype=self._dtype).reshape(-1, 3)
                mask = ~(np.isnan(xyz_temp).any(axis=1)) & ~(np.isnan(uvw_temp).any(axis=1))
                xyz_cont = np.ascontiguousarray(xyz_temp[mask], dtype=self._dtype)
                uvw_cont = np.ascontiguousarray(uvw_temp[mask], dtype=self._dtype)

                scale_params = self._scale_params(
                    drone_type=drone_type,
                )

                rs_centerline_params = self._centerline_params(
                    drone_type=drone_type,
                    crossflow=crossflow,
                    centerline_params=centerline_params,
                    scale_params=scale_params,
                )

                rs_list_uvws.append(uvw_cont)
                rs_list_xyzs.append(xyz_cont)
                rs_list_centerline_params.append(rs_centerline_params)
                rs_list_scale_params.append(scale_params)
                rs_list_drone_indices.append(drone_idx)


        # Optimize velocity model parameters in Rust
        time_start_rs = time.perf_counter()
        rs_srts, rs_params = qf.optimize_velocity_params_py(
            list_uvws=rs_list_uvws,
            list_xyzs=rs_list_xyzs,
            list_scale_params=rs_list_scale_params,
            list_centerline_params=rs_list_centerline_params,
            list_drone_indices=rs_list_drone_indices,
            centerline_cfgs=self.centerline_configs,
            grid_cfgs=self.grid_configs,
            optimize_cfgs=optimize_configs,
            velocity_cfgs=self.velocity_configs,
        ) # [Ns, Nr, Nt, 3], [Ns, Nr, Nt, 3], [Ns, Nr, Nt, 3]
        time_end_rs = time.perf_counter()

        # Keep the raw arrays so the model can be serialized (VelocityParams is opaque).
        self._srts = rs_srts
        self._opqs_params = rs_params

        # Get parameters from Rust
        rs_velocity_params = qf.VelocityParams(
            srts=rs_srts,
            opqs_params=rs_params,
        )

        end_time_py = time.perf_counter()
        self._record_time(
            time_record=time_record,
            stage="optimize",
            count=1,
            time_rs=time_end_rs - time_start_rs,
            time_py=(end_time_py - start_time_py) - (time_end_rs - time_start_rs),
        )

        if save_model and model_path is not None:
            self.save_velocity_params(model_path, centerline_params=centerline_params)
            logging.info(f"Saved velocity params to {model_path}")

        return rs_velocity_params, time_record

    def _rust_predictor(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: qf.VelocityParams,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], np.ndarray]:
        """
        Prediction function of the optimized velocity model for one crossflow. See QuadFlowBase._rust_predictor().
        """
        return functools.partial(
            qf.velocity_model_py,
            scale_params=scale_params,
            velocity_params=rs_velocity_params,
            velocity_cfgs=self.velocity_configs,
            grid_cfgs=self.grid_configs,
            centerline_params=centerline_params,
            centerline_cfgs=self.centerline_configs,
        )

    def _rust_input_bytes(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: qf.VelocityParams,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], int]:
        """
        Size of the inputs of the optimized velocity model, with the arguments of _rust_predictor().
        See QuadFlowBase._rust_input_bytes().
        """
        return functools.partial(
            qf.velocity_model_input_bytes_py,
            scale_params=scale_params,
            velocity_params=rs_velocity_params,
            velocity_cfgs=self.velocity_configs,
            grid_cfgs=self.grid_configs,
            centerline_params=centerline_params,
            centerline_cfgs=self.centerline_configs,
        )

    def num_parameters(
        self,
    ) -> int:
        """
        Finite regression coefficients of all grid cells (cells x 3 velocity components x (poly_order + 1)) and the
        3 centerline parameters a, b, c. See QuadFlowBase.num_parameters().
        """
        if self._opqs_params is None:
            raise RuntimeError("No velocity params. Call optimize() or load_velocity_params() first.")
        return int(np.isfinite(self._opqs_params).sum()) + 3

    def model_size_bytes(
        self,
    ) -> int:
        """
        Regression coefficients of all grid cells and the 3 centerline parameters; the grid coordinates (srts) are not
        counted. See QuadFlowBase.model_size_bytes().
        """
        if self._opqs_params is None:
            raise RuntimeError("No velocity params. Call optimize() or load_velocity_params() first.")
        return int(self._opqs_params.nbytes) + 3 * np.dtype(self._dtype).itemsize

    def set_num_threads(
        self,
        num_threads: int,
    ) -> None:
        """
        See QuadFlowBase.set_num_threads().
        """
        self.velocity_configs = qf.VelocityConfigs(
            poly_order = self.configs['model']['velocity_configs']['poly_order'],
            num_threads = num_threads,
        )
