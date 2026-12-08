import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Callable, Optional

import numpy as np

import quadflow_py as qf



class QuadFlowBase(ABC):
    """
    Shared Python interface of the Rust models in quadflow_py: configuration objects, scaling,
    centerline, and the prediction loop over crossflows.
    Subclasses implement requires_optimization(), optimize(), _rust_predictor(), num_parameters(),
    model_size_bytes() and set_num_threads().
    """
    # Constants for velocity scaling based on configuration
    _VEL_SCALE = {
        'U0': 0,
        'Uinf': 1,
    }

    # Prefix of the timing keys in time_record, e.g. "<prefix>_predict_rs"
    _TIME_PREFIX: str = None


    def __init__(
        self,
        configs: Dict[str, Any],
        consts: Dict[str, Any]
    ):
        self.configs: Dict[str, Any] = configs
        self.consts: Dict[str, Any] = consts

        self.centerline_configs = self._centerline_configs()

        self._dtype = np.float32   # floating-point type of the Rust core (quadflow_py, see docs/compare_f64_f32.md)

    @property
    def time_prefix(self) -> str:
        """
        Returns:
            time_prefix (str): Prefix of the timing keys in time_record, e.g. "<prefix>_predict_rs".
        """
        return self._TIME_PREFIX

    @abstractmethod
    def requires_optimization(
        self,
        centerline_params: Dict[str, float],
        save_path: str = None,
        configs_name: str = None,
        group_name: str = None,
    ) -> bool:
        """
        Whether optimize() needs the training data, i.e. optimizes the model parameters instead of loading
        them from a saved model or the model has no parameters. Arguments as in optimize().
        Returns:
            requires_optimization (bool): True if optimize() uses the training data.
        """
        raise NotImplementedError

    @abstractmethod
    def optimize(
        self,
        dataset_train: Dict[str, Dict[str, np.ndarray]],
        time_record: Dict[str, float],
        centerline_params: Dict[str, float],
        save_path: str = None,
        configs_name: str = None,
        group_name: str = None,
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Optimize the model parameters for the given training data.
        Args:
            dataset_train (Dict[str, Dict[str, np.ndarray]]): Training dataset containing XYZ coordinates, UVW velocities, and wind speeds for each quadcopter type.
            time_record (Dict[str, float]): Dictionary to record timing information.
            centerline_params (Dict[str, float]): {"a", "b", "c"} of the training group
                (see training_centerline_params()).
            save_path (str, optional): base directory of the saved models, e.g. "data/models".
            configs_name (str, optional): name of the configuration file without extension, e.g. "params".
            group_name (str, optional): name of the training group, e.g. "group_all".
        Returns:
            rs_velocity_params (Any): Model parameters to pass to predict(), or None if the model has no parameters.
            time_record (Dict[str, float]): Updated timing information.
        """
        raise NotImplementedError

    @abstractmethod
    def _rust_predictor(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: Any,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], np.ndarray]:
        """
        Prediction function of one crossflow with all arguments bound except the points and the table indices,
        so that calling it runs only the Rust prediction (used to time the Rust side alone).
        Args:
            drone_type (str): Quadcopter type.
            scale_params (qf.ScaleParams): Scale parameters of the quadcopter type.
            centerline_params (qf.CenterlineParams): Centerline parameters of the crossflow.
            rs_velocity_params (Any): Model parameters returned by optimize().
        Returns:
            predictor (Callable[[np.ndarray, Optional[qf.TableIndices]], np.ndarray]): Called as
                predictor(xyzs, table_indices=table_indices) with xyzs the contiguous XYZ coordinates [N, 3] and
                table_indices the warm-start indices of the centerline search (or None), returning the predicted
                UVW velocities [N, 3].
        """
        raise NotImplementedError

    @abstractmethod
    def _rust_input_bytes(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: Any,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], int]:
        """
        Size of all inputs of the prediction function returned by _rust_predictor() with the same arguments: the
        points, the warm-start indices, the model parameters and every parameter/configuration struct, as used by
        the Rust core. Together with the Rust heap allocated during the call (qf.memory_peak_py()), this is all
        memory needed for one prediction, without Python overhead.
        Args:
            drone_type (str): Quadcopter type.
            scale_params (qf.ScaleParams): Scale parameters of the quadcopter type.
            centerline_params (qf.CenterlineParams): Centerline parameters of the crossflow.
            rs_velocity_params (Any): Model parameters returned by optimize().
        Returns:
            input_bytes (Callable[[np.ndarray, Optional[qf.TableIndices]], int]): Called as
                input_bytes(xyzs, table_indices=table_indices) with the arguments of the predictor, returning the
                size of the inputs in bytes.
        """
        raise NotImplementedError

    @abstractmethod
    def num_parameters(
        self,
    ) -> int:
        """
        Returns:
            num_parameters (int): Number of parameters of the model (fitted or taken from the literature).
        """
        raise NotImplementedError

    @abstractmethod
    def model_size_bytes(
        self,
    ) -> int:
        """
        Returns:
            model_size_bytes (int): Memory size of the model parameters in bytes (without the grid coordinates).
        """
        raise NotImplementedError

    @abstractmethod
    def set_num_threads(
        self,
        num_threads: int,
    ) -> None:
        """
        Set the number of threads used by the Rust prediction.
        Args:
            num_threads (int): Number of threads.
        """
        raise NotImplementedError

    def _predict_flat(
        self,
        xyzs: np.ndarray,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: Any,
        table_indices: qf.TableIndices,
    ) -> np.ndarray:
        """
        Predict the velocity field in Rust for one crossflow.
        Args:
            xyzs (np.ndarray): Contiguous XYZ coordinates [N, 3].
            drone_type (str): Quadcopter type.
            scale_params (qf.ScaleParams): Scale parameters of the quadcopter type.
            centerline_params (qf.CenterlineParams): Centerline parameters of the crossflow.
            rs_velocity_params (Any): Model parameters returned by optimize().
            table_indices (qf.TableIndices): Warm-start indices of the centerline search, or None.
        Returns:
            uvws (np.ndarray): Predicted UVW velocities [N, 3].
        """
        predictor = self._rust_predictor(
            drone_type=drone_type,
            scale_params=scale_params,
            centerline_params=centerline_params,
            rs_velocity_params=rs_velocity_params,
        )
        return predictor(xyzs, table_indices=table_indices)

    def _scale_params(
        self,
        drone_type: str,
    ) -> qf.ScaleParams:
        """
        Calculate the scale parameters for the given quadcopter type in Rust.
        Args:
            drone_type (str): Quadcopter type for which to calculate scale parameters.
        Returns:
            qf.ScaleParams: Scale parameters object.
        """
        length_scale = None
        num_propellers = None
        if self.configs['model']['scale_configs']['length_scale'] == 'rotor_diameter':
            length_scale = self.consts['drones'][drone_type]["rotor_diameter"]
            num_propellers = self.consts['drones'][drone_type]["num_rotors"]
        elif self.configs['model']['scale_configs']['length_scale'] == 'motor2motor_distance':
            length_scale = self.consts['drones'][drone_type]["motor2motor_distance"]
            num_propellers = 1
        else:
            raise ValueError(f"Unknown length_scale type: {self.configs['model']['scale_configs']['length_scale']}")

        return qf.ScaleParams(
            air_density=self.consts['physics']['air_density'],
            gravity_acc=self.consts['physics']['gravity'],
            mass=self.consts['drones'][drone_type]["mass"],
            length_scale=length_scale,
            num_propellers=num_propellers,
            u_scale=QuadFlowBase._VEL_SCALE[self.configs['model']['scale_configs']['U_scale']],
            v_scale=QuadFlowBase._VEL_SCALE[self.configs['model']['scale_configs']['V_scale']],
            w_scale=QuadFlowBase._VEL_SCALE[self.configs['model']['scale_configs']['W_scale']],
        )

    def _centerline_configs(
        self,
    ):
        """
        Returns:
            qf.CenterlineConfigs: Centerline configuration object.
        """
        return qf.CenterlineConfigs(
            num_samples = self.configs['model']['centerline_configs']['num_samples'],
            min_zc = self.configs['model']['centerline_configs']['min_zc'],
            local_search_region = self.configs['model']['centerline_configs']['local_search_region'],
            local_search_step_size = self.configs['model']['centerline_configs']['local_search_step_size'],
            local_search_step_devider = self.configs['model']['centerline_configs']['local_search_step_devider'],
        )

    def training_centerline_params(
        self,
        group_name: str,
    ) -> Dict[str, float]:
        """
        Centerline parameters a, b, c of a training group.
        Args:
            group_name (str): name of the training group (configs['data']['training'][group_name]).
        Returns:
            Dict[str, float]: {"a", "b", "c"} of the training group.
        """
        training_cfgs = self.configs['data']['training']
        if group_name not in training_cfgs:
            raise ValueError(f"Unknown training group '{group_name}'. Available: {list(training_cfgs)}.")
        if 'centerline_params' not in training_cfgs[group_name]:
            raise ValueError(f"Training group '{group_name}' has no centerline_params "
                             f"(configs['data']['training']['{group_name}']['centerline_params']).")
        return self._resolve_centerline_params(training_cfgs[group_name]['centerline_params'])

    def _resolve_centerline_params(
        self,
        centerline_params: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Args:
            centerline_params (Dict[str, float]): {"a", "b", "c"} of a training group.
        Returns:
            Dict[str, float]: {"a", "b", "c"} as floats.
        """
        if centerline_params is None:
            raise ValueError("No centerline parameters given. Pass the centerline parameters of the training group "
                             "(configs['data']['training'][<group>]['centerline_params']).")
        missing = [k for k in ("a", "b", "c") if k not in centerline_params]
        if missing:
            raise ValueError(f"Centerline parameters {centerline_params} are missing {missing}.")
        return {k: float(centerline_params[k]) for k in ("a", "b", "c")}

    def _centerline_params(
        self,
        drone_type: str,
        crossflow: float,
        centerline_params: Dict[str, float],
        scale_params: qf.ScaleParams = None
    ):
        """
        Args:
            drone_type (str): Quadcopter type for which to calculate centerline parameters.
            crossflow (float): Crossflow velocity in m/s.
            centerline_params (Dict[str, float]): {"a", "b", "c"} of the training group
                (see training_centerline_params()).
            scale_params (qf.ScaleParams, optional): Scale parameters object.
                If None, it will be calculated based on the drone type.
        Returns:
            qf.CenterlineParams: Centerline parameters object.
        """
        abc = self._resolve_centerline_params(centerline_params)

        if scale_params is None:
            scale_params = self._scale_params(
                drone_type=drone_type,
            )

        induced_vel = self.calc_induced_vel(
            drone_type=drone_type,
            scale_params=scale_params,
        )

        return qf.CenterlineParams(
            a = abc['a'],
            b = abc['b'],
            a_inv = 1.0 / abc['a'],
            b_inv = 1.0 / abc['b'],
            c = abc['c'],
            length_scale = scale_params.length_scale,
            induced_vel = induced_vel,
            crossflow = crossflow,
        )

    def calc_induced_vel(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams = None
    ) -> float:
        """
        Calculate the induced velocity for the given quadcopter type in Rust.
        Args:
            drone_type (str): Quadcopter type for which to calculate induced velocity.
        Returns:
            (float): Induced velocity in m/s.
        """
        if scale_params is None:
            scale_params = self._scale_params(
                drone_type=drone_type,
            )

        return qf.calc_induced_velocity_py(
            params=scale_params,
        )

    def scale_xyzs(
        self,
        xyzs: np.ndarray,
        drone_type: str,
    ) -> np.ndarray:
        """
        Scale XYZ coordinates in Rust using the given scale parameters.
        Args:
            xyzs (np.ndarray): Input XYZ coordinates [..., 3].
            drone_type (str): Quadcopter type for which to scale XYZ coordinates.
        Returns:
            xyzs_scaled (np.ndarray): Scaled XYZ coordinates [..., 3].
        """
        xyzs = np.asarray(xyzs, dtype=self._dtype)

        scale_params = self._scale_params(
            drone_type=drone_type,
        )

        xyzs_scaled = qf.scale_xyzs_py(
            xyzs=np.ascontiguousarray(xyzs.reshape(-1, 3)),
            params=scale_params,
        )
        return xyzs_scaled.reshape(xyzs.shape)

    def unscale_xyzs(
        self,
        xyzs: np.ndarray,
        drone_type: str,
    ) -> np.ndarray:
        """
        Unscale XYZ coordinates in Rust using the given scale parameters.
        Args:
            xyzs (np.ndarray): Scaled XYZ coordinates [..., 3].
            drone_type (str): Quadcopter type for which to unscale XYZ coordinates.
        Returns:
            xyzs_unscaled (np.ndarray): Unscaled XYZ coordinates [..., 3].
        """
        xyzs = np.asarray(xyzs, dtype=self._dtype)

        scale_params = self._scale_params(
            drone_type=drone_type,
        )

        xyzs_unscaled = qf.unscale_xyzs_py(
            xyzs=np.ascontiguousarray(xyzs.reshape(-1, 3)),
            params=scale_params,
        )
        return xyzs_unscaled.reshape(xyzs.shape)

    def scale_uvws(
        self,
        uvws: np.ndarray,
        crossflow: float,
        drone_type: str,
    ) -> np.ndarray:
        """
        Scale UVW velocities in Rust using the given scale parameters.
        Args:
            uvws (np.ndarray): Input UVW velocities [..., 3].
            crossflow (float): Crossflow velocity.
            drone_type (str): Quadcopter type for which to scale UVW velocities.
        Returns:
            uvws_scaled (np.ndarray): Scaled UVW velocities [..., 3].
        """
        uvws = np.asarray(uvws, dtype=self._dtype)

        scale_params = self._scale_params(
            drone_type=drone_type,
        )

        uvws_scaled = qf.scale_uvws_py(
            uvws=np.ascontiguousarray(uvws.reshape(-1, 3)),
            crossflow=crossflow,
            params=scale_params,
        )
        return uvws_scaled.reshape(uvws.shape)

    def unscale_uvws(
        self,
        uvws: np.ndarray,
        crossflow: float,
        drone_type: str,
    ) -> np.ndarray:
        """
        Unscale UVW velocities in Rust using the given scale parameters.
        Args:
            uvws (np.ndarray): Scaled UVW velocities [..., 3].
            crossflow (float): Crossflow velocity.
            drone_type (str): Quadcopter type for which to unscale UVW velocities.
        Returns:
            uvws_unscaled (np.ndarray): Unscaled UVW velocities [..., 3].
        """
        uvws = np.asarray(uvws, dtype=self._dtype)

        scale_params = self._scale_params(
            drone_type=drone_type,
        )

        uvws_unscaled = qf.unscale_uvws_py(
            uvws=np.ascontiguousarray(uvws.reshape(-1, 3)),
            crossflow=crossflow,
            params=scale_params,
        )
        return uvws_unscaled.reshape(uvws.shape)

    def xcs(
        self,
        zcs: np.ndarray,
        crossflow: float,
        drone_type: str,
        centerline_params: Dict[str, float],
    ):
        """
        Calculate the negative x-coordinate of the centerline for the given z-coordinates in Rust.
        Args:
            zcs (np.ndarray): Input z-coordinates [N].
            crossflow (float): Crossflow velocity.
            drone_type (str): Quadcopter type.
            centerline_params (Dict[str, float]): {"a", "b", "c"} of the training group
                (see training_centerline_params()).
        Returns:
            xcs (np.ndarray): Negative x-coordinates [N].
        """
        centerline_params = self._centerline_params(
            drone_type=drone_type,
            crossflow=crossflow,
            centerline_params=centerline_params,
        )

        xcs = qf.neg_xcs_py(
            zcs=np.ascontiguousarray(zcs, dtype=self._dtype),
            params=centerline_params,
        )
        return np.asarray(xcs, dtype=self._dtype)

    def predict(
        self,
        xyzs: np.ndarray,
        crossflows: np.ndarray,
        rs_velocity_params: Any,
        drone_type: str,
        time_record: Dict[str, float],
        centerline_params: Dict[str, float],
        use_table_init: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Predict velocity fields in Rust for the given evaluation data.
        Args:
            xyzs (np.ndarray): XYZ coordinates for prediction [Nw_eval, Nx, Ny, Nz, 3].
            crossflows (np.ndarray): Crossflows [Nw_eval].
            rs_velocity_params (Any): Model parameters returned by optimize(), None if the model has no parameters.
            drone_type (str): Quadcopter type for which to predict velocity fields.
            time_record (Dict[str, float]): Dictionary to record timing information for prediction.
            centerline_params (Dict[str, float]): {"a", "b", "c"} of the training group
                (see training_centerline_params()).
            use_table_init (bool): Whether to warm-start the centerline search with the indices of the previous crossflow.
        Returns:
            uvws_pred (np.ndarray): Predicted UVW velocities [Nw_eval, Nx, Ny, Nz, 3].
            time_record (Dict[str, float]): Updated timing information after prediction.
        """
        xyzs = np.asarray(xyzs, dtype=self._dtype) # [Nw_eval, Nx, Ny, Nz, 3]
        crossflows = np.asarray(crossflows, dtype=self._dtype) # [Nw_eval]
        Nw_eval, Nx, Ny, Nz, _ = xyzs.shape

        # Pre-compute loop-invariant values
        scale_params = self._scale_params(
            drone_type=drone_type,
        )

        rs_table_indices = None
        if use_table_init:
            rs_table_indices = qf.TableIndices(
                idxs=np.zeros((Nx * Ny * Nz,), dtype=np.uint64),
                use_idxs_as_init=False,
            )

        uvws_pred = np.full((Nw_eval, Nx * Ny * Nz, 3), np.nan, dtype=self._dtype)
        for i, crossflow in enumerate(crossflows):

            time_start_py = time.perf_counter()

            xyzs_flat = np.ascontiguousarray(xyzs[i].reshape(Nx * Ny * Nz, 3))

            rs_centerline_params = self._centerline_params(
                drone_type=drone_type,
                crossflow=crossflow,
                centerline_params=centerline_params,
                scale_params=scale_params,
            )
            predictor = self._rust_predictor(
                drone_type=drone_type,
                scale_params=scale_params,
                centerline_params=rs_centerline_params,
                rs_velocity_params=rs_velocity_params,
            )

            # Do not use table indices as init for the first wind velocity, since they are all zeros and not informative
            if use_table_init:
                rs_table_indices.use_idxs_as_init = (i > 0)

            # Only the Rust prediction is timed as Rust time
            time_start_rs = time.perf_counter()
            uvws_pred_i = predictor(xyzs_flat, table_indices=rs_table_indices)
            time_end_rs = time.perf_counter()
            uvws_pred[i] = uvws_pred_i

            time_end_py = time.perf_counter()
            if not use_table_init or i > 0:
                self._record_time(
                    time_record=time_record,
                    stage="predict",
                    count=Nx * Ny * Nz,
                    time_rs=time_end_rs - time_start_rs,
                    time_py=(time_end_py - time_start_py) - (time_end_rs - time_start_rs),
                )

        uvws_pred = uvws_pred.reshape(Nw_eval, Nx, Ny, Nz, 3)
        return uvws_pred, time_record

    def _record_time(
        self,
        time_record: Dict[str, float],
        stage: str,
        count: float,
        time_rs: float,
        time_py: float,
    ) -> None:
        """
        Accumulate timing information in time_record under the keys
        "<prefix>_<stage>_count", "<prefix>_<stage>_rs" and "<prefix>_<stage>_py".
        Args:
            time_record (Dict[str, float]): Dictionary to record timing information.
            stage (str): "optimize" or "predict".
            count (float): Number of optimizations or predicted points.
            time_rs (float): Time spent in Rust (s).
            time_py (float): Time spent in Python (s).
        """
        for key, value in (("count", count), ("rs", time_rs), ("py", time_py)):
            name = f"{self._TIME_PREFIX}_{stage}_{key}"
            time_record[name] = time_record.get(name, 0.0) + value
