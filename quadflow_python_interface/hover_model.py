import functools
from typing import Dict, Any, Tuple, Callable, Optional

import numpy as np

import quadflow_py as qf

from quadflow_python_interface.quadflow_base import QuadFlowBase



class HoverModel(QuadFlowBase):
    """
    Hover baseline (see docs/hover_model.md): turbulent jet of Bauersfeld et al. below the rotor plane,
    optionally bent along the centerline. The flow at and above the rotor plane (z >= 0) and in the near field
    (below the drone within configs['evaluation']['near_far_field_threshold'], see Metrics) is not predicted (NaN).
    The model has no trainable parameters; optimize() returns None.
    """
    _TIME_PREFIX = "hover"

    # Centerline parameters used if none are given and the jet is not bent: the centerline is then unused,
    # only the crossflow of the centerline parameters is used (freestream)
    _UNUSED_CENTERLINE_PARAMS = {"a": 1.0, "b": 1.0, "c": 1.0}

    # Constants of Bauersfeld's turbulent jet (B d, S, s0), see core/src/hover.rs
    _NUM_JET_PARAMETERS = 3


    def __init__(
        self,
        configs: Dict[str, Any],
        consts: Dict[str, Any],
        bent: bool = True,
        add_freestream: bool = True,
    ):
        """
        Args:
            configs (Dict[str, Any]): Configuration dictionary containing hyperparameters.
            consts (Dict[str, Any]): Constants dictionary containing fixed parameters.
            bent (bool): Bend the jet along the centerline. If False, the jet is vertical.
            add_freestream (bool): Superpose the freestream on the hover velocity.
        """
        super().__init__(
            configs=configs,
            consts=consts,
        )

        # Bauersfeld's model is normalized with the motor-to-motor distance
        if self.configs['model']['scale_configs']['length_scale'] != 'motor2motor_distance':
            raise ValueError(f"HoverModel requires length_scale 'motor2motor_distance', "
                             f"got '{self.configs['model']['scale_configs']['length_scale']}'.")

        self.hover_configs = self._hover_configs(
            bent=bent,
            add_freestream=add_freestream,
        )

    def _hover_configs(
        self,
        bent: bool,
        add_freestream: bool,
    ):
        """
        The number of threads is the one of the velocity model, so that both models are timed alike.
        Args:
            bent (bool): Bend the jet along the centerline.
            add_freestream (bool): Superpose the freestream on the hover velocity.
        Returns:
            qf.HoverConfigs: Hover configuration object.
        """
        return qf.HoverConfigs(
            num_threads = self.configs['model']['velocity_configs']['num_threads'],
            bent = bent,
            add_freestream = add_freestream,
        )

    def _resolve_centerline_params(
        self,
        centerline_params: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Centerline parameters may be None if the jet is not bent. See QuadFlowBase._resolve_centerline_params().
        Args:
            centerline_params (Dict[str, float]): {"a", "b", "c"}, or None if the jet is not bent.
        Returns:
            Dict[str, float]: {"a", "b", "c"} as floats.
        """
        if centerline_params is None and not self.hover_configs.bent:
            return dict(HoverModel._UNUSED_CENTERLINE_PARAMS)
        return super()._resolve_centerline_params(centerline_params)

    def _hover_params(
        self,
        drone_type: str,
    ):
        """
        Args:
            drone_type (str): Quadcopter type.
        Returns:
            qf.HoverParams: Propeller diameter and number of propellers of the quadcopter type.
        """
        return qf.HoverParams(
            rotor_diameter = self.consts['drones'][drone_type]["rotor_diameter"],
            num_rotors = self.consts['drones'][drone_type]["num_rotors"],
        )

    def requires_optimization(
        self,
        centerline_params: Dict[str, float],
        save_path: str = None,
        configs_name: str = None,
        group_name: str = None,
    ) -> bool:
        """
        The hover model has no trainable parameters, so no training data is needed.
        See QuadFlowBase.requires_optimization().
        """
        return False

    def optimize(
        self,
        dataset_train: Dict[str, Dict[str, np.ndarray]],
        time_record: Dict[str, float],
        centerline_params: Dict[str, float],
        save_path: str = None,
        configs_name: str = None,
        group_name: str = None,
    ) -> Tuple[None, Dict[str, float]]:
        """
        The hover model has no trainable parameters. Kept so that HoverModel can be used in place of QuadFlow.
        See QuadFlowBase.optimize().
        Returns:
            rs_velocity_params (None): No model parameters.
            time_record (Dict[str, float]): Unchanged timing information.
        """
        return None, time_record

    def predict(
        self,
        xyzs: np.ndarray,
        crossflows: np.ndarray,
        rs_velocity_params: None,
        drone_type: str,
        time_record: Dict[str, float],
        centerline_params: Dict[str, float],
        use_table_init: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Predict the velocity field with the hover model and set the near field to NaN. The near field is the region
        below the drone (z <= 0) within configs['evaluation']['near_far_field_threshold'] of the drone in scaled
        coordinates, as in Metrics. The masking is not included in the prediction time.
        See QuadFlowBase.predict().
        """
        uvws_pred, time_record = super().predict(
            xyzs=xyzs,
            crossflows=crossflows,
            rs_velocity_params=rs_velocity_params,
            drone_type=drone_type,
            time_record=time_record,
            centerline_params=centerline_params,
            use_table_init=use_table_init,
        ) # [Nw_eval, Nx, Ny, Nz, 3]

        xyzs_scaled = self.scale_xyzs(
            xyzs=xyzs,
            drone_type=drone_type,
        ) # [Nw_eval, Nx, Ny, Nz, 3]
        near_field = (
            (xyzs_scaled[..., 2] <= 0)
            & (np.linalg.norm(xyzs_scaled, axis=-1) <= self.configs['evaluation']['near_far_field_threshold'])
        ) # [Nw_eval, Nx, Ny, Nz]
        uvws_pred[near_field] = np.nan

        return uvws_pred, time_record

    def _rust_predictor(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: None,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], np.ndarray]:
        """
        Prediction function of the hover model for one crossflow. rs_velocity_params is ignored.
        See QuadFlowBase._rust_predictor().
        """
        return functools.partial(
            qf.hover_model_py,
            scale_params=scale_params,
            hover_params=self._hover_params(drone_type),
            hover_cfgs=self.hover_configs,
            centerline_params=centerline_params,
            centerline_cfgs=self.centerline_configs,
        )

    def _rust_input_bytes(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: None,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], int]:
        """
        Size of the inputs of the hover model, with the arguments of _rust_predictor().
        See QuadFlowBase._rust_input_bytes().
        """
        return functools.partial(
            qf.hover_model_input_bytes_py,
            scale_params=scale_params,
            hover_params=self._hover_params(drone_type),
            hover_cfgs=self.hover_configs,
            centerline_params=centerline_params,
            centerline_cfgs=self.centerline_configs,
        )

    def num_parameters(
        self,
    ) -> int:
        """
        Bauersfeld's 3 constants (B d, S, s0), and the 3 centerline parameters a, b, c if the jet is bent.
        See QuadFlowBase.num_parameters().
        """
        return HoverModel._NUM_JET_PARAMETERS + (3 if self.hover_configs.bent else 0)

    def model_size_bytes(
        self,
    ) -> int:
        """
        See QuadFlowBase.model_size_bytes().
        """
        return self.num_parameters() * np.dtype(self._dtype).itemsize

    def set_num_threads(
        self,
        num_threads: int,
    ) -> None:
        """
        See QuadFlowBase.set_num_threads().
        """
        self.hover_configs = qf.HoverConfigs(
            num_threads = num_threads,
            bent = self.hover_configs.bent,
            add_freestream = self.hover_configs.add_freestream,
        )
