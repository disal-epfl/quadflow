from typing import Dict, Tuple, Callable, Optional

import numpy as np

import quadflow_py as qf

from quadflow_python_interface.quadflow_base import QuadFlowBase



class FreestreamModel(QuadFlowBase):
    """
    Baseline that predicts only the freestream, i.e. the velocity (-crossflow, 0, 0) everywhere
    (x points opposite to the crossflow). The model has no trainable parameters and does not use the centerline.
    """
    _TIME_PREFIX = "freestream"

    # Centerline parameters used if none are given: only the crossflow of the centerline parameters is used
    _UNUSED_CENTERLINE_PARAMS = {"a": 1.0, "b": 1.0, "c": 1.0}

    def requires_optimization(
        self,
        centerline_params: Dict[str, float],
        save_path: str = None,
        configs_name: str = None,
        group_name: str = None,
    ) -> bool:
        """
        The freestream model has no trainable parameters, so no training data is needed.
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
        The freestream model has no trainable parameters. See QuadFlowBase.optimize().
        Returns:
            rs_velocity_params (None): No model parameters.
            time_record (Dict[str, float]): Unchanged timing information.
        """
        return None, time_record

    def _resolve_centerline_params(
        self,
        centerline_params: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Centerline parameters may be None since the centerline is not used. See QuadFlowBase._resolve_centerline_params().
        Args:
            centerline_params (Dict[str, float]): {"a", "b", "c"}, or None.
        Returns:
            Dict[str, float]: {"a", "b", "c"} as floats.
        """
        if centerline_params is None:
            return dict(FreestreamModel._UNUSED_CENTERLINE_PARAMS)
        return super()._resolve_centerline_params(centerline_params)

    def _rust_predictor(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: None,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], np.ndarray]:
        """
        Prediction function of the freestream for one crossflow (NumPy, no Rust). The table indices are ignored.
        See QuadFlowBase._rust_predictor().
        """
        crossflow = centerline_params.crossflow
        dtype = self._dtype

        def predictor(
            xyzs: np.ndarray,
            table_indices: Optional[qf.TableIndices] = None,
        ) -> np.ndarray:
            uvws = np.zeros_like(xyzs, dtype=dtype)    # [N, 3]
            uvws[:, 0] = -crossflow
            return uvws

        return predictor

    def _rust_input_bytes(
        self,
        drone_type: str,
        scale_params: qf.ScaleParams,
        centerline_params: qf.CenterlineParams,
        rs_velocity_params: None,
    ) -> Callable[[np.ndarray, Optional[qf.TableIndices]], int]:
        """
        The freestream is predicted with NumPy, so no Rust heap is allocated during the call: its memory is the
        points and the predicted velocities (same shape). The table indices are ignored.
        See QuadFlowBase._rust_input_bytes().
        """
        itemsize = np.dtype(self._dtype).itemsize

        def input_bytes(
            xyzs: np.ndarray,
            table_indices: Optional[qf.TableIndices] = None,
        ) -> int:
            return 2 * int(np.prod(xyzs.shape)) * itemsize

        return input_bytes

    def num_parameters(
        self,
    ) -> int:
        """
        The freestream model has no parameters. See QuadFlowBase.num_parameters().
        """
        return 0

    def model_size_bytes(
        self,
    ) -> int:
        """
        See QuadFlowBase.model_size_bytes().
        """
        return 0

    def set_num_threads(
        self,
        num_threads: int,
    ) -> None:
        """
        The freestream model is not multi-threaded. See QuadFlowBase.set_num_threads().
        """
        pass
