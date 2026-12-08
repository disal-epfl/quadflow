"""
Table IV of the paper: run time and peak memory of the Rust implementation of the proposed model and the hover model
to predict 10^5 random points of a velocity field, sequentially (one point per call) and in a batch on 1 and 8 cores.
The run times depend on the machine and on its load: run it on an otherwise idle machine.

Run from the repository root:
    python scripts/ral_2026/table4_runtime_memory.py
Configuration: quadflow_configs/ral_2026/table4_runtime_memory.yaml
Output: data/results/ral_2026/table4_runtime_memory.txt (LaTeX) and .pdf
The models are trained if they are not saved in data/models yet.
"""
import os
import sys
import gc
import time
import logging
from typing import Dict, Any, List, Tuple

import numpy as np

import quadflow_py as qf

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.load_data import load_configs, load_dataset_drone
from scripts.ral_2026.utilities.latex_table import create_measurement_table
from quadflow_python_interface import QuadFlowBase
from scripts.utilities.experiment import load_model




CONFIGS_FILE = "quadflow_configs/ral_2026/table4_runtime_memory.yaml"
CONSTANTS_FILE = "quadflow_configs/constants.yaml"

BYTES_PER_MB = 1e6
NS_PER_S = 1e9

# Names of the batch sizes in configs['time_measurements']['batch_sizes'] in the table
BATCH_NAMES = {1: "Sequential", "all": "Batch"}


def measure_drone(
    model: QuadFlowBase,
    rs_velocity_params: Any,
    centerline_params: Dict[str, float],
    drone_type: str,
    xyzs: np.ndarray,
    crossflows: List[float],
    batch_size: Any,
    include_warmup_step: bool,
    point_indices: np.ndarray,
) -> Tuple[List[float], List[float]]:
    """
    Measure the Rust time and peak memory to predict the random points of each repetition, for all crossflows of one
    drone. The crossflows are predicted in order, warm-starting the centerline search of each repetition with the
    table indices of the previous crossflow (same points), as QuadFlowBase.predict() does. Only the Rust calls are
    timed (the arguments are prepared beforehand).
    The peak memory is all memory needed by the Rust core to predict the points of one repetition, without Python
    overhead: the inputs of a call (points, warm-start indices, model parameters and every parameter/configuration
    struct, see QuadFlowBase._rust_input_bytes()) plus the maximum Rust heap allocated during the call(s)
    (see core/src/memory.rs). For batch size 1, it is the peak of one call (all calls have equal inputs).
    Args:
        model (QuadFlowBase): Model.
        rs_velocity_params (Any): Model parameters.
        centerline_params (Dict[str, float]): {"a", "b", "c"} of the training model, or None.
        drone_type (str): Drone type.
        xyzs (np.ndarray): XYZ coordinates [Nw, Nx, Ny, Nz, 3].
        crossflows (List[float]): Crossflows [Nw].
        batch_size (Any): "all" to predict the points of a repetition with one call, 1 to predict them one at a time.
        include_warmup_step (bool): Include the first crossflow (cold start of the centerline search) in the results.
        point_indices (np.ndarray): Indices of the random points of each repetition in the flattened field [R, M].
    Returns:
        times_ns (List[float]): Time to predict the M points in ns, one value per repetition and recorded crossflow.
        peaks_bytes (List[float]): Peak memory in bytes, one value per repetition and recorded crossflow.
    """
    if batch_size not in BATCH_NAMES:
        raise ValueError(f"Unknown batch size {batch_size!r}. Options: {list(BATCH_NAMES)}.")
    num_field_points = int(np.prod(xyzs.shape[1:4]))
    num_repetitions, num_points = point_indices.shape
    scale_params = model._scale_params(
        drone_type=drone_type,
    )

    # Warm-start indices of the centerline search of each repetition: one TableIndices for the points of the
    # repetition (batched), or one per point (sequential)
    if batch_size == "all":
        table_indices = [[qf.TableIndices(idxs=np.zeros(num_points, dtype=np.uint64), use_idxs_as_init=False)]
                         for _ in range(num_repetitions)]
    else:
        table_indices = [[qf.TableIndices(idxs=np.zeros(1, dtype=np.uint64), use_idxs_as_init=False)
                          for _ in range(num_points)] for _ in range(num_repetitions)]

    times_ns = []
    peaks_bytes = []
    for i, crossflow in enumerate(crossflows):

        # Not timed: centerline parameters and predictor with all other arguments bound
        xyzs_flat = xyzs[i].reshape(num_field_points, 3)
        rs_centerline_params = model._centerline_params(
            drone_type=drone_type,
            crossflow=crossflow,
            centerline_params=centerline_params,
            scale_params=scale_params,
        )
        predictor = model._rust_predictor(
            drone_type=drone_type,
            scale_params=scale_params,
            centerline_params=rs_centerline_params,
            rs_velocity_params=rs_velocity_params,
        )
        input_bytes = model._rust_input_bytes(
            drone_type=drone_type,
            scale_params=scale_params,
            centerline_params=rs_centerline_params,
            rs_velocity_params=rs_velocity_params,
        )
        record = include_warmup_step or i > 0

        for r in range(num_repetitions):
            # Not timed: random points of the repetition
            points = np.ascontiguousarray(xyzs_flat[point_indices[r]], dtype=model._dtype)   # [M, 3]
            for ti in table_indices[r]:
                ti.use_idxs_as_init = (i > 0)

            gc.disable()    # no garbage collection pauses during the timed calls
            if batch_size == "all":
                call_input_bytes = input_bytes(points, table_indices=table_indices[r][0])
                qf.reset_memory_peak_py()
                memory_before = qf.memory_allocated_py()
                time_start = time.perf_counter_ns()
                uvws = predictor(points, table_indices=table_indices[r][0])
                time_end = time.perf_counter_ns()
                peak = qf.memory_peak_py() - memory_before
                del uvws
                time_ns = time_end - time_start
            else:
                point_list = [points[k:k + 1] for k in range(num_points)]  # contiguous [1, 3] views
                call_input_bytes = input_bytes(point_list[0], table_indices=table_indices[r][0])
                qf.reset_memory_peak_py()
                memory_before = qf.memory_allocated_py()
                time_ns = 0
                for point, ti in zip(point_list, table_indices[r]):
                    time_start = time.perf_counter_ns()
                    predictor(point, table_indices=ti)
                    time_end = time.perf_counter_ns()
                    time_ns += time_end - time_start
                peak = qf.memory_peak_py() - memory_before
            gc.enable()

            if record:
                times_ns.append(float(time_ns))
                peaks_bytes.append(float(peak + call_input_bytes))

    return times_ns, peaks_bytes


def draw_point_indices(
    model: QuadFlowBase,
    xyzs: np.ndarray,
    drone_type: str,
    drone_idx: int,
    region: str,
    cfgs: Dict[str, Any],
    near_far_field_threshold: float,
) -> np.ndarray:
    """
    Draw the random points of each repetition of one drone, uniformly from the candidate points of the region.
    The same seed is used for every model, so models with the same region predict the same points.
    Args:
        model (QuadFlowBase): Model, used to scale the coordinates (units of the length scale).
        xyzs (np.ndarray): XYZ coordinates [Nw, Nx, Ny, Nz, 3], the same grid for every crossflow.
        drone_type (str): Drone type.
        drone_idx (int): Index of the drone in cfgs['drones'], part of the seed.
        region (str): "all": the entire domain; "far": the far field below the drone, i.e. scaled z < 0 and
            distance to the drone > near_far_field_threshold (as the "far" region of Metrics).
        cfgs (Dict[str, Any]): configs['time_measurements'] with num_points, num_repetitions and seed.
        near_far_field_threshold (float): configs['evaluation']['near_far_field_threshold'].
    Returns:
        point_indices (np.ndarray): Indices of the random points in the flattened field [R, M].
    """
    if any(not np.array_equal(xyzs[0], xyzs[i]) for i in range(1, len(xyzs))):
        raise ValueError(f"The crossflows of {drone_type} have different grids.")
    num_field_points = int(np.prod(xyzs.shape[1:4]))
    if region == "all":
        candidates = np.arange(num_field_points)
    elif region == "far":
        xyzs_scaled = model.scale_xyzs(xyzs=xyzs[0], drone_type=drone_type).reshape(-1, 3)   # [Nx*Ny*Nz, 3]
        candidates = np.flatnonzero(
            (xyzs_scaled[:, 2] < 0) & (np.linalg.norm(xyzs_scaled, axis=-1) > near_far_field_threshold)
        )
    else:
        raise ValueError(f"Unknown sampling region {region!r}. Options: 'all', 'far'.")
    if cfgs['num_points'] > len(candidates):
        raise ValueError(f"num_points ({cfgs['num_points']}) exceeds the {len(candidates)} points of {drone_type} "
                         f"in region '{region}'.")

    rng = np.random.default_rng([cfgs['seed'], drone_idx])
    point_indices = np.stack([
        np.sort(rng.choice(candidates, size=cfgs['num_points'], replace=False))
        for _ in range(cfgs['num_repetitions'])
    ])                                                                   # [R, M]
    logging.info(f"{drone_type}: {num_field_points} points per velocity field, {len(candidates)} in region "
                 f"'{region}', {cfgs['num_repetitions']} repetitions of {cfgs['num_points']} random points")
    return point_indices


def cpu_name() -> str:
    """
    Returns:
        cpu_name (str): Model name of the CPU (Linux), or "unknown CPU".
    """
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown CPU"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    configs, consts = load_configs(
        configs_file=CONFIGS_FILE,
        consts_file=CONSTANTS_FILE,
    )
    cfgs = configs['time_measurements']
    if not (len(cfgs['models']) == len(cfgs['names']) == len(cfgs['sampling_regions'])):
        raise ValueError(f"models, names and sampling_regions must have the same length, got {len(cfgs['models'])}, "
                         f"{len(cfgs['names'])} and {len(cfgs['sampling_regions'])}.")

    # Coordinates of the velocity fields (velocities are not needed)
    num_points = cfgs['num_points']
    xyzs: Dict[str, np.ndarray] = {}
    for drone_type in cfgs['drones']:
        xyzs[drone_type] = load_dataset_drone(
            crossflows=cfgs['crossflows'],
            drone_type=drone_type,
            data_types=["xyz"],
        )["xyz"]                                                         # [Nw, Nx, Ny, Nz, 3]

    # Measurements, one after another
    rows: List[Tuple[List[str], Dict[Tuple, float]]] = []
    for model_name, name, region in zip(cfgs['models'], cfgs['names'], cfgs['sampling_regions']):
        model, rs_velocity_params, centerline_params = load_model(
            name=model_name,
            configs=configs,
            consts=consts,
            configs_file=CONFIGS_FILE,
            consts_file=CONSTANTS_FILE,
        )

        # Random points of each repetition, drawn once per drone and repetition and predicted for every crossflow
        # (warm start of the centerline search)
        point_indices = {
            drone_type: draw_point_indices(
                model=model,
                xyzs=xyzs[drone_type],
                drone_type=drone_type,
                drone_idx=d,
                region=region,
                cfgs=cfgs,
                near_far_field_threshold=configs['evaluation']['near_far_field_threshold'],
            )
            for d, drone_type in enumerate(cfgs['drones'])
        }
        num_parameters = model.num_parameters()
        model_size = model.model_size_bytes() / BYTES_PER_MB

        # One row per (prediction, number of cores), values[("time", "median")] etc.
        values_rows: Dict[Tuple[Any, int], Dict[Tuple, float]] = {}
        for num_threads in cfgs['num_threads']:
            model.set_num_threads(num_threads)
            for batch_size in cfgs['batch_sizes']:
                # A sequential call predicts a single point, which always runs on one thread (see
                # core/src/parallel.rs), so multiple cores would only repeat the measurement with one core
                if batch_size == 1 and num_threads > 1:
                    continue
                time_start = time.perf_counter()
                times_ns, peaks_bytes = [], []
                for drone_type in cfgs['drones']:
                    drone_times, drone_peaks = measure_drone(
                        model=model,
                        rs_velocity_params=rs_velocity_params,
                        centerline_params=centerline_params,
                        drone_type=drone_type,
                        xyzs=xyzs[drone_type],
                        crossflows=cfgs['crossflows'],
                        batch_size=batch_size,
                        include_warmup_step=cfgs['include_warmup_step'],
                        point_indices=point_indices[drone_type],
                    )
                    times_ns.extend(drone_times)
                    peaks_bytes.extend(drone_peaks)

                values = {
                    ("time", "median"): float(np.median(times_ns)) / NS_PER_S,
                    ("time", "max"): float(np.max(times_ns)) / NS_PER_S,
                    ("memory", "median"): float(np.median(peaks_bytes)) / BYTES_PER_MB,
                    ("memory", "max"): float(np.max(peaks_bytes)) / BYTES_PER_MB,
                    ("parameters",): num_parameters,
                    ("size",): model_size,
                }
                values_rows[(batch_size, num_threads)] = values
                logging.info(
                    f"{name:<10} {BATCH_NAMES[batch_size]:<10} {num_threads} thread(s): "
                    f"time per {num_points} points median {values[('time', 'median')]:.3e} s, "
                    f"max {values[('time', 'max')]:.3e} s ({len(times_ns)} values) | "
                    f"peak memory median {values[('memory', 'median')]:.4f} MB, "
                    f"max {values[('memory', 'max')]:.4f} MB ({len(peaks_bytes)} values) | "
                    f"{time.perf_counter() - time_start:.1f} s"
                )

        # Rows ordered by prediction, then by number of cores
        for batch_size in cfgs['batch_sizes']:
            for num_threads in cfgs['num_threads']:
                if (batch_size, num_threads) in values_rows:
                    rows.append(([name, BATCH_NAMES[batch_size], str(num_threads)], values_rows[(batch_size, num_threads)]))
        logging.info(f"{name:<10} parameters {num_parameters}, size {model_size:.4f} MB")
        del model, rs_velocity_params

    # Results
    logging.info("Results:")
    for labels, values in rows:
        logging.info(f"    {labels[0]:<10} {labels[1]:<10} {labels[2]:>2} core(s) " + "  ".join(
            f"{'/'.join(str(k) for k in key)}={value:.4g}" for key, value in values.items()
        ))

    logging.info(f"Measured on the {cpu_name()}. The table shows the median values, the log above also the maximum.")
    logging.info("Creating LaTeX table...")
    create_measurement_table(
        rows=rows,
        configs=configs,
    )


if __name__ == "__main__":
    main()
