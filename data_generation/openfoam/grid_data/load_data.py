import json
import os
import numpy as np
import pyvista as pv


def load_vtk_data(
    case_path:str,
    print_stats:bool=True,
    last_time_step:bool=False,
)-> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load velocity and position data from VTK files in the specified directory.
    Args:
        case_path (str): Path to the directory containing VTK directory.
        print_stats (bool): Whether to print data shape statistics.
        last_time_step (bool): Whether to load only the last time step (Nt = 1).
    Returns:
        times (np.ndarray): Array of simulation times, shape (Nt,).
        xyzs (np.ndarray): Position data, shape (Nt, Ncells, 3).
        uvws (np.ndarray): Velocity data, shape (Nt, Ncells, 3).
    """
    # Get all file names and simulation times
    case_name = case_path.split("/")[-1]

    with open(os.path.join(case_path, "VTK", f"{case_name}.vtm.series")) as f:
        series = json.load(f)

    times = []
    names = []
    for entry in series["files"]:
        times.append(entry["time"])
        names.append(entry["name"][:-4]) # remove ".vtm" suffix

    # Sort files according to times
    time_name_pairs = sorted(zip(times, names))
    times, names = zip(*time_name_pairs)
    if last_time_step:
        times, names = times[-1:], names[-1:]

    # Load data from VTK files
    uvws_list = []
    xyzs_list = []
    times_list = []
    for name, time in zip(names, times):
        file_path = os.path.join(case_path, "VTK", name, "internal.vtu")
        mesh = pv.read(file_path)

        if "U" in mesh.point_data:
            uvws_list.append(mesh.point_data["U"])
            xyzs_list.append(mesh.points)
            times_list.append(time)
        elif "UMean" in mesh.point_data:
            uvws_list.append(mesh.point_data["UMean"])
            xyzs_list.append(mesh.points)
            times_list.append(time)
        else:
            print(f"Warning {time}s: 'U' field of not found in {file_path}. Skipping this file.")

    times = np.array(times_list)          # (Nt,)
    uvws = np.stack(uvws_list, axis=0) # (Nt, Ncells, 3)
    xyzs = np.stack(xyzs_list, axis=0) # (Nt, Ncells, 3)

    if print_stats:
        print(f"times: shape {times.shape}, min {np.min(times)}, max {np.max(times)}")
        print(f"uvws: shape {uvws.shape}, min {np.min(uvws)}, max {np.max(uvws)}")
        print(f"xyzs: shape {xyzs.shape}, min {np.min(xyzs)}, max {np.max(xyzs)}")
        
    return times, xyzs, uvws


def case_dir2wind_vel(
    case_dir: str,
) -> float:
    """
    Extract wind velocity from case directory name.
    Args:
        case_dir (str): Path to case directory.
    Returns:
        float: Wind velocity in m/s.
    """
    case_dir_splits = case_dir.split('_')
    if case_dir_splits[0] == "Hovering":
        return 0.0
    
    if case_dir_splits[0] == "Crosswind":
        return int(case_dir_splits[-1]) / 100.0
    
    raise ValueError(f"Cannot extract wind velocity from case directory name: {case_dir}")

def wind_vel2case_dir(
    wind_vel: float,
) -> str:
    """
    Convert wind velocity to case directory name.
    Args:
        wind_vel (float): Wind velocity in m/s.
    Returns:
        str: Case directory name.
    """
    if wind_vel == 0.0:
        return "Hovering_000"
    
    return f"Crosswind_{int(wind_vel*100):03d}"
