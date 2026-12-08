import os
import numpy as np
from scipy.io import loadmat

OFFSETS_XZ = {
    'Crosswind_050': (-161-3, 266.4),
    'Crosswind_100': (-157.0, 266.7),
    'Crosswind_150_-20thrust': (-147.2, 266.8),
    'Crosswind_150': (-147.2, 266.8),
    'Crosswind_150_+10thrust': (-147.2, 266.8),
    'Crosswind_150_noTilt': (-147.2, 266.8),
    'Crosswind_200': (-138.5, 267.3),
    'Crosswind_250': (-134.3, 273.5),
}


def load_instant_data(
    case_path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load data from MATLAB or numpy files.
    Args:
        case_path (str): Path to the case directory.
    Returns:
        xyz (np.ndarray): 4D array of shape (Nx, Ny, Nz, 3) containing spatial coordinates.
        uvws (np.ndarray): 4D array of shape (Nt, Nx, Ny, Nz, 3) containing velocity components.
    """
    
    file_path = os.path.join(case_path, 'TransVelo.mat')
    data_matlab = loadmat(file_path)

    X = data_matlab['X'] # (Nx, Nz)
    Z = data_matlab['Z'] # (Nx, Nz)
    U = - np.stack(data_matlab['Uins'][0, :], axis=0)[:, ::-1, :] # (Nt, Nx, Nz)
    W = np.stack(data_matlab['Vins'][0, :], axis=0)[:, ::-1, :] # (Nt, Nx, Nz)

    # Remofe offsets and convert to meters
    offset_x, offset_z = OFFSETS_XZ[case_path.split('/')[-1]]
    X = - (X - offset_x) / 1000.0
    Z = (Z - offset_z) / 1000.0

    # # Filter velocities # TODO: Check if necessary
    mask = (U != 0.0) & (W != 0.0) & (np.abs(U) < 50.0) & (np.abs(W) < 50.0)
    U[~mask] = np.nan
    W[~mask] = np.nan

    # convert to xyz: (Nx, Ny=1, Nz, 3), uvws: (Nt, Nx, Ny=1, Nz, 3)
    Nx = X.shape[0]
    Nz = X.shape[1]
    Nt = U.shape[0]
    xyz = np.zeros((Nx, 1, Nz, 3), dtype=np.float32) # (Nx, 1, Nz, 3)
    xyz[:, 0, :, 0] = X
    xyz[:, 0, :, 2] = Z
    uvws = np.full((Nt, Nx, 1, Nz, 3), np.nan, dtype=np.float32) # (Nt, Nx, 1, Nz, 3)
    uvws[:, :, 0, :, 0] = U
    uvws[:, :, 0, :, 2] = W

    return xyz, uvws

def case_dir2wind_vel(
    case_dir: str,
) -> float:
    """
    Extract wind velocity from case directory name, e.g. "Crosswind_150" -> 1.5 m/s.
    Args:
        case_dir (str): case directory name.
    Returns:
        float: Wind velocity in m/s.
    """
    return int(case_dir.split('_')[1]) / 100.0
    
