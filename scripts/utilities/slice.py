
import numpy as np


def slice_3D_to_2D(
    xyz: np.ndarray,
    data: np.ndarray,
    slice_normal: str,
    slice_value: float,
):
    """
    Slice 3D data to 2D plane along specified normal at given value.
    Args:
        xyz (np.ndarray): 3D coordinates array of shape (Nx, Ny, Nz, 3).
        data (np.ndarray): 3D data array of shape (Nx, Ny, Nz) or (Nx, Ny, Nz, 3).
        slice_normal (str): Normal direction for slicing ('x', 'y', or 'z').
        slice_value (float): Value along the normal direction to take the slice.
    Returns:
        xyz_slice (np.ndarray): Sliced 2D coordinates array of shape (N1, N2, 2).
        data_slice (np.ndarray): Sliced 2D data array of shape (N1, N2) or (N1, N2, 3).
    """
    assert len(data.shape) in [3, 4], "Data must be 3D or 4D array."

    if slice_normal == 'x' or slice_normal == 's':
        slice_idx = np.argmin(np.abs(xyz[:, 0, 0, 0] - slice_value))
        xyz_slice = xyz[slice_idx, :, :, :] # (Ny, Nz, 3)
        if len(data.shape) == 3:
            data_slice = data[slice_idx, :, :] # (Ny, Nz)
        else:
            data_slice = data[slice_idx, :, :, :] # (Ny, Nz) or (Ny, Nz, 3)
        return xyz_slice, data_slice

    if slice_normal == 'y' or slice_normal == 't':
        slice_idx = np.argmin(np.abs(xyz[0, :, 0, 1] - slice_value))
        xyz_slice = xyz[:, slice_idx, :, :] # (Nx, Nz, 3)
        if len(data.shape) == 3:
            data_slice = data[:, slice_idx, :] # (Nx, Nz)
        else:
            data_slice = data[:, slice_idx, :, :] # (Nx, Nz) or (Nx, Nz, 3)
        return xyz_slice, data_slice
        
    if slice_normal == 'z' or slice_normal == 'r':
        slice_idx = np.argmin(np.abs(xyz[0, 0, :, 2] - slice_value))
        xyz_slice = xyz[:, :, slice_idx, :] # (Nx, Ny, 3)
        if len(data.shape) == 3:
            data_slice = data[:, :, slice_idx] # (Nx, Ny)
        else:
            data_slice = data[:, :, slice_idx, :] # (Nx, Ny) or (Nx, Ny, 3)
        return xyz_slice, data_slice

    raise ValueError(f"Invalid slice_normal: {slice_normal}")