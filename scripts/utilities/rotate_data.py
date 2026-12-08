import numpy as np

def rotate_data(
    data:np.ndarray,
    angle:float,
):
    """
    Rotate data around the y-axis by the given angle.
    The rotation is computed in the dtype of data (cos and sin are cast to it first), as NumPy 1 did for a float32
    array and a float64 angle. NumPy 2 would compute in float64 and round the result, which changes the last bit of the
    rotated float32 coordinates and velocities, and with it the gridded data in data/velocity_fields.
    Args:
        data (np.ndarray): Input data, shape (Ncells, 3) or (Nt, Ncells, 3).
        angle (float): Rotation angle in radians.
    Returns:
        data_rot (np.ndarray): Rotated data, shape (Ncells, 3) or (Nt, Ncells, 3).
    """
    cos = np.asarray(np.cos(angle), dtype=data.dtype)
    sin = np.asarray(np.sin(angle), dtype=data.dtype)
    data_rot = np.zeros_like(data)
    data_rot[..., 0] = data[..., 0] * cos + data[..., 2] * sin
    data_rot[..., 1] = data[..., 1]
    data_rot[..., 2] = -data[..., 0] * sin + data[..., 2] * cos
    return data_rot
