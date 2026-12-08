import math
import logging
import numpy as np
from typing import Tuple
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator




def grid_axis(
    min_max:tuple,
    resolution:float,
) -> np.ndarray:
    """
    Coordinates of one grid axis: min, min + resolution, ... (max is included only if the float32 rounding puts it
    on the grid). This reproduces np.mgrid[np.float32(min):np.float32(max):np.float32(resolution)] of NumPy 1, with
    which the data in data/velocity_fields was gridded; np.mgrid of NumPy 2 computes the number of points in float32
    and gives one point less for most axes.
    Args:
        min_max (tuple): Min and max value of the axis.
        resolution (float): Grid resolution.
    Returns:
        axis (np.ndarray): Coordinates of the axis, shape (N,), float32.
    """
    start, stop, step = np.float32(min_max[0]), np.float32(min_max[1]), np.float32(resolution)
    num_points = math.ceil(float(stop - start) / float(step))
    return (np.arange(num_points, dtype=np.float64) * float(step) + float(start)).astype(np.float32)


def create_grid(
    resolution:float,
    x_min_max:tuple,
    y_min_max:tuple,
    z_min_max:tuple,
)-> Tuple[np.ndarray, tuple]:
    """
    Create a structured grid based on the specified resolution and axis limits.
    Args:
        resolution (float): Grid resolution.
        x_min_max (tuple): Min and max values for x-axis.
        y_min_max (tuple): Min and max values for y-axis.
        z_min_max (tuple): Min and max values for z-axis.
    Returns:
        xyz_grid (np.ndarray): Structured grid positions, shape (Ngrid, 3).
        (tuple): Shape of the grid (Nx, Ny, Nz).
    """
    grid_x, grid_y, grid_z = np.meshgrid(
        grid_axis(x_min_max, resolution),
        grid_axis(y_min_max, resolution),
        grid_axis(z_min_max, resolution),
        indexing='ij',
    ) # each of shape (Nx, Ny, Nz)

    xyz_grid = np.hstack((
        grid_x.ravel().reshape(-1, 1),
        grid_y.ravel().reshape(-1, 1),
        grid_z.ravel().reshape(-1, 1),
    )).astype(np.float32, copy=False) # (Ngrid, 3)

    return xyz_grid, grid_x.shape

def querry_tree(
    xyz:np.ndarray,
    uvw:np.ndarray,
    xyz_grid:np.ndarray,
    dist_threshold:float,
    method:str="inv_dist_weighing",
    k:int=8,
    power:float=2.0,
)-> np.ndarray:
    """
    Resample irregular (xyz, uvw) samples onto the grid points xyz_grid.
    Grid points further than dist_threshold from any source sample are NaN.
    The dist_threshold mask is essential because it also catches interior
    voids (e.g. cells inside the drone body) that the convex hull does not.
    Args:
        xyz (np.ndarray): Position data, shape (Ncells, 3).
        uvw (np.ndarray): Velocity data, shape (Ncells, 3).
        xyz_grid (np.ndarray): Structured grid positions, shape (Ngrid, 3).
        dist_threshold (float): Maximum distance to consider valid.
        method (str): "nearest_ngb" copies the value of the nearest source
            sample; "linear_inter" performs barycentric linear interpolation
            on the Delaunay triangulation; "inv_dist_weighing" (default)
            blends the k nearest samples weighted by 1/d**power.
        k (int): Number of neighbours used by "inv_dist_weighing".
        power (float): Distance exponent used by "inv_dist_weighing".
    Returns:
        uvw_grid (np.ndarray): Gridded velocity data, shape (Ngrid, 3).
    """
    xyz = xyz.copy().astype(np.float32) # (Ncells, 3)
    uvw = uvw.copy().astype(np.float32) # (Ncells, 3)

    tree = cKDTree(xyz)

    if method == "nearest_ngb":
        dist, idx = tree.query(xyz_grid)            # (Ngrid,), (Ngrid,)
        uvw_grid = uvw[idx]                         # (Ngrid, 3)
        nearest_dist = dist
    elif method == "linear_inter":
        nearest_dist, _ = tree.query(xyz_grid)      # for the threshold mask
        interpolator = LinearNDInterpolator(xyz, uvw, fill_value=np.nan)
        uvw_grid = interpolator(xyz_grid).astype(np.float32) # (Ngrid, 3)
    elif method == "inv_dist_weighing":
        dist, idx = tree.query(xyz_grid, k=k)       # (Ngrid, k), (Ngrid, k)
        w = 1.0 / np.maximum(dist, 1e-12) ** power  # (Ngrid, k)
        w /= w.sum(axis=1, keepdims=True)
        uvw_grid = np.einsum("nk,nkc->nc", w, uvw[idx]).astype(np.float32)
        nearest_dist = dist[:, 0]
    else:
        raise ValueError(
            f"Unknown method: {method!r}. Use 'nearest_ngb', 'linear_inter', "
            "or 'inv_dist_weighing'."
        )

    uvw_grid[nearest_dist > dist_threshold] = np.nan
    return uvw_grid

def grid_uvws(
    xyzs:np.ndarray,
    uvws:np.ndarray,
    resolution:float,
    x_min_max:tuple,
    y_min_max:tuple,
    z_min_max:tuple,
    dist_threshold:float,
    method:str="inv_dist_weighing",
    print_stats:bool=True,
)->Tuple[np.ndarray, np.ndarray]:
    """
    Grid the velocity data onto a structured grid for visualization.
    Args:
        xyzs (np.ndarray): Position data, shape (Nt, Ncells, 3) or (Nt, Nx, Ny, Nz, 3).
        uvws (np.ndarray): Velocity data, shape (Nt, Ncells, 3) or (Nt, Nx, Ny, Nz, 3).
        resolution (int): Number of grid points along each axis.
        x_min_max (tuple): Min and max values for x-axis.
        y_min_max (tuple): Min and max values for y-axis.
        z_min_max (tuple): Min and max values for z-axis.
        dist_threshold (float): Maximum distance to consider valid.
        method (str): "nearest_ngb", "linear_inter", or "inv_dist_weighing"
            (default). See querry_tree.
        print_stats (bool): Whether to print grid statistics.
    Returns:
        xyz_grid (np.ndarray): Structured grid positions, shape (Nx, Ny, Nz, 3).
        uvws_grid (np.ndarray): Gridded velocity data, shape (Nt, Nx, Ny, Nz, 3).
    """
    Nt = xyzs.shape[0]

    # Create a structured grid
    xyz_grid, (Nx, Ny, Nz) = create_grid(
        resolution=resolution,
        x_min_max=x_min_max,
        y_min_max=y_min_max,
        z_min_max=z_min_max,
    ) # (Ngrid, 3), (3)

    uvws_grid = []
    for t in range(Nt):
        xyz = xyzs[t].copy().astype(np.float32).reshape(-1, 3) # (Ncells, 3)
        uvw = uvws[t].copy().astype(np.float32).reshape(-1, 3) # (Ncells, 3) 

        # Filter out nan values
        not_nan_mask = ~np.isnan(xyz).any(axis=1)
        xyz = xyz[not_nan_mask]
        uvw = uvw[not_nan_mask]

        # resample onto the grid (nearest neighbour or linear interpolation)
        uvw_grid = querry_tree(
            xyz=xyz,
            uvw=uvw,
            xyz_grid=xyz_grid,
            dist_threshold=dist_threshold,
            method=method,
        ) # (Ngrid, 3)
        uvws_grid.append(uvw_grid)

    # reshape grid
    xyz_grid = xyz_grid.reshape((Nx, Ny, Nz, 3)).astype(np.float32)  # (Nx, Ny, Nz, 3)
    uvws_grid = np.array(uvws_grid).reshape((Nt, Nx, Ny, Nz, 3)).astype(np.float32)  # (Nt, Nx, Ny, Nz, 3)

    if print_stats:
        logging.info(f"xyz_grid: shape {xyz_grid.shape}, x [{x_min_max[0]:.3f}, {x_min_max[1]:.3f}], "\
                     f"y [{y_min_max[0]:.3f}, {y_min_max[1]:.3f}], z [{z_min_max[0]:.3f}, {z_min_max[1]:.3f}]")
        logging.info(f"uvw_grid: shape {uvws_grid.shape}, nanmin {np.nanmin(uvws_grid):.6f}, nanmax {np.nanmax(uvws_grid):.6f}")

    return xyz_grid, uvws_grid