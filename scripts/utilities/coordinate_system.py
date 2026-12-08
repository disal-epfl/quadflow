import torch
import numpy as np

def wrap_pi(
    a:np.ndarray,
) -> np.ndarray:
    """
    Wrap angles to (-pi, pi], mapping -pi to +pi.
    Args:
        a (np.ndarray): input angles in radians.
    Returns:
        np.ndarray: angles wrapped to (-pi, pi], with -pi mapped to +pi
    """
    a = (a + np.pi) % (2 * np.pi) - np.pi
    return np.where(np.isclose(a, -np.pi), np.pi, a)

def cylindrical_full2half(
    srt: np.ndarray, 
) -> np.ndarray:
    """
    Remap cylindrical coordinates from:
        0 <= r < +infinity, -infinity < theta < +infinity
    to:
        -infinity < r < +infinity, -pi/2 < theta <= pi/2
    The last dimension represent the vertical distance (s), 
    the radial distance (r), ant the azimuthal angle (theta).
    Args:
        srt (np.ndarray): [N, 3] cylindrical coordinates
    Returns:
        srt (np.ndarray): [N, 3] remapped cylindrical coordinates
    """
    srt = np.array(srt)
    if srt.ndim != 2 or srt.shape[1] != 3:
        raise ValueError(f"srt must have shape (N, 3); got {srt.shape}")

    # Remap theta to (-pi, pi]
    srt[:, 2] = wrap_pi(
        a=srt[:, 2],
    ) # [N,]

    # Case 1: +pi/2 < theta <= pi
    theta_pos = srt[:, 2] > np.pi/2  # [N,]
    srt[theta_pos, 1] = -srt[theta_pos, 1]  # r -> -r
    srt[theta_pos, 2] = srt[theta_pos, 2] - np.pi  # theta -> theta - pi

    # Case 2: -pi <= theta < -pi/2
    theta_neg = srt[:, 2] <= -np.pi/2  # [N,]
    srt[theta_neg, 1] = -srt[theta_neg, 1]  # r -> -r
    srt[theta_neg, 2] = srt[theta_neg, 2] + np.pi  # theta -> theta + pi

    return srt

def cylindrical_full2half_as_grid(
    srt: np.ndarray,
    opq: np.ndarray,
    round_decimals: int = 5,
    mapping_atol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remap cylindrical coordinates from:
        0 <= r < +infinity, -infinity < theta < +infinity
    to:
        -infinity < r < +infinity, -pi/2 < theta <= pi/2
    The last dimension represent the vertical distance (s),
    the radial distance (r), ant the azimuthal angle (theta).
    Args:
        srt (np.ndarray): [Ns, Nr_in, Nt_in, 3] cylindrical coordinates
        opq (np.ndarray): [Ns, Nr_in, Nt_in, 3] velocity field in cylindrical coordinates
        round_decimals (int): number of decimals to round srt values to when finding unique points. 
                                This is to avoid floating point issues when determining the output grid structure.
        mapping_atol (float): absolute tolerance for checking consistency of opq values mapped to the same output grid cell. 
                                If None, this check is skipped.
    Returns:
        srt (np.ndarray): [Ns, Nr_out, Nt_out, 3] remapped cylindrical coordinates
        opq (np.ndarray): [Ns, Nr_out, Nt_out, 3] remapped velocity field in cylindrical coordinates
    """
    srt = np.array(srt)
    opq = np.array(opq)
    assert srt.ndim == 4 and srt.shape[3] == 3, f"srt must have shape (Ns, Nr_in, Nt_in, 3); got {srt.shape}" 
    assert opq.shape == srt.shape, f"opq must have shape (Ns, Nr_in, Nt_in, 3); got {opq.shape}"

    # Convert from full to half cylindrical coordinates
    srt = cylindrical_full2half(
        srt=srt.reshape(-1, 3),
    )  # [Ns*Nr_in*Nt_in, 3]
    opq = opq.reshape(-1, 3)  # [Ns*Nr_in*Nt_in, 3]

    # Find unique (s, r, theta) points. Round to avoid floating point issues.
    srt = np.round(srt, decimals=round_decimals)  # [N, 3]
    val_s, idx_s = np.unique(srt[:, 0], return_inverse=True) # [Ns,], [N,]
    val_r, idx_r = np.unique(srt[:, 1], return_inverse=True) # [Nr_out,], [N,]
    val_t, idx_t = np.unique(srt[:, 2], return_inverse=True) # [Nt_out,], [N,]

    # Reorder grid
    # srt_grid = np.empty((val_s.size, val_r.size, val_t.size, 3), dtype=srt.dtype) # [Ns, Nr_out, Nt_out, 3]
    # opq_grid = np.empty((val_s.size, val_r.size, val_t.size, 3), dtype=opq.dtype) # [Ns, Nr_out, Nt_out, 3]
    srt_grid = np.full((val_s.size, val_r.size, val_t.size, 3), np.nan, dtype=srt.dtype) # [Ns, Nr_out, Nt_out, 3]
    opq_grid = np.full((val_s.size, val_r.size, val_t.size, 3), np.nan, dtype=opq.dtype) # [Ns, Nr_out, Nt_out, 3]
    filled = np.zeros((val_s.size, val_r.size, val_t.size), dtype=bool)

    srt_grid[idx_s, idx_r, idx_t, :] = srt
    opq_grid[idx_s, idx_r, idx_t, :] = opq
    filled[idx_s, idx_r, idx_t] = True

    # Verify that all cells of the output grid have been filled
    assert filled.all(), f"Some output srt grid cells were not filled. Make sure that oppsoite thetas are included in the input srt" \
        f" filled: {filled}, srt_grid s: {srt_grid[..., 0]}, r: {srt_grid[..., 1]}, theta: {srt_grid[..., 2]}"    

    # Verify that all uvw values that were mapped to the same output grid cell are identical
    if mapping_atol is not None:
        lin = idx_s * (val_r.size * val_t.size) + idx_r * val_t.size + idx_t
        lin_unique, lin_counts = np.unique(lin, return_counts=True)

        for lu in lin_unique[lin_counts > 1]:
            opq_vals = opq[(lin == lu), :]  # [N_same, 3]
            assert np.allclose(np.abs(opq_vals), np.abs(opq_vals[0, None, :]), atol=mapping_atol, equal_nan=True), \
                    f"Inconsistent opq values mapped to the same output grid cell: {opq_vals}"

    return srt_grid, opq_grid

def uvw_cartesian2curvilinear(
    uvw: torch.tensor,
    alpha: torch.tensor,
    theta: torch.tensor,
) -> torch.tensor:
    """
    Convert Cartesian coordinates to curvilinear coordinates.
    For cylindrical coordinates at jet exit (alpha=pi/2):
        u_s = u_z
        u_r = u_x * cos(theta) + u_y * sin(theta)
        u_t = - u_x * sin(theta) + u_y * cos(theta)
    For cylindrical coordinates far downstream (alpha=0):
        u_s = u_x
        u_r = - u_z * cos(theta) + u_y * sin(theta)
        u_t = u_y * cos(theta) + u_z * sin(theta)
    Args:
        uvw (torch.tensor): [..., 3] velocity field in Cartesian coordinates
        alpha (torch.tensor): [...] angle between x-axis and s-axis in radians
        theta (torch.tensor): [...] angle between x-z plane and r-axis in radians
    Returns:
        (torch.tensor): [..., 3] velocity field in curvilinear coordinates
    """
    u_x = uvw[..., 0]
    u_y = uvw[..., 1]
    u_z = uvw[..., 2]

    u_s  = u_x * torch.cos(alpha) + u_z * torch.sin(alpha)
    u_rt = u_x * torch.sin(alpha) - u_z * torch.cos(alpha)

    u_r = u_y * torch.sin(theta) + u_rt * torch.cos(theta)
    u_t = u_y * torch.cos(theta) - u_rt * torch.sin(theta)

    return torch.stack([u_s, u_r, u_t], dim=-1)

def uvw_curvilinear2cartesian(
    uvw: torch.Tensor,
    alpha: torch.Tensor,
    theta: torch.Tensor,
) -> torch.Tensor:
    """
    Convert curvilinear coordinates to Cartesian coordinates (inverse of uvw_cartesian2curvilinear).
    Args:
        uvw (torch.Tensor): [..., 3] velocity field in curvilinear coordinates (u_s, u_r, u_t)
        alpha (torch.Tensor): [...] angle between x-axis and s-axis in radians
        theta (torch.Tensor): [...] angle between x-z plane and r-axis in radians
    Returns:
        (torch.Tensor): [..., 3] velocity field in Cartesian coordinates (u_x, u_y, u_z)
    """
    u_s = uvw[..., 0]
    u_r = uvw[..., 1]
    u_t = uvw[..., 2]

    u_y  = u_r * torch.sin(theta) + u_t * torch.cos(theta)
    u_rt = u_r * torch.cos(theta) - u_t * torch.sin(theta)

    u_x = u_s * torch.cos(alpha) + u_rt * torch.sin(alpha)
    u_z = u_s * torch.sin(alpha) - u_rt * torch.cos(alpha)

    return torch.stack([u_x, u_y, u_z], dim=-1)

def xyz_cylindrical2cartesian(
    srt: torch.Tensor,
) -> torch.Tensor:
    """
    Convert cylindrical coordinates to Cartesian coordinates.
    Args:
        srt: (N, 3) tensor with columns (s, r, theta)
    Returns:
        (N, 3) Cartesian coordinates (x, y, z)
    """
    s = srt[:, 0]
    r = srt[:, 1]
    theta = srt[:, 2]

    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    z = s
    return torch.stack([x, y, z], dim=1)
    


