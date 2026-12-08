import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.cm as cm
from typing import List, Tuple, Dict, Any

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from scripts.utilities.coordinate_system import cylindrical_full2half_as_grid
from scripts.utilities.slice import slice_3D_to_2D
from quadflow_python_interface import QuadFlow

VMINS = {
    "U": -5.0,
    "V": -5.0,
    "W": -5.0,
    "mag": 0.0,
    "tke": 0.0,
    "U_grad": -25.0,
    "V_grad": -25.0,
    "W_grad": -25.0,
    "div": -25.0,
    "S": 0.0,
    "R": 0.0,
    "theta": -180.0,
    "alpha": 0,
    "O": -5.0,
    "P": -5.0,
    "Q": -5.0,
}
VMAXS = {
    "U": 5.0,
    "V": 5.0,
    "W": 5.0,
    "mag": 5.0,
    "tke": 3.0,
    "U_grad": 25.0,
    "V_grad": 25.0,
    "W_grad": 25.0,
    "div": 25.0,
    "S": 1.25,
    "R": 0.75,
    "theta": 180.0,
    "alpha": 90.0,
    "O": 5.0,
    "P": 5.0,
    "Q": 5.0,
}
CMAPS = {
    "U": "coolwarm",
    "V": "coolwarm",
    "W": "coolwarm",
    "mag": "plasma",
    "tke": "plasma",
    "U_grad": "bwr",
    "V_grad": "bwr",
    "W_grad": "bwr",
    "div": "bwr",
    "S": "viridis",
    "R": "viridis",
    "theta": "twilight",
    "alpha": "plasma",
    "O": "coolwarm",
    "P": "coolwarm",
    "Q": "coolwarm",
}
CMAP_LABELS = {
    "U": "[m/s]",
    "V": "[m/s]",
    "W": "[m/s]",
    "mag": "Euclidean norm [m/s]",
    "tke": r"$[m^{2}/s^{2}]$",
    "U_grad": r"$[1/s]$",
    "V_grad": r"$[1/s]$",
    "W_grad": r"$[1/s]$",
    "div": r"$[1/s]$",
    "S": "[m]",
    "R": "[m]",
    "theta": "[degrees]",
    "alpha": "[degrees]",
    "O": "[m/s]",
    "P": "[m/s]",
    "Q": "[m/s]",
}


def get_figsize(
    fig_cfg: Dict[str, Any],
    default: Tuple[float, float],
) -> Tuple[float, float]:
    """
    Figure size of a figure configuration.
    Args:
        fig_cfg (Dict[str, Any]): Figure configuration with the optional entry 'figsize': [width, height] in inches,
            or None (null or 'None' in YAML) for the default.
        default (Tuple[float, float]): Default (width, height) in inches.
    Returns:
        figsize (Tuple[float, float]): (width, height) in inches.
    """
    figsize = fig_cfg.get('figsize')
    if figsize in (None, 'None'):
        return default
    if not (isinstance(figsize, (list, tuple)) and len(figsize) == 2 and all(float(v) > 0 for v in figsize)):
        raise ValueError(f"figsize must be [width, height] in inches (both > 0) or None, got {figsize}.")
    return float(figsize[0]), float(figsize[1])


def plot_field_slices(
    fig: plt.Figure,
    axes: np.ndarray[plt.Axes],
    plot_quantities: List[str],
    xyz: np.ndarray,
    uvw: np.ndarray = None,
    uvw_grad: np.ndarray = None,
    uvw_mag: np.ndarray = None,
    uvw_tke: np.ndarray = None,
    uvw_div: np.ndarray = None,
    srta: np.ndarray = None,
    slice_normal: str = 'y',
    slice_value: float = 0.0,
    title: str = None,
    plot_cmap: bool = False,
    plot_x_label: bool = True,
    plot_y_label: bool = True,
    y_label = None,
    vmins: float = None,
    vmaxs: float = None,
    cmaps: str = None,
    arrows: bool = False,
    arrow_step: int = None,
    scaled_xyz: bool = False,
):
    """
    Plot field slices.
    The input is either given in Cartesian (xyz, uvw) or curvilinear (rts, opq) coordinates.
    Args:
        fig (plt.Figure): Matplotlib figure object.
        axes (np.ndarray[plt.Axes]): Array of Matplotlib axes to plot on.
        plot_quantities (List[str]): List of quantities to plot. Options: 'U', 'V', 'W', 'mag', 'tke', 'S', 'R', 'theta', 'alpha'.
        xyz (np.ndarray): 4D array of shape (Nx, Ny, Nz, 3) containing Cartesian coordinates.
        uvw (np.ndarray): 4D array of shape (Nx, Ny, Nz, 3) containing mean velocity components.
        uvw_grad (np.ndarray, optional): 4D array of shape (Nx, Ny, Nz, 3) containing velocity gradient components.
        uvw_mag (np.ndarray, optional): 3D array (Nx, Ny, Nz) for velocity magnitude used for 'mag'.
        uvw_tke (np.ndarray, optional): 3D array (Nx, Ny, Nz) for turbulent kinetic energy used for TKE.
        uvw_div (np.ndarray, optional): 3D array (Nx, Ny, Nz) for velocity divergence used for 'div'.
        srta (np.ndarray, optional): [Nx, Ny, Nz, 4] array containing arc-length (Ss), radial (Rs) distances, 
                                        cylindrical (thetas), and jet inclination (alphas) angles.
        slice_normal (str): Normal direction for the slice ('x', 'y', or 'z').
        slice_index (int): Index along the normal direction to take the slice. If None, takes the middle index.
        title (str): Title for the plots.
        plot_cmap (bool): Whether to plot color map.
        plot_x_label (bool): Whether to plot x-axis label.
        plot_y_label (bool): Whether to plot y-axis label.
        y_label (str, optional): Custom y-axis label. If None, uses default labels based on slice_normal.
        vmins (float, optional): List of minimum values for color scale for each quantity.
        vmaxs (float, optional): List of maximum values for color scale for each quantity.
        cmaps (str, optional): List of colormaps for each quantity.
        arrows (bool): Whether to overlay uniformly-sized white arrows showing the in-plane
                        flow direction (requires uvw). Arrow length is constant; only direction varies.
        arrow_step (int, optional): Subsampling stride for the arrow overlay. If None, a step is
                        auto-chosen to render ~20 arrows per axis.
        scaled_xyz (bool): Whether xyz is scaled by the length scale D (Cartesian axes labeled X/D, Y/D, Z/D)
                        instead of given in meters (X [m], Y [m], Z [m]).
    """
    # Copy arrays to avoid modifying inputs
    xyz = np.array(xyz)
    if uvw is not None:
        uvw = np.array(uvw)
    if uvw_grad is not None:
        uvw_grad = np.array(uvw_grad)
    if uvw_mag is not None:
        uvw_mag = np.array(uvw_mag)
    if uvw_tke is not None:
        uvw_tke = np.array(uvw_tke)
    if uvw_div is not None:
        uvw_div = np.array(uvw_div)
    if srta is not None:
        srta = np.array(srta)

    # Slice data
    if uvw is not None:
        xyz_slice, uvw_slice = slice_3D_to_2D(xyz, uvw, slice_normal, slice_value)
    if uvw_mag is not None:
        xyz_slice, uvw_mag_slice = slice_3D_to_2D(xyz, uvw_mag, slice_normal, slice_value)
    if uvw_tke is not None:
        xyz_slice, uvw_tke_slice = slice_3D_to_2D(xyz, uvw_tke, slice_normal, slice_value)
    if uvw_grad is not None:
        xyz_slice, uvw_grad_slice = slice_3D_to_2D(xyz, uvw_grad, slice_normal, slice_value)
    if uvw_div is not None:
        xyz_slice, uvw_div_slice = slice_3D_to_2D(xyz, uvw_div, slice_normal, slice_value)
    if srta is not None:
        xyz_slice, srta_slice = slice_3D_to_2D(xyz, srta, slice_normal, slice_value)
  
    # Determine extent and labels based on slice normal
    extent = None
    x_label = ''
    y_label_init = ''
    cart_label = (lambda c: f'{c}/D') if scaled_xyz else (lambda c: f'{c} [m]')
    if slice_normal == 'x' or slice_normal == 's':
        extent = (
            xyz_slice[:, :, 1].min(),
            xyz_slice[:, :, 1].max(),
            xyz_slice[:, :, 2].min(),
            xyz_slice[:, :, 2].max(),
        )
        if slice_normal == 's':
            x_label = 'Theta [deg]'
            y_label_init = 'R [m]'
        else:
            x_label = cart_label('Y')
            y_label_init = cart_label('Z')

    elif slice_normal == 'y' or slice_normal == 't':
        extent = (
            xyz_slice[:, :, 0].min(),
            xyz_slice[:, :, 0].max(),
            xyz_slice[:, :, 2].min(),
            xyz_slice[:, :, 2].max(),
        )
        if slice_normal == 't':
            x_label = 'R [m]'
            y_label_init = 'S [m]'
        else:
            x_label = cart_label('X')
            y_label_init = cart_label('Z')

    elif slice_normal == 'z' or slice_normal == 'r':
        extent = (
            xyz_slice[:, :, 0].min(),
            xyz_slice[:, :, 0].max(),
            xyz_slice[:, :, 1].min(),
            xyz_slice[:, :, 1].max(),
        )
        if slice_normal == 'r':
            x_label = 'Theta [deg]'
            y_label_init = 'S [m]'
        else:
            x_label = cart_label('X')
            y_label_init = cart_label('Y')
    else:
        raise ValueError(f"Invalid slice_normal: {slice_normal}. Must be 'x', 'y', 'z', 's', 't', or 'r'.")

    # In-plane (horizontal, vertical) component indices for the arrow overlay, matching `extent`
    if arrows and uvw is not None:
        ch, cv = {
            'x': (1, 2), 's': (1, 2),
            'y': (0, 2), 't': (0, 2),
            'z': (0, 1), 'r': (0, 1),
        }[slice_normal]
        N1, N2 = uvw_slice.shape[:2]
        step = arrow_step if arrow_step is not None else max(1, max(N1, N2) // 15)

    for i, (ax, plot_q) in enumerate(zip(np.array(axes).flatten(), plot_quantities)):

        data_arr = None
        y_label_default = ''
        if plot_q == "U":
            data_arr = uvw_slice[:, :, 0]
            if slice_normal in ['x', 'y', 'z']:
                y_label_default = r'$\mathbf{Velocity-X}$'
            else:
                y_label_default = r'$\mathbf{Velocity-S}$'
        elif plot_q == "V":
            data_arr = uvw_slice[:, :, 1]
            if slice_normal in ['x', 'y', 'z']:
                y_label_default = r'$\mathbf{Velocity-Y}$'
            else:
                y_label_default = r'$\mathbf{Velocity-R}$'
        elif plot_q == "W":
            data_arr = uvw_slice[:, :, 2]
            if slice_normal in ['x', 'y', 'z']:
                y_label_default = r'$\mathbf{Velocity-Z}$'
            else:
                y_label_default = r'$\mathbf{Velocity-theta}$'
        elif plot_q == "mag":
            data_arr = uvw_mag_slice
            y_label_default = r'$\mathbf{Magnitude}$'
        elif plot_q == "U_grad":
            data_arr = uvw_grad_slice[:, :, 0]
            y_label_default = r'$\mathbf{Vel-Grad-X}$'
        elif plot_q == "V_grad":
            data_arr = uvw_grad_slice[:, :, 1]
            y_label_default = r'$\mathbf{Vel-Grad-Y}$'
        elif plot_q == "W_grad":
            data_arr = uvw_grad_slice[:, :, 2]
            y_label_default = r'$\mathbf{Vel-Grad-Z}$'
        elif plot_q == "tke":
            data_arr = uvw_tke_slice
            y_label_default = r'$\mathbf{TKE}$'
        elif plot_q == "div":
            data_arr = uvw_div_slice
            y_label_default = r'$\mathbf{Divergence}$'
        elif plot_q == "S":
            data_arr = srta_slice[:, :, 0]
            y_label_default = r'$\mathbf{Arc-Length\ (S)}$'
        elif plot_q == "R":
            data_arr = srta_slice[:, :, 1]
            y_label_default = r'$\mathbf{Radial\ Distance\ (R)}$'
        elif plot_q == "theta":
            data_arr = np.degrees(srta_slice[:, :, 2])
            y_label_default = r'$\mathbf{Cylindrical\ Angle\ (\theta)}$'
        elif plot_q == "alpha":
            data_arr = np.degrees(srta_slice[:, :, 3])
            y_label_default = r'$\mathbf{Jet\ Inclination\ (\alpha)}$'
        elif plot_q == "O":
            data_arr = uvw_slice[:, :, 0]
            y_label_default = r'$\mathbf{Velocity-S}$'
        elif plot_q == "P":
            data_arr = uvw_slice[:, :, 1]
            y_label_default = r'$\mathbf{Velocity-R}$'
        elif plot_q == "Q":
            data_arr = uvw_slice[:, :, 2]
            y_label_default = r'$\mathbf{Velocity-T}$'
        else:
            raise ValueError(f"Invalid plot_quantity: {plot_q}. Must be 'U', 'V', 'W', 'mag', 'tke', 'S', 'R', 'theta', or 'alpha'.")
        
        # Label of this row (quantity and vertical axis); y_label must stay unchanged for the next rows
        row_y_label = (y_label_default if y_label is None else y_label) + "\n\n" + y_label_init

        if vmins is None:
            vmin = VMINS[plot_q]
        else:
            vmin = vmins[i]

        if vmaxs is None:
            vmax = VMAXS[plot_q]
        else:
            vmax = vmaxs[i]
        
        if cmaps is None:
            cmap = CMAPS[plot_q]
        else:
            cmap = cmaps[i]

        im = ax.imshow(
            data_arr.T, 
            origin='lower', 
            extent=extent, 
            aspect='equal', 
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
        )
        if arrows and uvw is not None:
            Xq = xyz_slice[::step, ::step, ch]
            Yq = xyz_slice[::step, ::step, cv]
            Uq = uvw_slice[::step, ::step, ch].astype(float)
            Vq = uvw_slice[::step, ::step, cv].astype(float)
            norm = np.hypot(Uq, Vq)
            norm[norm == 0] = 1.0
            Uq, Vq = Uq / norm, Vq / norm  # unit vectors -> all arrows same length
            # Fixed arrow length in data units (~0.9 of the subsampled grid spacing).
            # Both layers share the same scale/length and head ratios so they overlay
            # concentrically; only `width` differs -> black arrow with a white halo.
            dx = (extent[1] - extent[0]) / max(N1 - 1, 1)
            scale = 1.0 / (0.9 * step * dx)
            arrow_kwargs = dict(
                pivot='mid',
                angles='xy',
                scale_units='xy',
                scale=scale,
                headwidth=2.25,
                headlength=3.0,
                headaxislength=2.75,
            )
            ax.quiver(Xq, Yq, Uq, Vq, color='white', width=0.012, **arrow_kwargs)
            
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        if i == 0 and title is not None:
            ax.set_title(title)
        if plot_x_label and i == len(plot_quantities) - 1:
            ax.set_xlabel(x_label)
        if plot_y_label:
            ax.set_ylabel(row_y_label)
        if plot_cmap:
            fig.colorbar(im, ax=ax)

def plot_cbar(
    fig: plt.Figure,
    ax: plt.Axes,
    plot_quantity: str,
    vmin: float = None,
    vmax: float = None,
    cmap: str = None,
    cmap_label: str = None,
):
    """
    Add a colorbar in a dedicated axis, inferring limits/cmap from another axis.
    Args:
        fig (plt.Figure): The figure hosting the axes.
        ax (plt.Axes): Axis where the colorbar will be drawn.
        plot_quantity (str): Quantity to plot. Options: 'U', 'V', 'W', 'mag', 'tke'.
    """
    if vmin is None:
        vmin = VMINS[plot_quantity]
    if vmax is None:
        vmax = VMAXS[plot_quantity]
    if cmap is None:
        cmap = CMAPS[plot_quantity]
    if cmap_label is None:
        cmap_label = CMAP_LABELS[plot_quantity]

    sm = cm.ScalarMappable(
        norm=colors.Normalize(
            vmin=vmin,
            vmax=vmax,
        ), 
        cmap=cmap,
    )
    sm.set_array([])
    fig.colorbar(
        sm, 
        cax=ax, 
        orientation='vertical', 
        label=cmap_label,
    )

def plot_uvws(
    xyzs: np.ndarray,
    uvws: np.ndarray,
    crossflows: List[float],
    uvws_mag: np.ndarray = None,
    add_crossflow: bool = True,
    fig: plt.Figure = None,
    axes: np.ndarray[plt.Axes] = None,
    plot_quantities: List[str] = ['U', 'V', 'W', 'mag'],
    slice_normal: str = 'y',
    slice_value: float = 0.0,
    figure_title: str = '',
    plot_title: str = True,
    plot_xlabel: str = True,
    y_label: str = None,
    arrows: bool = None,
    arrow_step: int = None,
    scaled_xyz: bool = False,
)-> Tuple[plt.Figure, np.ndarray[plt.Axes]]:
    """
    Plot field slices in Cartesian coordinates for different crossflow velocities.
    Add a single colorbar for each quantity in the last column.
    Args:
        xyzs (np.ndarray): [Nw, Nx, Ny, Nz, 3] positions in Cartesian coordinates.
        uvws (np.ndarray): [Nw, Nx, Ny, Nz, 3] velocities in Cartesian coordinates.
        crossflows (List[float]): [Nw] crossflow velocities corresponding to uvws.
        uvws_mag (np.ndarray, optional): [Nw, Nx, Ny, Nz] velocity magnitudes. If none, will be computed from uvws.
        add_crossflow (bool): Whether to add crossflow velocity because it was subtracted from U, or not.
        fig (plt.Figure, optional): Matplotlib figure object. If None, a new figure is created.
        axes (np.ndarray[plt.Axes], optional): Array of Matplotlib axes. If None, new axes are created.
        plot_quantities (List[str]): list of quantities to plot. Options: 'U', 'V', 'W', 'mag'.
        slice_normal (str): normal axis for the slice ('x', 'y', or 'z').
        slice_value (float): position of the slice along the normal axis.
        figure_title (str): Title for the entire figure.
        plot_title (bool): Whether to add a title to each subplot. If True, the title is "Crossflow: {crossflow} m/s".
        plot_xlabel (bool): Whether to add x-axis labels to the bottom row of subplots.
        y_label (str, optional): Custom y-axis label. If None, uses default labels based on slice_normal.
        arrows (bool): Whether to overlay uniformly-sized white arrows showing the in-plane
                        flow direction (requires uvws). Arrow length is constant; only direction varies.
        arrow_step (int, optional): Subsampling stride for the arrow overlay. If None, a step is auto-chosen to render ~20 arrows per axis.
        scaled_xyz (bool): Whether xyzs are scaled by the length scale D (axes labeled X/D, Z/D) instead of in meters.
    Returns:
        fig (plt.Figure): Matplotlib figure object.
        axes (np.ndarray[plt.Axes]): Array of Matplotlib axes.
    """
    xyzs = np.array(xyzs)
    uvws = np.array(uvws)
    crossflows = np.array(crossflows)
    Nw, Nx, Ny, Nz, _ = xyzs.shape
    assert xyzs.shape == (Nw, Nx, Ny, Nz, 3), f"xyzs must have shape ({Nw}, {Nx}, {Ny}, {Nz}, 3), but has shape {xyzs.shape}"
    assert uvws.shape == (Nw, Nx, Ny, Nz, 3), f"uvws must have shape ({Nw}, {Nx}, {Ny}, {Nz}, 3), but has shape {uvws.shape}"
    assert len(crossflows) == Nw, f"crossflows must have length {Nw}, but has length {len(crossflows)}"
    assert slice_normal in ['x', 'y', 'z'], f"slice_normal must be 'x', 'y', or 'z', but got {slice_normal}"


    if fig is None or axes is None:
        fig, axes = plt.subplots(
            nrows=len(plot_quantities), 
            ncols=len(crossflows) + 1,
            figsize=(3*len(crossflows)+1, 3*len(plot_quantities)),
            width_ratios=[1]*(len(crossflows)) + [0.05],
            tight_layout=True,
        )
    axes = np.array(axes).reshape(len(plot_quantities), -1)


    for i, crossflow in enumerate(crossflows):

        uvw = np.array(uvws[i])
        if add_crossflow:
            uvw[..., 0] = uvw[..., 0] - crossflows[i]

        # If uvw_mag is not provided, compute it from uvw
        if uvws_mag is None:
            uvw_mag = np.linalg.norm(uvw, axis=-1)
        else:
            uvw_mag = np.array(uvws_mag[i])

        plot_field_slices(
            fig=fig,
            axes=axes[:len(plot_quantities), i],
            plot_quantities=plot_quantities,
            xyz=xyzs[i],
            uvw=uvw,
            uvw_mag=uvw_mag,
            # One decimal unless more are needed (e.g. 0.25 m/s)
            title=rf'$\mathbf{{{crossflow:.{1 if np.isclose(crossflow, round(crossflow, 1)) else 2}f}}}$' + ' ' + r'$\mathbf{m/s}$' if plot_title else None,
            y_label=y_label,
            slice_normal=slice_normal,
            slice_value=slice_value,
            plot_y_label=(i==0),
            plot_x_label=plot_xlabel,
            arrows=arrows,
            arrow_step=arrow_step,
            scaled_xyz=scaled_xyz,
        )

    for i, plot_q in enumerate(plot_quantities):
        plot_cbar(
            fig=fig,
            ax=axes[i, -1],
            plot_quantity=plot_q,
        )

    plt.suptitle(figure_title, fontsize=16)

    return fig, axes

def plot_opqs(
    srts: np.ndarray,
    opqs: np.ndarray,
    crossflows: List[float],
    plot_quantities: List[str] = ['U', 'V', 'W', 'mag'],
    slice_normal: str = 't',
    slice_value: float = 0.0,
    title: str = '',
)-> Tuple[plt.Figure, np.ndarray[plt.Axes]]:
    """
    Plot field slices in curvilinear coordinates for different crossflow velocities.
    Add a single colorbar for each quantity in the last column.
    Args:
        srts (np.ndarray): [Nw, Ns, Nr, Nt, 3] positions in curvilinear coordinates.
        opqs (np.ndarray): [Nw, Ns, Nr, Nt, 3] velocities in curvilinear coordinates.
        crossflows (List[float]): [Nw] crossflow velocities corresponding to opqs.
        plot_quantities (List[str]): list of quantities to plot. Options: 'U', 'V', 'W', 'mag'.
        slice_normal (str): normal axis for the slice ('x', 'y', or 'z').
        slice_value (float): position of the slice along the normal axis.
        title: str = '',
    Returns:
        fig (plt.Figure): Matplotlib figure object.
        axes (np.ndarray[plt.Axes]): Array of Matplotlib axes.
    """
    srts = np.array(srts)
    opqs = np.array(opqs)
    crossflows = np.array(crossflows)
    Nw, Ns, Nr, Nt, _ = srts.shape
    assert srts.shape == (Nw, Ns, Nr, Nt, 3), f"srts must have shape (Nw, Ns, Nr, Nt, 3), but has shape {srts.shape}"
    assert opqs.shape == (Nw, Ns, Nr, Nt, 3), f"opqs must have shape (Nw, Ns, Nr, Nt, 3), but has shape {opqs.shape}"
    assert len(crossflows) == Nw, f"crossflows must have length {Nw}, but has length {len(crossflows)}"
    assert slice_normal in ['s', 't', 'r'], f"slice_normal must be 's', 't', or 'r', but got {slice_normal}"



    # Remap cylindrical coordinates (0<r<+inf, -pi<theta<pi) 
    # to half-cylindrical coordinates (-inf<r<+inf, -pi/2<theta<pi/2)
    srts_temp = []
    opqs_temp = []
    for i in range(Nw):
        srt_half, opq_half = cylindrical_full2half_as_grid(
            srt=srts[i],
            opq=opqs[i],
            mapping_atol=None,
        )  # (Ns, Nr_out, Nt_out, 3), (Ns, Nr_out, Nt_out, 3)
        srts_temp.append(srt_half)
        opqs_temp.append(opq_half)
    srts = np.array(srts_temp)  # [Nw, Ns, Nr_out, Nt_out, 3]
    opqs = np.array(opqs_temp)  # [Nw, Ns, Nr_out, Nt_out, 3]


    # Reorder inputs for curvilinear coordinates: srt -> rts
    # and convert radian angles to degrees
    rtss = srts.transpose(0, 2, 3, 1, 4)  # [Nw, Ns, Nr, Nt, 3] -> [Nw, Nr, Nt, Ns, 3]
    rtss_temp = rtss.copy()
    rtss[..., 0] = rtss_temp[..., 1]  # R
    rtss[..., 1] = np.rad2deg(rtss_temp[..., 2])  # Theta
    rtss[..., 2] = rtss_temp[..., 0]  # S

    opqs = opqs.transpose(0, 2, 3, 1, 4)  # [Nw, Ns, Nr, Nt, 3] -> [Nw, Nr, Nt, Ns, 3]
    opqs = opqs[:, :, :, :, :]  # Reverse S direction

    if slice_normal == 't':
        slice_value = np.rad2deg(slice_value)



    fig, axes = plt.subplots(
        nrows=len(plot_quantities), 
        ncols=len(crossflows) + 1,
        figsize=(3*len(crossflows)+1, 3*len(plot_quantities)),
        width_ratios=[1]*(len(crossflows)) + [0.05],
        tight_layout=True,
    )
    axes = np.array(axes).reshape(len(plot_quantities), -1)

    for i, crossflow in enumerate(crossflows):
        plot_field_slices(
            fig=fig,
            axes=axes[:len(plot_quantities), i],
            plot_quantities=plot_quantities,
            xyz=rtss[i], # [Nw, Nr, Nt, Ns, 3]
            uvw=opqs[i], # [Nw, Nr, Nt, Ns, 3]
            uvw_mag=np.linalg.norm(opqs[i], axis=-1), # [Nw, Nr, Nt, Ns]
            title=f"Crossflow: {crossflow:.2f} m/s",
            slice_normal=slice_normal,
            slice_value=slice_value,
            plot_y_label=(i==0),
        )

    for i, plot_q in enumerate(plot_quantities):
        plot_cbar(
            fig=fig,
            ax=axes[i, -1],
            plot_quantity=plot_q,
        )

    plt.suptitle(title, fontsize=16)

    return fig, axes

def plot_opqs_params(
    srts: np.ndarray,
    opqs_params: np.ndarray,
    plot_quantities: List[str] = ['O', 'P', 'Q'],
    slice_normal: str = 't',
    slice_value: float = 0.0,
    title: str = '',
    cmaps: List[str] = ["coolwarm", "coolwarm"],
    cmap_labels: List[str] = ["bias", "slope"],
)-> Tuple[plt.Figure, np.ndarray[plt.Axes]]:
    """
    Plot field slices in curvilinear coordinates for different crossflow velocities.
    Add a single colorbar for each quantity in the last column.
    M is the number of parameters.
    Args:
        srts (np.ndarray): [Ns, Nr, Nt, 3] positions in curvilinear coordinates.
        opqs_params (np.ndarray): [M, Ns, Nr, Nt, 3] velocity parameters in curvilinear coordinates.
        crossflows (List[float]): [Nw] crossflow velocities corresponding to opqs_params.
        plot_quantities (List[str]): list of quantities to plot. Options: 'U', 'V', 'W', 'mag'.
        slice_normal (str): normal axis for the slice ('x', 'y', or 'z').
        slice_value (float): position of the slice along the normal axis.
        title: str = '',
    Returns:
        fig (plt.Figure): Matplotlib figure object.
        axes (np.ndarray[plt.Axes]): Array of Matplotlib axes.
    """
    srts = np.array(srts)
    opqs_params = np.array(opqs_params)
    M, Ns, Nr, Nt, _ = opqs_params.shape
    assert srts.shape == (Ns, Nr, Nt, 3), f"srts must have shape (Ns, Nr, Nt, 3), but has shape {srts.shape}"
    assert opqs_params.shape == (M, Ns, Nr, Nt, 3), f"opqs_params must have shape (M, Ns, Nr, Nt, 3), but has shape {opqs_params.shape}"
    assert slice_normal in ['s', 'r', 't'], f"slice_normal must be 's', 'r', or 't', but got {slice_normal}"



    # Remap cylindrical coordinates (0<r<+inf, -pi<theta<pi) 
    # to half-cylindrical coordinates (-inf<r<+inf, -pi/2<theta<pi/2)
    opqs_params_temp = []
    srts_temp = []
    for m in range(M):

        srt_half, opq_half = cylindrical_full2half_as_grid(
            srt=srts,
            opq=opqs_params[m],
        )  # (Ns, Nr_out, Nt_out, 3), (Ns, Nr_out, Nt_out, 3)
        srts_temp.append(srt_half)
        opqs_params_temp.append(opq_half)

    srts = np.array(srts_temp)  # [M, Ns, Nr_out, Nt_out, 3]
    opqs_params = np.array(opqs_params_temp)  # [M, Ns, Nr_out, Nt_out, 3]




    # Reorder inputs for curvilinear coordinates: srt -> rts
    # and convert radian angles to degrees
    rtss = srts.transpose(0, 2, 3, 1, 4)  # [M, Ns, Nr, Nt, 3] -> [M, Nr, Nt, Ns, 3]
    rtss_temp = rtss.copy()
    rtss[..., 0] = rtss_temp[..., 1]  # R
    rtss[..., 1] = np.rad2deg(rtss_temp[..., 2])  # Theta
    rtss[..., 2] = rtss_temp[..., 0]  # S

    opqs_params = opqs_params.transpose(0, 2, 3, 1, 4)  # [M, Ns, Nr, Nt, 3] -> [M, Nr, Nt, Ns, 3]
    # opqs = opqs[:, :, :, :, :]  # Reverse S direction

    if slice_normal == 't':
        slice_value = np.rad2deg(slice_value)



    # Calculate vmin and vmax
    vmins = []
    vmaxs = []
    for m in range(M):

        vmins.append([])
        vmaxs.append([])
        for i in range(3):
            tot_min = np.nanmin(opqs_params[m, :, :, :, i])
            tot_max = np.nanmax(opqs_params[m, :, :, :, i])
            # vmins[-1].append(-max(abs(tot_min), abs(tot_max)))
            # vmaxs[-1].append(max(abs(tot_min), abs(tot_max)))

            vmins[-1].append(-5.0)
            vmaxs[-1].append(5.0)

    # Plotting
    fig, axes = plt.subplots(
        nrows=len(plot_quantities), 
        ncols=M,
        figsize=(3*M, 2*len(plot_quantities)),
        tight_layout=True,
    )
    axes = np.array(axes).reshape(len(plot_quantities), -1)

    for m in range(M):
        plot_field_slices(
            fig=fig,
            axes=axes[:len(plot_quantities), m],
            plot_quantities=plot_quantities,
            xyz=rtss[m], # [Nr, Nt, Ns, 3]
            uvw=opqs_params[m], # [Nr, Nt, Ns, 3]
            title=f"Parameter: {m}",
            slice_normal=slice_normal,
            slice_value=slice_value,
            plot_y_label=(m==0),
            plot_cmap=True,
            vmins=vmins[m],
            vmaxs=vmaxs[m],
            cmaps=len(plot_quantities)*[cmaps[m]],
        )

    plt.suptitle(title, fontsize=16)

    return fig, axes


def centerline_plot(
    ax: plt.Axes,
    crossflow: float,
    drone_type: str,
    configs: Dict[str, Any],
    consts: Dict[str, Any],
    centerline_params: Dict[str, float],
    num_samples: int = 128,
    label: str = "Rust centerline",
    **plot_kwargs,
) -> None:
    """Plot the Rust centerline on the given axis (in normalized coordinates).

    Args:
        ax (plt.Axes): The axis to plot on.
        crossflow (float): The crossflow velocity.
        drone_type (str): The drone type.
        configs (Dict[str, Any]): The configuration dictionary.
        consts (Dict[str, Any]): The constants dictionary.
        centerline_params (Dict[str, float]): {"a", "b", "c"} of the training group
            (configs['data']['training'][<group>]['centerline_params']).
        num_samples (int, optional): Number of samples for the negative branch. Defaults to 128.
        label (str, optional): Label for the centerline. Defaults to "Rust centerline".
        **plot_kwargs: Additional keyword arguments for the plot function.
    """
    qf = QuadFlow(
        configs=configs,
        consts=consts,
    )

    x_min, x_max = ax.get_xlim()
    z_min, z_max = ax.get_ylim()

    step = z_min / num_samples
    zcs_neg = np.arange(1, num_samples + 1) * step
    xcs_neg = qf.xcs(
        zcs=zcs_neg,
        crossflow=crossflow,
        drone_type=drone_type,
        centerline_params=centerline_params,
    )

    # Keep only the part inside the plotting region (curve runs off to -inf in x).
    keep = xcs_neg >= x_min
    xcs_neg = xcs_neg[keep]
    zcs_neg = zcs_neg[keep]

    # Positive branch: vertical line xc = 0 for zc in [0, z_max] (`pos_centerline`).
    zcs_pos = np.linspace(0.0, z_max, 100)
    xcs_pos = np.zeros_like(zcs_pos)

    # Stitch into a single path from the deepest point up to z_max
    # (reverse the negative branch so zc runs from min_zc up to 0).
    xcs = np.concatenate([xcs_neg[::-1], xcs_pos])
    zcs = np.concatenate([zcs_neg[::-1], zcs_pos])

    # Draw centerline
    ax.plot(xcs, zcs, label=label, **plot_kwargs, color="black", linewidth=1.5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(z_min, z_max)
    # ax.legend()


def plot_metrics(
    results: Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]],
    crossflows: Dict[str, Dict[str, np.ndarray]],
    region_list: List[str],
    fig_cfg: Dict[str, Any],
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot the evaluation metrics as a function of the wind speed.
    The figure has one row per metric in fig_cfg['metrics'], labelled by fig_cfg['metric_names'], and one column
    per region. Each subplot shows one line per data
    series defined in fig_cfg (groups, drones, names, colors, line_styles, hollow).
    Args:
        results (Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]]): results[group][drone][metric][region] = [Nw]
            per-wind metric values.
        crossflows (Dict[str, Dict[str, np.ndarray]]): crossflows[group][drone] = [Nw] wind speeds corresponding to results.
        region_list (List[str]): regions to plot, one per column (e.g. configs['evaluation']['regions']).
        fig_cfg (Dict[str, Any]): figure configuration, i.e. one entry of configs['plotting']['metrics'],
            with the lists 'metrics' (metrics to plot, one per row, a subset of the evaluated metrics) and
            'metric_names' (row labels, one per metric, e.g. with an arrow to the better direction), the optional list
            'region_names' (column titles, one per region; default: capitalized region), the lists 'groups', 'drones', 'names', 'colors'
            (Matplotlib color names or hex codes, e.g. '#1F7A50'), 'line_styles' and the optional list 'hollow'
            (hollow instead of filled markers, e.g. for leave-one-out models; default: filled), one element per
            data series, and the optional 'figsize' ([width, height] in inches; default: from the number of
            metrics and regions).
    Returns:
        fig (plt.Figure): Matplotlib figure object.
        axes (np.ndarray[plt.Axes]): [N_metrics, N_regions] array of Matplotlib axes.
    """
    metric_list = fig_cfg['metrics']
    metric_names = fig_cfg['metric_names']
    if len(metric_list) != len(metric_names):
        raise ValueError(f"metrics and metric_names must have the same length, got {len(metric_list)} and "
                         f"{len(metric_names)}.")
    region_names = fig_cfg.get('region_names', [region.capitalize() for region in region_list])
    if len(region_names) != len(region_list):
        raise ValueError(f"region_names must have one name per region, got {len(region_names)} names for "
                         f"{len(region_list)} regions.")

    n_series = len(fig_cfg['groups'])
    hollow = fig_cfg.get('hollow', [False] * n_series)
    keys = ['groups', 'drones', 'names', 'colors', 'line_styles']
    lengths = [len(fig_cfg[k]) for k in keys] + [len(hollow)]
    if len(set(lengths)) != 1:
        raise ValueError(f"{keys + ['hollow']} must have the same length, got {lengths}.")
    invalid_colors = [c for c in fig_cfg['colors'] if not colors.is_color_like(c)]
    if invalid_colors:
        raise ValueError(f"Invalid colors {invalid_colors}. Use Matplotlib names (e.g. 'blue') or hex codes "
                         f"(e.g. '#1F7A50', quoted in YAML since '#' starts a comment).")
    series = list(zip(fig_cfg['groups'], fig_cfg['drones'], fig_cfg['names'], fig_cfg['colors'],
                      fig_cfg['line_styles'], hollow))
    for group, drone, *_ in series:
        missing = [m for m in metric_list if m not in results[group][drone]]
        if missing:
            raise ValueError(f"Metrics {missing} were not evaluated (see configs['evaluation']['metrics']).")

    fig, axes = plt.subplots(
        nrows=len(metric_list),
        ncols=len(region_list),
        figsize=get_figsize(fig_cfg, default=(3.5 * len(region_list), 1.8 * len(metric_list))),
        sharex=True,
        sharey='row',
        squeeze=False,
        tight_layout=True,
    )

    for i, metric in enumerate(metric_list):
        for j, region in enumerate(region_list):
            ax = axes[i, j]
            for group, drone, name, color, line_style, is_hollow in series:
                values = np.asarray(results[group][drone][metric][region], dtype=float)  # [Nw]
                winds = np.asarray(crossflows[group][drone], dtype=float)                 # [Nw]
                ax.plot(
                    winds, values, color=color, linestyle=line_style, linewidth=1.5, label=name,
                    marker='o', markersize=5, markeredgecolor=color,
                    markerfacecolor='white' if is_hollow else color,
                )

            ax.grid(True, color='0.9', linewidth=0.8)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(region_names[j], fontweight='bold')
            if j == 0:
                ax.set_ylabel(metric_names[i])
            if i == len(metric_list) - 1:
                ax.set_xlabel(rf"$U_{{\infty}}$ [m/s]")

    # Legend split into one part per drone (consecutive series of the same drone): the first part in the top right
    # of the second to last subplot of the first row, the second and third parts in the top left and top right of
    # the last subplot of the first row. Otherwise, a single legend in the top-right subplot.
    handles = axes[0, -1].get_lines()  # [n_series], in the order of series
    parts = []
    for k, (_, drone, *_) in enumerate(series):
        if k == 0 or drone != series[k - 1][1]:
            parts.append([])
        parts[-1].append(handles[k])
    if len(parts) == 3 and len(region_list) >= 2:
        placements = [(axes[0, -2], 'upper right'), (axes[0, -1], 'upper left'), (axes[0, -1], 'upper right')]
        for part, (ax, loc) in zip(parts, placements):
            # add_artist keeps the previous legend when a second one is added to the same axes
            ax.add_artist(ax.legend(handles=part, loc=loc, fontsize='small'))
    else:
        axes[0, -1].legend(fontsize='small')

    return fig, axes