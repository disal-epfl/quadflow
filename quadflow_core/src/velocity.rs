use crate::real::Real;
use std::time::Instant;

// use crate::centerline::{centerline_model, CenterlineConfigs, CenterlineParams};
use crate::centerline::{centerline_model, CenterlineConfigs, CenterlineParams, TableIndices};
use crate::grid::{srt2idx, GridConfigs};
use crate::parallel::par_chunks_with_table_indices;

/// Structure containing configuration for the velocity model.
/// # Fields
/// - `num_threads`: Number of threads to use for parallel computation. Set to 1 for single-threaded.
/// - `poly_order`: Order of the polynomial function learned from the data.
///   For `poly_order = 1`, the model is linear (bias + slope * crossflow).
///   For `poly_order = 2`, the model is quadratic, etc.
#[derive(Clone, Copy)]
pub struct VelocityConfigs {
    pub num_threads: usize,
    pub poly_order: usize,
}

/// Structure containing parameters for the velocity model.
/// # Fields
/// - `srts`: 3D bent-Cartesian coordinates (s, r, t) for each point in the velocity field.
/// - `opqs_params`: polynomial coefficients for the velocity components (o, p, q) at each
///   (s, r, t) location. Each inner Vec has length `3 * (poly_order + 1)` laid out as
///   `[o_0, o_1, ..., o_n, p_0, p_1, ..., p_n, q_0, q_1, ..., q_n]` where the velocity
///   component is evaluated as `c_0 + c_1 * w + c_2 * w^2 + ... + c_n * w^n`.
#[derive(Clone)]
pub struct VelocityParams {
    pub srts: Vec<[Real; 3]>,
    pub opqs_params: Vec<Vec<Real>>,
}

/// Convert Cartesian velocity to bent-Cartesian curvilinear velocity where
///     o is the velocity component along the s-axis (local centerline tangent),
///     p is the velocity component along the r-axis (in-plane normal in the x-z plane),
///     q is the velocity component along the t-axis (lateral y direction).
/// The local frame is a pure rotation by `alpha` in the x-z plane (the y axis is unchanged):
///     o =  u * cos(alpha) + w * sin(alpha)
///     p =  u * sin(alpha) - w * cos(alpha)
///     q =  v
/// At jet exit (alpha=pi/2): o = w, p = u, q = v.
/// Far downstream (alpha=0):  o = u, p = -w, q = v.
/// # Parameters:
/// - `uvw`: velocity field in Cartesian coordinates (u, v, w)
/// - `alpha`: angle between the x-axis and the s-axis in radians
/// # Returns:
/// - velocity field in curvilinear coordinates (o, p, q)
fn cartesian2curvilinear(uvw: &(Real, Real, Real), alpha: &Real) -> (Real, Real, Real) {
    let (u, v, w) = *uvw;
    let (sin_alpha, cos_alpha) = alpha.sin_cos();

    let o = u * cos_alpha + w * sin_alpha;
    let p = u * sin_alpha - w * cos_alpha;
    let q = v;

    (o, p, q)
}

/// Convert bent-Cartesian curvilinear velocity back to Cartesian velocity (inverse of
/// `cartesian2curvilinear`):
///     u = o * cos(alpha) + p * sin(alpha)
///     w = o * sin(alpha) - p * cos(alpha)
///     v = q
/// # Parameters:
/// - `opq`: velocity field in curvilinear coordinates (o, p, q)
/// - `alpha`: angle between the x-axis and the s-axis in radians
/// # Returns:
/// - velocity field in Cartesian coordinates (u, v, w)
pub(crate) fn curvilinear2cartesian(opq: &(Real, Real, Real), alpha: &Real) -> (Real, Real, Real) {
    let o = opq.0;
    let p = opq.1;
    let q = opq.2;

    let (sin_alpha, cos_alpha) = alpha.sin_cos();

    let u = o * cos_alpha + p * sin_alpha;
    let w = o * sin_alpha - p * cos_alpha;
    let v = q;

    (u, v, w)
}

/// Convert velocity field from Cartesian coordinates to curvilinear coordinates.
pub fn uvw2opq(
    uvws: &[[Real; 3]],
    xyzs: &[[Real; 3]],
    centerline_params: CenterlineParams,
    centerline_cfgs: CenterlineConfigs,
) -> (Vec<[Real; 3]>, Vec<[Real; 2]>, Vec<[Real; 3]>, Vec<Real>) {
    let (xzcs, srts, alphas) = centerline_model(xyzs, centerline_params, centerline_cfgs, None);

    let mut opqs = Vec::with_capacity(uvws.len());
    for i in 0..uvws.len() {
        let uvw = uvws[i];
        let uvw_tuple = (uvw[0], uvw[1], uvw[2]);
        let (o, p, q) = cartesian2curvilinear(&uvw_tuple, &alphas[i]);
        opqs.push([o, p, q]);
    }

    (opqs, xzcs, srts, alphas)
}

/// Predict the velocity field in Cartesian coordinates for the given input Cartesian coordinates and centerline parameters using the learned velocity model parameters.
pub fn velocity_model(
    xyzs: &[[Real; 3]],
    velocity_params: &VelocityParams,
    velocity_cfgs: VelocityConfigs,
    grid_cfgs: GridConfigs,
    centerline_params: CenterlineParams,
    centerline_cfgs: CenterlineConfigs,
    table_indices: Option<&mut TableIndices>,
) -> Vec<Real> {
    let centerline_model_start = Instant::now();
    let (_xzcs, srts, alphas) = centerline_model(xyzs, centerline_params, centerline_cfgs, table_indices);
    let _centerline_model_duration = centerline_model_start.elapsed();

    // predict opqs and convert to uvws in a single pass
    let uvws_start = Instant::now();
    let grid_stride_rt = grid_cfgs.r_num * grid_cfgs.t_num;
    let grid_stride_t = grid_cfgs.t_num;
    let num_coeffs = velocity_cfgs.poly_order + 1;
    let n = xyzs.len();
    let mut uvws = vec![Real::NAN; n * 3];
    for i in 0..n {
        if let Some((s_idx, r_idx, t_idx, true)) = srt2idx(&srts[i], grid_cfgs) {
            let idx = s_idx * grid_stride_rt + r_idx * grid_stride_t + t_idx;
            let params = &velocity_params.opqs_params[idx];

            if params.iter().all(|v| v.is_finite()) {
                let crossflow = centerline_params.crossflow;

                // Evaluate polynomial for each component using Horner's method
                let mut o = 0.0;
                let mut p = 0.0;
                let mut q = 0.0;
                for k in (0..num_coeffs).rev() {
                    o = o * crossflow + params[k];
                    p = p * crossflow + params[num_coeffs + k];
                    q = q * crossflow + params[2 * num_coeffs + k];
                }

                let (u, v, w) = curvilinear2cartesian(&(o, p, q), &alphas[i]);
                uvws[i * 3]     = u;
                uvws[i * 3 + 1] = v;
                uvws[i * 3 + 2] = w;
            }
        }
    }
    let _uvws_duration = uvws_start.elapsed();

    uvws
}

/// Same as `velocity_model` but distributes work across `velocity_cfgs.num_threads` threads.
/// Each thread processes a contiguous chunk of `xyzs`. If `table_indices` is provided it is
/// split into per-chunk sub-slices and updated in-place after all threads complete.
pub fn velocity_model_multi_threading(
    xyzs: &[[Real; 3]],
    velocity_params: &VelocityParams,
    velocity_cfgs: VelocityConfigs,
    grid_cfgs: GridConfigs,
    centerline_params: CenterlineParams,
    centerline_cfgs: CenterlineConfigs,
    table_indices: Option<&mut TableIndices>,
) -> Vec<Real> {
    let chunks = par_chunks_with_table_indices(
        xyzs,
        velocity_cfgs.num_threads,
        table_indices,
        |xyz_chunk, ti_chunk| velocity_model(
            xyz_chunk,
            velocity_params,
            velocity_cfgs,
            grid_cfgs,
            centerline_params,
            centerline_cfgs,
            ti_chunk,
        ),
    );

    chunks.into_iter().flatten().collect()
}
