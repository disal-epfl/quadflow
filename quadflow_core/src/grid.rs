use crate::real::Real;
/// Structure containing configuration parameters for the velocity model.
/// # Fields
/// - `s_num`: number of samples in the streamwise direction.
/// - `s_min`: streamwise coordinate at the center of the first grid cell.
/// - `s_max`: streamwise coordinate at the center of the last grid cell.
/// - `r_num`: number of samples in the in-plane perpendicular direction.
/// - `r_min`: in-plane perpendicular coordinate at the center of the first grid cell (meters).
/// - `r_max`: in-plane perpendicular coordinate at the center of the last grid cell (meters).
/// - `t_num`: number of lateral (y direction) samples.
/// - `t_min`: lateral coordinate at the center of the first grid cell (meters).
/// - `t_max`: lateral coordinate at the center of the last grid cell (meters).
#[derive(Clone, Copy)]
pub struct GridConfigs {
    pub s_num: usize,
    pub s_min: Real,
    pub s_max: Real,
    pub r_num: usize,
    pub r_min: Real,
    pub r_max: Real,
    pub t_num: usize,
    pub t_min: Real,
    pub t_max: Real,
}

/// Convert grid index to value based on the defined range and number of samples.
/// # Parameters:
/// - `idx`: grid index (0-based)
/// - `min`: minimum value at the center of the first grid cell
/// - `max`: maximum value at the center of the last grid cell
/// - `num`: number of samples in the grid
/// # Returns:
/// - `Option<Real>`: value corresponding to the grid index if valid, otherwise `None`
fn idx2val(idx: usize, min: Real, max: Real, num: usize) -> Option<Real> {
    if num < 2 || min > max || idx >= num {
        return None;
    }

    let value = min + (max - min) * idx as Real / (num as Real - 1.0);
    Some(value)
}

/// Convert a value to the corresponding grid index based on the defined range and number of samples.
/// The index is the nearest cell, clamped to the valid range, and a flag reports whether the value
/// actually falls within the grid (i.e. within half a cell of the edge nodes). `None` is only
/// returned for an invalid configuration or a non-finite value.
/// # Parameters:
/// - `value`: the value to be converted to a grid index
/// - `min`: minimum value at the center of the first grid cell
/// - `max`: maximum value at the center of the last grid cell
/// - `num`: number of samples in the grid
/// # Returns:
/// - `Option<(usize, bool)>`: `(nearest grid index, inside)` where `inside` is `false` when the
///   value lies outside the grid (the index is then the clamped border cell); `None` for an
///   invalid configuration or non-finite value.
fn val2idx(value: Real, min: Real, max: Real, num: usize) -> Option<(usize, bool)> {
    const GRID_EPS: Real = 1e-5;   // 1e-8 is below the f32 resolution at |s|, |r| ~ 16

    if num < 2 || min > max || !value.is_finite() || !min.is_finite() || !max.is_finite() {
        return None;
    }

    let step = (max - min) / (num as Real - 1.0);
    let lower = min - 0.5 * step;
    let upper = max + 0.5 * step;
    let inside = value >= lower - GRID_EPS && value <= upper + GRID_EPS;

    let idx = ((value - lower) / step).floor();
    let idx_cropped = idx.min(num as Real - 1.0).max(0.0);
    Some((idx_cropped as usize, inside))
}

/// Convert bent-Cartesian coordinates (s, r, t) to grid indices (s_idx, r_idx, t_idx) based on the velocity model configuration.
/// # Parameters:
/// - `srt`: bent-Cartesian coordinates (s, r, t) for a point
/// - `grid_cfgs`: configuration for the velocity model
/// # Returns:
/// - `Option<(usize, usize, usize, bool)>`: `(s_idx, r_idx, t_idx, inside)` where the indices are
///   the nearest (clamped) grid cell and `inside` is `true` only when the point lies within the
///   grid on all three axes. `None` is returned for an invalid configuration or non-finite
///   coordinate. Callers should ignore points where `inside` is `false`.
pub fn srt2idx(srt: &[Real], grid_cfgs: GridConfigs) -> Option<(usize, usize, usize, bool)> {
    let (s_idx, s_in) = val2idx(srt[0], grid_cfgs.s_min, grid_cfgs.s_max, grid_cfgs.s_num)?;
    let (r_idx, r_in) = val2idx(srt[1], grid_cfgs.r_min, grid_cfgs.r_max, grid_cfgs.r_num)?;
    let (t_idx, t_in) = val2idx(srt[2], grid_cfgs.t_min, grid_cfgs.t_max, grid_cfgs.t_num)?;
    Some((s_idx, r_idx, t_idx, s_in && r_in && t_in))
}

/// Generate a grid of bent-Cartesian coordinates (s, r, t) based on the velocity model configuration.
/// # Parameters:
/// - `grid_cfgs`: configuration for the velocity model
/// # Returns:
/// - `Vec<[Real; 3]>`: a flattened grid of bent-Cartesian coordinates with row-major `(S, R, T)` ordering.
pub fn get_srts(grid_cfgs: GridConfigs) -> Vec<[Real; 3]> {
    let grid_len = grid_cfgs.s_num * grid_cfgs.r_num * grid_cfgs.t_num;
    let mut srts = vec![[Real::NAN; 3]; grid_len];
    let grid_stride_rt = grid_cfgs.r_num * grid_cfgs.t_num;
    let grid_stride_t = grid_cfgs.t_num;

    for s_idx in 0..grid_cfgs.s_num {
        for r_idx in 0..grid_cfgs.r_num {
            for t_idx in 0..grid_cfgs.t_num {
                if let (Some(s), Some(r), Some(t)) = (
                    idx2val(s_idx, grid_cfgs.s_min, grid_cfgs.s_max, grid_cfgs.s_num),
                    idx2val(r_idx, grid_cfgs.r_min, grid_cfgs.r_max, grid_cfgs.r_num),
                    idx2val(t_idx, grid_cfgs.t_min, grid_cfgs.t_max, grid_cfgs.t_num),
                ) {
                    let idx = s_idx * grid_stride_rt + r_idx * grid_stride_t + t_idx;
                    srts[idx] = [s, r, t];
                }
            }
        }
    }
    srts
}
