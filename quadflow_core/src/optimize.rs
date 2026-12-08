use crate::real::Real;
use crate::centerline::{CenterlineConfigs, CenterlineParams};
use crate::grid::{get_srts, srt2idx, GridConfigs};
use crate::velocity::{uvw2opq, VelocityParams, VelocityConfigs};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Structure containing configuration parameters for the optimization process.
/// # Fields
/// - `num_threads`: Number of threads used to parallelize the per-simulation centerline
///   conversion in `convert_and_grid_data`. Set to 1 for single-threaded behaviour.
/// - `extrapolation_sigma`: Length scale (in srt units) controlling the Gaussian decay of the
///   extrapolated parameters away from the source fitted cell. `None` disables extrapolation.
#[derive(Clone, Copy)]
pub struct OptimizeConfigs {
    pub min_num_crossflows: usize,
    pub min_samples_per_crossflow: usize,
    pub min_num_drones: usize,
    pub num_threads: usize,
    pub extrapolation_sigma: Option<Real>,
}

/// Convert the given velocity and coordinate data into a gridded format suitable for learning the velocity model parameters.
// fn convert_and_grid_data(
//     list_uvws: &[Vec<[Real; 3]>],
//     list_xyzs: &[Vec<[Real; 3]>],
//     list_centerline_params: &[CenterlineParams],
//     centerline_cfgs: CenterlineConfigs,
//     grid_cfgs: GridConfigs,
//     optimize_cfgs: OptimizeConfigs,
// ) -> (
//     Vec<Vec<Vec<Vec<Real>>>>,
//     Vec<Vec<Vec<(Vec<Real>, Vec<Real>, Vec<Real>)>>>,
// ) {
//     let mut data_wind: Vec<Vec<Vec<Vec<Real>>>> =
//         vec![vec![vec![Vec::new(); grid_cfgs.t_num]; grid_cfgs.r_num]; grid_cfgs.s_num];
//     let mut data_opq: Vec<Vec<Vec<(Vec<Real>, Vec<Real>, Vec<Real>)>>> =
//         vec![vec![vec![(Vec::new(), Vec::new(), Vec::new()); grid_cfgs.t_num]; grid_cfgs.r_num]; grid_cfgs.s_num];
//     let srts_grid = get_srts(grid_cfgs);

//     for list_idx in 0..list_uvws.len() {
//         let uvws = &list_uvws[list_idx];
//         let xyzs = &list_xyzs[list_idx];
//         let centerline_params = list_centerline_params[list_idx];

//         let (opqs, _xzcs, srts, _alphas) = uvw2opq(uvws, xyzs, centerline_params, centerline_cfgs);

//         for vec_idx in 0..opqs.len() {
//             let srt = srts[vec_idx];

//             if let Some((s_idx, r_idx, t_idx)) = srt2idx(&srt, grid_cfgs) {
//                 let idx =
//                     s_idx * grid_cfgs.r_num * grid_cfgs.t_num + r_idx * grid_cfgs.t_num + t_idx;
//                 let srt_center = srts_grid[idx];

//                 if srt_euclidean_distance(&srt, &srt_center) <= optimize_cfgs.bin_center_threshold {
//                     data_wind[s_idx][r_idx][t_idx].push(centerline_params.crossflow);
//                     data_opq[s_idx][r_idx][t_idx].0.push(opqs[vec_idx][0]);
//                     data_opq[s_idx][r_idx][t_idx].1.push(opqs[vec_idx][1]);
//                     data_opq[s_idx][r_idx][t_idx].2.push(opqs[vec_idx][2]);
//                 }
//             }
//         }
//     }

//     (data_wind, data_opq)
// }

/// Per-(s, r, t)-cell list of crossflows present in that cell.
type GridCrossflow = Vec<Vec<Vec<Vec<Real>>>>;
/// Per-cell running means of (o, p, q), one entry per crossflow (aligned with `GridCrossflow`).
type GridOpq = Vec<Vec<Vec<(Vec<Real>, Vec<Real>, Vec<Real>)>>>;
/// Per-cell sample counts, one entry per crossflow (aligned with `GridCrossflow`).
type GridCount = Vec<Vec<Vec<Vec<Real>>>>;
/// Per-cell, per-drone crossflow counts.
/// `[s][r][t][drone_idx]` = list of `(crossflow, sample_count)` pairs contributed by that drone.
type GridDroneCrossflowCount = Vec<Vec<Vec<Vec<Vec<(Real, usize)>>>>>;

fn empty_grid_crossflow(grid_cfgs: GridConfigs) -> GridCrossflow {
    vec![vec![vec![Vec::new(); grid_cfgs.t_num]; grid_cfgs.r_num]; grid_cfgs.s_num]
}

fn empty_grid_opq(grid_cfgs: GridConfigs) -> GridOpq {
    vec![
        vec![vec![(Vec::new(), Vec::new(), Vec::new()); grid_cfgs.t_num]; grid_cfgs.r_num];
        grid_cfgs.s_num
    ]
}

fn empty_grid_drone_crossflow_count(grid_cfgs: GridConfigs, n_drones: usize) -> GridDroneCrossflowCount {
    vec![vec![vec![vec![Vec::new(); n_drones]; grid_cfgs.t_num]; grid_cfgs.r_num]; grid_cfgs.s_num]
}

/// Accumulate the gridded running means of (o, p, q) for the simulations in `sim_range`.
///
/// Processing the simulations in ascending index order with the running-mean recurrence
/// reproduces the original sequential computation exactly. Over the full range this is
/// bit-for-bit identical to the pre-parallelization code; over a sub-range it produces a
/// partial grid that `merge_grids` later combines.
fn accumulate_grid(
    sim_range: std::ops::Range<usize>,
    per_sim: &[(Vec<[Real; 3]>, Vec<[Real; 3]>)],
    list_centerline_params: &[CenterlineParams],
    list_drone_indices: &[usize],
    n_drones: usize,
    grid_cfgs: GridConfigs,
) -> (GridCrossflow, GridOpq, GridCount, GridDroneCrossflowCount) {
    let mut data_crossflow: GridCrossflow = empty_grid_crossflow(grid_cfgs);
    let mut data_opq: GridOpq = empty_grid_opq(grid_cfgs);
    let mut data_count: GridCount = empty_grid_crossflow(grid_cfgs);
    let mut data_drone_crossflow_count: GridDroneCrossflowCount = empty_grid_drone_crossflow_count(grid_cfgs, n_drones);

    for list_idx in sim_range {
        let centerline_params = list_centerline_params[list_idx];
        let drone_idx = list_drone_indices[list_idx];
        let crossflow = centerline_params.crossflow;
        let (opqs, srts) = &per_sim[list_idx];

        for vec_idx in 0..opqs.len() {
            let srt = srts[vec_idx];

            // Only samples that fall inside the grid contribute; out-of-grid points are ignored.
            if let Some((s_idx, r_idx, t_idx, true)) = srt2idx(&srt, grid_cfgs) {
                if let Some(crossflow_idx) = data_crossflow[s_idx][r_idx][t_idx].iter().position(|&x| x == crossflow) {
                    data_opq[s_idx][r_idx][t_idx].0[crossflow_idx] = (opqs[vec_idx][0] + data_opq[s_idx][r_idx][t_idx].0[crossflow_idx] * data_count[s_idx][r_idx][t_idx][crossflow_idx]) / (data_count[s_idx][r_idx][t_idx][crossflow_idx] + 1.0);
                    data_opq[s_idx][r_idx][t_idx].1[crossflow_idx] = (opqs[vec_idx][1] + data_opq[s_idx][r_idx][t_idx].1[crossflow_idx] * data_count[s_idx][r_idx][t_idx][crossflow_idx]) / (data_count[s_idx][r_idx][t_idx][crossflow_idx] + 1.0);
                    data_opq[s_idx][r_idx][t_idx].2[crossflow_idx] = (opqs[vec_idx][2] + data_opq[s_idx][r_idx][t_idx].2[crossflow_idx] * data_count[s_idx][r_idx][t_idx][crossflow_idx]) / (data_count[s_idx][r_idx][t_idx][crossflow_idx] + 1.0);
                    data_count[s_idx][r_idx][t_idx][crossflow_idx] += 1.0;
                } else {
                    data_crossflow[s_idx][r_idx][t_idx].push(crossflow);
                    data_opq[s_idx][r_idx][t_idx].0.push(opqs[vec_idx][0]);
                    data_opq[s_idx][r_idx][t_idx].1.push(opqs[vec_idx][1]);
                    data_opq[s_idx][r_idx][t_idx].2.push(opqs[vec_idx][2]);
                    data_count[s_idx][r_idx][t_idx].push(1.0);
                }
                // Per-drone, per-crossflow sample count.
                let dw = &mut data_drone_crossflow_count[s_idx][r_idx][t_idx][drone_idx];
                if let Some(pos) = dw.iter().position(|(w, _)| *w == crossflow) {
                    dw[pos].1 += 1;
                } else {
                    dw.push((crossflow, 1));
                }
            }
        }
    }

    (data_crossflow, data_opq, data_count, data_drone_crossflow_count)
}

/// Merge per-thread partial grids into one, combining the running means of any bin that
/// appears in more than one partial via a count-weighted average:
/// `mean = (mean_a * count_a + mean_b * count_b) / (count_a + count_b)`.
///
/// This is mathematically equal to the sequential single-pass mean, but because
/// floating-point addition is not associative the result can differ from the sequential
/// version in the last few ULPs. It is therefore only used for `num_threads > 1`.
fn merge_grids(
    partials: Vec<(GridCrossflow, GridOpq, GridCount, GridDroneCrossflowCount)>,
    grid_cfgs: GridConfigs,
    n_drones: usize,
) -> (GridCrossflow, GridOpq, GridCount, GridDroneCrossflowCount) {
    let mut data_crossflow: GridCrossflow = empty_grid_crossflow(grid_cfgs);
    let mut data_opq: GridOpq = empty_grid_opq(grid_cfgs);
    let mut data_count: GridCount = empty_grid_crossflow(grid_cfgs);
    let mut data_drone_crossflow_count: GridDroneCrossflowCount = empty_grid_drone_crossflow_count(grid_cfgs, n_drones);

    for (pw, po, pc, pd) in partials {
        for s_idx in 0..grid_cfgs.s_num {
            for r_idx in 0..grid_cfgs.r_num {
                for t_idx in 0..grid_cfgs.t_num {
                    for k in 0..pw[s_idx][r_idx][t_idx].len() {
                        let crossflow = pw[s_idx][r_idx][t_idx][k];
                        let po0 = po[s_idx][r_idx][t_idx].0[k];
                        let po1 = po[s_idx][r_idx][t_idx].1[k];
                        let po2 = po[s_idx][r_idx][t_idx].2[k];
                        let pcount = pc[s_idx][r_idx][t_idx][k];

                        if let Some(j) = data_crossflow[s_idx][r_idx][t_idx].iter().position(|&x| x == crossflow) {
                            let c = data_count[s_idx][r_idx][t_idx][j];
                            let nc = c + pcount;
                            data_opq[s_idx][r_idx][t_idx].0[j] = (data_opq[s_idx][r_idx][t_idx].0[j] * c + po0 * pcount) / nc;
                            data_opq[s_idx][r_idx][t_idx].1[j] = (data_opq[s_idx][r_idx][t_idx].1[j] * c + po1 * pcount) / nc;
                            data_opq[s_idx][r_idx][t_idx].2[j] = (data_opq[s_idx][r_idx][t_idx].2[j] * c + po2 * pcount) / nc;
                            data_count[s_idx][r_idx][t_idx][j] = nc;
                        } else {
                            data_crossflow[s_idx][r_idx][t_idx].push(crossflow);
                            data_opq[s_idx][r_idx][t_idx].0.push(po0);
                            data_opq[s_idx][r_idx][t_idx].1.push(po1);
                            data_opq[s_idx][r_idx][t_idx].2.push(po2);
                            data_count[s_idx][r_idx][t_idx].push(pcount);
                        }
                    }
                    // Merge per-drone, per-crossflow counts.
                    for drone_idx in 0..n_drones {
                        for &(crossflow, count) in &pd[s_idx][r_idx][t_idx][drone_idx] {
                            let dw = &mut data_drone_crossflow_count[s_idx][r_idx][t_idx][drone_idx];
                            if let Some(pos) = dw.iter().position(|(w, _)| *w == crossflow) {
                                dw[pos].1 += count;
                            } else {
                                dw.push((crossflow, count));
                            }
                        }
                    }
                }
            }
        }
    }

    (data_crossflow, data_opq, data_count, data_drone_crossflow_count)
}

fn convert_and_grid_data(
    list_uvws: &[Vec<[Real; 3]>],
    list_xyzs: &[Vec<[Real; 3]>],
    list_centerline_params: &[CenterlineParams],
    list_drone_indices: &[usize],
    n_drones: usize,
    centerline_cfgs: CenterlineConfigs,
    grid_cfgs: GridConfigs,
    optimize_cfgs: OptimizeConfigs,
) -> (GridCrossflow, GridOpq, GridCount, GridDroneCrossflowCount) {
    let n = list_uvws.len();

    // The expensive part of this function is the per-simulation `uvw2opq` (centerline model
    // + coordinate conversion). Each simulation is independent, so we compute them all first
    // — in parallel when `num_threads > 1`.
    let num_threads = optimize_cfgs.num_threads.max(1);
    let compute_opqs_srts = |list_idx: usize| -> (Vec<[Real; 3]>, Vec<[Real; 3]>) {
        let uvws = &list_uvws[list_idx];
        let xyzs = &list_xyzs[list_idx];
        let centerline_params = list_centerline_params[list_idx];
        let (opqs, _xzcs, srts, _alphas) = uvw2opq(uvws, xyzs, centerline_params, centerline_cfgs);
        (opqs, srts)
    };

    // Single-threaded path: one accumulation over all simulations in order — bit-for-bit
    // identical to the original pre-parallelization implementation.
    if num_threads <= 1 {
        let per_sim: Vec<(Vec<[Real; 3]>, Vec<[Real; 3]>)> =
            (0..n).map(compute_opqs_srts).collect();
        return accumulate_grid(0..n, &per_sim, list_centerline_params, list_drone_indices, n_drones, grid_cfgs);
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("failed to build thread pool");

    // Phase 1: per-simulation `uvw2opq` in parallel.
    let per_sim: Vec<(Vec<[Real; 3]>, Vec<[Real; 3]>)> =
        pool.install(|| (0..n).into_par_iter().map(compute_opqs_srts).collect());

    // Phase 2: each thread accumulates a contiguous chunk of simulations into its own
    // partial grid (no shared state), then the partials are merged with a count-weighted
    // average. Splitting the running-mean accumulation across threads means the result is
    // not bit-for-bit identical to the single-threaded path (floating-point addition is not
    // associative), but the difference is at the level of the last few ULPs.
    let chunk_size = (n + num_threads - 1) / num_threads;
    let partials: Vec<(GridCrossflow, GridOpq, GridCount, GridDroneCrossflowCount)> = pool.install(|| {
        (0..num_threads)
            .into_par_iter()
            .map(|t| {
                let lo = (t * chunk_size).min(n);
                let hi = (lo + chunk_size).min(n);
                accumulate_grid(lo..hi, &per_sim, list_centerline_params, list_drone_indices, n_drones, grid_cfgs)
            })
            .collect()
    });

    merge_grids(partials, grid_cfgs, n_drones)
}

/// Fit a polynomial of given order to data points (x, y) via SVD-based least squares.
/// Returns coefficients `[c_0, c_1, ..., c_order]` such that
/// `y ≈ c_0 + c_1*x + c_2*x^2 + ... + c_order*x^order`.
/// Returns `None` if the system is underdetermined or the SVD solve fails.
fn poly_fit(x: &[Real], y: &[Real], order: usize) -> Option<Vec<Real>> {
    let n = x.len();
    let m = order + 1;

    if n < m {
        return None;
    }

    // Build Vandermonde matrix V[i,j] = x[i]^j
    let v = DMatrix::from_fn(n, m, |i, j| x[i].powi(j as i32));
    let y_vec = DVector::from_column_slice(y);

    let coeffs = v.svd(true, true).solve(&y_vec, 1e-14).ok()?;
    Some(coeffs.data.as_vec().clone())
}

/// Fit the velocity model parameters for a single grid cell.
/// Returns a `Vec` of length `3 * (poly_order + 1)` laid out as `[o..., p..., q...]`.
/// Cells that do not meet the sampling requirements yield an all-`NaN` vector, matching
/// the "skip" behaviour of the original sequential loop.
fn fit_grid_cell(
    crossflows: &[Real],
    o_vals: &[Real],
    p_vals: &[Real],
    q_vals: &[Real],
    drone_crossflow_counts: &[Vec<(Real, usize)>],
    optimize_cfgs: &OptimizeConfigs,
    poly_order: usize,
) -> Vec<Real> {
    let num_coeffs = poly_order + 1;
    let params_len = 3 * num_coeffs;
    let mut params = vec![Real::NAN; params_len];

    // A drone qualifies if it individually has at least `min_num_crossflows` crossflow speeds
    // each backed by at least `min_samples_per_crossflow` samples. The cell is fitted only when
    // at least `min_num_drones` drones qualify — this ensures no single drone can drive the
    // polynomial fit by monopolising certain crossflow speeds.
    let qualifying_drones = drone_crossflow_counts.iter().filter(|wc| {
        wc.iter()
            .filter(|(_, c)| *c >= optimize_cfgs.min_samples_per_crossflow)
            .count()
            >= optimize_cfgs.min_num_crossflows
    }).count();
    if qualifying_drones < optimize_cfgs.min_num_drones {
        return params;
    }

    let o_coeffs = poly_fit(crossflows, o_vals, poly_order);
    let p_coeffs = poly_fit(crossflows, p_vals, poly_order);
    let q_coeffs = poly_fit(crossflows, q_vals, poly_order);

    if let (Some(oc), Some(pc), Some(qc)) = (o_coeffs, p_coeffs, q_coeffs) {
        for k in 0..num_coeffs {
            params[k] = oc[k];
            params[num_coeffs + k] = pc[k];
            params[2 * num_coeffs + k] = qc[k];
        }
    }

    params
}

/// Fit the polynomial coefficients for every grid cell from the gridded data.
/// Cells are fitted sequentially; this is cheap relative to the centerline conversion
/// done in `convert_and_grid_data`, which is where the parallelism lives.
fn fit_opqs_params(
    data_crossflow: &[Vec<Vec<Vec<Real>>>],
    data_opq: &[Vec<Vec<(Vec<Real>, Vec<Real>, Vec<Real>)>>],
    data_drone_crossflow_count: &[Vec<Vec<Vec<Vec<(Real, usize)>>>>],
    grid_cfgs: GridConfigs,
    optimize_cfgs: OptimizeConfigs,
    poly_order: usize,
) -> Vec<Vec<Real>> {
    let grid_len = grid_cfgs.s_num * grid_cfgs.r_num * grid_cfgs.t_num;
    let grid_stride_rt = grid_cfgs.r_num * grid_cfgs.t_num;
    let grid_stride_t = grid_cfgs.t_num;

    (0..grid_len)
        .map(|idx| {
            let s_idx = idx / grid_stride_rt;
            let rem = idx % grid_stride_rt;
            let r_idx = rem / grid_stride_t;
            let t_idx = rem % grid_stride_t;

            let crossflows = &data_crossflow[s_idx][r_idx][t_idx];
            let (o_vals, p_vals, q_vals) = &data_opq[s_idx][r_idx][t_idx];
            let drone_crossflow_counts = &data_drone_crossflow_count[s_idx][r_idx][t_idx];
            fit_grid_cell(crossflows, o_vals, p_vals, q_vals, drone_crossflow_counts, &optimize_cfgs, poly_order)
        })
        .collect()
}




/// Extrapolate parameters into grid cells that have no fit (all-NaN parameters).
/// Proceed as follows:
/// - For every cell whose parameters are not NaN, do nothing.
/// - For every cell whose parameters are NaN, expand outward in shells (the surrounding cells,
///   then the next shell out, ..., cropped at the grid borders) until a shell contains at least
///   one *originally-fitted* cell. Among the fitted cells of that shell, pick the source `c`
///   closest to the current cell (s_i, r_i, t_i) and extrapolate it as follows;
///     omega_i = omega_c * exp(- ( (s_i - s_c)² + (r_i - r_c)² + (t_i - t_c)² ) / sigma² )
///     where i is the current cell, c is the chosen source cell, and sigma is a hyperparameter
///     that controls the decay of the extrapolation.
/// Cells filled by extrapolation are never used as sources (no compounding), so the result is
/// independent of processing order. A grid with no fitted cell at all is left unchanged.
pub fn extrapolate_params(
    params: &mut [Vec<Real>],
    srts_grid: &[[Real; 3]],
    grid_cfgs: GridConfigs,
    optimize_cfgs: &OptimizeConfigs,
) {
    let s_num = grid_cfgs.s_num;
    let r_num = grid_cfgs.r_num;
    let t_num = grid_cfgs.t_num;
    if s_num == 0 || r_num == 0 || t_num == 0 {
        return;
    }

    let Some(sigma) = optimize_cfgs.extrapolation_sigma else { return; };
    let inv_sigma2 = 1.0 / (sigma * sigma);

    let stride_rt = r_num * t_num;
    let stride_t = t_num;

    // Snapshot of the originally-fitted parameters. Only these cells are used as sources; cells
    // filled by extrapolation are written to `params` but never feed later searches (no
    // compounding). Because every cell's result depends only on this immutable snapshot, the
    // order of processing does not matter.
    let source: Vec<Vec<Real>> = params.to_vec();

    for fi in 0..params.len() {
        if is_filled(&source[fi]) {
            continue;
        }
        let si = fi / stride_rt;
        let rem = fi % stride_rt;
        let ri = rem / stride_t;
        let ti = rem % stride_t;

        if let Some((ci, d2)) =
            nearest_filled_cell(&source, srts_grid, si, ri, ti, s_num, r_num, t_num)
        {
            let factor = (-d2 * inv_sigma2).exp();
            let src = source[ci].clone();
            params[fi] = src.iter().map(|&v| v * factor).collect();
        }
        // No fitted cell anywhere in the grid: leave this cell NaN.
    }
}

/// Squared Euclidean distance between two srt coordinates.
fn srt_dist2(a: &[Real; 3], b: &[Real; 3]) -> Real {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Whether a cell has a valid value (all parameters finite, i.e. not NaN).
fn is_filled(cell: &[Real]) -> bool {
    cell.iter().all(|v| v.is_finite())
}

/// Find the extrapolation source for the NaN cell `(si, ri, ti)`. The search expands outward in
/// Chebyshev index shells (radius 1 = the surrounding cells, then radius 2, ..., cropped at the
/// grid borders) and stops at the first shell that contains at least one filled (all-finite) cell
/// in `params`. Among the filled cells of that shell, the one closest to the target cell
/// `(si, ri, ti)` in srt Euclidean distance is returned, together with that squared distance (used
/// for the Gaussian decay). Returns `None` if `params` has no filled cell.
fn nearest_filled_cell(
    params: &[Vec<Real>],
    srts_grid: &[[Real; 3]],
    si: usize,
    ri: usize,
    ti: usize,
    s_num: usize,
    r_num: usize,
    t_num: usize,
) -> Option<(usize, Real)> {
    let stride_rt = r_num * t_num;
    let stride_t = t_num;
    let target = srts_grid[si * stride_rt + ri * stride_t + ti];

    // Among the filled cells on the current shell, keep the one closest to the target cell.
    let consider = |s: isize, r: isize, t: isize, best: &mut Option<(usize, Real)>| {
        if s < 0 || r < 0 || t < 0 {
            return;
        }
        let (s, r, t) = (s as usize, r as usize, t as usize);
        if s >= s_num || r >= r_num || t >= t_num {
            return;
        }
        let fi = s * stride_rt + r * stride_t + t;
        if is_filled(&params[fi]) {
            let d2 = srt_dist2(&srts_grid[fi], &target);
            if best.map_or(true, |(_, bd2)| d2 < bd2) {
                *best = Some((fi, d2));
            }
        }
    };

    let (si, ri, ti) = (si as isize, ri as isize, ti as isize);
    let max_radius = s_num.max(r_num).max(t_num) as isize;

    for radius in 1..=max_radius {
        let mut best: Option<(usize, Real)> = None;

        // Visit only the cells on the Chebyshev shell of this radius (the surface of the index
        // cube), split into three pairs of opposite faces so each cell is seen once. Out-of-range
        // offsets are dropped by `consider`, cropping the shell at the grid borders.
        for &ds in &[-radius, radius] {
            for dr in -radius..=radius {
                for dt in -radius..=radius {
                    consider(si + ds, ri + dr, ti + dt, &mut best);
                }
            }
        }
        for &dr in &[-radius, radius] {
            for ds in -(radius - 1)..=(radius - 1) {
                for dt in -radius..=radius {
                    consider(si + ds, ri + dr, ti + dt, &mut best);
                }
            }
        }
        for &dt in &[-radius, radius] {
            for ds in -(radius - 1)..=(radius - 1) {
                for dr in -(radius - 1)..=(radius - 1) {
                    consider(si + ds, ri + dr, ti + dt, &mut best);
                }
            }
        }

        // First shell with any filled cell wins; `best` already holds the target-closest of them.
        if let Some(found) = best {
            return Some(found);
        }
    }

    None
}


/// Learn the velocity model parameters (polynomial coefficients for o, p, q).
pub fn optimize_velocity_params(
    list_uvws: Vec<Vec<[Real; 3]>>,
    list_xyzs: Vec<Vec<[Real; 3]>>,
    list_centerline_params: Vec<CenterlineParams>,
    list_drone_indices: Vec<usize>,
    centerline_cfgs: CenterlineConfigs,
    grid_cfgs: GridConfigs,
    optimize_cfgs: OptimizeConfigs,
    velocity_cfgs: VelocityConfigs,
) -> VelocityParams {
    let n_drones = list_drone_indices.iter().copied().max().map_or(0, |m| m + 1);
    let (data_crossflow, data_opq, _data_count, data_drone_crossflow_count) = convert_and_grid_data(
        &list_uvws,
        &list_xyzs,
        &list_centerline_params,
        &list_drone_indices,
        n_drones,
        centerline_cfgs,
        grid_cfgs,
        optimize_cfgs,
    );

    let mut opqs_params = fit_opqs_params(
        &data_crossflow,
        &data_opq,
        &data_drone_crossflow_count,
        grid_cfgs,
        optimize_cfgs,
        velocity_cfgs.poly_order,
    );

    let srts_grid = get_srts(grid_cfgs);
    extrapolate_params(&mut opqs_params, &srts_grid, grid_cfgs, &optimize_cfgs);

    VelocityParams {
        srts: srts_grid,
        opqs_params,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_1x1xt(t_num: usize) -> GridConfigs {
        // Only s_num/r_num/t_num are used by `fit_opqs_params`; the ranges are arbitrary.
        GridConfigs {
            s_num: 1,
            s_min: 0.0,
            s_max: 1.0,
            r_num: 1,
            r_min: 0.0,
            r_max: 1.0,
            t_num,
            t_min: 0.0,
            t_max: 1.0,
        }
    }

    /// Build synthetic gridded data with two cells:
    /// - cell 0: 6 wind speeds with linear o/p/q, enough to fit.
    /// - cell 1: empty (should yield all-NaN params).
    fn synthetic_data() -> (
        Vec<Real>, // winds (returned so tests can build drone_wind_counts)
        Vec<Vec<Vec<Vec<Real>>>>,
        Vec<Vec<Vec<(Vec<Real>, Vec<Real>, Vec<Real>)>>>,
    ) {
        let crossflows = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let o_vals: Vec<Real> = crossflows.iter().map(|w| 2.0 * w + 1.0).collect();
        let p_vals: Vec<Real> = crossflows.iter().map(|w| -3.0 * w + 0.5).collect();
        let q_vals: Vec<Real> = crossflows.iter().map(|w| 0.25 * w - 2.0).collect();

        let data_crossflow = vec![vec![vec![crossflows.clone(), Vec::new()]]];
        let data_opq = vec![vec![vec![
            (o_vals, p_vals, q_vals),
            (Vec::new(), Vec::new(), Vec::new()),
        ]]];
        (crossflows, data_crossflow, data_opq)
    }

    fn cfgs() -> OptimizeConfigs {
        OptimizeConfigs {
            min_num_crossflows: 6,
            min_samples_per_crossflow: 1,
            min_num_drones: 1,
            num_threads: 1,
            extrapolation_sigma: None,
        }
    }

    #[test]
    fn fit_values_and_skip_behaviour() {
        let (crossflows, data_crossflow, data_opq) = synthetic_data();
        let grid_cfgs = grid_1x1xt(2);
        let optimize_cfgs = cfgs();
        let poly_order = 1;

        // Two cells: cell 0 has drone 0 contributing all 6 crossflows with 1 sample each;
        // cell 1 is empty (drone 0 has no data).
        // drone_crossflow_count[s][r][t][drone_idx] = Vec<(crossflow, count)>
        let drone_crossflow_counts: Vec<Vec<Vec<Vec<Vec<(Real, usize)>>>>> = vec![vec![vec![
            vec![crossflows.iter().map(|&w| (w, 1usize)).collect()], // cell 0, drone 0
            vec![vec![]],                                        // cell 1, drone 0
        ]]];
        let params = fit_opqs_params(&data_crossflow, &data_opq, &drone_crossflow_counts, grid_cfgs, optimize_cfgs, poly_order);

        // Cell 0: linear fit -> [o0, o1, p0, p1, q0, q1].
        let cell0 = &params[0];
        let tol = 1e-4;   // f32
        assert!((cell0[0] - 1.0).abs() < tol); // o intercept
        assert!((cell0[1] - 2.0).abs() < tol); // o slope
        assert!((cell0[2] - 0.5).abs() < tol); // p intercept
        assert!((cell0[3] - (-3.0)).abs() < tol); // p slope
        assert!((cell0[4] - (-2.0)).abs() < tol); // q intercept
        assert!((cell0[5] - 0.25).abs() < tol); // q slope

        // Cell 1: empty -> all NaN.
        assert!(params[1].iter().all(|v| v.is_nan()));
    }

    fn grid_2x2x2() -> GridConfigs {
        GridConfigs {
            s_num: 2,
            s_min: 0.0,
            s_max: 1.0,
            r_num: 2,
            r_min: 0.5,
            r_max: 1.5,
            t_num: 2,
            t_min: 0.0,
            t_max: 1.0,
        }
    }

    fn cp(crossflow: Real) -> CenterlineParams {
        CenterlineParams {
            a: 1.0,
            b: 1.0,
            a_inv: 1.0,
            b_inv: 1.0,
            c: 1.0,
            length_scale: 1.0,
            crossflow: crossflow,
            induced_vel: 0.0,
        }
    }

    /// The chunked-and-merged accumulation (Option A) must reproduce the sequential
    /// single-pass running means up to floating-point round-off. Points are placed exactly
    /// on grid-cell centers so they land deterministically and pass the distance threshold.
    #[test]
    fn merged_grid_matches_sequential() {
        let grid_cfgs = grid_2x2x2();
        let srts_grid = get_srts(grid_cfgs);
        let c0 = srts_grid[0]; // cell (0,0,0)
        let c7 = srts_grid[7]; // cell (1,1,1)

        // (crossflow, [(cell_center, [o, p, q]), ...]) per simulation.
        let sims: Vec<(Real, Vec<([Real; 3], [Real; 3])>)> = vec![
            (1.0, vec![(c0, [1.0, 1.0, 1.0]), (c0, [3.0, 3.0, 3.0])]),
            (1.0, vec![(c0, [5.0, 5.0, 5.0])]),
            (2.0, vec![(c7, [10.0, 20.0, 30.0])]),
            (1.0, vec![(c0, [7.0, 7.0, 7.0]), (c7, [2.0, 2.0, 2.0])]),
            (2.0, vec![(c7, [12.0, 22.0, 32.0])]),
            (1.0, vec![(c0, [9.0, 9.0, 9.0])]),
        ];

        let mut per_sim: Vec<(Vec<[Real; 3]>, Vec<[Real; 3]>)> = Vec::new();
        let mut params: Vec<CenterlineParams> = Vec::new();
        for (crossflow, pts) in &sims {
            let opqs = pts.iter().map(|(_, opq)| *opq).collect();
            let srts = pts.iter().map(|(srt, _)| *srt).collect();
            per_sim.push((opqs, srts));
            params.push(cp(*crossflow));
        }

        let n = per_sim.len();
        // All simulations from drone 0 for this test.
        let drone_indices: Vec<usize> = vec![0; n];
        let n_drones = 1usize;

        // Sequential reference.
        let (rw, ro, _rc, _rd) =
            accumulate_grid(0..n, &per_sim, &params, &drone_indices, n_drones, grid_cfgs);

        // Chunked + merged (mirrors the production num_threads > 1 path).
        let num_chunks = 3;
        let chunk_size = (n + num_chunks - 1) / num_chunks;
        let partials: Vec<_> = (0..num_chunks)
            .map(|t| {
                let lo = (t * chunk_size).min(n);
                let hi = (lo + chunk_size).min(n);
                accumulate_grid(lo..hi, &per_sim, &params, &drone_indices, n_drones, grid_cfgs)
            })
            .collect();
        let (mw, mo, _mc, _md) = merge_grids(partials, grid_cfgs, n_drones);

        // Compare per cell, matching by crossflow (merge may order crossflows differently).
        let tol = 1e-12;
        for s in 0..grid_cfgs.s_num {
            for r in 0..grid_cfgs.r_num {
                for t in 0..grid_cfgs.t_num {
                    assert_eq!(rw[s][r][t].len(), mw[s][r][t].len(), "crossflow count differs");
                    for (i, &crossflow) in rw[s][r][t].iter().enumerate() {
                        let j = mw[s][r][t]
                            .iter()
                            .position(|&x| x == crossflow)
                            .expect("crossflow missing in merged grid");
                        let pairs = [
                            (ro[s][r][t].0[i], mo[s][r][t].0[j]),
                            (ro[s][r][t].1[i], mo[s][r][t].1[j]),
                            (ro[s][r][t].2[i], mo[s][r][t].2[j]),
                        ];
                        for (rv, mv) in pairs {
                            assert!(
                                (rv - mv).abs() <= tol,
                                "merged mean {mv} differs from sequential {rv} (> {tol})"
                            );
                        }
                    }
                }
            }
        }

        // Sanity: cell 0 at crossflow 1.0 should be the mean of o = {1,3,5,7,9} = 5.0.
        let i = rw[0][0][0].iter().position(|&x| x == 1.0).unwrap();
        assert!((ro[0][0][0].0[i] - 5.0).abs() < 1e-12);
    }

    fn extrap_cfgs(sigma: Real) -> OptimizeConfigs {
        OptimizeConfigs {
            min_num_crossflows: 1,
            min_samples_per_crossflow: 1,
            min_num_drones: 1,
            num_threads: 1,
            extrapolation_sigma: Some(sigma),
        }
    }

    /// Extrapolation along a single s-line: each NaN cell is filled from the nearest *originally*
    /// fitted cell (extrapolated cells are not reused), so the decay is `exp(-d²/sigma²)` measured
    /// from that original fit — it does not compound.
    #[test]
    fn extrapolate_decays_along_line() {
        let grid_cfgs = GridConfigs {
            s_num: 3, s_min: 0.0, s_max: 2.0,
            r_num: 1, r_min: 0.0, r_max: 0.0,
            t_num: 1, t_min: 0.0, t_max: 0.0,
        };
        // Hand-built finite coords (get_srts yields NaN when a num == 1).
        let srts_grid = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let mut params = vec![vec![2.0, 4.0], vec![Real::NAN; 2], vec![Real::NAN; 2]];

        extrapolate_params(&mut params, &srts_grid, grid_cfgs, &extrap_cfgs(1.0));

        // Only cell 0 is an original fit, so both NaN cells decay from it: exp(-1²) and exp(-2²).
        let e1 = (-(1.0 as Real)).exp(); // d² = 1
        let e4 = (-(4.0 as Real)).exp(); // d² = 4
        let tol = 1e-12;
        assert!((params[0][0] - 2.0).abs() < tol && (params[0][1] - 4.0).abs() < tol);
        assert!((params[1][0] - 2.0 * e1).abs() < tol && (params[1][1] - 4.0 * e1).abs() < tol);
        assert!((params[2][0] - 2.0 * e4).abs() < tol && (params[2][1] - 4.0 * e4).abs() < tol);
    }

    /// 2-D extrapolation from a single fitted corner. Every NaN cell decays from that one original
    /// fit by `exp(-d²/sigma²)` where d² is the squared srt distance to it.
    #[test]
    fn extrapolate_picks_nearest_filled() {
        let grid_cfgs = GridConfigs {
            s_num: 3, s_min: 0.0, s_max: 2.0,
            r_num: 3, r_min: 0.0, r_max: 2.0,
            t_num: 1, t_min: 0.0, t_max: 0.0,
        };
        let flat = |s: usize, r: usize| s * 3 + r; // t_num == 1 -> stride_t = 1, stride_rt = 3
        let mut srts_grid = vec![[0.0; 3]; 9];
        for s in 0..3 {
            for r in 0..3 {
                srts_grid[flat(s, r)] = [s as Real, r as Real, 0.0];
            }
        }

        let base = 10.0;
        let mut params = vec![vec![Real::NAN; 1]; 9];
        params[flat(0, 0)] = vec![base];

        extrapolate_params(&mut params, &srts_grid, grid_cfgs, &extrap_cfgs(1.0));

        let tol = 1e-12;
        let expect = |d2: i32| base * (-(d2 as Real)).exp(); // sigma = 1 -> exp(-d²)
        assert!((params[flat(1, 0)][0] - expect(1)).abs() < tol);
        assert!((params[flat(0, 1)][0] - expect(1)).abs() < tol);
        assert!((params[flat(1, 1)][0] - expect(2)).abs() < tol);
        assert!((params[flat(2, 0)][0] - expect(4)).abs() < tol);
        assert!((params[flat(2, 1)][0] - expect(5)).abs() < tol);
        assert!((params[flat(2, 2)][0] - expect(8)).abs() < tol);
        // Every cell is filled after extrapolation.
        assert!(params.iter().all(|c| c.iter().all(|v| v.is_finite())));
    }

    /// When the nearest non-empty shell holds several fitted cells, the one closest to the target
    /// cell is chosen as the source.
    #[test]
    fn extrapolate_picks_target_closest_in_shell() {
        let grid_cfgs = GridConfigs {
            s_num: 3, s_min: 0.0, s_max: 2.0,
            r_num: 3, r_min: 0.0, r_max: 2.0,
            t_num: 1, t_min: 0.0, t_max: 0.0,
        };
        let flat = |s: usize, r: usize| s * 3 + r; // t_num == 1 -> stride_t = 1, stride_rt = 3
        let mut srts_grid = vec![[0.0; 3]; 9];
        for s in 0..3 {
            for r in 0..3 {
                srts_grid[flat(s, r)] = [s as Real, r as Real, 0.0];
            }
        }

        // Two fits, both on the radius-1 shell around target (0, 1): (0, 0) at distance 1 and
        // (1, 2) at distance sqrt(2). The target-closest one, (0, 0), is chosen.
        let mut params = vec![vec![Real::NAN; 1]; 9];
        params[flat(0, 0)] = vec![10.0];
        params[flat(1, 2)] = vec![100.0];

        extrapolate_params(&mut params, &srts_grid, grid_cfgs, &extrap_cfgs(1.0));

        let tol = 1e-12;
        // Target (0, 1) -> source (0, 0) at d² = 1 -> 10 * exp(-1).
        assert!((params[flat(0, 1)][0] - 10.0 * (-(1.0 as Real)).exp()).abs() < tol);
    }

    /// `min_num_crossflows` gates on the number of distinct crossflows; `min_samples_per_crossflow`
    /// gates on the per-crossflow sample counts.
    #[test]
    fn crossflow_and_sample_gates() {
        let crossflows: Vec<Real> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let o: Vec<Real> = crossflows.iter().map(|w| 2.0 * w + 1.0).collect();
        let cfg = |min_num: usize, min_samples: usize, min_drones: usize| OptimizeConfigs {
            min_num_crossflows: min_num,
            min_samples_per_crossflow: min_samples,
            min_num_drones: min_drones,
            num_threads: 1,
            extrapolation_sigma: None,
        };

        // Six crossflows: five with 3 samples each, one with 1 sample.
        // drone_crossflow_counts[drone_idx] = Vec<(crossflow, count)>
        // one_drone: drone 0 has 5 crossflows with 3 samples and 1 crossflow with 1 sample.
        let one_drone_wc: Vec<Vec<(Real, usize)>> = vec![
            crossflows.iter().zip([3,3,3,3,3,1]).map(|(&w, c)| (w, c)).collect(),
        ];
        // two_drones: both drones each have all 6 crossflows with >= 1 sample.
        let two_drones_wc: Vec<Vec<(Real, usize)>> = vec![
            crossflows.iter().zip([3,3,3,3,3,1]).map(|(&w, c)| (w, c)).collect(),
            crossflows.iter().zip([2,2,2,2,2,2]).map(|(&w, c)| (w, c)).collect(),
        ];
        // one_of_two: drone 0 qualifies, drone 1 has no data.
        let one_of_two_wc: Vec<Vec<(Real, usize)>> = vec![
            crossflows.iter().zip([3,3,3,3,3,1]).map(|(&w, c)| (w, c)).collect(),
            vec![],
        ];

        // min_samples_per_crossflow = 1 -> drone 0 qualifies -> fits.
        assert!(fit_grid_cell(&crossflows, &o, &o, &o, &one_drone_wc, &cfg(6, 1, 1), 1)
            .iter().all(|v| v.is_finite()));

        // min_samples_per_crossflow = 2 -> the single-sample crossflow disqualifies drone 0 -> all NaN.
        assert!(fit_grid_cell(&crossflows, &o, &o, &o, &one_drone_wc, &cfg(6, 2, 1), 1)
            .iter().all(|v| v.is_nan()));

        // Only five distinct crossflows for drone 0 -> drone doesn't qualify -> all NaN.
        let crossflows5: Vec<Real> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let o5: Vec<Real> = crossflows5.iter().map(|w| 2.0 * w + 1.0).collect();
        let one_drone_5w: Vec<Vec<(Real, usize)>> = vec![
            crossflows5.iter().map(|&w| (w, 3usize)).collect(),
        ];
        assert!(fit_grid_cell(&crossflows5, &o5, &o5, &o5, &one_drone_5w, &cfg(6, 1, 1), 1)
            .iter().all(|v| v.is_nan()));

        // Only one drone qualifies but min_num_drones = 2 -> all NaN.
        assert!(fit_grid_cell(&crossflows, &o, &o, &o, &one_of_two_wc, &cfg(6, 1, 2), 1)
            .iter().all(|v| v.is_nan()));

        // Two drones qualify, min_num_drones = 2 -> fits.
        assert!(fit_grid_cell(&crossflows, &o, &o, &o, &two_drones_wc, &cfg(6, 1, 2), 1)
            .iter().all(|v| v.is_finite()));
    }
}
