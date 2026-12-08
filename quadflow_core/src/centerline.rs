use crate::real::Real;



/// Structure containing configuration parameters for the centerline model.
/// # Fields
/// - `num_samples`: Number of samples to use for centerline generation and arclength computation (dimensionless).
/// - `min_zc`: Minimum vertical coordinate for arclength computation (meters).
/// - `local_search_region`: If x < 0, there may exist two local minima. The first local minimum is found via gradient descent
///    starting at the initial guess. Then, the local maximum between the two local minima is searched within a maximum search span 
///    defined by `local_search_region` (from the initial guess and the first local minimum outwards in both directions).
///    If a local maximum is found, the second local minimum is searched starting from the local maximum.
/// - `local_search_step_size`: Size of each step in the search for the local minima/maxima when doing gradient descents/ascents (dimensionless).
///    The step size must be a power of step devider!
/// - `local_search_step_devider`: Factor by which to reduce the step size in each iteration of the coarse-to-fine search for the local minima/maxima (dimensionless).
#[derive(Clone, Copy)]
pub struct CenterlineConfigs {
    pub num_samples: u32,
    pub min_zc: Real,
    pub local_search_region: usize,
    pub local_search_step_size: usize,
    pub local_search_step_devider: usize,
}

/// Structure containing parameters for the centerline model.
/// # Fields
/// - `a`: Power-law coefficient (dimensionless).
/// - `b`: Power-law exponent (dimensionless).
/// - `a_inv`: Inverse of the power-law coefficient (dimensionless).
/// - `b_inv`: Inverse of the power-law exponent (dimensionless).
/// - `c`: Scaling coefficient for the centerline model (dimensionless).
/// - `length_scale`: Reference length scale, e.g., diagonal motor-to-motor distance (meters).
/// - `crossflow`: Crossflow velocity (meters per second).
/// - `induced_vel`: Induced velocity at the jet exit (meters per second).
/// - `neg_idxs_init`: Optional vector of initial indices for negative zc values to warm-start the search in `neg_table_index` (dimensionless).
#[derive(Clone, Copy)]
pub struct CenterlineParams {
    pub a: Real,
    pub b: Real,
    pub a_inv: Real,
    pub b_inv: Real,
    pub c: Real,
    pub length_scale: Real,
    pub crossflow: Real,
    pub induced_vel: Real,
}

/// Structure containing pre-computed indices for the centerline model to speed up the search for the closest point on the centerline.
/// # Fields
/// - `idxs`: Optional vector of indices corresponding to the closest point in the centerline table.
/// - `use_idxs_as_init`: Boolean indicating whether to use the indices as initial guesses for the search.
#[derive(Clone)]
pub struct TableIndices {
    pub idxs: Vec<usize>,
    pub use_idxs_as_init: bool,
}

const MIN_CROSSFLOW: Real = 1e-5;

/// Scaling factor for the centerline model based on the power law function.
/// # Parameters
/// - `params`: Parameter structure containing the power-law coefficients and exponents, as well as the reference length scale and velocity scales.
/// # Returns
/// - `scale`: Scaling factor for the centerline, e.g., reference length scale (meters).
pub fn scale(params: CenterlineParams) -> Real {
    let crossflow = params.crossflow.max(MIN_CROSSFLOW);
    (params.induced_vel / crossflow).powf(params.c)
}

/// Inverse of the centerline function to compute xc from zc.
/// # Parameters
/// - zc: Coordinates in vertical direction, e.g., upwards direction (meters).
/// - scale: Scaling factor
/// - params: Parameter structure containing the power-law coefficients and exponents.
/// # Returns
/// - xc: Coordinates in horizontal direction, e.g., oposite to crosswind (meters).
pub fn neg_xc(zc: Real, scale: Real, params: CenterlineParams) -> Real {
    // -scale * (-zc * params.a_inv / scale).powf(params.b_inv)
    - (-zc * params.a_inv / scale).powf(params.b_inv)
}

/// Derivative of the inverse centerline function with respect to zc.
/// # Parameters
/// - zc: Coordinates in vertical direction, e.g., upwards direction (meters).
/// - scale: Scaling factor
/// - params: Parameter structure containing the power-law coefficients and exponents.
/// # Returns
/// - dxc_dzc: Derivative of xc with respect to zc (dimensionless).
fn neg_dxc_dzc(zc: Real, scale: Real, params: CenterlineParams) -> Real {
    // params.a_inv * params.b_inv * (-zc * params.a_inv / scale).powf(params.b_inv - 1.0)
    (params.a_inv * params.b_inv / scale) * (-zc * params.a_inv / scale).powf(params.b_inv - 1.0)
}

// /// Generate a series of points along the centerline based on the power law (excluding zc=0 point).
// /// # Parameters
// /// - zc_table: Vector of zc values along the centerline (meters).
// /// - params: Parameter structure containing the power-law coefficients and exponents.
// /// # Returns
// /// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
// pub fn neg_xzc_table(zc_table: &[Real], params: CenterlineParams) -> Vec<(Real, Real)> {
//     let scale = scale(params);

//     let mut xzc_table = Vec::with_capacity(zc_table.len());
//     for &zc in zc_table {
//         let xc = neg_xc(zc, scale, params);
//         xzc_table.push((xc, zc));
//     }

//     xzc_table
// }

/// Generate centerline tables for negative zc values, including (xc, zc) coordinates, arc-length, and jet inclination angle.
/// # Parameters
/// - `cfgs`: Configuration structure containing the number of samples and minimum zc value for arclength computation.
/// - `params`: Parameter structure containing the power-law coefficients and exponents, as well as the reference length scale and velocity scales.
/// # Returns
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// - `sc_table`: Vector of arc-length values corresponding to each centerline point (meters).
/// - `alphac_table`: Vector of jet inclination angles corresponding to each centerline point (radians).
fn neg_centerline_tables(
    cfgs: CenterlineConfigs,
    params: CenterlineParams,
) -> (Vec<(Real, Real)>, Vec<Real>, Vec<Real>) {
    let num_samples = cfgs.num_samples as usize;
    let step = cfgs.min_zc / cfgs.num_samples as Real;
    let scale = scale(params);

    let mut xzc_table = Vec::with_capacity(num_samples);
    let mut sc_table = Vec::with_capacity(num_samples);
    let mut alphac_table = Vec::with_capacity(num_samples);

    let mut zc_prev = 0.0;
    let mut integrand_prev = 1.0;
    let mut sc_prev = 0.0;

    for i in 0..cfgs.num_samples {
        let zc = (i + 1) as Real * step;
        let xc = neg_xc(zc, scale, params);
        let dxc_dzc = neg_dxc_dzc(zc, scale, params);
        let integrand_curr = (1.0 + dxc_dzc.powi(2)).sqrt();
        let trap = 0.5 * (integrand_prev + integrand_curr) * (zc - zc_prev);
        sc_prev += trap;

        xzc_table.push((xc, zc));
        sc_table.push(sc_prev);
        alphac_table.push(((1.0 as Real)).atan2(dxc_dzc));

        zc_prev = zc;
        integrand_prev = integrand_curr;
    }

    (xzc_table, sc_table, alphac_table)
}

/// Compute the squared distance from a given 3D point in space to a centerline point defined by (xc, zc) coordinates.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc`: Tuple of (xc, zc) coordinates of the centerline point corresponding to the input point in space (meters).
/// - `y2`: Pre-computed square of the y-coordinate of the point in space (meters squared).
/// # Returns
/// - `dist_squared`: Squared distance from the point in space to the centerline point
fn dist_squared(xyz: &(Real, Real, Real), xzc: &(Real, Real), y2: Real) -> Real {
    let dx = xyz.0 - xzc.0;
    let dz = xyz.2 - xzc.1;

    dx * dx + y2 + dz * dz
}


/// Search for the closest point on the centerline to a given 3D point in space by performing a full linear scan of the centerline table.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// # Returns
/// - `index`: Index of the closest point on the centerline in the centerline table (dimensionless).
fn neg_table_index_exhaustive(xyz: &(Real, Real, Real), xzc_table: &[(Real, Real)]) -> usize {
    let y2 = xyz.1 * xyz.1;

    let mut min_dist_sq = Real::INFINITY;
    let mut min_index = 0;
    for (i, (xc, zc)) in xzc_table.iter().enumerate() {

        let dist_sq = dist_squared(xyz, &(*xc, *zc), y2);
        if dist_sq < min_dist_sq {
            min_dist_sq = dist_sq;
            min_index = i;
        }
    }

    min_index
}

/// Use gradient descent to search for the closest point on the centerline to a given 3D point in space
/// Start from an initial index and walking left/right until the distance does not anymore decrease.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// - `y2`: Pre-computed square of the y-coordinate of the point in space (meters squared).
/// - `idx_init`: Initial index to start the search from.
/// - `lower_limit`: Lower limit for the search range.
/// - `upper_limit`: Upper limit for the search range.
/// - `step_size`: Size of each step in the search.
/// # Returns
/// - `min_idx`: Index of the closest point on the centerline in the centerline table (dimensionless).
/// - `min_dist_sq`: Squared distance from the point in space to the closest point on the centerline (meters squared).
fn gradient_descent(
    xyz: &(Real, Real, Real),
    xzc_table: &[(Real, Real)],
    y2: Real,
    idx_init: usize,
    lower_limit: usize,
    upper_limit: usize,
    step_size: usize,
) -> (usize, Real) {

    // Walk left in steps of step_size until distance increases.
    let mut min_idx = idx_init;
    let mut min_dist_sq = dist_squared(xyz, &xzc_table[min_idx], y2);

    let mut i = idx_init;
    while i >= lower_limit + step_size {
        i -= step_size;
        let dist_sq = dist_squared(xyz, &xzc_table[i], y2);
        if dist_sq < min_dist_sq {
            min_dist_sq = dist_sq;
            min_idx = i;
        } else { break; }
    }

    // If the search did not move left, walk right in steps of step_size.
    if min_idx == idx_init {
        let mut i = idx_init;
        while i + step_size <= upper_limit {
            i += step_size;
            let dist_sq = dist_squared(xyz, &xzc_table[i], y2);
            if dist_sq < min_dist_sq {
                min_dist_sq = dist_sq;
                min_idx = i;
            } else { break; }
        }
    }

    (min_idx, min_dist_sq)
}

/// Use gradient ascent to search for the furthest point on the centerline to a given 3D point in space
/// Start from an initial index and walking left/right until the distance does not anymore increase.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// - `y2`: Pre-computed square of the y-coordinate of the point in space (meters squared).
/// - `idx_init`: Initial index to start the search from.
/// - `lower_limit`: Lower limit for the search range.
/// - `upper_limit`: Upper limit for the search range.
/// - `step_size`: Size of each step in the search.
/// # Returns
/// - `max_idx`: Index of the furthest point on the centerline in the centerline table (dimensionless).
/// - `max_dist_sq`: Squared distance from the point in space to the furthest point on the centerline (meters squared).
fn gradient_ascent(
    xyz: &(Real, Real, Real),
    xzc_table: &[(Real, Real)],
    y2: Real,
    idx_init: usize,
    lower_limit: usize,
    upper_limit: usize,
    step_size: usize,
) -> (usize, Real) {
    let mut max_idx = idx_init;
    let mut max_dist_sq = dist_squared(xyz, &xzc_table[max_idx], y2);

    let mut i = idx_init;
    while i >= lower_limit + step_size {
        i -= step_size;
        let dist_sq = dist_squared(xyz, &xzc_table[i], y2);
        if dist_sq > max_dist_sq { 
            max_dist_sq = dist_sq; 
            max_idx = i; 
        } else { break; }
    }

    if max_idx == idx_init {
        let mut i = idx_init;
        while i + step_size <= upper_limit {
            i += step_size;
            let dist_sq = dist_squared(xyz, &xzc_table[i], y2);
            if dist_sq > max_dist_sq {
                max_dist_sq = dist_sq;
                max_idx = i;
            } else { break; }
        }
    }

    (max_idx, max_dist_sq)
}

/// Coarse-to-fine search for the closest point on the centerline to a given 3D point in space.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// - `y2`: Pre-computed square of the y-coordinate of the point in space (meters squared).
/// - `idx_init`: Initial index to start the search from.
/// - `lower_limit`: Lower limit for the search range.
/// - `upper_limit`: Upper limit for the search range.
/// - `step_size`: Size of each step in the search.
/// - `step_devider`: Factor by which to reduce the step size in each iteration of the coarse-to-fine search.
/// # Returns
/// - `min_idx`: Index of the closest point on the centerline in the centerline table (dimensionless).
/// - `min_dist_sq`: Squared distance from the point in space to the closest point on the centerline (meters squared).
fn gradient_descent_coarse_fine(
    xyz: &(Real, Real, Real),
    xzc_table: &[(Real, Real)],
    y2: Real,
    idx_init: usize,
    lower_limit: usize,
    upper_limit: usize,
    step_size: usize,
    step_devider: usize,
) -> (usize, Real) {

    // Coarse search
    let (min_idx, min_dist_sq) = gradient_descent(xyz, xzc_table, y2, idx_init, lower_limit, upper_limit, step_size);

    if step_size == 1 {
        return (min_idx, min_dist_sq);
    }

    // Fine search around the coarse minimum
    let fine_lower = min_idx.saturating_sub(step_size - 1).max(lower_limit);
    let fine_upper = (min_idx + step_size - 1).min(upper_limit);
    gradient_descent_coarse_fine(xyz, xzc_table, y2, min_idx, fine_lower, fine_upper, step_size / step_devider, step_devider)
}

/// Coarse-to-fine search for the furthest point on the centerline to a given 3D point in space.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// - `y2`: Pre-computed square of the y-coordinate of the point in space (meters squared).
/// - `idx_init`: Initial index to start the search from.
/// - `lower_limit`: Lower limit for the search range.
/// - `upper_limit`: Upper limit for the search range.
/// - `step_size`: Size of each step in the search.
/// - `step_devider`: Factor by which to reduce the step size in each iteration of the coarse-to-fine search.
/// # Returns
/// - `max_idx`: Index of the furthest point on the centerline in the centerline table (dimensionless).
/// - `max_dist_sq`: Squared distance from the point in space to the furthest point on the centerline (meters squared).
fn gradient_ascent_coarse_fine(
    xyz: &(Real, Real, Real),
    xzc_table: &[(Real, Real)],
    y2: Real,
    idx_init: usize,
    lower_limit: usize,
    upper_limit: usize,
    step_size: usize,
    step_devider: usize,
) -> (usize, Real) {

    // Coarse search
    let (max_idx, max_dist_sq) = gradient_ascent(xyz, xzc_table, y2, idx_init, lower_limit, upper_limit, step_size);

    if step_size == 1 {
        return (max_idx, max_dist_sq);
    }

    // Fine search around the coarse maximum
    let fine_lower = max_idx.saturating_sub(step_size - 1).max(lower_limit);
    let fine_upper = (max_idx + step_size - 1).min(upper_limit);
    gradient_ascent_coarse_fine(xyz, xzc_table, y2, max_idx, fine_lower, fine_upper, step_size / step_devider, step_devider)
}

/// Search for the closest point on the centerline to a given 3D point in space when there may exist two local minima (x < 0).
/// The first local minimum is found via gradient descent starting at the initial guess. Then, the local maximum between the two 
/// local minima is searched within a maximum search span. If a local maximum is found, the second local minimum is searched 
/// starting from the local maximum. Finally, the closest of the two minima is returned.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// - `idx_init`: Initial index to start the search from.
/// - `search_region`: Maximum span to search for the local maximum between the two minima.
/// - `step_size`: Size of each step in the search.
/// - `step_devider`: Factor by which to reduce the step size in each iteration of the coarse-to-fine search.
/// # Returns
/// - `index`: Index of the closest point on the centerline in the centerline table (dimensionless).
fn search_two_minima(
    xyz: &(Real, Real, Real), 
    xzc_table: &[(Real, Real)], 
    idx_init: usize,
    search_region: usize,
    step_size: usize,
    step_devider: usize,
) -> usize {
    let y2 = xyz.1 * xyz.1;
    let n = xzc_table.len();

    // Search for first local minimum from the initial guess
    let (first_min_idx, first_min_dist_sq) = gradient_descent_coarse_fine(xyz, xzc_table, y2, idx_init, 0, n - 1, step_size, step_devider);

    let (second_min_idx, second_min_dist_sq) = if first_min_idx > idx_init {

        // Search for a local maximum to the left of the initial guess
        let lower_lim = idx_init.saturating_sub(search_region);
        let upper_lim = idx_init.saturating_sub(1);
        let from_left = if upper_lim - lower_lim > 2 {
            let (max_idx, _) = gradient_ascent_coarse_fine(xyz, xzc_table, y2, upper_lim, lower_lim, upper_lim, step_size, step_devider);
            if max_idx != lower_lim && max_idx != upper_lim {
                Some(gradient_descent_coarse_fine(xyz, xzc_table, y2, max_idx.saturating_sub(step_size), 0, n - 1, step_size, step_devider))
            } else { None }
        } else { None };

        // Search for a local maximum to the right of the first local minimum
        let from_right = if from_left.is_none() {
            let lower_lim = (first_min_idx + 1).min(n - 1);
            let upper_lim = (first_min_idx + search_region).min(n - 1);
            if upper_lim - lower_lim > 2 {

                let (max_idx, _) = gradient_ascent_coarse_fine(xyz, xzc_table, y2, lower_lim, lower_lim, upper_lim, step_size, step_devider);
                if max_idx != lower_lim && max_idx != upper_lim {
                    Some(gradient_descent_coarse_fine(xyz, xzc_table, y2, (max_idx + step_size).min(n - 1), 0, n - 1, step_size, step_devider))
                } else { None }
            } else { None }
        } else { None };

        from_right.or(from_left).unwrap_or((first_min_idx, first_min_dist_sq))
    } else {

        // Search for a local maximum to the right of the initial guess
        let lower_lim = (idx_init + 1).min(n - 1);
        let upper_lim = (idx_init + search_region).min(n - 1);
        let from_right = if upper_lim - lower_lim > 2 {
            let (max_idx, _) = gradient_ascent_coarse_fine(xyz, xzc_table, y2, lower_lim, lower_lim, upper_lim, step_size, step_devider);
            if max_idx != lower_lim && max_idx != upper_lim {
                Some(gradient_descent_coarse_fine(xyz, xzc_table, y2, (max_idx + step_size).min(n - 1), 0, n - 1, step_size, step_devider))
            } else { None }
        } else { None };

        // Search for a local maximum to the left of the first local minimum
        let from_left = if from_right.is_none() {
            let lower_lim = first_min_idx.saturating_sub(search_region);
            let upper_lim = first_min_idx.saturating_sub(1);
            if upper_lim - lower_lim > 2 {
                let (max_idx, _) = gradient_ascent_coarse_fine(xyz, xzc_table, y2, upper_lim, lower_lim, upper_lim, step_size, step_devider);
                if max_idx != lower_lim && max_idx != upper_lim {
                    Some(gradient_descent_coarse_fine(xyz, xzc_table, y2, max_idx.saturating_sub(step_size), 0, n - 1, step_size, step_devider))
                } else { None }
            } else { None }
        } else { None };
        
        from_left.or(from_right).unwrap_or((first_min_idx, first_min_dist_sq))
    };

    if second_min_dist_sq < first_min_dist_sq {
        return second_min_idx;
    } else {
        return first_min_idx;
    }

}





/// Search for the closest point on the centerline to a given 3D point in space and return the corresponding index in the centerline table.
/// When `hint` is `Some(i)`, starts from index `i` and walks left/right, stopping in each direction once the distance increases
/// (unimodal assumption). Falls back to a full scan if the minimum is found at a boundary.
/// When `hint` is `None`, performs a full linear scan.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc_table`: Vector of centerline points as tuples of (xc, zc) coordinates (meters).
/// - `idx_init`: Optional starting index for the search, e.g. the closest index from the previous call to `centerline_model` for this point.
/// - `exhaustive_search`: Whether to perform an exhaustive search for the closest point on the centerline. 
//     If false, the search starts from `idx_init` if provided and walks left/right until the distance increases.
/// - `fallback_to_exhaustive_search_at_boundary`: Whether to fallback to exhaustive search if the minimum is found at a boundary.
/// # Returns
/// - `index`: Index of the closest point on the centerline in the centerline table (dimensionless).
fn neg_table_index(
    xyz: &(Real, Real, Real), 
    xzc_table: &[(Real, Real)], 
    idx_init: Option<usize>,
    local_search_region: usize,
    step_size: usize,
    step_devider: usize
) -> usize {

    // If x >= 0 and z >= 0, return the index of the first point in the table (closest to the origin).
    if xyz.0 >= 0.0 && xyz.2 >= 0.0 {
        return 0;
    }

    // If exhaustive search is enabled or no initial guess is provided, perform a full linear scan.
    if idx_init.is_none() {
        return neg_table_index_exhaustive(xyz, xzc_table);
    }

    // If x >= 0 and z < 0, there exists one global minimum -> walk downhill from the initial guess.
    // If the initial guess is not provided, start from 0.
    if xyz.0 >= 0.0 && xyz.2 < 0.0 {
        let y2 = xyz.1 * xyz.1;
        // let (min_idx, _) = gradient_descent(xyz, xzc_table, y2, idx_init.unwrap_or(0), 0, xzc_table.len() - 1);
        let (min_idx, _) = gradient_descent_coarse_fine(xyz, xzc_table, y2, idx_init.unwrap_or(0), 0, xzc_table.len() - 1, step_size, step_devider);
        return min_idx;
    }

    // return neg_table_index_exhaustive(xyz, xzc_table);

    // If x < 0, there exists one or two local minima -> search for the first minimum from the start of the table, 
    // then verify if ther exist a maximum in the neighbourhood, and if so search for the second minimum in the direction of the maximum. 
    // Return the closest of the two minima.
    return search_two_minima(xyz, xzc_table, idx_init.unwrap_or(0), local_search_region, step_size, step_devider);
}

/// Centerline model for positive zc values, which is simply a vertical line along the positive z-axis.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// # Returns
/// - `xzc`: Tuple of (xc, zc) coordinates of the centerline point corresponding to the input point in space (meters).
fn pos_centerline(xyz: &[Real; 3]) -> (Real, Real) {
    let xc = 0.0;
    let zc = xyz[2].max(0.0);
    (xc, zc)
}

/// Arc-length along the centerline for positive zc values, which is simply the z-coordinate of the point in space.
/// # Parameters
/// - `xzc`: Tuple of (xc, zc) coordinates of the centerline point (meters).
/// # Returns
/// - `s`: Arc-length along the centerline (meters).
fn pos_arclength(xzc: (Real, Real)) -> Real {
    xzc.1
}

/// Jet inclination angle for positive zc values.
/// # Returns
/// - `alpha`: Inclination angle of the jet (radians).
fn pos_alpha() -> Real {
    crate::real::consts::FRAC_PI_2
}

/// Signed perpendicular distance from the point in space to the centerline, measured in the
/// x-z plane perpendicular to the local centerline tangent (the bent-Cartesian `r` coordinate).
///
/// The unit tangent in the x-z plane is `T = (cos α, sin α)` and the in-plane unit normal is
/// `N = (sin α, -cos α)`. The offset of the point from its closest centerline point is
/// `(dx, dz)`; since that point is (approximately) the perpendicular foot, the offset lies
/// essentially along `N`, so `r = (dx, dz) · N = dx·sin α - dz·cos α`. The sign distinguishes
/// the two sides of the centerline within the x-z plane and is consistent with the `p`
/// velocity component (see `velocity::cartesian2curvilinear`).
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// - `xzc`: Tuple of (xc, zc) coordinates of the centerline point corresponding to the input point in space (meters).
/// - `alpha`: Local jet inclination angle of the centerline (radians).
/// # Returns
/// - `r`: Signed perpendicular distance in the x-z plane (meters).
fn radius(xyz: &(Real, Real, Real), xzc: (Real, Real), alpha: Real) -> Real {
    let dx = xyz.0 - xzc.0;
    let dz = xyz.2 - xzc.1;

    let (sin_alpha, cos_alpha) = alpha.sin_cos();
    dx * sin_alpha - dz * cos_alpha
}

/// Lateral (out-of-plane) coordinate of the point in space, i.e. the signed distance along the
/// y direction (the bent-Cartesian `t` coordinate). The centerline lies in the x-z plane
/// (y = 0), so this is simply the y-coordinate of the point.
/// # Parameters
/// - `xyz`: Tuple of (x, y, z) coordinates of the point in space (meters).
/// # Returns
/// - `t`: Signed distance in the y direction (meters).
fn lateral(xyz: &(Real, Real, Real)) -> Real {
    xyz.1
}

/// Forward model to compute the centerline coordinates and bent-Cartesian coordinates (arc-length,
/// signed in-plane perpendicular distance, lateral y distance) for a set of 3D points in space.
/// - `xyzs`: Vector of 3D points in space as arrays of (x, y, z) coordinates (meters).
/// - `params`: Parameter structure containing the power-law coefficients and exponents, as well as the reference length scale and velocity scales.
/// - `cfgs`: Configuration structure containing the number of samples and minimum zc value for arclength computation.
/// - `table_indices`: Optional mutable structure for warm-starting the closest-point search. Updated in-place with the
///                    indices found during this call. If `None`, the search is performed without warm-starting and no
///                    indices are recorded.
/// # Returns
/// - `xzcs`: Vector of centerline coordinates as arrays of (xc, zc) (meters).
/// - `srts`: Vector of arrays containing arc-length `s`, signed in-plane perpendicular distance `r`,
///           and lateral y distance `t` for each point in space (meters, meters, meters).
/// - `alphas`: Vector of jet inclination angles for each point in space (radians).
pub fn centerline_model(
    xyzs: &[[Real; 3]],
    params: CenterlineParams,
    cfgs: CenterlineConfigs,
    mut table_indices: Option<&mut TableIndices>,
) -> (Vec<[Real; 2]>, Vec<[Real; 3]>, Vec<Real>) {

    // Create centerline tables
    let (xzc_table, sc_table, alphac_table) = neg_centerline_tables(cfgs, params);

    // Calculate arclength, radius, and angle for each point
    let mut xzcs = Vec::with_capacity(xyzs.len());
    let mut srts = Vec::with_capacity(xyzs.len());
    let mut alphas = Vec::with_capacity(xyzs.len());

    for (i, xyz) in xyzs.iter().enumerate() {
        let xyz_tuple = (xyz[0], xyz[1], xyz[2]);

        let neg_idx_init = match table_indices.as_deref() {
            None => None,
            Some(indices) => {
                if indices.use_idxs_as_init {
                    Some(indices.idxs[i])
                } else {
                    None
                }
            }
        };

        let neg_idx = neg_table_index(
            &xyz_tuple, 
            &xzc_table, 
            neg_idx_init,
            cfgs.local_search_region,
            cfgs.local_search_step_size,
            cfgs.local_search_step_devider,
        );

        let neg_xzc = xzc_table[neg_idx];
        let neg_dx = xyz[0] - neg_xzc.0;
        let neg_dy = xyz[1];
        let neg_dz = xyz[2] - neg_xzc.1;
        let neg_dist_squared = neg_dx * neg_dx + neg_dy * neg_dy + neg_dz * neg_dz;

        let pos_xzc = pos_centerline(xyz);
        let pos_dx = xyz[0] - pos_xzc.0;
        let pos_dy = xyz[1];
        let pos_dz = xyz[2] - pos_xzc.1;
        let pos_dist_squared = pos_dx * pos_dx + pos_dy * pos_dy + pos_dz * pos_dz;

        let (xzc, s, alpha) = if neg_dist_squared < pos_dist_squared {
            let s = sc_table[neg_idx];
            let alpha = alphac_table[neg_idx];
            (neg_xzc, s, alpha)
        } else {
            let s = pos_arclength(pos_xzc);
            let alpha = pos_alpha();
            (pos_xzc, s, alpha)
        };

        let r = radius(&xyz_tuple, xzc, alpha);
        let t = lateral(&xyz_tuple);

        xzcs.push([xzc.0, xzc.1]);
        srts.push([s, r, t]);
        alphas.push(alpha);

        if let Some(ref mut indices) = table_indices {
            indices.idxs[i] = neg_idx;
        }
    }

    (xzcs, srts, alphas)
}


