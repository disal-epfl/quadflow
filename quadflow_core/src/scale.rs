use crate::real::Real;
use crate::real::consts::PI;

/// Selects which velocity to use as the denominator when normalising a velocity component.
#[derive(Clone, Copy, PartialEq)]
pub enum VelScale {
    /// Normalise by the hover-induced velocity U0.
    U0,
    /// Normalise by the crossflow (free-stream) crossflow speed Uinf.
    Uinf,
}

/// Parameters needed to compute the induced hover velocity and to scale coordinates.
/// # Fields
/// - `air_density`: Air density (kg/m³).
/// - `gravity_acc`: Gravitational acceleration (m/s²).
/// - `mass`: Aircraft mass (kg).
/// - `length_scale`: Length scale (m), typically the rotor diameter or characteristic length of the aircraft,
///                     e.g, diagonal motor-to-motor distance for a quadcopter.
/// - `num_propellers`: Number of propellers.
///                     If length_scale = rotor diameter, then num_propellers = 4.
///                     If length_scale = diagonal motor-to-motor distance, then num_propellers = 1.
/// - `u_scale`: Denominator used when normalising the u (streamwise) velocity component.
/// - `v_scale`: Denominator used when normalising the v (lateral) velocity component.
/// - `w_scale`: Denominator used when normalising the w (vertical) velocity component.
#[derive(Clone, Copy)]
pub struct ScaleParams {
    pub air_density: Real,
    pub gravity_acc: Real,
    pub mass: Real,
    pub length_scale: Real,
    pub num_propellers: usize,
    pub u_scale: VelScale,
    pub v_scale: VelScale,
    pub w_scale: VelScale,
}

/// Compute the hover-induced velocity at the actuator disk using momentum theory.
/// # Arguments
/// - `params`: Scale parameters containing air density, gravity acceleration, mass, length scale, and number of propellers.
/// # Returns
/// - `induced_velocity`: The hover-induced velocity at the actuator disk (m/s).
pub fn calc_induced_velocity(params: ScaleParams) -> Real {
    let area = (params.num_propellers as Real) * PI * (params.length_scale / 2.0).powi(2);
    ((params.mass * params.gravity_acc) / (2.0 * params.air_density * area)).sqrt()
}

/// Scale coordinates in-place: divide each component by `length_scale`.
//// # Arguments
/// - `xyzs`: A mutable reference to a slice of 3D coordinates (x, y, z) to be scaled.
/// - `params`: Scale parameters containing the length scale.
pub fn scale_xyzs(xyzs: &mut [[Real; 3]], params: ScaleParams) {
    for xyz in xyzs.iter_mut() {
        xyz[0] /= params.length_scale;
        xyz[1] /= params.length_scale;
        xyz[2] /= params.length_scale;
    }
}

/// Unscale coordinates in-place: multiply each component by `length_scale`.
/// # Arguments
/// - `xyzs`: A mutable reference to a slice of 3D coordinates (x, y, z) to be unscaled.
/// - `params`: Scale parameters containing the length scale
pub fn unscale_xyzs(xyzs: &mut [[Real; 3]], params: ScaleParams) {
    for xyz in xyzs.iter_mut() {
        xyz[0] *= params.length_scale;
        xyz[1] *= params.length_scale;
        xyz[2] *= params.length_scale;
    }
}

/// Scale velocities in-place: add `crossflow` to u, then divide each component by its configured scale.
/// # Arguments
/// - `uvws`: A mutable reference to a slice of 3D velocities (u, v, w) to be scaled.
/// - `crossflow`: The crossflow velocity to be added to the u-component before scaling.
/// - `params`: Scale parameters including per-component velocity scale selection.
pub fn scale_uvws(uvws: &mut [[Real; 3]], crossflow: Real, params: ScaleParams) {
    let induced_vel = calc_induced_velocity(params);
    let u_denom = if params.u_scale == VelScale::U0 { induced_vel } else { crossflow };
    let v_denom = if params.v_scale == VelScale::U0 { induced_vel } else { crossflow };
    let w_denom = if params.w_scale == VelScale::U0 { induced_vel } else { crossflow };
    for uvw in uvws.iter_mut() {
        uvw[0] = (uvw[0] + crossflow) / u_denom;
        uvw[1] /= v_denom;
        uvw[2] /= w_denom;
    }
}

/// Unscale velocities in-place: multiply each component by its configured scale, then subtract `crossflow` from u.
/// # Arguments
/// - `uvws`: A mutable reference to a slice of 3D velocities (u, v, w) to be unscaled.
/// - `crossflow`: The crossflow velocity to be subtracted from the u-component after unscaling.
/// - `params`: Scale parameters including per-component velocity scale selection.
pub fn unscale_uvws(uvws: &mut [[Real; 3]], crossflow: Real, params: ScaleParams) {
    let induced_vel = calc_induced_velocity(params);
    let u_denom = if params.u_scale == VelScale::U0 { induced_vel } else { crossflow };
    let v_denom = if params.v_scale == VelScale::U0 { induced_vel } else { crossflow };
    let w_denom = if params.w_scale == VelScale::U0 { induced_vel } else { crossflow };
    for uvw in uvws.iter_mut() {
        uvw[0] = uvw[0] * u_denom - crossflow;
        uvw[1] *= v_denom;
        uvw[2] *= w_denom;
    }
}
