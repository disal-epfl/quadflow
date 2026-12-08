//! Hover baseline (see `docs/hover_model.md`): turbulent jet of Bauersfeld et al. (2025) below the
//! rotor plane, optionally bent along the centerline of the proposed model, with the radial
//! component from continuity. The model does not predict the flow above the rotor plane (NaN).
//! The model reuses the scaling, the centerline transform and the curvilinear-to-Cartesian
//! rotation of the proposed model, so both models see identical coordinates.
use crate::real::Real;

use crate::real::consts::SQRT_2;

use crate::centerline::{centerline_model, CenterlineConfigs, CenterlineParams, TableIndices};
use crate::parallel::par_chunks_with_table_indices;
use crate::scale::{scale_xyzs, unscale_uvws, ScaleParams, VelScale};
use crate::velocity::curvilinear2cartesian;

/// Bauersfeld [B-9]: centerline decay constant `B d` (units of the motor-to-motor distance `l`).
const JET_BD: Real = 10.11;
/// Bauersfeld [B-9]: spreading rate `S` (dimensionless).
const JET_SPREAD: Real = 0.07668;
/// Bauersfeld [B-9]: virtual origin `s0` (units of `l`, negative = above the rotor plane).
const JET_S0: Real = -5.817;
/// Bauersfeld [B-3]: profile constant `sqrt(2) - 1`.
const JET_PROFILE: Real = SQRT_2 - 1.0;

/// Drone geometry needed by the hover model in addition to `ScaleParams`.
/// # Fields
/// - `rotor_diameter`: Propeller diameter `D_p` (meters).
/// - `num_rotors`: Number of propellers `N`.
#[derive(Clone, Copy)]
pub struct HoverParams {
    pub rotor_diameter: Real,
    pub num_rotors: usize,
}

/// Configuration of the hover model.
/// # Fields
/// - `num_threads`: Number of threads to use for parallel computation. Set to 1 for single-threaded.
/// - `bent`: Bend the jet along the centerline of the proposed model. If false, or if the crossflow
///   is zero, the jet is vertical.
/// - `add_freestream`: Superpose the freestream `(-crossflow, 0, 0)` on the hover velocity.
#[derive(Clone, Copy)]
pub struct HoverConfigs {
    pub num_threads: usize,
    pub bent: bool,
    pub add_freestream: bool,
}

/// Scale parameters whose induced velocity is the momentum-theory hover velocity of `N` propeller
/// disks of diameter `D_p` [B-1]. Only used to unscale the hover velocities: the
/// coordinates and the centerline keep the length scale and induced velocity of the proposed model.
/// # Parameters
/// - `scale_params`: Scale parameters of the proposed model (air density, gravity, mass).
/// - `hover_params`: Propeller diameter and number of propellers.
/// # Returns
/// - `ScaleParams` with `length_scale = D_p`, `num_propellers = N`, and all velocities scaled by U0.
pub fn hover_velocity_scale_params(scale_params: ScaleParams, hover_params: HoverParams) -> ScaleParams {
    ScaleParams {
        length_scale: hover_params.rotor_diameter,
        num_propellers: hover_params.num_rotors,
        u_scale: VelScale::U0,
        v_scale: VelScale::U0,
        w_scale: VelScale::U0,
        ..scale_params
    }
}

/// Axial and radial velocity of the turbulent jet of Bauersfeld [B-3], [B-5], [B-6] with the
/// radial component from continuity [K-3.8].
/// # Parameters
/// - `s_b`: Distance downstream along the jet axis from the rotor plane (units of `l`). Always
///   `>= 0` below the rotor plane: the centerline arc-length `s` is `<= 0` there, and `s_b = -s`.
/// - `r_b`: Distance from the jet axis (units of `l`).
/// # Returns
/// - `(u_ax, v_rad)`: Axial (downstream) and radial (outward) velocity in units of U_H.
pub(crate) fn jet_velocity(s_b: Real, r_b: Real) -> (Real, Real) {
    let sigma = s_b - JET_S0;
    debug_assert!(sigma > 0.0, "point upstream of the virtual origin of the jet: s_b = {s_b}");
    let u_centerline = JET_BD / sigma;
    let xi = r_b / (JET_SPREAD * sigma);
    let den = (1.0 + JET_PROFILE * xi * xi).powi(2);
    let u_ax = u_centerline / den;
    let v_rad = u_centerline * 0.5 * JET_SPREAD * (xi - JET_PROFILE * xi.powi(3)) / den;
    (u_ax, v_rad)
}

/// Evaluate the hover model on one chunk of scaled points.
/// # Parameters
/// - `xyzs`: Points in space (units of `l`).
/// - `centerline`: Centerline parameters and configs to bend the jet, or `None` for a vertical jet.
/// - `table_indices`: Optional warm-start indices for the centerline search (only used when bent).
/// # Returns
/// - `uvws`: Velocities in units of U_H (without freestream), NaN at and above the rotor plane.
fn hover_model_chunk(
    xyzs: &[[Real; 3]],
    centerline: Option<(CenterlineParams, CenterlineConfigs)>,
    table_indices: Option<&mut TableIndices>,
) -> Vec<[Real; 3]> {

    // Bent-Cartesian coordinates (s, r, t) and inclination alpha. For the vertical jet the
    // transform reduces to s = z, r = x, t = y, alpha = pi/2 (same convention as the
    // centerline model above the rotor plane).
    let (srts, alphas) = match centerline {
        Some((params, cfgs)) => {
            let (_xzcs, srts, alphas) = centerline_model(xyzs, params, cfgs, table_indices);
            (srts, alphas)
        }
        None => (
            xyzs.iter().map(|xyz| [xyz[2], xyz[0], xyz[1]]).collect(),
            vec![crate::real::consts::FRAC_PI_2; xyzs.len()],
        ),
    };

    let mut uvws = Vec::with_capacity(xyzs.len());
    for (i, xyz) in xyzs.iter().enumerate() {

        // At and above the rotor plane: not predicted
        if xyz[2] >= 0.0 {
            uvws.push([Real::NAN; 3]);
            continue;
        }

        // Below the rotor plane: Bauersfeld in the (bent) jet frame. The jet runs along -s.
        let [s, r, t] = srts[i];
        let r_b = r.hypot(t);
        let (u_ax, v_rad) = jet_velocity(-s, r_b);
        let (p, q) = if r_b > 0.0 { (v_rad * r / r_b, v_rad * t / r_b) } else { (0.0, 0.0) };
        let (u, v, w) = curvilinear2cartesian(&(-u_ax, p, q), &alphas[i]);
        uvws.push([u, v, w]);
    }

    uvws
}

/// Hover model: predict the mean velocity for points in space below the rotor plane.
/// # Parameters
/// - `xyzs`: Points in space (meters), origin at the drone centre, rotor plane at z = 0, z up.
/// - `scale_params`: Scale parameters of the proposed model. Its `length_scale` must be the
///   diagonal motor-to-motor distance `l`, the length scale of Bauersfeld.
/// - `hover_params`: Propeller diameter and number of propellers.
/// - `hover_cfgs`: Threads, bending and freestream options.
/// - `centerline_params`: Centerline parameters of the proposed model (used when bent, and for the crossflow).
/// - `centerline_cfgs`: Centerline configs of the proposed model.
/// - `table_indices`: Optional warm-start indices for the centerline search, updated in-place
///   (only used when the jet is bent).
/// # Returns
/// - `uvws`: Velocities (m/s), NaN at and above the rotor plane (z >= 0).
pub fn hover_model(
    xyzs: &[[Real; 3]],
    scale_params: ScaleParams,
    hover_params: HoverParams,
    hover_cfgs: HoverConfigs,
    centerline_params: CenterlineParams,
    centerline_cfgs: CenterlineConfigs,
    table_indices: Option<&mut TableIndices>,
) -> Vec<[Real; 3]> {

    let mut xyzs_scaled = xyzs.to_vec();
    scale_xyzs(&mut xyzs_scaled, scale_params);

    let centerline = if hover_cfgs.bent && centerline_params.crossflow > 0.0 {
        Some((centerline_params, centerline_cfgs))
    } else {
        None
    };

    let chunks = par_chunks_with_table_indices(
        &xyzs_scaled,
        hover_cfgs.num_threads,
        table_indices,
        |xyz_chunk, ti_chunk| hover_model_chunk(xyz_chunk, centerline, ti_chunk),
    );

    let mut uvws: Vec<[Real; 3]> = chunks.into_iter().flatten().collect();

    let freestream = if hover_cfgs.add_freestream { centerline_params.crossflow } else { 0.0 };
    unscale_uvws(&mut uvws, freestream, hover_velocity_scale_params(scale_params, hover_params));

    uvws
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: Real, b: Real, tol: Real) {
        assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
    }

    // Crazyflie of hover_model.md Sec. 9
    fn crazyflie() -> (ScaleParams, HoverParams) {
        let scale_params = ScaleParams {
            air_density: 1.225,
            gravity_acc: 9.81,
            mass: 0.0345,
            length_scale: 0.092,
            num_propellers: 1,
            u_scale: VelScale::U0,
            v_scale: VelScale::U0,
            w_scale: VelScale::U0,
        };
        (scale_params, HoverParams { rotor_diameter: 0.046, num_rotors: 4 })
    }

    fn centerline(crossflow: Real) -> (CenterlineParams, CenterlineConfigs) {
        let (a, b) = (0.49, 0.62);
        let params = CenterlineParams {
            a, b, a_inv: 1.0 / a, b_inv: 1.0 / b, c: 1.275,
            length_scale: 0.092, crossflow, induced_vel: 4.60,
        };
        let cfgs = CenterlineConfigs {
            num_samples: 512, min_zc: -15.0,
            local_search_region: 36, local_search_step_size: 4, local_search_step_devider: 4,
        };
        (params, cfgs)
    }

    #[test]
    fn hover_velocity_matches_sec9() {
        let (scale_params, hover_params) = crazyflie();
        let sp = hover_velocity_scale_params(scale_params, hover_params);
        assert_close(crate::scale::calc_induced_velocity(sp), 4.559, 1e-3);
    }

    #[test]
    fn jet_matches_bauersfeld_fig8() {
        // hover_model.md Sec. 4.3 table
        for (s_b, uc, r_half) in [(0.0, 1.738, 0.446), (2.5, 1.216, 0.638), (5.0, 0.935, 0.829), (15.0, 0.486, 1.596)] {
            let (u_ax, v_rad) = jet_velocity(s_b, 0.0);
            assert_close(u_ax, uc, 1e-3);
            assert_eq!(v_rad, 0.0);
            // half-width: velocity is half the centerline velocity
            let (u_half, _) = jet_velocity(s_b, r_half);
            assert_close(u_half / u_ax, 0.5, 1e-3);
        }
    }

    #[test]
    fn jet_radial_component_matches_sec45() {
        // peak 0.01489 u_c at xi = 0.6436, zero crossing at xi = 1.5538
        let s_b = 5.0;
        let sigma = s_b - JET_S0;
        let (u_c, _) = jet_velocity(s_b, 0.0);
        let (_, v_peak) = jet_velocity(s_b, 0.6436 * JET_SPREAD * sigma);
        assert_close(v_peak / u_c, 0.01489, 1e-5);
        let (_, v_zero) = jet_velocity(s_b, 1.5538 * JET_SPREAD * sigma);
        assert_close(v_zero / u_c, 0.0, 1e-6);
    }

    #[test]
    fn jet_satisfies_continuity() {
        // d(u)/ds + (1/r) d(r v)/dr = 0 by central differences
        let h = 1e-2;   // f32: smaller steps lose the derivative to rounding
        for (s_b, r_b) in [(3.0, 0.2), (6.0, 0.7), (10.0, 1.5), (14.0, 3.0)] {
            let du_ds = (jet_velocity(s_b + h, r_b).0 - jet_velocity(s_b - h, r_b).0) / (2.0 * h);
            let rv = |r: Real| r * jet_velocity(s_b, r).1;
            let drv_dr = (rv(r_b + h) - rv(r_b - h)) / (2.0 * h) / r_b;
            assert_close(du_ds + drv_dr, 0.0, 2e-3);
        }
    }

    #[test]
    fn not_predicted_at_and_above_rotor_plane() {
        let (sp, hp) = crazyflie();
        let xyzs = [[0.0, 0.0, 0.0], [0.05, 0.02, 0.1], [-0.3, 0.0, 0.3], [0.0, 0.0, -1e-6]];
        for (crossflow, bent, add_freestream) in [(0.0, false, false), (1.5, true, true), (1.5, false, true)] {
            let (cp, cc) = centerline(crossflow);
            let cfgs = HoverConfigs { num_threads: 1, bent, add_freestream };
            let uvws = hover_model(&xyzs, sp, hp, cfgs, cp, cc, None);
            for uvw in &uvws[..3] {
                assert!(uvw.iter().all(|v| v.is_nan()), "{uvw:?}");
            }
            assert!(uvws[3].iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn straight_jet_points_down_and_outwards() {
        let (sp, hp) = crazyflie();
        let (cp, cc) = centerline(0.0);
        let cfgs = HoverConfigs { num_threads: 1, bent: true, add_freestream: true };
        let l = sp.length_scale;
        let xyzs = [[0.0, 0.0, -5.0 * l], [0.5 * l, 0.0, -5.0 * l], [0.0, -0.5 * l, -5.0 * l], [3.0 * l, 0.0, -5.0 * l]];
        let uvws = hover_model(&xyzs, sp, hp, cfgs, cp, cc, None);
        let u_h = crate::scale::calc_induced_velocity(hover_velocity_scale_params(sp, hp));
        assert_close(uvws[0][2], -u_h * jet_velocity(5.0, 0.0).0, 1e-5);
        // cos(pi/2) != 0 in floating point, so the axial component leaks ~1e-16 into u
        assert_close(uvws[0][0], 0.0, 1e-5);
        assert!(uvws[1][0] > 1e-3 && uvws[1][1] == 0.0);   // outward in +x
        assert!(uvws[2][1] < -1e-3);                        // outward in -y
        assert_close(uvws[2][0], 0.0, 1e-5);
        assert!(uvws[3][0] < -1e-3);                        // entrainment beyond xi = 1.55
    }

    #[test]
    fn bent_jet_follows_centerline() {
        let (sp, hp) = crazyflie();
        let (cp, cc) = centerline(2.0);
        let l = sp.length_scale;
        // centerline point at zc = -6 l, and a point straight below the drone at the same height
        let zc = -6.0;
        let xc = crate::centerline::neg_xc(zc, crate::centerline::scale(cp), cp);
        let xyzs = [[xc * l, 0.0, zc * l], [0.0, 0.0, zc * l]];
        let bent = HoverConfigs { num_threads: 1, bent: true, add_freestream: false };
        let straight = HoverConfigs { bent: false, ..bent };
        let uvws_bent = hover_model(&xyzs, sp, hp, bent, cp, cc, None);
        let uvws_straight = hover_model(&xyzs, sp, hp, straight, cp, cc, None);
        let speed = |v: [Real; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        // the bent jet is strongest on its own centerline and is convected downstream (-x)
        assert!(speed(uvws_bent[0]) > speed(uvws_bent[1]));
        assert!(uvws_bent[0][0] < 0.0 && uvws_bent[0][2] < 0.0);
        // the straight jet is strongest below the drone
        assert!(speed(uvws_straight[1]) > speed(uvws_straight[0]));
    }

    #[test]
    fn freestream_is_superposed() {
        let (sp, hp) = crazyflie();
        let (cp, cc) = centerline(1.5);
        let xyzs = [[0.1, 0.0, -0.4], [0.05, 0.02, -0.1], [-0.3, 0.0, -0.2]];
        let on = HoverConfigs { num_threads: 1, bent: true, add_freestream: true };
        let off = HoverConfigs { add_freestream: false, ..on };
        let with = hover_model(&xyzs, sp, hp, on, cp, cc, None);
        let without = hover_model(&xyzs, sp, hp, off, cp, cc, None);
        for (a, b) in with.iter().zip(without.iter()) {
            assert_close(a[0], b[0] - 1.5, 1e-12);
            assert_eq!(a[1], b[1]);
            assert_eq!(a[2], b[2]);
        }
    }

    #[test]
    fn multi_threading_is_identical() {
        let (sp, hp) = crazyflie();
        let (cp, cc) = centerline(1.0);
        let l = sp.length_scale;
        let xyzs: Vec<[Real; 3]> = (0..1001)
            .map(|i| {
                let f = i as Real;
                [((f * 0.37).sin() * 10.0) * l, ((f * 0.11).cos() * 4.0) * l, (3.5 - (f * 0.019) % 20.0) * l]
            })
            .collect();
        let cfgs = HoverConfigs { num_threads: 1, bent: true, add_freestream: true };
        let mut ti_1 = TableIndices { idxs: vec![0; xyzs.len()], use_idxs_as_init: false };
        let mut ti_7 = ti_1.clone();
        let single = hover_model(&xyzs, sp, hp, cfgs, cp, cc, Some(&mut ti_1));
        let multi = hover_model(&xyzs, sp, hp, HoverConfigs { num_threads: 7, ..cfgs }, cp, cc, Some(&mut ti_7));
        // bitwise, since points above the rotor plane are NaN
        let bits = |uvws: &[[Real; 3]]| uvws.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&single), bits(&multi));
        assert!(single.iter().any(|uvw| uvw[0].is_nan()) && single.iter().any(|uvw| uvw[0].is_finite()));
        assert_eq!(ti_1.idxs, ti_7.idxs);
    }

    #[test]
    fn centerline_arclength_is_non_positive_below_rotor_plane() {
        // jet_velocity relies on s_b = -s >= 0 for every point with z < 0, including points
        // upstream of the bent centerline (x > 0) and far downstream of it.
        for crossflow in [0.25, 1.0, 3.0] {
            let (cp, cc) = centerline(crossflow);
            let mut xyzs = Vec::new();
            for ix in -40..=40 {
                for iz in 1..=50 {
                    xyzs.push([ix as Real * 0.5, 0.3, -(iz as Real) * 0.35]);
                }
            }
            let (_xzcs, srts, _alphas) = centerline_model(&xyzs, cp, cc, None);
            for (xyz, srt) in xyzs.iter().zip(srts.iter()) {
                assert!(srt[0] <= 0.0, "s = {} > 0 at {:?}", srt[0], xyz);
            }
        }
    }
}
