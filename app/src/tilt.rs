//! Pitch angle of the drone in the freestream, for drawing it (the model output is already in the world frame: the
//! training data was rotated by the measured pitch, data_generation/openfoam/grid_data/run.py).
//!
//! The pitch grows linearly with the freestream speed, θ = k U∞, with a slope k that depends on the drone (Fig. 3 of
//! the paper, scripts/ral_2026/fig3_tilt.py). The slopes of the four drones are fitted by
//! k(m) = a + b / m over the mass m:
//!
//! | Drone | m [kg] | D [m] | k measured [°/(m/s)] | k(m) [°/(m/s)] |
//! |---|---|---|---|---|
//! | Crazyflie 2.1 | 0.0345 | 0.092 | 2.750 | 2.850 |
//! | Crazyflie Brushless | 0.0404 | 0.1005 | 2.691 | 2.575 |
//! | Starling 2 | 0.293 | 0.220 | 1.201 | 1.189 |
//! | Storm Drone | 1.682 | 0.421 | 0.978 | 1.006 |
//!
//! The mass predicts the slope better than the motor-to-motor distance D: k = a + b/m has R² = 0.991 and a
//! leave-one-out error of 6.6 % (RMS, relative), k = a + b/D R² = 0.981 and 19.8 %, the power laws k ∝ m^p and k ∝ D^p
//! 0.942 / 25.1 % and 0.950 / 22.9 %. For small angles, θ ≈ drag / weight: a U∞ is the drag proportional to the
//! thrust (rotor drag, the same fraction of the weight for every drone), b U∞ / m a drag that matters most for light
//! drones. Outside of 34.5 g to 1.682 kg the slope is extrapolated.
use crate::geometry::V3;
use crate::state::DroneParams;

/// k(m) = SLOPE_A + SLOPE_B / m: least-squares fit to the slopes of the four drones of Fig. 3.
pub const SLOPE_A: f32 = 0.967489; // °/(m/s)
pub const SLOPE_B: f32 = 0.0649411; // kg °/(m/s)

/// Slope of the pitch angle over the freestream speed [°/(m/s)].
pub fn pitch_slope(mass_kg: f32) -> f32 {
    SLOPE_A + SLOPE_B / mass_kg
}

/// Pitch angle [°] of the drone at its freestream speed, positive nose down (front, +x, into the freestream).
pub fn pitch_deg(drone: &DroneParams) -> f32 {
    pitch_slope(drone.mass_kg) * drone.u_inf
}

/// Point of the drone at zero pitch rotated by the pitch angle about the y-axis, as the simulation data is rotated to
/// the world frame (scripts/utilities/rotate_data.py): x' = x cos θ + z sin θ, z' = −x sin θ + z cos θ. A positive θ
/// lowers the front (+x) and tilts the thrust axis forward into the freestream.
pub fn pitch_point(p: &V3, pitch_deg: f32) -> V3 {
    let (s, c) = pitch_deg.to_radians().sin_cos();
    V3::new(p.x * c + p.z * s, p.y, -p.x * s + p.z * c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::DronePreset;

    #[test]
    fn slope_follows_the_measured_slopes() {
        // Slopes of scripts/ral_2026/fig3_tilt.py (deg/(m/s)) and the largest deviation of the fit (Crazyflie BL, 4.3 %).
        let measured = [
            (DronePreset::Crazyflie21, 2.74963),
            (DronePreset::CrazyflieBrushless, 2.69137),
            (DronePreset::Starling2, 1.20062),
            (DronePreset::StormDrone, 0.97839),
        ];
        for (preset, k) in measured {
            let (m, _) = preset.params().unwrap();
            let rel = (pitch_slope(m) - k) / k;
            assert!(rel.abs() < 0.045, "{preset:?}: {} vs {k}", pitch_slope(m));
        }
    }

    #[test]
    fn pitch_is_zero_in_hover_and_decreases_with_mass() {
        let hover = DroneParams { u_inf: 0.0, ..DroneParams::default() };
        assert_eq!(pitch_deg(&hover), 0.0);
        let light = DroneParams { mass_kg: 0.05, d_m: 0.1, u_inf: 2.0 };
        let heavy = DroneParams { mass_kg: 1.5, ..light };
        assert!(pitch_deg(&light) > pitch_deg(&heavy) && pitch_deg(&heavy) > 0.0);
        assert!((pitch_deg(&light) - 2.0 * pitch_slope(0.05)).abs() < 1e-6);
    }

    #[test]
    fn positive_pitch_lowers_the_front_and_tilts_the_thrust_forward() {
        let front = pitch_point(&V3::new(1.0, 0.0, 0.0), 10.0);
        assert!(front.z < 0.0 && front.x > 0.0);
        let thrust = pitch_point(&V3::new(0.0, 0.0, 1.0), 10.0);
        assert!(thrust.x > 0.0 && thrust.z > 0.0);
        // A rotation: lengths and the y coordinate are kept.
        let p = V3::new(0.3, -0.2, 0.1);
        let q = pitch_point(&p, 37.0);
        assert!((p.norm() - q.norm()).abs() < 1e-6 && q.y == p.y);
        assert_eq!(pitch_point(&p, 0.0), p);
    }
}
