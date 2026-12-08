//! Sheet frames, field-of-view windows, sampling grids and the overlay geometry (drone, CFD box).
use nalgebra::Vector3;

pub type V3 = Vector3<f32>;

/// Window size L at which the 75 % side of the window reaches the edge of the CFD box (in units of D).
pub const FIT_SIZE_D: f32 = 14.4;
/// CFD box in units of D: x̃ ∈ [−10.8, 3.6], ỹ ∈ [−3.6, 3.6], z̃ ∈ [−10.8, 3.6].
pub const CFD_BOX_D: [[f32; 2]; 3] = [[-10.8, 3.6], [-3.6, 3.6], [-10.8, 3.6]];
/// Model cell size in units of D (Algorithm 2).
pub const CELL_SIZE_D: f32 = 0.2;
/// Sampling finer than this adds no information (piecewise constant cells of 0.2 D).
pub const SAMPLE_SPACING_D: f32 = 0.05;

pub const AXIS_NAMES: [&str; 3] = ["x", "y", "z"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheetFrame {
    pub n: V3,
    pub u: V3,
    pub v: V3,
    pub d: f32,
}

#[allow(clippy::wrong_self_convention)]
impl SheetFrame {
    /// n = (cos θ cos φ, cos θ sin φ, sin θ), u = (sin φ, −cos φ, 0), v = (−sin θ cos φ, −sin θ sin φ, cos θ).
    pub fn from_angles(az_deg: f32, el_deg: f32, d: f32) -> Self {
        let (sp, cp) = az_deg.to_radians().sin_cos();
        let (st, ct) = el_deg.to_radians().sin_cos();
        Self {
            n: V3::new(ct * cp, ct * sp, st),
            u: V3::new(sp, -cp, 0.0),
            v: V3::new(-st * cp, -st * sp, ct),
            d,
        }
    }

    pub fn to_world(&self, a: f32, b: f32) -> V3 {
        self.n * self.d + self.u * a + self.v * b
    }

    /// In-plane coordinates and signed distance from the plane.
    pub fn to_plane(&self, p: &V3) -> (f32, f32, f32) {
        let q = p - self.n * self.d;
        (q.dot(&self.u), q.dot(&self.v), p.dot(&self.n) - self.d)
    }

    pub fn approx_eq(&self, other: &Self) -> bool {
        (self.n - other.n).norm() < 1e-6 && (self.u - other.u).norm() < 1e-6 && (self.d - other.d).abs() < 1e-6
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub a0: f32,
    pub a1: f32,
    pub b0: f32,
    pub b1: f32,
}

impl Window {
    pub fn size(&self) -> f32 {
        self.a1 - self.a0
    }

    pub fn corners(&self) -> [(f32, f32); 4] {
        [(self.a0, self.b0), (self.a1, self.b0), (self.a1, self.b1), (self.a0, self.b1)]
    }
}

/// Square window of side `size`; 75 % behind/below along forward/up axes, symmetric laterally.
pub fn fov_window(f: &SheetFrame, size: f32) -> Window {
    let lead = |e: &V3| (e.x + e.z).clamp(-1.0, 1.0);
    let ca = -0.25 * size * lead(&f.u);
    let cb = -0.25 * size * lead(&f.v);
    Window { a0: ca - 0.5 * size, a1: ca + 0.5 * size, b0: cb - 0.5 * size, b1: cb + 0.5 * size }
}

/// Full sampling resolution N = clamp(⌈L / 0.05 D⌉, 128, min(384, tile width in pixels)).
pub fn full_resolution(size: f32, d: f32, tile_px: f32) -> usize {
    let upper = (tile_px.round() as usize).clamp(32, 384);
    let lower = 128.min(upper);
    ((size / (SAMPLE_SPACING_D * d)).ceil() as usize).clamp(lower, upper)
}

/// Appends n × n cell-centered samples, rows from bottom (b0) to top.
pub fn append_samples(f: &SheetFrame, w: &Window, n: usize, out: &mut Vec<[f32; 3]>) {
    let h = (w.a1 - w.a0) / n as f32;
    out.reserve(n * n);
    for k in 0..n {
        let b = w.b0 + (k as f32 + 0.5) * h;
        for j in 0..n {
            let p = f.to_world(w.a0 + (j as f32 + 0.5) * h, b);
            out.push([p.x, p.y, p.z]);
        }
    }
}

/// World axis (index, sign) that `e` is aligned with, if any.
pub fn aligned_axis(e: &V3) -> Option<(usize, f32)> {
    (0..3).find(|&i| e[i].abs() > 0.9999).map(|i| (i, e[i].signum()))
}

/// Fallback centerline from Eq. (4) with the fitted parameters of Sec. V-A.
pub fn centerline_eq4(u_inf: f32, u_i: f32, d: f32, samples: usize) -> Vec<V3> {
    const ALPHA: f32 = 0.485;
    const BETA: f32 = 0.625;
    const GAMMA: f32 = 1.280;
    let mut pts = vec![V3::new(0.0, 0.0, 3.5 * d), V3::zeros()];
    let k = if u_inf > 1e-3 { ALPHA * (u_i / u_inf).powf(GAMMA) } else { f32::INFINITY };
    for i in 1..=samples {
        let zt = -16.5 * i as f32 / samples as f32;
        let xt = -((-zt) / k).powf(1.0 / BETA); // 0 when k is infinite (hover)
        if xt < -16.5 {
            break;
        }
        pts.push(V3::new(xt * d, 0.0, zt * d));
    }
    pts
}

/// Wireframe of a quadcopter as polylines [m], front (+x) rotors first. Rotor disks of radius 0.25 D in the rotor
/// plane z = 0 on an X of diagonal D, motor posts down to the arms at z = −0.08 D and a flat body box, so the drone
/// reads as a quadcopter from every side. The wireframe is pitched by `pitch_deg` about the y-axis through the hub
/// center (positive nose down, see tilt::pitch_point).
pub fn drone_outline(d: f32, pitch_deg: f32) -> Vec<Vec<V3>> {
    let mut lines = drone_outline_level(d);
    if pitch_deg != 0.0 {
        for p in lines.iter_mut().flatten() {
            *p = crate::tilt::pitch_point(p, pitch_deg);
        }
    }
    lines
}

/// Wireframe of the quadcopter at zero pitch (see drone_outline).
fn drone_outline_level(d: f32) -> Vec<Vec<V3>> {
    let r = d / (2.0 * std::f32::consts::SQRT_2);
    let p = |x: f32, y: f32, z: f32| V3::new(x * d, y * d, z * d);
    let circle = |c: V3, radius: f32, n: usize| -> Vec<V3> {
        (0..=n)
            .map(|i| {
                let t = i as f32 / n as f32 * std::f32::consts::TAU;
                c + V3::new(radius * t.cos(), radius * t.sin(), 0.0)
            })
            .collect()
    };
    const ARM_Z: f32 = -0.08;
    let (bx, by, bz0, bz1) = (0.16, 0.10, -0.11, -0.05);
    let mut lines = Vec::new();
    for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)] {
        let hub = V3::new(sx * r, sy * r, 0.0);
        lines.push(circle(hub, 0.25 * d, 32));
        lines.push(circle(hub, 0.035 * d, 12));
        // Motor post from the hub down to the arm.
        lines.push(vec![hub, hub + p(0.0, 0.0, ARM_Z)]);
        // Arm from the body corner to the motor, subdivided so it projects smoothly.
        let from = p(sx * bx, sy * by, ARM_Z);
        let to = hub + p(0.0, 0.0, ARM_Z);
        lines.push((0..=8).map(|i| from + (to - from) * (i as f32 / 8.0)).collect());
    }
    // Body box.
    let corner = |i: usize, z: f32| {
        let (sx, sy) = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)][i % 4];
        p(sx * bx, sy * by, z)
    };
    for z in [bz0, bz1] {
        lines.push((0..=4).map(|i| corner(i, z)).collect());
    }
    for i in 0..4 {
        lines.push(vec![corner(i, bz0), corner(i, bz1)]);
    }
    lines
}

/// Opacity of the drone schematic on a sheet: opaque for a plane through the drone, more transparent the farther the
/// plane lies, reaching at the ends of the offset range (±12 D) 25 % transparency at maximum x and z, 75 % at minimum
/// x and z, and 25 % at both ends in y. Oblique planes blend the three axes by the squared normal components.
pub fn drone_opacity(f: &SheetFrame, d: f32, offset_range_d: f32) -> f32 {
    let transparency: f32 = (0..3)
        .map(|i| {
            // Coordinate of the plane along axis i, relative to the end of the offset range.
            let c = (f.d * f.n[i] / (offset_range_d * d)).clamp(-1.0, 1.0);
            let t = match (i, c >= 0.0) {
                (1, _) => 0.25 * c.abs(),
                (_, true) => 0.25 * c,
                (_, false) => 0.75 * -c,
            };
            f.n[i] * f.n[i] * t
        })
        .sum();
    1.0 - transparency.clamp(0.0, 0.75)
}

/// The twelve edges of the CFD box in meters.
pub fn cfd_box_edges(d: f32) -> Vec<[V3; 2]> {
    let c = |i: usize, j: usize, k: usize| V3::new(CFD_BOX_D[0][i] * d, CFD_BOX_D[1][j] * d, CFD_BOX_D[2][k] * d);
    let mut edges = Vec::with_capacity(12);
    for a in 0..2 {
        for b in 0..2 {
            edges.push([c(0, a, b), c(1, a, b)]);
            edges.push([c(a, 0, b), c(a, 1, b)]);
            edges.push([c(a, b, 0), c(a, b, 1)]);
        }
    }
    edges
}

pub fn inside_cfd_box(p: &[f32; 3], d: f32) -> bool {
    (0..3).all(|i| p[i] >= CFD_BOX_D[i][0] * d && p[i] <= CFD_BOX_D[i][1] * d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{SheetParams, SheetPreset};

    fn frames() -> Vec<SheetFrame> {
        let mut out = Vec::new();
        for az in [-180.0, -135.0, -37.0, 0.0, 12.5, 90.0, 179.0] {
            for el in [-90.0, -89.9, -45.0, 0.0, 33.0, 90.0] {
                out.push(SheetFrame::from_angles(az, el, 0.3));
            }
        }
        out
    }

    #[test]
    fn frame_is_orthonormal_and_not_mirrored() {
        for f in frames() {
            for e in [f.n, f.u, f.v] {
                assert!((e.norm() - 1.0).abs() < 1e-5);
            }
            assert!(f.n.dot(&f.u).abs() < 1e-5);
            assert!(f.n.dot(&f.v).abs() < 1e-5);
            assert!(f.u.dot(&f.v).abs() < 1e-5);
            assert!((f.u.cross(&f.v) + f.n).norm() < 1e-5, "u × v must be −n");
        }
    }

    #[test]
    fn plane_round_trip() {
        for f in frames() {
            for (a, b) in [(0.0, 0.0), (0.4, -1.2), (-2.0, 0.7)] {
                let (a2, b2, delta) = f.to_plane(&f.to_world(a, b));
                assert!((a - a2).abs() < 1e-5 && (b - b2).abs() < 1e-5 && delta.abs() < 1e-5);
            }
        }
    }

    fn preset_frame(p: SheetPreset, d: f32) -> SheetFrame {
        let mut s = SheetParams { azimuth_deg: 0.0, elevation_deg: 0.0, offset_m: 0.0, size_m: 1.0 };
        p.apply(&mut s, d);
        s.frame()
    }

    fn assert_axis(e: &V3, axis: usize, sign: f32) {
        assert_eq!(aligned_axis(e), Some((axis, sign)), "{e:?}");
    }

    #[test]
    fn presets_give_the_documented_planes_and_axes() {
        let d = 0.1;
        // Side: y = 0, image right +x, up +z.
        let f = preset_frame(SheetPreset::Side, d);
        assert_axis(&f.n, 1, 1.0);
        assert_axis(&f.u, 0, 1.0);
        assert_axis(&f.v, 2, 1.0);
        assert!(f.to_world(0.0, 0.0).norm() < 1e-6);
        // Rear: x = −2 D, image right −y, up +z.
        let f = preset_frame(SheetPreset::Rear, d);
        assert_axis(&f.n, 0, 1.0);
        assert_axis(&f.u, 1, -1.0);
        assert_axis(&f.v, 2, 1.0);
        assert!((f.to_world(0.3, 0.1).x + 2.0 * d).abs() < 1e-6);
        // Top: z = −3 D, image right +x, up +y.
        let f = preset_frame(SheetPreset::Top, d);
        assert_axis(&f.n, 2, -1.0);
        assert_axis(&f.u, 0, 1.0);
        assert_axis(&f.v, 1, 1.0);
        assert!((f.to_world(0.3, 0.1).z + 3.0 * d).abs() < 1e-6);
    }

    #[test]
    fn windows_are_75_25_along_forward_and_up_axes() {
        let l = 1.0;
        let w = fov_window(&preset_frame(SheetPreset::Side, 0.1), l);
        assert!((w.a0 + 0.75).abs() < 1e-5 && (w.a1 - 0.25).abs() < 1e-5);
        assert!((w.b0 + 0.75).abs() < 1e-5 && (w.b1 - 0.25).abs() < 1e-5);
        let w = fov_window(&preset_frame(SheetPreset::Rear, 0.1), l);
        assert!((w.a0 + 0.5).abs() < 1e-5 && (w.a1 - 0.5).abs() < 1e-5);
        assert!((w.b0 + 0.75).abs() < 1e-5 && (w.b1 - 0.25).abs() < 1e-5);
        let w = fov_window(&preset_frame(SheetPreset::Top, 0.1), l);
        assert!((w.a0 + 0.75).abs() < 1e-5 && (w.a1 - 0.25).abs() < 1e-5);
        assert!((w.b0 + 0.5).abs() < 1e-5 && (w.b1 - 0.5).abs() < 1e-5);
    }

    #[test]
    fn samples_are_cell_centered_bottom_to_top() {
        let f = preset_frame(SheetPreset::Side, 0.1);
        let w = fov_window(&f, 1.0);
        let mut pts = Vec::new();
        append_samples(&f, &w, 4, &mut pts);
        assert_eq!(pts.len(), 16);
        assert!((pts[0][0] - (w.a0 + 0.125)).abs() < 1e-6);
        assert!((pts[0][2] - (w.b0 + 0.125)).abs() < 1e-6);
        assert!((pts[15][2] - (w.b1 - 0.125)).abs() < 1e-6);
    }

    #[test]
    fn hover_centerline_is_vertical() {
        for p in centerline_eq4(0.0, 5.0, 0.1, 200) {
            assert_eq!(p.x, 0.0);
        }
        let bent = centerline_eq4(2.0, 5.0, 0.1, 200);
        assert!(bent.last().unwrap().x < 0.0);
    }

    #[test]
    fn drone_opacity_follows_the_plane_offset() {
        let d = 0.1;
        let r = 12.0;
        let at = |az: f32, el: f32, off: f32| drone_opacity(&SheetFrame::from_angles(az, el, off * d), d, r);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
        // Horizontal plane (normal −z): offset d is −z.
        assert!(close(at(90.0, -90.0, 0.0), 1.0));
        assert!(close(at(90.0, -90.0, -12.0), 0.75), "largest z: 25 % transparent");
        assert!(close(at(90.0, -90.0, 12.0), 0.25), "smallest z: 75 % transparent");
        assert!(close(at(90.0, -90.0, 6.0), 0.625));
        // y planes: 25 % at both ends.
        assert!(close(at(90.0, 0.0, 12.0), 0.75) && close(at(90.0, 0.0, -12.0), 0.75) && close(at(90.0, 0.0, 0.0), 1.0));
        // x planes: 25 % at maximum x, 75 % at minimum x.
        assert!(close(at(0.0, 0.0, 12.0), 0.75) && close(at(0.0, 0.0, -12.0), 0.25));
        assert!(close(at(180.0, 0.0, 12.0), 0.25), "normal −x with d = 12 D is x = −12 D");
    }

    #[test]
    fn drone_is_not_flat() {
        let pts: Vec<V3> = drone_outline(0.1, 0.0).into_iter().flatten().collect();
        let (lo, hi) = pts.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.z), hi.max(p.z)));
        assert!(hi >= 0.0 && hi - lo >= 0.0109, "vertical extent {}", hi - lo);
    }

    #[test]
    fn pitched_drone_lowers_its_front_rotors() {
        let (level, pitched) = (drone_outline(0.1, 0.0), drone_outline(0.1, 8.0));
        assert_eq!(level.len(), pitched.len());
        // The first polyline is the front-left rotor disk (+x): its center sinks below the rotor plane.
        let center = |line: &[V3]| line.iter().sum::<V3>() / line.len() as f32;
        assert!(center(&level[0]).z.abs() < 1e-6);
        assert!(center(&pitched[0]).z < -1e-3, "front rotor at z = {}", center(&pitched[0]).z);
        // A rear rotor (third group of four polylines) rises.
        assert!(center(&pitched[8]).z > 1e-3);
    }

    #[test]
    fn resolution_follows_the_rule() {
        assert_eq!(full_resolution(0.9, 0.1, 1000.0), 180);
        assert_eq!(full_resolution(0.1, 0.1, 1000.0), 128);
        assert_eq!(full_resolution(8.0, 0.1, 1000.0), 384);
        assert_eq!(full_resolution(8.0, 0.1, 200.0), 200);
        assert_eq!(full_resolution(0.9, 0.1, 100.0), 100);
    }
}
