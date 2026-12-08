//! The visualization area: tiles, the per-sheet view, particles and the 3D locator.
pub mod locator;
pub mod particles;
pub mod sheet_view;
pub mod tiles;

use crate::compute::SheetField;
use crate::geometry::{aligned_axis, SheetFrame, Window, AXIS_NAMES};
use crate::state::AxisUnit;
use crate::ui::widgets::num;

/// Length in the selected unit, e.g. "0.91 m" or "9.0 D".
pub fn fmt_len(x_m: f32, units: AxisUnit, d: f32) -> String {
    match units {
        AxisUnit::Meters => format!("{} m", num(x_m, 2)),
        AxisUnit::D => format!("{} D", num(x_m / d, 1)),
    }
}

/// "y = 0.00 m" when the plane is perpendicular to a world axis.
pub fn plane_equation(frame: &SheetFrame, units: AxisUnit, d: f32) -> Option<String> {
    let (axis, sign) = aligned_axis(&frame.n)?;
    Some(format!("{} = {}", AXIS_NAMES[axis], fmt_len(sign * frame.d, units, d)))
}

/// Bilinear sample of a field at in-plane coordinates (a, b), falling back to the nearest cell next to masked cells.
pub fn sample(field: &SheetField, vel: &[[f32; 3]], a: f32, b: f32) -> Option<[f32; 3]> {
    sample_grid(&field.window, field.n, vel, a, b)
}

pub fn sample_grid(w: &Window, n: usize, vel: &[[f32; 3]], a: f32, b: f32) -> Option<[f32; 3]> {
    if vel.len() != n * n || n == 0 {
        return None;
    }
    let h = w.size() / n as f32;
    let fx = (a - w.a0) / h - 0.5;
    let fy = (b - w.b0) / h - 0.5;
    if !(fx >= -0.5 && fy >= -0.5 && fx <= n as f32 - 0.5 && fy <= n as f32 - 0.5) {
        return None;
    }
    let x0 = (fx.floor().max(0.0) as usize).min(n - 1);
    let y0 = (fy.floor().max(0.0) as usize).min(n - 1);
    let x1 = (x0 + 1).min(n - 1);
    let y1 = (y0 + 1).min(n - 1);
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);
    let c = [vel[y0 * n + x0], vel[y0 * n + x1], vel[y1 * n + x0], vel[y1 * n + x1]];
    if c.iter().all(|v| v[0].is_finite()) {
        let w = [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty];
        let mut out = [0.0; 3];
        for (v, wi) in c.iter().zip(w) {
            for k in 0..3 {
                out[k] += v[k] * wi;
            }
        }
        Some(out)
    } else {
        let xn = (fx.round().max(0.0) as usize).min(n - 1);
        let yn = (fy.round().max(0.0) as usize).min(n - 1);
        let v = vel[yn * n + xn];
        v[0].is_finite().then_some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_sampling() {
        let w = Window { a0: 0.0, a1: 2.0, b0: 0.0, b1: 2.0 };
        let vel = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
        assert_eq!(sample_grid(&w, 2, &vel, 0.5, 0.5).unwrap()[0], 0.0);
        assert_eq!(sample_grid(&w, 2, &vel, 1.5, 1.5).unwrap()[0], 3.0);
        assert!((sample_grid(&w, 2, &vel, 1.0, 1.0).unwrap()[0] - 1.5).abs() < 1e-6);
        assert!(sample_grid(&w, 2, &vel, 2.5, 1.0).is_none());
        let masked = [[0.0, 0.0, 0.0], [f32::NAN; 3], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
        assert_eq!(sample_grid(&w, 2, &masked, 0.6, 0.6).unwrap()[0], 0.0);
        assert!(sample_grid(&w, 2, &masked, 1.6, 0.4).is_none());
    }
}
