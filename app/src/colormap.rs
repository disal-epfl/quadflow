//! Lookup tables, scalar quantities, automatic ranges, tick generation and colorizing.
use std::time::Instant;

use egui::Color32;

use crate::geometry::SheetFrame;
use crate::state::{ColorMap, ColorQuantity};

pub type Lut = [[u8; 4]; 256];

/// 256-entry table of the colormap; components use a diverging blue–white–red map instead.
pub fn lut(map: ColorMap, diverging: bool) -> Lut {
    let gradient = if diverging {
        colorous::RED_BLUE
    } else {
        match map {
            ColorMap::Plasma => colorous::PLASMA,
            ColorMap::Viridis => colorous::VIRIDIS,
            ColorMap::Inferno => colorous::INFERNO,
            ColorMap::Cividis => colorous::CIVIDIS,
        }
    };
    std::array::from_fn(|i| {
        let t = i as f64 / 255.0;
        // RED_BLUE runs red → blue; flip it so negative values are blue.
        let c = gradient.eval_continuous(if diverging { 1.0 - t } else { t });
        [c.r, c.g, c.b, 255]
    })
}

pub fn lut_color(lut: &Lut, t: f32) -> Color32 {
    let [r, g, b, _] = lut[(t.clamp(0.0, 1.0) * 255.0).round() as usize];
    Color32::from_rgb(r, g, b)
}

/// The scalar shown by the colors, from the total velocity in the paper's frame.
pub fn scalar(q: ColorQuantity, frame: &SheetFrame, u_inf: f32, v: &[f32; 3]) -> f32 {
    match q {
        ColorQuantity::Speed => (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(),
        ColorQuantity::InducedSpeed => {
            let u = v[0] + u_inf;
            (u * u + v[1] * v[1] + v[2] * v[2]).sqrt()
        }
        ColorQuantity::InPlaneSpeed => {
            let qa = v[0] * frame.u.x + v[1] * frame.u.y + v[2] * frame.u.z;
            let qb = v[0] * frame.v.x + v[1] * frame.v.y + v[2] * frame.v.z;
            (qa * qa + qb * qb).sqrt()
        }
        ColorQuantity::U => v[0],
        ColorQuantity::V => v[1],
        ColorQuantity::W => v[2],
    }
}

/// Value at quantile `q` ∈ [0, 1] in linear time; `values` is reordered.
pub fn quantile(values: &mut [f32], q: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let k = ((values.len() - 1) as f32 * q).round() as usize;
    let (_, v, _) = values.select_nth_unstable_by(k, f32::total_cmp);
    Some(*v)
}

/// Smallest 1-2-5 number ≥ x.
pub fn nice_ceil(x: f32) -> f32 {
    if !(x > 0.0) {
        return 0.0;
    }
    let p = 10f32.powf(x.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * p >= x * (1.0 - 1e-6) {
            return m * p;
        }
    }
    10.0 * p
}

/// Largest 1-2-5 number ≤ x.
pub fn nice_floor(x: f32) -> f32 {
    if !(x > 0.0) {
        return 0.0;
    }
    let p = 10f32.powf(x.log10().floor());
    for m in [5.0, 2.0, 1.0] {
        if m * p <= x * (1.0 + 1e-6) {
            return m * p;
        }
    }
    p
}

/// Round x up to a multiple of a 1-2-5 step of at most a tenth of its size (5.13 → 5.5, 0.87 → 0.9).
pub fn round_up_125(x: f32) -> f32 {
    if !(x > 0.0) {
        return 0.0;
    }
    let step = nice_floor(x / 10.0);
    (x / step - 1e-4).ceil() * step
}

/// Automatic color range: the 99.5th percentile, rounded to a 1-2-5 step; symmetric for components.
pub fn auto_range(values: &mut [f32], diverging: bool) -> (f32, f32) {
    if diverging {
        for v in values.iter_mut() {
            *v = v.abs();
        }
    }
    let hi = round_up_125(quantile(values, 0.995).unwrap_or(1.0)).max(0.1);
    if diverging { (-hi, hi) } else { (0.0, hi) }
}

/// Ticks at 1-2-5 steps within [lo, hi], at most about `max_count` of them.
pub fn nice_ticks(lo: f32, hi: f32, max_count: usize) -> Vec<f32> {
    if !(hi > lo) || max_count == 0 {
        return Vec::new();
    }
    let step = nice_ceil((hi - lo) / max_count.max(1) as f32);
    let first = (lo / step - 1e-4).ceil() as i64;
    let last = (hi / step + 1e-4).floor() as i64;
    (first..=last).map(|i| i as f32 * step).map(|v| if v.abs() < step * 1e-4 { 0.0 } else { v }).collect()
}

/// Number of decimals that shows every tick of a step distinctly.
pub fn decimals_for(step: f32) -> usize {
    if !(step > 0.0) {
        return 2;
    }
    (-(step.log10() - 1e-4).floor()).max(0.0) as usize
}

/// Colorize a field: NaN stays transparent so the hatch shows through. Texture row 0 is the top edge.
pub fn colorize(vel: &[[f32; 3]], n: usize, scalar: impl Fn(&[f32; 3]) -> f32, lut: &Lut, (lo, hi): (f32, f32)) -> egui::ColorImage {
    let mut rgba = vec![0u8; n * n * 4];
    let inv = 1.0 / (hi - lo).max(1e-9);
    for k in 0..n {
        let row = n - 1 - k;
        for j in 0..n {
            let s = scalar(&vel[k * n + j]);
            if s.is_finite() {
                let t = ((s - lo) * inv).clamp(0.0, 1.0);
                rgba[(row * n + j) * 4..][..4].copy_from_slice(&lut[(t * 255.0).round() as usize]);
            }
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([n, n], &rgba)
}

/// A color range that eases to its target over 150 ms, and while dragging only follows changes larger than 8 %.
#[derive(Clone, Copy, Debug)]
pub struct AnimatedRange {
    from: (f32, f32),
    to: (f32, f32),
    start: Option<Instant>,
}

const EASE_SECONDS: f32 = 0.15;

impl AnimatedRange {
    pub fn new(r: (f32, f32)) -> Self {
        Self { from: r, to: r, start: None }
    }

    pub fn target(&self) -> (f32, f32) {
        self.to
    }

    pub fn update(&mut self, target: (f32, f32), dragging: bool, now: Instant) {
        if target == self.to {
            return;
        }
        let span = (self.to.1 - self.to.0).abs().max(1e-6);
        let change = (target.0 - self.to.0).abs().max((target.1 - self.to.1).abs()) / span;
        if dragging && change <= 0.08 {
            return;
        }
        self.from = self.current(now);
        self.to = target;
        self.start = Some(now);
    }

    /// Jump without easing (fixed ranges).
    pub fn set(&mut self, r: (f32, f32)) {
        *self = Self::new(r);
    }

    pub fn current(&self, now: Instant) -> (f32, f32) {
        let Some(start) = self.start else { return self.to };
        let t = (now.duration_since(start).as_secs_f32() / EASE_SECONDS).min(1.0);
        let e = 1.0 - (1.0 - t).powi(3);
        (self.from.0 + (self.to.0 - self.from.0) * e, self.from.1 + (self.to.1 - self.from.1) * e)
    }

    pub fn is_animating(&self, now: Instant) -> bool {
        self.start.is_some_and(|s| now.duration_since(s).as_secs_f32() < EASE_SECONDS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_numbers() {
        assert_eq!(nice_ceil(3.2), 5.0);
        assert_eq!(nice_ceil(0.11), 0.2);
        assert_eq!(nice_ceil(1.0), 1.0);
        assert_eq!(nice_floor(0.513), 0.5);
        assert!((nice_floor(0.087) - 0.05).abs() < 1e-7);
        assert!((round_up_125(5.13) - 5.5).abs() < 1e-5);
        assert!((round_up_125(0.87) - 0.9).abs() < 1e-5);
        assert!((round_up_125(4.0) - 4.0).abs() < 1e-5);
    }

    #[test]
    fn ticks() {
        assert_eq!(nice_ticks(-0.75, 0.25, 5), vec![-0.6, -0.4, -0.2, 0.0, 0.2]);
        assert_eq!(nice_ticks(0.0, 10.0, 5), vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
        assert_eq!(decimals_for(0.2), 1);
        assert_eq!(decimals_for(0.05), 2);
        assert_eq!(decimals_for(2.0), 0);
    }

    #[test]
    fn quantile_and_auto_range() {
        let mut v: Vec<f32> = (0..1000).map(|i| i as f32 / 100.0).collect();
        let (lo, hi) = auto_range(&mut v, false);
        assert_eq!(lo, 0.0);
        assert!((hi - 10.0).abs() < 1e-4);
        let mut v = vec![-3.0, 1.0, 2.0];
        let (lo, hi) = auto_range(&mut v, true);
        assert_eq!(lo, -hi);
        assert!(hi >= 3.0);
    }

    #[test]
    fn colorize_flips_rows_and_keeps_nan_transparent() {
        let lut = lut(ColorMap::Plasma, false);
        let vel = [[0.0, 0.0, 0.0], [f32::NAN; 3], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let img = colorize(&vel, 2, |v| v[0], &lut, (0.0, 1.0));
        // Bottom row of the field (k = 0) is the last texture row.
        assert_eq!(img.pixels[2], Color32::from_rgb(lut[0][0], lut[0][1], lut[0][2]));
        assert_eq!(img.pixels[3].a(), 0);
        assert_eq!(img.pixels[0], Color32::from_rgb(lut[255][0], lut[255][1], lut[255][2]));
    }

    #[test]
    fn range_easing_ignores_small_changes_while_dragging() {
        let t0 = Instant::now();
        let mut r = AnimatedRange::new((0.0, 10.0));
        r.update((0.0, 10.5), true, t0);
        assert_eq!(r.target(), (0.0, 10.0));
        r.update((0.0, 10.5), false, t0);
        assert_eq!(r.target(), (0.0, 10.5));
        assert_eq!(r.current(t0), (0.0, 10.0));
        assert_eq!(r.current(t0 + std::time::Duration::from_millis(200)), (0.0, 10.5));
    }
}
