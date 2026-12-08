//! One sheet tile: hatch, field texture, particles, arrows, centerline, drone, freestream glyph, probe and axes.
use std::time::Instant;

use egui::{Align2, Color32, CornerRadius, Painter, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui, Vec2};

use crate::app::{Probe, ViewerApp};
use crate::colormap::{self, decimals_for, nice_ticks};
use crate::geometry::{aligned_axis, drone_opacity, drone_outline, fov_window, SheetFrame, Window, AXIS_NAMES, V3};
use crate::model::induced_velocity;
use crate::state::{ArrowMode, AxisUnit, OFFSET_RANGE_D, SHEET_LETTERS};
use crate::theme::{self, Palette};
use crate::tilt::pitch_deg;
use crate::ui::widgets::num;
use crate::view::{plane_equation, sample, tiles};

/// Maps in-plane coordinates to screen positions.
#[derive(Clone, Copy)]
pub struct PlaneToScreen {
    pub rect: Rect,
    pub w: Window,
}

impl PlaneToScreen {
    pub fn pos(&self, a: f32, b: f32) -> Pos2 {
        Pos2::new(
            egui::remap(a, self.w.a0..=self.w.a1, self.rect.left()..=self.rect.right()),
            egui::remap(b, self.w.b0..=self.w.b1, self.rect.bottom()..=self.rect.top()),
        )
    }

    pub fn plane(&self, p: Pos2) -> (f32, f32) {
        (
            egui::remap(p.x, self.rect.left()..=self.rect.right(), self.w.a0..=self.w.a1),
            egui::remap(p.y, self.rect.bottom()..=self.rect.top(), self.w.b0..=self.w.b1),
        )
    }
}

pub fn show(ui: &mut Ui, app: &mut ViewerApp, slot: usize, plot: Rect, pal: &Palette, per_sheet_bar: bool) {
    let now = Instant::now();
    let ctx = ui.ctx().clone();
    app.slots[slot].tile_px = plot.width() * ctx.pixels_per_point();
    let disp = app.state.display;
    let drone = app.state.drone;
    let d = drone.d_m;
    let color = theme::SHEET_COLORS[slot];

    // Draw in the field's own geometry when the plane orientation or position changed and the new field is pending,
    // so image and overlays always agree; a window change alone keeps the new window and places the old image in it.
    let params = app.state.sheets[slot];
    let desired = params.frame();
    let (frame, window) = match &app.slots[slot].field {
        Some(f) if !f.frame.approx_eq(&desired) => (f.frame, f.window),
        _ => (desired, fov_window(&desired, params.size_m)),
    };
    let map = PlaneToScreen { rect: plot, w: window };
    let response = ui.interact(plot, egui::Id::new(("sheet_tile", slot)), Sense::click());

    let painter = ui.painter_at(plot);
    painter.rect_filled(plot, CornerRadius::ZERO, pal.background);
    hatch(&painter, plot, pal.hatch);

    {
        let s = &app.slots[slot];
        if let (Some(tex), Some(f)) = (&s.texture, &s.field) {
            let r = Rect::from_two_pos(map.pos(f.window.a0, f.window.b1), map.pos(f.window.a1, f.window.b0));
            painter.image(tex.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
    }

    // White marks vanish in the white middle of the diverging map, so components get dark ones.
    let (mark, mark_halo) = if disp.quantity.is_diverging() {
        (theme::TUNNEL, Color32::from_white_alpha(140))
    } else {
        (pal.arrows, pal.arrow_halo)
    };
    if disp.animate {
        let dt = now.duration_since(app.last_frame).as_secs_f32().clamp(0.0, 0.05);
        let u_ref = drone.u_inf.max(0.25 * induced_velocity(&drone));
        let rate = window.size() / (4.0 * u_ref);
        let crate::app::SheetSlot { particles, field, disp: vel, .. } = &mut app.slots[slot];
        if let Some(f) = field {
            particles.step(f, vel, dt, rate);
            particles.draw(&painter, &map, mark);
            ctx.request_repaint();
        }
    }

    let cell_px = plot.width() / disp.arrow_density as f32;
    if slot == 0 {
        app.arrow_cell_px = cell_px;
    }
    if disp.arrows != ArrowMode::Off {
        if let Some(f) = &app.slots[slot].field {
            let vel = &app.slots[slot].disp;
            let m = disp.arrow_density as usize;
            let h = window.size() / m as f32;
            let mut shapes = Vec::with_capacity(m * m * 3);
            for i in 0..m {
                for j in 0..m {
                    let (a, b) = (window.a0 + (i as f32 + 0.5) * h, window.b0 + (j as f32 + 0.5) * h);
                    let Some(v) = sample(f, vel, a, b) else { continue };
                    let vv = V3::from(v);
                    let (qa, qb) = (vv.dot(&frame.u), vv.dot(&frame.v));
                    let q = (qa * qa + qb * qb).sqrt();
                    let speed = vv.norm();
                    if !(q > 1e-6) {
                        continue;
                    }
                    let len = match disp.arrows {
                        ArrowMode::Scaled => (0.9 * cell_px * q / app.arrow_ref).min(1.6 * cell_px),
                        _ => 0.72 * cell_px,
                    };
                    if len < 2.5 {
                        continue;
                    }
                    let alpha = (q / speed).clamp(0.25, 1.0);
                    let dir = Vec2::new(qa, -qb) / q;
                    arrow(&mut shapes, map.pos(a, b), dir, len, mark.gamma_multiply(alpha), mark_halo.gamma_multiply(alpha));
                }
            }
            painter.extend(shapes);
        }
    }

    let centerline = app.centerline().to_vec();
    draw_centerline(&painter, &frame, &map, &centerline, d, disp.centerline_projection);
    // The whole schematic is projected onto the sheet; its opacity tells how far the plane is from the drone.
    let opacity = drone_opacity(&frame, d, OFFSET_RANGE_D);
    for line in drone_outline(d, pitch_deg(&drone)) {
        draw_faded(&painter, &frame, &map, &line, f32::INFINITY, 1.4, pal.overlay.gamma_multiply(opacity), pal.halo.gamma_multiply(opacity));
    }
    freestream_glyph(&painter, plot, &frame, drone.u_inf, pal);

    // Probe: hover, else the pinned point on this sheet.
    let hover_probe = response.hover_pos().filter(|_| !app.capturing()).map(|p| {
        let (a, b) = map.plane(p);
        Probe { slot, world: frame.to_world(a, b) }
    });
    if let Some(p) = hover_probe {
        app.probe_hover = Some(p);
    }
    if response.clicked() {
        app.state.active_sheet = slot;
        app.probe_pinned = hover_probe;
    }
    let pinned = app.probe_pinned.filter(|p| p.slot == slot);
    if let Some(p) = pinned {
        let (a, b, _) = frame.to_plane(&p.world);
        let pos = map.pos(a, b);
        if plot.contains(pos) {
            painter.circle_stroke(pos, 6.0, Stroke::new(3.5, pal.halo));
            painter.circle_stroke(pos, 6.0, Stroke::new(1.8, color));
        }
    }
    if let Some(p) = hover_probe {
        let (a, b, _) = frame.to_plane(&p.world);
        let pos = map.pos(a, b);
        let c = pal.overlay.gamma_multiply(0.45);
        painter.hline(plot.x_range(), pos.y, Stroke::new(1.0, c));
        painter.vline(pos.x, plot.y_range(), Stroke::new(1.0, c));
        painter.circle_stroke(pos, 3.5, Stroke::new(1.2, pal.overlay));
    }

    // Pending: a line in the sheet color runs along the top edge while a result is overdue.
    if let Some(t) = app.slots[slot].pending_since.filter(|_| !app.capturing()) {
        if now.duration_since(t).as_millis() > 120 {
            let phase = (now.duration_since(t).as_secs_f32() * 0.9).fract();
            let w = plot.width() * 0.3;
            let x0 = plot.left() - w + phase * (plot.width() + w);
            let seg = egui::Rangef::new(x0.max(plot.left()), (x0 + w).min(plot.right()));
            painter.hline(seg, plot.top() + 1.0, Stroke::new(2.0, color));
            ctx.request_repaint();
        }
    }

    // Frame, header, axes and readout, outside the clipped plot.
    let outer = ui.painter();
    let active = app.state.active_sheet == slot;
    let highlighted = app.locator_hover == Some(slot);
    // Figures get neutral frames; on screen the active sheet is framed in its color.
    let stroke = if disp.figure_mode {
        Stroke::new(1.0, pal.frame)
    } else if active {
        Stroke::new(2.0, color)
    } else if highlighted {
        Stroke::new(2.0, color.gamma_multiply(0.6))
    } else {
        Stroke::new(1.0, pal.frame)
    };
    outer.rect_stroke(plot, CornerRadius::ZERO, stroke, StrokeKind::Outside);

    let units = disp.units;
    let header_y = plot.top() - 8.0;
    let letter = outer.text(Pos2::new(plot.left(), header_y), Align2::LEFT_BOTTOM, SHEET_LETTERS[slot], theme::medium(15.0), color);
    let plane = plane_equation(&frame, units, d).map_or_else(
        || {
            let n = frame.n;
            format!("n = ({}, {}, {}), d = {}", num(n.x, 2), num(n.y, 2), num(n.z, 2), crate::view::fmt_len(frame.d, units, d))
        },
        |eq| format!("plane {eq}"),
    );
    outer.text(Pos2::new(letter.right() + 8.0, header_y - 1.0), Align2::LEFT_BOTTOM, plane, theme::condensed(13.0), pal.text);

    axes(outer, plot, &frame, &window, units, d, pal);

    if per_sheet_bar {
        let bar = Rect::from_min_size(Pos2::new(plot.right() + 10.0, plot.top() + plot.height() * 0.15), Vec2::new(10.0, plot.height() * 0.7));
        let lut = colormap::lut(disp.map, disp.quantity.is_diverging());
        tiles::colorbar(outer, bar, &lut, app.range_of(slot, now), disp.quantity, pal, false);
        outer.text(bar.left_top() - Vec2::new(0.0, 6.0), Align2::LEFT_BOTTOM, disp.quantity.short(), theme::condensed(12.0), pal.text_weak);
    }

    let probe = hover_probe.or(pinned);
    if let (Some(p), Some(f)) = (probe, &app.slots[slot].field) {
        let (a, b, _) = f.frame.to_plane(&p.world);
        let v = sample(f, &app.slots[slot].disp, a, b);
        let text = readout(&p.world, v, units, d, hover_probe.is_none());
        outer.text(Pos2::new(plot.left(), plot.bottom() + 42.0), Align2::LEFT_TOP, text, theme::condensed(12.5), pal.text);
    }
}

/// Probe readout: position, velocity components and speed.
fn readout(p: &V3, v: Option<[f32; 3]>, units: AxisUnit, d: f32, pinned: bool) -> String {
    let pos = match units {
        AxisUnit::Meters => format!("x {}  y {}  z {} m", num(p.x, 3), num(p.y, 3), num(p.z, 3)),
        AxisUnit::D => format!(
            "x {}  y {}  z {} m  ({}, {}, {} D)",
            num(p.x, 3),
            num(p.y, 3),
            num(p.z, 3),
            num(p.x / d, 2),
            num(p.y / d, 2),
            num(p.z / d, 2)
        ),
    };
    let vel = match v {
        Some(v) => {
            let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            format!("U {}  V {}  W {}  |U| {} m/s", num(v[0], 2), num(v[1], 2), num(v[2], 2), num(s, 2))
        }
        None => "outside the model".into(),
    };
    format!("{}{pos}   ·   {vel}", if pinned { "Pinned  " } else { "" })
}

fn hatch(painter: &Painter, rect: Rect, color: Color32) {
    let stroke = Stroke::new(1.0, color);
    let span = rect.width() + rect.height();
    let mut t = 0.0;
    while t < span {
        let a = Pos2::new(rect.left() + t, rect.top());
        painter.line_segment([a, a + Vec2::new(-rect.height(), rect.height())], stroke);
        t += 8.0;
    }
}

fn arrow(shapes: &mut Vec<Shape>, center: Pos2, dir: Vec2, len: f32, color: Color32, halo: Color32) {
    let tail = center - dir * (0.5 * len);
    let tip = center + dir * (0.5 * len);
    let head = (0.4 * len).min(7.0);
    let side = Vec2::new(-dir.y, dir.x) * (0.5 * head);
    let base = tip - dir * head;
    shapes.push(Shape::line_segment([tail, base], Stroke::new(3.0, halo)));
    shapes.push(Shape::line_segment([tail, base], Stroke::new(1.2, color)));
    shapes.push(Shape::convex_polygon(vec![tip, base + side, base - side], color, Stroke::new(1.0, halo)));
}

/// Polyline whose opacity fades with the distance |δ| from the plane, reaching zero at `fade`.
/// Consecutive segments of equal (quantized) opacity are drawn as one path.
#[allow(clippy::too_many_arguments)]
fn draw_faded(painter: &Painter, frame: &SheetFrame, map: &PlaneToScreen, pts: &[V3], fade: f32, width: f32, color: Color32, halo: Color32) {
    let proj: Vec<(Pos2, f32)> = pts
        .iter()
        .map(|p| {
            let (a, b, delta) = frame.to_plane(p);
            (map.pos(a, b), delta)
        })
        .collect();
    let mut runs: Vec<(u8, Vec<Pos2>)> = Vec::new();
    for w in proj.windows(2) {
        let delta = 0.5 * (w[0].1 + w[1].1);
        let alpha = (1.0 - delta.abs() / fade).clamp(0.0, 1.0);
        let level = (alpha * 16.0).round() as u8;
        if level == 0 {
            continue;
        }
        match runs.last_mut() {
            Some((l, run)) if *l == level && run.last() == Some(&w[0].0) => run.push(w[1].0),
            _ => runs.push((level, vec![w[0].0, w[1].0])),
        }
    }
    for (level, run) in runs {
        let a = level as f32 / 16.0;
        if halo.a() > 0 {
            painter.add(Shape::line(run.clone(), Stroke::new(width + 2.0, halo.gamma_multiply(a))));
        }
        painter.add(Shape::line(run, Stroke::new(width, color.gamma_multiply(a))));
    }
}

/// Black with a thin white glow, so the centerline stands out on both ends of the colormap.
const CENTERLINE: Color32 = Color32::BLACK;
const CENTERLINE_GLOW: Color32 = Color32::from_rgba_premultiplied(170, 170, 170, 170);

fn draw_centerline(painter: &Painter, frame: &SheetFrame, map: &PlaneToScreen, pts: &[V3], d: f32, projection: bool) {
    if projection {
        let path: Vec<Pos2> = pts
            .iter()
            .map(|p| {
                let (a, b, _) = frame.to_plane(p);
                map.pos(a, b)
            })
            .collect();
        painter.extend(Shape::dashed_line(&path, Stroke::new(1.0, CENTERLINE.gamma_multiply(0.55)), 6.0, 5.0));
    }
    draw_faded(painter, frame, map, pts, 0.5 * d, 2.0, CENTERLINE, CENTERLINE_GLOW);
    // Rings where the wake center pierces the sheet.
    let eps = 1e-5 * d;
    for w in pts.windows(2) {
        let (a0, b0, d0) = frame.to_plane(&w[0]);
        let (a1, b1, d1) = frame.to_plane(&w[1]);
        if d0.abs() > eps && d1.abs() > eps && (d0 < 0.0) != (d1 < 0.0) {
            let t = d0 / (d0 - d1);
            let pos = map.pos(a0 + t * (a1 - a0), b0 + t * (b1 - b0));
            if map.rect.expand(8.0).contains(pos) {
                painter.circle_stroke(pos, 7.0, Stroke::new(4.0, CENTERLINE_GLOW));
                painter.circle_stroke(pos, 7.0, Stroke::new(2.0, CENTERLINE));
            }
        }
    }
}

/// In-plane direction of the freestream in the top-right corner, or ⊙/⊗ when it crosses the sheet.
fn freestream_glyph(painter: &Painter, plot: Rect, frame: &SheetFrame, u_inf: f32, pal: &Palette) {
    let label = if u_inf < 0.005 { "Hover".to_owned() } else { format!("U∞ {} m/s", num(u_inf, 2)) };
    let color = pal.overlay;
    let galley = painter.layout_no_wrap(label, theme::condensed(12.5), color);
    let glyph_w = if u_inf < 0.005 { 0.0 } else { 30.0 };
    let right = Pos2::new(plot.right() - 10.0, plot.top() + 16.0);
    let glyph_center = right - Vec2::new(glyph_w / 2.0, 0.0);
    let text_rect = Align2::RIGHT_CENTER.anchor_size(right - Vec2::new(glyph_w + 4.0, 0.0), galley.size());
    // A translucent pill keeps the glyph legible over arrows and the jet.
    let pill = text_rect.union(Rect::from_center_size(glyph_center, Vec2::new(glyph_w, 16.0))).expand2(Vec2::new(7.0, 3.0));
    painter.rect_filled(pill, CornerRadius::same(255), pal.background.gamma_multiply(0.72));
    painter.galley(text_rect.min, galley, color);
    if u_inf < 0.005 {
        return;
    }
    let (pa, pb) = (-frame.u.x, -frame.v.x);
    let len = (pa * pa + pb * pb).sqrt();
    if len > 0.3 {
        let dir = Vec2::new(pa, -pb) / len;
        let tail = glyph_center - dir * 12.0;
        let tip = glyph_center + dir * 12.0;
        let side = Vec2::new(-dir.y, dir.x) * 4.0;
        let base = tip - dir * 7.0;
        painter.line_segment([tail, base], Stroke::new(1.8, color));
        painter.add(Shape::convex_polygon(vec![tip, base + side, base - side], color, Stroke::NONE));
    } else {
        painter.circle_stroke(glyph_center, 6.5, Stroke::new(1.5, color));
        // Flow −x̂ towards the viewer (who looks along +n) when n_x > 0.
        if frame.n.x > 0.0 {
            painter.circle_filled(glyph_center, 2.2, color);
        } else {
            let k = 3.4;
            painter.line_segment([glyph_center - Vec2::splat(k), glyph_center + Vec2::splat(k)], Stroke::new(1.5, color));
            painter.line_segment([glyph_center + Vec2::new(-k, k), glyph_center + Vec2::new(k, -k)], Stroke::new(1.5, color));
        }
    }
}

/// Ticks of one image axis: the label and (in-plane coordinate, text) pairs. Axes aligned with a world axis show
/// that axis and its coordinates; oblique axes show the in-plane coordinate.
fn axis_ticks(e: &V3, fallback: &str, lo: f32, hi: f32, units: AxisUnit, d: f32, max_count: usize) -> (String, Vec<(f32, String)>) {
    let (name, sign) = aligned_axis(e).map_or((fallback, 1.0), |(i, s)| (AXIS_NAMES[i], s));
    let (k, unit) = match units {
        AxisUnit::Meters => (1.0, "m"),
        AxisUnit::D => (1.0 / d, "D"),
    };
    let (c0, c1) = (sign * lo * k, sign * hi * k);
    let ticks = nice_ticks(c0.min(c1), c0.max(c1), max_count);
    let step = if ticks.len() > 1 { ticks[1] - ticks[0] } else { (c1 - c0).abs() };
    let dec = decimals_for(step);
    let ticks = ticks.into_iter().map(|c| (c / k * sign, num(c, dec))).collect();
    (format!("{name} [{unit}]"), ticks)
}

fn axes(painter: &Painter, plot: Rect, frame: &SheetFrame, w: &Window, units: AxisUnit, d: f32, pal: &Palette) {
    let map = PlaneToScreen { rect: plot, w: *w };
    let stroke = Stroke::new(1.0, pal.frame);
    let font = theme::condensed(12.0);
    let (label, ticks) = axis_ticks(&frame.u, "u", w.a0, w.a1, units, d, ((plot.width() / 70.0) as usize).max(2));
    for (a, text) in ticks {
        let x = map.pos(a, w.b0).x;
        painter.line_segment([Pos2::new(x, plot.bottom()), Pos2::new(x, plot.bottom() + 4.0)], stroke);
        painter.text(Pos2::new(x, plot.bottom() + 5.0), Align2::CENTER_TOP, text, font.clone(), pal.text_weak);
    }
    painter.text(Pos2::new(plot.center().x, plot.bottom() + 21.0), Align2::CENTER_TOP, label, font.clone(), pal.text_weak);

    let (label, ticks) = axis_ticks(&frame.v, "v", w.b0, w.b1, units, d, ((plot.height() / 50.0) as usize).max(2));
    for (b, text) in ticks {
        let y = map.pos(w.a0, b).y;
        painter.line_segment([Pos2::new(plot.left() - 4.0, y), Pos2::new(plot.left(), y)], stroke);
        painter.text(Pos2::new(plot.left() - 6.0, y), Align2::RIGHT_CENTER, text, font.clone(), pal.text_weak);
    }
    let galley = painter.layout_no_wrap(label, font, pal.text_weak);
    let pos = Pos2::new(plot.left() - 46.0, plot.center().y + galley.size().x / 2.0);
    painter.add(egui::epaint::TextShape::new(pos, galley, pal.text_weak).with_angle(-std::f32::consts::FRAC_PI_2));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{SheetParams, SheetPreset};

    #[test]
    fn rear_view_horizontal_axis_reads_y_decreasing_to_the_right() {
        let mut s = SheetParams { azimuth_deg: 0.0, elevation_deg: 0.0, offset_m: 0.0, size_m: 1.0 };
        SheetPreset::Rear.apply(&mut s, 0.1);
        let f = s.frame();
        let w = fov_window(&f, 1.0);
        let (label, ticks) = axis_ticks(&f.u, "u", w.a0, w.a1, AxisUnit::Meters, 0.1, 5);
        assert_eq!(label, "y [m]");
        // Increasing a (to the right) shows decreasing y.
        let first = ticks.first().unwrap();
        let last = ticks.last().unwrap();
        assert!(first.0 > last.0);
        assert_eq!(first.1, "−0.4");
    }

    #[test]
    fn plane_to_screen_round_trip() {
        let map = PlaneToScreen {
            rect: Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::splat(200.0)),
            w: Window { a0: -0.75, a1: 0.25, b0: -0.75, b1: 0.25 },
        };
        let p = map.pos(0.0, 0.0);
        assert!((p.x - 160.0).abs() < 1e-3 && (p.y - 70.0).abs() < 1e-3);
        let (a, b) = map.plane(p);
        assert!(a.abs() < 1e-5 && b.abs() < 1e-5);
    }
}
