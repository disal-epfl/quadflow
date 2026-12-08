//! 3D sheet locator: an orthographic view of the drone, the wake centerline, the CFD box and the visible sheets.
use egui::{Align2, Color32, CornerRadius, Painter, Pos2, Sense, Shape, Stroke, Ui, Vec2};

use crate::app::ViewerApp;
use crate::geometry::{cfd_box_edges, drone_outline, fov_window, SheetFrame, AXIS_NAMES, V3};
use crate::theme;
use crate::tilt::pitch_deg;
use crate::ui::fov_panel::letter_badge;

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub az_deg: f32,
    pub el_deg: f32,
}

impl Default for OrbitCamera {
    /// Looks from behind, the drone's right and above.
    fn default() -> Self {
        Self { az_deg: 60.0, el_deg: -25.0 }
    }
}

impl OrbitCamera {
    pub fn frame(&self) -> SheetFrame {
        SheetFrame::from_angles(self.az_deg, self.el_deg, 0.0)
    }

    pub fn drag(&mut self, delta: Vec2) {
        self.az_deg = (self.az_deg - 0.4 * delta.x + 180.0).rem_euclid(360.0) - 180.0;
        self.el_deg = (self.el_deg + 0.4 * delta.y).clamp(-89.0, 89.0);
    }
}

/// Orthographic projection: screen position and depth (larger is farther).
struct Projector {
    cam: SheetFrame,
    scale: f32,
    offset: Vec2,
}

impl Projector {
    fn raw(cam: &SheetFrame, p: &V3) -> Vec2 {
        Vec2::new(p.dot(&cam.u), -p.dot(&cam.v))
    }

    fn pos(&self, p: &V3) -> Pos2 {
        Pos2::ZERO + Self::raw(&self.cam, p) * self.scale + self.offset
    }

    fn depth(&self, p: &V3) -> f32 {
        p.dot(&self.cam.n)
    }
}

fn inside_convex(poly: &[Pos2], p: Pos2) -> bool {
    let mut sign = 0.0f32;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let cross = (b - a).x * (p - a).y - (b - a).y * (p - a).x;
        if cross.abs() < 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign {
            return false;
        }
    }
    sign != 0.0
}

pub fn show(ui: &mut Ui, app: &mut ViewerApp) {
    let width = ui.available_width();
    let height = (width * 0.62).clamp(180.0, 280.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    if response.dragged() {
        app.camera.drag(response.drag_delta());
    }
    if response.double_clicked() {
        app.camera = OrbitCamera::default();
    }
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(3), theme::TUNNEL);

    let d = app.state.drone.d_m;
    let cam = app.camera.frame();
    let count = app.state.sheet_count;
    let quads: Vec<(usize, [V3; 4])> = (0..count)
        .map(|slot| {
            let s = &app.state.sheets[slot];
            let f = s.frame();
            let w = fov_window(&f, s.size_m);
            (slot, w.corners().map(|(a, b)| f.to_world(a, b)))
        })
        .collect();

    // Fit all visible windows and the drone.
    let mut lo = Vec2::splat(f32::INFINITY);
    let mut hi = Vec2::splat(f32::NEG_INFINITY);
    let drone_box = [V3::new(-0.6 * d, -0.6 * d, -0.2 * d), V3::new(0.6 * d, 0.6 * d, 0.2 * d)];
    let extra = drone_box.iter().flat_map(|c| {
        [V3::new(c.x, c.y, c.z), V3::new(-c.x, c.y, c.z), V3::new(c.x, -c.y, c.z), V3::new(c.x, c.y, -c.z)]
    });
    for p in quads.iter().flat_map(|(_, q)| q.iter().copied()).chain(extra) {
        let r = Projector::raw(&cam, &p);
        lo = lo.min(r);
        hi = hi.max(r);
    }
    let span = (hi - lo).max(Vec2::splat(1e-3));
    let inner = rect.shrink(18.0);
    let scale = (inner.width() / span.x).min(inner.height() / span.y);
    let offset = rect.center().to_vec2() - (lo + hi) / 2.0 * scale;
    let proj = Projector { cam, scale, offset };
    let world_extent = quads.iter().map(|(slot, _)| app.state.sheets[*slot].size_m).fold(2.0 * d, f32::max);

    // CFD box, faint and dashed.
    for [a, b] in cfd_box_edges(d) {
        painter.extend(Shape::dashed_line(&[proj.pos(&a), proj.pos(&b)], Stroke::new(1.0, theme::RULE), 4.0, 4.0));
    }

    // Sheets from far to near.
    let mut order: Vec<(usize, [V3; 4], f32)> = quads
        .iter()
        .map(|(slot, q)| (*slot, *q, proj.depth(&((q[0] + q[1] + q[2] + q[3]) / 4.0))))
        .collect();
    order.sort_by(|a, b| b.2.total_cmp(&a.2));
    let pointer = response.hover_pos();
    let hovered = pointer.and_then(|p| {
        order.iter().rev().find(|(_, q, _)| inside_convex(&q.map(|c| proj.pos(&c)), p)).map(|(slot, _, _)| *slot)
    });
    app.locator_hover = hovered;
    for (slot, q, _) in &order {
        let c = theme::SHEET_COLORS[*slot];
        let poly: Vec<Pos2> = q.iter().map(|p| proj.pos(p)).collect();
        let emphasized = hovered == Some(*slot) || app.state.active_sheet == *slot;
        let fill = c.gamma_multiply(if emphasized { 0.28 } else { 0.16 });
        let width = if app.state.active_sheet == *slot { 2.0 } else { 1.2 };
        painter.add(Shape::convex_polygon(poly, fill, Stroke::new(width, c.gamma_multiply(0.9))));
    }

    // Centerline, drone and freestream arrows on top.
    let centerline: Vec<Pos2> = app.centerline().iter().map(|p| proj.pos(p)).collect();
    painter.add(Shape::line(centerline, Stroke::new(1.6, theme::CHALK.gamma_multiply(0.9))));
    for line in drone_outline(d, pitch_deg(&app.state.drone)) {
        painter.add(Shape::line(line.iter().map(|p| proj.pos(p)).collect(), Stroke::new(1.2, theme::CHALK)));
    }
    let e = world_extent;
    for y in [-0.12, 0.0, 0.12] {
        let from = V3::new(0.42 * e, y * e, 0.12 * e);
        let to = V3::new(0.27 * e, y * e, 0.12 * e);
        arrow(&painter, proj.pos(&from), proj.pos(&to), theme::GRAPHITE);
    }
    if app.state.drone.u_inf > 0.005 {
        let label_at = proj.pos(&V3::new(0.42 * e, 0.12 * e, 0.12 * e));
        painter.text(label_at + Vec2::new(4.0, 0.0), Align2::LEFT_CENTER, "U∞", theme::condensed(12.0), theme::GRAPHITE);
    }

    for (slot, q, _) in &order {
        letter_badge(&painter, proj.pos(&q[2]), *slot);
    }
    if let Some(p) = app.probe_pinned {
        let pos = proj.pos(&p.world);
        painter.circle_filled(pos, 3.5, theme::SHEET_COLORS[p.slot]);
        painter.circle_stroke(pos, 3.5, Stroke::new(1.0, theme::TUNNEL));
    }

    triad(&painter, rect.left_bottom() + Vec2::new(24.0, -24.0), &cam);
    if response.hovered() {
        let hint = if hovered.is_some() { "click to edit" } else { "drag to orbit, double-click to reset" };
        painter.text(rect.right_bottom() - Vec2::new(8.0, 6.0), Align2::RIGHT_BOTTOM, hint, theme::condensed(11.5), theme::GRAPHITE);
    }
    if response.clicked() {
        if let Some(slot) = hovered {
            app.state.active_sheet = slot;
        }
    }
    if response.dragged() || hovered.is_some() {
        ui.ctx().set_cursor_icon(if response.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::PointingHand });
    }
}

fn arrow(painter: &Painter, from: Pos2, to: Pos2, color: Color32) {
    let d = to - from;
    let len = d.length();
    if len < 3.0 {
        return;
    }
    let dir = d / len;
    let head = (0.35 * len).min(6.0);
    let side = Vec2::new(-dir.y, dir.x) * head * 0.5;
    let base = to - dir * head;
    painter.line_segment([from, base], Stroke::new(1.2, color));
    painter.add(Shape::convex_polygon(vec![to, base + side, base - side], color, Stroke::NONE));
}

/// Axis triad in the corner.
fn triad(painter: &Painter, origin: Pos2, cam: &SheetFrame) {
    let colors = [Color32::from_rgb(0xFF, 0x8A, 0x80), Color32::from_rgb(0x8A, 0xE0, 0x9A), Color32::from_rgb(0x8A, 0xB8, 0xFF)];
    for (i, name) in AXIS_NAMES.iter().enumerate() {
        let mut e = V3::zeros();
        e[i] = 1.0;
        let dir = Vec2::new(e.dot(&cam.u), -e.dot(&cam.v));
        let tip = origin + dir * 16.0;
        painter.line_segment([origin, tip], Stroke::new(1.4, colors[i].gamma_multiply(0.85)));
        let label = origin + dir * 16.0 + dir.normalized() * 7.0;
        if dir.length() > 0.15 {
            painter.text(label, Align2::CENTER_CENTER, *name, theme::condensed(11.5), colors[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convex_hit_test() {
        let sq = [Pos2::new(0.0, 0.0), Pos2::new(10.0, 0.0), Pos2::new(10.0, 10.0), Pos2::new(0.0, 10.0)];
        assert!(inside_convex(&sq, Pos2::new(5.0, 5.0)));
        assert!(!inside_convex(&sq, Pos2::new(15.0, 5.0)));
        let degenerate = [Pos2::ZERO, Pos2::new(10.0, 0.0), Pos2::new(10.0, 0.0), Pos2::ZERO];
        assert!(!inside_convex(&degenerate, Pos2::new(5.0, 0.0)));
    }

    #[test]
    fn default_camera_looks_from_behind_right_and_above() {
        let cam = OrbitCamera::default().frame();
        // The viewer sits on the −n side.
        assert!(cam.n.x > 0.0 && cam.n.y > 0.0 && cam.n.z < 0.0);
    }
}
