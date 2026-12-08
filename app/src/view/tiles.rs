//! Tiling of the visible sheets, the shared colorbar, the empty state and the performance overlay.
use std::time::Instant;

use egui::{Align2, Color32, CornerRadius, Mesh, Painter, Pos2, Rect, Stroke, Ui, Vec2};

use crate::app::ViewerApp;
use crate::colormap::{self, decimals_for, lut_color, nice_ticks, Lut};
use crate::state::{ArrowMode, ColorQuantity, RangeMode};
use crate::theme::{self, Palette};
use crate::ui::widgets::num;
use crate::view::sheet_view;

/// Room around each plot square for the header, the axes and the probe readout.
pub const LEFT: f32 = 50.0;
pub const RIGHT: f32 = 10.0;
pub const PER_SHEET_BAR: f32 = 56.0;
pub const TOP: f32 = 28.0;
pub const BOTTOM: f32 = 60.0;
const GAP: f32 = 16.0;
const COLORBAR_WIDTH: f32 = 86.0;

/// Largest square plots for n sheets in `avail`, centered; `margin` reserves room around each plot,
/// of which `offset` lies left of and above it. A short last row is centered.
pub fn tile_rects(avail: Rect, n: usize, gap: f32, margin: Vec2, offset: Vec2) -> Vec<Rect> {
    let (mut best_side, mut best_cols) = (0.0f32, 1);
    for cols in 1..=n.max(1) {
        let rows = n.div_ceil(cols);
        let w = (avail.width() - gap * (cols - 1) as f32) / cols as f32 - margin.x;
        let h = (avail.height() - gap * (rows - 1) as f32) / rows as f32 - margin.y;
        if w.min(h) > best_side {
            (best_side, best_cols) = (w.min(h), cols);
        }
    }
    let side = best_side.max(40.0);
    let rows = n.div_ceil(best_cols);
    let cell = Vec2::new(side + margin.x, side + margin.y);
    let total = Vec2::new(best_cols as f32 * cell.x + (best_cols - 1) as f32 * gap, rows as f32 * cell.y + (rows - 1) as f32 * gap);
    let origin = avail.center() - total / 2.0;
    (0..n)
        .map(|i| {
            let (r, c) = (i / best_cols, i % best_cols);
            let in_row = best_cols.min(n - r * best_cols);
            let shift = (best_cols - in_row) as f32 * (cell.x + gap) / 2.0;
            let min = origin + Vec2::new(shift + c as f32 * (cell.x + gap), r as f32 * (cell.y + gap)) + offset;
            Rect::from_min_size(min, Vec2::splat(side))
        })
        .collect()
}

pub fn show(ui: &mut Ui, app: &mut ViewerApp, pal: &Palette) {
    let rect = ui.max_rect();
    app.viz_rect = rect;
    app.probe_hover = None;
    let ctx = ui.ctx().clone();
    let now = Instant::now();

    if app.model.is_none() {
        empty_state(ui, app, rect);
    } else {
        let disp = app.state.display;
        let per_sheet = disp.range_mode == RangeMode::AutoPerSheet;
        let bar = if per_sheet { 0.0 } else { COLORBAR_WIDTH };
        let area = Rect::from_min_max(rect.min + Vec2::new(12.0, 8.0), rect.max - Vec2::new(12.0 + bar, 4.0));
        let margin = Vec2::new(LEFT + RIGHT + if per_sheet { PER_SHEET_BAR } else { 0.0 }, TOP + BOTTOM);
        let n = app.state.sheet_count;
        let plots = tile_rects(area, n, GAP, margin, Vec2::new(LEFT, TOP));
        for (slot, plot) in plots.into_iter().enumerate() {
            sheet_view::show(ui, app, slot, plot, pal, per_sheet);
        }

        let painter = ui.painter_at(rect);
        let lut = colormap::lut(disp.map, disp.quantity.is_diverging());
        if !per_sheet {
            let h = (rect.height() * 0.55).clamp(120.0, 380.0);
            let bar_rect = Rect::from_min_size(Pos2::new(rect.right() - bar + 6.0, rect.center().y - h / 2.0), Vec2::new(14.0, h));
            colorbar(&painter, bar_rect, &lut, app.shared_range.current(now), disp.quantity, pal, true);
            if disp.arrows == ArrowMode::Scaled {
                arrow_legend(&painter, Pos2::new(bar_rect.left(), bar_rect.bottom() + 34.0), app, pal);
            }
        } else if disp.arrows == ArrowMode::Scaled {
            arrow_legend(&painter, Pos2::new(rect.right() - 150.0, rect.bottom() - 14.0), app, pal);
        }
        if app.show_perf {
            perf_overlay(&painter, rect, app);
        }
    }

    let painter = ui.painter_at(rect);
    if app.capturing() {
        return;
    }
    if let Some((msg, _)) = &app.status {
        let galley = painter.layout_no_wrap(msg.clone(), theme::regular(13.0), theme::CHALK);
        let r = Rect::from_center_size(Pos2::new(rect.center().x, rect.bottom() - 24.0), galley.size() + Vec2::new(24.0, 10.0));
        painter.rect(r, CornerRadius::same(255), theme::PLATE, Stroke::new(1.0, theme::RULE), egui::StrokeKind::Inside);
        painter.galley(r.min + Vec2::new(12.0, 5.0), galley, theme::CHALK);
    }
    if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
        painter.rect_filled(rect, CornerRadius::ZERO, theme::TUNNEL.gamma_multiply(0.85));
        painter.rect_stroke(rect.shrink(8.0), CornerRadius::same(3), Stroke::new(2.0, theme::SHEET_COLORS[1]), egui::StrokeKind::Inside);
        painter.text(rect.center(), Align2::CENTER_CENTER, "Drop to open the model", theme::medium(18.0), theme::CHALK);
    }
}

fn empty_state(ui: &mut Ui, app: &mut ViewerApp, rect: Rect) {
    let center = rect.center();
    let painter = ui.painter_at(rect);
    let (title, detail) = if let Some(p) = &app.loading {
        (format!("Loading {}…", crate::app::file_name(p)), "Reading the model on the compute thread".to_owned())
    } else {
        ("Open a model file to see the airflow".to_owned(), "QuadFlow .npz model, or drop one onto the window".to_owned())
    };
    painter.text(center - Vec2::new(0.0, 46.0), Align2::CENTER_CENTER, title, theme::medium(18.0), theme::CHALK);
    painter.text(center - Vec2::new(0.0, 20.0), Align2::CENTER_CENTER, detail, theme::regular(13.0), theme::GRAPHITE);
    if app.loading.is_some() {
        ui.put(Rect::from_center_size(center + Vec2::new(0.0, 16.0), Vec2::splat(22.0)), egui::Spinner::new());
        return;
    }
    let button = Rect::from_center_size(center + Vec2::new(0.0, 18.0), Vec2::new(140.0, 28.0));
    if ui.put(button, egui::Button::new("Open model…")).clicked() {
        app.open_model_dialog();
    }
    if let Some(e) = &app.load_error {
        let galley = painter.layout(e.clone(), theme::regular(13.0), theme::SHEET_COLORS[2], 520.0);
        painter.galley(Pos2::new(center.x - galley.size().x / 2.0, center.y + 48.0), galley, theme::SHEET_COLORS[2]);
    }
}

/// Unit of the colored quantity.
pub fn quantity_title(q: ColorQuantity) -> String {
    format!("{} [m/s]", q.short())
}

/// Vertical gradient bar with ticks; `title` draws the quantity above it.
pub fn colorbar(painter: &Painter, bar: Rect, lut: &Lut, (lo, hi): (f32, f32), q: ColorQuantity, pal: &Palette, title: bool) {
    let mut mesh = Mesh::default();
    const STEPS: usize = 96;
    for i in 0..STEPS {
        let t0 = i as f32 / STEPS as f32;
        let t1 = (i + 1) as f32 / STEPS as f32;
        let r = Rect::from_x_y_ranges(bar.x_range(), (bar.bottom() - t1 * bar.height())..=(bar.bottom() - t0 * bar.height()));
        mesh.add_colored_rect(r, lut_color(lut, (t0 + t1) / 2.0));
    }
    painter.add(mesh);
    painter.rect_stroke(bar, CornerRadius::ZERO, Stroke::new(1.0, pal.frame), egui::StrokeKind::Outside);
    if title {
        painter.text(bar.left_top() - Vec2::new(0.0, 10.0), Align2::LEFT_BOTTOM, quantity_title(q), theme::condensed(13.0), pal.text);
    }
    let max_ticks = ((bar.height() / 34.0) as usize).clamp(2, 8);
    let ticks = nice_ticks(lo, hi, max_ticks);
    let step = if ticks.len() > 1 { ticks[1] - ticks[0] } else { hi - lo };
    let dec = decimals_for(step);
    for t in ticks {
        let y = egui::remap(t, lo..=hi, bar.bottom()..=bar.top());
        painter.line_segment([Pos2::new(bar.right(), y), Pos2::new(bar.right() + 4.0, y)], Stroke::new(1.0, pal.frame));
        painter.text(Pos2::new(bar.right() + 7.0, y), Align2::LEFT_CENTER, num(t, dec), theme::condensed(12.0), pal.text_weak);
    }
}

fn arrow_legend(painter: &Painter, pos: Pos2, app: &ViewerApp, pal: &Palette) {
    let len = app.arrow_cell_px * 0.9;
    let from = pos;
    let to = pos + Vec2::new(len, 0.0);
    let head = (0.4 * len).min(7.0);
    painter.line_segment([from, to - Vec2::new(head, 0.0)], Stroke::new(1.4, pal.text));
    painter.add(egui::Shape::convex_polygon(
        vec![to, to - Vec2::new(head, head * 0.5), to - Vec2::new(head, -head * 0.5)],
        pal.text,
        Stroke::NONE,
    ));
    painter.text(to + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, format!("{} m/s", num(app.arrow_ref, 1)), theme::condensed(12.0), pal.text_weak);
}

fn perf_overlay(painter: &Painter, rect: Rect, app: &ViewerApp) {
    let s = &app.stats;
    let ns = |c: Option<f32>| c.map_or("–".into(), |c| format!("{:.0} ns", c * 1e6));
    let lines = [
        format!("Points per update   {}", s.last_points),
        format!("Compute time        {:.1} ms ({})", s.last_ms, if s.last_exact { "exact" } else { "warm start" }),
        format!("Per point           {} exact, {} warm", ns(s.ms_per_point_exact), ns(s.ms_per_point_warm)),
        format!("Frame rate          {:.0} fps", s.fps()),
        format!("Model load          {:.0} ms", s.load_ms),
    ];
    let text = lines.join("\n");
    let galley = painter.layout_no_wrap(text, egui::FontId::monospace(12.0), theme::CHALK);
    let size = galley.size() + Vec2::new(16.0, 12.0);
    let r = Rect::from_min_size(Pos2::new(rect.left() + 10.0, rect.bottom() - 10.0 - size.y), size);
    painter.rect(r, CornerRadius::same(3), Color32::from_rgba_unmultiplied(0x12, 0x14, 0x29, 230), Stroke::new(1.0, theme::RULE), egui::StrokeKind::Inside);
    painter.galley(r.min + Vec2::new(8.0, 6.0), galley, theme::CHALK);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiling_maximizes_the_tile() {
        let wide = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 500.0));
        let rects = tile_rects(wide, 2, 10.0, Vec2::ZERO, Vec2::ZERO);
        assert!((rects[0].top() - rects[1].top()).abs() < 1e-3, "two sheets side by side on a wide window");
        let square = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 800.0));
        let rects = tile_rects(square, 3, 0.0, Vec2::ZERO, Vec2::ZERO);
        assert!((rects[0].width() - 400.0).abs() < 1e-3, "2 + 1 arrangement");
        assert!((rects[2].center().x - 400.0).abs() < 1e-3, "short last row is centered");
        let one = tile_rects(square, 1, 0.0, Vec2::ZERO, Vec2::ZERO);
        assert!((one[0].width() - 800.0).abs() < 1e-3);
    }
}
