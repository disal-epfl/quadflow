//! Field of view panel: 3D sheet locator, sheet count and one row per sheet with presets and sliders.
use egui::{Align2, CornerRadius, RichText, Sense, Ui, Vec2};

use crate::app::ViewerApp;
use crate::geometry::FIT_SIZE_D;
use crate::state::{default_sheet, SheetPreset, OFFSET_RANGE_D, SHEET_LETTERS, SIZE_RANGE_M};
use crate::theme;
use crate::ui::widgets::{num, segmented, weak, SliderRow};
use crate::view::{self, fmt_len};

pub fn show(ui: &mut Ui, app: &mut ViewerApp) {
    ui.label(RichText::new("Field of view").font(theme::medium(15.0)).color(theme::CHALK));
    ui.add_space(4.0);
    view::locator::show(ui, app);
    ui.add_space(6.0);

    ui.horizontal(|ui| {
        ui.label("Sheets");
        ui.add_space(ui.available_width() - 3.0 * 38.0 - 4.0);
        let mut count = app.state.sheet_count;
        if segmented(ui, &mut count, &[(1, "1"), (2, "2"), (3, "3")], 38.0) {
            app.state.sheet_count = count;
            app.state.active_sheet = app.state.active_sheet.min(count - 1);
        }
    });
    ui.add_space(4.0);

    for slot in 0..app.state.sheet_count {
        if slot == app.state.active_sheet {
            active_row(ui, app, slot);
        } else {
            collapsed_row(ui, app, slot);
        }
        ui.add_space(4.0);
    }

    ui.add_space(2.0);
    ui.checkbox(&mut app.state.scale_with_drone, "Scale geometry with drone").on_hover_text(
        "Rescale every offset and size when D changes, which keeps the same view in wake units while comparing drones.",
    );
}

/// One-line summary such as "Rear, x = −0.20 m, 0.91 m".
pub fn summary(app: &ViewerApp, slot: usize) -> String {
    let s = &app.state.sheets[slot];
    let (units, d) = (app.state.display.units, app.state.drone.d_m);
    let name = SheetPreset::of(s).map_or("Oblique", SheetPreset::label);
    let plane = view::plane_equation(&s.frame(), units, d).unwrap_or_else(|| format!("d = {}", fmt_len(s.offset_m, units, d)));
    format!("{name}, {plane}, {}", fmt_len(s.size_m, units, d))
}

/// A row with the sheet's colored bar on the left.
fn sheet_frame<R>(ui: &mut Ui, slot: usize, active: bool, add: impl FnOnce(&mut Ui) -> R) -> egui::InnerResponse<R> {
    let fill = if active { theme::BENCH } else { theme::PLATE };
    let inner = egui::Frame::NONE
        .fill(fill)
        .corner_radius(CornerRadius::same(3))
        .inner_margin(egui::Margin { left: 14, right: 8, top: 6, bottom: 6 })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        });
    let rect = inner.response.rect;
    let bar = egui::Rect::from_min_size(rect.min, Vec2::new(4.0, rect.height()));
    ui.painter().rect_filled(bar, CornerRadius { nw: 3, sw: 3, ne: 0, se: 0 }, theme::SHEET_COLORS[slot]);
    if active {
        ui.painter().rect_stroke(rect, CornerRadius::same(3), (1.0, theme::RULE), egui::StrokeKind::Inside);
    }
    inner
}

fn letter(ui: &mut Ui, slot: usize) {
    ui.label(RichText::new(SHEET_LETTERS[slot]).font(theme::medium(15.0)).color(theme::SHEET_COLORS[slot]));
}

fn collapsed_row(ui: &mut Ui, app: &mut ViewerApp, slot: usize) {
    let text = summary(app, slot);
    let inner = sheet_frame(ui, slot, false, |ui| {
        ui.horizontal(|ui| {
            letter(ui, slot);
            ui.add(egui::Label::new(RichText::new(text).color(theme::CHALK)).truncate().selectable(false));
        });
    });
    let r = ui.interact(inner.response.rect, ui.id().with(("sheet_row", slot)), Sense::click());
    let highlighted = r.hovered() || app.locator_hover == Some(slot);
    if highlighted {
        ui.painter().rect_stroke(inner.response.rect, CornerRadius::same(3), (1.0, theme::SHEET_COLORS[slot].gamma_multiply(0.7)), egui::StrokeKind::Inside);
    }
    if r.on_hover_text(format!("Edit sheet {} (key {})", SHEET_LETTERS[slot], slot + 1)).clicked() {
        app.state.active_sheet = slot;
    }
}

fn active_row(ui: &mut Ui, app: &mut ViewerApp, slot: usize) {
    let d = app.state.drone.d_m;
    let units = app.state.display.units;
    let text = summary(app, slot);
    sheet_frame(ui, slot, true, |ui| {
        ui.horizontal(|ui| {
            letter(ui, slot);
            ui.add(egui::Label::new(RichText::new(text).color(theme::GRAPHITE)).truncate());
        });
        theme::sheet_scope(ui, slot, |ui| {
            let sheet = &mut app.state.sheets[slot];
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for p in SheetPreset::ALL {
                    let selected = p.matches(sheet);
                    if ui.selectable_label(selected, p.label()).clicked() {
                        p.apply(sheet, d);
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button("Fit")
                        .on_hover_text("Size L = 14.4 D: the 75 % side of the window reaches the edge of the CFD box")
                        .clicked()
                    {
                        sheet.size_m = (FIT_SIZE_D * d).clamp(SIZE_RANGE_M.0, SIZE_RANGE_M.1);
                    }
                });
            });
            let defaults = default_sheet(slot, d);
            SliderRow {
                label: "Azimuth",
                value: &mut sheet.azimuth_deg,
                range: -180.0..=180.0,
                default: defaults.azimuth_deg,
                logarithmic: false,
                step: Some(1.0),
                format: &|v| format!("{}°", num(v, 0)),
                parse: &|v| v,
                wrap: true,
            }
            .show(ui)
            .on_hover_text("Heading of the plane normal, from +x towards +y");
            SliderRow {
                label: "Elevation",
                value: &mut sheet.elevation_deg,
                range: -90.0..=90.0,
                default: defaults.elevation_deg,
                logarithmic: false,
                step: Some(1.0),
                format: &|v| format!("{}°", num(v, 0)),
                parse: &|v| v,
                wrap: false,
            }
            .show(ui)
            .on_hover_text("Tilt of the plane normal; −90° looks straight down");
            let max_offset = OFFSET_RANGE_D * d;
            SliderRow {
                label: "Offset",
                value: &mut sheet.offset_m,
                range: -max_offset..=max_offset,
                default: defaults.offset_m,
                logarithmic: false,
                step: None,
                format: &|v| fmt_len(v, units, d),
                parse: &|v| match units {
                    crate::state::AxisUnit::Meters => v,
                    crate::state::AxisUnit::D => v * d,
                },
                wrap: false,
            }
            .show(ui)
            .on_hover_text("Plane n̂·p = d: the plane passes through d·n̂");
            SliderRow {
                label: "Size",
                value: &mut sheet.size_m,
                range: SIZE_RANGE_M.0..=SIZE_RANGE_M.1,
                default: defaults.size_m,
                logarithmic: true,
                step: None,
                format: &|v| format!("{} m", num(v, if v < 1.0 { 2 } else { 1 })),
                parse: &|v| v,
                wrap: false,
            }
            .show(ui)
            .on_hover_text("Side L of the square window. Type the value in meters.");

            let frame = sheet.frame();
            let n = frame.n;
            let plane = view::plane_equation(&frame, units, d).map_or_else(
                || format!("n = ({}, {}, {}), d = {}", num(n.x, 2), num(n.y, 2), num(n.z, 2), fmt_len(sheet.offset_m, units, d)),
                |eq| format!("plane {eq}"),
            );
            weak(ui, format!("{plane} · L = {} m = {} D", num(sheet.size_m, 2), num(sheet.size_m / d, 1)));
        });
    });
}

/// Small pill with the sheet letter, used by the locator.
pub fn letter_badge(painter: &egui::Painter, pos: egui::Pos2, slot: usize) {
    let c = theme::SHEET_COLORS[slot];
    painter.circle_filled(pos, 7.5, theme::TUNNEL.gamma_multiply(0.85));
    painter.text(pos, Align2::CENTER_CENTER, SHEET_LETTERS[slot], theme::medium(11.0), c);
}
