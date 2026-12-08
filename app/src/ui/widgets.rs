//! Labeled slider rows with fixed-width, right-aligned value boxes, segmented controls and chips.
use std::ops::RangeInclusive;

use egui::{Align, Align2, Color32, CornerRadius, Id, Layout, Response, Sense, Stroke, StrokeKind, Ui, Vec2};

use crate::theme;

pub const LABEL_WIDTH: f32 = 96.0;
pub const VALUE_WIDTH: f32 = 76.0;

/// Number with a real minus sign.
pub fn num(v: f32, decimals: usize) -> String {
    let v = if v.abs() < 0.5 * 10f32.powi(-(decimals as i32)) { 0.0 } else { v };
    format!("{v:.decimals$}").replace('-', "−")
}

/// Parse a typed value, ignoring a trailing unit and accepting "−".
pub fn parse_num(s: &str) -> Option<f32> {
    let s = s.trim().replace('−', "-").replace(',', ".");
    let end = s.find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))).unwrap_or(s.len());
    s[..end].trim().parse().ok()
}

/// A slider row: label, slider rail and a value box that can be clicked to type a value.
/// Double-clicking the rail resets the value to `default`. `to_display`/`from_display` convert the stored value
/// into the number shown in the box (e.g. kg ↔ g).
pub struct SliderRow<'a> {
    pub label: &'a str,
    pub value: &'a mut f32,
    pub range: RangeInclusive<f32>,
    pub default: f32,
    pub logarithmic: bool,
    pub step: Option<f64>,
    pub format: &'a dyn Fn(f32) -> String,
    pub parse: &'a dyn Fn(f32) -> f32,
    pub wrap: bool,
}

impl SliderRow<'_> {
    pub fn show(self, ui: &mut Ui) -> Response {
        let height = ui.spacing().interact_size.y;
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(Vec2::new(LABEL_WIDTH, height), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_width(LABEL_WIDTH);
                ui.label(self.label);
            });
            let rail = (ui.available_width() - VALUE_WIDTH - ui.spacing().item_spacing.x).max(40.0);
            ui.spacing_mut().slider_width = rail;
            let mut slider = egui::Slider::new(self.value, self.range.clone())
                .show_value(false)
                .logarithmic(self.logarithmic)
                .trailing_fill(true);
            if let Some(step) = self.step {
                slider = slider.step_by(step);
            }
            if self.logarithmic {
                slider = slider.smallest_positive(*self.range.start() as f64);
            }
            let mut response = ui.add(slider);
            if response.double_clicked() {
                *self.value = self.default;
                response.mark_changed();
            }
            let typed = value_box(ui, response.id.with("value"), &(self.format)(*self.value));
            if let Some(x) = typed {
                let mut v = (self.parse)(x);
                if self.wrap {
                    let (lo, hi) = (*self.range.start(), *self.range.end());
                    v = (v - lo).rem_euclid(hi - lo) + lo;
                }
                *self.value = v.clamp(*self.range.start(), *self.range.end());
                response.mark_changed();
            }
            response
        })
        .inner
    }
}

/// Fixed-width box with a right-aligned value; a click turns it into a text field. Returns the typed number.
pub fn value_box(ui: &mut Ui, id: Id, text: &str) -> Option<f32> {
    let height = ui.spacing().interact_size.y;
    let editing_id = id.with("editing");
    let mut editing: Option<String> = ui.data(|d| d.get_temp(editing_id));
    let mut result = None;
    if let Some(buffer) = &mut editing {
        let edit = egui::TextEdit::singleline(buffer)
            .id(id)
            .desired_width(VALUE_WIDTH - 10.0)
            .horizontal_align(Align::RIGHT)
            .font(egui::TextStyle::Body);
        let r = ui.add_sized([VALUE_WIDTH, height], edit);
        let (enter, escape) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
        if enter || r.lost_focus() || escape {
            if !escape {
                result = parse_num(buffer);
            }
            editing = None;
        }
    } else {
        let (rect, r) = ui.allocate_exact_size(Vec2::new(VALUE_WIDTH, height), Sense::click());
        let visuals = ui.style().interact(&r);
        ui.painter().rect(rect, CornerRadius::same(3), theme::PLATE, visuals.bg_stroke, StrokeKind::Inside);
        ui.painter().text(rect.right_center() - Vec2::new(7.0, 0.0), Align2::RIGHT_CENTER, text, theme::regular(13.0), theme::CHALK);
        if r.clicked() {
            editing = Some(text.split_whitespace().next().unwrap_or("").to_owned());
            ui.memory_mut(|m| m.request_focus(id));
        }
        r.on_hover_text("Click to type a value");
    }
    ui.data_mut(|d| match editing {
        Some(e) => {
            d.insert_temp(editing_id, e);
        }
        None => d.remove::<String>(editing_id),
    });
    result
}

/// Row of equally wide buttons of which one is selected.
pub fn segmented<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, options: &[(T, &str)], width: f32) -> bool {
    let mut changed = false;
    let height = ui.spacing().interact_size.y;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        for (i, (option, label)) in options.iter().enumerate() {
            let selected = *value == *option;
            let (rect, r) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
            let radius = match (i == 0, i + 1 == options.len()) {
                (true, true) => CornerRadius::same(3),
                (true, false) => CornerRadius { nw: 3, sw: 3, ne: 0, se: 0 },
                (false, true) => CornerRadius { nw: 0, sw: 0, ne: 3, se: 3 },
                (false, false) => CornerRadius::ZERO,
            };
            let fill = if selected {
                ui.visuals().selection.bg_fill
            } else if r.hovered() {
                ui.visuals().widgets.hovered.bg_fill
            } else {
                theme::PLATE
            };
            ui.painter().rect_filled(rect, radius, fill);
            let color = if selected { contrast_text(fill) } else { theme::CHALK };
            ui.painter().text(rect.center(), Align2::CENTER_CENTER, *label, theme::regular(13.0), color);
            if r.clicked() && !selected {
                *value = *option;
                changed = true;
            }
        }
    });
    changed
}

/// Dark or light text, whichever reads better on `fill`.
pub fn contrast_text(fill: Color32) -> Color32 {
    let l = 0.299 * fill.r() as f32 + 0.587 * fill.g() as f32 + 0.114 * fill.b() as f32;
    if l > 140.0 { theme::TUNNEL } else { theme::CHALK }
}

/// Fully rounded status chip.
pub fn chip(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) -> Response {
    let galley = ui.painter().layout(text.to_owned(), theme::regular(12.0), fg, ui.available_width() - 20.0);
    let size = galley.size() + Vec2::new(20.0, 6.0);
    let (rect, r) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect(rect, CornerRadius::same(255), bg, Stroke::new(1.0, fg.gamma_multiply(0.5)), StrokeKind::Inside);
    ui.painter().galley(rect.min + Vec2::new(10.0, 3.0), galley, fg);
    r
}

/// Secondary text in Graphite.
pub fn weak(ui: &mut Ui, text: impl Into<String>) -> Response {
    ui.label(egui::RichText::new(text.into()).color(theme::GRAPHITE))
}
