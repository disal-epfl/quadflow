//! Display bar: options that only change how the field is drawn, never what is computed.
use egui::{RichText, Ui};

use crate::app::ViewerApp;
use crate::state::{ArrowMode, AxisUnit, ColorMap, ColorQuantity, OutsideMode, RangeMode};
use crate::theme;
use crate::ui::widgets::{num, segmented, value_box};

fn caption(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).color(theme::GRAPHITE));
}

pub fn show(ui: &mut Ui, app: &mut ViewerApp) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
        let d = &mut app.state.display;

        caption(ui, "Color by");
        egui::ComboBox::from_id_salt("color_by").width(118.0).selected_text(d.quantity.short()).show_ui(ui, |ui| {
            for q in ColorQuantity::ALL {
                ui.selectable_value(&mut d.quantity, q, q.label());
            }
        });

        caption(ui, "Map");
        ui.add_enabled_ui(!d.quantity.is_diverging(), |ui| {
            egui::ComboBox::from_id_salt("colormap").width(76.0).selected_text(d.map.label()).show_ui(ui, |ui| {
                for m in ColorMap::ALL {
                    ui.selectable_value(&mut d.map, m, m.label());
                }
            });
        })
        .response
        .on_disabled_hover_text("The velocity components use a diverging map");

        caption(ui, "Range");
        egui::ComboBox::from_id_salt("range").width(104.0).selected_text(d.range_mode.label()).show_ui(ui, |ui| {
            for m in RangeMode::ALL {
                if ui.selectable_value(&mut d.range_mode, m, m.label()).clicked() && m == RangeMode::Fixed {
                    // Start from what is on screen.
                    let (lo, hi) = app.shared_range.target();
                    (d.fixed_min, d.fixed_max) = (lo, hi);
                }
            }
        });
        if d.range_mode == RangeMode::Fixed {
            let id = ui.id();
            if let Some(v) = value_box(ui, id.with("fixed_min"), &num(d.fixed_min, 2)) {
                d.fixed_min = v.min(d.fixed_max - 0.01);
            }
            if let Some(v) = value_box(ui, id.with("fixed_max"), &num(d.fixed_max, 2)) {
                d.fixed_max = v.max(d.fixed_min + 0.01);
            }
        }

        ui.add(egui::Separator::default().vertical().spacing(10.0));
        caption(ui, "Arrows");
        egui::ComboBox::from_id_salt("arrows")
            .width(84.0)
            .selected_text(d.arrows.label())
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show_ui(ui, |ui| {
                for m in ArrowMode::ALL {
                    ui.selectable_value(&mut d.arrows, m, m.label());
                }
                ui.separator();
                ui.label(RichText::new("Arrows per side").color(theme::GRAPHITE));
                ui.spacing_mut().slider_width = 110.0;
                ui.add_enabled(
                    d.arrows != ArrowMode::Off,
                    egui::Slider::new(&mut d.arrow_density, 12..=40).trailing_fill(true),
                );
            });
        ui.checkbox(&mut d.animate, "Animate flow").on_hover_text(
            "Particles advected by the in-plane velocity. An illustration only: the field is three-dimensional.",
        );

        ui.add(egui::Separator::default().vertical().spacing(10.0));
        caption(ui, "Axes");
        segmented(ui, &mut d.units, &[(AxisUnit::Meters, "m"), (AxisUnit::D, "D")], 30.0);
        ui.toggle_value(&mut d.figure_mode, "Figure")
            .on_hover_text("White background with black text and centerline, for figures next to Fig. 5");

        ui.menu_button("View", |ui| {
            ui.label(RichText::new("Outside the model").color(theme::GRAPHITE));
            ui.radio_value(&mut d.outside, OutsideMode::Hatch, "Hatch");
            ui.radio_value(&mut d.outside, OutsideMode::Freestream, "Fill with freestream");
            ui.separator();
            ui.checkbox(&mut d.clip_to_cfd_box, "Clip to CFD box")
                .on_hover_text("Treat points outside the simulated box as outside the model");
            ui.checkbox(&mut d.centerline_projection, "Dashed centerline projection")
                .on_hover_text("Projection of the whole centerline onto each sheet; easy to misread");
            ui.separator();
            if ui.checkbox(&mut app.show_perf, "Performance overlay (F3)").changed() {
                ui.close();
            }
        });
        ui.menu_button("Export", |ui| {
            if ui.button("PNG of the visualization…  Ctrl+S").clicked() {
                app.export_png_dialog();
                ui.close();
            }
            if ui.button("CSV of the sheet fields…").clicked() {
                app.export_csv_dialog();
                ui.close();
            }
        });
    });
}
