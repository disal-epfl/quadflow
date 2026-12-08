//! Drone and flight panel: preset, mass, motor-to-motor distance, freestream, derived readouts and envelope check.
use egui::{RichText, Ui};

use crate::app::ViewerApp;
use crate::geometry::CELL_SIZE_D;
use crate::model::induced_velocity;
use crate::state::{DroneParams, DronePreset, D_RANGE_M, MASS_RANGE_KG, U_INF_RANGE};
use crate::theme;
use crate::tilt::{pitch_deg, pitch_slope};
use crate::ui::widgets::{chip, num, weak, SliderRow, LABEL_WIDTH};

/// Envelope of the training data (Sec. II): masses, motor-to-motor distances and freestream speeds.
const TRAINED_MASS_KG: (f32, f32) = (0.0345, 1.682);
const TRAINED_D_M: (f32, f32) = (0.092, 0.421);
const TRAINED_U_INF: (f32, f32) = (0.0, 3.0);

/// Trained Uᵢ range, from the crate's own function applied to the drones of Table I.
fn trained_ui_range() -> (f32, f32) {
    DronePreset::ALL.iter().filter_map(|p| p.params()).fold((f32::INFINITY, 0.0f32), |(lo, hi), (m, d)| {
        let ui = induced_velocity(&DroneParams { mass_kg: m, d_m: d, u_inf: 0.0 });
        (lo.min(ui), hi.max(ui))
    })
}

/// Everything outside the trained range, as one message.
pub fn envelope_issues(drone: &DroneParams) -> Vec<String> {
    let mut issues = Vec::new();
    let check = |issues: &mut Vec<String>, x: f32, (lo, hi): (f32, f32), name: &str, eps: f32| {
        if x < lo - eps {
            issues.push(format!("{name} below trained range"));
        } else if x > hi + eps {
            issues.push(format!("{name} above trained range"));
        }
    };
    check(&mut issues, drone.mass_kg, TRAINED_MASS_KG, "mass", 5e-5);
    check(&mut issues, drone.d_m, TRAINED_D_M, "motor-to-motor distance", 5e-5);
    check(&mut issues, induced_velocity(drone), trained_ui_range(), "Uᵢ", 5e-3);
    if drone.u_inf > TRAINED_U_INF.1 + 1e-4 {
        issues.push(format!("freestream above {} m/s", TRAINED_U_INF.1));
    }
    issues
}

pub fn mass_label(kg: f32) -> String {
    if kg < 1.0 { format!("{} g", num(kg * 1e3, if kg < 0.1 { 1 } else { 0 })) } else { format!("{} kg", num(kg, 2)) }
}

pub fn show(ui: &mut Ui, app: &mut ViewerApp) {
    ui.label(RichText::new("Drone and flight").font(theme::medium(15.0)).color(theme::CHALK));
    ui.add_space(4.0);
    let state = &mut app.state;

    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(egui::vec2(LABEL_WIDTH, 22.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_min_width(LABEL_WIDTH);
            ui.label("Preset");
        });
        egui::ComboBox::from_id_salt("drone_preset")
            .width(ui.available_width())
            .selected_text(state.preset.label())
            .show_ui(ui, |ui| {
                for p in DronePreset::ALL {
                    if ui.selectable_label(state.preset == p, p.label()).clicked() && state.preset != p {
                        state.preset = p;
                        if let Some((m, d)) = p.params() {
                            state.drone.mass_kg = m;
                            state.set_d(d);
                        }
                    }
                }
            });
    });

    let defaults = DroneParams::default();
    let mut mass = state.drone.mass_kg;
    let r = SliderRow {
        label: "Mass",
        value: &mut mass,
        range: MASS_RANGE_KG.0..=MASS_RANGE_KG.1,
        default: defaults.mass_kg,
        logarithmic: true,
        step: None,
        format: &|kg| mass_label(kg),
        parse: &|g| g / 1e3,
        wrap: false,
    }
    .show(ui)
    .on_hover_text("Take-off mass. Type the value in grams.");
    if r.changed() {
        state.drone.mass_kg = mass;
        state.preset = DronePreset::Custom;
    }

    let mut d = state.drone.d_m;
    let r = SliderRow {
        label: "Motor-to-motor",
        value: &mut d,
        range: D_RANGE_M.0..=D_RANGE_M.1,
        default: defaults.d_m,
        logarithmic: true,
        step: None,
        format: &|m| {
            let mm = m * 1e3;
            format!("{} mm", num(mm, if (mm - mm.round()).abs() > 0.05 { 1 } else { 0 }))
        },
        parse: &|mm| mm / 1e3,
        wrap: false,
    }
    .show(ui)
    .on_hover_text("Diagonal motor-to-motor distance D. Type the value in millimeters.");
    if r.changed() {
        state.set_d(d);
        state.preset = DronePreset::Custom;
    }

    SliderRow {
        label: "Freestream",
        value: &mut state.drone.u_inf,
        range: U_INF_RANGE.0..=U_INF_RANGE.1,
        default: defaults.u_inf,
        logarithmic: false,
        step: Some(0.05),
        format: &|u| format!("{} m/s", num(u, 2)),
        parse: &|u| u,
        wrap: false,
    }
    .show(ui)
    .on_hover_text("Freestream speed U∞: the speed of flight relative to the air.");

    let drone = state.drone;
    let ui_vel = induced_velocity(&drone);
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 14.0;
        weak(ui, format!("Uᵢ {} m/s", num(ui_vel, 2)))
            .on_hover_text("Initial induced velocity, Eq. (3), from momentum theory with ρ = 1.2041 kg/m³.");
        weak(ui, format!("U∞/Uᵢ {}", num(drone.u_inf / ui_vel, 2))).on_hover_text("Controls the wake bending, Eq. (4).");
        weak(ui, format!("Pitch {}°", num(pitch_deg(&drone), 1))).on_hover_text(format!(
            "Pitch angle of the drawn drone, nose down into the freestream: θ = k U∞ with k = {} °/(m/s) from the mass, \
             fitted to the wind-tunnel pitch of the four drones (Fig. 3). Drawing only: the model already includes it.",
            num(pitch_slope(drone.mass_kg), 2)
        ));
        weak(ui, format!("Cell {} mm", num(CELL_SIZE_D * drone.d_m * 1e3, 0))).on_hover_text("Model cell size 0.2 D.");
    });
    ui.add_space(4.0);
    let issues = envelope_issues(&drone);
    if issues.is_empty() {
        chip(ui, "Within trained range", theme::GRAPHITE, theme::BENCH);
    } else {
        let text = format!("Extrapolating: {}", issues.join(", "));
        chip(ui, &text, theme::CAUTION, theme::CAUTION.gamma_multiply(0.12));
    }

    ui.add_space(8.0);
    ui.separator();
    ui.horizontal(|ui| {
        let text = if let Some(p) = &app.loading {
            format!("Loading {}…", crate::app::file_name(p))
        } else if app.model.is_some() {
            app.model_desc.clone()
        } else {
            "No model loaded".into()
        };
        if ui.button("Open model…").on_hover_text("Ctrl+O, or drop a .npz file on the window").clicked() {
            app.open_model_dialog();
        }
        ui.add(egui::Label::new(RichText::new(text).color(theme::GRAPHITE).font(theme::condensed(12.0))).truncate())
            .on_hover_text(app.state.model_path.as_ref().map_or(String::new(), |p| p.display().to_string()));
    });
    if let (Some(e), Some(_)) = (&app.load_error, &app.model) {
        ui.label(RichText::new(e).color(theme::SHEET_COLORS[2]).font(theme::regular(12.0)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_within_the_envelope() {
        for p in DronePreset::ALL {
            if let Some((m, d)) = p.params() {
                assert!(envelope_issues(&DroneParams { mass_kg: m, d_m: d, u_inf: 1.0 }).is_empty(), "{p:?}");
            }
        }
        let fast = DroneParams { u_inf: 3.5, ..DroneParams::default() };
        assert_eq!(envelope_issues(&fast), vec!["freestream above 3 m/s".to_string()]);
        let heavy = DroneParams { mass_kg: 2.5, ..DroneParams::default() };
        assert!(envelope_issues(&heavy).iter().any(|i| i.contains("Uᵢ")));
    }
}
