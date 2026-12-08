//! Airflow viewer: the QuadFlow mean-airflow model live on up to three cross-sections around a quadcopter.
// `!(x > 0.0)` deliberately treats NaN like non-positive values.
#![allow(clippy::neg_cmp_op_on_partial_ord)]
mod app;
mod colormap;
mod compute;
mod geometry;
mod model;
mod state;
mod theme;
mod tilt;
mod ui;
mod view;

use std::path::PathBuf;

const USAGE: &str = "\
Usage: airflow-viewer [MODEL.npz]

Shows the QuadFlow mean-airflow model on up to three cross-sections around a quadcopter.
MODEL.npz is a model saved by QuadFlow.save_velocity_params(), for example
data/models/velocity_params.npz. Without it, the last model is reopened.";

fn main() -> eframe::Result {
    let mut model = None;
    for arg in std::env::args_os().skip(1) {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => model = Some(PathBuf::from(arg)),
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Airflow viewer")
            .with_app_id("airflow-viewer")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 640.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("airflow-viewer", options, Box::new(|cc| Ok(Box::new(app::ViewerApp::new(cc, model)))))
}
