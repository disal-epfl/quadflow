//! The model core of `core`, compiled from its source files in place.
//!
//! `core` is a `cdylib` with PyO3 bindings, so it cannot be used as a Rust dependency directly. This crate
//! includes only the modules the prediction needs (no PyO3, no training, no counting global allocator), so the viewer
//! evaluates exactly the same code as the Python bindings without changing anything in `core`.
#![allow(dead_code, clippy::all)]

#[path = "../../../quadflow_core/src/real.rs"]
pub mod real;

#[path = "../../../quadflow_core/src/centerline.rs"]
pub mod centerline;

#[path = "../../../quadflow_core/src/grid.rs"]
pub mod grid;

#[path = "../../../quadflow_core/src/parallel.rs"]
pub mod parallel;

#[path = "../../../quadflow_core/src/scale.rs"]
pub mod scale;

#[path = "../../../quadflow_core/src/velocity.rs"]
pub mod velocity;

pub use centerline::{CenterlineConfigs, CenterlineParams};
pub use grid::GridConfigs;
pub use real::Real;
pub use scale::{ScaleParams, VelScale};
pub use velocity::{VelocityConfigs, VelocityParams};
