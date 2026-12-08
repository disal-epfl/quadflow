/// Floating-point type of the whole crate. f32 halves the memory of the model and speeds up training and
/// batched prediction by ~20-35 % compared with f64, at the same accuracy (see docs/compare_f64_f32.md).
pub type Real = f32;
/// Mathematical constants of `Real`.
pub use std::f32::consts;
