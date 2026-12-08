# Airflow viewer

Desktop app that shows the QuadFlow mean-airflow model live on up to three cross-sections ("sheets") around a
quadcopter. It implements the plan in [airflow_app.md](airflow_app.md).

## Build and run

```sh
cd app
cargo run --release                       # opens data/models/velocity_params.npz if present
cargo run --release -- path/to/model.npz  # any model saved by QuadFlow.save_velocity_params()
```

Requires Rust ≥ 1.92 (eframe 0.35). Without an argument, the app reopens the last model, or the paper's model when
it runs from this repository. *Open model…* (Ctrl+O) or dropping an `.npz` file onto the window loads another one.

## Controls

| Key | Action |
|---|---|
| 1, 2, 3 / Tab | Activate a sheet / cycle through the visible sheets |
| Ctrl+O | Open a model |
| Ctrl+S | Export a PNG of the visualization |
| Esc | Clear the pinned probe |
| F3 | Performance overlay |

Click a tile to activate its sheet and pin a probe; hover for a readout. In the 3D locator, drag to orbit,
double-click to reset, click a sheet to edit it. Double-clicking a slider rail resets it; clicking a value box lets
you type a value.

## How it uses the model

`core` is a PyO3 `cdylib` and is left unchanged. [quadflow_core](quadflow_core/src/lib.rs) compiles its
prediction modules (`centerline`, `grid`, `parallel`, `real`, `scale`, `velocity`) from their source files with
`#[path]`, so the viewer runs exactly the code behind the Python bindings. The adapter in [src/model.rs](src/model.rs)
reads the `.npz` file and recovers the grid from `srts`, the polynomial order from `opqs_params` and a, b, c from
`centerline_abc`. It uses the centerline configuration of `quadflow_configs/ral_2026/common.yaml` (512 samples,
min_zc −15, 36/4/4) and ρ = 1.2041 kg/m³, g = 9.81 m/s².

The drone is drawn pitched nose down into the freestream by θ = k U∞, as measured in the wind tunnel (Fig. 3,
`scripts/ral_2026/fig3_tilt.py`). The slope follows from the mass, k = 0.9675 + 0.06494 kg / m [°/(m/s)], fitted to
the four drones (mass predicts it better than the motor-to-motor distance; see [src/tilt.rs](src/tilt.rs)). The pitch
only changes the drawing: the model output already includes it, since the training data was rotated by the measured
pitch.

While a control is dragged, the centerline search is warm-started from the previous field of the same sheet. That
is about 7× faster: in tests, 2–10 of about 290 000 values differed from the exhaustive search. When the drag
ends, the visible sheets are recomputed with the exhaustive search, so the image at rest is exact.

## Tests

```sh
cargo test --release
```

The tests cover geometry (frames, presets, windows, sampling), colormaps and ticks, the mailbox and job splitting,
tiling, and the model adapter against the paper's model. To compare against the Python bindings:

```sh
python app/scripts/python_reference.py data/models/velocity_params.npz /tmp/ref.npz
AIRFLOW_PY_REFERENCE=/tmp/ref.npz cargo test --release python_reference -- --nocapture
```

The last comparison showed identical values for 4 drones × 4 freestream speeds × 4000 points.

## Differences from the plan

- Drone presets use `quadflow_configs/constants.yaml` (for example D = 100.5 mm for the Crazyflie Brushless, not 101 mm).
- The arrow density slider is in the *Arrows* dropdown. Clipping to the CFD box, the outside-model fill and the
  dashed centerline projection are in the *View* menu.
- The trained Uᵢ range in the envelope chip comes from the crate's Uᵢ function applied to the Table I drones.
- File dialogs use the desktop portal. Without a session bus, PNG and CSV exports go to the working directory.
- No `egui_kittest` snapshot tests.

## Fonts

IBM Plex Sans and IBM Plex Sans Condensed (SIL OFL, [IBMPlex-OFL.txt](assets/fonts/IBMPlex-OFL.txt)), plus a
three-glyph subset of DejaVu Sans for ᵢ, ⊙ and ⊗ ([DejaVu-LICENSE.txt](assets/fonts/DejaVu-LICENSE.txt)).
