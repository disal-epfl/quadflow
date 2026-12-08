# Airflow viewer: implementation plan

A desktop app that shows the mean-airflow model from *From Hover to Forward Flight: A Lightweight Model of the Mean Airflow Around a Quadcopter in Motion* live on up to three planar cross-sections around a quadcopter. The left side shows the velocity field; the right side holds two panels of sliders, one for the cross-section geometry and one for the drone and flight condition.

---

## 1. Summary

The recommended stack is Rust with eframe/egui, calling the existing model crate directly from a dedicated compute thread. The UI thread never waits for the model: slider changes produce a request, a background thread evaluates all visible cross-sections in a single batch call, and the newest result replaces the displayed image as soon as it arrives.

| Decision | Choice | Reason |
|---|---|---|
| Language and GUI | Rust, eframe/egui (immediate mode) | Direct call into the model crate with no FFI, GIL or array copies. A variable number of cross-sections is a plain loop in immediate mode. Ships as one binary. |
| Compute | One background thread that owns a rayon pool with (cores − 1) threads, fed by a "latest request wins" mailbox | The UI stays at 60 fps; outdated requests are dropped while a slider is being dragged. |
| Model calls | One batch call per update covering all visible cross-sections | Table IV: batch evaluation is about 100× faster than sequential because the centerline lookup tables are built once per call. |
| Field rendering | CPU colormap into an RGBA texture with linear filtering; vector overlays drawn with the egui painter | Colorizing 10⁵ pixels takes well under a millisecond; overlays stay crisp at any zoom or DPI. |
| Responsiveness | Preview resolution while a slider is dragged, full resolution on release, per-cross-section result cache | Image updates within one or two frames during interaction. |
| Plane parameters | Azimuth and elevation of the normal plus offset along it | Exactly the three degrees of freedom of a plane, never degenerate, with continuous in-plane image axes. |

---

## 2. Conventions and assumptions

**Coordinate system.** The app uses the paper's Cartesian frame (Sec. III, Fig. 2): origin at the drone center, rotor plane at z = 0 for zero pitch, x̂ pointing against the freestream (the direction of flight), ŷ to the left, ẑ up. Far from the drone, the air moves with −U∞ x̂ relative to the vehicle, so the wake bends towards −x and downwards. The model returns the total mean velocity **U** = (U, V, W) in m/s; with the corrected Eq. (2), the background flow is removed as Ũ = (U + U∞)/Uᵢ inside the model, which the viewer does not need to know about.

**The three plane parameters.** A plane has three degrees of freedom: two for the direction of its normal and one for its position. The app therefore uses the azimuth φ and elevation θ of the unit normal n̂ and a signed offset d, with the plane defined as n̂·**p** = d. A raw normal vector (n_x, n_y, n_z) would leave only two effective degrees of freedom after normalization, would not define the plane's position, and is singular at the zero vector. If you prefer it anyway, the change is local to the conversion from `SheetParams` to `SheetFrame` (Sec. 4.1).

**Field of view.** Each cross-section shows a square window of side L meters. Along an image axis that points forward (+x) or up (+z), 75 % of the window lies behind or below the drone and 25 % in front or above. Along an axis that is lateral (±y), there is no behind or front, so the window is symmetric. Oblique axes interpolate continuously between the two cases (Sec. 4.2).

**Model envelope.** Training covered masses of 34.5–1682 g, motor-to-motor distances D of 92–421 mm, initial induced velocities Uᵢ of 4.53–7.02 m/s and freestream speeds of 0–3 m/s. The CFD box is x̃ ∈ [−10.8, 3.6], ỹ ∈ [−3.6, 3.6], z̃ ∈ [−10.8, 3.6] (in units of D), and the model grid in the wake-aligned frame is s̃ ∈ [−16.5, 3.5], r̃ ∈ [−15, 15], t̃ ∈ [−5, 5] with a cell size of 0.2 D. The app lets the user leave this envelope but says so clearly.

**Vocabulary.** In the UI, each cross-section is called a *sheet* (Sheet A, B, C), after the laser light sheet of the PIV setup. The word is short, it matches what a cross-section physically is in the wind tunnel, and it gives the three accent colors a natural meaning (Sec. 3.7).

---

## 3. User interface

### 3.1 Layout

```
┌──────────────────────────────────────────────────────────────┬────────────────────────┐
│ Color by [Speed ▾]  Map [plasma ▾]  Range [Auto ▾]           │ Field of view          │
│ Arrows [Direction ▾] ─●─  Animate flow ☐  Axes [m|D]  Export │ ┌────────────────────┐ │
├──────────────────────────────────────────────────────────────┤ │  3D sheet locator  │ │
│  A  plane y = 0.00 m        B  plane x = −0.20 m          ┌┐ │ │  (drag to orbit)   │ │
│ ┌─────────────────────┐   ┌─────────────────────┐         ││ │ └────────────────────┘ │
│ │                     │   │                     │         ││ │ Sheets   (1) (2) (3)   │
│ │  heatmap + arrows   │   │                     │         │c│ │ ▌A  Side Rear Top      │
│ │  + centerline       │   │                     │         │o│ │ ▌   Azimuth   ──●── 90°│
│ │  + drone            │   │                     │         │l│ │ ▌   Elevation ●──── 0° │
│ └─────────────────────┘   └─────────────────────┘         │o│ │ ▌   Offset    ──●── 0 m│
│  C  plane z = −0.30 m                                     │r│ │ ▌   Size  ─●── 0.91 m  │
│ ┌─────────────────────┐                                   │b│ │ ▌B  Rear, x = −0.20 m  │
│ │                     │                                   │a│ │ ▌C  Top, z = −0.30 m   │
│ │                     │                                   │r│ ├────────────────────────┤
│ └─────────────────────┘                                   └┘ │ Drone and flight       │
│                                                              │ Preset [CF Brushless ▾]│
│                                                              │ Mass       ──●── 40 g  │
│                                                              │ Motor-to-motor ●─101 mm│
│                                                              │ Freestream ─●── 1.5 m/s│
│                                                              │ Uᵢ 4.53 m/s, U∞/Uᵢ 0.33│
└──────────────────────────────────────────────────────────────┴────────────────────────┘
```

The window opens at 1440 × 900 px with a minimum of 960 × 640 px. The right column is a resizable side panel (default 340 px, minimum 300 px). Inside it, the *Drone and flight* panel is pinned to the bottom so the most frequently used slider, the freestream speed, never scrolls out of view, and the *Field of view* panel fills the remaining height with its own scroll area. A slim display bar sits above the visualization only; it is deliberately outside the two parameter panels because it controls how the field is drawn, not what is computed.

### 3.2 Visualization area

Each visible sheet is a square tile. The tiling chooses the number of columns that maximizes the tile size in the available rectangle (Sec. 6.6), so one sheet fills the area, two sit side by side on a wide window, and three become a row of three or a 2 + 1 arrangement depending on the aspect ratio.

A tile draws, from bottom to top: a diagonal hatch where the model has no valid data, the colored field (default: speed |**U**| with the plasma colormap, as in Fig. 5), in-plane velocity arrows (default: uniform length, white, as in Fig. 5), the wake centerline, the drone silhouette, a freestream glyph in the corner, and the probe crosshair. Above the tile, a header shows the sheet letter in its color and the plane in readable form ("plane y = 0.00 m" when the plane is axis-aligned, "n = (0.45, 0.78, −0.42), d = 0.12 m" otherwise). Tick labels show meters (or multiples of D when the axis toggle is set). An axis that is aligned with a world axis is labeled with that axis and its world coordinates, so the rear view's horizontal axis reads "y [m]" with values decreasing to the right; oblique axes are labeled "u [m]" and "v [m]".

The active sheet's tile has a 2 px frame in its sheet color; the others have a 1 px frame in the rule color. Clicking a tile makes its sheet active in the right panel. When a result has been pending for more than 120 ms, a thin line in the sheet color runs along the top edge of the tile; the previous image stays visible until the new one arrives, so the view never flashes empty.

Hovering a tile shows a crosshair and a small readout under the tile with the world position (x, y, z in m, and in D when that unit is selected), the velocity components (U, V, W) and the speed. Clicking pins the probe; the pinned point also appears in the 3D locator, and Esc clears it.

A single colorbar on the right edge of the visualization area is shared by all sheets so their colors are comparable. In "Auto per sheet" range mode, each tile gets its own narrow colorbar instead.

When no model is loaded, the visualization area shows "Open a model file to see the airflow" with an *Open model…* button; dropping a model file onto the window also works. Loading reads the file on the compute thread so the window stays responsive.

### 3.3 Field of view panel

At the top sits the **3D sheet locator** (about 300 × 200 px): an orthographic view of the drone wireframe, the axis triad, the bent wake centerline, three freestream arrows on the +x side (as in Fig. 2), the CFD box as a faint dashed wireframe, and each visible sheet as a translucent quad in its color. Dragging orbits the camera, double-clicking resets it, hovering a quad highlights the matching tile, and clicking a quad activates that sheet. This is the element that makes the app memorable and it answers the question every user has after moving an angle slider: where is this plane now?

Below it, a segmented control *Sheets (1) (2) (3)* sets how many sheets are visible. Hidden sheets keep their parameters, so going from three to one and back restores the previous setup. New sheets start with complementary defaults: A is the side view through the wake (y = 0), B a rear view at x = −2 D, and C a top view at z = −3 D.

Each sheet is a row with a colored left bar. The active sheet is expanded and shows a preset row (*Side*, *Rear*, *Top*), the four sliders, the plane readout and a *Fit* button that sets L = 14.4 D, the size at which the 75 % side of the window reaches the edge of the CFD box. The other sheets are collapsed to a one-line summary ("Rear, x = −0.20 m, 0.91 m") and expand on click. The sliders of a sheet are filled in that sheet's color.

| Control | Range | Scale | Default (Sheet A) | Notes |
|---|---|---|---|---|
| Azimuth φ | −180° to 180° | linear, 1° steps, wraps | 90° | Heading of the normal, from +x towards +y |
| Elevation θ | −90° to 90° | linear, 1° steps | 0° | Tilt of the normal; −90° looks straight down |
| Offset d | ±12 D, shown in m | linear | 0 m | Plane n̂·**p** = d, i.e. the plane passes through d·n̂ |
| Size L | 0.05 to 8 m | logarithmic | 9 D | Readout shows meters and the equivalent in D |

A checkbox *Scale geometry with drone* (off by default) rescales every offset and size proportionally when D changes, which keeps the same view in wake units while comparing drones. With it off, values stay in meters and offsets are clamped to the new ±12 D range.

### 3.4 Drone and flight panel

| Control | Range | Scale | Default |
|---|---|---|---|
| Preset | Crazyflie 2.1, Crazyflie Brushless, Starling 2, Storm Drone, Custom | dropdown | Crazyflie Brushless |
| Mass m | 20 g to 3 kg | logarithmic | 40.4 g |
| Motor-to-motor D | 60 to 600 mm | logarithmic | 101 mm |
| Freestream U∞ | 0 to 4 m/s | linear, 0.05 m/s steps | 1.5 m/s |

The presets use the values in Table I (34.5 g / 92 mm, 40.4 g / 101 mm, 293 g / 220 mm, 1682 g / 421 mm). Moving the mass or size slider switches the preset label to *Custom*.

Under the sliders, three derived readouts help interpret the result: the initial induced velocity Uᵢ from Eq. (3), the ratio U∞/Uᵢ that controls the wake bending in Eq. (4), and the model cell size 0.2 D in millimeters. Table I is reproduced with ρ ≈ 1.2 kg/m³ and g = 9.81 m/s², but the readout should call the crate's own Uᵢ function so it matches the model exactly.

A status chip summarizes the envelope check: a quiet "Within trained range", or an amber chip naming what is outside, for example "Extrapolating: freestream above 3 m/s" or "Extrapolating: Uᵢ above trained range". The checks cover m, D, Uᵢ and U∞, because generalization across drones was only tested over the trained Uᵢ range.

### 3.5 Display bar

The display bar above the tiles holds options that only change how the field is drawn, so they never trigger a model evaluation.

| Control | Options | Default |
|---|---|---|
| Color by | Speed \|**U**\|, Induced speed \|**U** + U∞x̂\|, In-plane speed, U (along x), V (along y), W (along z) | Speed |
| Map | plasma, viridis, inferno, cividis; a diverging map is used automatically for the three components | plasma |
| Range | Auto shared, Auto per sheet, Fixed (min and max fields appear) | Auto shared |
| Arrows | Off, Direction (uniform length), Scaled (length ∝ in-plane speed, with a reference arrow in the legend) and a density slider of 12–40 arrows per side | Direction, 24 |
| Animate flow | Particles advected by the in-plane velocity (Sec. 5.7) | Off |
| Axes | m or D | m |
| Figure mode | White background, black text and centerline, like Fig. 5 | Off |
| Export | PNG of the visualization area, CSV of the sheet fields | |

### 3.6 Interaction details

Double-clicking a slider rail resets it to its default. Keys 1, 2 and 3 activate a sheet, Tab cycles through the visible sheets, Ctrl+O opens a model, Ctrl+S exports a PNG, Esc clears the pinned probe and F3 toggles a performance overlay (points per update, compute time, frame rate). Value boxes have a fixed width and right-aligned numbers so the layout does not shift while a value changes. All state is saved on exit and restored on the next start.

### 3.7 Visual design

The field is the brightest thing on screen. Everything around it is a desaturated indigo derived from the dark end of the plasma colormap, so the low-velocity regions melt into the frame and the eye goes straight to the jet. The three sheet colors are taken from the three common laser lines (green 532 nm, blue 473 nm, red 638 nm), which ties the sheet identity to the light sheet of the PIV setup in Fig. 1. A sheet's letter and color are identical everywhere it appears: the panel row, its slider fill, its tile frame and header, and its quad in the locator. Letters always accompany colors so red and green are never the only distinction.

| Token | Hex | Use |
|---|---|---|
| Tunnel | `#121429` | Visualization background |
| Bench | `#1A1D38` | Side panel and display bar surface |
| Plate | `#262A4D` | Slider tracks, inputs, collapsed sheet rows |
| Rule | `#383D66` | Dividers, tile frames, ticks, hatch |
| Chalk | `#E8E9F3` | Primary text, arrows, centerline |
| Graphite | `#9497BD` | Secondary text, units, tick labels |
| Sheet A (532 nm) | `#4FE38A` | Sheet A identity |
| Sheet B (473 nm) | `#42B4FF` | Sheet B identity |
| Sheet C (638 nm) | `#FF6070` | Sheet C identity |
| Caution | `#F3B54A` | Extrapolation chip only |

Graphite on Bench has a contrast ratio of roughly 5.7:1 and Chalk on Bench well above 10:1, so both meet WCAG AA for small text.

Typography uses one family in two widths: IBM Plex Sans (regular and medium) for the interface and IBM Plex Sans Condensed for tick labels and tile headers, where horizontal space is scarce. The scale is 15 px medium for the two panel titles, 13 px for labels and values, 12 px condensed for ticks. All text is sentence case and every number carries its unit. egui does not apply OpenType features, so check whether Plex's default digits are tabular; the fixed-width value boxes prevent layout jumps either way. Plex is under the SIL Open Font License and is embedded with `include_bytes!`.

Shapes follow function: plot tiles have square corners because they are measurement surfaces, controls have a 3 px radius, chips are fully rounded, and there are no drop shadows. The two panels are separated by surface tone and one rule, not by boxed cards. Motion appears only in response to the user: the color range eases over 150 ms when it changes, and the pending-result line appears during long computations. The flow animation is opt-in.

A first draft used a neutral near-black with a single cyan accent; it was dropped because it is a generic look and its gray clashes with the saturated blue at the low end of plasma. Figure mode exists for the opposite need: producing white-background images that sit next to Fig. 5 in a paper or slide.

In egui, the theme is a `Visuals::dark()` with `panel_fill`, `window_fill`, `extreme_bg_color`, `faint_bg_color`, the widget fills and strokes, `override_text_color` and `slider_trailing_fill = true` overridden from the tokens. Per-sheet slider color is a `ui.scope` that sets `selection.bg_fill` to the sheet color before drawing that sheet's sliders.

---

## 4. Geometry

### 4.1 Sheet frame

```
n = ( cos θ cos φ,  cos θ sin φ,  sin θ)      unit normal of the plane
u = ( sin φ,       −cos φ,        0    )      image right
v = (−sin θ cos φ, −sin θ sin φ,  cos θ)      image up
p(a, b) = d n + a u + b v                     world point of in-plane coordinates (a, b)
```

The three vectors are orthonormal for every φ and θ, including θ = ±90°, and change continuously with the sliders, so the image never flips while an angle is dragged. Because u × v = −n, the viewer sits on the −n side looking along +n and the image is never mirrored. The point d·n is the projection of the drone center onto the plane, so (a, b) = (0, 0) is always the point of the plane closest to the drone.

| Preset | φ | θ | d | Plane | Image right / up | Viewer position |
|---|---|---|---|---|---|---|
| Side (as Fig. 5) | 90° | 0° | 0 | y = 0 | +x / +z | Drone's right side |
| Rear | 0° | 0° | −2 D | x = −2 D | −y / +z | Behind the drone, looking forward |
| Top | 90° | −90° | 3 D | z = −3 D | +x / +y | Above, looking down |

In the side view, the freestream arrows point left and the wake bends down and to the left, exactly as in Fig. 5. In the rear view, the drone's right appears on the right of the image. In the top view, x points right and y up, the usual map orientation.

### 4.2 Field-of-view window

```
λ(e) = clamp(e·x̂ + e·ẑ, −1, 1)          alignment of image axis e with "front/above"
c_a  = −L/4 · λ(u),   a ∈ [c_a − L/2, c_a + L/2]
c_b  = −L/4 · λ(v),   b ∈ [c_b − L/2, c_b + L/2]
```

An axis with λ = 1 spans [−3L/4, L/4], i.e. 75 % behind or below and 25 % in front or above; a lateral axis (λ = 0) spans [−L/2, L/2]. For the side view both axes are 75/25, for the rear view the vertical axis is 75/25 and the horizontal one symmetric, and for the top view the forward axis is 75/25 and the lateral one symmetric.

### 4.3 Sampling grid and resolution

Each sheet is sampled on an N × N grid of cell centers with spacing h = L/N. Because the model is piecewise constant over cells of 0.2 D in the wake-aligned frame (Algorithm 2), sampling finer than about 0.05 D adds no information; linear texture filtering softens the cell edges on screen. The full resolution is N = clamp(⌈L / 0.05 D⌉, 128, min(384, tile width in pixels)) and the preview resolution is N/2. With the default L = 9 D, this gives N = 180 per sheet.

Samples are stored row by row from the bottom (k = 0 at b_min) to the top. Texture row 0 is the top edge in egui, so colorizing writes row N − 1 − k.

### 4.4 Overlays

**Wake centerline.** The preferred source is the model crate's own centerline lookup table, because the overlay then matches exactly the curve the coordinate transformation uses. The fallback is Eq. (4) with the fitted values from Sec. V-A (α = 0.485, β = 0.625, γ = 1.280), solved for x:

```
x̃_c = −( (−z̃_c) / (α (Uᵢ/U∞)^γ) )^(1/β)      for z̃_c ∈ [−16.5, 0]
x̃_c = 0                                        for z̃_c ∈ [0, 3.5] (vertical above the rotors)
```

For U∞ → 0, the curve is the vertical line x = 0. Sampling z̃ densely (2000 points) keeps the curve smooth even where it becomes nearly horizontal at high U∞/Uᵢ. Points are converted to meters by multiplying by D.

For each sheet, every centerline vertex is transformed to (a, b, δ) with δ = n̂·**p** − d. Segments are drawn with opacity 1 − |δ|/(0.5 D), clamped at zero, so the curve appears where it lies in or near the plane, and a ring marks every sign change of δ (found by linear interpolation), which is where the wake center pierces the sheet. In the side view δ ≡ 0 and the whole curve is drawn as in Fig. 5; in the rear and top views the ring shows the wake center. A dashed full projection of the curve can be switched on but is off by default because it is easy to misread. The line is Chalk with a 2 px dark halo so it stays visible on both ends of the colormap (black without halo in figure mode).

**Drone silhouette.** The rotors of the X-configuration sit at (±D/(2√2), ±D/(2√2), 0), with the two front rotors on the +x side. They are drawn as 32-sided polygons of radius 0.25 D (a cosmetic value; Table I gives rotor-to-D ratios of 0.4–0.58), with the two arms connecting diagonal rotors, projected onto the sheet with opacity fading over |δ| ∈ [0, 1.5 D]. The silhouette is drawn at zero pitch, consistent with the model frame; the measured pitch is part of the training data (Sec. IV-A.2), not an input.

**Freestream glyph.** The in-plane projection of −x̂ is drawn as a small arrow in the tile corner, labeled with U∞, when its length exceeds 0.3. Otherwise a circled dot (flow towards the viewer) or circled cross (flow away from the viewer) is shown, which is what the rear view needs.

### 4.5 Validity mask

The adapter (Sec. 5.4) returns NaN for points outside the region where the model has data: cells without training samples and, optionally, points outside the CFD box. Masked pixels are transparent in the texture, so the hatch drawn underneath shows through, and arrows and particles skip them. The display option *Outside model: hatch / freestream* fills those points with **U** = (−U∞, 0, 0) instead, which follows the extrapolation idea in the paper's limitations.

### 4.6 Locator projection

The locator camera reuses the sheet frame formula with its own angles, defaulting to (φ_c, θ_c) = (60°, −25°), which looks from behind, the drone's right and above. A world point maps to the screen as (**p**·u_c, −**p**·v_c) × scale + center, with depth **p**·n_c (larger is farther). Each sheet is drawn as the parallelogram through the four window corners p(a₀, b₀), p(a₁, b₀), p(a₁, b₁), p(a₀, b₁), filled with its color at 16 % opacity and outlined at 90 %, sorted from far to near. The CFD box, the centerline, the drone and the axis triad are drawn on top. The scale fits the bounding box of all visible windows and the drone. The painter's algorithm ignores intersecting planes, which is acceptable for an orientation aid.

---

## 5. Architecture

### 5.1 Technology choice

| Criterion | Rust, eframe/egui | Python, PySide6 + pyqtgraph |
|---|---|---|
| Model access | Direct crate call on `f32` slices, no copies | PyO3 binding with NumPy round trips; the binding must release the GIL for a background thread to help |
| Real-time behavior | UI thread fully independent of compute; 60 fps is easy | Good: `ImageItem` is fast, but overlays and per-frame Python logic cost more |
| One to three sheets | A loop over visible sheets each frame | Creating, hiding and reconnecting widgets |
| Control over the look | Full custom painting | Qt stylesheets and pyqtgraph theming |
| 3D locator | Hand-written projection, about 150 lines | Ready-made with `pyqtgraph.opengl` |
| Distribution | One binary | Python environment plus the compiled extension |
| Iteration speed | Compile cycles | Fast |

The plan uses Rust; Sec. 10 describes the Python variant for completeness.

### 5.2 Workspace layout

The viewer is a new binary crate next to the existing ones, so the model crate stays free of GUI dependencies.

```
airflow/                          existing workspace
├─ crates/airflow-model/          existing model crate (small API additions, Sec. 11)
├─ crates/airflow-py/             existing Python bindings
└─ crates/airflow-viewer/         new
   ├─ Cargo.toml
   ├─ assets/fonts/               IBM Plex Sans, IBM Plex Sans Condensed (OFL)
   └─ src/
      ├─ main.rs                  window options, fonts, theme, CLI argument for the model path
      ├─ app.rs                   ViewerApp: update loop, panel layout, scheduling, result polling
      ├─ state.rs                 SheetParams, DroneParams, DisplayParams, presets, serde
      ├─ geometry.rs              sheet frame, window, sampling, centerline, drone outline
      ├─ model.rs                 FlowModel trait and the adapter to airflow-model
      ├─ compute.rs               Mailbox, Job, FieldBatch, worker thread
      ├─ colormap.rs              LUTs, colorize, auto range, tick generation
      ├─ theme.rs                 tokens, egui Visuals and Style, per-sheet scopes
      ├─ ui/
      │  ├─ fov_panel.rs          sheet count, sheet rows, presets, sliders
      │  ├─ drone_panel.rs        preset, mass, D, U∞, readouts, envelope chip
      │  └─ display_bar.rs
      └─ view/
         ├─ tiles.rs              tiling, colorbar, performance overlay
         ├─ sheet_view.rs         hatch, texture, arrows, overlays, axes, probe
         ├─ particles.rs          optional flow animation
         └─ locator.rs            3D sheet locator
```

### 5.3 Threads and data flow

```
UI thread (egui, reactive, ≤ 60 fps)               compute thread (rayon pool, cores − 1)
──────────────────────────────────────             ───────────────────────────────────────
sliders ─► AppState
AppState ─► desired SheetKey per sheet
keys ≠ cache and ≠ last submitted? ──put(Job)──►  Mailbox (one slot, newest replaces older)
                                                   take(Job)
                                                   sample grids of all requested sheets
                                                   model.eval_batch(all points)  ← one call
                                                   split per sheet
poll: try_recv ◄──────── FieldBatch (mpsc) ◄────── send, then ctx.request_repaint()
store in per-sheet cache, mark texture dirty
colorize dirty sheets ─► texture.set(...)
draw tiles, overlays, colorbar, locator
```

egui only repaints on input or on request, so the app uses no CPU when idle. The worker calls `ctx.request_repaint()` after each result, which wakes the UI exactly when there is something new to show. The flow animation, when enabled, requests continuous repaints.

### 5.4 Model adapter

The viewer talks to the model through a small trait, so the rest of the code does not depend on the crate's exact API and tests can use a cheap analytic stand-in.

```rust
pub trait FlowModel: Send + Sync + 'static {
    /// Total mean velocity [m/s] in the paper's Cartesian frame at `pts` [m].
    /// Writes NaN for points outside the model's valid domain.
    fn eval_batch(&self, pts: &[[f32; 3]], drone: &DroneParams, out: &mut [[f32; 3]]);

    /// Wake centerline [m] as used by the coordinate transformation, from z = 3.5 D down.
    fn centerline(&self, drone: &DroneParams) -> Vec<[f32; 3]>;

    /// Initial induced velocity Uᵢ [m/s], Eq. (3).
    fn induced_velocity(&self, drone: &DroneParams) -> f32;
}
```

`CrateModel` wraps the existing model type and maps these three methods onto its batch API, converting units (g or kg, mm or m) and layouts (array of structs or struct of arrays, `f32` or `f64`) as needed. The open points about the crate are listed in Sec. 11.

### 5.5 State and persistence

`AppState` holds everything the user sets: the sheet count, three `SheetParams` (all three always exist; only the first `sheet_count` are shown), the active sheet, `DroneParams`, the preset, the scale-with-drone flag and `DisplayParams`. It derives `Serialize` and `Deserialize` and is saved with eframe's persistence feature. Runtime data stays outside it: the model handle, the mailbox and receiver, the per-sheet field cache and textures, the color-range animation state, the locator camera, probe positions and timing statistics.

### 5.6 Scheduling, coalescing and caching

Every frame, the app computes a `SheetKey` for each visible sheet from its quantized geometry, the quantized drone parameters and the target resolution (preview while `ctx.dragged_id()` is set, full otherwise). A sheet needs computing when its cached field has a different key. If the list of needed (sheet, key) pairs differs from the one submitted last, a new `Job` with all needed sheets is put into the mailbox. Because the job is always built from the current cache state, a job that gets replaced in the mailbox before the worker takes it loses nothing: its successor contains every sheet that is still missing.

Results arrive in submission order because there is one worker, and each one simply overwrites the cache slot of its sheet. A result whose key no longer matches the desired key is still displayed, since a slightly outdated image is better than none, and the newer request is already queued.

When the drone parameters or U∞ change, all visible sheets go into one job and share the centerline lookup table built by the batch call. When only one sheet's geometry changes, only that sheet is recomputed.

The preview step is adaptive: the app keeps a running estimate of the cost per point, and if the full-resolution job would take less than about 12 ms, it skips the preview and computes at full resolution while dragging.

### 5.7 Rendering pipeline

When a sheet's field or any color setting changes, the app computes the chosen scalar per sample, maps it through a 256-entry lookup table built from the `colorous` gradients, writes RGBA bytes (transparent for NaN) and updates the sheet's texture with `TextureOptions::LINEAR`. For auto ranges, the upper limit is the 99.5th percentile of the scalar over all visible sheets, found with `select_nth_unstable_by` in linear time and rounded to a 1-2-5 value. For the velocity components, the range is symmetric around zero. To avoid flicker while dragging, the range only follows the target when it moves by more than 8 % or the drag ends, and then eases there over 150 ms.

Arrows sample the field at the centers of an M × M grid, project the velocity onto the plane (q_a = **U**·u, q_b = **U**·v) and draw a shaft and a triangular head centered on the sample. Opacity is the in-plane fraction |q|/|**U**| clamped to [0.25, 1], so arrows fade where the flow mostly crosses the sheet. Each arrow gets a dark halo underneath so it stays visible over the bright yellow of a strong jet.

The flow animation keeps about 1500 particles per sheet. Each frame, a particle moves by the bilinearly interpolated in-plane velocity times a playback rate chosen so that the freestream crosses the tile in about four seconds, leaves a short fading trail of its last eight positions, and respawns at a random valid position when it leaves the window, enters a masked region or exceeds its lifetime. The particles follow only the in-plane projection of a three-dimensional field, so the toggle is labeled as an illustration and is off by default.

---

## 6. Implementation details

The sketches below show structure and the non-obvious parts. egui's API changes between minor versions (for example corner radius fields and `ColorImage` constructors), so pin the version at project start and adjust names accordingly.

### 6.1 Cargo.toml

```toml
[package]
name = "airflow-viewer"
edition = "2021"

[dependencies]
airflow-model = { path = "../airflow-model" }
eframe   = { version = "<pin current>", features = ["persistence"] }
egui     = "<same as eframe>"
nalgebra = "<same as airflow-model>"
rayon    = "1"
colorous = "1"
serde    = { version = "1", features = ["derive"] }
rfd      = "<pin current>"                                    # file dialog for "Open model…"
image    = { version = "<pin current>", default-features = false, features = ["png"] }  # PNG export

[profile.release]
lto = "thin"
codegen-units = 1

# Keep debug builds usable: the model and egui are slow unoptimized.
[profile.dev.package."*"]
opt-level = 3
```

Check eframe's minimum supported Rust version against the toolchain already used for the model crate.

### 6.2 State

```rust
use serde::{Deserialize, Serialize};

pub const MAX_SHEETS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SheetParams {
    pub azimuth_deg: f32,   // φ
    pub elevation_deg: f32, // θ
    pub offset_m: f32,      // d, plane n·p = d
    pub size_m: f32,        // L, side of the square window
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DroneParams {
    pub mass_kg: f32,
    pub d_m: f32,   // diagonal motor-to-motor distance D
    pub u_inf: f32, // freestream [m/s]
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DronePreset { Crazyflie21, CrazyflieBrushless, Starling2, StormDrone, Custom }

impl DronePreset {
    pub fn params(self) -> Option<(f32, f32)> {
        match self {
            Self::Crazyflie21        => Some((0.0345, 0.092)),
            Self::CrazyflieBrushless => Some((0.0404, 0.101)),
            Self::Starling2          => Some((0.293,  0.220)),
            Self::StormDrone         => Some((1.682,  0.421)),
            Self::Custom             => None,
        }
    }
}

#[derive(Clone, Copy)]
pub enum SheetPreset { Side, Rear, Top }

impl SheetPreset {
    pub fn apply(self, s: &mut SheetParams, d: f32) {
        let (az, el, off) = match self {
            Self::Side => (90.0, 0.0, 0.0),
            Self::Rear => (0.0, 0.0, -2.0 * d),
            Self::Top  => (90.0, -90.0, 3.0 * d),
        };
        (s.azimuth_deg, s.elevation_deg, s.offset_m) = (az, el, off);
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AppState {
    pub sheet_count: usize,               // 1..=3
    pub sheets: [SheetParams; MAX_SHEETS],
    pub active_sheet: usize,
    pub drone: DroneParams,
    pub preset: DronePreset,
    pub scale_with_drone: bool,
    pub display: DisplayParams,           // color quantity, map, range, arrows, units, figure mode
}
```

### 6.3 Geometry

```rust
use nalgebra::Vector3;
pub type V3 = Vector3<f32>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheetFrame { pub n: V3, pub u: V3, pub v: V3, pub d: f32 }

impl SheetFrame {
    pub fn from_angles(az_deg: f32, el_deg: f32, d: f32) -> Self {
        let (sp, cp) = az_deg.to_radians().sin_cos();
        let (st, ct) = el_deg.to_radians().sin_cos();
        Self {
            n: V3::new(ct * cp, ct * sp, st),
            u: V3::new(sp, -cp, 0.0),
            v: V3::new(-st * cp, -st * sp, ct),
            d,
        }
    }
    pub fn from_params(p: &SheetParams) -> Self {
        Self::from_angles(p.azimuth_deg, p.elevation_deg, p.offset_m)
    }
    pub fn to_world(&self, a: f32, b: f32) -> V3 { self.n * self.d + self.u * a + self.v * b }
    /// In-plane coordinates and signed distance from the plane.
    pub fn to_plane(&self, p: &V3) -> (f32, f32, f32) {
        let q = p - self.n * self.d;
        (q.dot(&self.u), q.dot(&self.v), p.dot(&self.n) - self.d)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window { pub a0: f32, pub a1: f32, pub b0: f32, pub b1: f32 }

/// Square window of side `size`; 75 % behind/below along forward/up axes, symmetric laterally.
pub fn fov_window(f: &SheetFrame, size: f32) -> Window {
    let lead = |e: &V3| (e.x + e.z).clamp(-1.0, 1.0);
    let ca = -0.25 * size * lead(&f.u);
    let cb = -0.25 * size * lead(&f.v);
    Window { a0: ca - 0.5 * size, a1: ca + 0.5 * size, b0: cb - 0.5 * size, b1: cb + 0.5 * size }
}

/// Appends n × n cell-centered samples, rows from bottom (b0) to top.
pub fn append_samples(f: &SheetFrame, w: &Window, n: usize, out: &mut Vec<[f32; 3]>) {
    let h = (w.a1 - w.a0) / n as f32;
    out.reserve(n * n);
    for k in 0..n {
        let b = w.b0 + (k as f32 + 0.5) * h;
        for j in 0..n {
            let p = f.to_world(w.a0 + (j as f32 + 0.5) * h, b);
            out.push([p.x, p.y, p.z]);
        }
    }
}

/// Fallback centerline from Eq. (4) with the fitted parameters of Sec. V-A.
pub fn centerline_eq4(u_inf: f32, u_i: f32, d: f32, samples: usize) -> Vec<V3> {
    const ALPHA: f32 = 0.485;
    const BETA: f32 = 0.625;
    const GAMMA: f32 = 1.280;
    let mut pts = vec![V3::new(0.0, 0.0, 3.5 * d), V3::zeros()];
    let k = if u_inf > 1e-3 { ALPHA * (u_i / u_inf).powf(GAMMA) } else { f32::INFINITY };
    for i in 1..=samples {
        let zt = -16.5 * i as f32 / samples as f32;
        let xt = -((-zt) / k).powf(1.0 / BETA);   // 0 when k is infinite (hover)
        if xt < -16.5 { break; }
        pts.push(V3::new(xt * d, 0.0, zt * d));
    }
    pts
}
```

### 6.4 Mailbox and worker

```rust
use std::sync::{mpsc, Arc, Condvar, Mutex};

/// One-slot mailbox: `put` replaces whatever is pending, so the worker always gets the newest job.
pub struct Mailbox<T> { slot: Mutex<Option<T>>, cv: Condvar }

impl<T> Mailbox<T> {
    pub fn new() -> Self { Self { slot: Mutex::new(None), cv: Condvar::new() } }
    pub fn put(&self, item: T) {
        *self.slot.lock().unwrap() = Some(item);
        self.cv.notify_one();
    }
    pub fn take(&self) -> T {
        let mut g = self.slot.lock().unwrap();
        loop {
            if let Some(v) = g.take() { return v; }
            g = self.cv.wait(g).unwrap();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SheetKey { geom: [i32; 4], drone: [i32; 3], n: u16 }

pub struct SheetJob { pub slot: usize, pub key: SheetKey, pub frame: SheetFrame, pub window: Window, pub n: usize }
pub struct Job { pub id: u64, pub drone: DroneParams, pub sheets: Vec<SheetJob> }
pub enum Msg { Job(Job), Quit }

pub struct SheetField {
    pub slot: usize, pub key: SheetKey, pub n: usize,
    pub frame: SheetFrame, pub window: Window,
    pub vel: Vec<[f32; 3]>,
}
pub struct FieldBatch { pub id: u64, pub fields: Vec<SheetField>, pub points: usize, pub compute_ms: f32 }

pub fn spawn_worker(
    model: Arc<dyn FlowModel>,
    inbox: Arc<Mailbox<Msg>>,
    tx: mpsc::Sender<FieldBatch>,
    ctx: egui::Context,
) -> std::thread::JoinHandle<()> {
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get()).saturating_sub(1).max(1);
    std::thread::Builder::new()
        .name("airflow-compute".into())
        .spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("rayon pool");
            let (mut pts, mut vel) = (Vec::new(), Vec::new());
            while let Msg::Job(job) = inbox.take() {
                let t0 = std::time::Instant::now();
                pts.clear();
                for s in &job.sheets { append_samples(&s.frame, &s.window, s.n, &mut pts); }
                vel.clear();
                vel.resize(pts.len(), [f32::NAN; 3]);
                // One call for all sheets: the centerline lookup tables are built once.
                pool.install(|| model.eval_batch(&pts, &job.drone, &mut vel));
                let mut offset = 0;
                let fields = job.sheets.into_iter().map(|s| {
                    let m = s.n * s.n;
                    let f = SheetField { slot: s.slot, key: s.key, n: s.n, frame: s.frame,
                                         window: s.window, vel: vel[offset..offset + m].to_vec() };
                    offset += m;
                    f
                }).collect();
                let batch = FieldBatch { id: job.id, fields, points: pts.len(),
                                         compute_ms: t0.elapsed().as_secs_f32() * 1e3 };
                if tx.send(batch).is_err() { break; }
                ctx.request_repaint();
            }
        })
        .expect("spawn compute thread")
}
```

Running the model inside `pool.install` keeps its rayon work off one core, so the UI thread is never starved. On exit, `ViewerApp::on_exit` puts `Msg::Quit` and joins the thread.

### 6.5 App skeleton

```rust
impl eframe::App for ViewerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_results();
        self.handle_shortcuts_and_drops(ctx);

        egui::SidePanel::right("controls").resizable(true).default_width(340.0).min_width(300.0)
            .show(ctx, |ui| {
                egui::TopBottomPanel::bottom("drone_and_flight")
                    .show_inside(ui, |ui| ui::drone_panel(ui, &mut self.state, &self.readouts));
                egui::CentralPanel::default().show_inside(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| ui::fov_panel(ui, self));
                });
            });

        // Added after the side panel, so it spans only the visualization column.
        egui::TopBottomPanel::top("display_bar").show(ctx, |ui| ui::display_bar(ui, &mut self.state.display));

        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(theme::TUNNEL))
            .show(ctx, |ui| view::tiles(ui, self));

        self.schedule_compute(ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.state);
    }
}

impl ViewerApp {
    fn poll_results(&mut self) {
        while let Ok(batch) = self.rx.try_recv() {
            self.stats.record(batch.points, batch.compute_ms);
            for f in batch.fields {
                self.texture_dirty[f.slot] = true;
                self.cache[f.slot] = Some(f);
            }
        }
    }

    fn schedule_compute(&mut self, ctx: &egui::Context) {
        if self.model.is_none() { return; }
        let preview = ctx.dragged_id().is_some() && !self.stats.full_res_is_cheap();
        let sheets: Vec<SheetJob> = (0..self.state.sheet_count)
            .map(|slot| self.desired_job(slot, preview))
            .filter(|job| self.cache[job.slot].as_ref().map(|f| f.key) != Some(job.key))
            .collect();
        let keys: Vec<(usize, SheetKey)> = sheets.iter().map(|s| (s.slot, s.key)).collect();
        if keys != self.last_submitted {
            self.last_submitted = keys;
            if !sheets.is_empty() {
                self.next_id += 1;
                self.inbox.put(Msg::Job(Job { id: self.next_id, drone: self.state.drone, sheets }));
            }
        }
    }
}
```

`desired_job` builds the `SheetFrame`, the `Window`, the resolution from Sec. 4.3 and a `SheetKey` from the parameters quantized to 0.1 mm, 0.01° and 0.1 g.

### 6.6 Tiles and drawing a sheet

```rust
/// Largest square tiles for n sheets in `avail`, centered; `margin` reserves room for header and axes.
pub fn tile_rects(avail: egui::Rect, n: usize, gap: f32, margin: egui::Vec2) -> Vec<egui::Rect> {
    let (mut best_side, mut best_cols) = (0.0, 1);
    for cols in 1..=n {
        let rows = n.div_ceil(cols);
        let w = (avail.width() - gap * (cols - 1) as f32) / cols as f32 - margin.x;
        let h = (avail.height() - gap * (rows - 1) as f32) / rows as f32 - margin.y;
        if w.min(h) > best_side { (best_side, best_cols) = (w.min(h), cols); }
    }
    // Place n squares of side best_side in best_cols columns, offset by margin, centered in avail.
    layout_grid(avail, n, best_cols, best_side, gap, margin)
}

struct PlaneToScreen { rect: egui::Rect, w: Window }

impl PlaneToScreen {
    fn pos(&self, a: f32, b: f32) -> egui::Pos2 {
        egui::pos2(
            egui::remap(a, self.w.a0..=self.w.a1, self.rect.left()..=self.rect.right()),
            egui::remap(b, self.w.b0..=self.w.b1, self.rect.bottom()..=self.rect.top()),
        )
    }
}

pub fn colorize(field: &SheetField, scalar: impl Fn(&[f32; 3]) -> f32,
                lut: &[[u8; 4]; 256], (lo, hi): (f32, f32)) -> egui::ColorImage {
    let n = field.n;
    let mut rgba = vec![0u8; n * n * 4];          // NaN stays transparent, the hatch shows through
    for k in 0..n {
        let row = n - 1 - k;                       // texture row 0 is the top edge
        for j in 0..n {
            let s = scalar(&field.vel[k * n + j]);
            if s.is_finite() {
                let t = ((s - lo) / (hi - lo)).clamp(0.0, 1.0);
                rgba[(row * n + j) * 4..][..4].copy_from_slice(&lut[(t * 255.0) as usize]);
            }
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([n, n], &rgba)
}

fn draw_arrow(p: &egui::Painter, center: egui::Pos2, dir: egui::Vec2, len: f32,
              color: egui::Color32, halo: egui::Color32) {
    let tail = center - dir * (0.5 * len);
    let tip = center + dir * (0.5 * len);
    let head = (0.4 * len).min(7.0);
    let side = egui::vec2(-dir.y, dir.x) * (0.5 * head);
    let base = tip - dir * head;
    p.line_segment([tail, base], egui::Stroke::new(3.0, halo));
    p.line_segment([tail, base], egui::Stroke::new(1.2, color));
    p.add(egui::Shape::convex_polygon(vec![tip, base + side, base - side], color,
                                      egui::Stroke::new(1.0, halo)));
}
```

Drawing order inside `sheet_view`: allocate the tile with `Sense::click()`, get `ui.painter_at(rect)` so everything is clipped, draw the hatch (diagonal lines every 8 px in the rule color), the texture with `painter.image(tex.id(), rect, uv(0..1), Color32::WHITE)`, the arrows, the centerline with halo and crossing rings, the drone silhouette, the freestream glyph, the probe, then the header, ticks and frame outside the clipped area. Arrow directions come from the in-plane components as `vec2(q_a, -q_b) / |q|`, because screen y points down.

### 6.7 Locator

```rust
pub struct OrbitCamera { pub az_deg: f32, pub el_deg: f32 }

impl OrbitCamera {
    pub fn frame(&self) -> SheetFrame { SheetFrame::from_angles(self.az_deg, self.el_deg, 0.0) }
    pub fn drag(&mut self, delta: egui::Vec2) {
        self.az_deg -= 0.4 * delta.x;
        self.el_deg = (self.el_deg + 0.4 * delta.y).clamp(-89.0, 89.0);
    }
}

fn project(cam: &SheetFrame, p: &V3, scale: f32, center: egui::Pos2) -> (egui::Pos2, f32) {
    (center + egui::vec2(p.dot(&cam.u), -p.dot(&cam.v)) * scale, p.dot(&cam.n))
}
```

A projected window is a parallelogram and therefore convex, so `Shape::convex_polygon` draws it directly. Quads are sorted by the depth of their centroid, largest first.

---

## 7. Performance budget

Estimates scale the paper's Table IV (4.16 ms for 10⁵ points with batch evaluation on eight cores of an i7-1265U).

| Stage | Size | Estimate |
|---|---|---|
| Model evaluation, full resolution | 3 sheets × 300² ≈ 270 k points | about 11 ms on 7–8 threads |
| Model evaluation, preview | 3 × 150² ≈ 68 k points | about 3 ms |
| Model evaluation, default view | 3 × 180² ≈ 97 k points | about 4 ms |
| Sampling the points | 270 k | below 1 ms |
| Colorizing and texture upload | 270 k pixels | about 1 ms |
| Arrows | 3 × 24² ≈ 1.7 k arrows | about 1 ms of tessellation |
| Flow animation | 3 × 1500 particles | below 1 ms |
| Locator | fewer than 200 shapes | negligible |

The targets are a constant 60 fps on the UI thread regardless of the model, an image update within two frames while dragging, the full-resolution image within 50 ms of releasing a slider, and close to zero CPU use while idle with the animation off. The F3 overlay reports points per update, compute time and frame rate to check these targets on the actual machine.

---

## 8. Testing and validation

**Geometry unit tests** check that the sheet frame is orthonormal with u × v = −n for random angles including the poles, that the three presets produce the axes and plane equations in Sec. 4.1, that the side preset gives the 75/25 window on both axes while the rear and top presets are symmetric on their lateral axis, and that `to_plane(to_world(a, b))` returns (a, b, 0).

**Centerline tests** compare `centerline_eq4` against the crate's centerline for several U∞ and drones, and check that U∞ = 0 gives the vertical line.

**Adapter tests** evaluate a fixed set of random points through the Rust adapter and through the existing Python bindings and require identical results, which catches unit and axis mix-ups. A further test checks that points far outside the domain come back as NaN.

**Visual check against the paper.** With the Crazyflie 2.1 preset, the side preset and L ≈ 9 D, the tiles at U∞ = 0.5, 1.0, 1.5, 2.0 and 2.5 m/s should look like the "Model" row of Fig. 5, including the centerline. If your egui version ships `egui_kittest`, these views can become snapshot tests.

**Responsiveness checks** drag the freestream slider continuously with three full-size sheets and confirm with the F3 overlay that the frame rate stays at 60 fps and that the image follows the slider.

---

## 9. Milestones

| Milestone | Content | Done when |
|---|---|---|
| 1. Skeleton | eframe window, theme, fonts, right column with both panels, all sliders bound to `AppState`, persistence | All controls work and survive a restart |
| 2. Geometry | Sheet frame, window, sampling, centerline, drone outline with unit tests | Tests in Sec. 8 pass |
| 3. One sheet | Model adapter, synchronous evaluation, colorized texture, colorbar | Side view of the Crazyflie resembles Fig. 5 |
| 4. Live and multi-sheet | Worker, mailbox, cache, preview and full resolution, tiling for one to three sheets | 60 fps while dragging with three sheets |
| 5. Overlays | Arrows, centerline with crossings, drone silhouette, hatch mask, axes, freestream glyph, hover and pinned probe | All overlays correct for the three presets |
| 6. Locator and polish | 3D locator, consistent sheet identity, envelope chip, empty state, shortcuts | A new user can orient every sheet from the locator alone |
| 7. Extras | Flow animation, figure mode, PNG and CSV export, F3 overlay, snapshot tests | Exported figure sits cleanly next to Fig. 5 |

---

## 10. Python alternative

If the app should live in Python instead, the same architecture carries over with PySide6 and pyqtgraph.

The main window is a `QSplitter` with a `pg.GraphicsLayoutWidget` on the left and a `QScrollArea` holding the two `QGroupBox` panels on the right. Each sheet is a `PlotItem` with `setAspectLocked(True)`, an `ImageItem` with the plasma colormap for the field, one `PlotCurveItem(connect="pairs")` holding all arrow shafts and heads as line pairs (one item instead of thousands), a `PlotDataItem` for the centerline and a shared `ColorBarItem`. The locator becomes a `pyqtgraph.opengl.GLViewWidget` with one `GLMeshItem` per sheet. The labeled float sliders from `superqt` save writing a slider-plus-value widget. The theme tokens of Sec. 3.7 go into a Qt stylesheet.

```python
import threading
from PySide6 import QtCore

class Mailbox:
    """One slot, newest job replaces older ones."""
    def __init__(self):
        self._job, self._cv = None, threading.Condition()
    def put(self, job):
        with self._cv:
            self._job = job
            self._cv.notify()
    def take(self):
        with self._cv:
            while self._job is None:
                self._cv.wait()
            job, self._job = self._job, None
            return job

class Worker(QtCore.QThread):
    finished_batch = QtCore.Signal(object)

    def __init__(self, model, mailbox):
        super().__init__()
        self.model, self.mailbox = model, mailbox

    def run(self):
        while (job := self.mailbox.take()) is not None:          # None means quit
            pts = job.all_points()                               # (N, 3) float32, all sheets
            vel = self.model.eval_batch(pts, job.mass, job.d, job.u_inf)  # binding must release the GIL
            self.finished_batch.emit(job.split(vel))             # delivered on the GUI thread
```

The binding has to release the GIL during evaluation (PyO3's `allow_threads`, or its successor in your PyO3 version) and should accept and return NumPy arrays without copying; otherwise the worker thread blocks the GUI. With those two points in place, 30–60 fps is realistic, with arrows and per-frame Python logic as the main costs.

---

## 11. Open points about the existing model crate

| Topic | Question | Assumption in this plan |
|---|---|---|
| Batch API | Signature, `f32` or `f64`, array of structs or struct of arrays, units of mass and D | The adapter converts to and from `&[[f32; 3]]` in SI units |
| Outside the domain | Does the model return NaN, the freestream, a clamped cell, or panic? | The adapter writes NaN; the viewer masks or fills with the freestream |
| Reusable setup | Can the centerline lookup table be built once per (m, D, U∞) and reused for later calls? | Worth adding as `model.prepare(&drone) -> Prepared` with `Prepared::eval_batch`, so moving only a sheet skips the rebuild |
| Threading | Does the crate use rayon's global pool, and is the model `Send + Sync`? | The worker runs it inside its own pool via `install` |
| Centerline access | Is there a public function returning the fitted centerline? | Fallback to Eq. (4) with α = 0.485, β = 0.625, γ = 1.280 |
| Interpolation | Nearest cell only, or optional trilinear interpolation of the cell parameters? | Nearest cell; trilinear interpolation of ω would remove the visible cell structure at the cost of eight lookups per point |
| Hover | Is U∞ = 0 handled, where Eq. (4) has Uᵢ/U∞ → ∞? | The model treats it as a vertical wake; the viewer does the same for the overlay |
| Constants | Which ρ and g does the crate use for Uᵢ? | The viewer calls the crate's own Uᵢ function |
| CFD box | Are cells outside the CFD box flagged as untrained? | The adapter can additionally clip to the box of Sec. 2 |
