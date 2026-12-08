//! ViewerApp: the update loop, panel layout, scheduling of model evaluations and polling of their results.
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use egui::{Rect, TextureHandle, TextureOptions};

use crate::colormap::{self, AnimatedRange};
use crate::compute::{spawn_worker, Event, FieldBatch, Job, Mailbox, Msg, SheetField, SheetJob, SheetKey};
use crate::geometry::{fov_window, full_resolution, inside_cfd_box, V3};
use crate::model::FlowModel;
use crate::state::{AppState, ColorQuantity, DroneParams, OutsideMode, RangeMode, MAX_SHEETS};
use crate::theme;
use crate::view::particles::Particles;
use crate::view::{self, locator::OrbitCamera};
use crate::ui;

/// Per-sheet runtime data: the newest field, its display copy, texture and animation state.
pub struct SheetSlot {
    pub field: Option<SheetField>,
    /// Incremented whenever `field` is replaced.
    pub field_gen: u64,
    /// Velocity as displayed: masked to the CFD box and filled with the freestream if requested.
    pub disp: Vec<[f32; 3]>,
    disp_sig: Option<(u64, OutsideMode, bool)>,
    pub texture: Option<TextureHandle>,
    tex_sig: Option<(u64, ColorQuantity, crate::state::ColorMap, u32, u32)>,
    pub range: AnimatedRange,
    pub pending_since: Option<Instant>,
    /// Side of the tile in physical pixels, from the last frame (bounds the sampling resolution).
    pub tile_px: f32,
    pub particles: Particles,
}

impl SheetSlot {
    fn new(slot: usize) -> Self {
        Self {
            field: None,
            field_gen: 0,
            disp: Vec::new(),
            disp_sig: None,
            texture: None,
            tex_sig: None,
            range: AnimatedRange::new((0.0, 1.0)),
            pending_since: None,
            tile_px: 512.0,
            particles: Particles::new(slot as u64 + 1),
        }
    }
}

/// A probe point on a sheet, in world coordinates [m].
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub slot: usize,
    pub world: V3,
}

/// Timing statistics for the adaptive preview and the F3 overlay.
#[derive(Default)]
pub struct Stats {
    /// Running estimates of the cost per point [ms] with the exhaustive and the warm-started centerline search.
    pub ms_per_point_exact: Option<f32>,
    pub ms_per_point_warm: Option<f32>,
    pub last_points: usize,
    pub last_ms: f32,
    pub last_exact: bool,
    pub load_ms: f32,
    frame_times: std::collections::VecDeque<Instant>,
}

impl Stats {
    fn record(&mut self, points: usize, ms: f32, exact: bool) {
        if points == 0 {
            return;
        }
        (self.last_points, self.last_ms, self.last_exact) = (points, ms, exact);
        let per_point = ms / points as f32;
        let ema = if exact { &mut self.ms_per_point_exact } else { &mut self.ms_per_point_warm };
        *ema = Some(ema.map_or(per_point, |old| 0.7 * old + 0.3 * per_point));
    }

    /// Estimated time of a warm-started update of `points` points (warm starts are about 5× faster).
    pub fn estimate_warm_ms(&self, points: usize) -> Option<f32> {
        self.ms_per_point_warm.or(self.ms_per_point_exact.map(|c| c / 5.0)).map(|c| c * points as f32)
    }

    fn frame(&mut self, now: Instant) {
        self.frame_times.push_back(now);
        while self.frame_times.len() > 2 && now.duration_since(self.frame_times[0]) > Duration::from_secs(1) {
            self.frame_times.pop_front();
        }
    }

    /// Frame rate while repainting continuously; pauses longer than 200 ms (idle, reactive mode) are ignored.
    pub fn fps(&self) -> f32 {
        let (sum, count) = self
            .frame_times
            .iter()
            .zip(self.frame_times.iter().skip(1))
            .map(|(a, b)| b.duration_since(*a).as_secs_f32())
            .filter(|dt| *dt < 0.2)
            .fold((0.0, 0), |(s, c), dt| (s + dt, c + 1));
        if count > 0 && sum > 0.0 { count as f32 / sum } else { 0.0 }
    }
}

#[derive(Clone, Copy)]
enum DialogKind {
    OpenModel,
    SavePng,
    SaveCsv,
}

enum DialogResult {
    Cancelled,
    /// The dialog returned at once: no file dialog is available (e.g. no desktop portal).
    Unavailable(DialogKind),
    Picked(DialogKind, PathBuf),
}

pub struct ViewerApp {
    pub state: AppState,
    pub model: Option<Arc<dyn FlowModel>>,
    pub model_desc: String,
    model_gen: u32,
    pub loading: Option<PathBuf>,
    pub load_error: Option<String>,

    inbox: Arc<Mailbox>,
    rx: mpsc::Receiver<Event>,
    worker: Option<std::thread::JoinHandle<()>>,
    last_submitted: Vec<(usize, SheetKey)>,
    next_id: u64,
    last_batch_id: u64,

    pub slots: [SheetSlot; MAX_SHEETS],
    pub shared_range: AnimatedRange,
    range_sig: Option<Vec<u64>>,
    target_shared: (f32, f32),
    target_per_sheet: [(f32, f32); MAX_SHEETS],
    /// In-plane speed drawn as a full-cell arrow in "Scaled" mode [m/s].
    pub arrow_ref: f32,

    pub camera: OrbitCamera,
    pub locator_hover: Option<usize>,
    pub probe_hover: Option<Probe>,
    pub probe_pinned: Option<Probe>,
    pub stats: Stats,
    pub show_perf: bool,
    centerline: Option<(DroneParams, u32, Vec<V3>)>,

    ctx: egui::Context,
    dialog_tx: mpsc::Sender<DialogResult>,
    dialog_rx: mpsc::Receiver<DialogResult>,
    dialog_open: bool,
    pending_png: Option<PathBuf>,
    pub status: Option<(String, Instant)>,
    /// Visualization area in points, for the PNG export.
    pub viz_rect: Rect,
    /// Pixel side of one arrow cell in the first tile, for the scaled-arrow legend.
    pub arrow_cell_px: f32,
    pub last_frame: Instant,
}

impl ViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, cli_model: Option<PathBuf>) -> Self {
        theme::install(&cc.egui_ctx);
        let mut state: AppState =
            cc.storage.and_then(|s| eframe::get_value(s, eframe::APP_KEY)).unwrap_or_default();
        state.sanitize();

        let inbox = Arc::new(Mailbox::new());
        let (tx, rx) = mpsc::channel();
        let worker = spawn_worker(inbox.clone(), tx, cc.egui_ctx.clone());
        let (dialog_tx, dialog_rx) = mpsc::channel();

        let mut app = Self {
            state,
            model: None,
            model_desc: String::new(),
            model_gen: 0,
            loading: None,
            load_error: None,
            inbox,
            rx,
            worker: Some(worker),
            last_submitted: Vec::new(),
            next_id: 0,
            last_batch_id: 0,
            slots: std::array::from_fn(SheetSlot::new),
            shared_range: AnimatedRange::new((0.0, 1.0)),
            range_sig: None,
            target_shared: (0.0, 1.0),
            target_per_sheet: [(0.0, 1.0); MAX_SHEETS],
            arrow_ref: 1.0,
            camera: OrbitCamera::default(),
            locator_hover: None,
            probe_hover: None,
            probe_pinned: None,
            stats: Stats::default(),
            show_perf: false,
            centerline: None,
            ctx: cc.egui_ctx.clone(),
            dialog_tx,
            dialog_rx,
            dialog_open: false,
            pending_png: None,
            status: None,
            viz_rect: Rect::NOTHING,
            arrow_cell_px: 20.0,
            last_frame: Instant::now(),
        };

        let path = cli_model
            .or_else(|| app.state.model_path.clone().filter(|p| p.exists()))
            .or_else(default_model_path);
        if let Some(path) = path {
            app.load_model(path);
        }
        app
    }

    pub fn load_model(&mut self, path: PathBuf) {
        self.load_error = None;
        self.loading = Some(path.clone());
        self.inbox.put(Msg::Load(path));
    }

    pub fn open_model_dialog(&mut self) {
        self.spawn_dialog(DialogKind::OpenModel, || {
            rfd::FileDialog::new().set_title("Open QuadFlow model").add_filter("QuadFlow model", &["npz"]).pick_file()
        });
    }

    pub fn export_png_dialog(&mut self) {
        self.spawn_dialog(DialogKind::SavePng, || {
            rfd::FileDialog::new()
                .set_title("Export PNG of the visualization")
                .set_file_name("airflow.png")
                .add_filter("PNG image", &["png"])
                .save_file()
        });
    }

    pub fn export_csv_dialog(&mut self) {
        self.spawn_dialog(DialogKind::SaveCsv, || {
            rfd::FileDialog::new()
                .set_title("Export CSV of the sheet fields")
                .set_file_name("airflow_sheets.csv")
                .add_filter("CSV", &["csv"])
                .save_file()
        });
    }

    /// File dialogs block, so they run on their own thread and report back through a channel.
    fn spawn_dialog(&mut self, kind: DialogKind, dialog: impl FnOnce() -> Option<PathBuf> + Send + 'static) {
        if self.dialog_open {
            return;
        }
        self.dialog_open = true;
        let tx = self.dialog_tx.clone();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            // The dialogs go through the desktop portal on the session bus; without a bus they would block.
            let bus = std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_some()
                || std::env::var_os("XDG_RUNTIME_DIR").is_some_and(|d| Path::new(&d).join("bus").exists());
            let result = match if bus { dialog() } else { None } {
                Some(path) => DialogResult::Picked(kind, path),
                // Nobody cancels a dialog within 250 ms: the dialog could not be shown.
                None if t0.elapsed() < Duration::from_millis(250) => DialogResult::Unavailable(kind),
                None => DialogResult::Cancelled,
            };
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    /// The current frame is being captured for the PNG export: transient overlays stay hidden.
    pub fn capturing(&self) -> bool {
        self.pending_png.is_some()
    }

    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status = Some((msg.into(), Instant::now()));
    }

    pub fn centerline(&mut self) -> &[V3] {
        let drone = self.state.drone;
        let stale = !matches!(&self.centerline, Some((d, g, _)) if *d == drone && *g == self.model_gen);
        if stale {
            let pts = match &self.model {
                Some(m) => m.centerline(&drone).into_iter().map(V3::from).collect(),
                None => crate::geometry::centerline_eq4(drone.u_inf, crate::model::induced_velocity(&drone), drone.d_m, 2000),
            };
            self.centerline = Some((drone, self.model_gen, pts));
        }
        &self.centerline.as_ref().unwrap().2
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        while let Ok(event) = self.rx.try_recv() {
            match event {
                Event::Batch(batch) => self.store_batch(batch),
                Event::Loaded { path, result, load_ms } => {
                    if self.loading.as_ref() == Some(&path) {
                        self.loading = None;
                    }
                    match result {
                        Ok(model) => {
                            self.model_desc = model.describe();
                            self.model = Some(model);
                            self.model_gen += 1;
                            self.stats.load_ms = load_ms;
                            self.last_submitted.clear();
                            self.set_status(format!("Loaded {} in {:.0} ms", file_name(&path), load_ms));
                            self.state.model_path = Some(path);
                        }
                        Err(e) => self.load_error = Some(e),
                    }
                }
            }
        }
        while let Ok(result) = self.dialog_rx.try_recv() {
            self.dialog_open = false;
            let unix = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let (kind, path) = match result {
                DialogResult::Cancelled => continue,
                DialogResult::Picked(kind, path) => (kind, path),
                DialogResult::Unavailable(DialogKind::OpenModel) => {
                    self.set_status("No file dialog available: drop a .npz file onto the window or pass its path as argument");
                    continue;
                }
                // Without a dialog, exports go to the working directory.
                DialogResult::Unavailable(DialogKind::SavePng) => (DialogKind::SavePng, format!("airflow_{}.png", unix()).into()),
                DialogResult::Unavailable(DialogKind::SaveCsv) => {
                    (DialogKind::SaveCsv, format!("airflow_sheets_{}.csv", unix()).into())
                }
            };
            match kind {
                DialogKind::OpenModel => self.load_model(path),
                DialogKind::SavePng => {
                    // Taken at the end of this frame and delivered as an event in the next one.
                    self.pending_png = Some(path);
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                    ctx.request_repaint();
                }
                DialogKind::SaveCsv => self.export_csv(path),
            }
        }
    }

    fn store_batch(&mut self, batch: FieldBatch) {
        self.stats.record(batch.points, batch.compute_ms, batch.exact);
        self.last_batch_id = batch.id;
        for f in batch.fields {
            let slot = &mut self.slots[f.slot];
            slot.field_gen += 1;
            slot.field = Some(f);
        }
    }

    fn handle_input(&mut self, ctx: &egui::Context) {
        use egui::{Key, Modifiers};
        let typing = ctx.egui_wants_keyboard_input();
        let (open, save, mut keys, dropped, screenshot) = ctx.input_mut(|i| {
            let open = i.consume_key(Modifiers::COMMAND, Key::O);
            let save = i.consume_key(Modifiers::COMMAND, Key::S);
            let mut keys = Vec::new();
            if !typing {
                for (k, slot) in [(Key::Num1, 0), (Key::Num2, 1), (Key::Num3, 2)] {
                    if i.consume_key(Modifiers::NONE, k) {
                        keys.push(Some(slot));
                    }
                }
                if i.consume_key(Modifiers::NONE, Key::Tab) {
                    keys.push(None);
                }
            }
            let dropped: Vec<PathBuf> = i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect();
            let screenshot = i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            });
            (open, save, keys, dropped, screenshot)
        });
        if !typing {
            if ctx.input(|i| i.key_pressed(Key::Escape)) {
                self.probe_pinned = None;
            }
            if ctx.input(|i| i.key_pressed(Key::F3)) {
                self.show_perf = !self.show_perf;
            }
        }
        for k in keys.drain(..) {
            let count = self.state.sheet_count;
            match k {
                Some(slot) if slot < count => self.state.active_sheet = slot,
                Some(_) => {}
                None => self.state.active_sheet = (self.state.active_sheet + 1) % count,
            }
        }
        if open {
            self.open_model_dialog();
        }
        if save {
            self.export_png_dialog();
        }
        if let Some(path) = dropped.into_iter().next() {
            self.load_model(path);
        }
        if let Some(image) = screenshot {
            if let Some(path) = self.pending_png.take() {
                self.save_png(ctx, &image, path);
            }
        }
    }

    fn save_png(&mut self, ctx: &egui::Context, image: &egui::ColorImage, path: PathBuf) {
        let ppp = ctx.pixels_per_point();
        let [w, h] = image.size;
        let r = self.viz_rect;
        let x0 = ((r.min.x * ppp).round().max(0.0) as usize).min(w);
        let y0 = ((r.min.y * ppp).round().max(0.0) as usize).min(h);
        let x1 = ((r.max.x * ppp).round().max(0.0) as usize).min(w);
        let y1 = ((r.max.y * ppp).round().max(0.0) as usize).min(h);
        if x1 <= x0 || y1 <= y0 {
            self.set_status("Nothing to export");
            return;
        }
        let mut bytes = Vec::with_capacity((x1 - x0) * (y1 - y0) * 4);
        for y in y0..y1 {
            for c in &image.pixels[y * w + x0..y * w + x1] {
                bytes.extend_from_slice(&c.to_srgba_unmultiplied());
            }
        }
        let (cw, ch) = ((x1 - x0) as u32, (y1 - y0) as u32);
        match image::RgbaImage::from_raw(cw, ch, bytes).map(|img| img.save(&path)) {
            Some(Ok(())) => self.set_status(format!("Saved {} ({cw} × {ch} px)", saved_where(&path))),
            Some(Err(e)) => self.set_status(format!("PNG export failed: {e}")),
            None => self.set_status("PNG export failed"),
        }
    }

    fn export_csv(&mut self, path: PathBuf) {
        use std::fmt::Write as _;
        let mut out = String::from("sheet,a_m,b_m,x_m,y_m,z_m,U_mps,V_mps,W_mps,speed_mps\n");
        let mut rows = 0;
        for slot in 0..self.state.sheet_count {
            let s = &self.slots[slot];
            let Some(f) = &s.field else { continue };
            let h = f.window.size() / f.n as f32;
            for k in 0..f.n {
                let b = f.window.b0 + (k as f32 + 0.5) * h;
                for j in 0..f.n {
                    let a = f.window.a0 + (j as f32 + 0.5) * h;
                    let p = f.frame.to_world(a, b);
                    let v = s.disp.get(k * f.n + j).copied().unwrap_or([f32::NAN; 3]);
                    let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    // + 0.0 turns −0.0 into 0.0.
                    let (p, v) = (p.map(|c| c + 0.0), v.map(|c| c + 0.0));
                    let _ = writeln!(
                        out,
                        "{},{a:.5},{b:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.4},{speed:.4}",
                        crate::state::SHEET_LETTERS[slot],
                        p.x,
                        p.y,
                        p.z,
                        v[0],
                        v[1],
                        v[2]
                    );
                    rows += 1;
                }
            }
        }
        match std::fs::write(&path, out) {
            Ok(()) => self.set_status(format!("Saved {} ({rows} rows)", saved_where(&path))),
            Err(e) => self.set_status(format!("CSV export failed: {e}")),
        }
    }

    /// While dragging, fields are warm-started (fast) and may be at preview resolution; at rest they are exact.
    fn desired_job(&self, slot: usize, dragging: bool, preview: bool) -> SheetJob {
        let p = self.state.sheets[slot];
        let drone = self.state.drone;
        let frame = p.frame();
        let window = fov_window(&frame, p.size_m);
        let full = full_resolution(p.size_m, drone.d_m, self.slots[slot].tile_px);
        let n = if preview { (full / 2).max(32) } else { full };
        let key = SheetKey::new(p.azimuth_deg, p.elevation_deg, p.offset_m, p.size_m, &drone, n, self.model_gen, !dragging);
        SheetJob { slot, key, frame, window, n }
    }

    fn schedule_compute(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        if self.model.is_none() || self.loading.is_some() {
            return;
        }
        let dragging = ctx.dragged_id().is_some();
        // Skip the preview when the full-resolution job is cheap anyway.
        let full_points: usize = (0..self.state.sheet_count).map(|s| self.desired_job(s, dragging, false).n.pow(2)).sum();
        let preview = dragging && self.stats.estimate_warm_ms(full_points).is_none_or(|ms| ms > 12.0);
        let sheets: Vec<SheetJob> = (0..self.state.sheet_count)
            .map(|slot| self.desired_job(slot, dragging, preview))
            .filter(|job| !self.slots[job.slot].field.as_ref().is_some_and(|f| f.key.satisfies(&job.key)))
            .collect();
        for slot in 0..MAX_SHEETS {
            let needed = sheets.iter().any(|s| s.slot == slot);
            let s = &mut self.slots[slot];
            s.pending_since = if needed { Some(s.pending_since.unwrap_or(now)) } else { None };
        }
        if !sheets.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(130));
        }
        let keys: Vec<(usize, SheetKey)> = sheets.iter().map(|s| (s.slot, s.key)).collect();
        if keys != self.last_submitted {
            self.last_submitted = keys;
            if !sheets.is_empty() {
                self.next_id += 1;
                self.inbox.put(Msg::Job(Job { id: self.next_id, drone: self.state.drone, sheets }));
            }
        }
    }

    /// Bring display fields, color ranges and textures up to date for the visible sheets.
    fn prepare_fields(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let disp = self.state.display;
        let count = self.state.sheet_count;

        for slot in 0..count {
            let s = &mut self.slots[slot];
            let Some(f) = &s.field else { continue };
            let sig = (s.field_gen, disp.outside, disp.clip_to_cfd_box);
            if s.disp_sig == Some(sig) {
                continue;
            }
            s.disp_sig = Some(sig);
            s.disp.clear();
            s.disp.extend_from_slice(&f.vel);
            let fill = match disp.outside {
                OutsideMode::Hatch => [f32::NAN; 3],
                OutsideMode::Freestream => [-f.drone.u_inf, 0.0, 0.0],
            };
            let h = f.window.size() / f.n as f32;
            for k in 0..f.n {
                let b = f.window.b0 + (k as f32 + 0.5) * h;
                for j in 0..f.n {
                    let v = &mut s.disp[k * f.n + j];
                    let outside_box = disp.clip_to_cfd_box && {
                        let p = f.frame.to_world(f.window.a0 + (j as f32 + 0.5) * h, b);
                        !inside_cfd_box(&[p.x, p.y, p.z], f.drone.d_m)
                    };
                    if outside_box || !v[0].is_finite() {
                        *v = fill;
                    }
                }
            }
        }

        // Automatic ranges, recomputed only when a field or a relevant setting changes.
        let mut sig: Vec<u64> = (0..count).map(|s| self.slots[s].field_gen).collect();
        sig.extend([
            count as u64,
            disp.quantity as u64,
            disp.outside as u64,
            disp.clip_to_cfd_box as u64,
            disp.range_mode as u64,
        ]);
        if self.range_sig.as_ref() != Some(&sig) {
            self.range_sig = Some(sig);
            let diverging = disp.quantity.is_diverging();
            let mut all = Vec::new();
            let mut in_plane = Vec::new();
            for slot in 0..count {
                let s = &self.slots[slot];
                let Some(f) = &s.field else { continue };
                let mut values: Vec<f32> = s
                    .disp
                    .iter()
                    .map(|v| colormap::scalar(disp.quantity, &f.frame, f.drone.u_inf, v))
                    .filter(|x| x.is_finite())
                    .collect();
                in_plane.extend(
                    s.disp
                        .iter()
                        .map(|v| colormap::scalar(ColorQuantity::InPlaneSpeed, &f.frame, 0.0, v))
                        .filter(|x| x.is_finite()),
                );
                all.extend_from_slice(&values);
                if !values.is_empty() {
                    self.target_per_sheet[slot] = colormap::auto_range(&mut values, diverging);
                }
            }
            if !all.is_empty() {
                self.target_shared = colormap::auto_range(&mut all, diverging);
            }
            if let Some(q) = colormap::quantile(&mut in_plane, 0.99) {
                self.arrow_ref = colormap::round_up_125(q).max(0.1);
            }
        }

        let dragging = ctx.dragged_id().is_some();
        let fixed = (disp.fixed_min, disp.fixed_max);
        match disp.range_mode {
            RangeMode::Fixed => {
                self.shared_range.set(fixed);
                for s in &mut self.slots {
                    s.range.set(fixed);
                }
            }
            RangeMode::AutoShared => self.shared_range.update(self.target_shared, dragging, now),
            RangeMode::AutoPerSheet => {
                for slot in 0..count {
                    self.slots[slot].range.update(self.target_per_sheet[slot], dragging, now);
                }
            }
        }

        let lut = colormap::lut(disp.map, disp.quantity.is_diverging());
        let mut animating = self.shared_range.is_animating(now);
        for slot in 0..count {
            let range = if disp.range_mode == RangeMode::AutoPerSheet {
                animating |= self.slots[slot].range.is_animating(now);
                self.slots[slot].range.current(now)
            } else {
                self.shared_range.current(now)
            };
            let s = &mut self.slots[slot];
            let Some(f) = &s.field else { continue };
            let sig = (s.field_gen, disp.quantity, disp.map, range.0.to_bits(), range.1.to_bits());
            if s.tex_sig == Some(sig) && s.texture.is_some() {
                continue;
            }
            s.tex_sig = Some(sig);
            let (frame, u_inf) = (f.frame, f.drone.u_inf);
            let image = colormap::colorize(&s.disp, f.n, |v| colormap::scalar(disp.quantity, &frame, u_inf, v), &lut, range);
            match &mut s.texture {
                Some(t) => t.set(image, TextureOptions::LINEAR),
                None => {
                    s.texture = Some(ctx.load_texture(format!("sheet-{slot}"), image, TextureOptions::LINEAR))
                }
            }
        }
        if animating {
            ctx.request_repaint();
        }
    }

    pub fn range_of(&self, slot: usize, now: Instant) -> (f32, f32) {
        if self.state.display.range_mode == RangeMode::AutoPerSheet {
            self.slots[slot].range.current(now)
        } else {
            self.shared_range.current(now)
        }
    }
}

impl eframe::App for ViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = Instant::now();
        self.poll_events(&ctx);
        self.handle_input(&ctx);
        self.locator_hover = None;

        egui::Panel::right("controls")
            .resizable(true)
            .default_size(340.0)
            .min_size(300.0)
            .max_size(560.0)
            .frame(egui::Frame::NONE.fill(theme::BENCH))
            .show(ui, |ui| {
                egui::Panel::bottom("drone_and_flight")
                    .frame(egui::Frame::NONE.fill(theme::BENCH).inner_margin(egui::Margin::symmetric(14, 12)))
                    .show(ui, |ui| ui::drone_panel::show(ui, self));
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.fill(theme::BENCH).inner_margin(egui::Margin { left: 14, right: 6, top: 12, bottom: 4 }))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                            ui.set_max_width(ui.available_width() - 8.0);
                            ui::fov_panel::show(ui, self);
                        });
                    });
            });

        // Added after the side panel, so it spans only the visualization column.
        egui::Panel::top("display_bar")
            .frame(egui::Frame::NONE.fill(theme::BENCH).inner_margin(egui::Margin::symmetric(12, 7)))
            .show(ui, |ui| ui::display_bar::show(ui, self));

        self.prepare_fields(&ctx);

        let palette = theme::Palette::get(self.state.display.figure_mode);
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(palette.background))
            .show(ui, |ui| view::tiles::show(ui, self, &palette));

        self.schedule_compute(&ctx);
        if let Some((_, t)) = &self.status {
            let left = Duration::from_secs(5).saturating_sub(now.duration_since(*t));
            if left.is_zero() {
                self.status = None;
            } else {
                ctx.request_repaint_after(left);
            }
        }
        self.stats.frame(now);
        if self.show_perf {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        self.last_frame = now;
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.state);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.inbox.put(Msg::Quit);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        theme::TUNNEL.to_normalized_gamma_f32()
    }
}

/// File name, plus the directory when the path is relative (exports without a file dialog).
fn saved_where(p: &Path) -> String {
    match std::env::current_dir() {
        Ok(cwd) if p.is_relative() => format!("{} in {}", file_name(p), cwd.display()),
        _ => file_name(p),
    }
}

pub fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// The paper's model when the app runs from the repository, so the first start shows a field right away.
fn default_model_path() -> Option<PathBuf> {
    let rel = Path::new("data/models/velocity_params.npz");
    let mut candidates = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(rel)];
    if let Ok(cwd) = std::env::current_dir() {
        candidates.extend(cwd.ancestors().map(|a| a.join(rel)));
    }
    if let Ok(exe) = std::env::current_exe() {
        candidates.extend(exe.ancestors().skip(1).map(|a| a.join(rel)));
    }
    candidates.into_iter().find(|p| p.exists()).map(|p| p.canonicalize().unwrap_or(p))
}
