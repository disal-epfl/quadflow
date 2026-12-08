//! The compute thread: a "latest request wins" mailbox, jobs covering all sheets that need a new field, and results.
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::Instant;

use crate::geometry::{append_samples, SheetFrame, Window};
use crate::model::{CrateModel, FlowModel, SearchHint};
use crate::state::{DroneParams, MAX_SHEETS};

#[derive(Default)]
struct Slots {
    job: Option<Job>,
    load: Option<PathBuf>,
    quit: bool,
}

/// Mailbox with one slot per message kind: a new job replaces a pending one, so the worker always gets the newest job.
/// Loading a model and quitting are never dropped.
pub struct Mailbox {
    slots: Mutex<Slots>,
    cv: Condvar,
}

pub enum Msg {
    Job(Job),
    Load(PathBuf),
    Quit,
}

impl Mailbox {
    pub fn new() -> Self {
        Self { slots: Mutex::new(Slots::default()), cv: Condvar::new() }
    }

    pub fn put(&self, msg: Msg) {
        let mut s = self.slots.lock().unwrap();
        match msg {
            Msg::Job(job) => s.job = Some(job),
            Msg::Load(path) => {
                s.load = Some(path);
                s.job = None; // built for the previous model
            }
            Msg::Quit => s.quit = true,
        }
        self.cv.notify_one();
    }

    pub fn take(&self) -> Msg {
        let mut s = self.slots.lock().unwrap();
        loop {
            if s.quit {
                return Msg::Quit;
            }
            if let Some(path) = s.load.take() {
                return Msg::Load(path);
            }
            if let Some(job) = s.job.take() {
                return Msg::Job(job);
            }
            s = self.cv.wait(s).unwrap();
        }
    }
}

/// Everything that determines a sheet's field, quantized so that tiny slider jitter does not trigger a recompute.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SheetKey {
    geom: [i32; 4],
    drone: [i32; 3],
    n: u16,
    model: u32,
    /// Exhaustive centerline search; otherwise warm-started from the previous field (while dragging).
    exact: bool,
}

impl SheetKey {
    /// Geometry to 0.01° and 0.1 mm, mass to 0.1 g, D to 0.1 mm, U∞ to 1 mm/s.
    #[allow(clippy::too_many_arguments)]
    pub fn new(az: f32, el: f32, offset: f32, size: f32, drone: &DroneParams, n: usize, model: u32, exact: bool) -> Self {
        let q = |x: f32, k: f32| (x * k).round() as i32;
        Self {
            geom: [q(az, 100.0), q(el, 100.0), q(offset, 1e4), q(size, 1e4)],
            drone: [q(drone.mass_kg, 1e4), q(drone.d_m, 1e4), q(drone.u_inf, 1e3)],
            n: n as u16,
            model,
            exact,
        }
    }

    /// A field with this key can be shown for `desired`: same inputs, and exact if an exact field is wanted.
    pub fn satisfies(&self, desired: &SheetKey) -> bool {
        Self { exact: desired.exact, ..*self } == *desired && (self.exact || !desired.exact)
    }
}

pub struct SheetJob {
    pub slot: usize,
    pub key: SheetKey,
    pub frame: SheetFrame,
    pub window: Window,
    pub n: usize,
}

pub struct Job {
    pub id: u64,
    pub drone: DroneParams,
    pub sheets: Vec<SheetJob>,
}

pub struct SheetField {
    pub slot: usize,
    pub key: SheetKey,
    pub n: usize,
    pub frame: SheetFrame,
    pub window: Window,
    pub drone: DroneParams,
    /// Velocity [m/s] at the n × n cell centers, rows from bottom to top.
    pub vel: Vec<[f32; 3]>,
}

pub struct FieldBatch {
    pub id: u64,
    /// All fields were computed with the exhaustive centerline search.
    pub exact: bool,
    pub fields: Vec<SheetField>,
    pub points: usize,
    pub compute_ms: f32,
}

pub enum Event {
    Batch(FieldBatch),
    Loaded { path: PathBuf, result: Result<Arc<dyn FlowModel>, String>, load_ms: f32 },
}

pub fn spawn_worker(
    inbox: Arc<Mailbox>,
    tx: mpsc::Sender<Event>,
    ctx: egui::Context,
) -> std::thread::JoinHandle<()> {
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get()).saturating_sub(1).max(1);
    std::thread::Builder::new()
        .name("airflow-compute".into())
        .spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("airflow-rayon-{i}"))
                .build()
                .expect("rayon pool");
            let mut model: Option<Arc<dyn FlowModel>> = None;
            let mut hints = Hints::default();
            let (mut pts, mut vel) = (Vec::new(), Vec::new());
            loop {
                let event = match inbox.take() {
                    Msg::Quit => break,
                    Msg::Load(path) => {
                        let t0 = Instant::now();
                        let result = pool
                            .install(|| CrateModel::load(&path))
                            .map(|m| Arc::new(m) as Arc<dyn FlowModel>);
                        if let Ok(m) = &result {
                            model = Some(m.clone());
                            hints = Hints::default();
                        }
                        Event::Loaded { path, result, load_ms: t0.elapsed().as_secs_f32() * 1e3 }
                    }
                    Msg::Job(job) => {
                        let Some(model) = &model else { continue };
                        Event::Batch(run_job(model.as_ref(), job, &pool, &mut hints, &mut pts, &mut vel))
                    }
                };
                if tx.send(event).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        })
        .expect("spawn compute thread")
}

/// Centerline-table indices of the last field of each sheet, to warm-start the next evaluation of the same grid size.
#[derive(Default)]
struct Hints([Option<(usize, Vec<usize>)>; MAX_SHEETS]);

/// Sample all sheets of a job, evaluate them and split the result per sheet.
fn run_job(
    model: &dyn FlowModel,
    job: Job,
    pool: &rayon::ThreadPool,
    hints: &mut Hints,
    pts: &mut Vec<[f32; 3]>,
    vel: &mut Vec<[f32; 3]>,
) -> FieldBatch {
    let t0 = Instant::now();
    let mut exact_search = true;
    pts.clear();
    for s in &job.sheets {
        append_samples(&s.frame, &s.window, s.n, pts);
    }
    vel.clear();
    vel.resize(pts.len(), [f32::NAN; 3]);
    let mut offset = 0;
    let mut fields = Vec::with_capacity(job.sheets.len());
    for s in job.sheets {
        let m = s.n * s.n;
        let range = offset..offset + m;
        offset += m;
        // Warm-start while dragging if the previous field of this sheet had the same grid size.
        let hint = &mut hints.0[s.slot];
        let warm = !s.key.exact && hint.as_ref().is_some_and(|(n, _)| *n == s.n);
        exact_search &= !warm;
        if !warm {
            *hint = Some((s.n, vec![0; m]));
        }
        let idxs = &mut hint.as_mut().unwrap().1;
        // Inside our own pool, so one core stays free for the UI.
        pool.install(|| {
            model.eval_batch(&pts[range.clone()], &job.drone, &mut vel[range.clone()], Some(SearchHint { idxs, warm }))
        });
        fields.push(SheetField {
            slot: s.slot,
            key: s.key,
            n: s.n,
            frame: s.frame,
            window: s.window,
            drone: job.drone,
            vel: vel[range].to_vec(),
        });
    }
    FieldBatch { id: job.id, exact: exact_search, fields, points: pts.len(), compute_ms: t0.elapsed().as_secs_f32() * 1e3 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_job_wins_and_load_is_kept() {
        let mb = Mailbox::new();
        let job = |id| Job { id, drone: DroneParams::default(), sheets: Vec::new() };
        mb.put(Msg::Job(job(1)));
        mb.put(Msg::Job(job(2)));
        assert!(matches!(mb.take(), Msg::Job(Job { id: 2, .. })));
        mb.put(Msg::Load("a.npz".into()));
        mb.put(Msg::Job(job(3)));
        assert!(matches!(mb.take(), Msg::Load(_)));
        assert!(matches!(mb.take(), Msg::Job(Job { id: 3, .. })));
        mb.put(Msg::Job(job(4)));
        mb.put(Msg::Quit);
        assert!(matches!(mb.take(), Msg::Quit));
    }

    #[test]
    fn exact_fields_satisfy_warm_requests_but_not_the_reverse() {
        let drone = DroneParams::default();
        let key = |exact| SheetKey::new(90.0, 0.0, 0.0, 0.9, &drone, 180, 1, exact);
        assert!(key(true).satisfies(&key(false)));
        assert!(key(true).satisfies(&key(true)));
        assert!(!key(false).satisfies(&key(true)));
        assert!(key(false).satisfies(&key(false)));
        let moved = SheetKey::new(90.0, 0.0, 0.01, 0.9, &drone, 180, 1, false);
        assert!(!key(true).satisfies(&moved));
    }

    #[test]
    fn a_job_is_split_per_sheet_in_order() {
        use crate::geometry::fov_window;
        use crate::model::AnalyticModel;
        use crate::state::default_sheet;
        let drone = DroneParams::default();
        let sheets = (0..3)
            .map(|slot| {
                let p = default_sheet(slot, drone.d_m);
                let frame = p.frame();
                let n = 16 + 8 * slot;
                let key = SheetKey::new(p.azimuth_deg, p.elevation_deg, p.offset_m, p.size_m, &drone, n, 1, true);
                SheetJob { slot, key, frame, window: fov_window(&frame, p.size_m), n }
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let batch = run_job(&AnalyticModel, Job { id: 7, drone, sheets }, &pool, &mut Hints::default(), &mut Vec::new(), &mut Vec::new());
        assert_eq!(batch.id, 7);
        assert_eq!(batch.points, 16 * 16 + 24 * 24 + 32 * 32);
        for (slot, f) in batch.fields.iter().enumerate() {
            assert_eq!(f.slot, slot);
            assert_eq!(f.vel.len(), f.n * f.n);
            // The analytic jet: freestream in x everywhere below 3.5 D.
            assert!(f.vel.iter().filter(|v| v[0].is_finite()).all(|v| v[0] == -drone.u_inf));
        }
        // Side view, n = 16 cells of 0.5625 D: row 10, column 12 lies about 1 D below the rotors, in the jet.
        let side = &batch.fields[0];
        assert!(side.vel[10 * side.n + 12][2] < -1.0);
    }
}
