//! The model adapter: a small trait the viewer talks to, and its implementation on top of `core`.
use std::io::Read;
use std::path::Path;

use quadflow_core::{
    centerline::{self, TableIndices},
    grid::GridConfigs, scale, velocity, CenterlineConfigs, CenterlineParams, ScaleParams, VelScale,
    VelocityConfigs, VelocityParams,
};
use rayon::prelude::*;

use crate::state::DroneParams;

/// Air density [kg/m³] and gravity [m/s²] used for training (quadflow_configs/constants.yaml).
pub const AIR_DENSITY: f32 = 1.2041;
pub const GRAVITY: f32 = 9.81;

/// Centerline configuration used for training (quadflow_configs/ral_2026/common.yaml); not stored in the model file.
pub const CENTERLINE_CONFIGS: CenterlineConfigs = CenterlineConfigs {
    num_samples: 512,
    min_zc: -15.0,
    local_search_region: 36,
    local_search_step_size: 4,
    local_search_step_devider: 4,
};

/// Points per model call; each call builds its own centerline table (512 samples, negligible).
const CHUNK: usize = 2048;

/// Warm start of the centerline search: the centerline-table index of every point from an earlier evaluation.
pub struct SearchHint<'a> {
    pub idxs: &'a mut [usize],
    /// Start the search from `idxs` (fast); otherwise search exhaustively (exact) and only record the indices.
    pub warm: bool,
}

pub trait FlowModel: Send + Sync + 'static {
    /// Total mean velocity [m/s] in the paper's Cartesian frame at `pts` [m].
    /// Writes NaN for points outside the model's valid domain. `hint` warm-starts the centerline search and is
    /// updated with the indices found.
    fn eval_batch(&self, pts: &[[f32; 3]], drone: &DroneParams, out: &mut [[f32; 3]], hint: Option<SearchHint<'_>>);

    /// Wake centerline [m] as used by the coordinate transformation, from z = 3.5 D down.
    fn centerline(&self, drone: &DroneParams) -> Vec<[f32; 3]>;

    /// One-line description for the UI.
    fn describe(&self) -> String;
}

/// Scale parameters of the trained models: lengths in units of D, all velocities in units of Uᵢ.
pub fn scale_params(drone: &DroneParams) -> ScaleParams {
    ScaleParams {
        air_density: AIR_DENSITY,
        gravity_acc: GRAVITY,
        mass: drone.mass_kg,
        length_scale: drone.d_m,
        num_propellers: 1,
        u_scale: VelScale::U0,
        v_scale: VelScale::U0,
        w_scale: VelScale::U0,
    }
}

/// Uᵢ from the crate's own function, so the readout matches the model exactly.
pub fn induced_velocity(drone: &DroneParams) -> f32 {
    scale::calc_induced_velocity(scale_params(drone))
}

/// QuadFlow velocity model loaded from a `.npz` file written by `QuadFlow.save_velocity_params()`.
pub struct CrateModel {
    name: String,
    abc: [f32; 3],
    velocity_params: VelocityParams,
    velocity_cfgs: VelocityConfigs,
    grid_cfgs: GridConfigs,
}

impl CrateModel {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut npz = Npz::open(path)?;
        let mut read = |name: &str| npz.array(name);
        let srts = read("srts")?;
        let opqs = read("opqs_params")?;
        let abc = read("centerline_abc").map_err(|e| {
            format!("{e}. Models saved before the centerline parameters were stored cannot be shown.")
        })?;

        if srts.shape.len() != 2 || srts.shape[1] != 3 {
            return Err(format!("'srts' must have shape (N, 3), got {:?}", srts.shape));
        }
        if opqs.shape.len() != 2 || opqs.shape[0] != srts.shape[0] || opqs.shape[1] % 3 != 0 || opqs.shape[1] == 0 {
            return Err(format!("'opqs_params' must have shape ({}, 3 (k + 1)), got {:?}", srts.shape[0], opqs.shape));
        }
        if abc.data.len() != 3 {
            return Err(format!("'centerline_abc' must have three values, got {}", abc.data.len()));
        }

        let srts: Vec<[f32; 3]> = srts.data.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let grid_cfgs = grid_from_srts(&srts)?;
        let cols = opqs.shape[1];
        let opqs_params: Vec<Vec<f32>> = opqs.data.chunks_exact(cols).map(<[f32]>::to_vec).collect();

        let name = path.file_stem().map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned());
        let name = name.strip_prefix("velocity_params_").map(str::to_owned).unwrap_or(name);
        Ok(Self {
            name,
            abc: [abc.data[0], abc.data[1], abc.data[2]],
            velocity_params: VelocityParams { srts, opqs_params },
            velocity_cfgs: VelocityConfigs { num_threads: 1, poly_order: cols / 3 - 1 },
            grid_cfgs,
        })
    }

    fn centerline_params(&self, drone: &DroneParams) -> CenterlineParams {
        let [a, b, c] = self.abc;
        CenterlineParams {
            a,
            b,
            a_inv: 1.0 / a,
            b_inv: 1.0 / b,
            c,
            length_scale: drone.d_m,
            crossflow: drone.u_inf,
            induced_vel: induced_velocity(drone),
        }
    }
}

impl FlowModel for CrateModel {
    fn eval_batch(&self, pts: &[[f32; 3]], drone: &DroneParams, out: &mut [[f32; 3]], hint: Option<SearchHint<'_>>) {
        assert_eq!(pts.len(), out.len());
        let sp = scale_params(drone);
        let cp = self.centerline_params(drone);
        let eval = |pts: &[[f32; 3]], out: &mut [[f32; 3]], ti: Option<&mut TableIndices>| {
            let mut xyzs = pts.to_vec();
            scale::scale_xyzs(&mut xyzs, sp);
            let uvws = velocity::velocity_model(
                &xyzs,
                &self.velocity_params,
                self.velocity_cfgs,
                self.grid_cfgs,
                cp,
                CENTERLINE_CONFIGS,
                ti,
            );
            for (o, uvw) in out.iter_mut().zip(uvws.chunks_exact(3)) {
                *o = [uvw[0], uvw[1], uvw[2]];
            }
            scale::unscale_uvws(out, drone.u_inf, sp);
        };
        let chunks = pts.par_chunks(CHUNK).zip(out.par_chunks_mut(CHUNK));
        match hint {
            None => chunks.for_each(|(pts, out)| eval(pts, out, None)),
            Some(SearchHint { idxs, warm }) => {
                assert_eq!(idxs.len(), pts.len());
                chunks.zip(idxs.par_chunks_mut(CHUNK)).for_each(|((pts, out), idxs)| {
                    let mut ti = TableIndices { idxs: idxs.to_vec(), use_idxs_as_init: warm };
                    eval(pts, out, Some(&mut ti));
                    idxs.copy_from_slice(&ti.idxs);
                });
            }
        }
    }

    fn centerline(&self, drone: &DroneParams) -> Vec<[f32; 3]> {
        let d = drone.d_m;
        let cp = self.centerline_params(drone);
        let s = centerline::scale(cp);
        // Vertical above the rotors (z̃ ∈ [0, 3.5]), then the power law down to z̃ = −16.5.
        let mut pts = vec![[0.0, 0.0, 3.5 * d], [0.0, 0.0, 0.0]];
        const SAMPLES: usize = 2000;
        for i in 1..=SAMPLES {
            let zt = -16.5 * i as f32 / SAMPLES as f32;
            let xt = centerline::neg_xc(zt, s, cp);
            if !xt.is_finite() || xt < -16.5 {
                break;
            }
            pts.push([xt * d, 0.0, zt * d]);
        }
        pts
    }

    fn describe(&self) -> String {
        let g = &self.grid_cfgs;
        format!(
            "{} · a {:.3}, b {:.3}, c {:.3} · {}×{}×{} cells · order {}",
            self.name, self.abc[0], self.abc[1], self.abc[2], g.s_num, g.r_num, g.t_num, self.velocity_cfgs.poly_order
        )
    }
}

/// Grid configuration recovered from the cell centers: distinct values, minimum and maximum per axis.
fn grid_from_srts(srts: &[[f32; 3]]) -> Result<GridConfigs, String> {
    let axis = |i: usize| -> Result<(usize, f32, f32), String> {
        let mut v: Vec<f32> = srts.iter().map(|p| p[i]).collect();
        if v.iter().any(|x| !x.is_finite()) {
            return Err("'srts' contains non-finite cell centers".into());
        }
        v.sort_unstable_by(f32::total_cmp);
        let step_tol = 1e-4 * (v[v.len() - 1] - v[0]).abs().max(1.0);
        v.dedup_by(|a, b| (*a - *b).abs() < step_tol);
        if v.len() < 2 {
            return Err("the model grid needs at least two cells per axis".into());
        }
        Ok((v.len(), v[0], v[v.len() - 1]))
    };
    let (s_num, s_min, s_max) = axis(0)?;
    let (r_num, r_min, r_max) = axis(1)?;
    let (t_num, t_min, t_max) = axis(2)?;
    if s_num * r_num * t_num != srts.len() {
        return Err(format!("'srts' is not a full {s_num}×{r_num}×{t_num} grid ({} cells)", srts.len()));
    }
    Ok(GridConfigs { s_num, s_min, s_max, r_num, r_min, r_max, t_num, t_min, t_max })
}

/// A `.npz` archive as written by `numpy.savez`.
struct Npz(zip::ZipArchive<std::io::BufReader<std::fs::File>>);

impl Npz {
    fn open(path: &Path) -> Result<Self, String> {
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        let file = std::fs::File::open(path).map_err(|e| format!("Cannot open {name}: {e}"))?;
        zip::ZipArchive::new(std::io::BufReader::new(file))
            .map(Self)
            .map_err(|e| format!("{name} is not a .npz archive ({e})"))
    }

    fn array(&mut self, name: &str) -> Result<NpyArray, String> {
        let mut entry = self.0.by_name(&format!("{name}.npy")).map_err(|_| format!("The model file has no '{name}' array"))?;
        let mut bytes = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut bytes).map_err(|e| format!("Cannot read '{name}': {e}"))?;
        parse_npy(&bytes).map_err(|e| format!("'{name}': {e}"))
    }
}

struct NpyArray {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// Minimal reader for little-endian float32/float64 `.npy` arrays in C order.
fn parse_npy(bytes: &[u8]) -> Result<NpyArray, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not a .npy array".into());
    }
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("truncated header".into());
            }
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
        }
        v => return Err(format!("unsupported .npy version {v}")),
    };
    let header = std::str::from_utf8(bytes.get(start..start + header_len).ok_or("truncated header")?)
        .map_err(|_| "header is not UTF-8")?;
    let field = |key: &str| -> Result<&str, String> {
        let i = header.find(&format!("'{key}'")).ok_or_else(|| format!("header has no '{key}'"))?;
        Ok(header[i + key.len() + 2..].trim_start().trim_start_matches(':').trim_start())
    };
    let descr = field("descr")?;
    let width = if descr.starts_with("'<f4'") {
        4
    } else if descr.starts_with("'<f8'") {
        8
    } else {
        return Err(format!("unsupported dtype {}", descr.split(',').next().unwrap_or(descr)));
    };
    if field("fortran_order")?.starts_with("True") {
        return Err("Fortran-ordered arrays are not supported".into());
    }
    let shape_str = field("shape")?;
    let shape_str = &shape_str[1..shape_str.find(')').ok_or("malformed shape")?];
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| format!("malformed shape '{shape_str}'")))
        .collect::<Result<_, _>>()?;
    let count: usize = shape.iter().product();
    let payload = &bytes[start + header_len..];
    if payload.len() < count * width {
        return Err("truncated data".into());
    }
    let data = if width == 4 {
        payload.chunks_exact(4).take(count).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    } else {
        payload.chunks_exact(8).take(count).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()
    };
    Ok(NpyArray { shape, data })
}

/// Cheap analytic stand-in: a round jet of speed Uᵢ that bends with the Eq. (4) centerline, plus the freestream.
#[cfg(test)]
pub struct AnalyticModel;

#[cfg(test)]
impl FlowModel for AnalyticModel {
    fn eval_batch(&self, pts: &[[f32; 3]], drone: &DroneParams, out: &mut [[f32; 3]], _: Option<SearchHint<'_>>) {
        let ui = induced_velocity(drone);
        for (p, o) in pts.iter().zip(out.iter_mut()) {
            let r2 = (p[0] * p[0] + p[1] * p[1]) / (drone.d_m * drone.d_m);
            *o = if p[2] > 3.5 * drone.d_m { [f32::NAN; 3] } else { [-drone.u_inf, 0.0, -ui * (-r2).exp()] };
        }
    }

    fn centerline(&self, drone: &DroneParams) -> Vec<[f32; 3]> {
        crate::geometry::centerline_eq4(drone.u_inf, induced_velocity(drone), drone.d_m, 200)
            .into_iter()
            .map(|p| [p.x, p.y, p.z])
            .collect()
    }

    fn describe(&self) -> String {
        "analytic test model".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::centerline_eq4;

    /// The trained model of the paper, if present in the repository.
    pub fn paper_model() -> Option<CrateModel> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/models/velocity_params.npz");
        path.exists().then(|| CrateModel::load(&path).expect("load model"))
    }

    #[test]
    fn npy_header_parsing() {
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }";
        let padded = format!("{header:<54}\n");
        bytes.extend_from_slice(&(padded.len() as u16).to_le_bytes());
        bytes.extend_from_slice(padded.as_bytes());
        for v in [0.485f64, 0.625, 1.28] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let arr = parse_npy(&bytes).unwrap();
        assert_eq!(arr.shape, vec![3]);
        assert_eq!(arr.data, vec![0.485, 0.625, 1.28]);
    }

    #[test]
    fn induced_velocity_of_the_presets_is_in_the_paper_range() {
        for (m, d) in [(0.0345, 0.092), (0.0404, 0.1005), (0.293, 0.22), (1.682, 0.421)] {
            let ui = induced_velocity(&DroneParams { mass_kg: m, d_m: d, u_inf: 1.0 });
            assert!((4.4..7.2).contains(&ui), "Uᵢ = {ui}");
        }
    }

    #[test]
    fn crate_centerline_matches_eq4() {
        let Some(model) = paper_model() else { return };
        for (m, d) in [(0.0345, 0.092), (1.682, 0.421)] {
            for u_inf in [0.0, 0.5, 1.5, 3.0] {
                let drone = DroneParams { mass_kg: m, d_m: d, u_inf };
                let ui = induced_velocity(&drone);
                let crate_line = model.centerline(&drone);
                let eq4 = centerline_eq4(u_inf, ui, d, 2000);
                assert!(crate_line.len().abs_diff(eq4.len()) <= 1);
                for (p, q) in crate_line.iter().zip(&eq4) {
                    assert!((p[0] - q.x).abs() < 1e-3 * d && (p[2] - q.z).abs() < 1e-4 * d, "{p:?} vs {q:?}");
                }
                if u_inf == 0.0 {
                    assert!(crate_line.iter().all(|p| p[0].abs() < 1e-6));
                }
            }
        }
    }

    #[test]
    fn far_points_are_nan_and_the_jet_points_down() {
        let Some(model) = paper_model() else { return };
        let drone = DroneParams::default();
        let d = drone.d_m;
        let pts = [[0.0, 0.0, -d], [100.0, 0.0, 0.0], [0.0, 50.0 * d, -2.0 * d], [-100.0 * d, 0.0, -100.0 * d]];
        let mut out = [[0.0; 3]; 4];
        model.eval_batch(&pts, &drone, &mut out, None);
        assert!(out[0].iter().all(|v| v.is_finite()));
        assert!(out[0][2] < -1.0, "jet below the drone should point down: {:?}", out[0]);
        for o in &out[1..] {
            assert!(o.iter().all(|v| v.is_nan()), "{o:?}");
        }
    }

    /// Timing of a default three-sheet update (cargo test --release -- --ignored --nocapture bench).
    #[test]
    #[ignore]
    fn bench_default_view() {
        use crate::geometry::{append_samples, fov_window};
        let Some(model) = paper_model() else { return };
        let drone = DroneParams::default();
        let mut pts = Vec::new();
        for slot in 0..3 {
            let p = crate::state::default_sheet(slot, drone.d_m);
            let f = p.frame();
            append_samples(&f, &fov_window(&f, p.size_m), 180, &mut pts);
        }
        let mut out = vec![[0.0; 3]; pts.len()];
        for threads in [1, 11] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| model.eval_batch(&pts, &drone, &mut out, None));
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                pool.install(|| model.eval_batch(&pts, &drone, &mut out, None));
            }
            let ms = t0.elapsed().as_secs_f32() * 1e3 / 5.0;
            eprintln!("{threads:>2} threads: {} points in {ms:.1} ms ({:.0} ns/point)", pts.len(), ms * 1e6 / pts.len() as f32);
        }
    }

    /// A warm start from a nearby evaluation is fast and agrees with the exhaustive search almost everywhere.
    #[test]
    fn warm_start_agrees_with_exhaustive_search() {
        use crate::geometry::{append_samples, fov_window};
        let Some(model) = paper_model() else { return };
        let d0 = DroneParams::default();
        let mut pts = Vec::new();
        for slot in 0..3 {
            let p = crate::state::default_sheet(slot, d0.d_m);
            let f = p.frame();
            append_samples(&f, &fov_window(&f, p.size_m), 120, &mut pts);
        }
        let mut idxs = vec![0; pts.len()];
        let mut out = vec![[0.0; 3]; pts.len()];
        model.eval_batch(&pts, &d0, &mut out, Some(SearchHint { idxs: &mut idxs, warm: false }));
        let mut exact = vec![[0.0; 3]; pts.len()];
        model.eval_batch(&pts, &d0, &mut exact, None);
        let same = |a: &[f32; 3], b: &[f32; 3]| a == b || (a[0].is_nan() && b[0].is_nan());
        assert!(out.iter().zip(&exact).all(|(a, b)| same(a, b)), "recording the indices must not change the result");
        for du in [0.05, 0.5] {
            let d1 = DroneParams { u_inf: d0.u_inf + du, ..d0 };
            let mut warm_idxs = idxs.clone();
            model.eval_batch(&pts, &d1, &mut out, Some(SearchHint { idxs: &mut warm_idxs, warm: true }));
            model.eval_batch(&pts, &d1, &mut exact, None);
            let differ = out.iter().zip(&exact).filter(|(a, b)| !same(a, b)).count();
            assert!(differ * 1000 < pts.len(), "{differ} of {} points differ", pts.len());
        }
    }

    /// Compares with the Python bindings; see scripts/python_reference.py. Skipped without AIRFLOW_PY_REFERENCE.
    #[test]
    fn python_reference() {
        let (Some(model), Ok(path)) = (paper_model(), std::env::var("AIRFLOW_PY_REFERENCE")) else { return };
        let mut npz = Npz::open(Path::new(&path)).unwrap();
        let cases = npz.array("cases").unwrap();
        let points = npz.array("points").unwrap();
        let uvws = npz.array("uvws").unwrap();
        let n = points.shape[1];
        let (mut compared, mut max_err, mut nan_mismatch) = (0, 0.0f32, 0);
        for (i, case) in cases.data.chunks_exact(3).enumerate() {
            let drone = DroneParams { mass_kg: case[0], d_m: case[1], u_inf: case[2] };
            let pts: Vec<[f32; 3]> = points.data[i * n * 3..(i + 1) * n * 3].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let mut out = vec![[0.0; 3]; n];
            model.eval_batch(&pts, &drone, &mut out, None);
            for (o, r) in out.iter().zip(uvws.data[i * n * 3..(i + 1) * n * 3].chunks_exact(3)) {
                for k in 0..3 {
                    if o[k].is_nan() != r[k].is_nan() {
                        nan_mismatch += 1;
                    } else if o[k].is_finite() {
                        max_err = max_err.max((o[k] - r[k]).abs());
                        compared += 1;
                    }
                }
            }
        }
        eprintln!("compared {compared} values, max |difference| {max_err:e} m/s, NaN mismatches {nan_mismatch}");
        assert!(compared > 0);
        assert_eq!(nan_mismatch, 0);
        assert!(max_err < 1e-4, "max difference {max_err}");
    }

    #[test]
    fn chunked_batch_equals_one_call() {
        let Some(model) = paper_model() else { return };
        let drone = DroneParams::default();
        let mut pts = Vec::new();
        let mut seed = 1u32;
        for _ in 0..5000 {
            let mut r = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32 / u32::MAX as f32 - 0.5) * 1.6
            };
            pts.push([r(), r() * 0.5, r()]);
        }
        let mut batched = vec![[0.0; 3]; pts.len()];
        model.eval_batch(&pts, &drone, &mut batched, None);
        let mut single = vec![[0.0; 3]; pts.len()];
        for (p, o) in pts.iter().zip(single.iter_mut()) {
            model.eval_batch(std::slice::from_ref(p), &drone, std::slice::from_mut(o), None);
        }
        for (a, b) in batched.iter().zip(&single) {
            for k in 0..3 {
                assert!(a[k] == b[k] || (a[k].is_nan() && b[k].is_nan()));
            }
        }
    }
}
