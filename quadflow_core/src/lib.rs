use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::{Bound, PyRefMut, PyResult, Python};
use bytemuck;

mod real;
use real::Real;
mod centerline;
mod grid;
mod hover;
mod memory;
use memory::InputBytes;
mod optimize;
mod parallel;
mod scale;
mod velocity;

use centerline::{
    centerline_model, neg_xc, scale as centerline_scale,
    CenterlineConfigs, CenterlineParams, TableIndices,
};
use grid::GridConfigs;
use hover::{hover_model, HoverConfigs, HoverParams};
use optimize::{optimize_velocity_params, OptimizeConfigs};
use scale::{calc_induced_velocity, scale_uvws, scale_xyzs, unscale_uvws, unscale_xyzs, ScaleParams, VelScale};
use velocity::{velocity_model_multi_threading, VelocityConfigs, VelocityParams};



fn ensure_contiguous_array1<'py, T: numpy::Element>(
    array: &PyReadonlyArray1<'py, T>,
    arg_name: &str,
) -> PyResult<()> {
    if array.as_array().as_slice_memory_order().is_none() {
        return Err(PyValueError::new_err(format!(
            "{arg_name} must be contiguous in memory"
        )));
    }
    Ok(())
}

fn ensure_contiguous_array2<'py, T: numpy::Element>(
    array: &PyReadonlyArray2<'py, T>,
    arg_name: &str,
) -> PyResult<()> {
    if array.as_array().as_slice_memory_order().is_none() {
        return Err(PyValueError::new_err(format!(
            "{arg_name} must be contiguous in memory"
        )));
    }
    Ok(())
}

fn ensure_array2_n3<'py, T: numpy::Element>(
    array: &PyReadonlyArray2<'py, T>,
    arg_name: &str,
) -> PyResult<()> {

    ensure_contiguous_array2(array, arg_name)?;

    let view = array.as_array();
    let shape = view.shape();
    if shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{arg_name} must have shape (N, 3), got {:?}",
            shape
        )));
    }

    Ok(())
}

// fn readwrite_array1_to_vector<'py, T: numpy::Element + Copy>(
//     array: &'py PyReadWritableArray1<'py, T>,
//     arg_name: &str,
// ) -> PyResult<Vec<T>> {
//     let arr = array.unwrap();
//     ensure_contiguous_array1(arr, arg_name)?;
//     Ok(arr.as_slice().expect("validated contiguous array").to_vec())
// }

fn readonly_array2_n3_vec<'py, T: numpy::Element + Copy>(
    array: &'py PyReadonlyArray2<'py, T>,
    arg_name: &str,
) -> PyResult<Vec<[T; 3]>> {

    ensure_array2_n3(array, arg_name)?;
    let view = array.as_array();
    let slice = view
        .as_slice_memory_order()
        .expect("validated contiguous array");

    Ok(slice
        .chunks_exact(3)
        .map(|chunk| [chunk[0], chunk[1], chunk[2]])
        .collect())
}

fn vec2_to_pyarray2<'py>(py: Python<'py>, rows: &[[Real; 2]]) -> Bound<'py, PyArray2<Real>> {
    let mut array = ndarray::Array2::zeros((rows.len(), 2));
    for (idx, row) in rows.iter().enumerate() {
        array[[idx, 0]] = row[0];
        array[[idx, 1]] = row[1];
    }
    array.into_pyarray(py)
}



fn vec3_to_pyarray2<'py>(py: Python<'py>, rows: &[[Real; 3]]) -> Bound<'py, PyArray2<Real>> {
    let mut array = ndarray::Array2::zeros((rows.len(), 3));
    for (idx, row) in rows.iter().enumerate() {
        array[[idx, 0]] = row[0];
        array[[idx, 1]] = row[1];
        array[[idx, 2]] = row[2];
    }
    array.into_pyarray(py)
}

fn readonly_array2_to_vec_vec<'py>(
    array: &'py PyReadonlyArray2<'py, Real>,
    arg_name: &str,
) -> PyResult<Vec<Vec<Real>>> {
    ensure_contiguous_array2(array, arg_name)?;
    let view = array.as_array();
    let cols = view.shape()[1];
    let slice = view
        .as_slice_memory_order()
        .expect("validated contiguous array");
    Ok(slice.chunks_exact(cols).map(|chunk| chunk.to_vec()).collect())
}

fn vec_vec_to_pyarray2<'py>(py: Python<'py>, rows: &[Vec<Real>]) -> Bound<'py, PyArray2<Real>> {
    if rows.is_empty() {
        return ndarray::Array2::<Real>::zeros((0, 0)).into_pyarray(py);
    }
    let cols = rows[0].len();
    let mut array = ndarray::Array2::zeros((rows.len(), cols));
    for (i, row) in rows.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            array[[i, j]] = val;
        }
    }
    array.into_pyarray(py)
}


/// --------------------------------------------------------
/// grid model
/// --------------------------------------------------------

#[pyclass(name = "GridConfigs")]
#[derive(Clone, Copy)]
pub struct PyGridConfigs {
    #[pyo3(get, set)]
    pub s_num: usize,
    #[pyo3(get, set)]
    pub s_min: Real,
    #[pyo3(get, set)]
    pub s_max: Real,
    #[pyo3(get, set)]
    pub r_num: usize,
    #[pyo3(get, set)]
    pub r_min: Real,
    #[pyo3(get, set)]
    pub r_max: Real,
    #[pyo3(get, set)]
    pub t_num: usize,
    #[pyo3(get, set)]
    pub t_min: Real,
    #[pyo3(get, set)]
    pub t_max: Real,
}

#[pymethods]
impl PyGridConfigs {
    #[new]
    fn new(
        s_num: usize,
        s_min: Real,
        s_max: Real,
        r_num: usize,
        r_min: Real,
        r_max: Real,
        t_num: usize,
        t_min: Real,
        t_max: Real,
    ) -> Self {
        Self {
            s_num,
            s_min,
            s_max,
            r_num,
            r_min,
            r_max,
            t_num,
            t_min,
            t_max,
        }
    }
}

impl From<PyGridConfigs> for GridConfigs {
    fn from(value: PyGridConfigs) -> Self {
        Self {
            s_num: value.s_num,
            s_min: value.s_min,
            s_max: value.s_max,
            r_num: value.r_num,
            r_min: value.r_min,
            r_max: value.r_max,
            t_num: value.t_num,
            t_min: value.t_min,
            t_max: value.t_max,
        }
    }
}


/// --------------------------------------------------------
/// scale module
/// --------------------------------------------------------

#[pyclass(name = "ScaleParams")]
#[derive(Clone, Copy)]
pub struct PyScaleParams {
    #[pyo3(get, set)]
    pub air_density: Real,
    #[pyo3(get, set)]
    pub gravity_acc: Real,
    #[pyo3(get, set)]
    pub mass: Real,
    #[pyo3(get, set)]
    pub length_scale: Real,
    #[pyo3(get, set)]
    pub num_propellers: usize,
    /// 0 = U0 (induced hover velocity), 1 = Uinf (crossflow wind speed)
    #[pyo3(get, set)]
    pub u_scale: u8,
    #[pyo3(get, set)]
    pub v_scale: u8,
    #[pyo3(get, set)]
    pub w_scale: u8,
}

#[pymethods]
impl PyScaleParams {
    #[new]
    fn new(air_density: Real, gravity_acc: Real, mass: Real, length_scale: Real, num_propellers: usize, u_scale: u8, v_scale: u8, w_scale: u8) -> Self {
        Self { air_density, gravity_acc, mass, length_scale, num_propellers, u_scale, v_scale, w_scale }
    }
}

fn py_vel_scale(v: u8) -> VelScale {
    if v == 0 { VelScale::U0 } else { VelScale::Uinf }
}

impl From<PyScaleParams> for ScaleParams {
    fn from(value: PyScaleParams) -> Self {
        Self {
            air_density: value.air_density,
            gravity_acc: value.gravity_acc,
            mass: value.mass,
            length_scale: value.length_scale,
            num_propellers: value.num_propellers,
            u_scale: py_vel_scale(value.u_scale),
            v_scale: py_vel_scale(value.v_scale),
            w_scale: py_vel_scale(value.w_scale),
        }
    }
}

#[pyfunction]
fn calc_induced_velocity_py(params: PyScaleParams) -> Real {
    calc_induced_velocity(params.into())
}

#[pyfunction]
#[pyo3(signature = (xyzs, params))]
fn scale_xyzs_py<'py>(
    py: Python<'py>,
    xyzs: PyReadonlyArray2<'py, Real>,
    params: PyScaleParams,
) -> PyResult<Bound<'py, PyArray2<Real>>> {
    let mut xyzs_vec = readonly_array2_n3_vec(&xyzs, "xyzs")?;
    scale_xyzs(&mut xyzs_vec, params.into());
    Ok(vec3_to_pyarray2(py, &xyzs_vec))
}

#[pyfunction]
#[pyo3(signature = (xyzs, params))]
fn unscale_xyzs_py<'py>(
    py: Python<'py>,
    xyzs: PyReadonlyArray2<'py, Real>,
    params: PyScaleParams,
) -> PyResult<Bound<'py, PyArray2<Real>>> {
    let mut xyzs_vec = readonly_array2_n3_vec(&xyzs, "xyzs")?;
    unscale_xyzs(&mut xyzs_vec, params.into());
    Ok(vec3_to_pyarray2(py, &xyzs_vec))
}

#[pyfunction]
#[pyo3(signature = (uvws, crossflow, params))]
fn scale_uvws_py<'py>(
    py: Python<'py>,
    uvws: PyReadonlyArray2<'py, Real>,
    crossflow: Real,
    params: PyScaleParams,
) -> PyResult<Bound<'py, PyArray2<Real>>> {
    let mut uvws_vec = readonly_array2_n3_vec(&uvws, "uvws")?;
    scale_uvws(&mut uvws_vec, crossflow, params.into());
    Ok(vec3_to_pyarray2(py, &uvws_vec))
}

#[pyfunction]
#[pyo3(signature = (uvws, crossflow, params))]
fn unscale_uvws_py<'py>(
    py: Python<'py>,
    uvws: PyReadonlyArray2<'py, Real>,
    crossflow: Real,
    params: PyScaleParams,
) -> PyResult<Bound<'py, PyArray2<Real>>> {
    let mut uvws_vec = readonly_array2_n3_vec(&uvws, "uvws")?;
    unscale_uvws(&mut uvws_vec, crossflow, params.into());
    Ok(vec3_to_pyarray2(py, &uvws_vec))
}





/// --------------------------------------------------------
/// centerline module
/// --------------------------------------------------------

#[pyclass(name = "CenterlineConfigs")]
#[derive(Clone, Copy)]
pub struct PyCenterlineConfigs {
    #[pyo3(get, set)]
    pub num_samples: u32,
    #[pyo3(get, set)]
    pub min_zc: Real,
    #[pyo3(get, set)]
    pub local_search_region: usize,
    #[pyo3(get, set)]
    pub local_search_step_size: usize,
    #[pyo3(get, set)]
    pub local_search_step_devider: usize,
}

#[pymethods]
impl PyCenterlineConfigs {
    #[new]
    fn new(num_samples: u32, min_zc: Real, local_search_region: usize, local_search_step_size: usize, local_search_step_devider: usize) -> Self {
        Self {
            num_samples,
            min_zc,
            local_search_region,
            local_search_step_size,
            local_search_step_devider,
        }
    }
}

impl From<PyCenterlineConfigs> for CenterlineConfigs {
    fn from(value: PyCenterlineConfigs) -> Self {
        Self {
            num_samples: value.num_samples,
            min_zc: value.min_zc,
            local_search_region: value.local_search_region,
            local_search_step_size: value.local_search_step_size,
            local_search_step_devider: value.local_search_step_devider,
        }
    }
}

#[pyclass(name = "CenterlineParams")]
#[derive(Clone, Copy)]
pub struct PyCenterlineParams {
    #[pyo3(get, set)]
    pub a: Real,
    #[pyo3(get, set)]
    pub b: Real,
    #[pyo3(get, set)]
    pub a_inv: Real,
    #[pyo3(get, set)]
    pub b_inv: Real,
    #[pyo3(get, set)]
    pub c: Real,
    #[pyo3(get, set)]
    pub length_scale: Real,
    #[pyo3(get, set)]
    pub crossflow: Real,
    #[pyo3(get, set)]
    pub induced_vel: Real,
}

#[pymethods]
impl PyCenterlineParams {
    #[new]
    fn new(
        a: Real,
        b: Real,
        a_inv: Real,
        b_inv: Real,
        c: Real,
        length_scale: Real,
        crossflow: Real,
        induced_vel: Real,
    ) -> Self {
        Self {
            a,
            b,
            a_inv,
            b_inv,
            c,
            length_scale,
            crossflow,
            induced_vel,
        }
    }
}

impl From<PyCenterlineParams> for CenterlineParams {
    fn from(value: PyCenterlineParams) -> Self {
        Self {
            a: value.a,
            b: value.b,
            a_inv: value.a_inv,
            b_inv: value.b_inv,
            c: value.c,
            length_scale: value.length_scale,
            crossflow: value.crossflow,
            induced_vel: value.induced_vel,
        }
    }
}

#[pyclass(name = "TableIndices")]
#[derive(Clone)]
pub struct PyTableIndices {
    #[pyo3(get, set)]
    pub idxs: Vec<usize>,
    #[pyo3(get, set)]
    pub use_idxs_as_init: bool,
}

#[pymethods]
impl PyTableIndices {
    #[new]
    fn new(
        idxs: Vec<usize>,
        use_idxs_as_init: bool,
    ) -> Self {
        Self {
            idxs,
            use_idxs_as_init,
        }
    }
}

impl From<PyTableIndices> for TableIndices {
    fn from(value: PyTableIndices) -> Self {
        Self {
            idxs: value.idxs,
            use_idxs_as_init: value.use_idxs_as_init,
        }
    }
}

// #[pyfunction]
// fn neg_xzc_table_py<'py>(
//     py: Python<'py>,
//     params: PyCenterlineParams,
//     cfgs: PyCenterlineConfigs,
// ) -> PyResult<Bound<'py, PyArray2<Real>>> {
//     let params_rs: CenterlineParams = params.into();
//     let cfgs_rs: CenterlineConfigs = cfgs.into();
//     let zc_table = neg_zc_table(cfgs_rs);
//     let xzc_table = neg_xzc_table(&zc_table, params_rs);

//     let mut xzc_arr = ndarray::Array2::zeros((xzc_table.len(), 2));
//     for (idx, (x, z)) in xzc_table.into_iter().enumerate() {
//         xzc_arr[[idx, 0]] = x;
//         xzc_arr[[idx, 1]] = z;
//     }

//     Ok(xzc_arr.into_pyarray(py))
// }

/// Compute xc for each zc in a 1-D array using the inverse centerline power law.
/// The scale factor is derived from `params` (induced_vel / crossflow)^c.
#[pyfunction]
fn neg_xcs_py<'py>(
    py: Python<'py>,
    zcs: PyReadonlyArray1<'py, Real>,
    params: PyCenterlineParams,
) -> PyResult<Bound<'py, PyArray1<Real>>> {
    ensure_contiguous_array1(&zcs, "zcs")?;
    let params_rs: CenterlineParams = params.into();
    let s = centerline_scale(params_rs);
    let xcs: Vec<Real> = zcs.as_slice().unwrap().iter().map(|&zc| neg_xc(zc, s, params_rs)).collect();
    Ok(xcs.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (xyzs, params, cfgs, scale_params, table_indices=None))]
fn centerline_model_py<'py>(
    py: Python<'py>,
    xyzs: PyReadonlyArray2<'py, Real>,
    params: PyCenterlineParams,
    cfgs: PyCenterlineConfigs,
    scale_params: PyScaleParams,
    mut table_indices: Option<PyRefMut<'py, PyTableIndices>>,
) -> PyResult<(
    Bound<'py, PyArray2<Real>>,
    Bound<'py, PyArray2<Real>>,
    Bound<'py, PyArray1<Real>>,
)> {
    let mut xyzs_vec = readonly_array2_n3_vec(&xyzs, "xyzs")?;
    scale_xyzs(&mut xyzs_vec, scale_params.into());
    let mut table_indices_rs: Option<TableIndices> = match &mut table_indices {
        None => None,
        Some(ti) => Some(TableIndices {
            idxs: std::mem::take(&mut ti.idxs),
            use_idxs_as_init: ti.use_idxs_as_init,
        }),
    };

    let (xzcs, srts, alphas) = centerline_model(&xyzs_vec, params.into(), cfgs.into(), table_indices_rs.as_mut());

    if let (Some(mut ti), Some(rs)) = (table_indices, table_indices_rs) {
        ti.idxs = rs.idxs;
    }

    Ok((
        vec2_to_pyarray2(py, &xzcs),
        vec3_to_pyarray2(py, &srts),
        alphas.into_pyarray(py),
    ))
}



/// --------------------------------------------------------
/// velocity module
/// --------------------------------------------------------

#[pyclass(name = "VelocityConfigs")]
#[derive(Clone, Copy)]
pub struct PyVelocityConfigs {
    #[pyo3(get, set)]
    pub num_threads: usize,
    #[pyo3(get, set)]
    pub poly_order: usize,
}

#[pymethods]
impl PyVelocityConfigs {
    #[new]
    fn new(num_threads: usize, poly_order: usize) -> Self {
        Self { num_threads, poly_order }
    }
}

impl From<PyVelocityConfigs> for VelocityConfigs {
    fn from(value: PyVelocityConfigs) -> Self {
        Self {
            num_threads: value.num_threads,
            poly_order: value.poly_order,
        }
    }
}

#[pyclass(name = "VelocityParams")]
#[derive(Clone)]
pub struct PyVelocityParams {
    pub inner: VelocityParams,
}

#[pymethods]
impl PyVelocityParams {
    #[new]
    #[pyo3(signature = (srts, opqs_params))]
    fn new<'py>(
        srts: PyReadonlyArray2<'py, Real>,
        opqs_params: PyReadonlyArray2<'py, Real>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: VelocityParams {
                srts: readonly_array2_n3_vec(&srts, "srts")?,
                opqs_params: readonly_array2_to_vec_vec(&opqs_params, "opqs_params")?,
            },
        })
    }
}

impl From<PyVelocityParams> for VelocityParams {
    fn from(value: PyVelocityParams) -> Self {
        value.inner
    }
}

#[pyfunction]
#[pyo3(signature = (xyzs, scale_params, velocity_params, velocity_cfgs, grid_cfgs, centerline_params, centerline_cfgs, table_indices=None))]
fn velocity_model_py<'py>(
    py: Python<'py>,
    xyzs: PyReadonlyArray2<'py, Real>,
    scale_params: PyScaleParams,
    velocity_params: PyRef<'py, PyVelocityParams>,
    velocity_cfgs: PyVelocityConfigs,
    grid_cfgs: PyGridConfigs,
    centerline_params: PyCenterlineParams,
    centerline_cfgs: PyCenterlineConfigs,
    mut table_indices: Option<PyRefMut<'py, PyTableIndices>>,
) -> PyResult<Bound<'py, PyArray2<Real>>> {

    let mut xyzs_vec = readonly_array2_n3_vec(&xyzs, "xyzs")?;
    scale_xyzs(&mut xyzs_vec, scale_params.into());
    let velocity_params_rs: &VelocityParams = &velocity_params.inner;
    let grid_cfgs_rs: GridConfigs = grid_cfgs.into();
    let centerline_params_rs: CenterlineParams = centerline_params.into();
    let centerline_cfgs_rs: CenterlineConfigs = centerline_cfgs.into();
    let mut table_indices_rs: Option<TableIndices> = match &mut table_indices {
        None => None,
        Some(ti) => Some(TableIndices {
                idxs: std::mem::take(&mut ti.idxs),
                use_idxs_as_init: ti.use_idxs_as_init,
            }),
    };

    let mut uvws = velocity_model_multi_threading(
        &xyzs_vec,
        velocity_params_rs,
        velocity_cfgs.into(),
        grid_cfgs_rs,
        centerline_params_rs,
        centerline_cfgs_rs,
        table_indices_rs.as_mut(),
    );

    if let (Some(mut ti), Some(rs)) = (table_indices, table_indices_rs) {
        ti.idxs = rs.idxs;
    }

    let uvws_triples: &mut [[Real; 3]] = bytemuck::cast_slice_mut(&mut uvws);
    unscale_uvws(uvws_triples, centerline_params_rs.crossflow, scale_params.into());

    let n = uvws.len() / 3;
    let uvws_arr = Array2::from_shape_vec((n, 3), uvws)
        .map_err(|e| PyValueError::new_err(format!("failed to build uvws array: {e}")))?;

    Ok(uvws_arr.into_pyarray(py))
}

/// Bytes of all inputs of velocity_model_py() as used by the Rust core: the points as passed, the warm-start
/// indices, the model parameters (with their heap memory) and every parameter/configuration struct. Together with
/// the Rust heap allocated during the call (memory_peak_py()), this is all memory needed for one prediction.
#[pyfunction]
#[pyo3(signature = (xyzs, scale_params, velocity_params, velocity_cfgs, grid_cfgs, centerline_params, centerline_cfgs, table_indices=None))]
fn velocity_model_input_bytes_py<'py>(
    xyzs: PyReadonlyArray2<'py, Real>,
    scale_params: PyScaleParams,
    velocity_params: PyRef<'py, PyVelocityParams>,
    velocity_cfgs: PyVelocityConfigs,
    grid_cfgs: PyGridConfigs,
    centerline_params: PyCenterlineParams,
    centerline_cfgs: PyCenterlineConfigs,
    table_indices: Option<PyRef<'py, PyTableIndices>>,
) -> PyResult<usize> {
    ensure_array2_n3(&xyzs, "xyzs")?;
    Ok(xyzs.as_array().len() * std::mem::size_of::<Real>()
        + table_indices.map_or(0, |ti| memory::table_indices_bytes(&ti.idxs))
        + velocity_params.inner.input_bytes()
        + ScaleParams::from(scale_params).input_bytes()
        + VelocityConfigs::from(velocity_cfgs).input_bytes()
        + GridConfigs::from(grid_cfgs).input_bytes()
        + CenterlineParams::from(centerline_params).input_bytes()
        + CenterlineConfigs::from(centerline_cfgs).input_bytes())
}

/// --------------------------------------------------------
/// hover module
/// --------------------------------------------------------

#[pyclass(name = "HoverParams")]
#[derive(Clone, Copy)]
pub struct PyHoverParams {
    #[pyo3(get, set)]
    pub rotor_diameter: Real,
    #[pyo3(get, set)]
    pub num_rotors: usize,
}

#[pymethods]
impl PyHoverParams {
    #[new]
    fn new(rotor_diameter: Real, num_rotors: usize) -> Self {
        Self { rotor_diameter, num_rotors }
    }
}

impl From<PyHoverParams> for HoverParams {
    fn from(value: PyHoverParams) -> Self {
        Self {
            rotor_diameter: value.rotor_diameter,
            num_rotors: value.num_rotors,
        }
    }
}

#[pyclass(name = "HoverConfigs")]
#[derive(Clone, Copy)]
pub struct PyHoverConfigs {
    #[pyo3(get, set)]
    pub num_threads: usize,
    #[pyo3(get, set)]
    pub bent: bool,
    #[pyo3(get, set)]
    pub add_freestream: bool,
}

#[pymethods]
impl PyHoverConfigs {
    #[new]
    #[pyo3(signature = (num_threads=1, bent=true, add_freestream=true))]
    fn new(num_threads: usize, bent: bool, add_freestream: bool) -> Self {
        Self { num_threads, bent, add_freestream }
    }
}

impl From<PyHoverConfigs> for HoverConfigs {
    fn from(value: PyHoverConfigs) -> Self {
        Self {
            num_threads: value.num_threads,
            bent: value.bent,
            add_freestream: value.add_freestream,
        }
    }
}

/// Hover baseline (Bauersfeld jet below the rotor plane).
/// Returns the velocities (N, 3) in m/s, NaN at and above the rotor plane (z >= 0).
#[pyfunction]
#[pyo3(signature = (xyzs, scale_params, hover_params, hover_cfgs, centerline_params, centerline_cfgs, table_indices=None))]
fn hover_model_py<'py>(
    py: Python<'py>,
    xyzs: PyReadonlyArray2<'py, Real>,
    scale_params: PyScaleParams,
    hover_params: PyHoverParams,
    hover_cfgs: PyHoverConfigs,
    centerline_params: PyCenterlineParams,
    centerline_cfgs: PyCenterlineConfigs,
    mut table_indices: Option<PyRefMut<'py, PyTableIndices>>,
) -> PyResult<Bound<'py, PyArray2<Real>>> {

    let xyzs_vec = readonly_array2_n3_vec(&xyzs, "xyzs")?;
    let mut table_indices_rs: Option<TableIndices> = match &mut table_indices {
        None => None,
        Some(ti) => Some(TableIndices {
            idxs: std::mem::take(&mut ti.idxs),
            use_idxs_as_init: ti.use_idxs_as_init,
        }),
    };

    let uvws = hover_model(
        &xyzs_vec,
        scale_params.into(),
        hover_params.into(),
        hover_cfgs.into(),
        centerline_params.into(),
        centerline_cfgs.into(),
        table_indices_rs.as_mut(),
    );

    if let (Some(mut ti), Some(rs)) = (table_indices, table_indices_rs) {
        ti.idxs = rs.idxs;
    }

    Ok(vec3_to_pyarray2(py, &uvws))
}

/// Bytes of all inputs of hover_model_py() as used by the Rust core: the points as passed, the warm-start
/// indices and every parameter/configuration struct (see velocity_model_input_bytes_py()).
#[pyfunction]
#[pyo3(signature = (xyzs, scale_params, hover_params, hover_cfgs, centerline_params, centerline_cfgs, table_indices=None))]
fn hover_model_input_bytes_py<'py>(
    xyzs: PyReadonlyArray2<'py, Real>,
    scale_params: PyScaleParams,
    hover_params: PyHoverParams,
    hover_cfgs: PyHoverConfigs,
    centerline_params: PyCenterlineParams,
    centerline_cfgs: PyCenterlineConfigs,
    table_indices: Option<PyRef<'py, PyTableIndices>>,
) -> PyResult<usize> {
    ensure_array2_n3(&xyzs, "xyzs")?;
    Ok(xyzs.as_array().len() * std::mem::size_of::<Real>()
        + table_indices.map_or(0, |ti| memory::table_indices_bytes(&ti.idxs))
        + ScaleParams::from(scale_params).input_bytes()
        + HoverParams::from(hover_params).input_bytes()
        + HoverConfigs::from(hover_cfgs).input_bytes()
        + CenterlineParams::from(centerline_params).input_bytes()
        + CenterlineConfigs::from(centerline_cfgs).input_bytes())
}

/// --------------------------------------------------------
/// optimize module
/// --------------------------------------------------------

#[pyclass(name = "OptimizeConfigs")]
#[derive(Clone, Copy)]
pub struct PyOptimizeConfigs {
    #[pyo3(get, set)]
    pub min_num_crossflows: usize,
    #[pyo3(get, set)]
    pub min_samples_per_crossflow: usize,
    #[pyo3(get, set)]
    pub min_num_drones: usize,
    #[pyo3(get, set)]
    pub num_threads: usize,
    #[pyo3(get, set)]
    pub extrapolation_sigma: Option<Real>,
}

#[pymethods]
impl PyOptimizeConfigs {
    #[new]
    #[pyo3(signature = (min_num_crossflows, min_samples_per_crossflow, min_num_drones=1, num_threads=1, extrapolation_sigma=None))]
    fn new(
        min_num_crossflows: usize,
        min_samples_per_crossflow: usize,
        min_num_drones: usize,
        num_threads: usize,
        extrapolation_sigma: Option<Real>,
    ) -> Self {
        Self {
            min_num_crossflows,
            min_samples_per_crossflow,
            min_num_drones,
            num_threads,
            extrapolation_sigma,
        }
    }
}

impl From<PyOptimizeConfigs> for OptimizeConfigs {
    fn from(value: PyOptimizeConfigs) -> Self {
        Self {
            min_num_crossflows: value.min_num_crossflows,
            min_samples_per_crossflow: value.min_samples_per_crossflow,
            min_num_drones: value.min_num_drones,
            num_threads: value.num_threads,
            extrapolation_sigma: value.extrapolation_sigma,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (list_uvws, list_xyzs, list_scale_params, list_centerline_params, list_drone_indices, centerline_cfgs, grid_cfgs, optimize_cfgs, velocity_cfgs))]
fn optimize_velocity_params_py<'py>(
    py: Python<'py>,
    list_uvws: Vec<PyReadonlyArray2<'py, Real>>,
    list_xyzs: Vec<PyReadonlyArray2<'py, Real>>,
    list_scale_params: Vec<PyScaleParams>,
    list_centerline_params: Vec<PyCenterlineParams>,
    list_drone_indices: Vec<usize>,
    centerline_cfgs: PyCenterlineConfigs,
    grid_cfgs: PyGridConfigs,
    optimize_cfgs: PyOptimizeConfigs,
    velocity_cfgs: PyVelocityConfigs,
) -> PyResult<(
    Bound<'py, PyArray2<Real>>,
    Bound<'py, PyArray2<Real>>,
)> {
    if list_uvws.len() != list_xyzs.len() {
        return Err(PyValueError::new_err(format!(
            "list_uvws and list_xyzs must have the same length, got {} and {}",
            list_uvws.len(),
            list_xyzs.len()
        )));
    }
    if list_centerline_params.len() != list_uvws.len() {
        return Err(PyValueError::new_err(format!(
            "list_centerline_params must have length {}, got {}",
            list_uvws.len(),
            list_centerline_params.len()
        )));
    }
    if list_scale_params.len() != list_uvws.len() {
        return Err(PyValueError::new_err(format!(
            "list_scale_params must have length {}, got {}",
            list_uvws.len(),
            list_scale_params.len()
        )));
    }
    if list_drone_indices.len() != list_uvws.len() {
        return Err(PyValueError::new_err(format!(
            "list_drone_indices must have length {}, got {}",
            list_uvws.len(),
            list_drone_indices.len()
        )));
    }

    for (idx, uvws) in list_uvws.iter().enumerate() {
        ensure_array2_n3(uvws, &format!("list_uvws[{idx}]"))?;
    }
    for (idx, xyzs) in list_xyzs.iter().enumerate() {
        ensure_array2_n3(xyzs, &format!("list_xyzs[{idx}]"))?;
    }

    let mut list_uvws = list_uvws
        .iter()
        .map(|uvws| readonly_array2_n3_vec(uvws, "list_uvws"))
        .collect::<PyResult<Vec<_>>>()?;
    let mut list_xyzs = list_xyzs
        .iter()
        .map(|xyzs| readonly_array2_n3_vec(xyzs, "list_xyzs"))
        .collect::<PyResult<Vec<_>>>()?;

    for idx in 0..list_uvws.len() {
        if list_uvws[idx].len() != list_xyzs[idx].len() {
            return Err(PyValueError::new_err(format!(
                "list_uvws[{idx}] and list_xyzs[{idx}] must have the same shape, got ({}, 3) and ({}, 3)",
                list_uvws[idx].len(),
                list_xyzs[idx].len()
            )));
        }
    }

    for i in 0..list_uvws.len() {
        let cp = &list_centerline_params[i];
        scale_xyzs(&mut list_xyzs[i], list_scale_params[i].into());
        scale_uvws(&mut list_uvws[i], cp.crossflow, list_scale_params[i].into());
    }

    let list_centerline_params: Vec<CenterlineParams> =
        list_centerline_params.into_iter().map(Into::into).collect();

    let params = optimize_velocity_params(
        list_uvws,
        list_xyzs,
        list_centerline_params,
        list_drone_indices,
        centerline_cfgs.into(),
        grid_cfgs.into(),
        optimize_cfgs.into(),
        velocity_cfgs.into(),
    );

    Ok((
        vec3_to_pyarray2(py, &params.srts),
        vec_vec_to_pyarray2(py, &params.opqs_params),
    ))
}

/// --------------------------------------------------------
/// memory module
/// --------------------------------------------------------

/// Bytes currently allocated by the Rust code of this library (Python and NumPy allocations are not counted).
#[pyfunction]
fn memory_allocated_py() -> usize {
    memory::allocated()
}

/// Maximum number of bytes allocated by the Rust code at the same time since the last reset_memory_peak_py().
#[pyfunction]
fn memory_peak_py() -> usize {
    memory::peak()
}

/// Reset the peak of memory_peak_py() to the bytes currently allocated by Rust.
#[pyfunction]
fn reset_memory_peak_py() {
    memory::reset_peak()
}

/// --------------------------------------------------------
/// python module
/// --------------------------------------------------------

#[pymodule]
fn quadflow_py(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScaleParams>()?;
    m.add_class::<PyCenterlineConfigs>()?;
    m.add_class::<PyCenterlineParams>()?;
    m.add_class::<PyTableIndices>()?;
    m.add_class::<PyGridConfigs>()?;
    m.add_class::<PyVelocityConfigs>()?;
    m.add_class::<PyVelocityParams>()?;
    m.add_class::<PyOptimizeConfigs>()?;
    m.add_class::<PyHoverParams>()?;
    m.add_class::<PyHoverConfigs>()?;
    m.add_function(wrap_pyfunction!(calc_induced_velocity_py, m)?)?;
    m.add_function(wrap_pyfunction!(memory_allocated_py, m)?)?;
    m.add_function(wrap_pyfunction!(memory_peak_py, m)?)?;
    m.add_function(wrap_pyfunction!(reset_memory_peak_py, m)?)?;
    m.add_function(wrap_pyfunction!(velocity_model_input_bytes_py, m)?)?;
    m.add_function(wrap_pyfunction!(hover_model_input_bytes_py, m)?)?;
    m.add_function(wrap_pyfunction!(scale_xyzs_py, m)?)?;
    m.add_function(wrap_pyfunction!(unscale_xyzs_py, m)?)?;
    m.add_function(wrap_pyfunction!(scale_uvws_py, m)?)?;
    m.add_function(wrap_pyfunction!(unscale_uvws_py, m)?)?;
    // m.add_function(wrap_pyfunction!(neg_xzc_table_py, m)?)?;
    m.add_function(wrap_pyfunction!(neg_xcs_py, m)?)?;
    m.add_function(wrap_pyfunction!(centerline_model_py, m)?)?;
    m.add_function(wrap_pyfunction!(velocity_model_py, m)?)?;
    m.add_function(wrap_pyfunction!(hover_model_py, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_velocity_params_py, m)?)?;

    Ok(())
}
