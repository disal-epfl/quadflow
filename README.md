# QuadFlow

A lightweight model of the mean airflow around a quadcopter, from hover to forward flight. Given a drone's mass,
motor-to-motor distance and freestream speed, QuadFlow predicts the time-averaged velocity field around it. It is
trained on OpenFOAM simulations of four quadcopters (34.5 g to 1.68 kg) and validated against PIV measurements.

This repository contains the model, the code that reproduces every result of the paper, the data generation and an
interactive viewer:

> *From Hover to Forward Flight: A Lightweight Model of the Mean Airflow Around a Quadcopter in Motion*,
> IEEE Robotics and Automation Letters (RA-L), 2026.

The model is written in Rust ([quadflow_core](quadflow_core)) and used from Python through its bindings, the
module `quadflow_py`. The viewer ([app](app)) is a desktop application that runs the same Rust code.

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Using the model from Python](#using-the-model-from-python)
- [Reproducing the paper](#reproducing-the-paper)
- [Airflow viewer](#airflow-viewer)
- [Data generation](#data-generation)
- [Videos](#videos)
- [Citation](#citation)

## Repository layout

| Folder | Contents |
|---|---|
| [quadflow_core](quadflow_core) | The model in Rust: centerline, grid, scaling, velocity regression. Compiled into the Python module `quadflow_py` (PyO3). |
| [quadflow_python_interface](quadflow_python_interface) | Python classes around `quadflow_py`: `QuadFlow` (the proposed model), `HoverModel`, `FreestreamModel`. |
| [quadflow_configs](quadflow_configs) | `constants.yaml` (drones, air density, gravity) and the configuration of every result of the paper (`ral_2026/`). |
| [scripts/ral_2026](scripts/ral_2026) | One script per figure, table and result of the paper, plus `reproduce_all.sh`. |
| [scripts/utilities](scripts/utilities) | Shared code: training and evaluation, centerline fitting, metrics, plotting, data loading. |
| [scripts/examples](scripts/examples) | Minimal examples: train the model and predict a velocity field. |
| [scripts/videos](scripts/videos) | Videos of the OpenFOAM simulations and the PIV measurements. |
| [data_generation](data_generation) | Drone characterization, OpenFOAM simulation and gridding of the OpenFOAM and PIV data. |
| [app](app) | Airflow viewer: desktop app that shows the model live on cross-sections around a drone. |
| `data/` | Data, models and results. Not in git: download them from Zenodo, see [Data](#data). |

## Installation

Tested on Linux with Python 3.10 and Rust 1.94.1. All commands run from the repository root.

### 1. Python environment

Create an environment with Python 3.10, for example with conda, mamba or venv, and install the packages:

```sh
conda create -n quadflow python=3.10
conda activate quadflow
pip install -r requirements.txt
```

[requirements.txt](requirements.txt) pins the versions the results were reproduced with. It also installs `maturin`,
the build tool of the Rust extension. `torch` is only imported for coordinate transforms; the CPU wheel is enough:
`pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`.

### 2. Rust toolchain

Install Rust with [rustup](https://rustup.rs). pip can't install it.

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # then open a new shell, or: source ~/.cargo/env
rustup toolchain install 1.94.1                                    # tested version; the app needs at least 1.92
rustc --version
```

Cargo downloads the Rust crates (PyO3, ndarray, nalgebra, faer, rayon, …) itself during the build, at the versions in
`quadflow_core/Cargo.lock` and `app/Cargo.lock`. [requirements.txt](requirements.txt) lists them.

### 3. Python bindings of the model (`quadflow_py`)

`quadflow_py` isn't on PyPI. Compile it from [quadflow_core](quadflow_core) and install it into the active
environment with maturin:

```sh
cd quadflow_core
maturin develop --release
cd ..
python -c "import quadflow_py; print(quadflow_py.__file__)"
```

`maturin develop` installs into the environment that is active (`VIRTUAL_ENV` or `CONDA_PREFIX`), so activate the
environment first. Always build with `--release`: a debug build is far too slow to train or evaluate. If you can't
use `maturin develop`, build a wheel and install it with pip instead:

```sh
cd quadflow_core
maturin build --release
pip install target/wheels/quadflow_py-*.whl
cd ..
```

**Rebuild after every change to the Rust code** with the same command. Python keeps using the old
compiled module until you do.

### 4. Optional programs

- A LaTeX compiler (tectonic, pdflatex, lualatex or xelatex) for the PDF previews of the tables. Without one,
  only the LaTeX code of the tables (`.txt`) is written.
- ffmpeg for the [videos](#videos).
- OpenFOAM v2412 (openfoam.com) to rerun the [simulations](#data-generation).

## Data

The dataset is on Zenodo: [doi.org/10.5281/zenodo.24978626](https://doi.org/10.5281/zenodo.24978626) (CC BY 4.0,
about 4 GB). It consists of one zip archive per folder of `data/` and a README that describes every file. Download
and unpack the archives into `data/` at the repository root:

Each archive holds the folder of the same name, so this creates `data/velocity_fields/`, `data/models/`, and so on.
You can also download the files by hand from the [record page](https://zenodo.org/records/24978626). 

| Archive | Size | Contents | Needed for |
|---|---|---|---|
| `velocity_fields.zip` | 1.4 GB | Gridded OpenFOAM and PIV velocity fields, `<drone>/<case>/{xyz,uvw}.npy` | training and evaluation |
| `drone_characterization.zip` | 1.0 GB | Wind-tunnel and test-bench measurements of the drones | Fig. 3, drone characterization |
| `models.zip` | 0.8 GB | Trained models (`velocity_params*.npz`) | optional: the scripts retrain missing models |
| `openfoam_cases.zip` | 0.8 GB | OpenFOAM case setups of the four drones | rerunning the simulations |
| `results.zip` | 0.1 GB | Tables, figures and logs of the paper | reference to compare a reproduction with |

`data/models/velocity_params.npz` is the proposed model of the paper (`model_complete`). The viewer opens it by
default.

## Using the model from Python

Two short scripts in [scripts/examples](scripts/examples) show how to train the model and predict with it.
Run them from the repository root:

```sh
python scripts/examples/example_train_velocity_field.py     # about 5 min
python scripts/examples/example_predict_velocity_field.py   # seconds
```

[example_train_velocity_field.py](scripts/examples/example_train_velocity_field.py) trains the complete model of the
paper (`model_complete`):

- data: the OpenFOAM simulations of the Crazyflie Brushless, the Starling and the Helipal at 0.25, 0.75, …,
  2.75 m/s;
- centerline parameters: α, β, γ = 0.485, 0.625, 1.280;
- output: `data/models/examples/velocity_params_example.npz`, identical to the paper's model
  `data/models/velocity_params.npz`.

The core of the script:

```python
configs, consts = load_configs("quadflow_configs/ral_2026/common.yaml", "quadflow_configs/constants.yaml")
model = QuadFlow(configs=configs, consts=consts)
dataset_train = {}
for drone in ["CrazyflieBrushless", "Starling", "Helipal"]:
    data = load_dataset_drone(crossflows=CROSSFLOWS, drone_type=drone, data_types=["xyz", "uvw"])
    dataset_train[drone] = {"xyzs": data["xyz"], "uvws": data["uvw"], "crossflows": np.array(data["wind_vels"])}
model.optimize(dataset_train=dataset_train, time_record={}, centerline_params=CENTERLINE_PARAMS)
model.save_velocity_params(SAVE_PATH, centerline_params=CENTERLINE_PARAMS)
```

[example_predict_velocity_field.py](scripts/examples/example_predict_velocity_field.py) loads this model and predicts
the velocity field around the Crazyflie Brushless at 1.5 m/s, a freestream speed that was not used for training. It
prints the RMSE against OpenFOAM and plots both fields at y = 0 to
`data/results/examples/example_predict_velocity_field.png`. The core of the script:

```python
velocity_params = model.load_velocity_params(MODEL_PATH)
a, b, c = np.load(MODEL_PATH)["centerline_abc"]
uvws_pred, _ = model.predict(
    xyzs=xyzs, crossflows=np.array([1.5]), rs_velocity_params=velocity_params, drone_type="CrazyflieBrushless",
    time_record={}, centerline_params={"a": a, "b": b, "c": c},
)
```

How to adapt the examples:

- `xyzs` can be any positions, of shape [N_freestream, Nx, Ny, Nz, 3]:
  - in metres, relative to the drone's centre;
  - x points into the flight direction and z points up;
  - the freestream blows in −x.
- `drone_type` is a drone of [constants.yaml](quadflow_configs/constants.yaml). For another drone, add an entry
  with its number of rotors, rotor diameter, motor-to-motor distance and mass.
- The model hyper-parameters (grid, polynomial order, scaling) are those of the paper, in the `model` section of
  [common.yaml](quadflow_configs/ral_2026/common.yaml).

## Reproducing the paper

Every figure, table and result of the paper has one script in [scripts/ral_2026](scripts/ral_2026). Each script has
its own configuration in [quadflow_configs/ral_2026](quadflow_configs/ral_2026) and writes an output of the same
name to `data/results/ral_2026`. Run the scripts from the repository root, in any order.

A script trains the models it needs if they aren't saved in `data/models` yet (about 5 min per model), and loads
them otherwise. [reproduce_all.sh](scripts/ral_2026/reproduce_all.sh) runs all of them:

```sh
python scripts/ral_2026/table2_openfoam.py                # e.g. Table II
bash scripts/ral_2026/reproduce_all.sh                    # everything
bash scripts/ral_2026/reproduce_all.sh --supplementary    # everything and the supplementary results
```

### Paper results

| Paper | Script | Output (`data/results/ral_2026/`) | Run time* |
|---|---|---|---|
| Table I (D, Uᵢ) | [table1_quadcopters.py](scripts/ral_2026/table1_quadcopters.py) | `table1_quadcopters.txt`, `.pdf` | seconds |
| Fig. 3 (pitch angles) | [fig3_tilt.py](scripts/ral_2026/fig3_tilt.py) | `fig3_tilt.png` | seconds |
| Sec. III-B, V-A (α, β, γ) | [sec5a_fit_centerline.py](scripts/ral_2026/sec5a_fit_centerline.py) | `sec5a_centerline_params.yaml` | 30 s |
| Table II | [table2_openfoam.py](scripts/ral_2026/table2_openfoam.py) | `table2_openfoam.txt`, `.pdf` | 45 min (training), then 3 min |
| Fig. 4 | [fig4_metrics_vs_freestream.py](scripts/ral_2026/fig4_metrics_vs_freestream.py) | `fig4_metrics_vs_freestream.png` | 1 min (trained models) |
| Table III | [table3_piv.py](scripts/ral_2026/table3_piv.py) | `table3_piv.txt`, `.pdf` | seconds (trained models) |
| Fig. 5 | [fig5_piv_fields.py](scripts/ral_2026/fig5_piv_fields.py) | `fig5_piv_fields.png` | seconds (trained model) |
| Table IV | [table4_runtime_memory.py](scripts/ral_2026/table4_runtime_memory.py) | `table4_runtime_memory.txt`, `.pdf` | 1 min (trained models) |
| Sec. V-A.3 (hover model of [12]) | [sec5a3_eckert_comparison.py](scripts/ral_2026/sec5a3_eckert_comparison.py) | `sec5a3_eckert_comparison.txt`, `sec5a3_mag_above_drone.png` | seconds (trained model) |
| Sec. V-D.1 (cross-validation) | [sec5d1_cross_validation.py](scripts/ral_2026/sec5d1_cross_validation.py) | `sec5d1_cross_validation.txt` | 2 h |
| Sec. V-D.2 (pitch angle) | [sec5d2_pitch_validation.py](scripts/ral_2026/sec5d2_pitch_validation.py) | `sec5d2_pitch_validation.txt`, `sec5d2_pitch_validation_*.png` | 10 s |

\* Measured on an Intel Core i7-1265U with 16 GB of RAM. The scripts evaluate one testing group at a time. The
cross-validation needs about 6 GB of memory at most; the other scripts need at most about 5 GB.

### Saved models

The saved models are `velocity_params_<model>.npz`; only `model_complete` is saved as `velocity_params.npz`.

| Folder | Models |
|---|---|
| `data/models/` | `velocity_params.npz`: `model_complete`, the proposed model |
| `data/models/ral_2026/individual/` | one drone each: `model_cfbl`, `model_sl`, `model_sd` (Table II, individual) |
| `data/models/ral_2026/leave_one_out/` | all drones but one: `model_cfbl_loo`, `model_sl_loo`, `model_sd_loo` (Table II, LOO) |
| `data/models/ral_2026/ablation/` | `model_cartesian`: without coordinate change (Table II, Cartesian) |
| `data/models/ral_2026/cross_validation/` | one per subject value and held-out freestream speed of the cross-validations |

A saved model is loaded only if it was trained with the same centerline parameters. The other hyper-parameters
aren't checked, so delete the saved models after changing them.

### Supplementary results (not in the paper)

| Script | Output (`data/results/ral_2026/supplementary/`) |
|---|---|
| [supplementary/openfoam_fields.py](scripts/ral_2026/supplementary/openfoam_fields.py) | `openfoam_fields_<drone>.png`: velocity fields of every model of Table II |
| [supplementary/region_tables.py](scripts/ral_2026/supplementary/region_tables.py) | `table2_openfoam_drones`, `table2_openfoam_regions`, `table3_piv_regions` |
| [supplementary/cross_validation.py](scripts/ral_2026/supplementary/cross_validation.py) | `cross_validation.txt`, `cross_validation/`: velocity scales and extrapolation |
| [sec5a_fit_centerline.py](scripts/ral_2026/sec5a_fit_centerline.py) | `sec5a_centerline_params/<drone>.png`: velocity fields with the fitted centerlines |
| [sec5d1_cross_validation.py](scripts/ral_2026/sec5d1_cross_validation.py) | `sec5d1_cross_validation/<subject>_<value>_<drone>.png`: held-out velocity fields |
| [sec5d2_pitch_validation.py](scripts/ral_2026/sec5d2_pitch_validation.py) | `constant_thrust_validation/constant_thrust_validation.txt`, `.png`: CF simulated with constant thrust vs. nominal, compared with PIV |

The scripts run in `reproduce_all.sh` (the last three always; the first three with `--supplementary`).

### Configuration

[common.yaml](quadflow_configs/ral_2026/common.yaml) defines what all results share:

- every training model (`data.training`) and testing group (`data.testing`) of the paper;
- the model hyper-parameters (`model`);
- the evaluation (`evaluation`).

The configuration of each result builds on it with `base: quadflow_configs/ral_2026/common.yaml`. It selects the
training models and testing groups it needs by name (for example `training: [model_complete]`) and defines its
outputs. [constants.yaml](quadflow_configs/constants.yaml) holds the drone and physical constants.

The shared code is in [scripts/utilities](scripts/utilities):

- [experiment.py](scripts/utilities/experiment.py) trains or loads the models, evaluates the testing groups and creates
  the tables and figures;
- [centerline_fitting.py](scripts/utilities/centerline_fitting.py) fits the centerline;
- [metrics.py](scripts/utilities/metrics.py) computes the RMSE, MAG and COS metrics.

## Airflow viewer

[app](app) is a desktop app that shows the model live on up to three cross-sections around a quadcopter. Mass,
motor-to-motor distance and freestream speed are set with sliders. It compiles the Rust model directly, so it doesn't
need Python or `quadflow_py`:

```sh
cd app
cargo run --release                        # opens data/models/velocity_params.npz
cargo run --release -- path/to/model.npz   # any model saved by QuadFlow.save_velocity_params()
```

On Linux, building eframe may need the X11/Wayland development packages listed in the
[egui README](https://github.com/emilk/egui#demo). The controls, the drone pitch and the tests are described in
[app/README.md](app/README.md).

## Data generation

You don't need these steps to reproduce the paper from the data in `data/velocity_fields`. They document how those
data were created.

- **Drone characterization**: [data_generation/drone_characterization](data_generation/drone_characterization)
  - `python data_generation/drone_characterization/run_fit_crazyflie.py` fits the Crazyflie's wind-tunnel and
    test-bench measurements: wind speed, thrust, rotor speed, PWM and pitch angle;
  - the drone constants are in `constants/`.
- **OpenFOAM simulations**: [data_generation/openfoam/run_openfoam_simulation.sh](data_generation/openfoam/run_openfoam_simulation.sh)
  meshes a case and runs the transient `pimpleFoam` simulation with actuator disks, on 8 cores.
  - Run it inside a case directory: a copy of one of `data/openfoam_cases/<drone>_transient_ADM/{Hovering,Crosswind}_temp`.
  - It needs OpenFOAM v2412 and MPI.
- **Gridding the OpenFOAM data**: `python data_generation/openfoam/grid_data/run.py`
  - rotates the last time step of each case by the measured pitch angle and interpolates it onto a regular grid in
    `data/velocity_fields/<drone>`;
  - the case directories are set in [params.yaml](data_generation/openfoam/grid_data/params.yaml).
- **Gridding the PIV data**: `python data_generation/piv/grid_data/run.py`
  - time-averages the PIV fields and interpolates them onto the grid of the Crazyflie simulations, in
    `data/velocity_fields/CrazyfliePIV`;
  - the raw PIV directory is set in [params.yaml](data_generation/piv/grid_data/params.yaml).

The raw simulation results and the raw PIV measurements are not part of the data. The `case_dir` paths in the
`params.yaml` files point to their location on the authors' machine; change them to your copy.

## Videos

[scripts/videos](scripts/videos) renders videos of the transient OpenFOAM simulations and the PIV measurements into
`data/visualization/` (requires ffmpeg):

```sh
python scripts/videos/create_openfoam_video.py     # openfoam_video.mp4
python scripts/videos/create_piv_video.py          # piv_video.mp4
python scripts/videos/create_crazyflie_video.py    # crazyflie_video.mp4: OpenFOAM and PIV side by side
```

The videos need the transient OpenFOAM snapshots (`data/visualization/`) and the raw PIV measurements (`PIV_DIR` at
the top of the scripts). Neither is part of the dataset.

## Citation

If you use this code or the data, please cite the paper, and the dataset if you use the data:

```bibtex
@article{quadflow2026,
  title   = {From Hover to Forward Flight: A Lightweight Model of the Mean Airflow Around a Quadcopter in Motion},
  author  = {B{\"o}sel-Schmid, Nicolaj and Duan, Guiyue and Er{\"u}nsal, I. Ka{\u{g}}an and Port{\'e}-Agel, Fernando and Martinoli, Alcherio},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
}

@dataset{quadflow2026data,
  title     = {From Hover to Forward Flight: A Lightweight Model of the Mean Airflow Around a Quadcopter in Motion},
  author    = {B{\"o}sel-Schmid, Nicolaj and Duan, Guiyue and Er{\"u}nsal, I. Ka{\u{g}}an and Port{\'e}-Agel, Fernando and Martinoli, Alcherio},
  publisher = {Zenodo},
  version   = {v1},
  year      = {2026},
  doi       = {10.5281/zenodo.24978626},
}
```
