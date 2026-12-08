//! Everything the user sets: sheets, drone, flight condition and display options. Saved on exit.
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::geometry::{SheetFrame, FIT_SIZE_D};

pub const MAX_SHEETS: usize = 3;
pub const SHEET_LETTERS: [&str; MAX_SHEETS] = ["A", "B", "C"];

/// Range of the offset slider in units of D.
pub const OFFSET_RANGE_D: f32 = 12.0;
pub const SIZE_RANGE_M: (f32, f32) = (0.05, 8.0);
pub const MASS_RANGE_KG: (f32, f32) = (0.02, 3.0);
pub const D_RANGE_M: (f32, f32) = (0.06, 0.6);
pub const U_INF_RANGE: (f32, f32) = (0.0, 4.0);

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SheetParams {
    pub azimuth_deg: f32,   // φ
    pub elevation_deg: f32, // θ
    pub offset_m: f32,      // d, plane n·p = d
    pub size_m: f32,        // L, side of the square window
}

impl SheetParams {
    pub fn frame(&self) -> SheetFrame {
        SheetFrame::from_angles(self.azimuth_deg, self.elevation_deg, self.offset_m)
    }
}

/// Complementary defaults: A side view through the wake, B rear view at x = −2 D, C top view at z = −3 D.
pub fn default_sheet(slot: usize, d: f32) -> SheetParams {
    let mut s = SheetParams { azimuth_deg: 0.0, elevation_deg: 0.0, offset_m: 0.0, size_m: 9.0 * d };
    let preset = [SheetPreset::Side, SheetPreset::Rear, SheetPreset::Top][slot.min(MAX_SHEETS - 1)];
    preset.apply(&mut s, d);
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DroneParams {
    pub mass_kg: f32,
    pub d_m: f32,   // diagonal motor-to-motor distance D
    pub u_inf: f32, // freestream [m/s]
}

impl Default for DroneParams {
    fn default() -> Self {
        let (mass_kg, d_m) = DronePreset::CrazyflieBrushless.params().unwrap();
        Self { mass_kg, d_m, u_inf: 1.5 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DronePreset {
    Crazyflie21,
    CrazyflieBrushless,
    Starling2,
    StormDrone,
    Custom,
}

impl DronePreset {
    pub const ALL: [Self; 5] =
        [Self::Crazyflie21, Self::CrazyflieBrushless, Self::Starling2, Self::StormDrone, Self::Custom];

    /// Mass [kg] and motor-to-motor distance [m], as in quadflow_configs/constants.yaml (Table I).
    pub fn params(self) -> Option<(f32, f32)> {
        match self {
            Self::Crazyflie21 => Some((0.0345, 0.092)),
            Self::CrazyflieBrushless => Some((0.0404, 0.1005)),
            Self::Starling2 => Some((0.293, 0.220)),
            Self::StormDrone => Some((1.682, 0.421)),
            Self::Custom => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Crazyflie21 => "Crazyflie 2.1",
            Self::CrazyflieBrushless => "Crazyflie Brushless",
            Self::Starling2 => "Starling 2",
            Self::StormDrone => "Storm Drone",
            Self::Custom => "Custom",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SheetPreset {
    Side,
    Rear,
    Top,
}

impl SheetPreset {
    pub const ALL: [Self; 3] = [Self::Side, Self::Rear, Self::Top];

    pub fn apply(self, s: &mut SheetParams, d: f32) {
        let (az, el, off) = match self {
            Self::Side => (90.0, 0.0, 0.0),
            Self::Rear => (0.0, 0.0, -2.0 * d),
            Self::Top => (90.0, -90.0, 3.0 * d),
        };
        (s.azimuth_deg, s.elevation_deg, s.offset_m) = (az, el, off);
    }

    /// Orientation only: the offset is free.
    pub fn matches(self, s: &SheetParams) -> bool {
        let (az, el) = match self {
            Self::Side => (90.0, 0.0),
            Self::Rear => (0.0, 0.0),
            Self::Top => (90.0, -90.0),
        };
        (s.azimuth_deg - az).abs() < 0.05 && (s.elevation_deg - el).abs() < 0.05
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Side => "Side",
            Self::Rear => "Rear",
            Self::Top => "Top",
        }
    }

    pub fn of(s: &SheetParams) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.matches(s))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorQuantity {
    Speed,
    InducedSpeed,
    InPlaneSpeed,
    U,
    V,
    W,
}

impl ColorQuantity {
    pub const ALL: [Self; 6] = [Self::Speed, Self::InducedSpeed, Self::InPlaneSpeed, Self::U, Self::V, Self::W];

    pub fn label(self) -> &'static str {
        match self {
            Self::Speed => "Speed |U|",
            Self::InducedSpeed => "Induced speed |U + U∞x̂|",
            Self::InPlaneSpeed => "In-plane speed",
            Self::U => "U (along x)",
            Self::V => "V (along y)",
            Self::W => "W (along z)",
        }
    }

    /// Short name for the colorbar.
    pub fn short(self) -> &'static str {
        match self {
            Self::Speed => "|U|",
            Self::InducedSpeed => "|U + U∞x̂|",
            Self::InPlaneSpeed => "In-plane",
            Self::U => "U",
            Self::V => "V",
            Self::W => "W",
        }
    }

    pub fn is_diverging(self) -> bool {
        matches!(self, Self::U | Self::V | Self::W)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorMap {
    Plasma,
    Viridis,
    Inferno,
    Cividis,
}

impl ColorMap {
    pub const ALL: [Self; 4] = [Self::Plasma, Self::Viridis, Self::Inferno, Self::Cividis];

    pub fn label(self) -> &'static str {
        match self {
            Self::Plasma => "plasma",
            Self::Viridis => "viridis",
            Self::Inferno => "inferno",
            Self::Cividis => "cividis",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RangeMode {
    AutoShared,
    AutoPerSheet,
    Fixed,
}

impl RangeMode {
    pub const ALL: [Self; 3] = [Self::AutoShared, Self::AutoPerSheet, Self::Fixed];

    pub fn label(self) -> &'static str {
        match self {
            Self::AutoShared => "Auto shared",
            Self::AutoPerSheet => "Auto per sheet",
            Self::Fixed => "Fixed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArrowMode {
    Off,
    Direction,
    Scaled,
}

impl ArrowMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::Direction, Self::Scaled];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Direction => "Direction",
            Self::Scaled => "Scaled",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AxisUnit {
    Meters,
    D,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutsideMode {
    Hatch,
    Freestream,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplayParams {
    pub quantity: ColorQuantity,
    pub map: ColorMap,
    pub range_mode: RangeMode,
    pub fixed_min: f32,
    pub fixed_max: f32,
    pub arrows: ArrowMode,
    pub arrow_density: u32,
    pub animate: bool,
    pub units: AxisUnit,
    pub figure_mode: bool,
    pub outside: OutsideMode,
    pub clip_to_cfd_box: bool,
    pub centerline_projection: bool,
}

impl Default for DisplayParams {
    fn default() -> Self {
        Self {
            quantity: ColorQuantity::Speed,
            map: ColorMap::Plasma,
            range_mode: RangeMode::AutoShared,
            fixed_min: 0.0,
            fixed_max: 8.0,
            arrows: ArrowMode::Direction,
            arrow_density: 24,
            animate: false,
            units: AxisUnit::Meters,
            figure_mode: false,
            outside: OutsideMode::Freestream,
            clip_to_cfd_box: false,
            centerline_projection: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AppState {
    pub sheet_count: usize, // 1..=3
    pub sheets: [SheetParams; MAX_SHEETS],
    pub active_sheet: usize,
    pub drone: DroneParams,
    pub preset: DronePreset,
    pub scale_with_drone: bool,
    pub display: DisplayParams,
    pub model_path: Option<PathBuf>,
}

impl Default for AppState {
    fn default() -> Self {
        let drone = DroneParams::default();
        Self {
            sheet_count: 3,
            sheets: std::array::from_fn(|i| default_sheet(i, drone.d_m)),
            active_sheet: 0,
            drone,
            preset: DronePreset::CrazyflieBrushless,
            scale_with_drone: false,
            display: DisplayParams::default(),
            model_path: None,
        }
    }
}

impl AppState {
    /// Repair values that a hand-edited or older state file may have left out of range.
    pub fn sanitize(&mut self) {
        self.sheet_count = self.sheet_count.clamp(1, MAX_SHEETS);
        self.active_sheet = self.active_sheet.min(self.sheet_count - 1);
        let d = &mut self.drone;
        d.mass_kg = finite_or(d.mass_kg, 0.0404).clamp(MASS_RANGE_KG.0, MASS_RANGE_KG.1);
        d.d_m = finite_or(d.d_m, 0.1005).clamp(D_RANGE_M.0, D_RANGE_M.1);
        d.u_inf = finite_or(d.u_inf, 1.5).clamp(U_INF_RANGE.0, U_INF_RANGE.1);
        let dm = d.d_m;
        for s in &mut self.sheets {
            s.azimuth_deg = finite_or(s.azimuth_deg, 0.0).clamp(-180.0, 180.0);
            s.elevation_deg = finite_or(s.elevation_deg, 0.0).clamp(-90.0, 90.0);
            s.offset_m = finite_or(s.offset_m, 0.0).clamp(-OFFSET_RANGE_D * dm, OFFSET_RANGE_D * dm);
            s.size_m = finite_or(s.size_m, FIT_SIZE_D * dm).clamp(SIZE_RANGE_M.0, SIZE_RANGE_M.1);
        }
        let disp = &mut self.display;
        disp.arrow_density = disp.arrow_density.clamp(12, 40);
        if !(disp.fixed_min.is_finite() && disp.fixed_max.is_finite() && disp.fixed_min < disp.fixed_max) {
            (disp.fixed_min, disp.fixed_max) = (0.0, 8.0);
        }
    }

    /// Apply a new motor-to-motor distance: rescale the sheet geometry if requested, otherwise clamp the offsets.
    pub fn set_d(&mut self, d_new: f32) {
        let d_old = self.drone.d_m;
        self.drone.d_m = d_new;
        for s in &mut self.sheets {
            if self.scale_with_drone {
                let k = d_new / d_old;
                s.offset_m *= k;
                s.size_m = (s.size_m * k).clamp(SIZE_RANGE_M.0, SIZE_RANGE_M.1);
            }
            s.offset_m = s.offset_m.clamp(-OFFSET_RANGE_D * d_new, OFFSET_RANGE_D * d_new);
        }
    }
}

fn finite_or(x: f32, default: f32) -> f32 {
    if x.is_finite() { x } else { default }
}
