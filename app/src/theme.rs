//! Design tokens, fonts and the egui style derived from them.
use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Stroke, TextStyle};

pub const TUNNEL: Color32 = Color32::from_rgb(0x12, 0x14, 0x29);
pub const BENCH: Color32 = Color32::from_rgb(0x1A, 0x1D, 0x38);
pub const PLATE: Color32 = Color32::from_rgb(0x26, 0x2A, 0x4D);
pub const RULE: Color32 = Color32::from_rgb(0x38, 0x3D, 0x66);
pub const CHALK: Color32 = Color32::from_rgb(0xE8, 0xE9, 0xF3);
pub const GRAPHITE: Color32 = Color32::from_rgb(0x94, 0x97, 0xBD);
pub const CAUTION: Color32 = Color32::from_rgb(0xF3, 0xB5, 0x4A);
/// Laser lines 532 nm, 473 nm and 638 nm.
pub const SHEET_COLORS: [Color32; 3] =
    [Color32::from_rgb(0x4F, 0xE3, 0x8A), Color32::from_rgb(0x42, 0xB4, 0xFF), Color32::from_rgb(0xFF, 0x60, 0x70)];
/// A lighter Plate for hovered controls.
const PLATE_HOVER: Color32 = Color32::from_rgb(0x30, 0x35, 0x5E);

pub const CONDENSED: &str = "condensed";
pub const MEDIUM: &str = "medium";

pub fn condensed(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(CONDENSED.into()))
}

pub fn medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(MEDIUM.into()))
}

pub fn regular(size: f32) -> FontId {
    FontId::proportional(size)
}

/// Colors of the visualization area, which switch in figure mode.
#[derive(Clone, Copy)]
pub struct Palette {
    pub background: Color32,
    pub hatch: Color32,
    pub frame: Color32,
    pub text: Color32,
    pub text_weak: Color32,
    /// Overlays drawn on top of the field: centerline, drone.
    pub overlay: Color32,
    /// Dark halo under overlays; transparent when the overlay needs none.
    pub halo: Color32,
    pub arrows: Color32,
    pub arrow_halo: Color32,
}

impl Palette {
    pub fn get(figure_mode: bool) -> Self {
        if figure_mode {
            Self {
                background: Color32::WHITE,
                hatch: Color32::from_gray(205),
                frame: Color32::from_gray(60),
                text: Color32::BLACK,
                text_weak: Color32::from_gray(70),
                overlay: Color32::BLACK,
                halo: Color32::TRANSPARENT,
                arrows: Color32::WHITE,
                arrow_halo: Color32::from_black_alpha(140),
            }
        } else {
            Self {
                background: TUNNEL,
                hatch: RULE,
                frame: RULE,
                text: CHALK,
                text_weak: GRAPHITE,
                overlay: CHALK,
                halo: Color32::from_rgba_unmultiplied(0x0A, 0x0B, 0x18, 200),
                arrows: CHALK,
                arrow_halo: Color32::from_rgba_unmultiplied(0x0A, 0x0B, 0x18, 150),
            }
        }
    }
}

pub fn install(ctx: &egui::Context) {
    install_fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, style);
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let data = [
        ("plex", &include_bytes!("../assets/fonts/IBMPlexSans-Regular.ttf")[..]),
        ("plex-medium", &include_bytes!("../assets/fonts/IBMPlexSans-Medium.ttf")[..]),
        ("plex-condensed", &include_bytes!("../assets/fonts/IBMPlexSansCondensed-Regular.ttf")[..]),
        ("dejavu-subset", &include_bytes!("../assets/fonts/DejaVuSans-subset.ttf")[..]),
    ];
    for (name, bytes) in data {
        fonts.font_data.insert(name.into(), std::sync::Arc::new(FontData::from_static(bytes)));
    }
    // A DejaVu subset supplies ᵢ, ⊙ and ⊗, which Plex lacks; egui's default fonts stay as further fallbacks.
    let mut fallbacks = vec!["dejavu-subset".to_owned()];
    fallbacks.extend(fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default());
    let family = |first: &str| std::iter::once(first.to_owned()).chain(fallbacks.iter().cloned()).collect::<Vec<_>>();
    fonts.families.insert(FontFamily::Proportional, family("plex"));
    fonts.families.insert(FontFamily::Name(MEDIUM.into()), family("plex-medium"));
    fonts.families.insert(FontFamily::Name(CONDENSED.into()), family("plex-condensed"));
    ctx.set_fonts(fonts);
}

fn style(style: &mut egui::Style) {
    style.text_styles = [
        (TextStyle::Heading, medium(15.0)),
        (TextStyle::Body, regular(13.0)),
        (TextStyle::Button, regular(13.0)),
        (TextStyle::Small, regular(12.0)),
        (TextStyle::Monospace, FontId::monospace(12.0)),
    ]
    .into();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(8.0, 3.0);
    style.spacing.slider_rail_height = 4.0;
    style.spacing.interact_size.y = 22.0;
    style.spacing.menu_margin = Margin::same(6);
    style.animation_time = 0.12;

    let v = &mut style.visuals;
    v.dark_mode = true;
    v.panel_fill = BENCH;
    v.window_fill = BENCH;
    v.window_stroke = Stroke::new(1.0, RULE);
    v.window_shadow = egui::Shadow::NONE;
    v.popup_shadow = egui::Shadow::NONE;
    v.window_corner_radius = CornerRadius::same(3);
    v.menu_corner_radius = CornerRadius::same(3);
    v.extreme_bg_color = TUNNEL;
    v.faint_bg_color = PLATE;
    v.code_bg_color = PLATE;
    v.override_text_color = None;
    v.weak_text_color = Some(GRAPHITE);
    v.hyperlink_color = SHEET_COLORS[1];
    v.warn_fg_color = CAUTION;
    v.error_fg_color = SHEET_COLORS[2];
    v.slider_trailing_fill = true;
    v.selection.bg_fill = Color32::from_rgb(0x5A, 0x4F, 0xC8);
    v.selection.stroke = Stroke::new(1.0, CHALK);

    let radius = CornerRadius::same(3);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = BENCH;
    w.noninteractive.weak_bg_fill = BENCH;
    w.noninteractive.bg_stroke = Stroke::new(1.0, RULE);
    w.noninteractive.fg_stroke = Stroke::new(1.0, CHALK);
    w.noninteractive.corner_radius = radius;
    for (wv, fill, stroke) in [
        (&mut w.inactive, PLATE, Stroke::NONE),
        (&mut w.hovered, PLATE_HOVER, Stroke::new(1.0, RULE)),
        (&mut w.active, PLATE_HOVER, Stroke::new(1.0, GRAPHITE)),
        (&mut w.open, PLATE, Stroke::new(1.0, RULE)),
    ] {
        wv.bg_fill = fill;
        wv.weak_bg_fill = fill;
        wv.bg_stroke = stroke;
        wv.fg_stroke = Stroke::new(1.0, CHALK);
        wv.corner_radius = radius;
        wv.expansion = 0.0;
    }
}

/// Scope in which sliders, selections and checkboxes are filled with a sheet's color.
pub fn sheet_scope<R>(ui: &mut egui::Ui, slot: usize, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    ui.scope(|ui| {
        let c = SHEET_COLORS[slot];
        ui.visuals_mut().selection.bg_fill = c.gamma_multiply(0.85);
        ui.visuals_mut().selection.stroke = Stroke::new(1.0, TUNNEL);
        add(ui)
    })
    .inner
}
