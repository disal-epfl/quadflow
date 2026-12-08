//! Optional flow animation: particles advected by the in-plane velocity, with short fading trails.
use egui::{Color32, Mesh, Painter, Pos2, Vec2};

use crate::compute::SheetField;
use crate::geometry::V3;
use crate::view::sample;
use crate::view::sheet_view::PlaneToScreen;

const COUNT: usize = 1500;
const TRAIL: usize = 8;
/// Particles fade in and out over this fraction of the window size from its border.
const EDGE_FADE: f32 = 0.025;
/// Fade-in after a respawn inside the window and fade-out before the end of the lifetime [s].
const LIFE_FADE: f32 = 0.3;

#[derive(Clone, Copy)]
struct Particle {
    a: f32,
    b: f32,
    age: f32,
    life: f32,
    trail: [(f32, f32); TRAIL],
    len: usize,
}

pub struct Particles {
    pts: Vec<Particle>,
    rng: u64,
    /// Largest in-plane speed of the last step, to weight the inflow along the border.
    max_speed: f32,
}

impl Particles {
    pub fn new(seed: u64) -> Self {
        Self { pts: Vec::new(), rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, max_speed: 0.0 }
    }

    fn rand(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        (self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A particle at a random valid position of the field.
    fn spawn(&mut self, f: &SheetField, vel: &[[f32; 3]]) -> Particle {
        let w = f.window;
        let mut a = w.a0;
        let mut b = w.b0;
        for _ in 0..8 {
            a = w.a0 + self.rand() * w.size();
            b = w.b0 + self.rand() * w.size();
            if sample(f, vel, a, b).is_some() {
                break;
            }
        }
        // Staggered ages so that respawns spread out over time.
        let life = 2.0 + 3.0 * self.rand();
        Particle { a, b, age: 0.0, life, trail: [(a, b); TRAIL], len: 1 }
    }

    /// A particle entering through the border where the flow points into the window, weighted by the inflow speed,
    /// so particles leaving the window are replaced at the inflow side and the border never runs empty.
    fn spawn_on_inflow(&mut self, f: &SheetField, vel: &[[f32; 3]]) -> Particle {
        let w = f.window;
        let eps = 1e-4 * w.size();
        for _ in 0..24 {
            let t = self.rand() * 4.0;
            let s = t.fract() * w.size();
            // Point on the border and the inward normal.
            let (a, b, inward) = match t as usize {
                0 => (w.a0 + eps, w.b0 + s, Vec2::new(1.0, 0.0)),
                1 => (w.a1 - eps, w.b0 + s, Vec2::new(-1.0, 0.0)),
                2 => (w.a0 + s, w.b0 + eps, Vec2::new(0.0, 1.0)),
                _ => (w.a0 + s, w.b1 - eps, Vec2::new(0.0, -1.0)),
            };
            let Some(v) = sample(f, vel, a, b) else { continue };
            let vv = V3::from(v);
            let inflow = Vec2::new(vv.dot(&f.frame.u), vv.dot(&f.frame.v)).dot(inward);
            if inflow > 0.0 && self.rand() * self.max_speed <= inflow {
                let life = 2.0 + 3.0 * self.rand();
                // Already faded in over time; the border fade takes over.
                return Particle { a, b, age: LIFE_FADE, life: life.max(2.0 * LIFE_FADE), trail: [(a, b); TRAIL], len: 1 };
            }
        }
        self.spawn(f, vel)
    }

    /// Advance every particle over `dt` seconds of screen time; `rate` converts it into model time.
    pub fn step(&mut self, f: &SheetField, vel: &[[f32; 3]], dt: f32, rate: f32) {
        while self.pts.len() < COUNT {
            let mut p = self.spawn(f, vel);
            p.age = self.rand() * p.life;
            self.pts.push(p);
        }
        let w = f.window;
        let max_step = 0.02 * w.size();
        let mut max_speed = 0.0f32;
        for i in 0..self.pts.len() {
            let mut p = self.pts[i];
            let v = sample(f, vel, p.a, p.b);
            let (dead, left_window) = match v {
                None => (true, false),
                Some(v) => {
                    let vv = V3::from(v);
                    let (qa, qb) = (vv.dot(&f.frame.u), vv.dot(&f.frame.v));
                    max_speed = max_speed.max(qa.hypot(qb));
                    let mut step = Vec2::new(qa, qb) * (dt * rate);
                    if step.length() > max_step {
                        step *= max_step / step.length();
                    }
                    p.a += step.x;
                    p.b += step.y;
                    p.trail.copy_within(0..TRAIL - 1, 1);
                    p.trail[0] = (p.a, p.b);
                    p.len = (p.len + 1).min(TRAIL);
                    p.age += dt;
                    let left = p.a < w.a0 || p.a > w.a1 || p.b < w.b0 || p.b > w.b1;
                    (left || p.age > p.life, left)
                }
            };
            if dead {
                self.pts[i] = if left_window { self.spawn_on_inflow(f, vel) } else { self.spawn(f, vel) };
            } else {
                self.pts[i] = p;
            }
        }
        self.max_speed = max_speed;
    }

    pub fn draw(&self, painter: &Painter, map: &PlaneToScreen, color: Color32) {
        let mut mesh = Mesh::default();
        let half = 0.6;
        let w = map.w;
        let fade = EDGE_FADE * w.size();
        // Opacity from the distance to the nearest border: the same short fade when entering and when leaving.
        let edge = |(a, b): (f32, f32)| {
            let dist = (a - w.a0).min(w.a1 - a).min(b - w.b0).min(w.b1 - b);
            (dist / fade).clamp(0.0, 1.0)
        };
        for p in &self.pts {
            // Fade in after a respawn inside the window and out before the end of the lifetime.
            let life_alpha = (p.age / LIFE_FADE).min((p.life - p.age) / LIFE_FADE).clamp(0.0, 1.0);
            for k in 0..p.len.saturating_sub(1) {
                let (p0, p1) = (p.trail[k], p.trail[k + 1]);
                let a = map.pos(p0.0, p0.1);
                let b = map.pos(p1.0, p1.1);
                let d = b - a;
                let len = d.length();
                if len < 0.05 {
                    continue;
                }
                let n = Vec2::new(-d.y, d.x) / len * half;
                let mid = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
                let alpha = life_alpha * edge(mid) * (1.0 - k as f32 / TRAIL as f32) * 0.6;
                let c = color.gamma_multiply(alpha);
                quad(&mut mesh, a, b, n, c);
            }
        }
        painter.add(mesh);
    }
}

fn quad(mesh: &mut Mesh, a: Pos2, b: Pos2, n: Vec2, c: Color32) {
    let i = mesh.vertices.len() as u32;
    mesh.colored_vertex(a + n, c);
    mesh.colored_vertex(a - n, c);
    mesh.colored_vertex(b + n, c);
    mesh.colored_vertex(b - n, c);
    mesh.add_triangle(i, i + 1, i + 2);
    mesh.add_triangle(i + 1, i + 3, i + 2);
}
