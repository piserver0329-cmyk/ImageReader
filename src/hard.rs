//! Extra passes for very hard photos. They run only after the normal quick
//! reads and the deblur pass have failed, and they stop at the deadline.
//!
//!  * **Lighting fix** (`flatten`): every pixel is rescaled between the local
//!    darkest and lightest values around it, which removes shadows, glare
//!    and low contrast in one go.
//!  * **Second binarizer**: zxing's global-histogram binarizer, which copes
//!    with blur and fine noise where the default local one breaks bars up.
//!  * **Zoom** (`regions` + `zoom`): finds up to N barcode-like regions,
//!    crops each one from the full-resolution photo when the normal copy was
//!    downscaled (small barcodes in big photos), turns 1-D codes so the bars
//!    are upright, enlarges, then tries plain / lighting-fixed / sharpened /
//!    smoothed versions with both binarizers and the 1-D deblur pass.
//!
//! Formats without a check digit (Code 39, ITF, Codabar) are easy to misread
//! from heavily processed pixels, so they are only accepted when two
//! different versions of a region agree.

use std::time::Instant;

use rayon::prelude::*;

use crate::decode::{Found, confirm, read, read_gh};
use crate::imaging::{Filter, Gray, box_blur, resize, rotate, rotate_matrix, unsharp_mask};

pub fn expired(d: Option<Instant>) -> bool {
    d.is_some_and(|d| Instant::now() >= d)
}

// ---------------------------------------------------------------- lighting fix

/// Sliding-window min or max of radius `r` over one line (van Herk /
/// Gil-Werman: three comparisons per pixel whatever the radius).
fn extreme_line(src: &[u8], r: usize, max: bool, out: &mut [u8]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let k = 2 * r + 1;
    let m = n + 2 * r;
    let op = |a: u8, b: u8| if max { a.max(b) } else { a.min(b) };
    let get = |i: usize| src[i.saturating_sub(r).min(n - 1)];
    let mut g = vec![0u8; m];
    let mut h = vec![0u8; m];
    for i in 0..m {
        g[i] = if i % k == 0 { get(i) } else { op(g[i - 1], get(i)) };
    }
    for i in (0..m).rev() {
        h[i] = if i % k == k - 1 || i == m - 1 { get(i) } else { op(h[i + 1], get(i)) };
    }
    for (x, o) in out.iter_mut().enumerate().take(n) {
        *o = op(h[x], g[x + 2 * r]);
    }
}

fn transpose(g: &Gray) -> Gray {
    let mut px = vec![0u8; g.px.len()];
    px.par_chunks_mut(g.h.max(1)).enumerate().for_each(|(x, col)| {
        for (y, o) in col.iter_mut().enumerate() {
            *o = g.px[y * g.w + x];
        }
    });
    Gray::new(g.h, g.w, px)
}

fn extreme_rows(g: &Gray, r: usize, max: bool) -> Gray {
    let mut px = vec![0u8; g.px.len()];
    px.par_chunks_mut(g.w.max(1))
        .zip(g.px.par_chunks(g.w.max(1)))
        .for_each(|(o, s)| extreme_line(s, r, max, o));
    Gray::new(g.w, g.h, px)
}

/// Square-window min or max filter.
fn extreme(g: &Gray, r: usize, max: bool) -> Gray {
    let rows = extreme_rows(g, r, max);
    transpose(&extreme_rows(&transpose(&rows), r, max))
}

/// Local contrast normalisation: (p - local min) / (local max - local min).
/// `r` should exceed the widest bar or gap, so every window holds both a
/// dark and a light module.
pub fn flatten(g: &Gray, r: usize) -> Gray {
    let r = r.max(2);
    let (mx, mn) = rayon::join(
        || box_blur(&extreme(g, r, true), r as f32, 1),
        || box_blur(&extreme(g, r, false), r as f32, 1),
    );
    let mut px = vec![0u8; g.px.len()];
    px.par_chunks_mut(1 << 14).enumerate().for_each(|(c, out)| {
        let o = c << 14;
        for (i, p) in out.iter_mut().enumerate() {
            let (v, lo, hi) = (g.px[o + i] as i32, mn.px[o + i] as i32, mx.px[o + i] as i32);
            // A floor on the range keeps flat areas from turning into noise.
            let range = (hi - lo).max(24);
            *p = ((v - lo) * 255 / range).clamp(0, 255) as u8;
        }
    });
    Gray::new(g.w, g.h, px)
}

fn radius_for(g: &Gray) -> usize {
    (g.w.max(g.h) / 48).max(4)
}

/// Whole-image attempts: second binarizer, then the lighting fix with both.
pub fn global(img: &Gray, deadline: Option<Instant>) -> Option<Vec<Found>> {
    if expired(deadline) {
        return None;
    }
    if let Some(r) = read_gh(img).and_then(|r| confirm(img, r)) {
        return Some(r);
    }
    if expired(deadline) {
        return None;
    }
    let fl = flatten(img, radius_for(img));
    let (a, b) = rayon::join(|| read(&fl), || read_gh(&fl));
    a.and_then(|r| confirm(&fl, r)).or_else(|| b.and_then(|r| confirm(&fl, r)))
}

// ---------------------------------------------------------------- regions

pub type Box4 = [usize; 4]; // left, top, right, bottom

/// Up to `max_n` boxes (in `img` coordinates) around areas dense in strong
/// edges, best first: barcodes are the most edge-dense things in a photo.
pub fn regions(img: &Gray, max_n: usize) -> Vec<Box4> {
    let longest = img.w.max(img.h);
    if longest < 32 || max_n == 0 {
        return Vec::new();
    }
    let s = (640.0 / longest as f64).min(1.0);
    let small = if s < 1.0 {
        resize(img, ((img.w as f64 * s).round() as usize).max(1), ((img.h as f64 * s).round() as usize).max(1), Filter::Bilinear)
    } else {
        img.clone()
    };
    // Rank after the lighting fix: a shadow edge or a dark corner then stops
    // outscoring a dim or shadowed label, while real bars keep full contrast.
    let small = &flatten(&small, radius_for(&small));
    const C: usize = 8;
    let (gw, gh) = (small.w / C, small.h / C);
    if gw < 2 || gh < 2 {
        return Vec::new();
    }
    let energy: Vec<f32> = (0..gw * gh)
        .into_par_iter()
        .map(|i| {
            let (cx, cy) = (i % gw, i / gw);
            let mut e = 0u32;
            for y in cy * C..cy * C + C {
                let row = small.row(y);
                let next = small.row((y + 1).min(small.h - 1));
                for x in cx * C..cx * C + C {
                    let p = row[x] as i32;
                    let gx = (row[(x + 1).min(small.w - 1)] as i32 - p).abs();
                    let gy = (next[x] as i32 - p).abs();
                    e += (gx + gy) as u32;
                }
            }
            e as f32 / (C * C) as f32
        })
        .collect();
    let n = energy.len() as f32;
    let mean = energy.iter().sum::<f32>() / n;
    let std = (energy.iter().map(|e| (e - mean) * (e - mean)).sum::<f32>() / n).sqrt();
    let thr = (mean + std).max(8.0);
    let hot: Vec<bool> = energy.iter().map(|&e| e > thr).collect();
    // Dilate by one cell so bars separated by gaps join up.
    let mut grown = vec![false; hot.len()];
    for cy in 0..gh {
        for cx in 0..gw {
            if hot[cy * gw + cx] {
                for yy in cy.saturating_sub(1)..=(cy + 1).min(gh - 1) {
                    for xx in cx.saturating_sub(1)..=(cx + 1).min(gw - 1) {
                        grown[yy * gw + xx] = true;
                    }
                }
            }
        }
    }
    // Connected components over the grown mask.
    let mut seen = vec![false; hot.len()];
    let mut comps: Vec<(f32, Box4)> = Vec::new();
    for start in 0..hot.len() {
        if !grown[start] || seen[start] {
            continue;
        }
        let mut stack = vec![start];
        seen[start] = true;
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        let (mut score, mut cells) = (0f32, 0usize);
        while let Some(i) = stack.pop() {
            let (cx, cy) = (i % gw, i / gw);
            x0 = x0.min(cx);
            y0 = y0.min(cy);
            x1 = x1.max(cx);
            y1 = y1.max(cy);
            if hot[i] {
                score += energy[i];
                cells += 1;
            }
            for yy in cy.saturating_sub(1)..=(cy + 1).min(gh - 1) {
                for xx in cx.saturating_sub(1)..=(cx + 1).min(gw - 1) {
                    let j = yy * gw + xx;
                    if grown[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        if cells < 3 {
            continue;
        }
        // Back to `img` coordinates, padded so quiet zones are included.
        let (bw, bh) = ((x1 - x0 + 1) * C, (y1 - y0 + 1) * C);
        let (px, py) = (C + bw * 3 / 20, C + bh * 3 / 20);
        let to = |v: f64| (v / s).round() as usize;
        let b = [
            to((x0 * C).saturating_sub(px) as f64),
            to((y0 * C).saturating_sub(py) as f64),
            to(((x1 + 1) * C + px).min(small.w) as f64).min(img.w),
            to(((y1 + 1) * C + py).min(small.h) as f64).min(img.h),
        ];
        if b[2] - b[0] < 16 || b[3] - b[1] < 16 {
            continue;
        }
        // Boxes covering most of the photo add nothing to the whole-image passes.
        if (b[2] - b[0]) * (b[3] - b[1]) * 10 > img.w * img.h * 7 {
            continue;
        }
        comps.push((score, b));
    }
    comps.sort_by(|a, b| b.0.total_cmp(&a.0));
    comps.into_iter().take(max_n).map(|c| c.1).collect()
}

/// Dominant gradient direction (radians) and how strongly one direction
/// dominates (0 = no direction, 1 = perfect stripes).
fn orientation(img: &Gray) -> (f32, f32) {
    let s = (256.0 / img.w.max(img.h) as f64).min(1.0);
    let small_owned;
    let g = if s < 1.0 {
        small_owned = resize(img, ((img.w as f64 * s) as usize).max(3), ((img.h as f64 * s) as usize).max(3), Filter::Bilinear);
        &small_owned
    } else {
        img
    };
    let (mut jxx, mut jyy, mut jxy) = (0f64, 0f64, 0f64);
    for y in 1..g.h.saturating_sub(1) {
        for x in 1..g.w.saturating_sub(1) {
            let p = |xx: usize, yy: usize| g.px[yy * g.w + xx] as f64;
            let gx = p(x + 1, y) - p(x - 1, y);
            let gy = p(x, y + 1) - p(x, y - 1);
            jxx += gx * gx;
            jyy += gy * gy;
            jxy += gx * gy;
        }
    }
    let tr = jxx + jyy;
    if tr <= 0.0 {
        return (0.0, 0.0);
    }
    let coh = (((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt() / tr) as f32;
    ((0.5 * (2.0 * jxy).atan2(jxx - jyy)) as f32, coh)
}

// ---------------------------------------------------------------- zoom

/// How a zoomed region maps back to the base image.
struct View {
    img: Gray,
    /// Output→input map of the rotation (None when not rotated).
    rot: Option<[f64; 6]>,
    scale: f64,     // enlargement applied to the crop
    off: (f64, f64), // crop origin in source coordinates
    k: f64,         // source pixels per base pixel
}

impl View {
    fn to_base(&self, p: [i32; 2]) -> [i32; 2] {
        let (mut x, mut y) = (p[0] as f64, p[1] as f64);
        if let Some(m) = self.rot {
            (x, y) = (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]);
        }
        x = (x / self.scale + self.off.0) / self.k;
        y = (y / self.scale + self.off.1) / self.k;
        [x.round() as i32, y.round() as i32]
    }

    fn place(&self, mut f: Found) -> Found {
        for p in f.position.iter_mut() {
            *p = self.to_base(*p);
        }
        f
    }
}

fn view(base: &Gray, src: &Gray, b: Box4) -> View {
    let k = src.w as f64 / base.w as f64;
    let c = |v: usize, lim: usize| ((v as f64 * k).round() as usize).min(lim);
    let (l, t, r, bt) = (c(b[0], src.w), c(b[1], src.h), c(b[2], src.w), c(b[3], src.h));
    let crop = src.crop(l, t, r.max(l + 1), bt.max(t + 1));
    // Enlarge small crops (thin bars need ~3 px per module), shrink huge ones.
    let longest = crop.w.max(crop.h) as f64;
    let scale = (1000.0 / longest).clamp(0.6, 4.0);
    let crop = if (scale - 1.0).abs() < 0.05 {
        crop
    } else {
        resize(&crop, ((crop.w as f64 * scale).round() as usize).max(1), ((crop.h as f64 * scale).round() as usize).max(1), Filter::Lanczos)
    };
    let scale = if (scale - 1.0).abs() < 0.05 { 1.0 } else { scale };
    // Stripes (1-D barcodes): turn them so the bars stand upright.
    let (theta, coh) = orientation(&crop);
    let mut deg = theta.to_degrees() as f64;
    if deg > 90.0 {
        deg -= 180.0;
    } else if deg <= -90.0 {
        deg += 180.0;
    }
    let (img, rot) = if coh > 0.45 && deg.abs() > 3.0 {
        let (m, _, _) = rotate_matrix(crop.w, crop.h, deg);
        (rotate(&crop, deg, 255), Some(m))
    } else {
        (crop, None)
    };
    View { img, rot, scale, off: (l as f64, t as f64), k }
}

static DUMP_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn dump(v: &View) {
    if let Ok(dir) = std::env::var("HARD_DUMP") {
        let n = DUMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut out = format!("P5\n{} {}\n255\n", v.img.w, v.img.h).into_bytes();
        out.extend_from_slice(&v.img.px);
        let _ = std::fs::write(format!("{dir}/region{n:03}.pgm"), out);
    }
}

struct Region {
    v: View,
    flat: std::sync::OnceLock<Gray>,
}

impl Region {
    fn flat(&self) -> &Gray {
        self.flat.get_or_init(|| flatten(&self.v.img, (self.v.img.w.max(self.v.img.h) / 24).max(4)))
    }

    /// Step `i` of the ladder, cheapest first. Every read is confirmed.
    fn step(&self, i: usize, deadline: Option<Instant>) -> Option<Vec<Found>> {
        let img = &self.v.img;
        let ok = |g: &Gray, r: Option<Vec<Found>>| r.and_then(|r| confirm(g, r));
        let r = match i {
            0 => ok(img, read(img)),
            1 => ok(img, read_gh(img)),
            2 => ok(self.flat(), read(self.flat())),
            3 => ok(self.flat(), read_gh(self.flat())),
            4 => {
                let g = unsharp_mask(img, 2.0, 200, 2);
                ok(&g, read(&g))
            }
            5 => {
                let g = box_blur(img, 1.0, 2);
                ok(&g, read_gh(&g))
            }
            6 => {
                let g = unsharp_mask(self.flat(), 1.5, 150, 2);
                ok(&g, read(&g))
            }
            // The deblur pass has its own two-restoration confirmation.
            7 => crate::profile::decode_blurred(img, &read, deadline),
            8 => crate::profile::decode_blurred(self.flat(), &read, deadline),
            _ => None,
        }?;
        Some(r.into_iter().map(|f| self.v.place(f)).collect())
    }
}

const STEPS: usize = 9;
/// Steps run across all regions before the next group starts, so one
/// unpromising region cannot use up the time before cheap steps reach the rest.
const PHASES: [std::ops::Range<usize>; 3] = [0..2, 2..4, 4..STEPS];

/// Zooms into each region (best first): cheap steps on every region, then
/// the costlier ones.
pub fn zoom(base: &Gray, full: Option<&Gray>, boxes: &[Box4], deadline: Option<Instant>) -> Option<Vec<Found>> {
    let src = full.unwrap_or(base);
    let regions: Vec<Region> = boxes
        .par_iter()
        .map(|&b| {
            let v = view(base, src, b);
            dump(&v);
            Region { v, flat: std::sync::OnceLock::new() }
        })
        .collect();
    for phase in PHASES {
        let jobs: Vec<(usize, usize)> = (0..regions.len()).flat_map(|r| phase.clone().map(move |s| (r, s))).collect();
        let hit = jobs.par_iter().with_max_len(1).find_map_first(|&(r, s)| {
            if expired(deadline) { None } else { regions[r].step(s, deadline) }
        });
        if hit.is_some() || expired(deadline) {
            return hit;
        }
    }
    None
}
