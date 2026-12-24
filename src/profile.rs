//! Blur-tolerant reading of 1-D barcodes.
//!
//! Ordinary decoders scan single rows of pixels, which in a blurry, noisy
//! photo are smeared and grainy. This stage instead:
//!   1. finds the bar angle (structure tensor) and samples the image along it,
//!      averaging many rows into one clean 1-D intensity profile (this cancels
//!      sensor noise and streaks),
//!   2. deblurs that profile with Richardson-Lucy deconvolution at several
//!      assumed blur widths (restoring thin bars that blur merged),
//!   3. redraws each restored profile as a crisp synthetic barcode image and
//!      hands it to the normal decoder.
//!
//! Everything after step 1 works on a 1-D signal, so it stays cheap even on
//! very small CPUs.

use crate::decode::Found;
use crate::imaging::{Filter, Gray, resize};

/// Formats that carry a check digit: one read is trusted. Others (Code 39,
/// ITF, Codabar) must be confirmed by two different restorations.
fn has_checksum(format: &str) -> bool {
    ["EAN13", "EAN8", "UPCA", "UPCE", "Code128", "Code93"]
        .iter()
        .any(|f| format == format!("BarcodeFormat.{f}"))
}

#[inline]
fn sample(img: &Gray, x: f32, y: f32) -> Option<f32> {
    if x < 0.0 || y < 0.0 || x > (img.w - 1) as f32 || y > (img.h - 1) as f32 {
        return None;
    }
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx: usize, yy: usize| img.px[yy * img.w + xx] as f32;
    let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
    let bot = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
    Some(top * (1.0 - fy) + bot * fy)
}

/// Dominant gradient direction in radians (bars run perpendicular to it).
fn gradient_angle(img: &Gray) -> f32 {
    let (mut jxx, mut jyy, mut jxy) = (0f64, 0f64, 0f64);
    for y in 1..img.h.saturating_sub(1) {
        for x in 1..img.w.saturating_sub(1) {
            let p = |xx: usize, yy: usize| img.px[yy * img.w + xx] as f64;
            let gx = p(x + 1, y) - p(x - 1, y);
            let gy = p(x, y + 1) - p(x, y - 1);
            jxx += gx * gx;
            jyy += gy * gy;
            jxy += gx * gy;
        }
    }
    (0.5 * (2.0 * jxy).atan2(jxx - jyy)) as f32
}

/// Profile across the bars at angle `theta`, averaged over the band of
/// strips that actually contain bars. Returns (profile, u0, v0, v1, contrast) where u0
/// is the u coordinate of profile[0] and [v0, v1] the band used.
fn extract(img: &Gray, theta: f32) -> Option<(Vec<f32>, f32, f32, f32, f32)> {
    let (eu, ev) = ((theta.cos(), theta.sin()), (-theta.sin(), theta.cos()));
    let (cx, cy) = (img.w as f32 / 2.0, img.h as f32 / 2.0);
    let ext = |d: (f32, f32)| (d.0.abs() * img.w as f32 + d.1.abs() * img.h as f32) / 2.0;
    let (umax, vmax) = (ext(eu), ext(ev));
    let nu = (2.0 * umax) as usize;
    if nu < 32 {
        return None;
    }
    const STRIPS: usize = 12;
    let vstep = (2.0 * vmax / 480.0).max(1.0);
    let strip_h = 2.0 * vmax / STRIPS as f32;
    let mut strips = vec![vec![0f32; nu]; STRIPS];
    let mut counts = vec![vec![0u32; nu]; STRIPS];
    let mut v = -vmax;
    while v < vmax {
        let s = (((v + vmax) / strip_h) as usize).min(STRIPS - 1);
        for (i, (acc, cnt)) in strips[s].iter_mut().zip(counts[s].iter_mut()).enumerate() {
            let u = -umax + i as f32;
            if let Some(val) = sample(img, cx + u * eu.0 + v * ev.0, cy + u * eu.1 + v * ev.1) {
                *acc += val;
                *cnt += 1;
            }
        }
        v += vstep;
    }
    // Normalise strips and score each by contrast (std over well-covered samples).
    let mut score = vec![0f32; STRIPS];
    for s in 0..STRIPS {
        let vals: Vec<f32> = strips[s]
            .iter()
            .zip(&counts[s])
            .filter(|(_, c)| **c > 0)
            .map(|(a, c)| a / *c as f32)
            .collect();
        if vals.len() > nu / 3 {
            let m = vals.iter().sum::<f32>() / vals.len() as f32;
            score[s] = (vals.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / vals.len() as f32).sqrt();
        }
    }
    let best = (0..STRIPS).max_by(|&a, &b| score[a].total_cmp(&score[b]))?;
    if score[best] <= 1.0 {
        return None;
    }
    let (mut lo, mut hi) = (best, best);
    while lo > 0 && score[lo - 1] > 0.6 * score[best] {
        lo -= 1;
    }
    while hi + 1 < STRIPS && score[hi + 1] > 0.6 * score[best] {
        hi += 1;
    }
    let mut prof = vec![0f32; nu];
    let mut cnt = vec![0u32; nu];
    for s in lo..=hi {
        for i in 0..nu {
            prof[i] += strips[s][i];
            cnt[i] += counts[s][i];
        }
    }
    // Columns with no coverage take the nearest covered value.
    let mut last = None;
    for i in 0..nu {
        if cnt[i] > 0 {
            prof[i] /= cnt[i] as f32;
            last = Some(prof[i]);
        } else if let Some(l) = last {
            prof[i] = l;
        }
    }
    let first = (0..nu).find(|&i| cnt[i] > 0)?;
    for i in 0..first {
        prof[i] = prof[first];
    }
    let v0 = -vmax + lo as f32 * strip_h;
    let v1 = -vmax + (hi + 1) as f32 * strip_h;
    Some((prof, -umax, v0, v1, score[best]))
}

/// One box-filter pass (edge values extended), O(n) for any width.
fn box_pass(x: &[f32], r: usize) -> Vec<f32> {
    let n = x.len();
    let at = |i: isize| x[i.clamp(0, n as isize - 1) as usize];
    let mut acc: f32 = (-(r as isize)..=r as isize).map(at).sum();
    let norm = 1.0 / (2 * r + 1) as f32;
    let mut out = vec![0f32; n];
    for i in 0..n as isize {
        out[i as usize] = acc * norm;
        acc += at(i + r as isize + 1) - at(i - r as isize);
    }
    out
}

/// Gaussian blur approximated by three box passes: cost independent of sigma.
fn gauss(x: &[f32], sigma: f32) -> Vec<f32> {
    let r = (((12.0 * sigma * sigma / 3.0 + 1.0).sqrt() - 1.0) / 2.0).round().max(1.0) as usize;
    box_pass(&box_pass(&box_pass(x, r), r), r)
}

/// Richardson-Lucy deconvolution with a Gaussian blur of width `sigma`.
fn richardson_lucy(y: &[f32], sigma: f32, iters: usize) -> Vec<f32> {
    let mut x = y.to_vec();
    for _ in 0..iters {
        let est = gauss(&x, sigma);
        let ratio: Vec<f32> = y.iter().zip(&est).map(|(a, b)| a / b.max(1e-4)).collect();
        let corr = gauss(&ratio, sigma); // symmetric kernel: K^T = K
        for (xi, c) in x.iter_mut().zip(corr) {
            *xi = (*xi * c).clamp(1e-4, 4.0);
        }
    }
    x
}

/// Renders a profile (0 = black, 1 = white) as a synthetic barcode image
/// with white quiet zones.
fn render(p: &[f32], scale: usize) -> Gray {
    let pad = (p.len() * scale / 8).max(40);
    let w = p.len() * scale + 2 * pad;
    const H: usize = 48;
    let mut row = vec![255u8; w];
    for (i, v) in p.iter().enumerate() {
        let g = (v.clamp(0.0, 1.0) * 255.0) as u8;
        row[pad + i * scale..pad + (i + 1) * scale].fill(g);
    }
    Gray::new(w, H, row.repeat(H))
}

/// Tries to read a blurry 1-D barcode in `img` (ideally an auto-crop).
pub fn decode_blurred(
    img: &Gray,
    read: &dyn Fn(&Gray) -> Option<Vec<Found>>,
    deadline: Option<std::time::Instant>,
) -> Option<Vec<Found>> {
    if img.w < 32 || img.h < 16 {
        return None;
    }
    // Angle from a small copy; everything else at full resolution.
    let s = (512.0 / img.w.max(img.h) as f32).min(1.0);
    let small_owned;
    let small = if s < 1.0 {
        small_owned = resize(img, (img.w as f32 * s) as usize, (img.h as f32 * s) as usize, Filter::Bilinear);
        &small_owned
    } else {
        img
    };
    // Coarse angle from the structure tensor, then refine on the small copy by
    // keeping the angle whose averaged profile has the most contrast
    // (a wrong angle smears neighbouring bars together).
    let mut theta = gradient_angle(small);
    for step in [2.0f32, 0.7, 0.25] {
        let mut best = (extract(small, theta).map_or(0.0, |e| e.4), theta);
        for k in [-3.0f32, -2.0, -1.0, 1.0, 2.0, 3.0] {
            let t = theta + (k * step).to_radians();
            if let Some(e) = extract(small, t) {
                if e.4 > best.0 {
                    best = (e.4, t);
                }
            }
        }
        theta = best.1;
    }
    let (raw, u0, v0, v1, _) = extract(img, theta)?;

    // Barcode extent: the longest stretch with strong bar contrast (small gaps
    // bridged). Background outside it would otherwise become fake bars.
    let n = raw.len();
    let grad: Vec<f32> = (0..n).map(|i| (raw[(i + 1).min(n - 1)] - raw[i.saturating_sub(1)]).abs()).collect();
    let win = (n / 60).max(15);
    let gs = box_pass(&grad, win / 2);
    let gmax = gs.iter().cloned().fold(0.0, f32::max);
    if gmax <= 0.0 {
        return None;
    }
    let good: Vec<bool> = gs.iter().map(|&g| g > 0.3 * gmax).collect();
    let max_gap = n / 25;
    let (mut best, mut start, mut last_good) = ((0usize, 0usize), None::<usize>, 0usize);
    for i in 0..n {
        if good[i] {
            if start.is_none() || i - last_good > max_gap {
                start = Some(i);
            }
            last_good = i;
            let st = start.unwrap();
            if i - st > best.1 - best.0 {
                best = (st, i);
            }
        }
    }
    let (x0, x1) = best;
    let width = x1 - x0 + 1;
    if width < 40 {
        return None;
    }
    let margin = width / 12 + 8;
    let (a, b) = (x0.saturating_sub(margin), (x1 + margin).min(n - 1));
    // Indices (relative to a) outside the bars: forced to white quiet zone.
    let (q0, q1) = (x0 - a, x1 - a);
    let quiet = |v: &mut Vec<f32>| {
        for (i, x) in v.iter_mut().enumerate() {
            if i < q0.saturating_sub(win / 2) || i > q1 + win / 2 {
                *x = 1.0;
            }
        }
    };

    // Normalise to 0..1 with robust black/white levels from the barcode area.
    let mut sorted: Vec<f32> = raw[x0..=x1].to_vec();
    sorted.sort_by(|p, q| p.total_cmp(q));
    let lo = sorted[sorted.len() / 50];
    let hi = sorted[sorted.len() - 1 - sorted.len() / 50];
    if hi - lo < 4.0 {
        return None;
    }
    let p: Vec<f32> = raw[a..=b].iter().map(|v| ((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 0.95 + 0.05).collect();

    // Barcodes have ~60-200 modules; blur is typically 0.5-1.8 modules wide.
    let (m_small, m_big) = (width as f32 / 200.0, width as f32 / 60.0);
    let mut sigmas = Vec::new();
    let mut sg = (0.4 * m_small).max(0.8);
    while sg <= 2.0 * m_big {
        sigmas.push(sg);
        sg *= 1.2;
    }
    // zxing's 1-D readers are sensitive to bar width in pixels: try each
    // restoration at several widths (2x first: it works most often).
    let base_scale = (900 / p.len().max(1)).max(1);
    let scales = [2 * base_scale, base_scale, 3 * base_scale];

    let mut p = p;
    quiet(&mut p);
    let mut candidates: Vec<Vec<f32>> = vec![p.clone()];
    for &sg in &sigmas {
        // Deblur with long white margins around the profile: the edge bars
        // (start/stop patterns) only restore properly when the deconvolution
        // sees genuine white beyond them.
        let pad = ((30.0 * sg) as usize).max(200);
        let mut q = vec![1.0f32; pad];
        q.extend_from_slice(&p);
        q.extend(std::iter::repeat_n(1.0f32, pad));
        let d = richardson_lucy(&q, sg, 60);
        // Robust black/white levels from the bar area (a single overshoot
        // peak must not turn the white quiet zones grey).
        let bars = &d[pad + q0..=pad + q1];
        let mut s: Vec<f32> = bars.to_vec();
        s.sort_by(|x, y| x.total_cmp(y));
        let (lo, hi) = (s[s.len() * 3 / 100], s[s.len() * 97 / 100]);
        if hi - lo <= 1e-4 {
            continue;
        }
        let mut c: Vec<f32> = d[pad..pad + p.len()].iter().map(|v| ((v - lo) / (hi - lo)).clamp(0.0, 1.0)).collect();
        quiet(&mut c);
        // Crisp black/white version first: zxing's 1-D readers decode hard
        // edges far more reliably than the restored grey levels.
        candidates.push(c.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect());
        candidates.push(c);
    }

    let dump = std::env::var("DEBLUR_DUMP").ok();
    tracing::debug!(theta = theta.to_degrees(), width, n_sigmas = sigmas.len(), x0, x1, "deblur profile");
    // (result key, candidate index) of reads that still need a second opinion
    let mut unconfirmed: Vec<(String, usize)> = Vec::new();
    for &scale in &scales {
        for (ci, c) in candidates.iter().enumerate() {
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return None;
            }
            let synth = render(c, scale);
            if let Some(dir) = &dump {
                let mut f = format!("P5\n{} {}\n255\n", synth.w, synth.h).into_bytes();
                f.extend_from_slice(&synth.px);
                let _ = std::fs::write(format!("{dir}/cand{ci:02}_s{scale}.pgm"), f);
            }
            let Some(found) = read(&synth) else { continue };
            let Some(f) = found.into_iter().next() else { continue };
            let key = format!("{}\u{0}{}", f.format, f.text);
            // No check digit: trust it only when a *different* restoration agrees.
            if has_checksum(&f.format) || unconfirmed.iter().any(|(k, i)| *k == key && *i != ci) {
                return Some(vec![place(f, theta, img, u0, a, b, v0, v1)]);
            }
            unconfirmed.push((key, ci));
        }
    }
    None
}

/// Replaces the synthetic-image position with the barcode's corners in `img`.
#[allow(clippy::too_many_arguments)]
fn place(mut f: Found, theta: f32, img: &Gray, u0: f32, a: usize, b: usize, v0: f32, v1: f32) -> Found {
    let (eu, ev) = ((theta.cos(), theta.sin()), (-theta.sin(), theta.cos()));
    let (cx, cy) = (img.w as f32 / 2.0, img.h as f32 / 2.0);
    let pt = |u: f32, v: f32| [(cx + u * eu.0 + v * ev.0).round() as i32, (cy + u * eu.1 + v * ev.1).round() as i32];
    let (ua, ub) = (u0 + a as f32, u0 + b as f32);
    f.position = [pt(ua, v0), pt(ub, v0), pt(ub, v1), pt(ua, v1)];
    f.orientation = theta.to_degrees().round() as i32;
    f
}
