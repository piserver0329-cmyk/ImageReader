//! Barcode region detection (port of `locate_barcode` / `_run_bounds`).

use crate::imaging::{Filter, Gray, box_blur, resize};
use rayon::prelude::*;

/// Longest contiguous run where `score > frac * max(score)`, as a half-open range.
fn run_bounds(score: &[u64], frac: f64) -> (usize, usize) {
    let max = score.iter().copied().max().unwrap_or(0);
    if max == 0 {
        return (0, score.len());
    }
    let thr = max as f64 * frac;
    let mut best = (0usize, 0usize);
    let mut cur: Option<usize> = None;
    for (i, &v) in score.iter().enumerate() {
        let good = v as f64 > thr;
        match (good, cur) {
            (true, None) => cur = Some(i),
            (false, Some(c)) => {
                if i - c > best.1 - best.0 {
                    best = (c, i);
                }
                cur = None;
            }
            _ => {}
        }
    }
    if let Some(c) = cur {
        if score.len() - c > best.1 - best.0 {
            best = (c, score.len());
        }
    }
    best
}

/// Padded `(left, top, right, bottom)` box around the striped region, in
/// full-image coordinates, or `None`.
pub fn locate_barcode(im: &Gray, detect_width: usize) -> Option<(usize, usize, usize, usize)> {
    let (w_full, h_full) = (im.w, im.h);
    let scale = if w_full > detect_width { detect_width as f64 / w_full as f64 } else { 1.0 };
    let small_owned;
    let small = if scale == 1.0 {
        im
    } else {
        let sw = (w_full as f64 * scale).round_ties_even() as usize;
        let sh = (h_full as f64 * scale).round_ties_even() as usize;
        small_owned = resize(im, sw, sh, Filter::Bilinear);
        &small_owned
    };
    let (w, h) = (small.w, small.h);
    if w == 0 || h == 0 {
        return None;
    }

    // |gx - gy| with numpy's diff(..., append=last) semantics (zero at the far edge).
    let mut grad = vec![0u8; w * h];
    grad.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let row = small.row(y);
        let next = if y + 1 < h { small.row(y + 1) } else { row };
        for x in 0..w {
            let a = row[x] as i16;
            let gx = if x + 1 < w { (row[x + 1] as i16 - a).abs() } else { 0 };
            let gy = (next[x] as i16 - a).abs();
            out[x] = (gx - gy).unsigned_abs() as u8;
        }
    });
    let grad = Gray::new(w, h, grad);

    // Smooth so bar clusters merge into a blob.
    let g = box_blur(&grad, (w / 40).max(4) as f32, 1);

    let n = g.px.len() as f64;
    let (sum, sumsq) = g
        .px
        .par_chunks(1 << 15)
        .map(|c| c.iter().fold((0u64, 0u64), |(s, q), &p| (s + p as u64, q + (p as u64) * (p as u64))))
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let mean = sum as f64 / n;
    let var = (sumsq as f64 / n - mean * mean).max(0.0);
    let thr = (mean + var.sqrt()) as f32;

    let mut rows = vec![0u64; h];
    let cols = g
        .px
        .par_chunks(w)
        .zip(rows.par_iter_mut())
        .fold(
            || vec![0u64; w],
            |mut cols, (line, rsum)| {
                let mut c = 0u64;
                for (x, &p) in line.iter().enumerate() {
                    if p as f32 > thr {
                        cols[x] += 1;
                        c += 1;
                    }
                }
                *rsum = c;
                cols
            },
        )
        .reduce(
            || vec![0u64; w],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    let total: u64 = rows.iter().sum();
    if total < 50 {
        return None;
    }

    let row_b = run_bounds(&rows, 0.35);
    let col_b = run_bounds(&cols, 0.35);

    let pad_x = ((col_b.1 - col_b.0) as f64 * 0.25) as i64 + 20;
    let pad_y = ((row_b.1 - row_b.0) as f64 * 0.35) as i64 + 20;

    let left = (((col_b.0 as i64 - pad_x) as f64 / scale) as i64).max(0);
    let right = (((col_b.1 as i64 + pad_x) as f64 / scale) as i64).min(w_full as i64);
    let top = (((row_b.0 as i64 - pad_y) as f64 / scale) as i64).max(0);
    let bottom = (((row_b.1 as i64 + pad_y) as f64 / scale) as i64).min(h_full as i64);

    if right - left < 40 || bottom - top < 20 {
        return None;
    }
    Some((left as usize, top as usize, right as usize, bottom as usize))
}
