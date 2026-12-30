//! 8-bit grayscale image primitives.
//!
//! Every operation here reproduces the matching Pillow operation used by the
//! original Python service (same rounding, edge handling and fixed-point
//! arithmetic), but runs multi-threaded with rayon and avoids extra copies.

use fast_image_resize::{self as fir, images::Image as FirImage, images::ImageRef as FirImageRef};
use rayon::prelude::*;

/// Rows per rayon task for row-parallel loops.
const ROW_BAND: usize = 32;

#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Gray {
    pub fn new(w: usize, h: usize, px: Vec<u8>) -> Self {
        debug_assert_eq!(px.len(), w * h);
        Self { w, h, px }
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        &self.px[y * self.w..(y + 1) * self.w]
    }

    /// `Image.crop((left, top, right, bottom))` for an in-bounds box.
    pub fn crop(&self, left: usize, top: usize, right: usize, bottom: usize) -> Gray {
        let (cw, ch) = (right - left, bottom - top);
        let mut px = vec![0u8; cw * ch];
        px.par_chunks_mut(cw.max(1))
            .enumerate()
            .for_each(|(y, out)| out.copy_from_slice(&self.row(top + y)[left..right]));
        Gray::new(cw, ch, px)
    }
}

// ---------------------------------------------------------------- color -> L

/// Pillow's `convert("L")` for RGB(A) data: ITU-R 601-2 luma in 16.16 fixed point.
pub fn rgb_to_l(src: &[u8], channels: usize, w: usize, h: usize) -> Gray {
    let mut px = vec![0u8; w * h];
    const CHUNK: usize = 1 << 15;
    px.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK * channels))
        .for_each(|(out, inp)| {
            for (o, p) in out.iter_mut().zip(inp.chunks_exact(channels)) {
                let v = p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000;
                *o = (v >> 16) as u8;
            }
        });
    Gray::new(w, h, px)
}

// ---------------------------------------------------------------- resize

#[derive(Clone, Copy)]
pub enum Filter {
    Bilinear,
    Lanczos,
}

/// Pillow-compatible convolution resize (SIMD + multi-threaded).
pub fn resize(src: &Gray, nw: usize, nh: usize, filter: Filter) -> Gray {
    let (nw, nh) = (nw.max(1), nh.max(1));
    if nw == src.w && nh == src.h {
        return src.clone();
    }
    let s = FirImageRef::new(src.w as u32, src.h as u32, &src.px, fir::PixelType::U8)
        .expect("valid source image");
    let mut d = FirImage::new(nw as u32, nh as u32, fir::PixelType::U8);
    let ft = match filter {
        Filter::Bilinear => fir::FilterType::Bilinear,
        Filter::Lanczos => fir::FilterType::Lanczos3,
    };
    let opts = fir::ResizeOptions::new().resize_alg(fir::ResizeAlg::Convolution(ft));
    fir::Resizer::new().resize(&s, &mut d, &opts).expect("resize");
    Gray::new(nw, nh, d.into_vec())
}

// ---------------------------------------------------------------- box blur

/// Fixed-point weights exactly as Pillow's `ImagingHorizontalBoxBlur` computes them.
#[derive(Clone, Copy)]
struct BoxKernel {
    r: usize,
    ww: u32,
    fw: u32,
}

impl BoxKernel {
    fn new(radius: f32) -> Self {
        let r = radius as usize;
        // C: (UINT32)(1 << 24) / (floatRadius * 2 + 1) evaluated in float, truncated.
        let ww = ((1u32 << 24) as f32 / (radius * 2.0 + 1.0)) as u32;
        let fw = ((1u32 << 24).wrapping_sub((r as u32 * 2 + 1).wrapping_mul(ww))) / 2;
        Self { r, ww, fw }
    }

    #[inline(always)]
    fn save(&self, acc: u32, far: u32) -> u8 {
        let bulk = acc.wrapping_mul(self.ww).wrapping_add(far.wrapping_mul(self.fw));
        (bulk.wrapping_add(1 << 23) >> 24) as u8
    }
}

/// One horizontal pass over a line, edge pixels replicated.
fn blur_line(out: &mut [u8], inp: &[u8], k: BoxKernel) {
    let n = inp.len();
    if n == 0 {
        return;
    }
    let last = n - 1;
    let r = k.r;
    let cl = |i: isize| -> usize { i.clamp(0, last as isize) as usize };
    let mut acc: u32 = 0;
    for i in -(r as isize)..=(r as isize) {
        acc += inp[cl(i)] as u32;
    }
    // Interior fast path bounds: x - r - 1 >= 0 and x + r + 1 <= last.
    let lo = (r + 1).min(n);
    let hi = n.saturating_sub(r + 1).max(lo);
    for x in 0..lo {
        let xi = x as isize;
        let far = inp[cl(xi - r as isize - 1)] as u32 + inp[cl(xi + r as isize + 1)] as u32;
        out[x] = k.save(acc, far);
        acc = acc + inp[cl(xi + r as isize + 1)] as u32 - inp[cl(xi - r as isize)] as u32;
    }
    for x in lo..hi {
        let far = inp[x - r - 1] as u32 + inp[x + r + 1] as u32;
        out[x] = k.save(acc, far);
        acc = acc + inp[x + r + 1] as u32 - inp[x - r] as u32;
    }
    for x in hi..n {
        let xi = x as isize;
        let far = inp[cl(xi - r as isize - 1)] as u32 + inp[cl(xi + r as isize + 1)] as u32;
        out[x] = k.save(acc, far);
        acc = acc + inp[cl(xi + r as isize + 1)] as u32 - inp[cl(xi - r as isize)] as u32;
    }
}

/// One vertical pass: the same kernel slid down columns, vectorized across the row
/// and parallel over horizontal bands.
fn blur_vertical(src: &Gray, k: BoxKernel) -> Gray {
    let (w, h) = (src.w, src.h);
    let mut out = vec![0u8; w * h];
    if w == 0 || h == 0 {
        return Gray::new(w, h, out);
    }
    let last = (h - 1) as isize;
    let r = k.r as isize;
    let row = |y: isize| src.row(y.clamp(0, last) as usize);
    out.par_chunks_mut(w * ROW_BAND).enumerate().for_each(|(band, dst)| {
        let y0 = (band * ROW_BAND) as isize;
        let mut acc = vec![0u32; w];
        for yy in y0 - r..=y0 + r {
            for (a, &p) in acc.iter_mut().zip(row(yy)) {
                *a += p as u32;
            }
        }
        for (i, line) in dst.chunks_exact_mut(w).enumerate() {
            let y = y0 + i as isize;
            let (up, down) = (row(y - r - 1), row(y + r + 1));
            for x in 0..w {
                line[x] = k.save(acc[x], up[x] as u32 + down[x] as u32);
            }
            let (add, sub) = (row(y + r + 1), row(y - r));
            for x in 0..w {
                acc[x] = acc[x] + add[x] as u32 - sub[x] as u32;
            }
        }
    });
    Gray::new(w, h, out)
}

/// Pillow's `ImagingBoxBlur(radius, radius, passes)`: all horizontal passes,
/// then all vertical passes.
pub fn box_blur(src: &Gray, radius: f32, passes: usize) -> Gray {
    if radius == 0.0 || src.w == 0 || src.h == 0 {
        return src.clone();
    }
    let k = BoxKernel::new(radius);
    let w = src.w;
    let mut px = vec![0u8; src.px.len()];
    px.par_chunks_mut(w * ROW_BAND)
        .zip(src.px.par_chunks(w * ROW_BAND))
        .for_each(|(out, inp)| {
            let mut tmp = vec![0u8; w];
            for (o, i) in out.chunks_exact_mut(w).zip(inp.chunks_exact(w)) {
                blur_line(o, i, k);
                for _ in 1..passes {
                    tmp.copy_from_slice(o);
                    blur_line(o, &tmp, k);
                }
            }
        });
    let mut img = Gray::new(src.w, src.h, px);
    for _ in 0..passes {
        img = blur_vertical(&img, k);
    }
    img
}

/// Pillow's `_gaussian_blur_radius` (extended box blur approximation).
fn gaussian_box_radius(radius: f32, passes: usize) -> f32 {
    let sigma2 = radius * radius / passes as f32;
    let big_l = (12.0 * sigma2 + 1.0).sqrt();
    let l = ((big_l - 1.0) / 2.0).floor();
    let mut a = (2.0 * l + 1.0) * (l * (l + 1.0) - 3.0 * sigma2);
    a /= 6.0 * (sigma2 - (l + 1.0) * (l + 1.0));
    l + a
}

/// `ImageFilter.UnsharpMask(radius, percent, threshold)`.
pub fn unsharp_mask(src: &Gray, radius: f32, percent: i32, threshold: i32) -> Gray {
    let mut out = box_blur(src, gaussian_box_radius(radius, 3), 3);
    out.px
        .par_chunks_mut(1 << 15)
        .zip(src.px.par_chunks(1 << 15))
        .for_each(|(o, i)| {
            for (b, &s) in o.iter_mut().zip(i) {
                let diff = s as i32 - *b as i32;
                *b = if diff.abs() > threshold {
                    (s as i32 + diff * percent / 100).clamp(0, 255) as u8
                } else {
                    s
                };
            }
        });
    out
}

// ---------------------------------------------------------------- autocontrast

pub fn histogram(img: &Gray) -> [u64; 256] {
    img.px
        .par_chunks(1 << 16)
        .fold(
            || [0u64; 256],
            |mut h, c| {
                for &p in c {
                    h[p as usize] += 1;
                }
                h
            },
        )
        .reduce(
            || [0u64; 256],
            |mut a, b| {
                for i in 0..256 {
                    a[i] += b[i];
                }
                a
            },
        )
}

/// `ImageOps.autocontrast(img, cutoff=cutoff)`.
pub fn autocontrast(src: &Gray, cutoff: u64) -> Gray {
    let mut h = histogram(src);
    let n: u64 = h.iter().sum();
    if cutoff > 0 {
        let mut cut = n * cutoff / 100;
        for lo in 0..256 {
            if cut > h[lo] {
                cut -= h[lo];
                h[lo] = 0;
            } else {
                h[lo] -= cut;
                cut = 0;
            }
            if cut == 0 {
                break;
            }
        }
        let mut cut = n * cutoff / 100;
        for hi in (0..256).rev() {
            if cut > h[hi] {
                cut -= h[hi];
                h[hi] = 0;
            } else {
                h[hi] -= cut;
                cut = 0;
            }
            if cut == 0 {
                break;
            }
        }
    }
    let lo = (0..256).find(|&i| h[i] != 0).unwrap_or(255);
    let hi = (0..256).rev().find(|&i| h[i] != 0).unwrap_or(0);
    let mut lut = [0u8; 256];
    if hi <= lo {
        return src.clone();
    }
    let scale = 255.0 / (hi - lo) as f64;
    let offset = -(lo as f64) * scale;
    for (ix, v) in lut.iter_mut().enumerate() {
        *v = ((ix as f64 * scale + offset) as i64).clamp(0, 255) as u8;
    }
    let mut px = vec![0u8; src.px.len()];
    px.par_chunks_mut(1 << 16)
        .zip(src.px.par_chunks(1 << 16))
        .for_each(|(o, i)| {
            for (d, &s) in o.iter_mut().zip(i) {
                *d = lut[s as usize];
            }
        });
    Gray::new(src.w, src.h, px)
}

// ---------------------------------------------------------------- rotation

const TILE: usize = 64;

/// `Image.transpose(ROTATE_90)` (counter-clockwise), cache-blocked.
pub fn rotate90(src: &Gray) -> Gray {
    let (w, h) = (src.w, src.h);
    let (nw, nh) = (h, w);
    let mut px = vec![0u8; w * h];
    // out[yo][xo] = in[xo][w - 1 - yo]
    px.par_chunks_mut(nw * TILE).enumerate().for_each(|(band, dst)| {
        let yo0 = band * TILE;
        let rows = dst.len() / nw;
        for xo0 in (0..nw).step_by(TILE) {
            let xo1 = (xo0 + TILE).min(nw);
            for dy in 0..rows {
                let yo = yo0 + dy;
                let xi = w - 1 - yo;
                let line = &mut dst[dy * nw..(dy + 1) * nw];
                for xo in xo0..xo1 {
                    line[xo] = src.px[xo * w + xi];
                }
            }
        }
    });
    Gray::new(nw, nh, px)
}

/// `Image.transpose(ROTATE_270)` (clockwise), cache-blocked.
pub fn rotate270(src: &Gray) -> Gray {
    let (w, h) = (src.w, src.h);
    let (nw, nh) = (h, w);
    let mut px = vec![0u8; w * h];
    // out[yo][xo] = in[h - 1 - xo][yo]
    px.par_chunks_mut(nw * TILE).enumerate().for_each(|(band, dst)| {
        let yo0 = band * TILE;
        let rows = dst.len() / nw;
        for xo0 in (0..nw).step_by(TILE) {
            let xo1 = (xo0 + TILE).min(nw);
            for dy in 0..rows {
                let yo = yo0 + dy;
                let line = &mut dst[dy * nw..(dy + 1) * nw];
                for xo in xo0..xo1 {
                    line[xo] = src.px[(h - 1 - xo) * w + yo];
                }
            }
        }
    });
    Gray::new(nw, nh, px)
}

#[inline(always)]
fn cubic(v1: f64, v2: f64, v3: f64, v4: f64, d: f64) -> f64 {
    let p1 = v2;
    let p2 = -v1 + v3;
    let p3 = 2.0 * (v1 - v2) + v3 - v4;
    let p4 = -v1 + v2 - v3 + v4;
    p1 + d * (p2 + d * (p3 + d * p4))
}

/// Pillow's `bicubic_filter8` sample at (xin, yin); the caller has checked bounds.
#[inline(always)]
fn bicubic_sample(src: &Gray, xin: f64, yin: f64) -> u8 {
    let (w, h) = (src.w as isize, src.h as isize);
    let xin = xin - 0.5;
    let yin = yin - 0.5;
    let xf = xin.floor();
    let yf = yin.floor();
    let dx = xin - xf;
    let dy = yin - yf;
    let x = xf as isize - 1;
    let y = yf as isize - 1;
    let px = &src.px;
    let v = if x >= 0 && x + 3 < w && y >= 0 && y + 3 < h {
        let mut rows = [0f64; 4];
        for (j, r) in rows.iter_mut().enumerate() {
            let o = ((y + j as isize) * w + x) as usize;
            *r = cubic(px[o] as f64, px[o + 1] as f64, px[o + 2] as f64, px[o + 3] as f64, dx);
        }
        cubic(rows[0], rows[1], rows[2], rows[3], dy)
    } else {
        let xc = |i: isize| i.clamp(0, w - 1) as usize;
        let (x0, x1, x2, x3) = (xc(x), xc(x + 1), xc(x + 2), xc(x + 3));
        let line = |yy: isize| {
            let o = yy as usize * w as usize;
            cubic(px[o + x0] as f64, px[o + x1] as f64, px[o + x2] as f64, px[o + x3] as f64, dx)
        };
        let v1 = line(y.clamp(0, h - 1));
        let v2 = if y + 1 >= 0 && y + 1 < h { line(y + 1) } else { v1 };
        let v3 = if y + 2 >= 0 && y + 2 < h { line(y + 2) } else { v2 };
        let v4 = if y + 3 >= 0 && y + 3 < h { line(y + 3) } else { v3 };
        cubic(v1, v2, v3, v4, dy)
    };
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        v as u8
    }
}

/// The output→input affine map of `rotate` (applied to pixel centres) and
/// the output size. Also maps points found in a rotated image back.
pub fn rotate_matrix(sw: usize, sh: usize, angle_deg: f64) -> ([f64; 6], usize, usize) {
    let angle = angle_deg.rem_euclid(360.0);
    let (w, h) = (sw as f64, sh as f64);
    let a = -angle.to_radians();
    let r15 = |v: f64| (v * 1e15).round() / 1e15;
    let mut m = [r15(a.cos()), r15(a.sin()), 0.0, r15(-a.sin()), r15(a.cos()), 0.0];
    let tf = |x: f64, y: f64, m: &[f64; 6]| (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]);
    let (cx, cy) = (w / 2.0, h / 2.0);
    let (t2, t5) = tf(-cx, -cy, &m);
    m[2] = t2 + cx;
    m[5] = t5 + cy;
    let (mut minx, mut maxx, mut miny, mut maxy) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (x, y) in [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)] {
        let (tx, ty) = tf(x, y, &m);
        minx = minx.min(tx);
        maxx = maxx.max(tx);
        miny = miny.min(ty);
        maxy = maxy.max(ty);
    }
    let nw = (maxx.ceil() - minx.floor()) as usize;
    let nh = (maxy.ceil() - miny.floor()) as usize;
    let (t2, t5) = tf(-(nw as f64 - w) / 2.0, -(nh as f64 - h) / 2.0, &m);
    m[2] = t2;
    m[5] = t5;
    (m, nw, nh)
}

/// `Image.rotate(angle, expand=True, fillcolor=fill, resample=BICUBIC)`.
pub fn rotate(src: &Gray, angle_deg: f64, fill: u8) -> Gray {
    let angle = angle_deg.rem_euclid(360.0);
    if angle == 0.0 {
        return src.clone();
    }
    if angle == 90.0 {
        return rotate90(src);
    }
    if angle == 270.0 {
        return rotate270(src);
    }
    if angle == 180.0 {
        let mut px = src.px.clone();
        px.reverse();
        return Gray::new(src.w, src.h, px);
    }
    let (m, nw, nh) = rotate_matrix(src.w, src.h, angle);
    let (w, h) = (src.w as f64, src.h as f64);

    let mut px = vec![fill; nw * nh];
    px.par_chunks_mut(nw.max(1) * 8).enumerate().for_each(|(band, dst)| {
        for (dy, line) in dst.chunks_exact_mut(nw).enumerate() {
            let yc = (band * 8 + dy) as f64 + 0.5;
            let bx = m[1] * yc + m[2];
            let by = m[4] * yc + m[5];
            for (x, o) in line.iter_mut().enumerate() {
                let xc = x as f64 + 0.5;
                let xin = m[0] * xc + bx;
                let yin = m[3] * xc + by;
                if xin >= 0.0 && xin < w && yin >= 0.0 && yin < h {
                    *o = bicubic_sample(src, xin, yin);
                }
            }
        }
    });
    Gray::new(nw, nh, px)
}
