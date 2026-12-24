//! Image preparation and the barcode decode search (port of `_prep`,
//! `_decode_variants` and `try_barcode`).
//!
//! The search visits exactly the same (variant, scale, angle) attempts in the
//! same order as the Python version and returns the first success, but runs
//! the attempts of each (variant, scale) group in parallel with an *ordered*
//! short-circuit (`find_map_first`), so the answer is identical to the
//! sequential one while using every core.

use std::io::Cursor;
use std::time::{Duration, Instant};

use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use rayon::prelude::*;
use zxingcpp::{BarcodeFormat, BarcodeFormats, BarcodeReader, ImageFormat, ImageView};

use crate::config::Config;
use crate::detect::locate_barcode;
use crate::imaging::{Filter, Gray, autocontrast, resize, rgb_to_l, rotate, unsharp_mask};

fn formats() -> BarcodeFormats {
    BarcodeFormat::Code39
        | BarcodeFormat::Code128
        | BarcodeFormat::Code93
        | BarcodeFormat::ITF
        | BarcodeFormat::Codabar
        | BarcodeFormat::EAN13
        | BarcodeFormat::EAN8
        | BarcodeFormat::UPCA
        | BarcodeFormat::UPCE
        | BarcodeFormat::QRCode
        | BarcodeFormat::DataMatrix
        | BarcodeFormat::PDF417
        | BarcodeFormat::Aztec
}


#[derive(Debug, Clone)]
pub struct Found {
    pub text: String,
    pub format: String,
    pub orientation: i32,
    pub position: [[i32; 2]; 4],
}

#[derive(Debug)]
pub enum DecodeError {
    NotAnImage,
    TooLarge,
    Other(String),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::NotAnImage => write!(f, "not a valid image"),
            DecodeError::TooLarge => write!(f, "image too large"),
            DecodeError::Other(s) => write!(f, "{s}"),
        }
    }
}

// ---------------------------------------------------------------- image prep

fn to_gray(img: DynamicImage) -> Gray {
    let (w, h) = (img.width() as usize, img.height() as usize);
    match img {
        DynamicImage::ImageLuma8(b) => Gray::new(w, h, b.into_raw()),
        DynamicImage::ImageLumaA8(b) => Gray::new(w, h, b.into_raw().chunks_exact(2).map(|p| p[0]).collect()),
        DynamicImage::ImageRgb8(b) => rgb_to_l(b.as_raw(), 3, w, h),
        DynamicImage::ImageRgba8(b) => rgb_to_l(b.as_raw(), 4, w, h),
        other if other.color().has_color() => rgb_to_l(other.to_rgb8().as_raw(), 3, w, h),
        other => Gray::new(w, h, other.into_luma8().into_raw()),
    }
}

fn orient(g: Gray, orientation: image::metadata::Orientation) -> Gray {
    if orientation == image::metadata::Orientation::NoTransforms {
        return g;
    }
    let buf = image::GrayImage::from_raw(g.w as u32, g.h as u32, g.px).expect("buffer size");
    let mut d = DynamicImage::ImageLuma8(buf);
    d.apply_orientation(orientation);
    let (w, h) = (d.width() as usize, d.height() as usize);
    Gray::new(w, h, d.into_luma8().into_raw())
}

/// JPEG fast path: let the decoder do the downscaling inside the IDCT
/// (1/2, 1/4 or 1/8 size), which skips most of the decoding work for large
/// phone photos. Returns `None` to fall back to the generic decoder.
fn decode_jpeg_scaled(raw: &[u8], cfg: &Config) -> Option<Result<Gray, DecodeError>> {
    use jpeg_decoder::{Decoder, PixelFormat};
    if raw.len() < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
        return None;
    }
    let mut d = Decoder::new(Cursor::new(raw));
    d.read_info().ok()?;
    let info = d.info()?;
    let (w, h) = (info.width as u64, info.height as u64);
    if w * h > 2 * cfg.max_image_pixels {
        return Some(Err(DecodeError::TooLarge));
    }
    if !matches!(info.pixel_format, PixelFormat::L8 | PixelFormat::RGB24) {
        return None; // CMYK / 12-bit: generic path
    }
    let longest = w.max(h) as f64;
    if longest > cfg.max_dimension as f64 {
        // Accept a reduced size down to 75% of the target: it is still plenty
        // for decoding and lets e.g. 4032 px photos use the 1/2 IDCT for 2048.
        let target = (cfg.max_dimension as f64 * 0.75).max(cfg.min_dimension as f64);
        let s = target / longest;
        d.scale(((w as f64 * s).ceil() as u16).max(1), ((h as f64 * s).ceil() as u16).max(1)).ok()?;
    }
    d.set_max_decoding_buffer_size(usize::MAX);
    let px = d.decode().ok()?;
    let info = d.info()?;
    let (ow, oh) = (info.width as usize, info.height as usize);
    let g = match info.pixel_format {
        PixelFormat::L8 => Gray::new(ow, oh, px),
        PixelFormat::RGB24 => rgb_to_l(&px, 3, ow, oh),
        _ => return None,
    };
    let orientation = d
        .exif_data()
        .and_then(image::metadata::Orientation::from_exif_chunk)
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    Some(Ok(orient(g, orientation)))
}

/// Any supported format via the `image` crate, oriented, as L.
fn decode_generic(raw: &[u8], cfg: &Config) -> Result<Gray, DecodeError> {
    let reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(|_| DecodeError::NotAnImage)?;
    if reader.format().is_none() {
        return Err(DecodeError::NotAnImage);
    }
    let mut decoder = reader.into_decoder().map_err(|_| DecodeError::NotAnImage)?;
    let (w, h) = decoder.dimensions();
    // Pillow raises DecompressionBombError above 2 * MAX_IMAGE_PIXELS.
    if w as u64 * h as u64 > 2 * cfg.max_image_pixels {
        return Err(DecodeError::TooLarge);
    }
    let mut limits = Limits::no_limits();
    limits.max_alloc = Some(4 << 30);
    decoder.set_limits(limits).map_err(|e| DecodeError::Other(e.to_string()))?;
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let img = DynamicImage::from_decoder(decoder).map_err(|e| match e {
        image::ImageError::Limits(_) => DecodeError::TooLarge,
        image::ImageError::Unsupported(_) => DecodeError::NotAnImage,
        e => DecodeError::Other(e.to_string()),
    })?;
    // Grayscale first (1 byte/px), then orient: both orders give the same pixels.
    Ok(orient(to_gray(img), orientation))
}

/// Decode, apply EXIF orientation, convert to L and normalise the size.
pub fn prep(raw: &[u8], cfg: &Config) -> Result<Gray, DecodeError> {
    let g = match decode_jpeg_scaled(raw, cfg) {
        Some(r) => r?,
        None => decode_generic(raw, cfg)?,
    };
    let longest = g.w.max(g.h);
    let s = if longest > cfg.max_dimension {
        cfg.max_dimension as f64 / longest as f64
    } else if longest < cfg.min_dimension && longest > 0 {
        cfg.min_dimension as f64 / longest as f64
    } else {
        return Ok(g);
    };
    let nw = (g.w as f64 * s).round_ties_even() as usize;
    let nh = (g.h as f64 * s).round_ties_even() as usize;
    Ok(resize(&g, nw, nh, Filter::Lanczos))
}

// ---------------------------------------------------------------- zxing

thread_local! {
    static READER: BarcodeReader = zxingcpp::read().formats(formats());
}

pub(crate) fn read(img: &Gray) -> Option<Vec<Found>> {
    if img.w == 0 || img.h == 0 {
        return None;
    }
    let res = READER.with(|r| {
        let iv = ImageView::from_slice(&img.px, img.w as i32, img.h as i32, ImageFormat::Lum)?;
        r.from(iv)
    });
    match res {
        Ok(v) if !v.is_empty() => Some(
            v.iter()
                .map(|b| {
                    let p = b.position();
                    Found {
                        text: b.text(),
                        format: format!("BarcodeFormat.{:?}", b.format()),
                        orientation: b.orientation(),
                        position: [
                            [p.top_left.x, p.top_left.y],
                            [p.top_right.x, p.top_right.y],
                            [p.bottom_right.x, p.bottom_right.y],
                            [p.bottom_left.x, p.bottom_left.y],
                        ],
                    }
                })
                .collect(),
        ),
        Ok(_) => None,
        Err(e) => {
            tracing::warn!("zxing read failed: {e}");
            None
        }
    }
}

// ---------------------------------------------------------------- search

/// Attempt order of the original: variants [plain, autocontrast, unsharp] ×
/// scales [1, 2, 3] × angles [unrotated, 90, 270, ±5, ±10, ±15, ±45].
const ALL_ANGLES: [i32; 11] = [0, 90, 270, 5, -5, 10, -10, 15, -15, 45, -45];

fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

#[derive(Clone, Copy)]
struct Attempt {
    img: usize, // index into the prepared image list
    angle: i32,
}

fn attempt(imgs: &[Gray], a: Attempt) -> Option<Vec<Found>> {
    let img = &imgs[a.img];
    if a.angle == 0 { read(img) } else { read(&rotate(img, a.angle as f64, 255)) }
}

/// Runs `attempts` in parallel and returns the first success *in list order*
/// (identical to a sequential scan), bounding how many run at once by memory.
fn search(imgs: &[Gray], attempts: &[Attempt], budget: usize, deadline: Option<Instant>) -> Option<Vec<Found>> {
    if attempts.is_empty() {
        return None;
    }
    let biggest = attempts.iter().map(|a| imgs[a.img].px.len()).max().unwrap_or(1);
    // A rotated copy is up to ~2× the source, plus zxing's own working buffers.
    let chunk = (budget / (biggest * 3).max(1)).max(1);
    attempts
        .chunks(chunk)
        .take_while(|_| !expired(deadline))
        .find_map(|c| {
            c.par_iter()
                .with_max_len(1)
                .find_map_first(|&a| if expired(deadline) { None } else { attempt(imgs, a) })
        })
}

fn decode_variants(img: &Gray, cfg: &Config, deadline: Option<Instant>) -> Vec<Found> {
    // The plain read (variant 0, scale 1, unrotated) was already done by the caller.
    let angles: Vec<i32> = ALL_ANGLES
        .iter()
        .copied()
        .filter(|&a| !(cfg.skip_right_angles && (a == 90 || a == 270)))
        .collect();

    // Variant images. Autocontrast whose LUT is the identity reproduces the
    // plain image exactly, so its attempts would only repeat work: skip them.
    let auto = autocontrast(img, 1);
    let auto = (auto.px != img.px).then_some(auto);
    let sharp = unsharp_mask(img, 2.0, 160, 3);

    // (variant, scale) groups in the original order, dropping upscales over the cap.
    let mut groups: Vec<(usize, usize)> = Vec::new();
    for v in 0..3 {
        if v == 1 && auto.is_none() {
            continue;
        }
        for s in 1..=3 {
            if s > 1 && cfg.max_decode_pixels > 0 && img.w * s * img.h * s > cfg.max_decode_pixels {
                continue;
            }
            groups.push((v, s));
        }
    }

    // Prepare images and attempts in batches: consecutive groups are merged
    // while their images fit in a quarter of the memory budget, so the whole
    // batch runs as one ordered parallel search (better core utilisation).
    let budget = cfg.decode_mem_budget;
    let mut i = 0;
    while i < groups.len() {
        if expired(deadline) {
            tracing::debug!("time budget used up, stopping the search");
            return Vec::new();
        }
        let mut imgs: Vec<Gray> = Vec::new();
        let mut attempts: Vec<Attempt> = Vec::new();
        let mut held = 0usize;
        while i < groups.len() {
            let (v, s) = groups[i];
            let px = img.w * s * img.h * s;
            if !imgs.is_empty() && held + px > budget / 4 {
                break;
            }
            let base = match v {
                0 => img,
                1 => auto.as_ref().expect("filtered"),
                _ => &sharp,
            };
            let big = if s == 1 { base.clone() } else { resize(base, base.w * s, base.h * s, Filter::Lanczos) };
            held += px;
            let idx = imgs.len();
            imgs.push(big);
            for &a in &angles {
                // The plain, unrotated, unscaled read already ran above.
                if !(v == 0 && s == 1 && a == 0) {
                    attempts.push(Attempt { img: idx, angle: a });
                }
            }
            i += 1;
        }
        let t0 = Instant::now();
        let hit = search(&imgs, &attempts, budget, deadline);
        tracing::debug!(images = imgs.len(), attempts = attempts.len(), ms = t0.elapsed().as_millis() as u64, "batch");
        if let Some(r) = hit {
            return r;
        }
    }
    Vec::new()
}

pub type CropBox = (usize, usize, usize, usize);

/// Returns the decoded barcodes and, when they came from the auto-crop, its box.
///
/// Order: cheap plain reads of the crop and of the whole image first (these
/// decode the vast majority of inputs in milliseconds), then the exhaustive
/// variant search on the crop, then on the whole image.
pub fn try_barcode(raw: &[u8], cfg: &Config) -> Result<(Vec<Found>, Option<CropBox>), DecodeError> {
    let t = Instant::now();
    let ms = |t: Instant| t.elapsed().as_millis() as u64;
    // The cheap plain reads always run; only the exhaustive search is capped.
    let deadline = (cfg.decode_time_budget_ms > 0).then(|| t + Duration::from_millis(cfg.decode_time_budget_ms));
    let base = prep(raw, cfg)?;
    tracing::debug!(w = base.w, h = base.h, ms = ms(t), "prep");
    let t1 = Instant::now();
    let crop = locate_barcode(&base, cfg.detect_width).map(|b| (b, base.crop(b.0, b.1, b.2, b.3)));
    tracing::debug!(found = crop.is_some(), ms = ms(t1), "locate");
    if let Some((b, c)) = &crop {
        let t2 = Instant::now();
        let r = read(c);
        tracing::debug!(ms = ms(t2), hit = r.is_some(), "crop plain read");
        if let Some(r) = r {
            return Ok((r, Some(*b)));
        }
    }
    let t3 = Instant::now();
    let r = read(&base);
    tracing::debug!(ms = ms(t3), hit = r.is_some(), "full plain read");
    if let Some(r) = r {
        return Ok((r, None));
    }
    // Blur-tolerant 1-D pass: cheap, and it rescues blurry linear barcodes
    // that no amount of re-scanning the raw pixels would decode.
    if cfg.deblur {
        let t4 = Instant::now();
        // Whole image: on blurry photos the auto-crop is often far too tight,
        // and the pass finds the bar band by itself.
        let r = crate::profile::decode_blurred(&base, &read, deadline);
        tracing::debug!(ms = ms(t4), hit = r.is_some(), "deblur pass");
        if let Some(r) = r {
            return Ok((r, None));
        }
    }
    if let Some((b, c)) = &crop {
        let res = decode_variants(c, cfg, deadline);
        if !res.is_empty() {
            return Ok((res, Some(*b)));
        }
    }
    Ok((decode_variants(&base, cfg, deadline), None))
}
