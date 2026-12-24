use std::env;

#[derive(Debug, Clone)]
pub struct Config {
    pub port: u16,
    pub max_upload_bytes: usize,
    pub max_dimension: usize,
    pub min_dimension: usize,
    pub detect_width: usize,
    pub api_key: String,
    pub ocr_api_key: String,
    pub ocr_regex: String,
    /// Pillow's `Image.MAX_IMAGE_PIXELS`; decoding fails above twice this.
    pub max_image_pixels: u64,
    /// Number of /decode requests processed at once (the rest wait).
    pub max_concurrent: usize,
    /// Rough per-request memory budget for parallel rotation attempts.
    pub decode_mem_budget: usize,
    /// Skip 2×/3× upscale attempts whose image would exceed this many pixels
    /// (0 = no cap, i.e. the original exhaustive search).
    pub max_decode_pixels: usize,
    /// Skip the explicit 90°/270° rotations; zxing's try_rotate covers them.
    pub skip_right_angles: bool,
    /// Wall-clock cap for the exhaustive search after the quick reads fail
    /// (0 = no cap). Keeps "no barcode" answers fast on small CPUs.
    pub decode_time_budget_ms: u64,
    /// Run the blur-tolerant 1-D deblurring pass (DEBLUR=false to disable).
    pub deblur: bool,
}

fn num<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

impl Config {
    pub fn from_env() -> Self {
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        Self {
            port: num("PORT", 10000),
            max_upload_bytes: num::<usize>("MAX_UPLOAD_MB", 16) * 1024 * 1024,
            max_dimension: num("MAX_DIMENSION", 3500),
            min_dimension: num("MIN_DIMENSION", 1600),
            detect_width: num("DETECT_WIDTH", 1000),
            api_key: env::var("API_KEY").unwrap_or_default(),
            ocr_api_key: env::var("OCR_API_KEY").unwrap_or_default(),
            ocr_regex: env::var("OCR_REGEX").unwrap_or_else(|_| r"\b\d{8,12}\b".to_string()),
            max_image_pixels: num("MAX_IMAGE_PIXELS", 60_000_000),
            max_concurrent: num("MAX_CONCURRENT", cpus).max(1),
            decode_mem_budget: num::<usize>("DECODE_MEM_BUDGET_MB", 1024) * 1024 * 1024,
            max_decode_pixels: num("MAX_DECODE_PIXELS", 12_000_000),
            decode_time_budget_ms: num("DECODE_TIME_BUDGET_MS", 8000),
            deblur: !matches!(
                env::var("DEBLUR").unwrap_or_default().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
            skip_right_angles: !matches!(
                env::var("SKIP_RIGHT_ANGLES").unwrap_or_default().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
        }
    }
}
