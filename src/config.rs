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
    /// Extra passes for very hard photos (lighting fix, second binarizer,
    /// zoomed and straightened regions). HARD=false to disable.
    pub hard: bool,
    /// Longest side of the full-resolution copy used to zoom into small
    /// barcodes in big photos (0 = never decode at full resolution).
    pub hard_full_res_max: usize,
    /// Candidate regions zoomed into by the hard pass.
    pub hard_max_regions: usize,
    /// Time budget for webhook jobs, which nobody waits on: they get longer
    /// to work on hard images than an interactive /decode.
    pub webhook_decode_time_budget_ms: u64,

    // ---- WhatsApp webhook (POST /webhook) ----
    /// Where results are POSTed (AfterImageProcess).
    pub response_url: String,
    /// Basic-auth credentials for the response API (set them in the
    /// environment; never commit them).
    pub response_api_username: String,
    pub response_api_password: String,
    /// The Python version sent success responses without Basic auth and
    /// error responses with it; turn this on to authenticate both.
    pub response_auth_on_success: bool,
    pub graph_api_version: String,
    /// Media lookup URL; {version} and {id} are filled in.
    pub graph_api_url: String,
    /// Webhook jobs processed at once (the Python ThreadPool size).
    pub webhook_max_workers: usize,
    /// Require X-API-Key on /webhook and /status too (off: same as Python).
    pub webhook_require_api_key: bool,
    /// Folder for payloads.log ("" disables the payload log).
    pub payload_log_dir: String,
}

fn flag(key: &str, default: bool) -> bool {
    match env::var(key).unwrap_or_default().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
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
            response_url: env::var("RESPONSE_URL")
                .unwrap_or_else(|_| "https://spine.elpizoenterprise.com/API/AfterImageProcess".to_string()),
            response_api_username: env::var("RESPONSE_API_USERNAME").unwrap_or_default(),
            response_api_password: env::var("RESPONSE_API_PASSWORD").unwrap_or_default(),
            response_auth_on_success: flag("RESPONSE_AUTH_ON_SUCCESS", false),
            graph_api_version: env::var("GRAPH_API_VERSION").unwrap_or_else(|_| "v21.0".to_string()),
            graph_api_url: env::var("GRAPH_API_URL").unwrap_or_else(|_| "https://graph.facebook.com/{version}/{id}".to_string()),
            webhook_max_workers: num("WEBHOOK_MAX_WORKERS", 10).max(1),
            webhook_require_api_key: flag("WEBHOOK_REQUIRE_API_KEY", false),
            payload_log_dir: env::var("PAYLOAD_LOG_DIR").unwrap_or_else(|_| "logs".to_string()),
            hard: flag("HARD", true),
            hard_full_res_max: num("HARD_FULL_RES_MAX", 6000),
            hard_max_regions: num("HARD_MAX_REGIONS", 6),
            webhook_decode_time_budget_ms: num("WEBHOOK_DECODE_TIME_BUDGET_MS", 20000),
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
