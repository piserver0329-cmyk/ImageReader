//! Barcode decoding HTTP service: Rust port of the original Flask `app.py`.
//!
//! Routes (same contract as before):
//!   GET  /        -> browser upload page        (no auth)
//!   GET  /health  -> {"status": "ok"}           (no auth)
//!   POST /decode  -> multipart field `image` (file or base64 text),
//!                    JSON {"image": "<base64>"}, base64 text/plain, or the raw body
//!   POST /webhook -> WhatsApp image webhook (see webhook.rs)
//!   GET  /status/{message_id} -> progress of a webhook request

mod config;
mod decode;
mod detect;
mod imaging;
mod ocr;
mod hard;
mod profile;
mod webhook;

use std::sync::Arc;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
use tower_http::cors::{Any, CorsLayer};

use crate::config::Config;
use crate::decode::{CropBox, DecodeError, Found, try_barcode};
use crate::ocr::Ocr;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

struct AppState {
    cfg: Config,
    ocr: Ocr,
    permits: Arc<Semaphore>,
    http: reqwest::Client,
    records: webhook::Records,
    webhook_slots: Semaphore,
    payload_log: webhook::PayloadLog,
}

type Shared = Arc<AppState>;

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

async fn auth(State(st): State<Shared>, req: Request, next: Next) -> Response {
    let path = req.uri().path();
    let webhook_path = path == "/webhook" || path.starts_with("/status/");
    let public = matches!(path, "/" | "/health") || (webhook_path && !st.cfg.webhook_require_api_key);
    if !public && !st.cfg.api_key.is_empty() {
        let given = req.headers().get("X-API-Key").map(|v| v.as_bytes()).unwrap_or_default();
        if !bool::from(given.ct_eq(st.cfg.api_key.as_bytes())) {
            return err(StatusCode::UNAUTHORIZED, "unauthorized");
        }
    }
    next.run(req).await
}

/// The browser upload page (the API key is entered on the page itself).
async fn index() -> Html<&'static str> {
    Html(include_str!("index.html"))
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

/// Decodes a base64 image string: optional `data:<mime>;base64,` prefix,
/// embedded whitespace/newlines, standard or URL-safe alphabet, padded or not.
fn decode_base64(input: &[u8]) -> Option<Vec<u8>> {
    use base64::Engine;
    use base64::alphabet;
    use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
    let mut s = input.trim_ascii();
    if s.len() >= 5 && s[..5].eq_ignore_ascii_case(b"data:") {
        let comma = s.iter().position(|&c| c == b',')?;
        s = &s[comma + 1..];
    }
    let clean: Vec<u8> = s.iter().copied().filter(|c| !c.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return None;
    }
    let cfg = GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent);
    GeneralPurpose::new(&alphabet::STANDARD, cfg)
        .decode(&clean)
        .or_else(|_| GeneralPurpose::new(&alphabet::URL_SAFE, cfg).decode(&clean))
        .ok()
}

fn bad_base64() -> Response {
    err(StatusCode::BAD_REQUEST, "image is not valid base64")
}

/// Accepted inputs:
/// - multipart/form-data field `image`: a file (raw bytes), or text holding base64
/// - application/json `{"image": "<base64 or data URL>"}`
/// - text/plain body holding base64
/// - anything else: the raw request body is the image
async fn read_image(st: &Shared, req: Request) -> Result<Bytes, Response> {
    let too_large = || err(StatusCode::PAYLOAD_TOO_LARGE, "request too large");
    let ct = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.to_ascii_lowercase())
        .unwrap_or_default();
    // base64 is 4/3 the size of the bytes it encodes
    let b64_limit = st.cfg.max_upload_bytes / 3 * 4 + 64 * 1024;

    if ct.starts_with("multipart/form-data") {
        let mut mp = Multipart::from_request(req, st)
            .await
            .map_err(|e| err(StatusCode::BAD_REQUEST, e.body_text()))?;
        loop {
            match mp.next_field().await {
                Ok(Some(f)) if f.name() == Some("image") => {
                    let is_file = f.file_name().is_some();
                    let data = f.bytes().await.map_err(|e| {
                        if e.status() == StatusCode::PAYLOAD_TOO_LARGE { too_large() } else { err(e.status(), e.body_text()) }
                    })?;
                    if is_file {
                        return Ok(data);
                    }
                    // A text field: base64 if it decodes, otherwise take it as-is.
                    return Ok(decode_base64(&data).map(Bytes::from).unwrap_or(data));
                }
                Ok(Some(_)) => continue,
                Ok(None) => return Ok(Bytes::new()),
                Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => return Err(too_large()),
                Err(e) => return Err(err(e.status(), e.body_text())),
            }
        }
    }

    if ct.starts_with("application/json") {
        let body = axum::body::to_bytes(req.into_body(), b64_limit).await.map_err(|_| too_large())?;
        let v: Value = serde_json::from_slice(&body).map_err(|_| err(StatusCode::BAD_REQUEST, "invalid JSON body"))?;
        let s = v
            .get("image")
            .and_then(Value::as_str)
            .ok_or_else(|| err(StatusCode::BAD_REQUEST, "JSON body needs an \"image\" field with a base64 string"))?;
        return decode_base64(s.as_bytes()).map(Bytes::from).ok_or_else(bad_base64);
    }

    if ct.starts_with("text/plain") {
        let body = axum::body::to_bytes(req.into_body(), b64_limit).await.map_err(|_| too_large())?;
        if body.trim_ascii().is_empty() {
            return Ok(Bytes::new());
        }
        return decode_base64(&body).map(Bytes::from).ok_or_else(bad_base64);
    }

    axum::body::to_bytes(req.into_body(), st.cfg.max_upload_bytes)
        .await
        .map_err(|_| too_large())
}

/// Runs the decoder on a blocking thread with `budget_ms` of search time.
/// The concurrency permit travels with the thread, so a stuck decode still
/// counts against MAX_CONCURRENT, but the caller gets an answer after a hard
/// timeout instead of waiting forever. A panic comes back as an error.
pub(crate) async fn run_decode(
    st: &Shared,
    raw: Bytes,
    budget_ms: u64,
) -> Result<Result<(Vec<Found>, Option<CropBox>), DecodeError>, String> {
    let permit = st.permits.clone().acquire_owned().await.map_err(|e| e.to_string())?;
    let mut cfg = st.cfg.clone();
    cfg.decode_time_budget_ms = budget_ms;
    let job = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        try_barcode(&raw, &cfg)
    });
    if budget_ms == 0 {
        return job.await.map_err(|e| format!("decoder crashed: {e}"));
    }
    // The search stops at its deadline between attempts; the grace covers a
    // single slow attempt and the final steps.
    let hard = std::time::Duration::from_millis(budget_ms + budget_ms.max(15_000));
    match tokio::time::timeout(hard, job).await {
        Ok(r) => r.map_err(|e| format!("decoder crashed: {e}")),
        Err(_) => {
            tracing::error!("decode still running after {} ms, giving up on it", hard.as_millis());
            Err("decode timed out".into())
        }
    }
}

async fn decode(State(st): State<Shared>, req: Request) -> Response {
    let raw = match read_image(&st, req).await {
        Ok(b) => b,
        Err(r) => return r,
    };
    if raw.is_empty() {
        return err(StatusCode::BAD_REQUEST, "no image data");
    }

    let result = run_decode(&st, raw.clone(), st.cfg.decode_time_budget_ms).await;
    let (results, crop) = match result {
        Ok(Ok(v)) => v,
        Ok(Err(DecodeError::NotAnImage)) => return err(StatusCode::BAD_REQUEST, "not a valid image"),
        Ok(Err(DecodeError::TooLarge)) => return err(StatusCode::PAYLOAD_TOO_LARGE, "image too large"),
        Ok(Err(DecodeError::Other(e))) => {
            tracing::error!("decode failed: {e}");
            return err(StatusCode::INTERNAL_SERVER_ERROR, format!("decode failed: {e}"));
        }
        Err(e) => {
            tracing::error!("decode failed: {e}");
            return err(StatusCode::INTERNAL_SERVER_ERROR, format!("decode failed: {e}"));
        }
    };
    let auto_crop = crop.map(|(l, t, r, b)| json!([l, t, r, b]));

    if !results.is_empty() {
        let out: Vec<Value> = results
            .iter()
            .map(|r| {
                json!({
                    "text": r.text,
                    "format": r.format,
                    "orientation_deg": r.orientation,
                    "position": {
                        "top_left": r.position[0],
                        "top_right": r.position[1],
                        "bottom_right": r.position[2],
                        "bottom_left": r.position[3],
                    },
                })
            })
            .collect();
        return Json(json!({
            "source": "barcode",
            "count": out.len(),
            "auto_crop": auto_crop,
            "barcodes": out,
        }))
        .into_response();
    }

    let ocr = st.ocr.run(raw.to_vec()).await;
    if let Some(m) = ocr.as_ref().and_then(|o| o.get("matches")).and_then(Value::as_array) {
        if !m.is_empty() {
            return Json(json!({
                "source": "ocr",
                "count": m.len(),
                "candidates": m,
                "ocr_text": ocr.as_ref().and_then(|o| o.get("raw_text")),
            }))
            .into_response();
        }
    }

    Json(json!({
        "source": "none",
        "count": 0,
        "barcodes": [],
        "auto_crop": auto_crop,
        "ocr": ocr,
        "note": "no barcode decoded and no number matched",
    }))
    .into_response()
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cfg = Config::from_env();
    let ocr = match Ocr::new(cfg.ocr_api_key.clone(), &cfg.ocr_regex) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("invalid OCR_REGEX: {e}");
            std::process::exit(2);
        }
    };

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime")
        .block_on(serve(cfg, ocr));
}

/// Render's free plan puts a service to sleep after 15 minutes without
/// inbound traffic, and waking it takes 30-60 s. With KEEP_ALIVE on, the
/// service requests its own public /health every 10 minutes so it stays awake.
/// The public URL comes from KEEP_ALIVE_URL, or RENDER_EXTERNAL_URL (set by Render).
fn spawn_keep_alive() {
    let on = std::env::var("KEEP_ALIVE").is_ok_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
    if !on {
        return;
    }
    let Some(base) = std::env::var("KEEP_ALIVE_URL").ok().or_else(|| std::env::var("RENDER_EXTERNAL_URL").ok()) else {
        tracing::warn!("KEEP_ALIVE is on but neither KEEP_ALIVE_URL nor RENDER_EXTERNAL_URL is set");
        return;
    };
    let url = format!("{}/health", base.trim_end_matches('/'));
    let every: u64 = std::env::var("KEEP_ALIVE_INTERVAL_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(600).max(5);
    tracing::info!("keep-alive: pinging {url} every {every} s");
    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .expect("http client");
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(every));
        tick.tick().await; // the first tick fires immediately; skip it
        loop {
            tick.tick().await;
            if let Err(e) = client.get(&url).send().await {
                tracing::warn!("keep-alive ping failed: {e}");
            }
        }
    });
}

async fn serve(cfg: Config, ocr: Ocr) {
    spawn_keep_alive();
    let port = cfg.port;
    let limit = cfg.max_upload_bytes;
    let st: Shared = Arc::new(AppState {
        permits: Arc::new(Semaphore::new(cfg.max_concurrent)),
        http: reqwest::Client::builder().build().expect("http client"),
        records: Default::default(),
        webhook_slots: Semaphore::new(cfg.webhook_max_workers),
        payload_log: webhook::PayloadLog::new(&cfg.payload_log_dir),
        cfg,
        ocr,
    });
    tracing::info!(
        "webhook: {} workers, results to {}, payload log: {}",
        st.cfg.webhook_max_workers,
        st.cfg.response_url,
        if st.cfg.payload_log_dir.is_empty() { "off".to_string() } else { format!("{}/payloads.log", st.cfg.payload_log_dir) }
    );

    let app = Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/decode", post(decode))
        .route("/webhook", post(webhook::webhook))
        .route("/status/{message_id}", get(webhook::status))
        .layer(DefaultBodyLimit::max(limit))
        .layer(middleware::from_fn_with_state(st.clone(), auth))
        // Outermost: answers CORS preflights before auth and adds CORS headers
        // to every reply (errors included), so pages on other origins work.
        // Safe with any origin: auth is a header key, not cookies.
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any)
                .max_age(std::time::Duration::from_secs(86400)),
        )
        .with_state(st);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await.expect("bind");
    tracing::info!("listening on 0.0.0.0:{port}");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .expect("server");
}
