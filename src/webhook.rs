//! WhatsApp image webhook (port of `podwebhook.py`).
//!
//!   POST /webhook             {"MessageId", "WAImageId", "WAMessageId", "BearerToken"}
//!                             -> 202 at once; the work continues in the background:
//!                                1. download the image from the WhatsApp Graph API
//!                                2. read the barcode with the normal decoder
//!                                3. POST the result to RESPONSE_URL
//!   GET  /status/{message_id} -> progress / result of one request
//!
//! Every step is written to a rotating payload log (logs/payloads.log,
//! 10 MB x 5 files). Bearer tokens and image data are never written to it.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::{
    Json,
    body::Bytes,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::Engine;
use serde_json::{Map, Value, json};

use crate::{Shared, err};

const MAX_RECORDS: usize = 1000;
const LOG_MAX_BYTES: u64 = 10 * 1024 * 1024;
const LOG_BACKUPS: usize = 5;

fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// UTC timestamp like 2026-12-24T10:15:30.123Z (no date crate needed).
fn iso_now() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let (secs, ms) = (d.as_secs() as i64, d.subsec_millis());
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{ms:03}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

// ---------------------------------------------------------------- payload log

/// Append-only JSON log with size-based rotation (payloads.log, .1 … .5).
pub struct PayloadLog {
    path: Option<std::path::PathBuf>,
    file: Mutex<Option<File>>,
}

impl PayloadLog {
    pub fn new(dir: &str) -> Self {
        if dir.is_empty() {
            return Self { path: None, file: Mutex::new(None) };
        }
        let path = std::path::Path::new(dir).join("payloads.log");
        let file = fs::create_dir_all(dir)
            .and_then(|_| OpenOptions::new().create(true).append(true).open(&path))
            .map_err(|e| tracing::warn!("payload log disabled: {e}"))
            .ok();
        Self { path: file.as_ref().map(|_| path), file: Mutex::new(file) }
    }

    fn rotate(&self, slot: &mut Option<File>) {
        let Some(path) = &self.path else { return };
        let name = |i: usize| path.with_extension(format!("log.{i}"));
        let _ = fs::remove_file(name(LOG_BACKUPS));
        for i in (1..LOG_BACKUPS).rev() {
            let _ = fs::rename(name(i), name(i + 1));
        }
        let _ = fs::rename(path, name(1));
        *slot = OpenOptions::new().create(true).append(true).open(path).ok();
    }

    /// Same layout as the Python version: a separator, a title, the JSON entry.
    pub fn log(&self, kind: &str, id: &str, payload: Value, extra: Option<Value>) {
        if self.path.is_none() {
            return;
        }
        let mut entry = json!({ "timestamp": iso_now(), "type": kind, "message_id": id, "payload": payload });
        if let Some(x) = extra {
            entry["additional_info"] = x;
        }
        let line = "=".repeat(80);
        let ts = iso_now();
        let text = format!(
            "{ts} - {line}\n{ts} - PAYLOAD LOG - {}\n{ts} - {line}\n{ts} - {}\n{ts} - {line}\n",
            kind.to_uppercase(),
            serde_json::to_string_pretty(&entry).unwrap_or_default()
        );
        let mut slot = self.file.lock().unwrap_or_else(|p| p.into_inner());
        if slot.as_ref().and_then(|f| f.metadata().ok()).is_some_and(|m| m.len() >= LOG_MAX_BYTES) {
            self.rotate(&mut slot);
        }
        if let Some(f) = slot.as_mut() {
            if let Err(e) = f.write_all(text.as_bytes()) {
                tracing::warn!("payload log write failed: {e}");
            }
        }
    }
}

/// Copy of an incoming payload that is safe to log.
fn redact(v: &Value) -> Value {
    let mut v = v.clone();
    if let Some(obj) = v.as_object_mut() {
        if obj.contains_key("BearerToken") {
            obj.insert("BearerToken".into(), json!("[REDACTED]"));
        }
    }
    v
}

// ---------------------------------------------------------------- request records

pub type Records = Mutex<HashMap<String, Map<String, Value>>>;

fn update(st: &Shared, id: &str, f: impl FnOnce(&mut Map<String, Value>)) {
    let mut recs = st.records.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(r) = recs.get_mut(id) {
        f(r);
    }
}

/// Keeps only the newest MAX_RECORDS request records.
fn cleanup_old_records(st: &Shared) {
    let mut recs = st.records.lock().unwrap_or_else(|p| p.into_inner());
    if recs.len() <= MAX_RECORDS {
        return;
    }
    let mut by_age: Vec<(String, f64)> = recs
        .iter()
        .map(|(k, v)| (k.clone(), v.get("timestamp").and_then(Value::as_f64).unwrap_or(0.0)))
        .collect();
    by_age.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (k, _) in by_age.into_iter().skip(MAX_RECORDS) {
        recs.remove(&k);
    }
    tracing::info!("cleaned up old request records");
}

// ---------------------------------------------------------------- routes

pub async fn webhook(State(st): State<Shared>, body: Bytes) -> Response {
    let data: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("error handling webhook: {e}");
            st.payload_log.log("WEBHOOK_EXCEPTION_RESPONSE", "unknown", json!({"error": "Internal server error"}), Some(json!({"exception": e.to_string()})));
            return err(StatusCode::INTERNAL_SERVER_ERROR, "Internal server error");
        }
    };
    let field = |k: &str| data.get(k).and_then(Value::as_str).map(str::to_owned).filter(|s| !s.is_empty());
    st.payload_log.log("INCOMING_WEBHOOK", field("MessageId").as_deref().unwrap_or("unknown"), redact(&data), None);

    let (Some(message_id), Some(wa_image_id), Some(token)) = (field("MessageId"), field("WAImageId"), field("BearerToken")) else {
        let resp = json!({"error": "Missing required parameters"});
        st.payload_log.log("WEBHOOK_ERROR_RESPONSE", field("MessageId").as_deref().unwrap_or("unknown"), resp.clone(), None);
        return (StatusCode::BAD_REQUEST, Json(resp)).into_response();
    };
    let wa_message_id = field("WAMessageId");

    {
        let mut recs = st.records.lock().unwrap_or_else(|p| p.into_inner());
        if recs.contains_key(&message_id) {
            tracing::info!("request {message_id} already being processed");
            let resp = json!({"status": "already_processing"});
            drop(recs);
            st.payload_log.log("WEBHOOK_DUPLICATE_RESPONSE", &message_id, resp.clone(), None);
            return (StatusCode::ACCEPTED, Json(resp)).into_response();
        }
        let mut rec = Map::new();
        rec.insert("status".into(), json!("processing"));
        rec.insert("timestamp".into(), json!(now_secs()));
        rec.insert("thread_id".into(), Value::Null);
        recs.insert(message_id.clone(), rec);
    }

    tracing::info!("queuing request - MessageId: {message_id}, WAImageId: {wa_image_id}");
    let (st2, id2) = (st.clone(), message_id.clone());
    tokio::spawn(async move {
        let _slot = st2.webhook_slots.acquire().await.expect("semaphore open");
        // Run the job in its own task so a panic is caught and reported.
        let (st3, id3, img3) = (st2.clone(), id2.clone(), wa_image_id.clone());
        let job = tokio::spawn(async move { process(&st3, &id3, &img3, wa_message_id.as_deref(), &token).await });
        if let Err(e) = job.await {
            fail(&st2, &id2, &wa_image_id, &format!("worker crashed: {e}")).await;
        }
    });

    let resp = json!({"status": "accepted", "message_id": message_id, "processing": true});
    st.payload_log.log("WEBHOOK_SUCCESS_RESPONSE", &message_id, resp.clone(), None);
    (StatusCode::ACCEPTED, Json(resp)).into_response()
}

pub async fn status(State(st): State<Shared>, Path(message_id): Path<String>) -> Response {
    let rec = st.records.lock().unwrap_or_else(|p| p.into_inner()).get(&message_id).cloned();
    match rec {
        Some(mut r) => {
            if r.get("status").and_then(Value::as_str) == Some("completed") {
                r.insert(
                    "result".into(),
                    json!({
                        "message_id": message_id,
                        "consignment_no": r.get("consignment_no").cloned().unwrap_or(json!("")),
                        "status": "success",
                    }),
                );
            }
            let v = Value::Object(r);
            st.payload_log.log("STATUS_RESPONSE", &message_id, v.clone(), None);
            Json(v).into_response()
        }
        None => {
            let resp = json!({"error": "Request not found"});
            st.payload_log.log("STATUS_ERROR_RESPONSE", &message_id, resp.clone(), None);
            (StatusCode::NOT_FOUND, Json(resp)).into_response()
        }
    }
}

// ---------------------------------------------------------------- background job

static WORKER_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

async fn process(st: &Shared, message_id: &str, wa_image_id: &str, _wa_message_id: Option<&str>, token: &str) {
    let worker = format!("worker-{}", WORKER_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    tracing::info!("[{worker}] starting processing for MessageId: {message_id}");
    update(st, message_id, |r| {
        r.insert("thread_id".into(), json!(worker));
    });

    let image = download_image(st, wa_image_id, token, &worker).await;
    let consignment_no = match &image {
        Some(bytes) => analyze_image(st, bytes, wa_image_id, &worker).await,
        None => String::new(),
    };
    let b64 = image.as_ref().map(|b| base64::engine::general_purpose::STANDARD.encode(b)).unwrap_or_default();
    let api_result = send_response(st, message_id, wa_image_id, &consignment_no, &b64, &worker).await;

    update(st, message_id, |r| {
        r.insert("status".into(), json!("completed"));
        r.insert("completed_at".into(), json!(now_secs()));
        r.insert("consignment_no".into(), json!(consignment_no));
        r.insert("api_response".into(), api_result.clone());
    });
    tracing::info!("[{worker}] completed processing for MessageId: {message_id}");
    cleanup_old_records(st);
    st.payload_log.log(
        "PROCESSING_COMPLETED",
        message_id,
        json!({"message_id": message_id, "consignment_no": consignment_no, "status": "success"}),
        Some(json!({"thread_id": worker, "api_result": api_result})),
    );
}

/// Marks a request failed and tells the response API (ResponseStatus ERROR).
async fn fail(st: &Shared, message_id: &str, wa_image_id: &str, error: &str) {
    tracing::error!("error processing MessageId {message_id}: {error}");
    update(st, message_id, |r| {
        r.insert("status".into(), json!("failed"));
        r.insert("error".into(), json!(error));
        r.insert("failed_at".into(), json!(now_secs()));
    });
    st.payload_log.log("PROCESSING_ERROR", message_id, json!({"error": error}), None);
    send_error_response(st, message_id, wa_image_id, error).await;
}

/// Sends a request, retrying when the other side is unreachable or answers
/// 429/5xx (temporary trouble): 3 tries in all, 2 s then 6 s apart. Other
/// answers, such as 401 or 404, are returned at once: repeating won't help.
async fn send_retry(build: impl Fn() -> reqwest::RequestBuilder, what: &str, worker: &str) -> Result<reqwest::Response, reqwest::Error> {
    const WAITS: [u64; 2] = [2, 6];
    let mut tries = 0;
    loop {
        let r = build().send().await;
        let temporary = match &r {
            Ok(resp) => resp.status().is_server_error() || resp.status().as_u16() == 429,
            Err(_) => true,
        };
        if !temporary || tries == WAITS.len() {
            return r;
        }
        let why = match &r {
            Ok(resp) => format!("HTTP {}", resp.status().as_u16()),
            Err(e) => chain(e),
        };
        tracing::warn!("[{worker}] {what} failed ({why}), retrying in {} s", WAITS[tries]);
        tokio::time::sleep(Duration::from_secs(WAITS[tries])).await;
        tries += 1;
    }
}

/// Two steps, like the Python version: the media id gives a short-lived URL,
/// which is then downloaded with the same bearer token.
async fn download_image(st: &Shared, wa_image_id: &str, token: &str, worker: &str) -> Option<Bytes> {
    let url = st.cfg.graph_api_url.replace("{version}", &st.cfg.graph_api_version).replace("{id}", wa_image_id);
    tracing::info!("[{worker}] downloading image: {wa_image_id}");
    st.payload_log.log("IMAGE_DOWNLOAD_REQUEST", wa_image_id, json!({"url": url, "thread_id": worker}), None);
    let log_err = |msg: String, extra: Option<Value>| {
        tracing::error!("[{worker}] {msg}");
        let mut p = json!({"error": msg, "thread_id": worker});
        if let Some(Value::Object(x)) = extra {
            p.as_object_mut().unwrap().extend(x);
        }
        st.payload_log.log("IMAGE_DOWNLOAD_ERROR", wa_image_id, p, None);
    };
    let auth = format!("Bearer {}", token.trim());
    let info = match send_retry(|| st.http.get(&url).header("Authorization", &auth).timeout(Duration::from_secs(30)), "media lookup", worker).await {
        Ok(r) => r,
        Err(e) => {
            log_err(format!("error downloading image: {}", chain(&e)), None);
            return None;
        }
    };
    if !info.status().is_success() {
        let code = info.status().as_u16();
        let text = info.text().await.unwrap_or_default();
        log_err(format!("Failed to get media info: {code}"), Some(json!({"response_text": text})));
        return None;
    }
    let Some(media_url) = info.json::<Value>().await.ok().and_then(|v| v.get("url").and_then(Value::as_str).map(str::to_owned)) else {
        log_err("Media URL not found in response".into(), None);
        return None;
    };
    let resp = match send_retry(|| st.http.get(&media_url).header("Authorization", &auth).timeout(Duration::from_secs(30)), "image download", worker).await {
        Ok(r) => r,
        Err(e) => {
            log_err(format!("error downloading image: {}", chain(&e)), None);
            return None;
        }
    };
    if !resp.status().is_success() {
        log_err(format!("Failed to download image content: {}", resp.status().as_u16()), None);
        return None;
    }
    let bytes = match resp.bytes().await {
        Ok(b) if b.len() <= st.cfg.max_upload_bytes => b,
        Ok(b) => {
            log_err(format!("image too large: {} bytes", b.len()), None);
            return None;
        }
        Err(e) => {
            log_err(format!("error downloading image: {}", chain(&e)), None);
            return None;
        }
    };
    tracing::info!("[{worker}] image downloaded successfully: {} bytes", bytes.len());
    st.payload_log.log(
        "IMAGE_DOWNLOAD_SUCCESS",
        wa_image_id,
        json!({"image_size_bytes": bytes.len(), "base64_length": bytes.len().div_ceil(3) * 4, "thread_id": worker}),
        None,
    );
    Some(bytes)
}

/// The normal decoder (same as POST /decode): first barcode, else the first
/// OCR number when OCR is configured. Returns "" when nothing is found.
async fn analyze_image(st: &Shared, bytes: &Bytes, wa_image_id: &str, worker: &str) -> String {
    tracing::info!("[{worker}] analyzing image for codes");
    // Nobody waits on a webhook job, so it gets the longer budget.
    let result = crate::run_decode(st, bytes.clone(), st.cfg.webhook_decode_time_budget_ms).await;
    let found = match result {
        Ok(Ok((codes, _))) => codes.into_iter().next().map(|c| (c.format, c.text)),
        Ok(Err(e)) => {
            tracing::error!("[{worker}] error analyzing image: {e}");
            st.payload_log.log("CODE_DETECTION_ERROR", wa_image_id, json!({"error": e.to_string(), "thread_id": worker}), None);
            return String::new();
        }
        Err(e) => {
            tracing::error!("[{worker}] error analyzing image: {e}");
            st.payload_log.log("CODE_DETECTION_ERROR", wa_image_id, json!({"error": e.to_string(), "thread_id": worker}), None);
            return String::new();
        }
    };
    let found = match found {
        Some(f) => Some(f),
        None => st
            .ocr
            .run(bytes.to_vec())
            .await
            .and_then(|o| o.get("matches").and_then(Value::as_array).and_then(|m| m.first()).and_then(Value::as_str).map(str::to_owned))
            .map(|t| ("OCR".to_string(), t)),
    };
    match found {
        Some((kind, text)) => {
            tracing::info!("[{worker}] detected {kind}: {text}");
            st.payload_log.log("CODE_DETECTION_SUCCESS", wa_image_id, json!({"code_type": kind, "decoded_data": text, "thread_id": worker}), None);
            text
        }
        None => {
            tracing::info!("[{worker}] no QR code or barcode detected");
            st.payload_log.log("CODE_DETECTION_NONE", wa_image_id, json!({"message": "No QR code or barcode detected", "thread_id": worker}), None);
            String::new()
        }
    }
}

/// The error and all its causes ("error sending request: ... : handshake failure"),
/// since reqwest's own message leaves out why the request failed.
fn chain(e: &dyn std::error::Error) -> String {
    let mut out = e.to_string();
    let mut cur = e.source();
    while let Some(c) = cur {
        out.push_str(": ");
        out.push_str(&c.to_string());
        cur = c.source();
    }
    out
}

fn basic_auth(st: &Shared) -> Option<String> {
    let (u, p) = (&st.cfg.response_api_username, &st.cfg.response_api_password);
    (!u.is_empty()).then(|| format!("Basic {}", base64::engine::general_purpose::STANDARD.encode(format!("{u}:{p}"))))
}

async fn send_response(st: &Shared, message_id: &str, wa_image_id: &str, consignment_no: &str, b64: &str, worker: &str) -> Value {
    tracing::info!("[{worker}] sending response to API for MessageId: {message_id}");
    let payload = json!({
        "MessageId": message_id,
        "WAImageId": wa_image_id,
        "ConsignmentNo": consignment_no,
        "BaseSixtyFourImage": b64,
        "ResponseStatus": if consignment_no.is_empty() { "FAILED" } else { "SUCCESS" },
    });
    let mut for_log = payload.clone();
    if !b64.is_empty() {
        for_log["BaseSixtyFourImage"] = json!(format!("[BASE64_IMAGE_{}_CHARS]", b64.len()));
    }
    st.payload_log.log(
        "OUTGOING_API_REQUEST",
        message_id,
        for_log,
        Some(json!({"thread_id": worker, "api_url": st.cfg.response_url, "image_size": b64.len()})),
    );

    // Like the Python version, the success response is sent without Basic
    // auth unless RESPONSE_AUTH_ON_SUCCESS is turned on.
    let auth = if st.cfg.response_auth_on_success { basic_auth(st) } else { None };
    let build = || {
        let req = st.http.post(&st.cfg.response_url).json(&payload).timeout(Duration::from_secs(60));
        match &auth {
            Some(a) => req.header("Authorization", a),
            None => req,
        }
    };
    match send_retry(build, "sending result", worker).await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            if code == 200 {
                tracing::info!("[{worker}] response sent successfully to API: {text}");
                st.payload_log.log("API_RESPONSE_SUCCESS", message_id, json!({"status_code": code, "response_text": text, "thread_id": worker}), None);
                json!({"status": "success", "response": text})
            } else {
                tracing::error!("[{worker}] failed to send response to API: {code}, {text}");
                let e = format!("API returned {code}");
                st.payload_log.log("API_RESPONSE_ERROR", message_id, json!({"status_code": code, "response_text": text, "error": e, "thread_id": worker}), None);
                json!({"status": "failed", "error": e})
            }
        }
        Err(e) => {
            let e = chain(&e);
            tracing::error!("[{worker}] error sending response to API: {e}");
            st.payload_log.log("API_RESPONSE_EXCEPTION", message_id, json!({"error": e, "thread_id": worker}), None);
            json!({"status": "error", "error": e})
        }
    }
}

async fn send_error_response(st: &Shared, message_id: &str, wa_image_id: &str, error: &str) {
    let payload = json!({
        "MessageId": message_id,
        "WAImageId": wa_image_id,
        "ConsignmentNo": "",
        "BaseSixtyFourImage": "",
        "ResponseStatus": "ERROR",
        "ErrorMessage": error,
    });
    st.payload_log.log("OUTGOING_ERROR_RESPONSE", message_id, payload.clone(), Some(json!({"api_url": st.cfg.response_url})));
    let auth = basic_auth(st);
    let build = || {
        let req = st.http.post(&st.cfg.response_url).json(&payload).timeout(Duration::from_secs(30));
        match &auth {
            Some(a) => req.header("Authorization", a),
            None => req,
        }
    };
    match send_retry(build, "sending error result", "-").await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            st.payload_log.log("ERROR_RESPONSE_SENT", message_id, json!({"status_code": code, "response_text": text}), None);
            tracing::info!("error response sent to API");
        }
        Err(e) => {
            let e = chain(&e);
            tracing::error!("failed to send error response: {e}");
            st.payload_log.log("ERROR_RESPONSE_EXCEPTION", message_id, json!({"error": e}), None);
        }
    }
}
