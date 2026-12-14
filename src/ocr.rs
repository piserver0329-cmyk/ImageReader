//! OCR fallback via ocr.space (port of `try_ocr`).

use regex::Regex;
use serde_json::{Value, json};
use std::time::Duration;

pub struct Ocr {
    client: reqwest::Client,
    api_key: String,
    re: Regex,
}

/// Python's `re.findall`: whole match without groups, the group with one,
/// a list of groups with several.
fn findall(re: &Regex, text: &str) -> Vec<Value> {
    let groups = re.captures_len() - 1;
    re.captures_iter(text)
        .map(|c| match groups {
            0 => json!(c.get(0).map_or("", |m| m.as_str())),
            1 => json!(c.get(1).map_or("", |m| m.as_str())),
            _ => Value::Array((1..=groups).map(|i| json!(c.get(i).map_or("", |m| m.as_str()))).collect()),
        })
        .collect()
}

impl Ocr {
    pub fn new(api_key: String, pattern: &str) -> Result<Self, regex::Error> {
        Ok(Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .expect("http client"),
            api_key,
            re: Regex::new(pattern)?,
        })
    }

    /// `None` when OCR is not configured; otherwise `{raw_text, matches}` or `{error}`.
    pub async fn run(&self, raw: Vec<u8>) -> Option<Value> {
        if self.api_key.is_empty() {
            return None;
        }
        match self.call(raw).await {
            Ok(text) => Some(json!({
                "raw_text": text.trim(),
                "matches": findall(&self.re, &text),
            })),
            Err(e) => {
                tracing::error!("ocr failed: {e}");
                Some(json!({ "error": e }))
            }
        }
    }

    async fn call(&self, raw: Vec<u8>) -> Result<String, String> {
        let part = reqwest::multipart::Part::bytes(raw).file_name("image.jpg");
        let form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("apikey", self.api_key.clone())
            .text("OCREngine", "2")
            .text("scale", "true");
        let resp = self
            .client
            .post("https://api.ocr.space/parse/image")
            .multipart(form)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let body: Value = resp.json().await.map_err(|e| e.to_string())?;
        let text = body
            .get("ParsedResults")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|p| p.get("ParsedText").and_then(Value::as_str).unwrap_or(""))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        Ok(text)
    }
}
