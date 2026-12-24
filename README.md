# Image Reader

Barcode-decoding HTTP service in Rust (port of the original Flask app, kept in `legacy/`).

## API (unchanged)
- `GET /health` → `{"status":"ok"}` (no auth)
- `POST /decode` — send the image in any of these ways:
  - form-data field `image` as a **file** (raw bytes) or as **text** holding base64
  - JSON `{"image": "<base64>"}` (a `data:image/...;base64,` prefix is fine)
  - `Content-Type: text/plain` body holding base64
  - the raw image bytes as the request body

  Header `X-API-Key` is required when `API_KEY` is set.

Postman with base64: Body → raw → JSON → `{"image": "iVBORw0KGgo..."}`.

### WhatsApp webhook (port of `podwebhook.py`)
- `POST /webhook` — JSON `{"MessageId", "WAImageId", "WAMessageId", "BearerToken"}`.
  Answers `202 {"status":"accepted",...}` at once (`already_processing` for a repeated
  `MessageId`, `400` if `MessageId`/`WAImageId`/`BearerToken` is missing). In the background it
  downloads the image from the WhatsApp Graph API, reads the barcode, and POSTs
  `{"MessageId","WAImageId","ConsignmentNo","BaseSixtyFourImage","ResponseStatus"}` to `RESPONSE_URL`
  (`SUCCESS` / `FAILED`; `ERROR` with `ErrorMessage` if a job crashes).
- `GET /status/{message_id}` — `processing` / `completed` (with `consignment_no`, `api_response`) / `failed`.
- Both are open like the Python version; set `WEBHOOK_REQUIRE_API_KEY=true` to require `X-API-Key`.
- Every step goes to `logs/payloads.log` (10 MB × 5, bearer tokens and image data left out).
  Render's disk is wiped on each deploy/restart, so the log only covers the current run.

## Build & run locally
Needs Rust, a C++ compiler and cmake (for the bundled zxing-cpp).

```bash
cargo build --release
PORT=10000 ./target/release/image-reader
```

## Deploy on Render (native, no Docker)
`render.yaml` uses the Rust runtime: build `./render-build.sh` (downloads cmake
if the machine has none), start `./target/release/image-reader`.

## Configuration (env vars)
| Var | Default | Meaning |
|---|---|---|
| `PORT` | 10000 | listen port |
| `API_KEY` | – | required `X-API-Key` value (empty = no auth) |
| `OCR_API_KEY` / `OCR_REGEX` | – / `\b\d{8,12}\b` | ocr.space fallback |
| `MAX_UPLOAD_MB` | 16 | request size limit |
| `MAX_DIMENSION` / `MIN_DIMENSION` | 3500 / 1600 | image normalisation |
| `DETECT_WIDTH` | 1000 | width used for barcode-region detection |
| `MAX_CONCURRENT` | CPU count | decodes processed at once |
| `DECODE_MEM_BUDGET_MB` | 1024 | per-request memory for parallel attempts |
| `MAX_DECODE_PIXELS` | 12000000 | skip 2×/3× upscales larger than this (`0` = original exhaustive search) |
| `SKIP_RIGHT_ANGLES` | true | skip explicit 90°/270° rotations (zxing's try_rotate covers them) |
| `DECODE_TIME_BUDGET_MS` | 8000 | cap on the slow search when the quick reads fail (`0` = no cap) |
| `DEBLUR` | true | blur-tolerant pass for 1-D barcodes: deskew, average rows into a profile, deconvolve, re-decode (`false` to disable) |
| `RESPONSE_URL` | spine…/API/AfterImageProcess | where webhook results are POSTed |
| `RESPONSE_API_USERNAME` / `RESPONSE_API_PASSWORD` | – | Basic auth for the response API (set in Render, never commit) |
| `RESPONSE_AUTH_ON_SUCCESS` | false | also send Basic auth on success responses (the Python version only sent it on errors) |
| `GRAPH_API_VERSION` / `GRAPH_API_URL` | v21.0 / graph.facebook.com/{version}/{id} | WhatsApp media lookup |
| `WEBHOOK_MAX_WORKERS` | 10 | webhook jobs processed at once |
| `WEBHOOK_REQUIRE_API_KEY` | false | require `X-API-Key` on `/webhook` and `/status` |
| `PAYLOAD_LOG_DIR` | logs | folder for `payloads.log` (empty = off) |
| `KEEP_ALIVE` | off | ping own `/health` every 10 min so Render's free plan never sleeps (uses `RENDER_EXTERNAL_URL`) |
| `KEEP_ALIVE_URL` / `KEEP_ALIVE_INTERVAL_SECS` | – / 600 | override the keep-alive address / interval |
