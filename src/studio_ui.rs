//! Studio UI: local web interface served directly by the Rust binary.
//!
//! The server uses only `std::net::TcpListener` (plus `serde_json`, which is
//! already a crate dependency) — no web framework and no new dependencies.
//! It binds to a local address by default and never serves files from disk,
//! so there is no static-file path to traverse.
//!
//! Endpoints:
//! - `GET  /`              embedded single-page UI (Vietnamese labels)
//! - `GET  /api/health`    service status + configured directories
//! - `GET  /api/config`    current model/output directories
//! - `POST /api/config`    update model/output directories at runtime
//! - `GET  /api/models`    model catalog + registry presence report
//! - `POST /api/generate`  accept a generation job (echoes parameters)
//! - `POST /api/lora/train` accept a LoRA training job (echoes parameters)
//! - `POST /api/verify`    run `crate::registry::verify` on the model dir
//! - `GET  /health`        alias for the Step 1 client health check
//! - `POST /release_task`  Step 1 client: submit a music task
//! - `POST /query_result`  Step 1 client: poll task status
//! - `GET  /v1/audio`      Step 1 client: download generated audio
//! - `GET  /api/jobs/<id>` job status for the embedded Step 1 page
//!
//! Generation itself is intentionally not wired here: `POST /api/generate`
//! validates and echoes the request as an accepted job. The parent
//! integration can either edit `handle_generate`, or pass a
//! [`GenerateHandler`] to [`serve_with_handler`] that spawns the real
//! pipeline and returns job metadata.

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default bind address for the local Studio UI.
pub const DEFAULT_ADDR: &str = "127.0.0.1:8765";

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(15);

/// Tasks accepted by the generate endpoint (canonical spellings).
pub const TASKS: &[&str] = &[
    "Text2Music",
    "Cover",
    "Repaint",
    "Extract",
    "Lego",
    "Complete",
    "Flow-Edit",
    "Retake",
];

/// Configuration for the Studio UI server.
#[derive(Clone, Debug)]
pub struct StudioConfig {
    /// Address to bind, e.g. `127.0.0.1:8765`.
    pub addr: String,
    /// Directory holding the locked checkpoints (registry root).
    pub model_dir: PathBuf,
    /// Directory where generated audio / LoRA outputs belong.
    pub output_dir: PathBuf,
}

impl StudioConfig {
    pub fn new(
        addr: impl Into<String>,
        model_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            addr: addr.into(),
            model_dir: model_dir.into(),
            output_dir: output_dir.into(),
        }
    }
}

impl Default for StudioConfig {
    fn default() -> Self {
        Self::new(DEFAULT_ADDR, "checkpoint", "output")
    }
}

/// Optional generation hook for the parent integration.
///
/// The handler receives the validated request and a snapshot of the server
/// configuration. It should return quickly (spawn the real pipeline on a
/// worker thread) with a JSON object describing the job; a `"status"` string
/// in that object is surfaced in the HTTP response. Returning `Err` yields
/// HTTP 500 with the error message.
/// Reporter a generation worker uses to publish its final job state.
#[derive(Clone)]
pub struct JobReporter {
    jobs: Arc<Mutex<std::collections::HashMap<String, JobRecord>>>,
}

impl JobReporter {
    /// Mark a job succeeded with its output file name (inside output_dir).
    pub fn succeed(&self, job_id: &str, output_file: &str) {
        if let Ok(mut jobs) = self.jobs.lock() {
            if let Some(rec) = jobs.get_mut(job_id) {
                rec.status = "succeeded".into();
                rec.output = output_file.into();
            }
        }
    }

    /// Mark a job failed with an error message.
    pub fn fail(&self, job_id: &str, error: &str) {
        if let Ok(mut jobs) = self.jobs.lock() {
            if let Some(rec) = jobs.get_mut(job_id) {
                rec.status = "failed".into();
                rec.error = error.into();
            }
        }
    }
}

#[derive(Clone)]
struct JobRecord {
    status: String,
    output: String,
    error: String,
    seed: u64,
}

pub type GenerateHandler = Arc<
    dyn Fn(&GenerateRequest, &StudioConfig, &str, &JobReporter) -> Result<Value, String>
        + Send
        + Sync,
>;

/// Validated parameters for `POST /api/generate`.
#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub caption: String,
    pub lyrics: String,
    pub duration_sec: f32,
    pub seed: u64,
    /// DiT model id: `"2B"` or `"XL"`.
    pub model: String,
    /// LM id: `"none"`, `"0.6B"`, `"1.7B"` or `"4B"`.
    pub lm: String,
    /// One of [`TASKS`].
    pub task: String,
    /// `"ODE"` or `"SDE"`.
    pub sampler: String,
    pub steps: u32,
    /// `"APG"`, `"CFG"` or `"ADG"`.
    pub guidance: String,
    pub guidance_scale: f32,
    pub dcw_enabled: bool,
    /// `"off"`, `"pix"`, `"low"`, `"high"` or `"double"` (see `sampler::Dcw`).
    pub dcw_mode: String,
    pub dcw_scaler: f32,
    pub dcw_high_scaler: f32,
    pub batch: u32,
    /// Source audio path for Cover/Repaint/Extract/Lego/Complete/Flow-Edit/Retake.
    pub source_audio: String,
    pub repaint_start_sec: Option<f32>,
    pub repaint_end_sec: Option<f32>,
    /// Optional LoRA adapter path to apply.
    pub lora_path: String,
}

impl GenerateRequest {
    /// Parse and validate a JSON request body. Unknown fields are ignored;
    /// missing fields fall back to defaults (seed `-1`/absent → fixed 42,
    /// seed `< 0` → time-derived).
    pub fn from_json(v: &Value) -> Result<Self, String> {
        if !v.is_object() {
            return Err("Body phải là một JSON object".into());
        }
        let caption = str_field(v, &["caption", "prompt"]).unwrap_or_default();
        let lyrics = str_field(v, &["lyrics"]).unwrap_or_default();

        let duration_sec = f64_field(v, &["duration_sec", "duration", "audio_duration"]).unwrap_or(30.0);
        if !duration_sec.is_finite() || duration_sec <= 0.0 || duration_sec > 600.0 {
            return Err("duration_sec phải nằm trong khoảng (0, 600]".into());
        }

        let seed = match i64_field(v, &["seed"]) {
            Some(s) if s < 0 => time_seed(),
            Some(s) => s as u64,
            None => 42,
        };

        let model = canonical_model(&str_field(v, &["model", "dit_model"]).unwrap_or_else(|| "2B".into()))?;
        let lm = canonical_lm(&str_field(v, &["lm", "lm_model"]).unwrap_or_else(|| "0.6B".into()))?;
        let task = canonical_task(&str_field(v, &["task"]).unwrap_or_else(|| "Text2Music".into()))?;

        let sampler_raw = str_field(v, &["sampler", "sampler_type"]).unwrap_or_else(|| "ODE".into());
        let sampler = sampler_raw.trim().to_ascii_uppercase();
        if sampler != "ODE" && sampler != "SDE" {
            return Err(format!("sampler không hợp lệ: {sampler_raw} (chỉ nhận ODE/SDE)"));
        }

        let steps = i64_field(v, &["steps", "num_steps"]).unwrap_or(8);
        if !(1..=200).contains(&steps) {
            return Err("steps phải nằm trong khoảng 1..=200".into());
        }

        let guidance_raw =
            str_field(v, &["guidance", "guidance_type"]).unwrap_or_else(|| "APG".into());
        let guidance = guidance_raw.trim().to_ascii_uppercase();
        if !matches!(guidance.as_str(), "APG" | "CFG" | "ADG") {
            return Err(format!(
                "guidance không hợp lệ: {guidance_raw} (chỉ nhận APG/CFG/ADG)"
            ));
        }
        let guidance_scale = f64_field(v, &["guidance_scale"]).unwrap_or(1.0);
        if !guidance_scale.is_finite() || !(0.0..=30.0).contains(&guidance_scale) {
            return Err("guidance_scale phải nằm trong khoảng 0..=30".into());
        }

        let dcw_mode_raw = str_field(v, &["dcw_mode"]).unwrap_or_else(|| "double".into());
        let mut dcw_mode = dcw_mode_raw.trim().to_ascii_lowercase();
        if !matches!(dcw_mode.as_str(), "off" | "pix" | "low" | "high" | "double") {
            return Err(format!(
                "dcw_mode không hợp lệ: {dcw_mode_raw} (chỉ nhận off/pix/low/high/double)"
            ));
        }
        let dcw_enabled = bool_field(v, &["dcw_enabled"]).unwrap_or(dcw_mode != "off");
        if dcw_enabled && dcw_mode == "off" {
            dcw_mode = "double".into();
        }
        let dcw_scaler = f64_field(v, &["dcw_scaler"]).unwrap_or(0.05);
        let dcw_high_scaler = f64_field(v, &["dcw_high_scaler"]).unwrap_or(0.02);
        for (name, s) in [("dcw_scaler", dcw_scaler), ("dcw_high_scaler", dcw_high_scaler)] {
            if !s.is_finite() || !(-2.0..=2.0).contains(&s) {
                return Err(format!("{name} phải nằm trong khoảng -2..=2"));
            }
        }

        let batch = i64_field(v, &["batch", "batch_size"]).unwrap_or(1);
        if !(1..=16).contains(&batch) {
            return Err("batch phải nằm trong khoảng 1..=16".into());
        }

        let repaint_start_sec = opt_seconds(v, &["repaint_start_sec", "repaint_start"])?;
        let repaint_end_sec = opt_seconds(v, &["repaint_end_sec", "repaint_end"])?;
        if let (Some(a), Some(b)) = (repaint_start_sec, repaint_end_sec) {
            if b <= a {
                return Err("repaint_end_sec phải lớn hơn repaint_start_sec".into());
            }
        }

        Ok(Self {
            caption,
            lyrics,
            duration_sec: duration_sec as f32,
            seed,
            model,
            lm,
            task,
            sampler,
            steps: steps as u32,
            guidance,
            guidance_scale: guidance_scale as f32,
            dcw_enabled,
            dcw_mode,
            dcw_scaler: dcw_scaler as f32,
            dcw_high_scaler: dcw_high_scaler as f32,
            batch: batch as u32,
            source_audio: str_field(v, &["source_audio"]).unwrap_or_default(),
            repaint_start_sec,
            repaint_end_sec,
            lora_path: str_field(v, &["lora_path"]).unwrap_or_default(),
        })
    }

    /// Echo of the validated parameters as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "caption": self.caption,
            "lyrics": self.lyrics,
            "duration_sec": self.duration_sec,
            "seed": self.seed,
            "model": self.model,
            "lm": self.lm,
            "task": self.task,
            "sampler": self.sampler,
            "steps": self.steps,
            "guidance": self.guidance,
            "guidance_scale": self.guidance_scale,
            "dcw_enabled": self.dcw_enabled,
            "dcw_mode": self.dcw_mode,
            "dcw_scaler": self.dcw_scaler,
            "dcw_high_scaler": self.dcw_high_scaler,
            "batch": self.batch,
            "source_audio": self.source_audio,
            "repaint_start_sec": self.repaint_start_sec,
            "repaint_end_sec": self.repaint_end_sec,
            "lora_path": self.lora_path,
        })
    }
}

/// Validated parameters for `POST /api/lora/train`.
#[derive(Clone, Debug)]
pub struct LoraTrainRequest {
    pub dataset_path: String,
    pub rank: u32,
    pub lr: f64,
    pub epochs: u32,
    pub output: String,
    /// Base DiT model id: `"2B"` or `"XL"`.
    pub base_model: String,
}

impl LoraTrainRequest {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        if !v.is_object() {
            return Err("Body phải là một JSON object".into());
        }
        let dataset_path =
            str_field(v, &["dataset_path", "dataset_dir", "dataset"]).unwrap_or_default();
        if dataset_path.trim().is_empty() {
            return Err("Thiếu dataset_path (thư mục dữ liệu huấn luyện)".into());
        }
        let rank = i64_field(v, &["rank"]).unwrap_or(16);
        if !(1..=256).contains(&rank) {
            return Err("rank phải nằm trong khoảng 1..=256".into());
        }
        let lr = f64_field(v, &["lr", "learning_rate"]).unwrap_or(1e-4);
        if !lr.is_finite() || lr <= 0.0 || lr >= 1.0 {
            return Err("lr phải nằm trong khoảng (0, 1)".into());
        }
        let epochs = i64_field(v, &["epochs"]).unwrap_or(10);
        if !(1..=1000).contains(&epochs) {
            return Err("epochs phải nằm trong khoảng 1..=1000".into());
        }
        Ok(Self {
            dataset_path,
            rank: rank as u32,
            lr,
            epochs: epochs as u32,
            output: str_field(v, &["output", "output_dir"]).unwrap_or_default(),
            base_model: canonical_model(
                &str_field(v, &["base_model", "model"]).unwrap_or_else(|| "2B".into()),
            )?,
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "dataset_path": self.dataset_path,
            "rank": self.rank,
            "lr": self.lr,
            "epochs": self.epochs,
            "output": self.output,
            "base_model": self.base_model,
        })
    }
}

/// Start the Studio UI server and block forever serving requests.
///
/// `addr` is the bind address (e.g. `"127.0.0.1:8765"`), `model_dir` the
/// checkpoint/registry root, `output_dir` the folder for generated outputs.
pub fn serve(addr: &str, model_dir: PathBuf, output_dir: PathBuf) -> std::io::Result<()> {
    serve_with_config(StudioConfig::new(addr, model_dir, output_dir))
}

/// Start the server from a [`StudioConfig`] (generation echoes accepted jobs).
pub fn serve_with_config(config: StudioConfig) -> std::io::Result<()> {
    serve_with_handler(config, None)
}

/// Start the server with an optional [`GenerateHandler`] for real generation.
pub fn serve_with_handler(
    config: StudioConfig,
    handler: Option<GenerateHandler>,
) -> std::io::Result<()> {
    let listener = TcpListener::bind(&config.addr)?;
    if let Err(e) = std::fs::create_dir_all(&config.output_dir) {
        eprintln!(
            "studio_ui: không tạo được thư mục đầu ra {}: {e}",
            config.output_dir.display()
        );
    }
    println!("ACE-Step Studio UI: http://{}/", config.addr);
    println!("  thư mục mô hình: {}", config.model_dir.display());
    println!("  thư mục đầu ra : {}", config.output_dir.display());

    let state = Arc::new(ServerState {
        config: Mutex::new(config),
        handler,
        next_job: AtomicU64::new(0),
        jobs: Arc::new(Mutex::new(std::collections::HashMap::new())),
        started: Instant::now(),
    });

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || handle_connection(stream, st));
            }
            Err(e) => eprintln!("studio_ui: lỗi chấp nhận kết nối: {e}"),
        }
    }
    Ok(())
}

struct ServerState {
    config: Mutex<StudioConfig>,
    handler: Option<GenerateHandler>,
    next_job: AtomicU64,
    jobs: Arc<Mutex<std::collections::HashMap<String, JobRecord>>>,
    started: Instant,
}

impl ServerState {
    fn config_snapshot(&self) -> StudioConfig {
        match self.config.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn next_job_id(&self, prefix: &str) -> String {
        let n = self.next_job.fetch_add(1, Ordering::SeqCst) + 1;
        format!("{prefix}-{n:06}")
    }
}

// ---------------------------------------------------------------------------
// HTTP plumbing (std only)
// ---------------------------------------------------------------------------

struct Request {
    method: String,
    path: String,
    #[allow(dead_code)]
    query: String,
    #[allow(dead_code)]
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

struct Response {
    status: u16,
    content_type: String,
    body: Vec<u8>,
}

struct HttpError(u16, String);

fn handle_connection(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    match read_request(&mut stream) {
        Ok(req) => {
            let head_only = req.method == "HEAD";
            let resp = route(&state, &req);
            let _ = write_response(&mut stream, &resp, head_only);
        }
        Err(HttpError(0, _)) => {} // client connected and went away
        Err(HttpError(status, msg)) => {
            let resp = error_json(status, &msg);
            let _ = write_response(&mut stream, &resp, false);
        }
    }
}

fn read_request(stream: &mut TcpStream) -> Result<Request, HttpError> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    let header_len = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if let Some(pos) = find_subslice(&buf, b"\n\n") {
            break pos + 2;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpError(431, "Header quá lớn".into()));
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                if buf.is_empty() {
                    return Err(HttpError(0, String::new()));
                }
                return Err(HttpError(400, "Yêu cầu HTTP không đầy đủ".into()));
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) => return Err(HttpError(400, format!("Không đọc được yêu cầu: {e}"))),
        }
    };

    let header_text = String::from_utf8_lossy(&buf[..header_len]).into_owned();
    let mut lines = header_text.lines();
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_ascii_uppercase();
    let target = parts.next().unwrap_or_default().to_string();
    if method.is_empty() || target.is_empty() {
        return Err(HttpError(400, "Dòng yêu cầu HTTP không hợp lệ".into()));
    }
    let mut headers: Vec<(String, String)> = Vec::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    let header_value = |name: &str| -> Option<&str> {
        headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    };

    if header_value("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let content_length: usize = header_value("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if content_length > MAX_BODY_BYTES {
        return Err(HttpError(413, "Body quá lớn".into()));
    }
    let mut body: Vec<u8> = buf[header_len..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => return Err(HttpError(400, "Body HTTP bị cắt ngắn".into())),
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(e) => return Err(HttpError(400, format!("Không đọc được body: {e}"))),
        }
    }
    body.truncate(content_length);

    let (raw_path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target, String::new()),
    };
    Ok(Request {
        method,
        path: percent_decode(&raw_path),
        query,
        headers,
        body,
    })
}

fn write_response(stream: &mut TcpStream, resp: &Response, head_only: bool) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n",
        resp.status,
        status_text(resp.status),
        resp.content_type,
        resp.body.len()
    );
    stream.write_all(head.as_bytes())?;
    head.clear();
    if !head_only && !resp.body.is_empty() {
        stream.write_all(&resp.body)?;
    }
    stream.flush()
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Status",
    }
}

fn json_response(status: u16, v: Value) -> Response {
    Response {
        status,
        content_type: "application/json; charset=utf-8".into(),
        body: v.to_string().into_bytes(),
    }
}

fn error_json(status: u16, msg: &str) -> Response {
    json_response(status, json!({ "ok": false, "error": msg }))
}

fn parse_json_body(req: &Request) -> Result<Value, Response> {
    if req.body.is_empty() {
        return Err(error_json(400, "Thiếu JSON body"));
    }
    serde_json::from_slice(&req.body)
        .map_err(|e| error_json(400, &format!("JSON không hợp lệ: {e}")))
}

// ---------------------------------------------------------------------------
// Routing + handlers
// ---------------------------------------------------------------------------

fn route(state: &ServerState, req: &Request) -> Response {
    let method = req.method.as_str();
    let path = req.path.as_str();
    match (method, path) {
        ("OPTIONS", _) => Response {
            status: 204,
            content_type: "text/plain; charset=utf-8".into(),
            body: Vec::new(),
        },
        ("GET", "/") | ("HEAD", "/") => Response {
            status: 200,
            content_type: "text/html; charset=utf-8".into(),
            body: INDEX_HTML.as_bytes().to_vec(),
        },
        ("GET", "/favicon.ico") => Response {
            status: 204,
            content_type: "image/x-icon".into(),
            body: Vec::new(),
        },
        ("GET", "/api/health") | ("GET", "/health") => json_response(200, health_json(state)),
        ("POST", "/release_task") => handle_release_task(state, req),
        ("POST", "/query_result") => handle_query_result(state, req),
        ("GET", "/v1/audio") => handle_audio(state, req),
        ("GET", "/api/config") => json_response(200, config_json(&state.config_snapshot())),
        ("POST", "/api/config") => handle_config_update(state, req),
        ("GET", "/api/models") => json_response(200, models_json(&state.config_snapshot())),
        ("POST", "/api/generate") => handle_generate(state, req),
        ("POST", "/api/lora/train") => handle_lora_train(state, req),
        ("POST", "/api/verify") => handle_verify(state, req),
        ("GET", p) if p.starts_with("/api/jobs/") => handle_job_status(state, p),
        _ => {
            const KNOWN: &[&str] = &[
                "/",
                "/api/health",
                "/api/config",
                "/api/models",
                "/api/generate",
                "/api/lora/train",
                "/api/verify",
                "/health",
                "/release_task",
                "/query_result",
                "/v1/audio",
            ];
            if KNOWN.contains(&path) {
                error_json(405, &format!("Phương thức {method} không được hỗ trợ cho {path}"))
            } else {
                error_json(404, &format!("Không tìm thấy đường dẫn: {method} {path}"))
            }
        }
    }
}

fn health_json(state: &ServerState) -> Value {
    let cfg = state.config_snapshot();
    json!({
        "ok": true,
        "status": "ok",
        "service": "ACE-Step Rust Native Studio",
        "version": env!("CARGO_PKG_VERSION"),
        "addr": cfg.addr,
        "model_dir": cfg.model_dir.display().to_string(),
        "output_dir": cfg.output_dir.display().to_string(),
        "model_dir_exists": cfg.model_dir.exists(),
        "output_dir_exists": cfg.output_dir.exists(),
        "uptime_sec": state.started.elapsed().as_secs(),
    })
}

fn config_json(cfg: &StudioConfig) -> Value {
    json!({
        "ok": true,
        "addr": cfg.addr,
        "model_dir": cfg.model_dir.display().to_string(),
        "output_dir": cfg.output_dir.display().to_string(),
        "model_dir_exists": cfg.model_dir.exists(),
        "output_dir_exists": cfg.output_dir.exists(),
    })
}

fn handle_config_update(state: &ServerState, req: &Request) -> Response {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if !body.is_object() {
        return error_json(400, "Body phải là một JSON object");
    }
    let mut cfg = match state.config.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(dir) = str_field(&body, &["model_dir"]) {
        if dir.trim().is_empty() {
            return error_json(400, "model_dir không được để trống");
        }
        cfg.model_dir = PathBuf::from(dir);
    }
    if let Some(dir) = str_field(&body, &["output_dir"]) {
        if dir.trim().is_empty() {
            return error_json(400, "output_dir không được để trống");
        }
        cfg.output_dir = PathBuf::from(dir);
        if let Err(e) = std::fs::create_dir_all(&cfg.output_dir) {
            return error_json(
                400,
                &format!("Không tạo được thư mục đầu ra {}: {e}", cfg.output_dir.display()),
            );
        }
    }
    json_response(200, config_json(&cfg))
}

fn models_json(cfg: &StudioConfig) -> Value {
    let root = &cfg.model_dir;
    let present = |rel: &str| root.join(rel).exists();
    let models = json!([
        {
            "id": "2B", "label": "ACE-Step v1.5 Turbo (2B)", "kind": "dit",
            "path": "acestep-v15-turbo",
            "present": present("acestep-v15-turbo/model.safetensors")
        },
        {
            "id": "XL", "label": "ACE-Step XL", "kind": "dit",
            "path": "", "present": false,
            "note": "Chưa có trong registry khóa hiện tại"
        },
        { "id": "none", "label": "Không dùng LM", "kind": "lm", "path": "", "present": true },
        {
            "id": "0.6B", "label": "ACE-Step 5Hz LM 0.6B", "kind": "lm",
            "path": "acestep-5Hz-lm-0.6B",
            "present": present("acestep-5Hz-lm-0.6B/model.safetensors")
        },
        {
            "id": "1.7B", "label": "ACE-Step 5Hz LM 1.7B", "kind": "lm",
            "path": "", "present": false,
            "note": "Chưa có trong registry khóa hiện tại"
        },
        {
            "id": "4B", "label": "ACE-Step 5Hz LM 4B", "kind": "lm",
            "path": "", "present": false,
            "note": "Chưa có trong registry khóa hiện tại"
        },
        {
            "id": "Qwen3-Embedding-0.6B", "label": "Qwen3 Embedding 0.6B (mã hóa văn bản)",
            "kind": "text_encoder", "path": "Qwen3-Embedding-0.6B",
            "present": present("Qwen3-Embedding-0.6B/model.safetensors")
        },
        {
            "id": "vae", "label": "VAE (giải mã âm thanh 48 kHz stereo)",
            "kind": "vae", "path": "vae",
            "present": present("vae/diffusion_pytorch_model.safetensors")
        }
    ]);
    let registry: Vec<Value> = crate::registry::ENTRIES
        .iter()
        .map(|e| {
            json!({
                "rel": e.rel,
                "bytes": e.bytes,
                "required": e.required,
                "present": present(e.rel),
            })
        })
        .collect();
    let mut directories: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                directories.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
        directories.sort();
    }
    json!({
        "ok": true,
        "model_dir": root.display().to_string(),
        "model_dir_exists": root.exists(),
        "models": models,
        "registry": registry,
        "directories": directories,
    })
}

fn handle_generate(state: &ServerState, req: &Request) -> Response {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let gen = match GenerateRequest::from_json(&body) {
        Ok(g) => g,
        Err(e) => return error_json(400, &e),
    };
    let cfg = state.config_snapshot();
    let job_id = state.next_job_id("job");
    if let Ok(mut jobs) = state.jobs.lock() {
        jobs.insert(
            job_id.clone(),
            JobRecord { status: "running".into(), output: String::new(), error: String::new(), seed: gen.seed },
        );
    }
    let base = json!({
        "ok": true,
        "job_id": job_id,
        "params": gen.to_json(),
        "model_dir": cfg.model_dir.display().to_string(),
        "output_dir": cfg.output_dir.display().to_string(),
        "created_at_unix": unix_now(),
    });
    match &state.handler {
        Some(handler) => match handler(&gen, &cfg, &job_id, &JobReporter { jobs: Arc::clone(&state.jobs) }) {
            Ok(extra) => {
                let status = extra
                    .get("status")
                    .and_then(|s| s.as_str())
                    .unwrap_or("accepted")
                    .to_string();
                let mut out = base;
                out["status"] = json!(status);
                out["result"] = extra;
                json_response(202, out)
            }
            Err(e) => {
                JobReporter { jobs: Arc::clone(&state.jobs) }.fail(&job_id, &e);
                error_json(500, &format!("Tạo nhạc thất bại: {e}"))
            }
        },
        None => {
            let mut out = base;
            out["status"] = json!("accepted");
            out["message"] = json!(
                "Đã nhận yêu cầu tạo nhạc. Phần tạo nhạc thật sẽ chạy khi pipeline được nối vào máy chủ này."
            );
            json_response(202, out)
        }
    }
}

/// Step 1 client contract: submit a task, returns `{data:{task_id}}`.
fn handle_release_task(state: &ServerState, req: &Request) -> Response {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let gen = match GenerateRequest::from_json(&body) {
        Ok(g) => g,
        Err(e) => return error_json(400, &e),
    };
    if gen.caption.trim().is_empty() {
        return error_json(400, "Thiếu mô tả nhạc (prompt)");
    }
    if gen.lyrics.trim().is_empty() {
        return error_json(400, "Thiếu lời bài hát (lyrics)");
    }
    let cfg = state.config_snapshot();
    let job_id = state.next_job_id("job");
    if let Ok(mut jobs) = state.jobs.lock() {
        jobs.insert(
            job_id.clone(),
            JobRecord { status: "running".into(), output: String::new(), error: String::new(), seed: gen.seed },
        );
    }
    match &state.handler {
        Some(handler) => {
            let reporter = JobReporter { jobs: Arc::clone(&state.jobs) };
            match handler(&gen, &cfg, &job_id, &reporter) {
                Ok(_) => json_response(200, json!({ "data": { "task_id": job_id }, "code": 200 })),
                Err(e) => {
                    reporter.fail(&job_id, &e);
                    error_json(500, &format!("Tạo nhạc thất bại: {e}"))
                }
            }
        }
        None => {
            JobReporter { jobs: Arc::clone(&state.jobs) }
                .fail(&job_id, "Máy chủ chưa nối pipeline tạo nhạc");
            error_json(503, "Máy chủ chưa nối pipeline tạo nhạc")
        }
    }
}

/// Step 1 client contract: poll `{task_id_list}`; status 1=succeeded, 2=failed.
fn handle_query_result(state: &ServerState, req: &Request) -> Response {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let ids: Vec<String> = body
        .get("task_id_list")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let jobs = match state.jobs.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let data: Vec<Value> = ids
        .iter()
        .map(|id| {
            let rec = jobs.get(id);
            let (status, result) = match rec {
                Some(r) if r.status == "succeeded" => (
                    1,
                    json!([{ "file": format!("/v1/audio?path={}", r.output), "seed_value": r.seed }]).to_string(),
                ),
                Some(r) if r.status == "failed" => (2, "[]".to_string()),
                _ => (0, "[]".to_string()),
            };
            json!({ "task_id": id, "status": status, "result": result })
        })
        .collect();
    json_response(200, json!({ "data": data, "code": 200 }))
}

fn handle_job_status(state: &ServerState, path: &str) -> Response {
    let id = percent_decode(path.trim_start_matches("/api/jobs/"));
    let jobs = match state.jobs.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    match jobs.get(&id) {
        Some(r) => json_response(
            200,
            json!({
                "ok": true, "job_id": id, "status": r.status,
                "output": r.output, "error": r.error, "seed": r.seed,
                "audio_url": if r.output.is_empty() { Value::Null } else { json!(format!("/v1/audio?path={}", r.output)) },
            }),
        ),
        None => error_json(404, "Không tìm thấy job"),
    }
}

/// Serve a generated WAV from the output directory (basename only).
fn handle_audio(state: &ServerState, req: &Request) -> Response {
    let cfg = state.config_snapshot();
    let raw = req
        .query
        .split('&')
        .find_map(|kv| kv.strip_prefix("path="))
        .unwrap_or_default();
    let decoded = percent_decode(raw);
    let name = std::path::Path::new(&decoded)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.is_empty() || !name.to_ascii_lowercase().ends_with(".wav") {
        return error_json(400, "Tham số path không hợp lệ");
    }
    match std::fs::read(cfg.output_dir.join(&name)) {
        Ok(bytes) => Response { status: 200, content_type: "audio/wav".into(), body: bytes },
        Err(_) => error_json(404, "Không tìm thấy file âm thanh"),
    }
}

fn handle_lora_train(state: &ServerState, req: &Request) -> Response {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let mut train = match LoraTrainRequest::from_json(&body) {
        Ok(t) => t,
        Err(e) => return error_json(400, &e),
    };
    let cfg = state.config_snapshot();
    if train.output.trim().is_empty() {
        train.output = cfg.output_dir.join("lora").display().to_string();
    }
    json_response(
        202,
        json!({
            "ok": true,
            "job_id": state.next_job_id("lora"),
            "status": "accepted",
            "message": "Đã nhận yêu cầu huấn luyện LoRA. Phần huấn luyện thật sẽ chạy khi trainer được nối vào máy chủ này.",
            "params": train.to_json(),
            "model_dir": cfg.model_dir.display().to_string(),
            "created_at_unix": unix_now(),
        }),
    )
}

fn handle_verify(state: &ServerState, req: &Request) -> Response {
    let cfg = state.config_snapshot();
    let mut model_dir = cfg.model_dir.clone();
    if !req.body.is_empty() {
        match serde_json::from_slice::<Value>(&req.body) {
            Ok(body) => {
                if let Some(dir) = str_field(&body, &["model_dir"]) {
                    if dir.trim().is_empty() {
                        return error_json(400, "model_dir không được để trống");
                    }
                    model_dir = PathBuf::from(dir);
                }
            }
            Err(e) => return error_json(400, &format!("JSON không hợp lệ: {e}")),
        }
    }
    if !model_dir.exists() {
        return error_json(
            400,
            &format!("Thư mục mô hình không tồn tại: {}", model_dir.display()),
        );
    }
    // NOTE: verify hashes multi-GB checkpoint files; it runs on this
    // connection's thread so other requests stay responsive.
    match crate::registry::verify(&model_dir, &[]) {
        Ok(lines) => {
            let lines: Vec<Value> = lines
                .iter()
                .map(|l| json!({ "rel": l.rel, "status": l.status }))
                .collect();
            json_response(
                200,
                json!({
                    "ok": true,
                    "model_dir": model_dir.display().to_string(),
                    "count": lines.len(),
                    "lines": lines,
                }),
            )
        }
        Err(e) => json_response(
            422,
            json!({
                "ok": false,
                "model_dir": model_dir.display().to_string(),
                "error": e,
                "lines": [],
            }),
        ),
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn str_field(v: &Value, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|k| v.get(k).and_then(|x| x.as_str()).map(|s| s.to_string()))
}

fn f64_field(v: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| v.get(k).and_then(|x| x.as_f64()))
}

fn i64_field(v: &Value, keys: &[&str]) -> Option<i64> {
    keys.iter().find_map(|k| v.get(k).and_then(|x| x.as_i64()))
}

fn bool_field(v: &Value, keys: &[&str]) -> Option<bool> {
    keys.iter().find_map(|k| v.get(k).and_then(|x| x.as_bool()))
}

fn opt_seconds(v: &Value, keys: &[&str]) -> Result<Option<f32>, String> {
    match f64_field(v, keys) {
        None => Ok(None),
        Some(s) if s.is_finite() && s >= 0.0 => Ok(Some(s as f32)),
        Some(_) => Err(format!("{} phải là số giây >= 0", keys[0])),
    }
}

fn canonical_model(raw: &str) -> Result<String, String> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "2B" => Ok("2B".into()),
        "XL" => Ok("XL".into()),
        _ => Err(format!("model không hợp lệ: {raw} (chỉ nhận 2B/XL)")),
    }
}

fn canonical_lm(raw: &str) -> Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "none" => Ok("none".into()),
        "0.6b" => Ok("0.6B".into()),
        "1.7b" => Ok("1.7B".into()),
        "4b" => Ok("4B".into()),
        _ => Err(format!("lm không hợp lệ: {raw} (chỉ nhận none/0.6B/1.7B/4B)")),
    }
}

fn canonical_task(raw: &str) -> Result<String, String> {
    let key = raw.trim().to_ascii_lowercase();
    let canonical = match key.as_str() {
        "text2music" => "Text2Music",
        "cover" => "Cover",
        "repaint" => "Repaint",
        "extract" => "Extract",
        "lego" => "Lego",
        "complete" => "Complete",
        "flow-edit" | "flowedit" | "flow_edit" => "Flow-Edit",
        "retake" => "Retake",
        _ => {
            return Err(format!(
                "task không hợp lệ: {raw} (chỉ nhận {})",
                TASKS.join("/")
            ))
        }
    };
    Ok(canonical.into())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn time_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------------------------------------------------------------------------
// Embedded single-page UI (Vietnamese labels, no external assets)
// ---------------------------------------------------------------------------

/// The embedded Studio UI page served at `GET /`.
pub const INDEX_HTML: &str = r##"<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bước 1 — Tạo nhạc · ACE-Step Rust Native</title>
<style>
  :root{--bg:#101218;--panel:#171a23;--panel2:#1e2230;--line:#2b3044;--text:#e8eaf2;--muted:#9aa1b8;--accent:#f5b942;--accent2:#57c7ff;--ok:#3ddc84;--err:#ff6b6b;--radius:12px}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
  header{padding:20px 28px 8px;display:flex;flex-wrap:wrap;gap:12px;align-items:center}
  header h1{margin:0;font-size:22px}
  header .sub{color:var(--muted);font-size:13px}
  .badge{margin-left:auto;font-size:12px;padding:5px 12px;border-radius:999px;border:1px solid var(--line);background:var(--panel);color:var(--muted)}
  .badge.ok{color:var(--ok);border-color:var(--ok)}
  .badge.err{color:var(--err);border-color:var(--err)}
  main{padding:14px 28px 36px;max-width:980px}
  section{background:var(--panel2);border:1px solid var(--line);border-radius:var(--radius);padding:22px}
  h2{margin:0 0 14px;font-size:17px}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}
  .field{display:flex;flex-direction:column;gap:6px}
  .field.wide{grid-column:1/-1}
  label{font-size:13px;color:var(--muted)}
  label b{color:var(--text);font-weight:600}
  input,select,textarea{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:9px 11px;font-size:14px;width:100%}
  textarea{min-height:96px;resize:vertical}
  input:focus,select:focus,textarea:focus{outline:2px solid var(--accent2);border-color:transparent}
  .row{display:flex;gap:10px;align-items:center}
  .row input{flex:1}
  .actions{display:flex;gap:10px;margin-top:20px;flex-wrap:wrap;align-items:center}
  button.primary{background:var(--accent);color:#17130a;border:none;border-radius:9px;padding:11px 26px;font-size:15px;font-weight:700;cursor:pointer}
  button.primary:disabled{opacity:.55;cursor:wait}
  button.ghost{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:9px;padding:10px 18px;font-size:14px;cursor:pointer}
  .hint{color:var(--muted);font-size:13px}
  .status{margin-top:14px;font-size:14px}
  .status.ok{color:var(--ok)} .status.err{color:var(--err)}
  .take{margin-top:16px;background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:14px}
  .take .name{font-size:14px;margin-bottom:8px}
  .take audio{width:100%}
  .take a{color:var(--accent2);font-size:13px}
  details{margin-top:18px}
  summary{color:var(--muted);cursor:pointer;font-size:13px}
</style>
</head>
<body>
<header>
  <div>
    <h1>Bước 1 — Tạo nhạc</h1>
    <div class="sub">ACE-Step Rust Native · giao diện Bước 1 chạy ngay trong chương trình Rust</div>
  </div>
  <div id="healthBadge" class="badge">Đang kiểm tra máy chủ…</div>
</header>

<main>
  <section>
    <h2>Tạo nhạc</h2>
    <div class="grid">
      <div class="field wide">
        <label for="prompt"><b>Mô tả nhạc</b> (Prompt)</label>
        <textarea id="prompt" placeholder="Ví dụ: bản ballad piano nhẹ nhàng, giọng nữ trầm ấm, điệp khúc bắt tai"></textarea>
      </div>
      <div class="field wide">
        <label for="lyrics"><b>Lời bài hát</b> (Lyrics)</label>
        <textarea id="lyrics" placeholder="[Verse]&#10;...&#10;[Chorus]&#10;..."></textarea>
      </div>
      <div class="field">
        <label for="duration"><b>Thời lượng</b> (giây)</label>
        <input id="duration" type="number" min="10" max="600" step="1" value="30">
      </div>
      <div class="field">
        <label for="batch"><b>Số bản</b> (Batch)</label>
        <input id="batch" type="number" min="1" max="8" step="1" value="1">
      </div>
      <div class="field">
        <label for="lang"><b>Ngôn ngữ hát</b></label>
        <select id="lang">
          <option value="vi" selected>Tiếng Việt</option>
          <option value="en">English</option>
          <option value="zh">中文</option>
          <option value="ja">日本語</option>
          <option value="ko">한국어</option>
        </select>
      </div>
      <div class="field">
        <label for="seed"><b>Hạt giống</b> (Seed)</label>
        <div class="row">
          <input id="seed" type="number" step="1" value="42">
          <button type="button" class="ghost" id="btnRandomSeed">Ngẫu nhiên</button>
        </div>
      </div>
    </div>

    <details>
      <summary>Tùy chọn nâng cao</summary>
      <div class="grid" style="margin-top:12px">
        <div class="field">
          <label for="model"><b>Mô hình DiT</b></label>
          <select id="model">
            <option value="2B" selected>Turbo 2B</option>
            <option value="XL">XL</option>
          </select>
        </div>
        <div class="field">
          <label for="lm"><b>Mô hình LM</b></label>
          <select id="lm">
            <option value="none">Không dùng LM</option>
            <option value="0.6B" selected>LM 0.6B</option>
            <option value="1.7B">LM 1.7B</option>
            <option value="4B">LM 4B</option>
          </select>
        </div>
        <div class="field">
          <label for="steps"><b>Số bước</b> (Steps)</label>
          <input id="steps" type="number" min="1" max="200" step="1" value="8">
        </div>
      </div>
    </details>

    <div class="actions">
      <button type="button" class="primary" id="btnGenerate">Tạo nhạc</button>
      <span class="hint">Bài tạo xong sẽ hiện trình phát và nút tải xuống ngay tại đây.</span>
    </div>
    <div id="status" class="status"></div>
    <div id="takes"></div>
  </section>
</main>

<script>
"use strict";
/* Bước 1 client — adapted from the LyricWave Step 1 panel client
   (src/10b_acestep.js). Same contract, but the base is this Rust
   server itself instead of the Python service on port 8001. */
var $ = function (id) { return document.getElementById(id); };

function cleanLyrics(text) {
  var out = [];
  String(text || "").split(/\r?\n/).forEach(function (raw) {
    var line = raw.replace(/^\s*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]\s*/, "");
    if (/^\s*#/.test(line)) return;
    if (/^\s*\[interlude/i.test(line)) { out.push("[Instrumental]"); return; }
    out.push(line.split("|")[0].replace(/\*/g, "").replace(/\//g, " ").trim());
  });
  return out.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

function buildPayload() {
  return {
    prompt: $("prompt").value.trim(),
    lyrics: cleanLyrics($("lyrics").value),
    audio_duration: Math.min(600, Math.max(10, Number($("duration").value) || 30)),
    batch_size: Math.min(8, Math.max(1, Math.round(Number($("batch").value) || 1))),
    audio_format: "wav",
    vocal_language: $("lang").value,
    seed: Number($("seed").value) || 42,
    model: $("model").value,
    lm: $("lm").value,
    steps: Number($("steps").value) || 8,
    thinking: false
  };
}

function unwrap(json) {
  if (json && typeof json === "object" && "data" in json) {
    if (json.code && json.code !== 200) throw new Error(String(json.error || ("code " + json.code)));
    return json.data;
  }
  return json;
}

async function postJson(path, body) {
  var res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  var json = await res.json().catch(function () { return null; });
  if (!res.ok) throw new Error((json && json.error) || ("HTTP " + res.status));
  return json;
}

function parseQuery(json, taskId) {
  var data = unwrap(json);
  var list = Array.isArray(data) ? data : (data ? [data] : []);
  var item = list.filter(function (x) { return x && String(x.task_id || "") === String(taskId); })[0] || list[0];
  if (!item) return { state: "running", takes: [] };
  var status = Number(item.status);
  if (status === 2) return { state: "failed", takes: [] };
  if (status !== 1) return { state: "running", takes: [] };
  var result = item.result;
  if (typeof result === "string") { try { result = JSON.parse(result); } catch (e) { result = []; } }
  var takes = (Array.isArray(result) ? result : [result]).filter(function (x) { return x && x.file; })
    .map(function (x) { return { url: x.file, seed: x.seed_value || "" }; });
  return { state: takes.length ? "succeeded" : "failed", takes: takes };
}

function setStatus(text, cls) {
  var el = $("status");
  el.textContent = text;
  el.className = "status" + (cls ? " " + cls : "");
}

function showTakes(takes) {
  var box = $("takes");
  box.innerHTML = "";
  takes.forEach(function (t, i) {
    var div = document.createElement("div");
    div.className = "take";
    var name = "Bản " + (i + 1) + (t.seed !== "" ? " · seed " + t.seed : "");
    div.innerHTML = '<div class="name"></div><audio controls preload="metadata"></audio><div><a download>Tải WAV xuống</a></div>';
    div.querySelector(".name").textContent = name;
    div.querySelector("audio").src = t.url;
    var a = div.querySelector("a");
    a.href = t.url;
    a.setAttribute("download", "acestep-take-" + (i + 1) + ".wav");
    box.appendChild(div);
  });
}

async function generate() {
  var payload = buildPayload();
  if (!payload.prompt) { setStatus("Hãy nhập mô tả nhạc trước.", "err"); return; }
  if (!payload.lyrics) { setStatus("Hãy nhập lời bài hát trước.", "err"); return; }
  var btn = $("btnGenerate");
  btn.disabled = true;
  $("takes").innerHTML = "";
  try {
    setStatus("Đang gửi yêu cầu tạo nhạc…");
    var release = unwrap(await postJson("/release_task", payload));
    var taskId = release && (release.task_id || release.id);
    if (!taskId) throw new Error("Máy chủ không trả mã bài");
    setStatus("Đang tạo nhạc… (mã bài " + taskId + ")");
    for (var poll = 1; poll <= 1200; poll++) {
      await new Promise(function (r) { setTimeout(r, 3000); });
      var q = parseQuery(await postJson("/query_result", { task_id_list: [taskId] }), taskId);
      if (q.state === "failed") throw new Error("Tạo nhạc thất bại");
      if (q.state === "succeeded") {
        setStatus("Tạo nhạc xong.", "ok");
        showTakes(q.takes);
        return;
      }
      setStatus("Đang tạo nhạc… (" + poll + ")");
    }
    throw new Error("Hết thời gian chờ tạo nhạc");
  } catch (e) {
    setStatus("Lỗi: " + e.message, "err");
  } finally {
    btn.disabled = false;
  }
}

async function checkHealth() {
  var badge = $("healthBadge");
  try {
    var res = await fetch("/health");
    if (res.ok) { badge.textContent = "Máy chủ Rust đang chạy"; badge.className = "badge ok"; return; }
    throw new Error("HTTP " + res.status);
  } catch (e) {
    badge.textContent = "Chưa nối được máy chủ"; badge.className = "badge err";
  }
}

$("btnGenerate").addEventListener("click", generate);
$("btnRandomSeed").addEventListener("click", function () { $("seed").value = Math.floor(Math.random() * 1000000000); });
checkHealth();
setInterval(checkHealth, 15000);
</script>
</body>
</html>
"##;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> ServerState {
        ServerState {
            config: Mutex::new(StudioConfig::new(
                "127.0.0.1:0",
                "checkpoint-does-not-exist",
                "output",
            )),
            handler: None,
            next_job: AtomicU64::new(0),
            jobs: Arc::new(Mutex::new(std::collections::HashMap::new())),
            started: Instant::now(),
        }
    }

    fn request(method: &str, path: &str, body: &str) -> Request {
        Request {
            method: method.into(),
            path: path.into(),
            query: String::new(),
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
        }
    }

    #[test]
    fn generate_defaults_and_echo() {
        let v: Value = serde_json::from_str(
            r#"{"caption":"piano","lyrics":"la","duration_sec":12.5,"seed":7,
                "model":"xl","lm":"0.6b","task":"flowedit","sampler":"sde",
                "steps":20,"guidance":"cfg","guidance_scale":3.5,
                "dcw_mode":"high","dcw_scaler":0.1,"batch":2}"#,
        )
        .unwrap();
        let gen = GenerateRequest::from_json(&v).unwrap();
        assert_eq!(gen.model, "XL");
        assert_eq!(gen.lm, "0.6B");
        assert_eq!(gen.task, "Flow-Edit");
        assert_eq!(gen.sampler, "SDE");
        assert_eq!(gen.guidance, "CFG");
        assert!(gen.dcw_enabled);
        let echo = gen.to_json();
        assert_eq!(echo["seed"], 7);
        assert_eq!(echo["batch"], 2);
    }

    #[test]
    fn generate_rejects_bad_values() {
        let bad_task: Value = serde_json::from_str(r#"{"task":"Dance"}"#).unwrap();
        assert!(GenerateRequest::from_json(&bad_task).is_err());
        let bad_duration: Value = serde_json::from_str(r#"{"duration_sec":0}"#).unwrap();
        assert!(GenerateRequest::from_json(&bad_duration).is_err());
        let bad_range: Value =
            serde_json::from_str(r#"{"repaint_start_sec":10,"repaint_end_sec":5}"#).unwrap();
        assert!(GenerateRequest::from_json(&bad_range).is_err());
    }

    #[test]
    fn lora_requires_dataset() {
        let v: Value = serde_json::from_str(r#"{"rank":8}"#).unwrap();
        assert!(LoraTrainRequest::from_json(&v).is_err());
        let ok: Value =
            serde_json::from_str(r#"{"dataset_path":"data","rank":8,"lr":0.001,"epochs":3}"#)
                .unwrap();
        let train = LoraTrainRequest::from_json(&ok).unwrap();
        assert_eq!(train.rank, 8);
        assert_eq!(train.base_model, "2B");
    }

    #[test]
    fn routes_health_models_generate_verify() {
        let state = test_state();

        let health = route(&state, &request("GET", "/api/health", ""));
        assert_eq!(health.status, 200);

        let models = route(&state, &request("GET", "/api/models", ""));
        assert_eq!(models.status, 200);
        let models: Value = serde_json::from_slice(&models.body).unwrap();
        assert_eq!(models["models"][0]["id"], "2B");
        assert_eq!(models["models"][0]["present"], false);

        let gen = route(
            &state,
            &request("POST", "/api/generate", r#"{"caption":"test","seed":1}"#),
        );
        assert_eq!(gen.status, 202);
        let gen: Value = serde_json::from_slice(&gen.body).unwrap();
        assert_eq!(gen["status"], "accepted");
        assert_eq!(gen["params"]["caption"], "test");
        assert_eq!(gen["job_id"], "job-000001");

        // Missing model dir -> 400 JSON error, not a panic.
        let verify = route(&state, &request("POST", "/api/verify", "{}"));
        assert_eq!(verify.status, 400);

        let missing = route(&state, &request("GET", "/nope", ""));
        assert_eq!(missing.status, 404);
        let wrong_method = route(&state, &request("GET", "/api/generate", ""));
        assert_eq!(wrong_method.status, 405);

        let index = route(&state, &request("GET", "/", ""));
        assert_eq!(index.status, 200);
        assert!(String::from_utf8_lossy(&index.body).contains("Tạo nhạc"));

        // Step 1 client contract: health alias, release without pipeline -> 503,
        // query of an unknown task reports running, audio rejects bad paths.
        let health_alias = route(&state, &request("GET", "/health", ""));
        assert_eq!(health_alias.status, 200);
        let release = route(
            &state,
            &request("POST", "/release_task", r#"{"prompt":"piano","lyrics":"la","audio_duration":10}"#),
        );
        assert_eq!(release.status, 503);
        let query = route(
            &state,
            &request("POST", "/query_result", r#"{"task_id_list":["job-000099"]}"#),
        );
        assert_eq!(query.status, 200);
        let query: Value = serde_json::from_slice(&query.body).unwrap();
        assert_eq!(query["data"][0]["status"], 0);
        let mut audio_req = request("GET", "/v1/audio", "");
        audio_req.query = "path=../secret.txt".into();
        assert_eq!(route(&state, &audio_req).status, 400);
    }
}
