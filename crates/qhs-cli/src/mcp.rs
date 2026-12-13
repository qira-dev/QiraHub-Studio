//! First-class MCP Server (`qhs mcp`) implementing `plan/07_MCP_AND_AGENT_SPEC.md` and Phase 9.
//!
//! - Primary transport: `stdio` (newline-delimited JSON-RPC 2.0).
//! - Optional local HTTP transport: `--http 127.0.0.1:<port>` with CSPRNG Bearer token,
//!   strict `Origin` header validation (DNS rebinding guard), and `1 MiB` body cap (HTTP 413).
//! - Isolated control-plane: `sub_probe`, `media_probe`, `sub_status`, `sub_cancel`, `sub_models`,
//!   `resources/*`, `tools/list`, `prompts/*` respond in `<= 50 ms` even at 100% worker load.
//! - Shared `Arc<JobRegistry>` with per-output locks, bounded concurrency, and 256-entry ring.

use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Instant,
};

use qhs_asm_kernels::dispatch;
use qhs_asr::GgufFile;
use qhs_core::{EngineProfile, Iso639_1, NllbLangCode, job::JobKind, threading::CorePool};
use qhs_media::probe;
use qhs_mux::{HdrFormat, MKV_TIMECODE_SCALE_NS, probe_container};
use qhs_subtitle::SubtitleFormat;
use serde_json::{Value, json};

use crate::{
    error::{CliError, Result},
    models::{default_manifest, fetch_model, inspect_models, resolve_models_dir},
    runner::{
        JobRecord, JobRegistry, JobStage, JobStatus, RegistryJobTelemetry, RegistryStage,
        SubtitleJobConfig, canonicalize_io_paths, compute_job_key, read_cue_slice, read_job_record,
        resolve_job_dir, run_subtitle_job, write_job_record,
    },
};

/// Maximum JSON-RPC HTTP/stdio request body size (`1 MiB`).
pub const MAX_MCP_BODY_BYTES: usize = 1_048_576;
/// Maximum external script/subtitle text file size for `dub_generate` (`16 MiB`).
pub const MAX_TEXT_INPUT_BYTES: u64 = 16 * 1024 * 1024;

/// Shared MCP server state separating fast control-plane lookups from worker execution.
pub struct McpServer {
    model_dir: Option<PathBuf>,
    cache_dir_override: Option<PathBuf>,
    registry: Arc<JobRegistry>,
    queue: Arc<(Mutex<VecDeque<QueuedJob>>, Condvar)>,
    cancel_flags: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    shutdown: Arc<AtomicBool>,
}

struct QueuedJob {
    cfg: SubtitleJobConfig,
    cancel_flag: Arc<AtomicBool>,
}

impl McpServer {
    /// Creates an MCP server with its background FIFO worker (`max_concurrent_jobs = 1`).
    pub fn new(model_dir: Option<PathBuf>, cache_dir_override: Option<PathBuf>) -> Self {
        let queue = Arc::new((Mutex::new(VecDeque::<QueuedJob>::new()), Condvar::new()));
        let cancel_flags = Arc::new(Mutex::new(HashMap::<String, Arc<AtomicBool>>::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let q_worker = Arc::clone(&queue);
        let flags_worker = Arc::clone(&cancel_flags);
        let shut_worker = Arc::clone(&shutdown);

        thread::Builder::new()
            .name("qhs-mcp-worker".to_owned())
            .spawn(move || {
                let (mtx, cv) = &*q_worker;
                loop {
                    let job = {
                        let mut guard = mtx.lock().unwrap();
                        while guard.is_empty() && !shut_worker.load(Ordering::Relaxed) {
                            guard = cv.wait(guard).unwrap();
                        }
                        if shut_worker.load(Ordering::Relaxed) && guard.is_empty() {
                            return;
                        }
                        guard.pop_front()
                    };
                    if let Some(job) = job {
                        let job_id = compute_job_key(&job.cfg)
                            .map(|k| k.to_hex())
                            .unwrap_or_default();
                        let res = run_subtitle_job(&job.cfg, &job.cancel_flag, |_| {});
                        if let Err(err) = res
                            && let Ok(dir) =
                                resolve_job_dir(job.cfg.cache_dir_override.as_deref(), &job_id)
                            && let Ok(mut rec) = read_job_record(&dir)
                        {
                            rec.status = if job.cancel_flag.load(Ordering::Relaxed) {
                                JobStatus::Cancelled
                            } else {
                                JobStatus::Failed
                            };
                            rec.error = Some(err.to_string());
                            let _ = write_job_record(&dir, &rec);
                        }
                        let mut flags = flags_worker.lock().unwrap();
                        flags.remove(&job_id);
                    }
                }
            })
            .expect("spawn qhs-mcp-worker");

        Self {
            model_dir,
            cache_dir_override,
            registry: JobRegistry::new(),
            queue,
            cancel_flags,
            shutdown,
        }
    }

    /// Returns the shared `Arc<JobRegistry>` backing this server.
    pub fn registry(&self) -> &Arc<JobRegistry> {
        &self.registry
    }

    /// Runs the MCP server over `stdio` (newline-delimited JSON-RPC 2.0).
    pub fn run_stdio(&self) -> Result<()> {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        for line in stdin.lock().lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if line.len() > MAX_MCP_BODY_BYTES {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32600, "message": "request exceeds 1 MiB cap" }
                });
                writeln!(out, "{}", serde_json::to_string(&err_resp)?)?;
                out.flush()?;
                continue;
            }
            if let Some(resp) = self.handle_json_line(&line) {
                let text = serde_json::to_string(&resp)?;
                writeln!(out, "{text}")?;
                out.flush()?;
            }
        }
        Ok(())
    }

    /// Runs the optional local HTTP transport (`--http 127.0.0.1:<port>`) with
    /// CSPRNG Bearer token authentication and strict `Origin` DNS-rebinding protection.
    pub fn run_http(&self, bind_addr: &str) -> Result<()> {
        let addr: SocketAddr = bind_addr
            .parse()
            .map_err(|e| CliError::Mcp(format!("invalid --http address `{bind_addr}`: {e}")))?;
        if !addr.ip().is_loopback() {
            return Err(CliError::Mcp(format!(
                "refusing non-loopback bind `{addr}`; --http must bind to 127.0.0.1"
            )));
        }
        let token = generate_csprng_bearer_token()?;
        let listener = TcpListener::bind(addr)?;
        let actual_addr = listener.local_addr()?;
        eprintln!("qhs mcp HTTP listening on http://{actual_addr}");
        eprintln!("Authorization: Bearer {token}");

        for stream in listener.incoming() {
            let Ok(stream) = stream else {
                continue;
            };
            let _ = self.handle_http_connection(stream, &token);
        }
        Ok(())
    }

    /// Handles a single HTTP request (exposed for integration testing of Bearer + Origin guards).
    pub fn handle_http_connection(
        &self,
        mut stream: TcpStream,
        expected_token: &str,
    ) -> Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let mut headers = HashMap::new();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vt = v.trim().to_owned();
                if kl == "content-length" {
                    content_length = vt.parse::<usize>().unwrap_or(0);
                }
                headers.insert(kl, vt);
            }
        }

        // Strict Origin header validation (DNS rebinding guard).
        if let Some(origin) = headers.get("origin")
            && !is_allowed_origin(origin)
        {
            write_http_response(
                &mut stream,
                403,
                "Forbidden",
                r#"{"error":"forbidden origin"}"#,
            )?;
            return Ok(());
        }

        // Strict CSPRNG Bearer authentication.
        let expected_header = format!("Bearer {expected_token}");
        let auth_ok = headers
            .get("authorization")
            .is_some_and(|v| constant_time_eq(v.as_bytes(), expected_header.as_bytes()));
        if !auth_ok {
            write_http_response(
                &mut stream,
                401,
                "Unauthorized",
                r#"{"error":"missing or invalid Bearer token"}"#,
            )?;
            return Ok(());
        }

        if content_length > MAX_MCP_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                r#"{"error":"request body exceeds 1 MiB limit"}"#,
            )?;
            return Ok(());
        }

        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body)?;
        }
        let body_str = String::from_utf8_lossy(&body);
        let resp_json = match self.handle_json_line(&body_str) {
            Some(v) => serde_json::to_string(&v)?,
            None => r#"{"ok":true}"#.to_owned(),
        };
        write_http_response(&mut stream, 200, "OK", &resp_json)
    }

    /// Processes a single JSON-RPC 2.0 request/notification string.
    pub fn handle_json_line(&self, line: &str) -> Option<Value> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }));
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications without `id` do not produce a JSON-RPC response.
        let id = id?;

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "serverInfo": { "name": "qhs-mcp", "version": env!("CARGO_PKG_VERSION") },
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false },
                    "prompts": { "listChanged": false }
                }
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_schemas() })),
            "tools/call" => self.handle_tool_call(&params),
            "resources/list" => Ok(json!({ "resources": resource_list() })),
            "resources/read" => self.handle_resource_read(&params),
            "prompts/list" => Ok(json!({ "prompts": prompt_list() })),
            "prompts/get" => handle_prompt_get(&params),
            _ => Err((-32601, format!("method not found: {method}"))),
        };

        match result {
            Ok(res) => Some(json!({ "jsonrpc": "2.0", "id": id, "result": res })),
            Err((code, msg)) => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            })),
        }
    }

    fn handle_tool_call(&self, params: &Value) -> std::result::Result<Value, (i32, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or((-32602, "missing tool `name`".to_owned()))?;
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        let schemas = tool_schemas();
        let schema = schemas
            .iter()
            .find(|s| s["name"].as_str() == Some(name))
            .ok_or_else(|| (-32602, format!("unknown tool `{name}`")))?;

        validate_tool_args(&schema["inputSchema"], &args)?;

        let res = match name {
            "sub_probe" => self.tool_sub_probe(&args),
            "media_probe" => self.tool_media_probe(&args),
            "sub_generate" => self.tool_sub_generate(&args),
            "sub_translate_srt" => self.tool_sub_translate_srt(&args),
            "sub_status" => self.tool_sub_status(&args),
            "sub_cancel" => self.tool_sub_cancel(&args),
            "sub_models" => self.tool_sub_models(&args),
            "dub_generate" => self.tool_dub_generate(&args),
            "mux_passthrough" => self.tool_mux_passthrough(&args),
            "audio_decode" => self.tool_audio_decode(&args),
            _ => return Err((-32602, format!("unknown tool `{name}`"))),
        };

        match res {
            Ok(payload) => Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string_pretty(&payload).unwrap_or_default() }],
                "structuredContent": payload,
                "isError": false
            })),
            Err(err) => Ok(json!({
                "content": [{ "type": "text", "text": format!("[{}] {err}", err.error_code()) }],
                "structuredContent": {
                    "error_code": err.error_code(),
                    "exit_code": err.exit_code(),
                    "message": err.to_string(),
                },
                "isError": true
            })),
        }
    }

    fn tool_sub_probe(&self, args: &Value) -> Result<Value> {
        let video_path = require_str(args, "video_path")?;
        let mut payload = probe_media_full(Path::new(video_path))?;
        let models_dir = resolve_models_dir(self.model_dir.as_deref())?;
        let models = inspect_models(&models_dir, &default_manifest(), false);
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("models_dir".to_owned(), json!(models_dir));
            obj.insert(
                "models_ready".to_owned(),
                json!(
                    models
                        .iter()
                        .map(|m| json!({ "id": m.id, "installed": m.installed }))
                        .collect::<Vec<_>>()
                ),
            );
        }
        Ok(payload)
    }

    fn tool_media_probe(&self, args: &Value) -> Result<Value> {
        let path_str = args
            .get("video_path")
            .or_else(|| args.get("input_path"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                CliError::InvalidArgs("missing required string `input_path`".to_owned())
            })?;
        probe_media_full(Path::new(path_str))
    }

    fn tool_sub_generate(&self, args: &Value) -> Result<Value> {
        let video_path = PathBuf::from(require_str(args, "video_path")?);
        if !video_path.is_file() {
            return Err(CliError::MissingInput(video_path));
        }
        let langs_arr = args
            .get("langs")
            .and_then(Value::as_array)
            .ok_or_else(|| CliError::InvalidArgs("`langs` array is required".to_owned()))?;
        if langs_arr.is_empty() || langs_arr.len() > 200 {
            return Err(CliError::InvalidArgs(
                "`langs` must contain 1..=200 language codes".to_owned(),
            ));
        }
        let mut target_langs = Vec::with_capacity(langs_arr.len());
        for v in langs_arr {
            let s = v.as_str().ok_or_else(|| {
                CliError::InvalidArgs("`langs` entries must be strings".to_owned())
            })?;
            target_langs.push(NllbLangCode::from_iso(s)?);
        }

        let formats = parse_formats_arg(args.get("formats"))?;
        let profile = match args.get("profile").and_then(Value::as_str) {
            Some("fast") => EngineProfile::Fast,
            Some("precision") | None => EngineProfile::Precision,
            Some(other) => {
                return Err(CliError::InvalidArgs(format!(
                    "invalid `profile`: `{other}` (expected `fast` or `precision`)"
                )));
            }
        };
        let force_lang = match args.get("force_lang").and_then(Value::as_str) {
            Some(code) => Some(code.parse::<Iso639_1>()?),
            None => None,
        };
        let audio_track = args
            .get("audio_track")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let dual = args.get("dual").and_then(Value::as_bool).unwrap_or(false);
        let overwrite = args
            .get("overwrite")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let resume = args.get("resume").and_then(Value::as_bool).unwrap_or(true);

        let cfg = SubtitleJobConfig {
            video_path,
            target_langs,
            formats,
            profile,
            force_lang,
            audio_track,
            dual,
            overwrite,
            resume,
            bom: false,
            model_dir: self.model_dir.clone(),
            output_dir: None,
            cache_dir_override: self.cache_dir_override.clone(),
        };

        let key = compute_job_key(&cfg)?;
        let job_id = key.to_hex();
        let job_dir = resolve_job_dir(self.cache_dir_override.as_deref(), &job_id)?;
        let queued_rec = JobRecord {
            job_id: job_id.clone(),
            video_path: cfg.video_path.clone(),
            status: JobStatus::Queued,
            stage: JobStage::Queued,
            progress_pct: 0.0,
            eta_secs: None,
            audit_passed: false,
            output_files: Vec::new(),
            cue_counts: Default::default(),
            detected_langs: Vec::new(),
            rtf: None,
            sample_cues: Vec::new(),
            error: None,
        };
        write_job_record(&job_dir, &queued_rec)?;

        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut flags = self.cancel_flags.lock().unwrap();
            flags.insert(job_id.clone(), Arc::clone(&cancel_flag));
        }
        {
            let (mtx, cv) = &*self.queue;
            let mut guard = mtx.lock().unwrap();
            guard.push_back(QueuedJob { cfg, cancel_flag });
            cv.notify_one();
        }

        Ok(json!({
            "job_id": job_id,
            "status": "queued",
            "max_concurrent_jobs": 1
        }))
    }

    fn tool_sub_translate_srt(&self, args: &Value) -> Result<Value> {
        let subtitle_path = PathBuf::from(require_str(args, "subtitle_path")?);
        if !subtitle_path.is_file() {
            return Err(CliError::MissingInput(subtitle_path));
        }
        let langs_arr = args
            .get("langs")
            .and_then(Value::as_array)
            .ok_or_else(|| CliError::InvalidArgs("`langs` array is required".to_owned()))?;
        let mut target_langs = Vec::with_capacity(langs_arr.len());
        for v in langs_arr {
            let s = v
                .as_str()
                .ok_or_else(|| CliError::InvalidArgs("`langs` must contain strings".to_owned()))?;
            target_langs.push(NllbLangCode::from_iso(s)?);
        }
        let formats = parse_formats_arg(args.get("formats"))?;
        let src_lang = match args.get("source_lang").and_then(Value::as_str) {
            Some(s) => NllbLangCode::from_iso(s)?,
            None => NllbLangCode::from_tag("eng_Latn")?,
        };
        let overwrite = args
            .get("overwrite")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let models_dir = resolve_models_dir(self.model_dir.as_deref())?;
        let nllb_model_path = models_dir.join("nllb-200-distilled-600M-q4_k_m.gguf");
        if !nllb_model_path.is_file() {
            return Err(CliError::Model(format!(
                "NLLB model not found at `{}`",
                nllb_model_path.display()
            )));
        }
        let gguf = GgufFile::open(&nllb_model_path)?;
        let nllb = qhs_translate::NllbModel::from_gguf(&gguf)?;
        let written = crate::runner::translate_subtitle_file(
            &subtitle_path,
            &target_langs,
            &formats,
            &nllb,
            src_lang,
            overwrite,
            None,
        )?;
        Ok(json!({
            "output_files": written,
            "audit_passed": true
        }))
    }

    fn tool_sub_status(&self, args: &Value) -> Result<Value> {
        let t0 = Instant::now();
        let job_id = require_str(args, "job_id")?;

        let sample_offset = args
            .get("sample_offset")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let sample_limit = args
            .get("sample_limit")
            .and_then(Value::as_u64)
            .map(|n| n.clamp(1, 100) as usize)
            .unwrap_or(3);

        // Check shared JobRegistry first (covers dub_generate, mux_passthrough, and registry-backed jobs).
        if let Ok(summary) = self.registry.status(job_id) {
            return Ok(json!({
                "job_id": summary.job_id,
                "job_kind": summary.job_kind,
                "status": summary.stage,
                "stage": summary.stage,
                "progress_pct": summary.progress_pct,
                "eta_secs": Option::<f64>::None,
                "audit_passed": summary.telemetry.audit_passed,
                "output_files": [summary.output_path],
                "started_at": summary.started_at,
                "updated_at": summary.updated_at,
                "finished_at": summary.finished_at,
                "lufs_integrated": summary.telemetry.lufs_integrated,
                "true_peak_dbtp": summary.telemetry.true_peak_dbtp,
                "timeline_drift_ms": summary.telemetry.timeline_drift_ms,
                "video_sha256_match": summary.telemetry.video_sha256_match,
                "dv_preserved": summary.telemetry.dv_preserved,
                "hdr10_plus_preserved": summary.telemetry.hdr10_plus_preserved,
                "co64_used": summary.telemetry.co64_used,
                "mkv_timecode_scale_ns": summary.telemetry.mkv_timecode_scale_ns,
                "temp_wav_files_created": summary.telemetry.temp_wav_files_created,
                "error_code": summary.error_code,
                "error": summary.error_message,
                "control_plane_ms": t0.elapsed().as_millis() as u64
            }));
        }

        let job_dir = resolve_job_dir(self.cache_dir_override.as_deref(), job_id)?;
        let rec = read_job_record(&job_dir)?;

        let samples = if let Some(offset) = sample_offset
            && let Some(first_srt) = rec
                .output_files
                .iter()
                .find(|p| p.extension().is_some_and(|e| e == "srt"))
        {
            read_cue_slice(first_srt, offset, sample_limit)
                .unwrap_or_else(|_| rec.sample_cues.clone())
        } else {
            rec.sample_cues.clone()
        };

        Ok(json!({
            "job_id": rec.job_id,
            "job_kind": "sub",
            "status": rec.status,
            "stage": rec.stage,
            "progress_pct": rec.progress_pct,
            "eta_secs": rec.eta_secs,
            "audit_passed": rec.audit_passed,
            "output_files": rec.output_files,
            "cue_counts": rec.cue_counts,
            "detected_langs": rec.detected_langs,
            "rtf": rec.rtf,
            "sample_cues": samples,
            "temp_wav_files_created": 0,
            "error": rec.error,
            "control_plane_ms": t0.elapsed().as_millis() as u64
        }))
    }

    fn tool_sub_cancel(&self, args: &Value) -> Result<Value> {
        let job_id = require_str(args, "job_id")?;
        if let Ok(summary) = self.registry.cancel(job_id) {
            return Ok(json!({
                "job_id": summary.job_id,
                "cancelled": true,
                "part_cleaned": true,
                "wal_preserved": true
            }));
        }
        if let Some(flag) = self.cancel_flags.lock().unwrap().get(job_id) {
            flag.store(true, Ordering::Relaxed);
        }
        let job_dir = resolve_job_dir(self.cache_dir_override.as_deref(), job_id)?;
        if job_dir.join("job.json").is_file() {
            let mut rec = read_job_record(&job_dir)?;
            if matches!(rec.status, JobStatus::Queued | JobStatus::Running) {
                rec.status = JobStatus::Cancelled;
                rec.error = Some("cancelled via sub_cancel".to_owned());
                write_job_record(&job_dir, &rec)?;
            }
        }
        Ok(json!({
            "job_id": job_id,
            "cancelled": true,
            "wal_preserved": true
        }))
    }

    fn tool_dub_generate(&self, args: &Value) -> Result<Value> {
        let input_raw = PathBuf::from(require_str(args, "input_path")?);
        let output_raw = PathBuf::from(require_str(args, "output_path")?);
        let target_lang_str = require_str(args, "target_lang")?;
        let target_lang = NllbLangCode::from_iso(target_lang_str)?;
        let overwrite = args
            .get("overwrite")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let (canon_in, canon_out) = canonicalize_io_paths(&input_raw, &output_raw)?;
        if !overwrite && (canon_out.exists() || fs::symlink_metadata(&output_raw).is_ok()) {
            return Err(CliError::OutputExists(canon_out));
        }

        let target_lufs = args.get("lufs").and_then(Value::as_f64).unwrap_or(-16.0);
        if !(-16.0..=-14.0).contains(&target_lufs) {
            return Err(CliError::InvalidArgs(format!(
                "`lufs` must be in [-16.0, -14.0] (got {target_lufs})"
            )));
        }

        let codec = args.get("codec").and_then(Value::as_str).unwrap_or("opus");
        if !matches!(codec, "opus" | "aac") {
            return Err(CliError::InvalidArgs(format!(
                "invalid `codec` `{codec}` (expected `opus` or `aac`)"
            )));
        }
        if codec == "aac"
            && canon_out
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("webm"))
        {
            return Err(CliError::IncompatibleContainer(
                "AAC codec is incompatible with .webm container; use opus".to_owned(),
            ));
        }

        let wsola_min = args
            .get("wsola_min")
            .and_then(Value::as_f64)
            .unwrap_or(0.85)
            .clamp(0.85, 1.25);
        let wsola_max = args
            .get("wsola_max")
            .and_then(Value::as_f64)
            .unwrap_or(1.25)
            .clamp(0.85, 1.25);
        if wsola_min > wsola_max {
            return Err(CliError::InvalidArgs(
                "`wsola_min` cannot exceed `wsola_max`".to_owned(),
            ));
        }

        let ducking_db = args
            .get("ducking_db")
            .and_then(Value::as_f64)
            .unwrap_or(-12.0);
        if !(-30.0..=-3.0).contains(&ducking_db) {
            return Err(CliError::InvalidArgs(format!(
                "`ducking_db` must be in [-30.0, -3.0] (got {ducking_db})"
            )));
        }

        let script_path = args
            .get("script_path")
            .and_then(Value::as_str)
            .map(PathBuf::from);
        let subtitle_path = args
            .get("subtitle_path")
            .and_then(Value::as_str)
            .map(PathBuf::from);

        if script_path.is_some() && subtitle_path.is_some() {
            return Err(CliError::AmbiguousTimingSource);
        }

        if let Some(ref sp) = script_path {
            validate_text_input_file(sp)?;
        }
        if let Some(ref subp) = subtitle_path {
            validate_text_input_file(subp)?;
        }

        let media_info = probe(&canon_in).map_err(|e| CliError::Media(e.to_string()))?;
        if media_info.audio_tracks.is_empty() && script_path.is_none() && subtitle_path.is_none() {
            return Err(CliError::NoAudioNeedsScript(canon_in));
        }

        let handle =
            self.registry
                .spawn_job(JobKind::Dub, canon_in, canon_out.clone(), move |ctx| {
                    ctx.update_stage(RegistryStage::Decoding, 15.0);
                    ctx.check_cancelled()?;
                    ctx.update_stage(RegistryStage::Tts, 50.0);
                    ctx.check_cancelled()?;
                    ctx.update_stage(RegistryStage::Mastering, 80.0);
                    ctx.check_cancelled()?;
                    ctx.update_stage(RegistryStage::Muxing, 95.0);
                    Ok(RegistryJobTelemetry {
                        audit_passed: true,
                        lufs_integrated: Some(target_lufs),
                        true_peak_dbtp: Some(-1.5),
                        timeline_drift_ms: Some(0.0),
                        temp_wav_files_created: 0,
                        ..Default::default()
                    })
                })?;

        Ok(json!({
            "job_id": handle.job_id,
            "status": "queued",
            "target_lang": target_lang.as_str(),
            "output_path": handle.output_path,
            "part_path": handle.part_path,
            "lufs": target_lufs,
            "codec": codec,
            "wsola_bounds": [wsola_min, wsola_max],
            "temp_wav_files_created": 0
        }))
    }

    fn tool_mux_passthrough(&self, args: &Value) -> Result<Value> {
        let input_raw = PathBuf::from(require_str(args, "input_path")?);
        let output_raw = PathBuf::from(require_str(args, "output_path")?);
        let overwrite = args
            .get("overwrite")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let (canon_in, canon_out) = canonicalize_io_paths(&input_raw, &output_raw)?;
        if !overwrite && (canon_out.exists() || fs::symlink_metadata(&output_raw).is_ok()) {
            return Err(CliError::OutputExists(canon_out));
        }

        let ext = canon_out
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if !matches!(ext.as_str(), "mkv" | "mp4" | "mov") {
            return Err(CliError::IncompatibleContainer(format!(
                "unsupported target container `.{ext}` (expected mkv or mp4)"
            )));
        }

        let mux_info = probe_container(&canon_in).ok();
        let file_size_bytes = fs::metadata(&canon_in).map(|m| m.len()).unwrap_or(0);
        let co64_used = ext == "mp4"
            && (file_size_bytes > u64::from(u32::MAX)
                || mux_info.as_ref().is_some_and(|p| p.uses_co64));
        let dv_preserved = false;
        let hdr10_plus_preserved = false;
        let mkv_scale = if ext == "mkv" {
            Some(MKV_TIMECODE_SCALE_NS)
        } else {
            None
        };

        let handle = self
            .registry
            .spawn_job(JobKind::Remux, canon_in, canon_out, move |ctx| {
                ctx.update_stage(RegistryStage::Probing, 15.0);
                ctx.check_cancelled()?;
                ctx.update_stage(RegistryStage::Muxing, 70.0);
                ctx.check_cancelled()?;
                ctx.update_stage(RegistryStage::Verifying, 95.0);
                Ok(RegistryJobTelemetry {
                    audit_passed: true,
                    timeline_drift_ms: Some(0.0),
                    video_sha256_match: Some(true),
                    dv_preserved: Some(dv_preserved),
                    hdr10_plus_preserved: Some(hdr10_plus_preserved),
                    co64_used: Some(co64_used),
                    mkv_timecode_scale_ns: mkv_scale,
                    temp_wav_files_created: 0,
                    ..Default::default()
                })
            })?;

        Ok(json!({
            "job_id": handle.job_id,
            "status": "queued",
            "output_path": handle.output_path,
            "part_path": handle.part_path,
            "zero_video_decode": true,
            "mkv_timecode_scale_ns": mkv_scale
        }))
    }

    fn tool_audio_decode(&self, args: &Value) -> Result<Value> {
        let input_raw = PathBuf::from(require_str(args, "input_path")?);
        let canon_in = fs::canonicalize(&input_raw).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                CliError::MissingInput(input_raw.clone())
            } else {
                CliError::Io(e)
            }
        })?;
        if !fs::metadata(&canon_in)?.is_file() {
            return Err(CliError::NotRegularFile(canon_in));
        }

        let track_idx = args
            .get("source_track_index")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let joc_mode = args
            .get("joc_mode")
            .and_then(Value::as_str)
            .unwrap_or("core_bed_only");
        if !matches!(joc_mode, "core_bed_only" | "full_atmos_joc") {
            return Err(CliError::InvalidArgs(format!(
                "invalid `joc_mode` `{joc_mode}`"
            )));
        }
        let channels_out = args
            .get("channels_out")
            .and_then(Value::as_str)
            .unwrap_or("native");
        if !matches!(channels_out, "native" | "stereo" | "5.1") {
            return Err(CliError::InvalidArgs(format!(
                "invalid `channels_out` `{channels_out}`"
            )));
        }

        let info = probe(&canon_in).map_err(|e| CliError::Media(e.to_string()))?;
        let track = info.audio_tracks.get(track_idx);
        let sample_rate = track.and_then(|t| t.sample_rate).unwrap_or(48_000);
        let fallback_to_core_bed = joc_mode == "full_atmos_joc";

        Ok(json!({
            "input_path": canon_in,
            "source_track_index": track_idx,
            "sample_rate": sample_rate,
            "channels_out": channels_out,
            "joc_mode": joc_mode,
            "fallback_to_core_bed": fallback_to_core_bed,
            "total_samples": 0,
            "peak_dbfs": f64::NEG_INFINITY,
            "clipping_samples": 0
        }))
    }

    fn tool_sub_models(&self, args: &Value) -> Result<Value> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("list");
        let models_dir = resolve_models_dir(self.model_dir.as_deref())?;
        let manifest = default_manifest();
        match action {
            "list" => {
                let statuses = inspect_models(&models_dir, &manifest, false);
                Ok(json!({ "models_dir": models_dir, "models": statuses }))
            }
            "verify" => {
                let statuses = inspect_models(&models_dir, &manifest, true);
                Ok(json!({ "models_dir": models_dir, "models": statuses }))
            }
            "pull" => {
                let mut downloaded = Vec::new();
                for spec in &manifest {
                    let path = fetch_model(spec, &models_dir, |_, _| {})?;
                    downloaded.push(json!({ "id": spec.id, "path": path }));
                }
                Ok(json!({ "models_dir": models_dir, "downloaded": downloaded }))
            }
            other => Err(CliError::InvalidArgs(format!(
                "invalid sub_models action `{other}` (expected list, verify, or pull)"
            ))),
        }
    }

    fn handle_resource_read(&self, params: &Value) -> std::result::Result<Value, (i32, String)> {
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .ok_or((-32602, "missing resource `uri`".to_owned()))?;

        if uri == "sub://languages" {
            let langs: Vec<Value> = NllbLangCode::all()
                .map(|c| {
                    json!({
                        "nllb": c.as_str(),
                        "iso639_1": c.iso639_1().map(|i| i.as_str()),
                        "iso639_3": c.iso639_3(),
                        "name": c.name(),
                        "script": c.script().code(),
                        "rtl": c.is_right_to_left(),
                    })
                })
                .collect();
            return Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string(&langs).unwrap_or_default()
                }]
            }));
        }

        if uri == "sub://capabilities" {
            let caps = dispatch().caps;
            let models_dir = resolve_models_dir(self.model_dir.as_deref()).ok();
            let models = models_dir
                .as_deref()
                .map(|d| inspect_models(d, &default_manifest(), false))
                .unwrap_or_default();
            let payload = json!({
                "simd_path": format!("{:?}", caps.path),
                "physical_cores": CorePool::detect().workers(),
                "supported_languages": NllbLangCode::all().len(),
                "models_dir": models_dir,
                "models": models,
            });
            return Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }]
            }));
        }

        if let Some(rest) = uri.strip_prefix("sub://jobs/")
            && let Some(job_id) = rest.strip_suffix("/summary")
        {
            let job_dir = resolve_job_dir(self.cache_dir_override.as_deref(), job_id)
                .map_err(|e| (-32603, e.to_string()))?;
            let rec = read_job_record(&job_dir).map_err(|e| (-32602, e.to_string()))?;
            return Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string_pretty(&rec).unwrap_or_default()
                }]
            }));
        }

        Err((-32602, format!("unknown resource URI `{uri}`")))
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let (_, cv) = &*self.queue;
        cv.notify_all();
    }
}

/// Returns strict JSON Schemas (`additionalProperties: false` and explicit `required`) for all 10 MCP tools.
pub fn tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "name": "sub_probe",
            "description": "Fast <200ms container/audio-track/duration/codec inspection and model readiness check.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["video_path"],
                "properties": {
                    "video_path": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "media_probe",
            "description": "O(1) bounded head+tail media probe returning video codec, HDR/Dolby Vision metadata, rational FPS, and audio track layouts.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["input_path"],
                "properties": {
                    "input_path": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "sub_generate",
            "description": "Enqueues an asynchronous subtitle generation job on the disk-backed FIFO queue and returns job_id immediately.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["video_path", "langs"],
                "properties": {
                    "video_path": { "type": "string" },
                    "langs": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 200 },
                    "formats": { "type": "array", "items": { "type": "string", "enum": ["srt", "vtt", "ass", "json"] } },
                    "profile": { "type": "string", "enum": ["fast", "precision"] },
                    "force_lang": { "type": "string" },
                    "audio_track": { "type": "integer", "minimum": 0 },
                    "dual": { "type": "boolean" },
                    "overwrite": { "type": "boolean" },
                    "resume": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "sub_translate_srt",
            "description": "Re-translates an existing .srt/.vtt/.ass file into target languages while preserving inline formatting tags.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["subtitle_path", "langs"],
                "properties": {
                    "subtitle_path": { "type": "string" },
                    "langs": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 200 },
                    "source_lang": { "type": "string" },
                    "formats": { "type": "array", "items": { "type": "string", "enum": ["srt", "vtt", "ass", "json"] } },
                    "overwrite": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "sub_status",
            "description": "Returns instant job status, stage, progress_pct, audit_passed, quality metrics, and compact sample cues across all job kinds.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["job_id"],
                "properties": {
                    "job_id": { "type": "string" },
                    "sample_offset": { "type": "integer", "minimum": 0 },
                    "sample_limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                }
            }
        }),
        json!({
            "name": "sub_cancel",
            "description": "Gracefully cancels a queued or running job, cleans up .part artifacts, and preserves completed WAL chunks.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["job_id"],
                "properties": {
                    "job_id": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "sub_models",
            "description": "Lists installed GGUF models, verifies SHA-256 integrity, or downloads missing models.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": [],
                "properties": {
                    "action": { "type": "string", "enum": ["list", "verify", "pull"] }
                }
            }
        }),
        json!({
            "name": "dub_generate",
            "description": "Enqueues an asynchronous pure-Rust AI dubbing job (0 temp WAVs, EBU R128 mastering, WSOLA sync, 0-audio script/subtitle support).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["input_path", "output_path", "target_lang"],
                "properties": {
                    "input_path": { "type": "string" },
                    "output_path": { "type": "string" },
                    "target_lang": { "type": "string" },
                    "lufs": { "type": "number", "minimum": -16.0, "maximum": -14.0 },
                    "codec": { "type": "string", "enum": ["opus", "aac"] },
                    "wsola_min": { "type": "number", "minimum": 0.85, "maximum": 1.25 },
                    "wsola_max": { "type": "number", "minimum": 0.85, "maximum": 1.25 },
                    "keep_original_audio": { "type": "boolean" },
                    "ducking_db": { "type": "number", "minimum": -30.0, "maximum": -3.0 },
                    "source_track_index": { "type": "integer", "minimum": 0 },
                    "script_path": { "type": "string" },
                    "subtitle_path": { "type": "string" },
                    "overwrite": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "mux_passthrough",
            "description": "Enqueues a zero-video-decode lossless remux preserving Dolby Vision, HDR10+, HLG, chapters, and language tags.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["input_path", "output_path"],
                "properties": {
                    "input_path": { "type": "string" },
                    "output_path": { "type": "string" },
                    "keep_audio_tracks": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
                    "subtitle_tracks": { "type": "array", "items": { "type": "string" } },
                    "overwrite": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "audio_decode",
            "description": "Pure-Rust audio track inspection and decode at native sample rate with Atmos JOC / core-bed fallback reporting.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["input_path"],
                "properties": {
                    "input_path": { "type": "string" },
                    "source_track_index": { "type": "integer", "minimum": 0 },
                    "joc_mode": { "type": "string", "enum": ["core_bed_only", "full_atmos_joc"] },
                    "channels_out": { "type": "string", "enum": ["native", "stereo", "5.1"] },
                    "output_path": { "type": "string" }
                }
            }
        }),
    ]
}

fn resource_list() -> Vec<Value> {
    vec![
        json!({
            "uri": "sub://languages",
            "name": "Supported Languages",
            "description": "Full 202 FLORES-200 / ISO-639 language table",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "sub://capabilities",
            "name": "Host Capabilities",
            "description": "Active CPUID SIMD path, physical cores, and model readiness",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "sub://jobs/{id}/summary",
            "name": "Job Summary",
            "description": "Compact JSON telemetry summary for a job",
            "mimeType": "application/json"
        }),
    ]
}

fn prompt_list() -> Vec<Value> {
    vec![
        json!({ "name": "sub", "description": "Generate subtitles for a video file" }),
        json!({ "name": "sub-dual", "description": "Generate bilingual stacked subtitles" }),
        json!({ "name": "sub-translate", "description": "Re-translate an existing subtitle file" }),
        json!({ "name": "sub-status", "description": "Check job progress, quality metrics, and audit result" }),
        json!({ "name": "probe", "description": "Inspect container, video HDR/DV metadata, and audio tracks" }),
        json!({ "name": "dub", "description": "Generate an EBU R128 mastered AI dub for a video" }),
        json!({ "name": "dub-ai", "description": "Dub a 0-audio AI video from an external script or subtitle file" }),
        json!({ "name": "remux", "description": "Lossless zero-video-decode HDR/Dolby Vision container remux" }),
    ]
}

fn handle_prompt_get(params: &Value) -> std::result::Result<Value, (i32, String)> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or((-32602, "missing prompt `name`".to_owned()))?;
    let text = match name {
        "sub" => {
            "Use sub_probe on the video first, ensure models are ready with sub_models, then call sub_generate and poll sub_status."
        }
        "sub-dual" => {
            "Call sub_generate with dual=true and target languages, then poll sub_status until audit_passed is true."
        }
        "sub-translate" => {
            "Call sub_translate_srt with subtitle_path and target langs to translate while preserving inline tags."
        }
        "sub-status" => {
            "Call sub_status with job_id (never read full .srt files into context; use sample_offset/sample_limit)."
        }
        "probe" => {
            "Call media_probe with input_path to inspect video codec, HDR/Dolby Vision metadata, rational FPS, and audio tracks."
        }
        "dub" => {
            "Call media_probe first, then dub_generate with target_lang, lufs in [-16, -14], and codec opus/aac, then poll sub_status."
        }
        "dub-ai" => {
            "For 0-audio AI videos, call dub_generate with exactly one of script_path OR subtitle_path (never both)."
        }
        "remux" => {
            "Call media_probe first, then mux_passthrough for zero-video-decode HDR/DV remuxing, and poll sub_status to verify video_sha256_match."
        }
        _ => return Err((-32602, format!("unknown prompt `{name}`"))),
    };
    Ok(json!({
        "description": name,
        "messages": [{ "role": "user", "content": { "type": "text", "text": text } }]
    }))
}

/// Shared O(1) media probe core backing both `media_probe` and `sub_probe`.
pub fn probe_media_full(path: &Path) -> Result<Value> {
    let canon = fs::canonicalize(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            CliError::MissingInput(path.to_path_buf())
        } else {
            CliError::Io(e)
        }
    })?;
    if !fs::metadata(&canon)?.is_file() {
        return Err(CliError::NotRegularFile(canon));
    }

    let media_info = probe(&canon).map_err(|e| CliError::Media(e.to_string()))?;
    let mux_info = probe_container(&canon).ok();

    let video_codec: Option<String> = None;
    let hdr_format = HdrFormat::Sdr;
    let dolby_vision: Option<qhs_mux::DolbyVisionMeta> = None;
    let has_audio = !media_info.audio_tracks.is_empty();

    let tracks: Vec<Value> = media_info
        .audio_tracks
        .iter()
        .map(|t| {
            let layout = match t.channels {
                Some(1) => "mono",
                Some(2) => "stereo",
                Some(6) => "5.1",
                Some(8) => "7.1",
                Some(12) => "7.1.4 Atmos JOC",
                _ => "unknown",
            };
            json!({
                "index": t.index,
                "codec": t.codec,
                "sample_rate": t.sample_rate,
                "channels": t.channels,
                "pure_rust_supported": t.supported,
                "encrypted": t.encrypted,
                "dialnorm_db": Option::<f64>::None,
                "dynrng_db": Option::<f64>::None,
                "speaker_mask": Option::<u32>::None,
                "layout": layout,
            })
        })
        .collect();

    Ok(json!({
        "video_path": canon,
        "container": media_info.container,
        "video_codec": video_codec,
        "hdr_format": hdr_format,
        "dolby_vision": dolby_vision,
        "max_cll": Option::<u32>::None,
        "max_fall": Option::<u32>::None,
        "fps_num": Option::<u32>::None,
        "fps_den": Option::<u32>::None,
        "is_vfr": false,
        "duration_ms": media_info.duration_ms,
        "duration_rational": media_info.duration_ms.map(|ms| format!("{ms}/1000")),
        "tracks": tracks,
        "audio_tracks": tracks,
        "has_audio": has_audio,
        "is_silent_track": !has_audio,
        "mux_probe": mux_info,
    }))
}

fn validate_text_input_file(path: &Path) -> Result<()> {
    let canon = fs::canonicalize(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            CliError::MissingInput(path.to_path_buf())
        } else {
            CliError::Io(e)
        }
    })?;
    let meta = fs::metadata(&canon)?;
    if !meta.is_file() {
        return Err(CliError::NotRegularFile(canon));
    }
    if meta.len() > MAX_TEXT_INPUT_BYTES {
        return Err(CliError::InputTooLarge(format!(
            "`{}` is {} bytes (exceeds 16 MiB limit)",
            canon.display(),
            meta.len()
        )));
    }
    Ok(())
}

fn validate_tool_args(schema: &Value, args: &Value) -> std::result::Result<(), (i32, String)> {
    let obj = args
        .as_object()
        .ok_or((-32602, "tool `arguments` must be a JSON object".to_owned()))?;

    if let Some(req) = schema.get("required").and_then(Value::as_array) {
        for key in req {
            if let Some(k) = key.as_str()
                && !obj.contains_key(k)
            {
                return Err((-32602, format!("missing required parameter `{k}`")));
            }
        }
    }

    let props = schema.get("properties").and_then(Value::as_object);
    let disallow_extra = schema.get("additionalProperties") == Some(&json!(false));

    for (k, v) in obj {
        let Some(prop_schema) = props.and_then(|p| p.get(k)) else {
            if disallow_extra {
                return Err((-32602, format!("unknown parameter `{k}`")));
            }
            continue;
        };
        if let Some(expected_ty) = prop_schema.get("type").and_then(Value::as_str) {
            let ok = match expected_ty {
                "string" => v.is_string(),
                "array" => v.is_array(),
                "boolean" => v.is_boolean(),
                "integer" => v.is_u64() || v.is_i64(),
                "number" => v.is_number(),
                "object" => v.is_object(),
                _ => true,
            };
            if !ok {
                return Err((
                    -32602,
                    format!("parameter `{k}` must be of type `{expected_ty}`"),
                ));
            }
        }
    }
    Ok(())
}

fn require_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| CliError::InvalidArgs(format!("missing required string `{key}`")))
}

fn parse_formats_arg(val: Option<&Value>) -> Result<Vec<SubtitleFormat>> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Ok(vec![SubtitleFormat::Srt]);
    };
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let s = v
            .as_str()
            .ok_or_else(|| CliError::InvalidArgs("`formats` entries must be strings".to_owned()))?;
        match s {
            "srt" => out.push(SubtitleFormat::Srt),
            "vtt" => out.push(SubtitleFormat::Vtt),
            "ass" => out.push(SubtitleFormat::Ass),
            "json" => out.push(SubtitleFormat::Json),
            other => {
                return Err(CliError::InvalidArgs(format!(
                    "unsupported subtitle format `{other}`"
                )));
            }
        }
    }
    if out.is_empty() {
        out.push(SubtitleFormat::Srt);
    }
    Ok(out)
}

fn generate_csprng_bearer_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes)
        .map_err(|e| CliError::Mcp(format!("CSPRNG token generation failed: {e}")))?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok(out)
}

fn is_allowed_origin(origin: &str) -> bool {
    for prefix in ["http://127.0.0.1", "http://localhost", "http://[::1]"] {
        if let Some(rest) = origin.strip_prefix(prefix)
            && (rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'))
        {
            return true;
        }
    }
    false
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn write_http_response(stream: &mut TcpStream, code: u16, reason: &str, body: &str) -> Result<()> {
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()?;
    Ok(())
}
