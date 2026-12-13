//! Pure-Rust 4-hook lifecycle guard engine (`qhs hook <mode>`) for Phase 9.
//!
//! - Zero unsafe (`#![forbid(unsafe_code)]`), zero external shell/subprocesses (`df`, `powershell`, `ffmpeg`).
//! - `1 MiB` bounded stdin read, ignoring unknown host JSON fields cleanly.
//! - `< 25 ms` execution using `fs4::available_space` and `canonicalize_io_paths`.

use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

use qhs_core::EngineProfile;
use qhs_media::probe;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use unicode_normalization::is_nfc;

use crate::{
    error::{CliError, Result},
    models::{asr_model_for_profile, resolve_models_dir},
    runner::{JobRecord, canonicalize_io_paths, read_job_record, resolve_job_dir},
};

/// Maximum stdin payload accepted by a hook (`1 MiB`).
pub const MAX_HOOK_STDIN_BYTES: usize = 1_048_576;
const MIN_DUB_SUB_FREE_BYTES: u64 = 128 * 1024 * 1024;

/// Hook invocation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookMode {
    /// Legacy alias for `PreWrite`.
    Pre,
    /// Legacy alias for `PostQuality`.
    Post,
    /// `PreToolUse` on `sub_generate`, `dub_generate`, `mux_passthrough`.
    PreWrite,
    /// `PreToolUse` on `audio_decode`, `sub_translate_srt`.
    PreDecode,
    /// `PostToolUse` on `sub_status`, `dub_generate`.
    PostQuality,
    /// `PostToolUse` on `mux_passthrough`.
    PostPassthrough,
}

impl HookMode {
    fn canonical(self) -> Self {
        match self {
            Self::Pre => Self::PreWrite,
            Self::Post => Self::PostQuality,
            other => other,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Pre => "pre",
            Self::Post => "post",
            Self::PreWrite => "pre-write",
            Self::PreDecode => "pre-decode",
            Self::PostQuality => "post-quality",
            Self::PostPassthrough => "post-passthrough",
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct HookInput {
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    tool_input: Option<Value>,
    #[serde(default)]
    tool_response: Option<Value>,
    #[serde(default)]
    video_path: Option<PathBuf>,
    #[serde(default)]
    input_path: Option<PathBuf>,
    #[serde(default)]
    subtitle_path: Option<PathBuf>,
    #[serde(default)]
    output_path: Option<PathBuf>,
    #[serde(default)]
    script_path: Option<PathBuf>,
    #[serde(default)]
    overwrite: Option<bool>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    output_files: Vec<PathBuf>,
    #[serde(default)]
    model_dir: Option<PathBuf>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    source_track_index: Option<i64>,
    #[serde(default)]
    joc_mode: Option<String>,
    #[serde(default)]
    channels_out: Option<String>,
    #[serde(default)]
    wsola_min: Option<f64>,
    #[serde(default)]
    wsola_max: Option<f64>,
    #[serde(default)]
    video_codec: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    audit_passed: Option<bool>,
    #[serde(default)]
    temp_wav_files_created: Option<u64>,
    #[serde(default)]
    timeline_drift_ms: Option<f64>,
    #[serde(default)]
    lufs_integrated: Option<f64>,
    #[serde(default)]
    target_lufs: Option<f64>,
    #[serde(default)]
    true_peak_dbtp: Option<f64>,
    #[serde(default)]
    video_sha256_match: Option<bool>,
    #[serde(default)]
    dv_input: Option<bool>,
    #[serde(default)]
    dv_preserved: Option<bool>,
    #[serde(default)]
    hdr10_plus_input: Option<bool>,
    #[serde(default)]
    hdr10_plus_preserved: Option<bool>,
    #[serde(default)]
    output_bytes: Option<u64>,
    #[serde(default)]
    co64_used: Option<bool>,
    #[serde(default)]
    mkv_timecode_scale_ns: Option<u64>,
}

/// Output emitted by `qhs hook <mode>`.
#[derive(Debug, Serialize)]
pub struct HookOutput {
    pub ok: bool,
    pub mode: &'static str,
    pub checks: Vec<String>,
    pub errors: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(rename = "hookSpecificOutput", skip_serializing_if = "Option::is_none")]
    pub hook_specific_output: Option<Value>,
}

/// Executes `qhs hook <mode>`, reading up to `1 MiB` of JSON from `stdin_json` (or `io::stdin`).
pub fn run_hook(mode: HookMode, stdin_json: Option<&str>) -> Result<HookOutput> {
    let raw = match stdin_json {
        Some(s) => {
            if s.len() > MAX_HOOK_STDIN_BYTES {
                return Err(CliError::InputTooLarge(format!(
                    "hook stdin payload exceeds {MAX_HOOK_STDIN_BYTES} bytes"
                )));
            }
            s.to_owned()
        }
        None => {
            let mut buf = Vec::new();
            io::stdin()
                .take((MAX_HOOK_STDIN_BYTES + 1) as u64)
                .read_to_end(&mut buf)?;
            if buf.len() > MAX_HOOK_STDIN_BYTES {
                return Err(CliError::InputTooLarge(format!(
                    "hook stdin payload exceeds {MAX_HOOK_STDIN_BYTES} bytes"
                )));
            }
            String::from_utf8(buf)
                .map_err(|e| CliError::InvalidArgs(format!("hook stdin is not UTF-8: {e}")))?
        }
    };

    let mut input: HookInput = if raw.trim().is_empty() {
        HookInput::default()
    } else {
        serde_json::from_str(&raw)
            .map_err(|e| CliError::InvalidArgs(format!("invalid hook JSON payload: {e}")))?
    };

    merge_host_envelope(&mut input);

    match mode.canonical() {
        HookMode::PreWrite => run_pre_write_hook(mode, &input),
        HookMode::PreDecode => run_pre_decode_hook(mode, &input),
        HookMode::PostQuality => run_post_quality_hook(mode, &input),
        HookMode::PostPassthrough => run_post_passthrough_hook(mode, &input),
        HookMode::Pre | HookMode::Post => unreachable!(),
    }
}

fn merge_host_envelope(input: &mut HookInput) {
    if let Some(ti) = input.tool_input.as_ref().and_then(Value::as_object) {
        if input.input_path.is_none()
            && let Some(p) = ti.get("input_path").and_then(Value::as_str)
        {
            input.input_path = Some(PathBuf::from(p));
        }
        if input.video_path.is_none()
            && let Some(p) = ti.get("video_path").and_then(Value::as_str)
        {
            input.video_path = Some(PathBuf::from(p));
        }
        if input.subtitle_path.is_none()
            && let Some(p) = ti.get("subtitle_path").and_then(Value::as_str)
        {
            input.subtitle_path = Some(PathBuf::from(p));
        }
        if input.output_path.is_none()
            && let Some(p) = ti.get("output_path").and_then(Value::as_str)
        {
            input.output_path = Some(PathBuf::from(p));
        }
        if input.script_path.is_none()
            && let Some(p) = ti.get("script_path").and_then(Value::as_str)
        {
            input.script_path = Some(PathBuf::from(p));
        }
        if input.overwrite.is_none() {
            input.overwrite = ti.get("overwrite").and_then(Value::as_bool);
        }
        if input.source_track_index.is_none() {
            input.source_track_index = ti.get("source_track_index").and_then(Value::as_i64);
        }
        if input.joc_mode.is_none() {
            input.joc_mode = ti
                .get("joc_mode")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        if input.channels_out.is_none() {
            input.channels_out = ti
                .get("channels_out")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        if input.wsola_min.is_none() {
            input.wsola_min = ti.get("wsola_min").and_then(Value::as_f64);
        }
        if input.wsola_max.is_none() {
            input.wsola_max = ti.get("wsola_max").and_then(Value::as_f64);
        }
        if input.target_lufs.is_none() {
            input.target_lufs = ti.get("lufs").and_then(Value::as_f64);
        }
    }

    if let Some(tr) = input.tool_response.as_ref() {
        let sc = tr.get("structuredContent").unwrap_or(tr);
        if let Some(obj) = sc.as_object() {
            if input.status.is_none() {
                input.status = obj.get("status").and_then(Value::as_str).map(str::to_owned);
            }
            if input.audit_passed.is_none() {
                input.audit_passed = obj.get("audit_passed").and_then(Value::as_bool);
            }
            if input.temp_wav_files_created.is_none() {
                input.temp_wav_files_created =
                    obj.get("temp_wav_files_created").and_then(Value::as_u64);
            }
            if input.timeline_drift_ms.is_none() {
                input.timeline_drift_ms = obj.get("timeline_drift_ms").and_then(Value::as_f64);
            }
            if input.lufs_integrated.is_none() {
                input.lufs_integrated = obj.get("lufs_integrated").and_then(Value::as_f64);
            }
            if input.true_peak_dbtp.is_none() {
                input.true_peak_dbtp = obj.get("true_peak_dbtp").and_then(Value::as_f64);
            }
            if input.video_sha256_match.is_none() {
                input.video_sha256_match = obj.get("video_sha256_match").and_then(Value::as_bool);
            }
            if input.dv_preserved.is_none() {
                input.dv_preserved = obj.get("dv_preserved").and_then(Value::as_bool);
            }
            if input.hdr10_plus_preserved.is_none() {
                input.hdr10_plus_preserved =
                    obj.get("hdr10_plus_preserved").and_then(Value::as_bool);
            }
            if input.output_bytes.is_none() {
                input.output_bytes = obj.get("output_bytes").and_then(Value::as_u64);
            }
            if input.co64_used.is_none() {
                input.co64_used = obj.get("co64_used").and_then(Value::as_bool);
            }
            if input.mkv_timecode_scale_ns.is_none() {
                input.mkv_timecode_scale_ns =
                    obj.get("mkv_timecode_scale_ns").and_then(Value::as_u64);
            }
        }
    }
}

fn pre_tool_output(mode: HookMode, checks: Vec<String>, errors: Vec<String>) -> HookOutput {
    let ok = errors.is_empty();
    let (decision, reason) = if ok {
        ("allow", "pre-tool checks passed".to_owned())
    } else {
        ("deny", errors.join("; "))
    };
    HookOutput {
        ok,
        mode: mode.as_str(),
        checks,
        errors,
        decision: None,
        reason: None,
        hook_specific_output: Some(json!({
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        })),
    }
}

fn post_tool_output(mode: HookMode, checks: Vec<String>, errors: Vec<String>) -> HookOutput {
    let ok = errors.is_empty();
    let (decision, reason) = if ok {
        (None, None)
    } else {
        (Some("block"), Some(errors.join("; ")))
    };
    HookOutput {
        ok,
        mode: mode.as_str(),
        checks,
        errors,
        decision,
        reason,
        hook_specific_output: None,
    }
}

fn nearest_existing_dir(path: &Path) -> Option<PathBuf> {
    let mut cur = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    while !cur.exists() {
        cur = cur.parent()?.to_path_buf();
    }
    if cur.is_dir() {
        Some(cur)
    } else {
        cur.parent().map(Path::to_path_buf)
    }
}

fn run_pre_write_hook(mode: HookMode, input: &HookInput) -> Result<HookOutput> {
    let mut checks = Vec::new();
    let mut errors = Vec::new();

    let src = input.input_path.as_deref().or(input.video_path.as_deref());
    let mut input_size = 0u64;

    if let Some(src_path) = src {
        match fs::canonicalize(src_path) {
            Ok(canon_in) => match fs::metadata(&canon_in) {
                Ok(meta) if meta.is_file() => {
                    input_size = meta.len();
                    checks.push(format!("input_regular_file: {}", canon_in.display()));
                }
                Ok(_) => errors.push(format!(
                    "ERR_NOT_REGULAR_FILE: `{}` is not a regular file",
                    canon_in.display()
                )),
                Err(e) => errors.push(format!("cannot stat input `{}`: {e}", canon_in.display())),
            },
            Err(e) => errors.push(format!(
                "ERR_FILE_NOT_FOUND: target input path not found `{}`: {e}",
                src_path.display()
            )),
        }
    }

    if let Some(out_path) = input.output_path.as_deref() {
        let overwrite = input.overwrite.unwrap_or(false);
        if let Some(src_path) = src {
            match canonicalize_io_paths(src_path, out_path) {
                Ok((_, canon_out)) => {
                    if !overwrite && (canon_out.exists() || fs::symlink_metadata(out_path).is_ok())
                    {
                        errors.push(format!(
                            "ERR_OUTPUT_EXISTS: output already exists at `{}` (set overwrite=true)",
                            canon_out.display()
                        ));
                    } else {
                        checks.push(format!("io_paths_distinct: {}", canon_out.display()));
                    }
                }
                Err(e) => errors.push(format!("[{}] {e}", e.error_code())),
            }
        }

        if let Some(parent_dir) = nearest_existing_dir(out_path.parent().unwrap_or(out_path)) {
            match fs::metadata(&parent_dir) {
                Ok(m) if m.permissions().readonly() => {
                    errors.push(format!(
                        "output parent directory `{}` is read-only",
                        parent_dir.display()
                    ));
                }
                Ok(_) => checks.push(format!("parent_writable: {}", parent_dir.display())),
                Err(e) => errors.push(format!(
                    "cannot inspect output parent `{}`: {e}",
                    parent_dir.display()
                )),
            }

            let is_remux = input
                .tool_name
                .as_deref()
                .is_some_and(|t| t.contains("mux_passthrough"));
            let min_required = if is_remux {
                input_size.saturating_add(input_size / 10)
            } else {
                MIN_DUB_SUB_FREE_BYTES
            };
            match fs4::available_space(&parent_dir) {
                Ok(avail) if avail < min_required => {
                    errors.push(format!(
                        "insufficient disk space in `{}`: {} bytes free, need >= {} bytes",
                        parent_dir.display(),
                        avail,
                        min_required
                    ));
                }
                Ok(avail) => {
                    checks.push(format!("disk_space_ok: {} bytes free", avail));
                }
                Err(e) => {
                    errors.push(format!(
                        "failed to query disk space for `{}`: {e}",
                        parent_dir.display()
                    ));
                }
            }
        }

        if out_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
            && input
                .video_codec
                .as_deref()
                .is_some_and(|c| c.eq_ignore_ascii_case("vp9"))
        {
            errors.push("ERR_INCOMPATIBLE_CONTAINER: MOV+VP9 is incompatible; use .mkv".to_owned());
        }
    }

    for (label, val) in [
        ("wsola_min", input.wsola_min),
        ("wsola_max", input.wsola_max),
    ] {
        if let Some(v) = val
            && !(0.85..=1.25).contains(&v)
        {
            errors.push(format!("{label} `{v}` is outside [0.85, 1.25]"));
        }
    }
    if let (Some(lo), Some(hi)) = (input.wsola_min, input.wsola_max)
        && lo > hi
    {
        errors.push("wsola_min cannot exceed wsola_max".to_owned());
    }

    if input.script_path.is_some() && input.subtitle_path.is_some() {
        errors.push(
            "ERR_AMBIGUOUS_TIMING_SOURCE: specify script_path or subtitle_path, not both"
                .to_owned(),
        );
    }
    let is_dub = input
        .tool_name
        .as_deref()
        .is_some_and(|t| t.contains("dub_generate"));
    if is_dub
        && let Some(src_path) = src
        && let Ok(info) = probe(src_path)
        && info.audio_tracks.is_empty()
        && input.script_path.is_none()
        && input.subtitle_path.is_none()
    {
        errors.push(format!(
            "ERR_NO_AUDIO_NEEDS_SCRIPT: `{}` has 0 audio tracks; provide script_path or subtitle_path",
            src_path.display()
        ));
    }

    let profile = match input.profile.as_deref() {
        Some("fast") => EngineProfile::Fast,
        _ => EngineProfile::Precision,
    };
    if let Ok(dir) = resolve_models_dir(input.model_dir.as_deref()) {
        let asr = dir.join(asr_model_for_profile(profile));
        if asr.is_file() {
            checks.push(format!("asr_model_ready: {}", asr.display()));
        } else {
            checks.push(format!(
                "asr_model_not_cached_yet (will require `qhs models pull`): {}",
                asr.display()
            ));
        }
    }

    Ok(pre_tool_output(mode, checks, errors))
}

fn run_pre_decode_hook(mode: HookMode, input: &HookInput) -> Result<HookOutput> {
    let mut checks = Vec::new();
    let mut errors = Vec::new();

    let src = input
        .input_path
        .as_deref()
        .or(input.subtitle_path.as_deref())
        .or(input.video_path.as_deref());

    if let Some(path) = src {
        match fs::canonicalize(path) {
            Ok(canon) => match fs::metadata(&canon) {
                Ok(m) if m.is_file() => {
                    checks.push(format!("decode_input_ok: {}", canon.display()))
                }
                Ok(_) => errors.push(format!(
                    "ERR_NOT_REGULAR_FILE: `{}` is not a regular file",
                    canon.display()
                )),
                Err(e) => errors.push(format!("cannot stat `{}`: {e}", canon.display())),
            },
            Err(e) => errors.push(format!(
                "ERR_FILE_NOT_FOUND: `{}` not found: {e}",
                path.display()
            )),
        }
    }

    if let Some(idx) = input.source_track_index {
        if idx < 0 {
            errors.push(format!("source_track_index `{idx}` must be >= 0"));
        } else {
            checks.push(format!("source_track_index_ok: {idx}"));
        }
    }

    if let Some(ref jm) = input.joc_mode {
        if matches!(jm.as_str(), "core_bed_only" | "full_atmos_joc") {
            checks.push(format!("joc_mode_ok: {jm}"));
        } else {
            errors.push(format!("invalid joc_mode `{jm}`"));
        }
    }

    if let Some(ref co) = input.channels_out {
        if matches!(co.as_str(), "native" | "stereo" | "5.1") {
            checks.push(format!("channels_out_ok: {co}"));
        } else {
            errors.push(format!("invalid channels_out `{co}`"));
        }
    }

    if let Some(sub) = input.subtitle_path.as_deref() {
        let valid_ext = sub
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "srt" | "vtt" | "ass"));
        if valid_ext {
            checks.push(format!("subtitle_ext_ok: {}", sub.display()));
        } else {
            errors.push(format!(
                "unsupported subtitle extension on `{}` (expected .srt, .vtt, or .ass)",
                sub.display()
            ));
        }
    }

    Ok(pre_tool_output(mode, checks, errors))
}

fn run_post_quality_hook(mode: HookMode, input: &HookInput) -> Result<HookOutput> {
    let mut checks = Vec::new();
    let mut errors = Vec::new();

    if matches!(input.status.as_deref(), Some("queued" | "running")) {
        checks.push(format!(
            "in_flight_status_allowed: {}",
            input.status.as_deref().unwrap_or("running")
        ));
        return Ok(post_tool_output(mode, checks, errors));
    }

    if input.status.as_deref() == Some("failed") {
        errors.push("job status is failed".to_owned());
    }
    if input.audit_passed == Some(false) {
        errors.push("audit_passed is false".to_owned());
    }
    if let Some(wavs) = input.temp_wav_files_created
        && wavs > 0
    {
        errors.push(format!("temp_wav_files_created={wavs} (must be 0)"));
    }
    if let Some(drift) = input.timeline_drift_ms
        && drift.abs() >= 0.1
    {
        errors.push(format!(
            "ERR_DRIFT_LIMIT: timeline_drift_ms={drift:.3} >= 0.1 ms"
        ));
    }
    if let Some(lufs) = input.lufs_integrated {
        let target = input.target_lufs.unwrap_or(-16.0);
        if (lufs - target).abs() > 0.5 {
            errors.push(format!(
                "lufs_integrated={lufs:.2} deviates > 0.5 LU from target {target:.2}"
            ));
        } else {
            checks.push(format!("lufs_ok: {lufs:.2} LUFS"));
        }
    }
    if let Some(tp) = input.true_peak_dbtp
        && tp > -1.0
    {
        errors.push(format!("true_peak_dbtp={tp:.2} exceeds -1.0 dBTP ceiling"));
    }

    if let Some(job_id) = &input.job_id {
        match resolve_job_dir(None, job_id).and_then(|d| read_job_record(&d)) {
            Ok(rec) => check_job_record(&rec, &mut checks, &mut errors),
            Err(e) => errors.push(format!("cannot read job `{job_id}`: {e}")),
        }
    }

    for path in &input.output_files {
        match fs::read(path) {
            Ok(bytes) if bytes.is_empty() => {
                errors.push(format!("generated file `{}` is empty", path.display()));
            }
            Ok(bytes) => match std::str::from_utf8(&bytes) {
                Ok(s) => {
                    let body = s.strip_prefix('\u{FEFF}').unwrap_or(s);
                    if is_nfc(body) {
                        checks.push(format!("valid_nfc_utf8: {}", path.display()));
                    } else {
                        errors.push(format!("file `{}` is not UTF-8 NFC", path.display()));
                    }
                }
                Err(e) => errors.push(format!("file `{}` is invalid UTF-8: {e}", path.display())),
            },
            Err(e) => errors.push(format!("cannot read `{}`: {e}", path.display())),
        }
    }

    Ok(post_tool_output(mode, checks, errors))
}

fn run_post_passthrough_hook(mode: HookMode, input: &HookInput) -> Result<HookOutput> {
    let mut checks = Vec::new();
    let mut errors = Vec::new();

    if matches!(input.status.as_deref(), Some("queued" | "running")) {
        checks.push(format!(
            "in_flight_status_allowed: {}",
            input.status.as_deref().unwrap_or("running")
        ));
        return Ok(post_tool_output(mode, checks, errors));
    }

    if input.video_sha256_match == Some(false) {
        errors.push("video_sha256_match is false (bitstream was altered)".to_owned());
    } else if input.video_sha256_match == Some(true) {
        checks.push("video_sha256_match: true".to_owned());
    }

    if input.dv_input == Some(true) && input.dv_preserved != Some(true) {
        errors.push("Dolby Vision metadata was not preserved".to_owned());
    }
    if input.hdr10_plus_input == Some(true) && input.hdr10_plus_preserved != Some(true) {
        errors.push("HDR10+ T.35 metadata was not preserved".to_owned());
    }
    if let Some(bytes) = input.output_bytes
        && bytes > 4_294_967_295
        && input.co64_used != Some(true)
    {
        errors.push("MP4 output > 4 GiB without co64 64-bit chunk offsets".to_owned());
    }
    if let Some(scale) = input.mkv_timecode_scale_ns
        && scale != 100_000
    {
        errors.push(format!(
            "MKV TimecodeScale={scale} ns != required 100000 ns"
        ));
    }

    Ok(post_tool_output(mode, checks, errors))
}

fn check_job_record(rec: &JobRecord, checks: &mut Vec<String>, errors: &mut Vec<String>) {
    if rec.audit_passed {
        checks.push(format!("audit_passed: true (job {})", rec.job_id));
    } else {
        errors.push(format!("audit_passed is false for job {}", rec.job_id));
    }
    for path in &rec.output_files {
        if path.is_file() && fs::metadata(path).map(|m| m.len() > 0).unwrap_or(false) {
            checks.push(format!("output_non_empty: {}", path.display()));
        } else {
            errors.push(format!("output missing or empty: {}", path.display()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hooks_enforce_1mib_cap_malformed_json_and_4_modes() {
        let dir = std::env::temp_dir().join(format!("qhs_hook_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let input = dir.join("in.mp4");
        fs::write(&input, b"dummy").unwrap();
        let output = dir.join("out.mkv");

        // 1. PreWrite allow
        let ok_pre = run_hook(
            HookMode::PreWrite,
            Some(
                &json!({
                    "input_path": input,
                    "output_path": output,
                    "overwrite": false,
                    "extra_host_field": "ignored"
                })
                .to_string(),
            ),
        )
        .unwrap();
        assert!(ok_pre.ok);
        assert_eq!(
            ok_pre.hook_specific_output.unwrap()["permissionDecision"],
            json!("allow")
        );

        // 2. PreWrite deny on symlink input == output
        #[cfg(unix)]
        {
            let link = dir.join("alias.mp4");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            let deny_sym = run_hook(
                HookMode::PreWrite,
                Some(&json!({ "input_path": input, "output_path": link }).to_string()),
            )
            .unwrap();
            assert!(!deny_sym.ok);
            assert_eq!(
                deny_sym.hook_specific_output.unwrap()["permissionDecision"],
                json!("deny")
            );
        }

        // 3. PreDecode allow & deny
        let ok_dec = run_hook(
            HookMode::PreDecode,
            Some(
                &json!({
                    "input_path": input,
                    "source_track_index": 0,
                    "joc_mode": "core_bed_only",
                    "channels_out": "stereo"
                })
                .to_string(),
            ),
        )
        .unwrap();
        assert!(ok_dec.ok);

        let deny_dec = run_hook(
            HookMode::PreDecode,
            Some(&json!({ "input_path": input, "source_track_index": -1 }).to_string()),
        )
        .unwrap();
        assert!(!deny_dec.ok);

        // 4. PostQuality allows running, blocks failed/drift/temp_wav
        let run_q = run_hook(
            HookMode::PostQuality,
            Some(&json!({ "status": "running", "audit_passed": false }).to_string()),
        )
        .unwrap();
        assert!(run_q.ok);

        let block_q = run_hook(
            HookMode::PostQuality,
            Some(
                &json!({
                    "status": "completed",
                    "audit_passed": true,
                    "temp_wav_files_created": 1,
                    "timeline_drift_ms": 0.25
                })
                .to_string(),
            ),
        )
        .unwrap();
        assert!(!block_q.ok);
        assert_eq!(block_q.decision, Some("block"));

        // 5. PostPassthrough blocks sha256 mismatch
        let block_pass = run_hook(
            HookMode::PostPassthrough,
            Some(
                &json!({
                    "status": "completed",
                    "video_sha256_match": false,
                    "mkv_timecode_scale_ns": 100000
                })
                .to_string(),
            ),
        )
        .unwrap();
        assert!(!block_pass.ok);
        assert_eq!(block_pass.decision, Some("block"));

        // 6. Malformed JSON & > 1 MiB stdin cap
        assert!(run_hook(HookMode::PreWrite, Some("{bad json")).is_err());
        let oversized = "a".repeat(MAX_HOOK_STDIN_BYTES + 1);
        let err_big = run_hook(HookMode::PreWrite, Some(&oversized)).unwrap_err();
        assert_eq!(err_big.error_code(), "ERR_INPUT_TOO_LARGE");

        let _ = fs::remove_dir_all(&dir);
    }
}
