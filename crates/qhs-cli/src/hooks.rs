//! Native Rust guard hooks (`qhs hook pre|post`) per `plan/07`, §5.
//!
//! Zero Python or Node runtime required — runs inside the `qhs` binary itself.

use std::{
    fs,
    io::{self, Read},
    path::PathBuf,
};

use qhs_core::EngineProfile;
use serde::{Deserialize, Serialize};
use unicode_normalization::is_nfc;

use crate::{
    error::{CliError, Result},
    models::{asr_model_for_profile, resolve_models_dir},
    runner::{JobRecord, read_job_record, resolve_job_dir},
};

/// Hook invocation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookMode {
    Pre,
    Post,
}

#[derive(Debug, Default, Deserialize)]
struct HookInput {
    #[serde(default)]
    video_path: Option<PathBuf>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    output_files: Vec<PathBuf>,
    #[serde(default)]
    model_dir: Option<PathBuf>,
    #[serde(default)]
    profile: Option<String>,
}

/// Output emitted by `qhs hook pre|post`.
#[derive(Debug, Serialize)]
pub struct HookOutput {
    pub ok: bool,
    pub mode: &'static str,
    pub checks: Vec<String>,
    pub errors: Vec<String>,
}

/// Executes `qhs hook pre|post`, reading JSON context from `stdin_json` (or `io::stdin` if `None`).
pub fn run_hook(mode: HookMode, stdin_json: Option<&str>) -> Result<HookOutput> {
    let raw = match stdin_json {
        Some(s) => s.to_owned(),
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
    };
    let input: HookInput = if raw.trim().is_empty() {
        HookInput::default()
    } else {
        serde_json::from_str(&raw)
            .map_err(|e| CliError::InvalidArgs(format!("invalid hook JSON payload: {e}")))?
    };

    match mode {
        HookMode::Pre => run_pre_hook(&input),
        HookMode::Post => run_post_hook(&input),
    }
}

fn run_pre_hook(input: &HookInput) -> Result<HookOutput> {
    let mut checks = Vec::new();
    let mut errors = Vec::new();

    if let Some(video) = &input.video_path {
        if video.is_file() {
            checks.push(format!("video_exists: {}", video.display()));
        } else {
            errors.push(format!("target video path not found: {}", video.display()));
        }
    }

    let profile = match input.profile.as_deref() {
        Some("fast") => EngineProfile::Fast,
        _ => EngineProfile::Precision,
    };
    match resolve_models_dir(input.model_dir.as_deref()) {
        Ok(dir) => {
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
        Err(e) => errors.push(format!("cannot resolve models_dir: {e}")),
    }

    Ok(HookOutput {
        ok: errors.is_empty(),
        mode: "pre",
        checks,
        errors,
    })
}

fn run_post_hook(input: &HookInput) -> Result<HookOutput> {
    let mut checks = Vec::new();
    let mut errors = Vec::new();

    if let Some(job_id) = &input.job_id {
        match resolve_job_dir(None, job_id).and_then(|d| read_job_record(&d)) {
            Ok(rec) => {
                check_job_record(&rec, &mut checks, &mut errors);
            }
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

    Ok(HookOutput {
        ok: errors.is_empty(),
        mode: "post",
        checks,
        errors,
    })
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
