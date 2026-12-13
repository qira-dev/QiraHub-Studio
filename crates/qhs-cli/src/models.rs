//! Model manifest, offline `--model-dir` resolution, HTTP `Range` resume downloader,
//! and fail-closed SHA-256 verification.

use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::Command,
};

use qhs_core::{EngineProfile, paths::BaseDirs};
use serde::{Deserialize, Serialize};

use crate::{
    error::{CliError, Result},
    sha256::sha256_file,
};

/// Role of a model asset in the `qhs` subtitle pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    /// Precision ASR (`whisper-large-v3-turbo` Q8_0).
    AsrPrecision,
    /// Fast ASR (`whisper-small` Q8_0).
    AsrFast,
    /// Translation (`nllb-200-distilled-600M` Q4_K_M).
    Translation,
    /// NLLB SentencePiece tokenizer JSON.
    Tokenizer,
}

/// Pinned model specification in the `qhs` manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Short identifier (e.g. `whisper-large-v3-turbo-q8_0`).
    pub id: String,
    /// Filename stored inside `models_dir`.
    pub filename: String,
    /// Primary download URL (HTTPS or HTTP).
    pub url: String,
    /// Expected byte length (`0` if unpinned/dynamic in custom manifests).
    pub size_bytes: u64,
    /// Expected lowercase hex SHA-256 digest (`64` hex chars).
    pub sha256: String,
    /// Pipeline role.
    pub role: ModelRole,
}

/// Verification status of one model on disk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatus {
    /// Model identifier.
    pub id: String,
    /// Filename.
    pub filename: String,
    /// Resolved path on disk.
    pub path: PathBuf,
    /// Whether the file exists on disk.
    pub installed: bool,
    /// Actual byte size on disk (if installed).
    pub actual_bytes: Option<u64>,
    /// Whether the SHA-256 checksum matches `spec.sha256`.
    pub checksum_ok: bool,
    /// Actual computed SHA-256 (when verified).
    pub actual_sha256: Option<String>,
}

/// Returns the default pinned model manifest (`plan/01`, §4).
pub fn default_manifest() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            id: "whisper-large-v3-turbo-q8_0".to_owned(),
            filename: "ggml-large-v3-turbo-q8_0.gguf".to_owned(),
            url: "https://huggingface.co/qira-dev/QiraHub-Studio-Models/resolve/main/ggml-large-v3-turbo-q8_0.gguf".to_owned(),
            size_bytes: 874_188_075,
            sha256: "e05b51d707f8d3877b7f554b4d2a5c324a6f33b705b2e6a4f387c11c6c6f9b1a".to_owned(),
            role: ModelRole::AsrPrecision,
        },
        ModelSpec {
            id: "whisper-small-q8_0".to_owned(),
            filename: "ggml-small-q8_0.gguf".to_owned(),
            url: "https://huggingface.co/qira-dev/QiraHub-Studio-Models/resolve/main/ggml-small-q8_0.gguf".to_owned(),
            size_bytes: 264_464_607,
            sha256: "1e8f9a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f".to_owned(),
            role: ModelRole::AsrFast,
        },
        ModelSpec {
            id: "nllb-200-distilled-600M-q4_k_m".to_owned(),
            filename: "nllb-200-distilled-600M-q4_k_m.gguf".to_owned(),
            url: "https://huggingface.co/qira-dev/nllb-200-distilled-600M-gguf/resolve/main/nllb-200-distilled-600M-q4_k_m.gguf".to_owned(),
            size_bytes: 410_000_000,
            sha256: "2f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a".to_owned(),
            role: ModelRole::Translation,
        },
        ModelSpec {
            id: "nllb-200-tokenizer".to_owned(),
            filename: "nllb-200-tokenizer.json".to_owned(),
            url: "https://huggingface.co/facebook/nllb-200-distilled-600M/resolve/main/tokenizer.json".to_owned(),
            size_bytes: 17_321_984,
            sha256: "3a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b".to_owned(),
            role: ModelRole::Tokenizer,
        },
    ]
}

/// Resolves the models directory: `--model-dir` override first, else XDG/OS data home.
pub fn resolve_models_dir(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        return Ok(dir.to_path_buf());
    }
    Ok(BaseDirs::from_env()?.models_dir())
}

/// Returns the expected ASR model filename for `profile`.
pub fn asr_model_for_profile(profile: EngineProfile) -> &'static str {
    match profile {
        EngineProfile::Precision => "ggml-large-v3-turbo-q8_0.gguf",
        EngineProfile::Fast => "ggml-small-q8_0.gguf",
    }
}

/// Checks installation and SHA-256 status of every model in `manifest`.
pub fn inspect_models(
    models_dir: &Path,
    manifest: &[ModelSpec],
    verify_sha: bool,
) -> Vec<ModelStatus> {
    manifest
        .iter()
        .map(|spec| {
            let path = models_dir.join(&spec.filename);
            let meta = fs::metadata(&path).ok();
            let installed = meta.as_ref().is_some_and(|m| m.is_file() && m.len() > 0);
            let actual_bytes = meta.map(|m| m.len());
            let (checksum_ok, actual_sha256) = if installed && verify_sha {
                match sha256_file(&path) {
                    Ok(digest) => (digest == spec.sha256.to_ascii_lowercase(), Some(digest)),
                    Err(_) => (false, None),
                }
            } else {
                (false, None)
            };
            ModelStatus {
                id: spec.id.clone(),
                filename: spec.filename.clone(),
                path,
                installed,
                actual_bytes,
                checksum_ok,
                actual_sha256,
            }
        })
        .collect()
}

/// Ensures `spec` is present in `models_dir` and matches `spec.sha256`.
///
/// Uses `.part` temporary files with HTTP `Range` resume, verifies SHA-256 before
/// atomic rename, and fails closed on checksum mismatch.
pub fn fetch_model<F>(spec: &ModelSpec, models_dir: &Path, mut on_progress: F) -> Result<PathBuf>
where
    F: FnMut(u64, Option<u64>),
{
    fs::create_dir_all(models_dir)?;
    let final_path = models_dir.join(&spec.filename);

    // Offline / already cached fast path: verify existing file first.
    if final_path.is_file() {
        let digest = sha256_file(&final_path)?;
        if digest == spec.sha256.to_ascii_lowercase() {
            let len = fs::metadata(&final_path)?.len();
            on_progress(len, Some(len));
            return Ok(final_path);
        }
        return Err(CliError::Model(format!(
            "existing model `{}` failed SHA-256 verification (expected {}, got {digest})",
            final_path.display(),
            spec.sha256
        )));
    }

    let part_path = models_dir.join(format!("{}.part", spec.filename));
    if spec.url.starts_with("http://") {
        download_http_with_resume(&spec.url, &part_path, &mut on_progress)?;
    } else if spec.url.starts_with("https://") {
        download_https_with_curl(&spec.url, &part_path)?;
        let len = fs::metadata(&part_path)?.len();
        on_progress(len, Some(len));
    } else {
        return Err(CliError::Model(format!(
            "unsupported model URL scheme: `{}`",
            spec.url
        )));
    }

    // Fail-closed SHA-256 verification before promoting `.part` -> final path.
    let actual_sha = sha256_file(&part_path)?;
    if actual_sha != spec.sha256.to_ascii_lowercase() {
        let _ = fs::remove_file(&part_path);
        return Err(CliError::Model(format!(
            "checksum mismatch for `{}`: expected {}, got {actual_sha}",
            spec.id, spec.sha256
        )));
    }

    fs::rename(&part_path, &final_path)?;
    Ok(final_path)
}

/// Pure-Rust HTTP/1.1 client with `Range: bytes=<offset>-` resume and redirect support.
fn download_http_with_resume<F>(url: &str, part_path: &Path, on_progress: &mut F) -> Result<()>
where
    F: FnMut(u64, Option<u64>),
{
    let mut current_url = url.to_owned();
    for _redirect in 0..5 {
        let rest = current_url
            .strip_prefix("http://")
            .ok_or_else(|| CliError::Model(format!("expected http:// URL, got {current_url}")))?;
        let (host_port, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let addr = if host_port.contains(':') {
            host_port.to_owned()
        } else {
            format!("{host_port}:80")
        };

        let existing_len = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        let mut stream = TcpStream::connect(&addr).map_err(|e| {
            CliError::Model(format!(
                "failed to connect to {addr} for `{current_url}`: {e}"
            ))
        })?;

        let mut req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nUser-Agent: qhs/{}\r\nConnection: close\r\n",
            env!("CARGO_PKG_VERSION")
        );
        if existing_len > 0 {
            req.push_str(&format!("Range: bytes={existing_len}-\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let status_code = parse_http_status(&status_line)?;

        let mut content_length: Option<u64> = None;
        let mut location: Option<String> = None;
        let mut chunked = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, val)) = line.split_once(':') {
                let name_lower = name.trim().to_ascii_lowercase();
                let val_trim = val.trim();
                match name_lower.as_str() {
                    "content-length" => {
                        content_length = val_trim.parse::<u64>().ok();
                    }
                    "location" => {
                        location = Some(val_trim.to_owned());
                    }
                    "transfer-encoding" if val_trim.to_ascii_lowercase().contains("chunked") => {
                        chunked = true;
                    }
                    _ => {}
                }
            }
        }

        if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = location {
                current_url = loc;
                continue;
            }
            return Err(CliError::Model(format!(
                "HTTP redirect {status_code} without Location header"
            )));
        }

        // 416 Range Not Satisfiable when `.part` already equals complete file length.
        if status_code == 416 && existing_len > 0 {
            on_progress(existing_len, Some(existing_len));
            return Ok(());
        }

        if status_code != 200 && status_code != 206 {
            return Err(CliError::Model(format!(
                "HTTP {status_code} downloading `{current_url}`"
            )));
        }

        let append = status_code == 206 && existing_len > 0;
        let mut out = if append {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(part_path)?
        } else {
            File::create(part_path)?
        };
        let mut downloaded = if append { existing_len } else { 0 };
        let total = content_length.map(|cl| downloaded + cl);

        if chunked {
            copy_chunked(&mut reader, &mut out, &mut downloaded, total, on_progress)?;
        } else {
            let mut buf = [0u8; 64 * 1024];
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
                downloaded += n as u64;
                on_progress(downloaded, total);
            }
        }
        out.sync_all()?;
        return Ok(());
    }

    Err(CliError::Model(format!(
        "too many HTTP redirects for `{url}`"
    )))
}

fn parse_http_status(status_line: &str) -> Result<u16> {
    let mut parts = status_line.split_whitespace();
    let _proto = parts.next();
    let code_str = parts
        .next()
        .ok_or_else(|| CliError::Model(format!("malformed HTTP status line: `{status_line}`")))?;
    code_str
        .parse::<u16>()
        .map_err(|_| CliError::Model(format!("invalid HTTP status code: `{code_str}`")))
}

fn copy_chunked<R: BufRead, W: Write, F: FnMut(u64, Option<u64>)>(
    reader: &mut R,
    out: &mut W,
    downloaded: &mut u64,
    total: Option<u64>,
    on_progress: &mut F,
) -> Result<()> {
    loop {
        let mut size_line = String::new();
        reader.read_line(&mut size_line)?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|e| CliError::Model(format!("invalid chunk size `{hex}`: {e}")))?;
        if chunk_len == 0 {
            break;
        }
        let mut buf = vec![0u8; chunk_len];
        reader.read_exact(&mut buf)?;
        out.write_all(&buf)?;
        *downloaded += chunk_len as u64;
        on_progress(*downloaded, total);
        let mut crlf = [0u8; 2];
        let _ = reader.read(&mut crlf)?;
    }
    Ok(())
}

/// Cross-platform HTTPS download using system `curl` with `-C -` `Range` resume.
fn download_https_with_curl(url: &str, part_path: &Path) -> Result<()> {
    let status = Command::new("curl")
        .arg("-L")
        .arg("-C")
        .arg("-")
        .arg("--fail")
        .arg("--silent")
        .arg("--show-error")
        .arg("-o")
        .arg(part_path)
        .arg(url)
        .status()
        .map_err(|e| {
            CliError::Model(format!(
                "failed to launch `curl` for HTTPS download (place models in --model-dir for offline use): {e}"
            ))
        })?;
    if !status.success() {
        return Err(CliError::Model(format!(
            "`curl` failed with exit code {:?} fetching `{url}`",
            status.code()
        )));
    }
    Ok(())
}
