//! Error types for the `qhs` CLI, model manager, pipeline runner, and MCP server.

use std::path::PathBuf;

use thiserror::Error;

/// Unified error type for `qhs-cli`.
#[derive(Debug, Error)]
pub enum CliError {
    /// Invalid CLI arguments or flags.
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),

    /// Required input file does not exist or is unreadable.
    #[error("input file not found: {0}")]
    MissingInput(PathBuf),

    /// Output file already exists and `--overwrite` was not set.
    #[error("output already exists (pass --overwrite to replace): {0}")]
    OutputExists(PathBuf),

    /// Core error.
    #[error(transparent)]
    Core(#[from] qhs_core::Error),

    /// Media extraction / probe error.
    #[error("media error: {0}")]
    Media(String),

    /// VAD / DSP error.
    #[error("vad error: {0}")]
    Vad(String),

    /// ASR error.
    #[error(transparent)]
    Asr(#[from] qhs_asr::AsrError),

    /// Translation error.
    #[error(transparent)]
    Translate(#[from] qhs_translate::TranslateError),

    /// Subtitle formatting / write error.
    #[error(transparent)]
    Subtitle(#[from] qhs_subtitle::SubtitleError),

    /// Model management / download / checksum error.
    #[error("model error: {0}")]
    Model(String),

    /// Post-generation precision audit failed.
    #[error("post-generation audit failed: {0}")]
    AuditFailed(String),

    /// Job was cancelled.
    #[error("job cancelled: {0}")]
    Cancelled(String),

    /// MCP protocol / transport error.
    #[error("mcp error: {0}")]
    Mcp(String),

    /// Standard I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization/deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Convenience `Result` alias for `qhs-cli`.
pub type Result<T> = std::result::Result<T, CliError>;
