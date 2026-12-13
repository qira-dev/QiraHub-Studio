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

    /// Input path is not a regular file (directory, FIFO, or device).
    #[error("input path is not a regular file: {0}")]
    NotRegularFile(PathBuf),

    /// Another active job is already writing to this canonical output path.
    #[error("output path is busy with an active job: {0}")]
    OutputBusy(PathBuf),

    /// Active concurrent job queue has reached its physical-core limit.
    #[error("job queue full (max concurrent jobs = {0})")]
    QueueFull(usize),

    /// No job is registered under the requested job ID.
    #[error("job not found: {0}")]
    JobNotFound(String),

    /// Requested codec/track combination is incompatible with the target container.
    #[error("incompatible container: {0}")]
    IncompatibleContainer(String),

    /// `0`-audio AI video requires either `script_path` or `subtitle_path`.
    #[error("media has no audio track and requires script_path or subtitle_path: {0}")]
    NoAudioNeedsScript(PathBuf),

    /// Both `script_path` and `subtitle_path` were provided simultaneously.
    #[error("ambiguous timing source: provide either script_path or subtitle_path, not both")]
    AmbiguousTimingSource,

    /// Timeline or A/V drift exceeded the strict `< 0.1 ms` gate.
    #[error("timeline drift {0:.4} ms exceeds 0.1 ms limit")]
    DriftLimit(f64),

    /// Input text or payload exceeded the bounded size limit.
    #[error("input too large: {0}")]
    InputTooLarge(String),

    /// Internal panic or unexpected invariant failure caught cleanly.
    #[error("internal error: {0}")]
    Internal(String),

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

impl CliError {
    /// Machine-readable error code for MCP tools, hooks, and structured JSON output.
    #[must_use]
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::InvalidArgs(_) => "ERR_INVALID_ARGS",
            Self::MissingInput(_) => "ERR_FILE_NOT_FOUND",
            Self::NotRegularFile(_) => "ERR_NOT_REGULAR_FILE",
            Self::OutputExists(_) => "ERR_OUTPUT_EXISTS",
            Self::OutputBusy(_) => "ERR_OUTPUT_BUSY",
            Self::QueueFull(_) => "ERR_QUEUE_FULL",
            Self::JobNotFound(_) => "ERR_JOB_NOT_FOUND",
            Self::IncompatibleContainer(_) => "ERR_INCOMPATIBLE_CONTAINER",
            Self::NoAudioNeedsScript(_) => "ERR_NO_AUDIO_NEEDS_SCRIPT",
            Self::AmbiguousTimingSource => "ERR_AMBIGUOUS_TIMING_SOURCE",
            Self::DriftLimit(_) => "ERR_DRIFT_LIMIT",
            Self::InputTooLarge(_) => "ERR_INPUT_TOO_LARGE",
            Self::Internal(_) => "ERR_INTERNAL",
            Self::Core(err) => match err {
                qhs_core::Error::UnsupportedCodec { .. } => "ERR_UNSUPPORTED_CODEC",
                qhs_core::Error::UnsupportedContainer { .. } => "ERR_INCOMPATIBLE_CONTAINER",
                qhs_core::Error::NoAudioTrack { .. } => "ERR_NO_AUDIO_NEEDS_SCRIPT",
                qhs_core::Error::OutputExists { .. } => "ERR_OUTPUT_EXISTS",
                qhs_core::Error::JobNotFound { .. } => "ERR_JOB_NOT_FOUND",
                qhs_core::Error::JobCancelled => "ERR_CANCELLED",
                qhs_core::Error::ModelNotFound { .. }
                | qhs_core::Error::ModelChecksumMismatch { .. }
                | qhs_core::Error::ModelDownload { .. }
                | qhs_core::Error::InvalidModel { .. } => "ERR_MODEL_ERROR",
                qhs_core::Error::FileIo { source, .. }
                    if source.kind() == std::io::ErrorKind::NotFound =>
                {
                    "ERR_FILE_NOT_FOUND"
                }
                qhs_core::Error::Io(source) if source.kind() == std::io::ErrorKind::NotFound => {
                    "ERR_FILE_NOT_FOUND"
                }
                _ => "ERR_CORE",
            },
            Self::Media(msg) => {
                if msg.contains("unsupported codec")
                    || msg.contains("not supported by the pure-Rust decoder")
                {
                    "ERR_UNSUPPORTED_CODEC"
                } else if msg.contains("not a supported container") {
                    "ERR_INCOMPATIBLE_CONTAINER"
                } else {
                    "ERR_MEDIA"
                }
            }
            Self::Vad(_) => "ERR_VAD",
            Self::Asr(_) => "ERR_ASR",
            Self::Translate(_) => "ERR_TRANSLATE",
            Self::Subtitle(err) if err.to_string().contains("already exists") => {
                "ERR_OUTPUT_EXISTS"
            }
            Self::Subtitle(_) => "ERR_SUBTITLE",
            Self::Model(_) => "ERR_MODEL_ERROR",
            Self::AuditFailed(_) => "ERR_AUDIT_FAILED",
            Self::Cancelled(_) => "ERR_CANCELLED",
            Self::Mcp(_) => "ERR_MCP",
            Self::Io(err) if err.kind() == std::io::ErrorKind::NotFound => "ERR_FILE_NOT_FOUND",
            Self::Io(_) => "ERR_IO",
            Self::Json(_) => "ERR_JSON",
        }
    }

    /// Deterministic process exit code (`0=ok`, `2=usage/validation`, `3=missing_model`,
    /// `4=io/format_error`, `5=audit/gate_failed`).
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::InvalidArgs(_)
            | Self::NotRegularFile(_)
            | Self::OutputExists(_)
            | Self::OutputBusy(_)
            | Self::QueueFull(_)
            | Self::JobNotFound(_)
            | Self::IncompatibleContainer(_)
            | Self::NoAudioNeedsScript(_)
            | Self::AmbiguousTimingSource
            | Self::InputTooLarge(_) => 2,
            Self::Model(_) => 3,
            Self::Core(
                qhs_core::Error::ModelNotFound { .. }
                | qhs_core::Error::ModelChecksumMismatch { .. }
                | qhs_core::Error::ModelDownload { .. }
                | qhs_core::Error::InvalidModel { .. },
            ) => 3,
            Self::Core(
                qhs_core::Error::OutputExists { .. }
                | qhs_core::Error::JobNotFound { .. }
                | qhs_core::Error::UnknownIso6391 { .. }
                | qhs_core::Error::UnknownNllbLangCode { .. }
                | qhs_core::Error::AmbiguousLanguageCode { .. }
                | qhs_core::Error::UnknownEngineProfile { .. }
                | qhs_core::Error::InvalidJobKey { .. },
            ) => 2,
            Self::AuditFailed(_) | Self::DriftLimit(_) => 5,
            Self::MissingInput(_)
            | Self::Core(_)
            | Self::Media(_)
            | Self::Vad(_)
            | Self::Asr(_)
            | Self::Translate(_)
            | Self::Subtitle(_)
            | Self::Cancelled(_)
            | Self::Mcp(_)
            | Self::Io(_)
            | Self::Json(_)
            | Self::Internal(_) => 4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_and_exit_codes_are_deterministic() {
        assert_eq!(
            CliError::MissingInput(PathBuf::from("a.mp4")).error_code(),
            "ERR_FILE_NOT_FOUND"
        );
        assert_eq!(
            CliError::MissingInput(PathBuf::from("a.mp4")).exit_code(),
            4
        );
        assert_eq!(
            CliError::NotRegularFile(PathBuf::from("/tmp")).error_code(),
            "ERR_NOT_REGULAR_FILE"
        );
        assert_eq!(
            CliError::NotRegularFile(PathBuf::from("/tmp")).exit_code(),
            2
        );
        assert_eq!(
            CliError::OutputBusy(PathBuf::from("out.mp4")).error_code(),
            "ERR_OUTPUT_BUSY"
        );
        assert_eq!(CliError::QueueFull(4).error_code(), "ERR_QUEUE_FULL");
        assert_eq!(
            CliError::JobNotFound("abc".to_owned()).error_code(),
            "ERR_JOB_NOT_FOUND"
        );
        assert_eq!(
            CliError::NoAudioNeedsScript(PathBuf::from("v.mp4")).error_code(),
            "ERR_NO_AUDIO_NEEDS_SCRIPT"
        );
        assert_eq!(
            CliError::AmbiguousTimingSource.error_code(),
            "ERR_AMBIGUOUS_TIMING_SOURCE"
        );
        assert_eq!(CliError::DriftLimit(0.25).error_code(), "ERR_DRIFT_LIMIT");
        assert_eq!(CliError::DriftLimit(0.25).exit_code(), 5);
        assert_eq!(CliError::Model("missing".to_owned()).exit_code(), 3);
        assert_eq!(
            CliError::Internal("panic".to_owned()).error_code(),
            "ERR_INTERNAL"
        );
    }
}
