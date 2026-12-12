//! Error types for the `qhs-dub` engine.

use std::path::PathBuf;
use thiserror::Error;

/// Result alias for `qhs-dub`.
pub type Result<T> = std::result::Result<T, DubError>;

/// Errors returned by 3-stem separation, diarization, provider adapters, and `CanonicalPlate` persistence.
#[derive(Debug, Error)]
pub enum DubError {
    /// Core or media extraction failure.
    #[error(transparent)]
    Core(#[from] qhs_core::Error),

    /// Filesystem I/O error.
    #[error("I/O error on `{path}`: {source}")]
    Io {
        /// File path involved.
        path: PathBuf,
        /// Underlying OS error.
        source: std::io::Error,
    },

    /// JSON serialization/deserialization error.
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),

    /// Provider execution failed (e.g., OOM, timeout, or circuit breaker tripped).
    #[error("provider `{provider}` failed: {detail}")]
    Provider {
        /// Provider name.
        provider: String,
        /// Failure detail (redacted of any secret tokens).
        detail: String,
    },

    /// Invalid or corrupt audio/stem input.
    #[error("invalid audio input: {0}")]
    InvalidAudio(String),
}
