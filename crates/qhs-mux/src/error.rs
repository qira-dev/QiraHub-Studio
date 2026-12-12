//! Error types for `qhs-mux`.

use std::path::PathBuf;
use thiserror::Error;

/// Result alias for `qhs-mux`.
pub type Result<T> = std::result::Result<T, MuxError>;

/// Errors returned by the 250-track single-pass muxer and post-mux self-probe.
#[derive(Debug, Error)]
pub enum MuxError {
    /// Core error.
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

    /// Output path matches input path (`fail closed` invariant).
    #[error("output path `{0}` must not equal input path")]
    SameInputOutputPath(PathBuf),

    /// Invalid mux input or container constraint violation.
    #[error("invalid mux configuration: {0}")]
    InvalidInput(String),

    /// Post-mux self-probe failed (`qhs probe`).
    #[error("post-mux probe failed: {0}")]
    ProbeFailed(String),
}
