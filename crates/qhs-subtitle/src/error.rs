//! Error types for subtitle segmentation, formatting and output.

use std::path::PathBuf;

use thiserror::Error;

/// Convenience result type for `qhs-subtitle`.
pub type Result<T> = std::result::Result<T, SubtitleError>;

/// Errors produced during subtitle cue building, rendering or file writing.
#[derive(Debug, Error)]
pub enum SubtitleError {
    /// Refused to overwrite an existing subtitle file without `--overwrite`.
    #[error("subtitle file already exists (pass --overwrite to replace): {}", path.display())]
    AlreadyExists {
        /// Path that already exists on disk.
        path: PathBuf,
    },

    /// The destination path has no parent or file name.
    #[error("invalid subtitle output path: {}", path.display())]
    InvalidPath {
        /// Invalid destination path.
        path: PathBuf,
    },

    /// Filesystem I/O failure while writing a subtitle file.
    #[error("subtitle I/O error on {}: {source}", path.display())]
    Io {
        /// Path involved in the I/O failure.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// JSON telemetry serialization error.
    #[error("failed to serialize subtitle JSON telemetry: {0}")]
    Json(#[from] serde_json::Error),
}
