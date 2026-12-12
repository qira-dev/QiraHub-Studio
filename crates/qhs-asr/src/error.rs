//! Error types for the `qhs-asr` crate.

use thiserror::Error;

/// Errors returned by GGUF loading, Mel extraction, Whisper inference, DTW alignment, or WAL pipeline.
#[derive(Debug, Error)]
pub enum AsrError {
    /// I/O error reading a GGUF model or audio backing file.
    #[error("ASR I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Malformed or unsupported GGUF v3 header, metadata, or tensor layout.
    #[error("invalid GGUF model: {0}")]
    InvalidGguf(String),

    /// Required model tensor or metadata key is missing.
    #[error("missing GGUF tensor or metadata `{0}`")]
    MissingModelComponent(String),

    /// Tokenizer decoding or vocabulary error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Core pipeline / WAL error propagated from `qhs-core`.
    #[error("core error: {0}")]
    Core(#[from] qhs_core::Error),

    /// Invalid ASR configuration or input dimensions.
    #[error("invalid ASR input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias for `qhs-asr`.
pub type Result<T> = std::result::Result<T, AsrError>;
