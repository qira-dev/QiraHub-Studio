//! Error types for `qh-translate`.

use thiserror::Error;

/// Errors returned by NLLB-200 GGUF loading, SentencePiece tokenization, or translation.
#[derive(Debug, Error)]
pub enum TranslateError {
    /// GGUF or ASR-shared model loading error.
    #[error("model load error: {0}")]
    Model(#[from] qh_asr::AsrError),

    /// Core / WAL error.
    #[error("core error: {0}")]
    Core(#[from] qh_core::Error),

    /// Missing required NLLB tensor or metadata.
    #[error("missing NLLB component `{0}`")]
    MissingComponent(String),

    /// SentencePiece tokenizer error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Invalid translation input or configuration.
    #[error("invalid translation input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias for `qh-translate`.
pub type Result<T> = std::result::Result<T, TranslateError>;
