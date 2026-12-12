//! Error types for `qhs-translate`.

use thiserror::Error;

/// Errors returned by NLLB-200 GGUF loading, SentencePiece tokenization, or translation.
#[derive(Debug, Error)]
pub enum TranslateError {
    /// GGUF or ASR-shared model loading error.
    #[error("model load error: {0}")]
    Model(#[from] qhs_asr::AsrError),

    /// Core / WAL error.
    #[error("core error: {0}")]
    Core(#[from] qhs_core::Error),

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

/// Convenience result alias for `qhs-translate`.
pub type Result<T> = std::result::Result<T, TranslateError>;
