//! The NLLB-200 translation engine of `qhs`.
//!
//! Pure-Rust SentencePiece tokenizer (`256,206` vocab), NLLB-200 M2M100
//! encoder-decoder (`Q4_K` / `Q8_0` / `F32` over `qhs-asm-kernels`), 3–5 line
//! sliding context window with `[L0..Lk]` alignment recovery, same-language
//! passthrough, and atomic `WalRecord::TrDone` checkpointing
//! (`plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md`, section 1).

#![forbid(unsafe_code)]

pub mod error;
pub mod model;
pub mod pipeline;
pub mod tokenizer;
pub mod window;

pub use error::{Result, TranslateError};
pub use model::{NllbConfig, NllbModel};
pub use pipeline::{TranslatedSegment, TranslatedTrackSegments, translate_transcript};
pub use tokenizer::NllbTokenizer;
pub use window::{
    TextTranslator, WINDOW_CORE_LINES, format_marked_batch, parse_marked_batch,
    translate_window_with_fallback,
};
