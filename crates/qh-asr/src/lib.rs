//! The Whisper transcription engine of `qhs`.
//!
//! Pure-Rust GGUF v3 streaming loader, Whisper log-Mel spectrogram extractor,
//! encoder & KV-cached decoder (`whisper-large-v3-turbo` / `whisper-small`),
//! per-chunk language detection, cross-attention DTW word timestamps,
//! anti-hallucination guards, and physical-core parallel WAL pipeline
//! (`plan/03_MEDIA_VAD_AND_ASR_SPEC.md`, section 3).

#![forbid(unsafe_code)]

pub mod dtw;
pub mod error;
pub mod gguf;
pub mod guards;
pub mod mel;
pub mod model;
pub mod pipeline;
pub mod tokenizer;

pub use dtw::{ENCODER_FRAME_MS, MAX_ENCODER_FRAMES, TokenAttention, align_words_dtw};
pub use error::{AsrError, Result};
pub use gguf::{GgmlType, GgufFile, GgufTensorInfo, GgufValue, WhisperConfig};
pub use guards::{
    GuardVerdict, TEMPERATURE_LADDER, compression_ratio, evaluate_guards,
    has_ngram_repetition_loop, is_blacklisted_hallucination,
};
pub use mel::{
    WHISPER_CHUNK_SAMPLES, WHISPER_HOP_LENGTH, WHISPER_N_FRAMES, WHISPER_SAMPLE_RATE,
    WhisperMelExtractor,
};
pub use model::{ChunkDecodeOutput, LinearWeight, WhisperModel};
pub use pipeline::{AsrChunkDecoder, transcribe_segments};
pub use tokenizer::WhisperTokenizer;
