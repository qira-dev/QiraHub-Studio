//! The Whisper transcription engine of `qhsub`.
//!
//! A pure-Rust GGUF v3 `mmap` loader, the `whisper-large-v3-turbo` (or
//! `whisper-small`) encoder and KV-cached decoder, per-chunk language
//! detection, cross-attention DTW word timestamps, and the anti-hallucination
//! guards are specified in `plan/03_MEDIA_VAD_AND_ASR_SPEC.md` (section 3).
//! They are built in Phase 3 of `plan/05_ROADMAP_PHASES.md`.
#![forbid(unsafe_code)]
