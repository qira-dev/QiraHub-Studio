//! Subtitle ergonomics, Unicode safety and format renderers of `qhsub`.
//!
//! Cue segmentation from word timestamps, NFC normalization, grapheme-cluster
//! and BiDi-safe wrapping, and the `.srt`, `.vtt`, `.ass`, `--dual` and `.json`
//! renderers are specified in `plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md`
//! (section 2). They are built in Phase 5 of `plan/05_ROADMAP_PHASES.md`.
#![forbid(unsafe_code)]
