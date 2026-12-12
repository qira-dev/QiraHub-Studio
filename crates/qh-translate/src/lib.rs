//! The NLLB-200 translation engine of `qhsub`.
//!
//! The distilled 600M model in `Q4_K_M`, its SentencePiece tokenizer, the
//! 3–5 line sliding context window with `[L0..Lk]` index verification, and
//! same-language passthrough are specified in
//! `plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md` (section 1). They are built in
//! Phase 4 of `plan/05_ROADMAP_PHASES.md`.
#![forbid(unsafe_code)]
