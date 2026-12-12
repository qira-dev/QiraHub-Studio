//! Emotion-preserving AI Dubbing engine (`qhs-dub`) — Phases 8 & 9:
//! 3-Stem Separation, Diarization, `CanonicalPlate`, Config-Driven Dubbing,
//! `QualityCritic` & Joint-Stereo `WSOLA` (`plan/08_DUBBING_AND_MUX_SPEC.md`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contracts;
pub mod critic;
pub mod diarization;
pub mod dubber;
pub mod error;
pub mod plate;
pub mod providers;
pub mod separation;

pub use contracts::{
    CANONICAL_PLATE_SCHEMA_VERSION, CanonicalPlate, DubMode, DubSegment, MAX_OVERLAP_LANES,
    OverlapGroup, StemPaths, VoiceProfile,
};
pub use critic::{
    CLIPPING_PEAK_CEILING, CriticAnalyzer, CriticReport, DefaultCriticAnalyzer, MAX_DURATION_RATIO,
    MIN_DURATION_RATIO, SPEAKER_COSINE_FLOOR, cosine_similarity, evaluate_dub_attempt,
    has_clipping, has_multiword_source_leakage,
};
pub use diarization::{
    MAX_REF_CLIP_MS, MIN_REF_CLIP_MS, PureRustDiarizer, build_overlap_groups, build_voice_profiles,
    neutral_stock_embedding,
};
pub use dubber::{
    DubLanguageConfig, DubbedSegmentOutput, MAX_CRITIC_RETRIES, MAX_TRANSLATOR_CONDENSE_PASSES,
    deterministic_dub_seed, dub_plate_language, dubbed_segments_dir, normalize_numbers_if_needed,
    prepare_tts_text,
};
pub use error::{DubError, Result};
pub use plate::{
    DubWalRecord, append_dub_wal, build_or_reuse_canonical_plate, load_canonical_plate,
    replay_and_repair_dub_wal,
};
pub use providers::{
    AsrProvider, AuthCircuitBreaker, DiarizationProvider, DiarizedTurn, SeparatedStems,
    SeparationProvider, TranslatorProvider, TtsProvider, redact_secrets, run_with_oom_backoff,
};
pub use separation::{PureRustStemSeparator, write_stereo_f32_wav};
