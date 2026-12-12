//! Emotion-preserving AI Dubbing engine (`qhs-dub`) — Phase 8:
//! 3-Stem Separation, Diarization & `CanonicalPlate` (`plan/08_DUBBING_AND_MUX_SPEC.md`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contracts;
pub mod diarization;
pub mod error;
pub mod plate;
pub mod providers;
pub mod separation;

pub use contracts::{
    CANONICAL_PLATE_SCHEMA_VERSION, CanonicalPlate, DubMode, DubSegment, MAX_OVERLAP_LANES,
    OverlapGroup, StemPaths, VoiceProfile,
};
pub use diarization::{
    MAX_REF_CLIP_MS, MIN_REF_CLIP_MS, PureRustDiarizer, build_overlap_groups, build_voice_profiles,
    neutral_stock_embedding,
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
