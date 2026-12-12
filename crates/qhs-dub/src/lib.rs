//! Emotion-preserving AI Dubbing engine (`qhs-dub`) — Phases 8 & 9:
//! 3-Stem Separation, Diarization, `CanonicalPlate`, Config-Driven Dubbing,
//! `QualityCritic` & Joint-Stereo `WSOLA` (`plan/08_DUBBING_AND_MUX_SPEC.md`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contracts;
pub mod critic;
pub mod diarization;
pub mod dubber;
pub mod encoder;
pub mod error;
pub mod mastering;
pub mod mixer;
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
pub use encoder::{
    AAC_FRAME_SAMPLES, AAC_PRIMING_SAMPLES, AacFrame, AudioQualityProfile, OPUS_CODEC_DELAY_NS,
    OPUS_FRAME_SAMPLES, OPUS_PRE_SKIP, OPUS_SEEK_PRE_ROLL_NS, OpusPacket,
    build_aac_lc_audio_specific_config, build_esds_payload, build_opus_head, build_opus_tags,
    encode_aac_lc_stereo, encode_opus_stereo_vbr, write_ogg_opus_sidecar,
};
pub use error::{DubError, Result};
pub use mastering::{
    EBU_TARGET_LUFS, EBU_TOLERANCE_LU, LIMITER_LOOKAHEAD_MS, LIMITER_OVERSAMPLE_FACTOR,
    MasteringReport, TRUE_PEAK_CEILING_DBTP, TRUE_PEAK_CEILING_LINEAR,
    apply_lookahead_true_peak_limiter, master_ebu_r128_stereo, measure_integrated_lufs_stereo,
    measure_true_peak_dbtp_stereo,
};
pub use mixer::{
    MAX_REVERB_WET_MIX, MAX_SHARED_LANGUAGE_TRACKS, MIX_CHUNK_FRAMES, MixDialogueEvent, MixStats,
    MixerConfig, SharedStems, StreamingStudioMixer, read_stereo_f32_wav,
};
pub use plate::{
    DubWalRecord, append_dub_wal, build_or_reuse_canonical_plate, load_canonical_plate,
    replay_and_repair_dub_wal,
};
pub use providers::{
    AsrProvider, AuthCircuitBreaker, DiarizationProvider, DiarizedTurn, SeparatedStems,
    SeparationProvider, TranslatorProvider, TtsProvider, redact_secrets, run_with_oom_backoff,
};
pub use separation::{PureRustStemSeparator, write_stereo_f32_wav};
