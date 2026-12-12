//! DSP pre-conditioning and the VAD splitter of `qhs`.
//!
//! An `80 Hz` Butterworth high-pass, frame-level RMS AGC, and a dual-signal
//! energy and spectral VAD that merges and splits speech into segments of at
//! most 28 seconds, are specified in `plan/03_MEDIA_VAD_AND_ASR_SPEC.md`
//! (section 2).
//!
//! * [`filter`] — the high-pass and the AGC.
//! * [`vad`] — the per-10 ms-frame energy + spectral classifier.
//! * [`plan_from_pcm_file`] / [`plan_from_samples`] — the segment builder.
//! * [`plan_job`] — the same builder with `vad_plan` WAL checkpointing.
//!
//! They are built in Phase 2 of `plan/05_ROADMAP_PHASES.md`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod filter;
pub mod plan;
pub mod prosody;
pub mod vad;
pub mod wsola;

pub use filter::{Biquad, RmsAgc};
pub use plan::{VadConfig, plan_from_pcm_file, plan_from_samples, plan_job};
pub use prosody::{
    DUB_SAMPLE_RATE, ParalinguisticTag, ProsodyContour, analyze_prosody, apply_20hz_hpf,
    extract_paralinguistic_tags, flush_subnormals,
};
pub use vad::{FrameFeatures, HOP, SAMPLE_RATE, Vad, WIN};
pub use wsola::{
    WSOLA_BYPASS_MS, WSOLA_MAX_SPEED, WSOLA_MIN_SPEED, WsolaConfig, WsolaResult, WsolaScratch,
    compute_clamped_target_frames, trim_edge_silence_stereo, wsola_stretch_stereo,
};
