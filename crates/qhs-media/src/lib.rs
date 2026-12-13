//! Zero-FFmpeg media extraction for `qhs`.
//!
//! This crate demuxes and decodes the audio track of a video or audio file to
//! a `16 kHz` mono `f32` PCM stream, without decoding a single video frame.
//! Containers, codecs, resampling and the proprietary-codec fallback policy
//! are specified in `plan/03_MEDIA_VAD_AND_ASR_SPEC.md` (section 1).
//!
//! * [`probe`] lists the audio tracks of a file.
//! * [`extract_pcm`] writes the selected track to a cache-backed `audio.f32`.
//! * [`Resampler`] is the polyphase `→ 16 kHz` filter used by that extraction.
//!
//! Sample `n` of the result is `n / 16 000` seconds into the file. That is
//! the job of the private `bmff` module, which reads the edit list that an
//! MP4 or MOV uses to delay a track or mark its encoder priming, and of the
//! private `timeline` module, which places every packet by its timestamp and
//! fills the hole a lost packet leaves with silence.
//!
//! The demuxer and decoder are Phase 2 of `plan/05_ROADMAP_PHASES.md`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod codecs;
pub mod decode;
pub mod demux;
pub mod resampler;
pub mod timeline;

pub use decode::{
    AudioTrackInfo, DecodedPcm, DualTapPcm, ExtractOptions, MediaInfo, PcmSink, extract_dual_tap,
    extract_pcm, probe,
};
pub use resampler::{DUB_TARGET_RATE, Resampler, TARGET_RATE};
pub use timeline::RationalTimeline;
