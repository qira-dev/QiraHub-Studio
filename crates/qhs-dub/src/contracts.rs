//! Canonical Rust data contracts for `CanonicalPlate` (`plan/08`, §2).

use std::path::PathBuf;

use qhs_core::Iso639_1;
use qhs_dsp_vad::{ParalinguisticTag, ProsodyContour};
use serde::{Deserialize, Serialize};

/// Current `CanonicalPlate` schema version.
pub const CANONICAL_PLATE_SCHEMA_VERSION: u32 = 1;

/// Maximum simultaneous active voice lanes in an [`OverlapGroup`].
pub const MAX_OVERLAP_LANES: usize = 3;

/// Immutable, read-only `Arc`-shared analysis & separation plate built once per video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalPlate {
    /// Schema version (currently `1`).
    pub schema_version: u32,
    /// Deterministic `BLAKE3` job key bytes.
    pub job_key: [u8; 32],
    /// Always `48_000` Hz canonical.
    pub sample_rate: u32,
    /// Track-0 post-`elst` presentation start anchor in nanoseconds.
    pub track0_effective_start_ns: i64,
    /// Total duration in nanoseconds.
    pub video_duration_ns: u64,
    /// Separated stem paths (`Dialogue`, `Music`, `SFX/Nature`).
    pub stems: StemPaths,
    /// Diarized speakers with clean `3.0s..15.0s` reference clip or neutral fallback.
    pub speakers: Vec<VoiceProfile>,
    /// Chronological dub segments with prosody contours and paralinguistic tags.
    pub segments: Vec<DubSegment>,
    /// Simultaneous multi-speaker lanes (capped at `<= 3` active lanes).
    pub overlap_groups: Vec<OverlapGroup>,
}

/// Paths to the separated `48 kHz` Stereo `f32` WAV stems.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StemPaths {
    /// Separated clean dialogue (`48 kHz` Stereo `f32`).
    pub dialogue_wav: PathBuf,
    /// Separated music bed (`48 kHz` Stereo `f32`).
    pub music_wav: PathBuf,
    /// Locked `NON_SPEECH_PASS_THROUGH` SFX / Nature bed (`0..-3 dB`).
    pub sfx_nature_wav: PathBuf,
    /// Estimated music-to-dialogue bleed in dB (verified within `-25..-35 dB` neural bound).
    pub music_bleed_db_est: f32,
}

/// Diarized speaker voice profile and clean reference clip metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceProfile {
    /// Deterministic speaker identifier (`0..N`).
    pub speaker_id: u32,
    /// Path to `3.0s..15.0s` clean, non-overlapping reference WAV (`None` if neutral fallback used).
    pub ref_clip_wav: Option<PathBuf>,
    /// Duration of the clean reference speech in milliseconds.
    pub ref_duration_ms: u64,
    /// `true` when clean speech was `< 3.0s` and deterministic neutral stock embedding is used.
    pub uses_neutral_fallback: bool,
    /// Estimated mean pitch `F0` in Hz (used for gender/age-matched neutral fallback).
    pub mean_f0_hz: Option<f32>,
    /// Deterministic speaker embedding vector.
    pub embedding: Vec<f32>,
}

/// One speech segment ready for dubbing translation and expressive synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubSegment {
    /// Segment index (`0..M`).
    pub id: u32,
    /// Assigned speaker ID.
    pub speaker_id: u32,
    /// Optional overlap group ID when simultaneous speakers occur.
    pub overlap_group_id: Option<u32>,
    /// Start timestamp in milliseconds.
    pub start_ms: u64,
    /// End timestamp in milliseconds.
    pub end_ms: u64,
    /// Detected or forced source language.
    pub source_lang: Iso639_1,
    /// Source transcript text.
    pub source_text: String,
    /// Non-verbal paralinguistic tags (`[laughter]`, `[crying]`, `[gasp]`, `[sigh]`).
    pub paralinguistic_tags: Vec<ParalinguisticTag>,
    /// `100 ms` dynamic LUFS, `F0`, crest factor, speech rate, and `RT60` contour.
    pub prosody: ProsodyContour,
    /// `true` if classified as singing/song inside the Music stem (kept original unless `--dub-songs`).
    pub is_singing: bool,
}

/// Simultaneous multi-speaker lane group (capped at `<= 3` active lanes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlapGroup {
    /// Overlap group ID.
    pub id: u32,
    /// Active segment IDs in this overlap window (at most [`MAX_OVERLAP_LANES`] = `3`).
    pub active_segment_ids: Vec<u32>,
    /// Excess background chatter segment IDs attenuated/ducked below the 3 active lanes.
    pub ducked_segment_ids: Vec<u32>,
}

/// Explicit config-driven dubbing mode (`plan/08`, §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DubMode {
    /// Single End-to-End expressive voice-cloning model adapter.
    Single,
    /// Translator (max 2 condense) -> Expressive Voice Actor (locked seed) -> Quality Critic (max 3 retry).
    SpecialistChain,
}
