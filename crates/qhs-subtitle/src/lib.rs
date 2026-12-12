//! Subtitle ergonomics, Unicode safety and format renderers of `qhs`.
//!
//! Cue segmentation from word timestamps, NFC normalization, grapheme-cluster
//! and BiDi-safe wrapping, and the `.srt`, `.vtt`, `.ass`, `--dual` and `.json`
//! renderers are specified in `plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md`
//! (section 2). They are built in Phase 5 of `plan/05_ROADMAP_PHASES.md`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cue;
pub mod error;
pub mod render;
pub mod unicode;

pub use cue::{CueConfig, SubtitleCue, segment_master, segment_translated};
pub use error::{Result, SubtitleError};
pub use render::{
    AssStyleConfig, JobTelemetry, RenderOptions, SubtitleFormat, TrackTelemetry, format_ass_time,
    format_srt_time, format_vtt_time, render_ass, render_dual_ass, render_dual_srt,
    render_dual_vtt, render_json_telemetry, render_srt, render_vtt, write_subtitle_file,
};
pub use unicode::{
    LRI, PDI, RLI, UTF8_BOM, apply_bidi_safety, display_width, is_spaceless_script, normalize_nfc,
    wrap_lines,
};
