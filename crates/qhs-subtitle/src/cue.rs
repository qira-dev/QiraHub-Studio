//! Word-timestamp cue segmentation and subtitle timing ergonomics.
//!
//! Implements `plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md` (section 2):
//! - Max `42` display columns per line, max `2` lines per cue
//! - Target `17–20` CPS (Characters Per Second)
//! - Min cue duration `800 ms`, max cue duration `6,500 ms`
//! - Min inter-cue gap `40 ms` to prevent player flicker

use std::collections::HashMap;

use qhs_core::{
    Script,
    contracts::{MasterSegment, MasterTranscript, WordSpan},
};
use qhs_translate::TranslatedTrackSegments;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

use crate::unicode::{
    apply_bidi_safety, display_width, is_spaceless_script, normalize_nfc, wrap_lines,
};

/// Subtitle cue segmentation and ergonomics parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CueConfig {
    /// Maximum display columns per line (default `42`).
    pub max_cols: usize,
    /// Maximum lines per cue (default `2`).
    pub max_lines: usize,
    /// Maximum characters per second before preferring a split (default `20.0`).
    pub max_cps: f32,
    /// Minimum cue duration in milliseconds (default `800`).
    pub min_duration_ms: u64,
    /// Maximum cue duration in milliseconds (default `6_500`).
    pub max_duration_ms: u64,
    /// Minimum silence gap between consecutive cues in milliseconds (default `40`).
    pub min_gap_ms: u64,
}

impl Default for CueConfig {
    fn default() -> Self {
        Self {
            max_cols: 42,
            max_lines: 2,
            max_cps: 20.0,
            min_duration_ms: 800,
            max_duration_ms: 6_500,
            min_gap_ms: 40,
        }
    }
}

/// One rendered-ready subtitle cue in memory (`0-FD` representation).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleCue {
    /// 1-based sequential cue index.
    pub index: u32,
    /// Cue start timestamp in milliseconds.
    pub start_ms: u64,
    /// Cue end timestamp in milliseconds.
    pub end_ms: u64,
    /// Wrapped, NFC-normalized, BiDi-safe lines (`1..=max_lines`).
    pub lines: Vec<String>,
    /// Unwrapped NFC-normalized plain text (without BiDi isolate markers).
    pub raw_text: String,
}

impl SubtitleCue {
    /// Joins `lines` with `\n` for plain-text subtitle formats (`.srt`, `.vtt`).
    #[must_use]
    pub fn text_multiline(&self) -> String {
        self.lines.join("\n")
    }
}

/// Segments a [`MasterTranscript`] into ergonomic [`SubtitleCue`]s using
/// word-level timestamps (`WordSpan`) when available.
#[must_use]
pub fn segment_master(transcript: &MasterTranscript, config: &CueConfig) -> Vec<SubtitleCue> {
    let mut cues = Vec::new();
    for seg in &transcript.segments {
        let script = seg.detected_lang.nllb_code().map(|c| c.script());
        if seg.words.is_empty() {
            cues.extend(split_text_to_cues(
                &seg.text,
                seg.start_ms,
                seg.end_ms,
                script,
                config,
            ));
        } else {
            cues.extend(segment_from_words(seg, script, config));
        }
    }
    enforce_timing_invariants(&mut cues, config);
    cues
}

/// Segments a [`TranslatedTrackSegments`] into ergonomic [`SubtitleCue`]s.
///
/// When `master` is supplied and a segment was a same-language passthrough
/// matching the master text, its exact word timestamps are reused.
#[must_use]
pub fn segment_translated(
    track: &TranslatedTrackSegments,
    master: Option<&MasterTranscript>,
    config: &CueConfig,
) -> Vec<SubtitleCue> {
    let script = Some(track.target_lang.script());
    let master_by_id: HashMap<u32, &MasterSegment> = master
        .map(|m| m.segments.iter().map(|s| (s.id, s)).collect())
        .unwrap_or_default();

    let mut cues = Vec::new();
    for seg in &track.segments {
        if let Some(m) = master_by_id.get(&seg.id)
            && seg.detected_lang.nllb_code() == Some(track.target_lang)
            && !m.words.is_empty()
            && normalize_nfc(&seg.translated_text) == normalize_nfc(&m.text)
        {
            cues.extend(segment_from_words(m, script, config));
            continue;
        }
        cues.extend(split_text_to_cues(
            &seg.translated_text,
            seg.start_ms,
            seg.end_ms,
            script,
            config,
        ));
    }
    enforce_timing_invariants(&mut cues, config);
    cues
}

fn segment_from_words(
    seg: &MasterSegment,
    script: Option<Script>,
    config: &CueConfig,
) -> Vec<SubtitleCue> {
    let words: Vec<&WordSpan> = seg
        .words
        .iter()
        .filter(|w| !normalize_nfc(&w.word).is_empty())
        .collect();
    if words.is_empty() {
        return split_text_to_cues(&seg.text, seg.start_ms, seg.end_ms, script, config);
    }

    let spaceless = is_spaceless_script(script, &seg.text);
    let joiner = if spaceless { "" } else { " " };
    let mut cues = Vec::new();
    let mut start_idx = 0usize;

    while start_idx < words.len() {
        let cue_start = words[start_idx].start_ms.max(seg.start_ms);
        let mut end_idx = start_idx;
        let mut buf = normalize_nfc(&words[start_idx].word);

        while end_idx + 1 < words.len() {
            let next_w = words[end_idx + 1];
            let next_clean = normalize_nfc(&next_w.word);
            let candidate = if buf.is_empty() {
                next_clean.clone()
            } else {
                format!("{buf}{joiner}{next_clean}")
            };
            let cand_end = next_w.end_ms.max(cue_start + 1);
            let dur_ms = cand_end.saturating_sub(cue_start);
            let wrapped = wrap_lines(&candidate, config.max_cols, config.max_lines, script);
            let fits_cols = wrapped.len() <= config.max_lines
                && wrapped.iter().all(|l| display_width(l) <= config.max_cols);
            let fits_dur = dur_ms <= config.max_duration_ms;
            let cps = display_width(&candidate) as f32 / (dur_ms.max(1) as f32 / 1000.0);
            let fits_cps = dur_ms < config.min_duration_ms || cps <= config.max_cps;

            if fits_cols && fits_dur && fits_cps {
                buf = candidate;
                end_idx += 1;
            } else {
                break;
            }
        }

        let cue_end = words[end_idx].end_ms.min(seg.end_ms).max(cue_start + 1);
        cues.extend(build_cues_from_clean(
            &buf, cue_start, cue_end, script, config,
        ));
        start_idx = end_idx + 1;
    }

    cues
}

fn split_text_to_cues(
    text: &str,
    start_ms: u64,
    end_ms: u64,
    script: Option<Script>,
    config: &CueConfig,
) -> Vec<SubtitleCue> {
    let clean = normalize_nfc(text);
    if clean.is_empty() {
        return Vec::new();
    }
    let end_ms = end_ms.max(start_ms + 1);
    build_cues_from_clean(&clean, start_ms, end_ms, script, config)
}

fn build_cues_from_clean(
    clean: &str,
    start_ms: u64,
    end_ms: u64,
    script: Option<Script>,
    config: &CueConfig,
) -> Vec<SubtitleCue> {
    let max_cue_cols = config.max_cols.saturating_mul(config.max_lines).max(1);
    let total_cols = display_width(clean);
    let dur_ms = end_ms.saturating_sub(start_ms).max(1);

    let wrapped = wrap_lines(clean, config.max_cols, config.max_lines, script);
    let fits_box = wrapped.len() <= config.max_lines
        && wrapped.iter().all(|l| display_width(l) <= config.max_cols);

    if fits_box && dur_ms <= config.max_duration_ms {
        let lines = wrapped
            .into_iter()
            .map(|l| apply_bidi_safety(&l, script))
            .collect();
        return vec![SubtitleCue {
            index: 0,
            start_ms,
            end_ms,
            lines,
            raw_text: clean.to_owned(),
        }];
    }

    // Split into N chunks across word (or grapheme for spaceless) boundaries.
    let chunks_by_cols = total_cols.div_ceil(max_cue_cols);
    let chunks_by_dur = (dur_ms as usize).div_ceil(config.max_duration_ms as usize);
    let target_chunks = chunks_by_cols.max(chunks_by_dur).max(2);

    let pieces = partition_text(clean, target_chunks, script, max_cue_cols);
    if pieces.is_empty() {
        return Vec::new();
    }

    let weights: Vec<usize> = pieces.iter().map(|p| display_width(p).max(1)).collect();
    let total_weight: usize = weights.iter().sum::<usize>().max(1);

    let mut out = Vec::with_capacity(pieces.len());
    let mut cursor_ms = start_ms;
    let mut acc_weight = 0usize;

    for (idx, (piece, w)) in pieces.into_iter().zip(weights).enumerate() {
        acc_weight += w;
        let next_ms = if idx + 1 == out.capacity() {
            end_ms
        } else {
            let frac = acc_weight as f64 / total_weight as f64;
            let raw = start_ms + ((dur_ms as f64) * frac).round() as u64;
            raw.max(cursor_ms + 1).min(end_ms)
        };
        let wrapped = wrap_lines(&piece, config.max_cols, config.max_lines, script);
        let lines = wrapped
            .into_iter()
            .map(|l| apply_bidi_safety(&l, script))
            .collect();
        out.push(SubtitleCue {
            index: 0,
            start_ms: cursor_ms,
            end_ms: next_ms.max(cursor_ms + 1),
            lines,
            raw_text: piece,
        });
        cursor_ms = next_ms;
    }

    out
}

fn partition_text(
    clean: &str,
    target_chunks: usize,
    script: Option<Script>,
    max_chunk_cols: usize,
) -> Vec<String> {
    if is_spaceless_script(script, clean) {
        let clusters: Vec<&str> = clean.graphemes(true).collect();
        let total_cols: usize = clusters.iter().map(|g| display_width(g)).sum();
        let chunk_target = total_cols
            .div_ceil(target_chunks)
            .min(max_chunk_cols)
            .max(1);
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut cur_cols = 0usize;
        for g in clusters {
            let gw = display_width(g);
            if cur_cols + gw > chunk_target && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
                cur_cols = 0;
            }
            cur.push_str(g);
            cur_cols += gw;
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        return out;
    }

    let words: Vec<&str> = clean.split(' ').filter(|w| !w.is_empty()).collect();
    if words.len() <= 1 {
        return vec![clean.to_owned()];
    }
    let total_cols = display_width(clean);
    let chunk_target = total_cols
        .div_ceil(target_chunks)
        .min(max_chunk_cols)
        .max(1);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_cols = 0usize;
    for word in words {
        let w_cols = display_width(word);
        let needed = if cur.is_empty() {
            w_cols
        } else {
            cur_cols + 1 + w_cols
        };
        if needed > chunk_target && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
            cur_cols = 0;
        }
        if !cur.is_empty() {
            cur.push(' ');
            cur_cols += 1;
        }
        cur.push_str(word);
        cur_cols += w_cols;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn enforce_timing_invariants(cues: &mut [SubtitleCue], config: &CueConfig) {
    let n = cues.len();
    for i in 0..n {
        if cues[i].end_ms <= cues[i].start_ms {
            cues[i].end_ms = cues[i].start_ms + 1;
        }

        // Extend short cues to min_duration_ms when there is headroom before the next cue.
        let dur = cues[i].end_ms - cues[i].start_ms;
        if dur < config.min_duration_ms {
            let desired_end = cues[i].start_ms + config.min_duration_ms;
            let limit = if i + 1 < n {
                cues[i + 1].start_ms.saturating_sub(config.min_gap_ms)
            } else {
                desired_end
            };
            if limit > cues[i].end_ms {
                cues[i].end_ms = desired_end.min(limit);
            }
        }

        // Cap at max_duration_ms.
        if cues[i].end_ms - cues[i].start_ms > config.max_duration_ms {
            cues[i].end_ms = cues[i].start_ms + config.max_duration_ms;
        }

        // Enforce minimum gap before next cue (never overlap).
        if i + 1 < n {
            let max_end = cues[i + 1].start_ms.saturating_sub(config.min_gap_ms);
            if cues[i].end_ms > max_end {
                if max_end > cues[i].start_ms {
                    cues[i].end_ms = max_end;
                } else {
                    cues[i + 1].start_ms = cues[i].end_ms + config.min_gap_ms;
                    if cues[i + 1].end_ms <= cues[i + 1].start_ms {
                        cues[i + 1].end_ms = cues[i + 1].start_ms + 1;
                    }
                }
            }
        }

        cues[i].index = (i + 1) as u32;
    }
}
