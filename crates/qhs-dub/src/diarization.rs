//! Speaker diarization, `3.0s..15.0s` clean reference clip extraction,
//! deterministic neutral fallback, and `OverlapGroup` (`<= 3` lanes) builder (`plan/08`, §3).

use std::{collections::BTreeMap, path::Path};

use qhs_dsp_vad::analyze_prosody;

use crate::{
    contracts::{MAX_OVERLAP_LANES, OverlapGroup, VoiceProfile},
    error::Result,
    providers::{DiarizationProvider, DiarizedTurn},
    separation::write_stereo_f32_wav,
};

/// Minimum clean speech duration (`3.0s`) required to extract a speaker reference clip.
pub const MIN_REF_CLIP_MS: u64 = 3_000;
/// Maximum clean speech duration (`15.0s`) extracted into a speaker reference clip.
pub const MAX_REF_CLIP_MS: u64 = 15_000;

/// Built-in pure-Rust acoustic diarizer (energy-turn segmentation + pitch-centroid clustering).
#[derive(Debug, Default, Clone, Copy)]
pub struct PureRustDiarizer;

impl DiarizationProvider for PureRustDiarizer {
    fn name(&self) -> &'static str {
        "pure-rust-acoustic-diarizer"
    }

    fn diarize(&self, dialogue_48k: &[f32], sample_rate: u32) -> Result<Vec<DiarizedTurn>> {
        if dialogue_48k.len() < 2 || sample_rate == 0 {
            return Ok(Vec::new());
        }
        let hop_frames = (sample_rate as usize / 10).max(1); // 100 ms
        let frames = dialogue_48k.len() / 2;
        let mut active_windows = Vec::new();
        let mut in_speech = false;
        let mut start_frame = 0usize;

        for (w_idx, chunk) in dialogue_48k.chunks(hop_frames * 2).enumerate() {
            let mut sum_sq = 0.0f64;
            for frame in chunk.as_chunks::<2>().0 {
                let m = 0.5 * (frame[0] + frame[1]);
                sum_sq += f64::from(m) * f64::from(m);
            }
            let rms = (sum_sq / (chunk.len() / 2).max(1) as f64).sqrt();
            let voiced = rms > 0.008;
            let frame_pos = w_idx * hop_frames;
            if voiced && !in_speech {
                in_speech = true;
                start_frame = frame_pos;
            } else if !voiced && in_speech {
                in_speech = false;
                if frame_pos > start_frame {
                    active_windows.push((start_frame, frame_pos));
                }
            }
        }
        if in_speech && frames > start_frame {
            active_windows.push((start_frame, frames));
        }

        let mut turns = Vec::with_capacity(active_windows.len());
        for (sf, ef) in active_windows {
            let start_ms = (sf as u64 * 1_000) / u64::from(sample_rate);
            let end_ms = (ef as u64 * 1_000) / u64::from(sample_rate);
            if end_ms.saturating_sub(start_ms) < 200 {
                continue;
            }
            let mono_slice: Vec<f32> = dialogue_48k[(sf * 2)..(ef * 2).min(dialogue_48k.len())]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| 0.5 * (c[0] + c[1]))
                .collect();
            let prosody = analyze_prosody(&mono_slice, sample_rate, "");
            let voiced_f0: Vec<f32> = prosody.f0_hz_100ms.into_iter().flatten().collect();
            let mean_f0 = if voiced_f0.is_empty() {
                150.0
            } else {
                voiced_f0.iter().sum::<f32>() / voiced_f0.len() as f32
            };
            // Deterministic 2-band pitch clustering (low <= 165 Hz -> speaker 0, high > 165 Hz -> speaker 1)
            let speaker_id = u32::from(mean_f0 > 165.0);
            turns.push(DiarizedTurn {
                speaker_id,
                start_ms,
                end_ms,
                is_singing: false,
                embedding: vec![mean_f0 / 400.0, prosody.crest_factor_db / 30.0],
            });
        }
        Ok(turns)
    }
}

/// Extracts `3.0s..15.0s` clean, non-overlapping reference clips per speaker from `dialogue_48k`
/// or deterministically assigns a neutral stock speaker embedding when `< 3.0s` is available.
pub fn build_voice_profiles(
    dialogue_48k: &[f32],
    sample_rate: u32,
    turns: &[DiarizedTurn],
    refs_dir: &Path,
) -> Result<Vec<VoiceProfile>> {
    let mut by_speaker: BTreeMap<u32, Vec<&DiarizedTurn>> = BTreeMap::new();
    for t in turns {
        if !t.is_singing {
            by_speaker.entry(t.speaker_id).or_default().push(t);
        }
    }

    let mut profiles = Vec::with_capacity(by_speaker.len());
    for (speaker_id, sp_turns) in by_speaker {
        let mut clean_samples: Vec<f32> = Vec::new();
        let mut clean_ms = 0u64;

        for turn in &sp_turns {
            if clean_ms >= MAX_REF_CLIP_MS {
                break;
            }
            // Skip overlapping turns so reference clip contains only clean single-speaker speech.
            let overlaps_other = turns.iter().any(|other| {
                other.speaker_id != speaker_id
                    && other.start_ms < turn.end_ms
                    && turn.start_ms < other.end_ms
            });
            if overlaps_other {
                continue;
            }
            let remaining_ms = MAX_REF_CLIP_MS - clean_ms;
            let take_end_ms = turn.end_ms.min(turn.start_ms + remaining_ms);
            let s_frame = ((turn.start_ms * u64::from(sample_rate)) / 1_000) as usize;
            let e_frame = ((take_end_ms * u64::from(sample_rate)) / 1_000) as usize;
            let s_idx = (s_frame * 2).min(dialogue_48k.len());
            let e_idx = (e_frame * 2).min(dialogue_48k.len());
            if e_idx > s_idx {
                clean_samples.extend_from_slice(&dialogue_48k[s_idx..e_idx]);
                clean_ms += take_end_ms.saturating_sub(turn.start_ms);
            }
        }

        let mean_f0_hz = sp_turns
            .first()
            .and_then(|t| t.embedding.first().map(|&v| v * 400.0));

        if clean_ms >= MIN_REF_CLIP_MS {
            let clip_path = refs_dir.join(format!("speaker_{speaker_id}.wav"));
            write_stereo_f32_wav(&clip_path, &clean_samples, sample_rate)?;
            let embedding = sp_turns
                .first()
                .map(|t| t.embedding.clone())
                .filter(|e| !e.is_empty())
                .unwrap_or_else(|| neutral_stock_embedding(speaker_id, mean_f0_hz));
            profiles.push(VoiceProfile {
                speaker_id,
                ref_clip_wav: Some(clip_path),
                ref_duration_ms: clean_ms,
                uses_neutral_fallback: false,
                mean_f0_hz,
                embedding,
            });
        } else {
            // Deterministic neutral stock speaker embedding fallback (never fails).
            profiles.push(VoiceProfile {
                speaker_id,
                ref_clip_wav: None,
                ref_duration_ms: clean_ms,
                uses_neutral_fallback: true,
                mean_f0_hz,
                embedding: neutral_stock_embedding(speaker_id, mean_f0_hz),
            });
        }
    }
    Ok(profiles)
}

/// Deterministic gender/age-matched neutral stock embedding for `< 3.0s` speakers.
#[must_use]
pub fn neutral_stock_embedding(speaker_id: u32, mean_f0_hz: Option<f32>) -> Vec<f32> {
    let pitch_norm = mean_f0_hz.unwrap_or(160.0).clamp(80.0, 320.0) / 400.0;
    let id_bias = ((speaker_id % 7) as f32) * 0.03;
    vec![pitch_norm, 0.35 + id_bias, 0.50 - id_bias, 0.25]
}

/// Groups simultaneous overlapping segments into [`OverlapGroup`]s capped at `<= 3` active lanes.
/// Returns `(overlap_groups, segment_to_group_id)`.
#[must_use]
pub fn build_overlap_groups(turns: &[DiarizedTurn]) -> (Vec<OverlapGroup>, Vec<Option<u32>>) {
    let mut group_map = vec![None; turns.len()];
    let mut groups = Vec::new();

    for i in 0..turns.len() {
        if group_map[i].is_some() {
            continue;
        }
        let mut cluster = vec![i];
        let mut cluster_end = turns[i].end_ms;
        for (j, tj) in turns.iter().enumerate().skip(i + 1) {
            if tj.start_ms < cluster_end {
                cluster.push(j);
                cluster_end = cluster_end.max(tj.end_ms);
            }
        }
        if cluster.len() >= 2 {
            let group_id = groups.len() as u32;
            let mut active = Vec::new();
            let mut ducked = Vec::new();
            for (rank, &idx) in cluster.iter().enumerate() {
                group_map[idx] = Some(group_id);
                if rank < MAX_OVERLAP_LANES {
                    active.push(idx as u32);
                } else {
                    ducked.push(idx as u32);
                }
            }
            groups.push(OverlapGroup {
                id: group_id,
                active_segment_ids: active,
                ducked_segment_ids: ducked,
            });
        }
    }
    (groups, group_map)
}
