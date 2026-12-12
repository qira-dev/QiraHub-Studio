//! Config-driven AI dubbing orchestrator (`DubMode::Single` vs `DubMode::SpecialistChain`),
//! deterministic `BLAKE3` seeding, adapter-driven text normalization, `QualityCritic` retry loop,
//! and Joint-Stereo `WSOLA` timing fit (`plan/08`, §4).

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use qhs_core::{NllbLangCode, blake3};
use qhs_dsp_vad::{
    DUB_SAMPLE_RATE, WsolaConfig, WsolaScratch, trim_edge_silence_stereo, wsola_stretch_stereo,
};

use crate::{
    contracts::{CanonicalPlate, DubMode, DubSegment, VoiceProfile},
    critic::{CriticAnalyzer, CriticReport, evaluate_dub_attempt},
    error::Result,
    plate::{DubWalRecord, append_dub_wal, replay_and_repair_dub_wal},
    providers::{TranslatorProvider, TtsProvider},
    separation::write_stereo_f32_wav,
};

/// Maximum condensation passes in `SpecialistChain` Translator (`plan/08`, §4).
pub const MAX_TRANSLATOR_CONDENSE_PASSES: usize = 2;
/// Maximum per-line synthesis retries in `QualityCritic` (`plan/08`, §4).
pub const MAX_CRITIC_RETRIES: usize = 3;

/// Configuration for dubbing one target language from a [`CanonicalPlate`].
#[derive(Debug, Clone)]
pub struct DubLanguageConfig {
    /// Target language (`ben_Beng`, `spa_Latn`, etc.).
    pub target_lang: NllbLangCode,
    /// Explicit dubbing mode (`Single` vs `SpecialistChain`).
    pub mode: DubMode,
    /// Keep singing segments in original voice/music (`false` by default).
    pub dub_songs: bool,
    /// Directory for synthesized segment WAVs & `wal.jsonl`.
    pub dub_dir: PathBuf,
}

/// Output metadata for one dubbed segment.
#[derive(Debug, Clone, PartialEq)]
pub struct DubbedSegmentOutput {
    /// Segment ID.
    pub segment_id: u32,
    /// Start timestamp in milliseconds.
    pub start_ms: u64,
    /// End timestamp in milliseconds.
    pub end_ms: u64,
    /// Path to the WSOLA-fitted `48 kHz` Stereo `f32` segment WAV.
    pub wav_path: PathBuf,
    /// Translated text used for synthesis.
    pub translated_text: String,
    /// Applied WSOLA speed ratio.
    pub applied_speed: f32,
    /// `true` when isochrony required clamping at `[0.85x, 1.18x]`.
    pub isochrony_pressure: bool,
    /// Final Quality Critic report (`None` if resumed from WAL or `Single` mode without critic).
    pub critic_report: Option<CriticReport>,
}

/// Computes deterministic synthesis seed `BLAKE3(JobKey || SpeakerId || SegmentId || Attempt)`.
#[must_use]
pub fn deterministic_dub_seed(
    job_key: &[u8; 32],
    speaker_id: u32,
    segment_id: u32,
    attempt: u32,
) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(job_key);
    hasher.update(&speaker_id.to_le_bytes());
    hasher.update(&segment_id.to_le_bytes());
    hasher.update(&attempt.to_le_bytes());
    let digest = hasher.finalize();
    let mut b = [0u8; 8];
    b.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(b)
}

/// Normalizes numbers/digits into spoken target-language words only when the TTS adapter
/// declares no native text-normalizer (`plan/08`, §4).
#[must_use]
pub fn normalize_numbers_if_needed(text: &str, tts_normalizes_numbers: bool) -> String {
    if tts_normalizes_numbers {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '0' => out.push_str(" zero "),
            '1' => out.push_str(" one "),
            '2' => out.push_str(" two "),
            '3' => out.push_str(" three "),
            '4' => out.push_str(" four "),
            '5' => out.push_str(" five "),
            '6' => out.push_str(" six "),
            '7' => out.push_str(" seven "),
            '8' => out.push_str(" eight "),
            '9' => out.push_str(" nine "),
            _ => out.push(ch),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strips bracketed paralinguistic tags (`[laughter]`, `[crying]`, `[gasp]`, `[sigh]`)
/// when the active TTS adapter does not support them natively.
#[must_use]
pub fn prepare_tts_text(text: &str, supports_paralinguistic_tags: bool) -> String {
    if supports_paralinguistic_tags {
        return text.to_owned();
    }
    let mut cleaned = text.to_owned();
    for tag in [
        "[laughter]",
        "[laugh]",
        "[crying]",
        "[sob]",
        "[gasp]",
        "[sigh]",
    ] {
        cleaned = cleaned.replace(tag, "");
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Runs Phase 9 dubbing synthesis + `QualityCritic` + Joint-Stereo `WSOLA` over all
/// eligible segments in `plate`, checkpointing each segment to `dub/wal.jsonl`.
#[allow(clippy::too_many_arguments)]
pub fn dub_plate_language(
    plate: &CanonicalPlate,
    cfg: &DubLanguageConfig,
    translator: &dyn TranslatorProvider,
    tts: &dyn TtsProvider,
    single_fallback_tts: Option<&dyn TtsProvider>,
    critic: &dyn CriticAnalyzer,
) -> Result<Vec<DubbedSegmentOutput>> {
    let wal_path = cfg.dub_dir.join("wal.jsonl");
    let replayed = replay_and_repair_dub_wal(&wal_path)?;
    let tgt_tag = cfg.target_lang.as_str();

    let mut completed_ids: HashSet<u32> = HashSet::new();
    let mut completed_paths: std::collections::HashMap<u32, PathBuf> =
        std::collections::HashMap::new();
    for rec in replayed {
        if let DubWalRecord::DubSegmentDone {
            target_lang,
            segment_id,
            wav_path,
        } = rec
            && target_lang == tgt_tag
            && wav_path.is_file()
        {
            completed_ids.insert(segment_id);
            completed_paths.insert(segment_id, wav_path);
        }
    }

    let seg_dir = cfg.dub_dir.join("segments").join(tgt_tag);
    let mut scratch = WsolaScratch::default();
    let mut outputs = Vec::new();

    for (idx, seg) in plate.segments.iter().enumerate() {
        if seg.is_singing && !cfg.dub_songs {
            continue;
        }
        if completed_ids.contains(&seg.id) {
            let wav_path = completed_paths[&seg.id].clone();
            outputs.push(DubbedSegmentOutput {
                segment_id: seg.id,
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
                wav_path,
                translated_text: seg.source_text.clone(),
                applied_speed: 1.0,
                isochrony_pressure: false,
                critic_report: None,
            });
            continue;
        }

        let speaker = find_speaker(plate, seg.speaker_id);
        let trailing_gap_ms = plate
            .segments
            .get(idx + 1)
            .map_or(1_000, |next| next.start_ms.saturating_sub(seg.end_ms));

        let (translated_text, raw_stereo, critic_report) = match cfg.mode {
            DubMode::Single => {
                let translated = translator.translate_dub_line(seg, cfg.target_lang, None)?;
                let norm = normalize_numbers_if_needed(
                    &translated,
                    translator.target_tts_normalizes_numbers(),
                );
                let tts_text = prepare_tts_text(&norm, tts.supports_paralinguistic_tags());
                let seed = deterministic_dub_seed(&plate.job_key, seg.speaker_id, seg.id, 0);
                let audio = tts.synthesize(&tts_text, cfg.target_lang, &speaker, seed)?;
                (tts_text, audio, None)
            }
            DubMode::SpecialistChain => run_specialist_chain(
                plate,
                seg,
                &speaker,
                cfg.target_lang,
                translator,
                tts,
                single_fallback_tts,
                critic,
            )?,
        };

        // Pre-stretch conditioning + Joint-Stereo WSOLA
        let trimmed = trim_edge_silence_stereo(&raw_stereo, DUB_SAMPLE_RATE);
        let target_ms = seg.end_ms.saturating_sub(seg.start_ms).max(120);
        let nominal_target_frames =
            ((target_ms as f64) * f64::from(DUB_SAMPLE_RATE) / 1000.0).round() as usize;

        let wsola = wsola_stretch_stereo(
            &trimmed,
            nominal_target_frames,
            trailing_gap_ms,
            WsolaConfig::default(),
            &mut scratch,
        );

        let wav_path = seg_dir.join(format!("seg_{:06}.wav", seg.id));
        write_stereo_f32_wav(&wav_path, &wsola.stereo_48k, DUB_SAMPLE_RATE)?;
        append_dub_wal(
            &wal_path,
            &DubWalRecord::DubSegmentDone {
                target_lang: tgt_tag.to_owned(),
                segment_id: seg.id,
                wav_path: wav_path.clone(),
            },
        )?;

        outputs.push(DubbedSegmentOutput {
            segment_id: seg.id,
            start_ms: seg.start_ms,
            end_ms: seg.end_ms,
            wav_path,
            translated_text,
            applied_speed: wsola.applied_speed,
            isochrony_pressure: wsola.isochrony_pressure,
            critic_report,
        });
    }

    Ok(outputs)
}

#[allow(clippy::too_many_arguments)]
fn run_specialist_chain(
    plate: &CanonicalPlate,
    seg: &DubSegment,
    speaker: &VoiceProfile,
    target_lang: NllbLangCode,
    translator: &dyn TranslatorProvider,
    tts: &dyn TtsProvider,
    single_fallback_tts: Option<&dyn TtsProvider>,
    critic: &dyn CriticAnalyzer,
) -> Result<(String, Vec<f32>, Option<CriticReport>)> {
    let target_ms = seg.end_ms.saturating_sub(seg.start_ms).max(200);
    // Max 2 condense passes to fit target speaking-rate syllable budget (~4.5 syl/sec).
    let max_syllables = (((target_ms as f32) / 1000.0) * 4.5).ceil() as usize;
    let mut translated = translator.translate_dub_line(seg, target_lang, Some(max_syllables))?;
    for pass in 1..MAX_TRANSLATOR_CONDENSE_PASSES {
        let est_syl = translated.split_whitespace().count() * 2;
        if est_syl <= max_syllables {
            break;
        }
        let tighter = (max_syllables * (MAX_TRANSLATOR_CONDENSE_PASSES - pass))
            / MAX_TRANSLATOR_CONDENSE_PASSES;
        translated = translator.translate_dub_line(seg, target_lang, Some(tighter.max(2)))?;
    }

    let norm = normalize_numbers_if_needed(&translated, translator.target_tts_normalizes_numbers());
    let tts_text = prepare_tts_text(&norm, tts.supports_paralinguistic_tags());

    let mut best_attempt: Option<(Vec<f32>, CriticReport)> = None;
    for attempt in 0..MAX_CRITIC_RETRIES as u32 {
        let seed = deterministic_dub_seed(&plate.job_key, seg.speaker_id, seg.id, attempt);
        let audio = tts.synthesize(&tts_text, target_lang, speaker, seed)?;
        let report = evaluate_dub_attempt(
            &seg.source_text,
            &tts_text,
            target_lang,
            target_ms,
            &audio,
            DUB_SAMPLE_RATE,
            &speaker.embedding,
            critic,
        );
        if report.passed {
            return Ok((tts_text, audio, Some(report)));
        }
        let replace = best_attempt
            .as_ref()
            .is_none_or(|(_, best)| report.score > best.score);
        if replace {
            best_attempt = Some((audio, report));
        }
    }

    // All 3 retries failed: try Single adapter fallback if provided, otherwise keep best-scoring attempt
    // (never drop a spoken line to silence).
    if let Some(fallback) = single_fallback_tts {
        let seed = deterministic_dub_seed(&plate.job_key, seg.speaker_id, seg.id, 99);
        if let Ok(audio) = fallback.synthesize(&tts_text, target_lang, speaker, seed) {
            let report = evaluate_dub_attempt(
                &seg.source_text,
                &tts_text,
                target_lang,
                target_ms,
                &audio,
                DUB_SAMPLE_RATE,
                &speaker.embedding,
                critic,
            );
            if best_attempt
                .as_ref()
                .is_none_or(|(_, best)| report.score > best.score)
            {
                return Ok((tts_text, audio, Some(report)));
            }
        }
    }

    let (best_audio, best_report) = best_attempt.expect("at least one attempt ran");
    Ok((tts_text, best_audio, Some(best_report)))
}

fn find_speaker(plate: &CanonicalPlate, speaker_id: u32) -> VoiceProfile {
    plate
        .speakers
        .iter()
        .find(|s| s.speaker_id == speaker_id)
        .cloned()
        .unwrap_or_else(|| VoiceProfile {
            speaker_id,
            ref_clip_wav: None,
            ref_duration_ms: 0,
            uses_neutral_fallback: true,
            mean_f0_hz: None,
            embedding: vec![0.4, 0.35],
        })
}

/// Returns the expected segment WAV directory for a dubbed language.
#[must_use]
pub fn dubbed_segments_dir(dub_dir: &Path, target_lang: NllbLangCode) -> PathBuf {
    dub_dir.join("segments").join(target_lang.as_str())
}
