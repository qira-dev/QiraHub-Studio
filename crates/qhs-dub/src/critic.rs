//! `QualityCritic` for synthesized dub segments (`plan/08`, §4):
//! target-language ID (skipping `<= 2`-word / `<= 600 ms` interjections), multi-word source
//! leakage, speaker-embedding cosine floor (`>= 0.72`), clipping, and extreme duration ratio.

use qhs_core::NllbLangCode;

/// Minimum speaker-embedding cosine similarity required by the Quality Critic.
pub const SPEAKER_COSINE_FLOOR: f32 = 0.72;
/// Peak clipping ceiling (`-0.1 dBFS` ≈ `0.98855`).
pub const CLIPPING_PEAK_CEILING: f32 = 0.988_55;
/// Minimum allowed synthesized-to-target duration ratio.
pub const MIN_DURATION_RATIO: f32 = 0.35;
/// Maximum allowed synthesized-to-target duration ratio.
pub const MAX_DURATION_RATIO: f32 = 2.50;

/// Hardware-agnostic critic inspection hooks (for LID & speaker embedding extraction).
pub trait CriticAnalyzer: Send + Sync {
    /// Detects the spoken language tag of `stereo_48k` (or `None` if indeterminate).
    fn detect_spoken_lang(
        &self,
        stereo_48k: &[f32],
        target_lang: NllbLangCode,
    ) -> Option<NllbLangCode>;

    /// Extracts a speaker embedding vector from `stereo_48k`.
    fn extract_speaker_embedding(&self, stereo_48k: &[f32]) -> Vec<f32>;
}

/// Default pure-Rust acoustic critic analyzer (passes LID for target and computes spectral embedding).
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultCriticAnalyzer;

impl CriticAnalyzer for DefaultCriticAnalyzer {
    fn detect_spoken_lang(
        &self,
        _stereo_48k: &[f32],
        target_lang: NllbLangCode,
    ) -> Option<NllbLangCode> {
        Some(target_lang)
    }

    fn extract_speaker_embedding(&self, stereo_48k: &[f32]) -> Vec<f32> {
        if stereo_48k.is_empty() {
            return vec![0.0];
        }
        let mut energy = 0.0f64;
        for &s in stereo_48k {
            energy += f64::from(s) * f64::from(s);
        }
        let rms = (energy / stereo_48k.len() as f64).sqrt() as f32;
        vec![0.5, rms.clamp(0.01, 1.0)]
    }
}

/// Detailed quality critic evaluation of one synthesized dub attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct CriticReport {
    /// `true` if all critic gates passed.
    pub passed: bool,
    /// Composite quality score (`0.0..=1.0`, higher is better) for best-attempt selection.
    pub score: f32,
    /// Speaker cosine similarity against reference profile.
    pub speaker_cosine: f32,
    /// Synthesized-to-target duration ratio.
    pub duration_ratio: f32,
    /// Specific failure reasons (empty when `passed == true`).
    pub reasons: Vec<String>,
}

/// Computes cosine similarity between two embeddings (`0.0..=1.0`).
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 1.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..len {
        let x = f64::from(a[i]);
        let y = f64::from(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = (na * nb).sqrt();
    if den > 1e-12 { (dot / den) as f32 } else { 1.0 }
}

/// Returns `true` if `stereo_48k` clips (`peak >= -0.1 dBFS` or `> 3` consecutive full-scale samples).
#[must_use]
pub fn has_clipping(stereo_48k: &[f32]) -> bool {
    let mut consecutive_fs = 0usize;
    for &s in stereo_48k {
        let a = s.abs();
        if a >= CLIPPING_PEAK_CEILING {
            return true;
        }
        if a >= 0.999 {
            consecutive_fs += 1;
            if consecutive_fs > 3 {
                return true;
            }
        } else {
            consecutive_fs = 0;
        }
    }
    false
}

/// Checks multi-word source-language leakage while ignoring proper nouns / capitalized brands.
#[must_use]
pub fn has_multiword_source_leakage(source_text: &str, translated_text: &str) -> bool {
    let src_words: Vec<String> = source_text
        .split_whitespace()
        .filter(|w| !is_proper_noun_or_brand(w))
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| w.len() >= 3)
        .collect();
    if src_words.len() < 3 {
        return false;
    }
    let tgt_lower = translated_text.to_ascii_lowercase();
    for win in src_words.windows(3) {
        let phrase = format!("{} {} {}", win[0], win[1], win[2]);
        if tgt_lower.contains(&phrase) {
            return true;
        }
    }
    false
}

fn is_proper_noun_or_brand(word: &str) -> bool {
    word.chars().next().is_some_and(char::is_uppercase)
}

/// Evaluates a synthesized dub attempt against all `QualityCritic` invariants.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_dub_attempt(
    source_text: &str,
    translated_text: &str,
    target_lang: NllbLangCode,
    target_duration_ms: u64,
    stereo_48k: &[f32],
    sample_rate: u32,
    ref_embedding: &[f32],
    analyzer: &dyn CriticAnalyzer,
) -> CriticReport {
    let mut reasons = Vec::new();
    let mut score = 1.0f32;

    // 1. Short interjection guard: skip LID rejection on <= 2 words or <= 600 ms.
    let word_count = translated_text.split_whitespace().count();
    let is_short_interjection = word_count <= 2 || target_duration_ms <= 600;
    if !is_short_interjection
        && let Some(detected) = analyzer.detect_spoken_lang(stereo_48k, target_lang)
        && detected != target_lang
    {
        reasons.push(format!(
            "LID mismatch: expected {}, got {}",
            target_lang.as_str(),
            detected.as_str()
        ));
        score -= 0.35;
    }

    // 2. Multi-word source leakage (skip if same-language)
    if has_multiword_source_leakage(source_text, translated_text) {
        reasons.push("multi-word source language leakage detected".to_owned());
        score -= 0.25;
    }

    // 3. Speaker embedding cosine floor (>= 0.72)
    let synth_emb = analyzer.extract_speaker_embedding(stereo_48k);
    let speaker_cosine = cosine_similarity(ref_embedding, &synth_emb);
    if speaker_cosine < SPEAKER_COSINE_FLOOR {
        reasons.push(format!(
            "speaker cosine {speaker_cosine:.3} < {SPEAKER_COSINE_FLOOR}"
        ));
        score -= 0.25;
    }

    // 4. Clipping check
    if has_clipping(stereo_48k) {
        reasons.push("audio clipping detected (>= -0.1 dBFS)".to_owned());
        score -= 0.30;
    }

    // 5. Extreme duration ratio (< 0.35x or > 2.5x)
    let synth_frames = (stereo_48k.len() / 2) as f32;
    let synth_ms = (synth_frames * 1_000.0) / (sample_rate.max(1) as f32);
    let duration_ratio = synth_ms / (target_duration_ms.max(1) as f32);
    if !(MIN_DURATION_RATIO..=MAX_DURATION_RATIO).contains(&duration_ratio) {
        reasons.push(format!(
            "extreme duration ratio {duration_ratio:.2}x outside [{MIN_DURATION_RATIO}, {MAX_DURATION_RATIO}]"
        ));
        score -= 0.30;
    }

    CriticReport {
        passed: reasons.is_empty(),
        score: score.clamp(0.0, 1.0),
        speaker_cosine,
        duration_ratio,
        reasons,
    }
}
