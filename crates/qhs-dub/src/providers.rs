//! Hardware-agnostic provider traits & VRAM OOM / circuit-breaker resilience (`plan/08`, §3).

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{
    contracts::{DubSegment, VoiceProfile},
    error::{DubError, Result},
};
use qhs_core::{Iso639_1, NllbLangCode};

/// Output of a 3-stem audio separator (`Dialogue`, `Music`, `SFX/Nature`) at `48 kHz` Stereo `f32`.
#[derive(Debug, Clone)]
pub struct SeparatedStems {
    /// Interleaved `48 kHz` Stereo `f32` dialogue stem.
    pub dialogue: Vec<f32>,
    /// Interleaved `48 kHz` Stereo `f32` music stem.
    pub music: Vec<f32>,
    /// Interleaved `48 kHz` Stereo `f32` SFX / nature pass-through stem.
    pub sfx_nature: Vec<f32>,
    /// Estimated music-to-dialogue residual bleed in dB (expected `-25..-35 dB` neural bound).
    pub music_bleed_db_est: f32,
}

/// Hardware-agnostic 3-stem audio separation provider (`BS-RoFormer` / `Bandit v2` / pure-Rust DSP).
pub trait SeparationProvider: Send + Sync {
    /// Human-readable provider identifier.
    fn name(&self) -> &'static str;

    /// Splits `48 kHz` interleaved stereo `f32` audio into `Dialogue`, `Music`, and `SFX/Nature`.
    fn separate_stems(&self, stereo_48k: &[f32], batch_size: usize) -> Result<SeparatedStems>;
}

/// One diarized turn detected in the dialogue stem.
#[derive(Debug, Clone, PartialEq)]
pub struct DiarizedTurn {
    /// Deterministic speaker identifier.
    pub speaker_id: u32,
    /// Start timestamp in milliseconds.
    pub start_ms: u64,
    /// End timestamp in milliseconds.
    pub end_ms: u64,
    /// Whether this turn is classified as singing (kept original unless `--dub-songs`).
    pub is_singing: bool,
    /// Optional speaker embedding vector.
    pub embedding: Vec<f32>,
}

/// Hardware-agnostic speaker diarization provider (`Pyannote` / acoustic clustering).
pub trait DiarizationProvider: Send + Sync {
    /// Human-readable provider identifier.
    fn name(&self) -> &'static str;

    /// Diarizes `48 kHz` interleaved stereo dialogue stem into speaker turns.
    fn diarize(&self, dialogue_48k: &[f32], sample_rate: u32) -> Result<Vec<DiarizedTurn>>;
}

/// Hardware-agnostic ASR provider adapter for dubbing.
pub trait AsrProvider: Send + Sync {
    /// Transcribes a segment into source text and language.
    fn transcribe_segment(
        &self,
        mono_16k: &[f32],
        start_ms: u64,
        end_ms: u64,
        force_lang: Option<Iso639_1>,
    ) -> Result<(Iso639_1, String)>;
}

/// Hardware-agnostic translation provider adapter for dubbing.
pub trait TranslatorProvider: Send + Sync {
    /// Whether the downstream TTS adapter handles numbers/dates natively.
    fn target_tts_normalizes_numbers(&self) -> bool {
        false
    }

    /// Translates `segment` into `target_lang`, optionally condensing up to `max_syllables`.
    fn translate_dub_line(
        &self,
        segment: &DubSegment,
        target_lang: NllbLangCode,
        max_syllables: Option<usize>,
    ) -> Result<String>;
}

/// Hardware-agnostic expressive TTS / voice-cloning provider adapter.
pub trait TtsProvider: Send + Sync {
    /// Whether this adapter natively supports paralinguistic tags (`[laughter]`, `[crying]`, `[gasp]`).
    fn supports_paralinguistic_tags(&self) -> bool {
        false
    }

    /// Synthesizes `48 kHz` stereo `f32` audio for `text` using `speaker` and deterministic `seed`.
    fn synthesize(
        &self,
        text: &str,
        target_lang: NllbLangCode,
        speaker: &VoiceProfile,
        seed: u64,
    ) -> Result<Vec<f32>>;
}

/// Circuit breaker for remote HTTP/API adapters (`plan/08`, §3): trips after `10` consecutive `401`/`403` errors.
#[derive(Debug, Default)]
pub struct AuthCircuitBreaker {
    consecutive_auth_failures: AtomicUsize,
}

impl AuthCircuitBreaker {
    /// Maximum consecutive `401`/`403` errors before tripping.
    pub const MAX_CONSECUTIVE_AUTH_FAILURES: usize = 10;

    /// Creates a fresh circuit breaker.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            consecutive_auth_failures: AtomicUsize::new(0),
        }
    }

    /// Returns `true` when tripped (`>= 10` consecutive auth errors).
    pub fn is_open(&self) -> bool {
        self.consecutive_auth_failures.load(Ordering::Relaxed)
            >= Self::MAX_CONSECUTIVE_AUTH_FAILURES
    }

    /// Resets the failure counter on a successful call.
    pub fn record_success(&self) {
        self.consecutive_auth_failures.store(0, Ordering::Relaxed);
    }

    /// Records an HTTP status code; returns `Err` if the circuit trips (`10` consecutive `401`/`403`).
    pub fn record_http_status(&self, provider: &str, status: u16) -> Result<()> {
        if status == 401 || status == 403 {
            let count = self
                .consecutive_auth_failures
                .fetch_add(1, Ordering::Relaxed)
                + 1;
            if count >= Self::MAX_CONSECUTIVE_AUTH_FAILURES {
                return Err(DubError::Provider {
                    provider: provider.to_owned(),
                    detail: format!(
                        "circuit breaker tripped after {count} consecutive auth errors (HTTP {status})"
                    ),
                });
            }
        } else if (200..400).contains(&status) {
            self.record_success();
        }
        Ok(())
    }
}

/// Executes `op(batch_size)` with automatic VRAM OOM backoff (`8 -> 4 -> 1 -> CPU fallback`).
pub fn run_with_oom_backoff<T, F>(provider: &str, mut op: F) -> Result<T>
where
    F: FnMut(usize) -> std::result::Result<T, String>,
{
    for batch_size in [8usize, 4, 1, 0] {
        match op(batch_size) {
            Ok(val) => return Ok(val),
            Err(err) if err.to_ascii_lowercase().contains("oom") && batch_size > 0 => continue,
            Err(err) => {
                return Err(DubError::Provider {
                    provider: provider.to_owned(),
                    detail: redact_secrets(&err),
                });
            }
        }
    }
    Err(DubError::Provider {
        provider: provider.to_owned(),
        detail: "exhausted OOM backoff ladder (8 -> 4 -> 1 -> CPU)".to_owned(),
    })
}

/// Redacts bearer/API key substrings before logging or returning provider errors.
#[must_use]
pub fn redact_secrets(input: &str) -> String {
    let mut out = input.to_owned();
    for prefix in ["sk-", "Bearer ", "api_key="] {
        let mut search_from = 0usize;
        while let Some(rel_pos) = out[search_from..].find(prefix) {
            let start = search_from + rel_pos + prefix.len();
            let end = out[start..]
                .find(|c: char| c.is_whitespace() || c == '"' || c == '\'')
                .map_or(out.len(), |off| start + off);
            out.replace_range(start..end, "[REDACTED]");
            search_from = start + "[REDACTED]".len();
        }
    }
    out
}
