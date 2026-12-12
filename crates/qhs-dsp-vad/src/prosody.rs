//! Pure-Rust DSP prosody & room acoustics analyzer for AI dubbing (`plan/08`, §2–§3).
//!
//! Computes `20 Hz` DC-blocked `100 ms` LUFS loudness contours, YIN/pYIN `F0` pitch
//! contours, physiological crest factor, speech rate (syllables/sec), `RT60` room
//! reverb decay, and paralinguistic cue tags (`[laughter]`, `[crying]`, `[gasp]`, `[sigh]`).

use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

/// Canonical sample rate for dubbing DSP analysis (`48 kHz`).
pub const DUB_SAMPLE_RATE: u32 = 48_000;

/// Subnormal threshold below which samples are flushed to `0.0` to prevent x86/ARM denormal stalls.
const SUBNORMAL_FLOOR: f32 = 1e-30;

/// Non-verbal paralinguistic tags detected from acoustic bursts or transcript markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParalinguisticTag {
    /// `[laughter]`
    Laughter,
    /// `[crying]`
    Crying,
    /// `[gasp]`
    Gasp,
    /// `[sigh]`
    Sigh,
}

/// 100 ms-resolution prosody & room acoustics contour for a speech segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProsodyContour {
    /// `100 ms` dynamic loudness envelope in LUFS (post `20 Hz` HPF).
    pub lufs_100ms: Vec<f32>,
    /// `pYIN`-style fundamental frequency `F0` in Hz per `100 ms` frame (`None` on unvoiced/silence).
    pub f0_hz_100ms: Vec<Option<f32>>,
    /// Physiological crest factor in dB (`[0.0, 30.0]`).
    pub crest_factor_db: f32,
    /// Estimated speaking rate in syllables per second.
    pub speech_rate_sps: f32,
    /// Estimated room reverberation decay `RT60` in seconds (`[0.05, 2.5]`).
    pub rt60_seconds: f32,
}

/// Flushes subnormal floats (`|x| < 1e-30`) to `0.0` in-place.
#[inline]
pub fn flush_subnormals(samples: &mut [f32]) {
    for x in samples {
        if !x.is_finite() || x.abs() < SUBNORMAL_FLOOR {
            *x = 0.0;
        }
    }
}

/// Applies a 2nd-order `20 Hz` Butterworth high-pass DC-blocker in-place.
pub fn apply_20hz_hpf(samples: &mut [f32], sample_rate: u32) {
    if samples.is_empty() || sample_rate == 0 {
        return;
    }
    let sr = sample_rate as f64;
    let w0 = 2.0 * std::f64::consts::PI * 20.0 / sr;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5) / a0;
    let b1 = (-(1.0 + cos_w0)) / a0;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let mut x1 = 0.0f64;
    let mut x2 = 0.0f64;
    let mut y1 = 0.0f64;
    let mut y2 = 0.0f64;

    for s in samples.iter_mut() {
        let x0 = if s.is_finite() { f64::from(*s) } else { 0.0 };
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        let out = y0 as f32;
        *s = if out.abs() < SUBNORMAL_FLOOR {
            0.0
        } else {
            out
        };
    }
}

/// Analyzes a mono `f32` speech segment at `sample_rate` (typically `48_000 Hz`)
/// after applying a `20 Hz` HPF DC-blocker.
#[must_use]
pub fn analyze_prosody(pcm_mono: &[f32], sample_rate: u32, text: &str) -> ProsodyContour {
    let sr = sample_rate.max(8_000);
    let mut clean = pcm_mono.to_vec();
    flush_subnormals(&mut clean);
    apply_20hz_hpf(&mut clean, sr);

    let frame_len = (sr as usize / 10).max(1); // 100 ms
    let mut lufs_100ms = Vec::new();
    let mut f0_hz_100ms = Vec::new();

    let mut peak_abs = 0.0f32;
    let mut sum_sq_all = 0.0f64;

    for chunk in clean.chunks(frame_len) {
        let mut sum_sq = 0.0f64;
        for &s in chunk {
            let a = s.abs();
            if a > peak_abs {
                peak_abs = a;
            }
            sum_sq += f64::from(s) * f64::from(s);
        }
        sum_sq_all += sum_sq;
        let mean_sq = sum_sq / (chunk.len().max(1) as f64);
        let lufs = if mean_sq > 1e-12 {
            (-0.691 + 10.0 * mean_sq.log10()) as f32
        } else {
            -70.0
        };
        lufs_100ms.push(lufs.clamp(-70.0, 0.0));
        f0_hz_100ms.push(estimate_yin_f0(chunk, sr));
    }

    let rms_all = (sum_sq_all / (clean.len().max(1) as f64)).sqrt() as f32;
    let crest_factor_db = if rms_all > 1e-9 && peak_abs > 1e-9 {
        (20.0 * (peak_abs / rms_all).log10()).clamp(0.0, 30.0)
    } else {
        0.0
    };

    let duration_s = (clean.len() as f32) / (sr as f32);
    let speech_rate_sps = estimate_speech_rate(&lufs_100ms, duration_s, text);
    let rt60_seconds = estimate_rt60(&clean, sr);

    ProsodyContour {
        lufs_100ms,
        f0_hz_100ms,
        crest_factor_db,
        speech_rate_sps,
        rt60_seconds,
    }
}

/// Extracts explicit paralinguistic tags from transcript markers (`[laughter]`, `[crying]`, `[gasp]`, `[sigh]`).
#[must_use]
pub fn extract_paralinguistic_tags(text: &str) -> Vec<ParalinguisticTag> {
    let lower = text.to_ascii_lowercase();
    let mut tags = Vec::new();
    if lower.contains("[laughter]") || lower.contains("[laugh]") {
        tags.push(ParalinguisticTag::Laughter);
    }
    if lower.contains("[crying]") || lower.contains("[sob]") {
        tags.push(ParalinguisticTag::Crying);
    }
    if lower.contains("[gasp]") {
        tags.push(ParalinguisticTag::Gasp);
    }
    if lower.contains("[sigh]") {
        tags.push(ParalinguisticTag::Sigh);
    }
    tags
}

/// YIN cumulative mean normalized difference `F0` estimator in `[70 Hz, 420 Hz]`.
fn estimate_yin_f0(frame: &[f32], sr: u32) -> Option<f32> {
    if frame.len() < 256 {
        return None;
    }
    let rms = (frame
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / frame.len() as f64)
        .sqrt();
    if rms < 0.005 {
        return None;
    }
    let tau_min = ((sr as f32 / 420.0).floor() as usize).max(2);
    let tau_max = ((sr as f32 / 70.0).ceil() as usize).min(frame.len() / 2);
    if tau_max <= tau_min + 2 {
        return None;
    }

    let n = frame.len() - tau_max;
    let mut diff = vec![0.0f64; tau_max + 1];
    for (tau, d) in diff.iter_mut().enumerate().take(tau_max + 1).skip(1) {
        let mut sum = 0.0f64;
        for i in 0..n {
            let delta = f64::from(frame[i] - frame[i + tau]);
            sum += delta * delta;
        }
        *d = sum;
    }

    let mut cmnd = vec![1.0f64; tau_max + 1];
    let mut running = 0.0f64;
    for tau in 1..=tau_max {
        running += diff[tau];
        cmnd[tau] = if running > 1e-12 {
            diff[tau] * (tau as f64) / running
        } else {
            1.0
        };
    }

    // Threshold 0.20 for voiced periodicity.
    let mut best_tau = None;
    for tau in tau_min..tau_max {
        if cmnd[tau] < 0.20 {
            let mut t = tau;
            while t < tau_max && cmnd[t + 1] < cmnd[t] {
                t += 1;
            }
            best_tau = Some(t);
            break;
        }
    }
    best_tau.map(|tau| (sr as f32) / (tau as f32))
}

fn estimate_speech_rate(lufs_100ms: &[f32], duration_s: f32, text: &str) -> f32 {
    if duration_s <= 0.05 {
        return 0.0;
    }
    let words = text.split_whitespace().count();
    if words > 0 {
        // Approximate 1.45 syllables per word, bounded physiologically.
        return ((words as f32 * 1.45) / duration_s).clamp(0.5, 10.0);
    }
    // Fallback to 100 ms energy onset peaks.
    let mut peaks = 0usize;
    for w in lufs_100ms.windows(3) {
        if w[1] > -40.0 && w[1] > w[0] + 2.0 && w[1] >= w[2] {
            peaks += 1;
        }
    }
    (peaks as f32 / duration_s).clamp(0.0, 10.0)
}

fn estimate_rt60(samples: &[f32], sr: u32) -> f32 {
    if samples.len() < (sr as usize / 5) {
        return 0.25;
    }
    let hop = (sr as usize / 20).max(1); // 50 ms
    let energies: Vec<f32> = samples
        .chunks(hop)
        .map(|c| {
            let e = c.iter().map(|&x| x * x).sum::<f32>() / (c.len().max(1) as f32);
            10.0 * (e.max(1e-12)).log10()
        })
        .collect();
    let mut decays = Vec::new();
    for w in energies.windows(4) {
        if w[0] > -35.0 && w[0] > w[1] && w[1] > w[2] && w[2] > w[3] {
            let drop_db = (w[0] - w[3]).max(1.0);
            let rt60 = 0.15 * (60.0 / drop_db);
            decays.push(rt60.clamp(0.08, 2.2));
        }
    }
    if decays.is_empty() {
        let _unused = PI;
        0.25
    } else {
        decays.iter().sum::<f32>() / (decays.len() as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prosody_analyzes_20hz_hpf_lufs_f0_and_flushes_subnormals() {
        let mut buf = vec![1e-35f32, -1e-38f32, 0.5, f32::NAN];
        flush_subnormals(&mut buf);
        assert_eq!(buf, vec![0.0, 0.0, 0.5, 0.0]);

        // 0.5s of 160 Hz voiced tone at 48 kHz
        let sr = 48_000u32;
        let pcm: Vec<f32> = (0..(sr / 2) as usize)
            .map(|i| 0.2 * (2.0 * PI * 160.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        let contour = analyze_prosody(&pcm, sr, "Hello world test");
        assert_eq!(contour.lufs_100ms.len(), 5);
        assert!(contour.lufs_100ms[1] > -25.0);
        let f0 = contour.f0_hz_100ms[1].expect("160 Hz tone should be voiced");
        assert!((f0 - 160.0).abs() < 8.0, "got f0={f0}");
        assert!(contour.crest_factor_db > 1.0 && contour.crest_factor_db <= 30.0);
        assert!(contour.rt60_seconds >= 0.05 && contour.rt60_seconds <= 2.5);
        assert_eq!(
            extract_paralinguistic_tags("Hi [laughter] and [gasp]"),
            vec![ParalinguisticTag::Laughter, ParalinguisticTag::Gasp]
        );
    }
}
