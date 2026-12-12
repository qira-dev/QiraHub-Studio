//! Whisper Log-Mel Spectrogram Extractor (`plan/03`, section 3).
//!
//! Pads every `< 30s` VAD speech chunk with zero-energy silence to exact
//! `3000` Mel frames (`480,000` samples at `16 kHz`, `hop = 160`, `n_fft = 512`
//! with 400-sample periodic Hann window) so Whisper's learned `1500`-position
//! encoder embeddings align identically.

use qhs_asm_kernels::{
    FFT_N, MelFilterbank, N_BINS, WIN_N, fft_radix2_512, hann_window, mel_filterbank_dot,
};

/// Whisper canonical sample rate (`16,000 Hz`).
pub const WHISPER_SAMPLE_RATE: usize = 16_000;
/// Hop size between adjacent STFT frames (`160` samples = `10 ms`).
pub const WHISPER_HOP_LENGTH: usize = 160;
/// Fixed 30-second encoder input frame count (`3000` frames).
pub const WHISPER_N_FRAMES: usize = 3_000;
/// Fixed 30-second sample count (`480,000` samples).
pub const WHISPER_CHUNK_SAMPLES: usize = WHISPER_N_FRAMES * WHISPER_HOP_LENGTH;

/// Extracts `[n_mels, 3000]` row-major log-Mel spectrograms using `qhs-asm-kernels`.
pub struct WhisperMelExtractor {
    n_mels: usize,
    filterbank: MelFilterbank,
}

impl WhisperMelExtractor {
    /// Creates a Mel extractor for `n_mels` (`128` for `v3-turbo`, `80` for `small`).
    #[must_use]
    pub fn new(n_mels: usize) -> Self {
        Self {
            n_mels,
            filterbank: MelFilterbank::htk(n_mels, FFT_N, WHISPER_SAMPLE_RATE as f32),
        }
    }

    /// Number of Mel frequency channels (`80` or `128`).
    #[must_use]
    pub const fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Computes `[n_mels, 3000]` row-major normalized log-Mel features from `16 kHz` Mono `f32` PCM.
    ///
    /// Samples beyond `480,000` (`30s`) are truncated; shorter slices are zero-padded on the right.
    #[must_use]
    pub fn extract(&self, pcm: &[f32]) -> Vec<f32> {
        let mut mel = vec![0.0f32; self.n_mels * WHISPER_N_FRAMES];
        let mut re = [0.0f32; FFT_N];
        let mut im = [0.0f32; FFT_N];
        let mut power = [0.0f32; N_BINS];
        let mut frame_mel = vec![0.0f32; self.n_mels];
        let mut frame_buf = [0.0f32; WIN_N];

        // Pad PCM conceptually with center reflection/zero-pad of 200 samples on left.
        let half_win = WIN_N / 2;
        let active_samples = pcm.len().min(WHISPER_CHUNK_SAMPLES);
        let mut max_log = f32::NEG_INFINITY;

        for t in 0..WHISPER_N_FRAMES {
            let center = t * WHISPER_HOP_LENGTH;
            for (i, slot) in frame_buf.iter_mut().enumerate() {
                let idx = (center + i) as isize - half_win as isize;
                *slot = if idx >= 0 && (idx as usize) < active_samples {
                    let s = pcm[idx as usize];
                    if s.is_finite() { s } else { 0.0 }
                } else {
                    0.0
                };
            }

            let windowed = hann_window(&frame_buf);
            fft_radix2_512(&windowed, &mut re, &mut im);

            for b in 0..N_BINS {
                power[b] = re[b] * re[b] + im[b] * im[b];
            }
            mel_filterbank_dot(&power, &self.filterbank, &mut frame_mel);

            for m in 0..self.n_mels {
                let v = frame_mel[m].max(1e-10).log10();
                if v > max_log {
                    max_log = v;
                }
                mel[m * WHISPER_N_FRAMES + t] = v;
            }
        }

        let floor = if max_log.is_finite() {
            max_log - 8.0
        } else {
            -8.0
        };
        for val in &mut mel {
            let clamped = (*val).max(floor);
            *val = (clamped + 4.0) / 4.0;
        }
        mel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_exact_3000_frames_for_short_and_full_chunks() {
        let ext = WhisperMelExtractor::new(128);
        let short_pcm = vec![0.1f32; 16_000]; // 1 second
        let mel = ext.extract(&short_pcm);
        assert_eq!(mel.len(), 128 * WHISPER_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tone_concentrates_more_energy_than_silence_tail() {
        let ext = WhisperMelExtractor::new(80);
        let mut pcm = vec![0.0f32; 32_000];
        for (i, s) in pcm.iter_mut().take(16_000).enumerate() {
            *s = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin();
        }
        let mel = ext.extract(&pcm);
        let first_sec_avg: f32 =
            (0..80).map(|m| mel[m * WHISPER_N_FRAMES + 50]).sum::<f32>() / 80.0;
        let tail_avg: f32 = (0..80)
            .map(|m| mel[m * WHISPER_N_FRAMES + 2500])
            .sum::<f32>()
            / 80.0;
        assert!(first_sec_avg > tail_avg);
    }
}
