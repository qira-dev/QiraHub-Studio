//! Streaming `1s` (`48,000`-frame) studio mixer, sidechain ducking, `RT60` room reverb,
//! and `NaN`/`Inf` bus protection (`plan/08`, §5).

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
    sync::Arc,
};

use qhs_dsp_vad::{DUB_SAMPLE_RATE, flush_subnormals};

use crate::{
    contracts::CanonicalPlate,
    dubber::DubbedSegmentOutput,
    error::{DubError, Result},
};

/// Canonical streaming mix chunk size in stereo frames (`1.0 s` @ `48 kHz`).
pub const MIX_CHUNK_FRAMES: usize = 48_000;
/// Maximum `RT60` reverb wet mix (`25%` per `plan/08`, §5).
pub const MAX_REVERB_WET_MIX: f32 = 0.25;
/// Maximum simultaneous dubbed language tracks sharing read-only `Arc` stems.
pub const MAX_SHARED_LANGUAGE_TRACKS: usize = 50;

/// Read-only `Arc`-shared `Music` and `SFX/Nature` stems (`48 kHz` Stereo `f32`).
#[derive(Debug, Clone)]
pub struct SharedStems {
    /// Separated music bed (`48 kHz` Stereo `f32`, interleaved L/R).
    pub music: Arc<[f32]>,
    /// Locked `NON_SPEECH_PASS_THROUGH` SFX / Nature bed (`48 kHz` Stereo `f32`, interleaved L/R).
    pub sfx_nature: Arc<[f32]>,
}

impl SharedStems {
    /// Creates a new `Arc`-shared stem bus from interleaved `48 kHz` Stereo `f32` slices.
    #[must_use]
    pub fn from_vecs(music: Vec<f32>, sfx_nature: Vec<f32>) -> Self {
        Self {
            music: Arc::from(music),
            sfx_nature: Arc::from(sfx_nature),
        }
    }

    /// Loads `Music` and `SFX/Nature` WAV stems from a [`CanonicalPlate`].
    pub fn load_from_plate(plate: &CanonicalPlate) -> Result<Self> {
        let (music, sr_m) = read_stereo_f32_wav(&plate.stems.music_wav)?;
        let (sfx_nature, sr_s) = read_stereo_f32_wav(&plate.stems.sfx_nature_wav)?;
        if sr_m != DUB_SAMPLE_RATE || sr_s != DUB_SAMPLE_RATE {
            return Err(DubError::InvalidAudio(format!(
                "stem sample rates must be {DUB_SAMPLE_RATE} Hz (got music={sr_m}, sfx={sr_s})"
            )));
        }
        Ok(Self::from_vecs(music, sfx_nature))
    }

    /// Total number of stereo frames available across the longest stem.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        (self.music.len().max(self.sfx_nature.len())) / 2
    }
}

/// Reads a `32-bit IEEE float` Stereo WAV file written by [`crate::write_stereo_f32_wav`].
pub fn read_stereo_f32_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = File::open(path).map_err(|source| DubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut r = BufReader::with_capacity(256 * 1024, file);
    let mut hdr = [0u8; 12];
    r.read_exact(&mut hdr).map_err(|source| DubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
        return Err(DubError::InvalidAudio(format!(
            "not a RIFF/WAVE file: {}",
            path.display()
        )));
    }

    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut audio_format = 0u16;
    let mut bits_per_sample = 0u16;
    let mut samples = Vec::new();

    let mut chunk_hdr = [0u8; 8];
    while r.read_exact(&mut chunk_hdr).is_ok() {
        let id = &chunk_hdr[0..4];
        let size =
            u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]) as usize;
        let padded_size = size + (size & 1);
        if id == b"fmt " {
            let mut buf = vec![0u8; padded_size];
            r.read_exact(&mut buf).map_err(|source| DubError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            if buf.len() < 16 {
                return Err(DubError::InvalidAudio("truncated WAV fmt chunk".to_owned()));
            }
            audio_format = u16::from_le_bytes([buf[0], buf[1]]);
            channels = u16::from_le_bytes([buf[2], buf[3]]);
            sample_rate = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
            bits_per_sample = u16::from_le_bytes([buf[14], buf[15]]);
        } else if id == b"data" {
            let mut raw = vec![0u8; padded_size];
            r.read_exact(&mut raw).map_err(|source| DubError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            if audio_format == 3 && bits_per_sample == 32 && channels == 2 {
                let data_slice = &raw[..size - (size % 4)];
                samples.reserve(data_slice.len() / 4);
                for bytes in data_slice.as_chunks::<4>().0 {
                    let s = f32::from_le_bytes(*bytes);
                    samples.push(if s.is_finite() { s } else { 0.0 });
                }
            } else if audio_format == 1 && bits_per_sample == 16 && channels == 2 {
                let data_slice = &raw[..size - (size % 2)];
                samples.reserve(data_slice.len() / 2);
                for bytes in data_slice.as_chunks::<2>().0 {
                    let s = f32::from(i16::from_le_bytes(*bytes)) / 32_768.0;
                    samples.push(s);
                }
            } else {
                return Err(DubError::InvalidAudio(format!(
                    "unsupported WAV format (fmt={audio_format}, ch={channels}, bps={bits_per_sample})"
                )));
            }
        } else {
            let mut skip = vec![0u8; padded_size];
            r.read_exact(&mut skip).map_err(|source| DubError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        }
    }

    if sample_rate == 0 {
        return Err(DubError::InvalidAudio("WAV missing fmt chunk".to_owned()));
    }
    Ok((samples, sample_rate))
}

/// Configuration for the studio mixer & sidechain ducking (`plan/08`, §5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixerConfig {
    /// Music ducking target in dB (`-12.0..-18.0`, default `-15.0`).
    pub music_duck_db: f32,
    /// Sidechain attack time in ms (`10.0..20.0`, default `15.0`).
    pub duck_attack_ms: f32,
    /// Sidechain release time in ms (`200.0..300.0`, default `250.0`).
    pub duck_release_ms: f32,
    /// Musical interlude threshold in ms (`2000` ms = `2.0 s`, music returns to `0 dB`).
    pub interlude_threshold_ms: u64,
    /// SFX / Nature pass-through gain in dB (`-3.0..0.0`, default `-1.5`).
    pub sfx_gain_db: f32,
    /// Headroom attenuation in dB when `2+` speakers overlap (default `-3.0`).
    pub overlap_attenuation_db: f32,
    /// Maximum room reverb wet mix (`<= 0.25`).
    pub max_reverb_wet_mix: f32,
}

impl Default for MixerConfig {
    fn default() -> Self {
        Self {
            music_duck_db: -15.0,
            duck_attack_ms: 15.0,
            duck_release_ms: 250.0,
            interlude_threshold_ms: 2_000,
            sfx_gain_db: -1.5,
            overlap_attenuation_db: -3.0,
            max_reverb_wet_mix: MAX_REVERB_WET_MIX,
        }
    }
}

/// One placed dubbed dialogue or preserved non-verbal burst event on the `48 kHz` timeline.
#[derive(Debug, Clone)]
pub struct MixDialogueEvent {
    /// Start frame at `48 kHz`.
    pub start_frame: usize,
    /// Interleaved `48 kHz` Stereo `f32` PCM.
    pub pcm_stereo_48k: Vec<f32>,
    /// `true` for active synthesized dubbed speech or explicit preserved non-verbal bursts
    /// (`[laughter]`, `[crying]`, etc.). `false` for raw breath-only noise (never triggers ducking).
    pub triggers_sidechain: bool,
    /// `true` when this segment belongs to an active multi-speaker `OverlapGroup` (`2+` speakers).
    pub is_overlap: bool,
    /// Estimated room `RT60` decay in seconds (`0.0` disables reverb).
    pub rt60_seconds: f32,
}

impl MixDialogueEvent {
    /// Builds [`MixDialogueEvent`] entries from dubbed segment outputs and the [`CanonicalPlate`].
    pub fn from_dubbed_outputs(
        plate: &CanonicalPlate,
        outputs: &[DubbedSegmentOutput],
    ) -> Result<Vec<Self>> {
        let mut events = Vec::with_capacity(outputs.len());
        for out in outputs {
            let (pcm, sr) = read_stereo_f32_wav(&out.wav_path)?;
            if sr != DUB_SAMPLE_RATE {
                return Err(DubError::InvalidAudio(format!(
                    "dubbed segment `{}` sample rate must be {DUB_SAMPLE_RATE} Hz (got {sr})",
                    out.wav_path.display()
                )));
            }
            let seg_meta = plate.segments.iter().find(|s| s.id == out.segment_id);
            let is_overlap = seg_meta.and_then(|s| s.overlap_group_id).is_some();
            let rt60_seconds = seg_meta.map_or(0.0, |s| s.prosody.rt60_seconds);
            let start_frame =
                ((out.start_ms as f64 * f64::from(DUB_SAMPLE_RATE)) / 1_000.0).round() as usize;
            events.push(Self {
                start_frame,
                pcm_stereo_48k: pcm,
                triggers_sidechain: true,
                is_overlap,
                rt60_seconds,
            });
        }
        Ok(events)
    }
}

/// Telemetry from the streaming studio mixer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MixStats {
    /// Total stereo frames emitted.
    pub total_frames: usize,
    /// Number of `1s` (`48,000`-frame) chunks processed.
    pub chunks_processed: usize,
    /// Number of corrupt `NaN`/`Inf` samples zero-muted on the mix bus.
    pub nan_inf_guarded_samples: usize,
    /// Number of frames where music sidechain ducking was engaged (`< -1.0 dB`).
    pub ducked_frames: usize,
}

/// Streaming `1s` (`48,000`-frame) studio mixer.
pub struct StreamingStudioMixer {
    stems: Arc<SharedStems>,
    dialogue_bus: Vec<f32>,
    sidechain_mask: Vec<bool>,
    config: MixerConfig,
    total_frames: usize,
    cursor_frame: usize,
    duck_gain: f32,
    attack_coeff: f32,
    release_coeff: f32,
    duck_target_gain: f32,
    sfx_linear: f32,
    stats: MixStats,
}

impl StreamingStudioMixer {
    /// Constructs a streaming `1s` chunk mixer over `Arc`-shared stems and dubbed dialogue events.
    #[must_use]
    pub fn new(
        stems: Arc<SharedStems>,
        events: &[MixDialogueEvent],
        total_frames: usize,
        config: MixerConfig,
    ) -> Self {
        let total_frames = total_frames.max(stems.frame_count());
        let mut dialogue_bus = vec![0.0f32; total_frames.saturating_mul(2)];
        let mut sidechain_mask = vec![false; total_frames];
        let mut nan_inf_guarded = 0usize;

        let overlap_gain = db_to_linear(config.overlap_attenuation_db.min(0.0));
        let max_wet = config.max_reverb_wet_mix.clamp(0.0, MAX_REVERB_WET_MIX);

        for ev in events {
            let ev_frames = ev.pcm_stereo_48k.len() / 2;
            if ev_frames == 0 || ev.start_frame >= total_frames {
                continue;
            }
            let gain = if ev.is_overlap { overlap_gain } else { 1.0 };

            // Optional truncated RT60 room reverb matching (<= 25% wet mix).
            let processed = if ev.rt60_seconds > 0.05 && max_wet > 0.0 {
                let wet = (ev.rt60_seconds * 0.25).clamp(0.0, max_wet);
                apply_truncated_rt60_reverb(
                    &ev.pcm_stereo_48k,
                    ev.rt60_seconds,
                    wet,
                    &mut nan_inf_guarded,
                )
            } else {
                let mut clean = Vec::with_capacity(ev.pcm_stereo_48k.len());
                for &s in &ev.pcm_stereo_48k {
                    if s.is_finite() {
                        clean.push(s);
                    } else {
                        nan_inf_guarded += 1;
                        clean.push(0.0);
                    }
                }
                clean
            };

            let write_frames = ev_frames.min(total_frames - ev.start_frame);
            for i in 0..write_frames {
                let dst = (ev.start_frame + i) * 2;
                let src = i * 2;
                let l = processed[src] * gain;
                let r = processed[src + 1] * gain;
                dialogue_bus[dst] += l;
                dialogue_bus[dst + 1] += r;
                if ev.triggers_sidechain && (l.abs() > 1e-4 || r.abs() > 1e-4) {
                    sidechain_mask[ev.start_frame + i] = true;
                }
            }
        }

        // Bridge short speech pauses (< interlude_threshold_ms) so music stays smoothly ducked
        // between words and only returns to 0 dB during > 2.0s musical interludes.
        let bridge_frames = ((config.interlude_threshold_ms as f64 * f64::from(DUB_SAMPLE_RATE))
            / 1_000.0) as usize;
        bridge_short_gaps(&mut sidechain_mask, bridge_frames);

        let sr = f32::from(DUB_SAMPLE_RATE as u16); // 48_000 fits in u16
        let attack_samples = (config.duck_attack_ms.clamp(10.0, 20.0) * 0.001 * sr).max(1.0);
        let release_samples = (config.duck_release_ms.clamp(200.0, 300.0) * 0.001 * sr).max(1.0);
        let attack_coeff = (-1.0 / attack_samples).exp();
        let release_coeff = (-1.0 / release_samples).exp();
        let duck_target_gain = db_to_linear(config.music_duck_db.clamp(-18.0, -12.0));
        let sfx_linear = db_to_linear(config.sfx_gain_db.clamp(-3.0, 0.0));

        Self {
            stems,
            dialogue_bus,
            sidechain_mask,
            config,
            total_frames,
            cursor_frame: 0,
            duck_gain: 1.0,
            attack_coeff,
            release_coeff,
            duck_target_gain,
            sfx_linear,
            stats: MixStats {
                total_frames: 0,
                chunks_processed: 0,
                nan_inf_guarded_samples: nan_inf_guarded,
                ducked_frames: 0,
            },
        }
    }

    /// Returns the next `1s` (`<= 48,000`-frame) interleaved `48 kHz` Stereo `f32` chunk.
    pub fn next_chunk(&mut self) -> Option<Vec<f32>> {
        if self.cursor_frame >= self.total_frames {
            return None;
        }
        let end_frame = (self.cursor_frame + MIX_CHUNK_FRAMES).min(self.total_frames);
        let chunk_frames = end_frame - self.cursor_frame;
        let mut out = vec![0.0f32; chunk_frames * 2];

        let duck_threshold = db_to_linear(-1.0);
        for local in 0..chunk_frames {
            let f = self.cursor_frame + local;
            let active = self.sidechain_mask[f];
            let target = if active { self.duck_target_gain } else { 1.0 };
            let coeff = if target < self.duck_gain {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.duck_gain = coeff * self.duck_gain + (1.0 - coeff) * target;
            if self.duck_gain < duck_threshold {
                self.stats.ducked_frames += 1;
            }

            let idx = f * 2;
            let mut dl = self.dialogue_bus[idx];
            let mut dr = self.dialogue_bus[idx + 1];
            let mut ml = self.stems.music.get(idx).copied().unwrap_or(0.0);
            let mut mr = self.stems.music.get(idx + 1).copied().unwrap_or(0.0);
            let mut sl = self.stems.sfx_nature.get(idx).copied().unwrap_or(0.0);
            let mut sr = self.stems.sfx_nature.get(idx + 1).copied().unwrap_or(0.0);

            for val in [&mut dl, &mut dr, &mut ml, &mut mr, &mut sl, &mut sr] {
                if !val.is_finite() {
                    *val = 0.0;
                    self.stats.nan_inf_guarded_samples += 1;
                }
            }

            let out_idx = local * 2;
            out[out_idx] = dl + ml * self.duck_gain + sl * self.sfx_linear;
            out[out_idx + 1] = dr + mr * self.duck_gain + sr * self.sfx_linear;
        }

        flush_subnormals(&mut out);
        self.cursor_frame = end_frame;
        self.stats.total_frames += chunk_frames;
        self.stats.chunks_processed += 1;
        let _ = self.config;
        Some(out)
    }

    /// Streams all `1s` chunks and returns the full mixed buffer plus [`MixStats`].
    pub fn mix_all(mut self) -> (Vec<f32>, MixStats) {
        let mut full = Vec::with_capacity(self.total_frames * 2);
        while let Some(chunk) = self.next_chunk() {
            full.extend_from_slice(&chunk);
        }
        (full, self.stats)
    }
}

#[inline]
fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

fn bridge_short_gaps(mask: &mut [bool], max_gap_frames: usize) {
    if max_gap_frames == 0 || mask.is_empty() {
        return;
    }
    let mut i = 0;
    while i < mask.len() {
        if mask[i] {
            let mut gap_start = i + 1;
            while gap_start < mask.len() && mask[gap_start] {
                gap_start += 1;
            }
            let mut gap_end = gap_start;
            while gap_end < mask.len() && !mask[gap_end] {
                gap_end += 1;
            }
            if gap_end < mask.len() && (gap_end - gap_start) <= max_gap_frames {
                mask[gap_start..gap_end].fill(true);
            }
            i = gap_end;
        } else {
            i += 1;
        }
    }
}

fn apply_truncated_rt60_reverb(
    pcm: &[f32],
    rt60_seconds: f32,
    wet_mix: f32,
    nan_inf_guarded: &mut usize,
) -> Vec<f32> {
    let wet = wet_mix.clamp(0.0, MAX_REVERB_WET_MIX);
    let dry = 1.0 - wet;
    // Sparse truncated early-reflection + tail tap delays (<= 120 ms) matching RT60 decay.
    let taps_ms = [11usize, 23, 37, 53, 79, 107];
    let frames = pcm.len() / 2;
    let mut wet_buf = vec![0.0f32; pcm.len()];
    let tau = (rt60_seconds / 6.907_755).max(0.05);

    let tap_gains: Vec<(usize, f32)> = taps_ms
        .iter()
        .map(|&ms| {
            let delay_frames = ms * 48;
            let t_s = ms as f32 * 0.001;
            let g = (-t_s / tau).exp() * (1.0 / taps_ms.len() as f32);
            (delay_frames, g)
        })
        .collect();

    for i in 0..frames {
        let mut l_raw = pcm[i * 2];
        let mut r_raw = pcm[i * 2 + 1];
        if !l_raw.is_finite() {
            l_raw = 0.0;
            *nan_inf_guarded += 1;
        }
        if !r_raw.is_finite() {
            r_raw = 0.0;
            *nan_inf_guarded += 1;
        }
        let mut rev_l = 0.0f32;
        let mut rev_r = 0.0f32;
        for (idx, &(delay, gain)) in tap_gains.iter().enumerate() {
            if i >= delay {
                let src = (i - delay) * 2;
                let sl = pcm[src];
                let sr = pcm[src + 1];
                if sl.is_finite() && sr.is_finite() {
                    if idx.is_multiple_of(2) {
                        rev_l += sl * gain;
                        rev_r += sr * gain;
                    } else {
                        rev_l += sr * gain;
                        rev_r += sl * gain;
                    }
                }
            }
        }
        wet_buf[i * 2] = dry * l_raw + wet * rev_l;
        wet_buf[i * 2 + 1] = dry * r_raw + wet * rev_r;
    }
    flush_subnormals(&mut wet_buf);
    wet_buf
}
