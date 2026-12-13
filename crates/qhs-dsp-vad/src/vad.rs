//! Dual-signal VAD (`plan/03`, section 2): short-time energy against an
//! adaptive noise floor, confirmed by the shape of the spectrum.
//!
//! Every 10 ms a frame is scored on two signals:
//!
//! * **Energy against the noise floor.** The floor is the quietest the
//!   signal has been in the last 1.5 s. A frame clearly above it is speech.
//!   Because the floor is a minimum, stationary noise of any level sits on
//!   its own floor and is never speech, and a recording that starts in noise
//!   is not mistaken for speech in its first second.
//! * **Energy against the recent average**, confirmed by *shape*. Speech
//!   that never pauses, such as a run of quick dialogue, has no silence from
//!   which to measure a floor: the floor then sits on its own quietest
//!   syllables. A harmonic frame that rises above the average level of the
//!   last 1.5 s is speech all the same. Speech is modulated, so it rises;
//!   a drone or a hiss of any spectral shape does not, and is not taken for
//!   it.
//!
//! A gate keeps both rules sane where the floor is very low: nothing far
//! below the stream's recent peak, or below a fixed quiet level, is speech.
//!
//! What this cannot do is tell speech from other modulated sound, such as
//! music, that is nearly as loud as the speech. It then errs towards
//! including it, which costs decoder time but loses no words.

use std::collections::VecDeque;

use qhs_asm_kernels::{FFT_N, fft_radix2_512, hann_400_into_512};

/// Analysis hop: 10 ms at 16 kHz.
pub const HOP: usize = 160;
/// Spectral window: 25 ms at 16 kHz, zero-padded to 512.
pub const WIN: usize = 400;
/// Sample rate the VAD is designed for.
pub const SAMPLE_RATE: u32 = 16_000;

/// Frames over which the noise floor is the minimum: 1.5 s.
const FLOOR_WINDOW: usize = 150;
/// The minimum of a stationary noise is below its mean. This lifts the
/// floor back up to the mean.
const FLOOR_BIAS_DB: f64 = 3.0;
/// A frame this far above the noise floor is speech.
const SPEECH_SNR_DB: f64 = 8.0;
/// How fast the held peak of the signal decays, in dB per frame (12 dB/s).
const PEAK_DECAY_DB: f64 = 0.12;
/// A harmonic frame this far above the average level of the last 1.5 s is
/// speech, for when no pause has been seen to measure a floor from.
const RISE_DB: f64 = 2.0;
/// A frame this far below the held peak is not speech, however low the
/// noise floor is.
const PEAK_GATE_DB: f64 = 60.0;
/// A frame below this level is not speech whatever the floor is. In digital
/// silence the floor is minus infinity, and the ringing of the high-pass
/// filter after a word, or the dither of a quiet track, is not a word.
const ABSOLUTE_GATE_DB: f64 = -75.0;
/// Spectral flatness below this is harmonic: voiced speech. Hiss is flat,
/// and so is the pink noise of ventilation and traffic.
const HARMONIC_FLATNESS: f32 = 0.35;

/// The acoustic features of one frame and the decision taken on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameFeatures {
    /// Root-mean-square of the 25 ms window.
    pub rms: f32,
    /// `20·log10(rms)`, in dBFS.
    pub db: f32,
    /// The noise floor the frame was measured against, in dBFS.
    pub floor_db: f32,
    /// `db − floor_db`.
    pub snr_db: f32,
    /// The held peak of the signal, in dBFS.
    pub peak_db: f32,
    /// The average level of the last 1.5 s, in dBFS.
    pub mean_db: f32,
    /// Spectral flatness (geometric over arithmetic mean of the power
    /// spectrum): `0` harmonic, `1` flat.
    pub flatness: f32,
    /// Whether the frame was classified as speech.
    pub is_speech: bool,
}

/// A streaming energy + spectral VAD.
///
/// Feed conditioned 16 kHz mono samples in hops of [`HOP`] with
/// [`push`](Vad::push). The VAD keeps the per-hop energy and speech flags of
/// the whole stream (4 and 1 bytes per hop) so the splitter can later cut
/// long blocks at a valley.
pub struct Vad {
    window: Vec<f32>,
    /// Level of each of the last [`FLOOR_WINDOW`] frames, in dB.
    levels: VecDeque<f64>,
    /// The held peak level, in dB.
    peak: f64,
    energy: Vec<f32>,
    speech: Vec<bool>,
    last: FrameFeatures,
}

impl Default for Vad {
    fn default() -> Self {
        Self::new()
    }
}

impl Vad {
    /// A VAD with room for `frames` hops already reserved, when known.
    #[must_use]
    pub fn with_capacity(frames: usize) -> Self {
        Self {
            window: vec![0.0; WIN],
            levels: VecDeque::with_capacity(FLOOR_WINDOW),
            peak: f64::NEG_INFINITY,
            energy: Vec::with_capacity(frames),
            speech: Vec::with_capacity(frames),
            last: FrameFeatures {
                rms: 0.0,
                db: f32::NEG_INFINITY,
                floor_db: f32::NEG_INFINITY,
                snr_db: f32::NEG_INFINITY,
                peak_db: f32::NEG_INFINITY,
                mean_db: f32::NEG_INFINITY,
                flatness: 1.0,
                is_speech: false,
            },
        }
    }

    /// A VAD with nothing reserved.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Scores one hop of samples and records the decision.
    ///
    /// The first hop of a stream may be short of [`HOP`] samples only at the
    /// very end of the stream: the window is zero at the start anyway, and a
    /// final partial hop is padded with silence by the caller.
    pub fn push(&mut self, hop: &[f32]) {
        let take = hop.len().min(HOP);
        self.window.drain(..HOP);
        self.window.extend_from_slice(&hop[..take]);
        if take < HOP {
            self.window.resize(WIN, 0.0);
        }

        let rms = {
            let sum: f64 = self
                .window
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum();
            (sum / self.window.len() as f64).sqrt() as f32
        };
        let db = 20.0 * f64::from(rms.max(1e-9)).log10();

        // The noise floor: the quietest the signal has been in 1.5 s.
        self.levels.push_back(db);
        if self.levels.len() > FLOOR_WINDOW {
            self.levels.pop_front();
        }
        let (lowest, mean) = {
            let mut lowest = f64::INFINITY;
            let mut sum = 0.0;
            for &level in &self.levels {
                lowest = lowest.min(level);
                sum += level;
            }
            (lowest, sum / self.levels.len() as f64)
        };
        let floor = lowest + FLOOR_BIAS_DB;

        // The held peak: what the loudest recent frame was.
        self.peak -= PEAK_DECAY_DB;
        self.peak = self.peak.max(db);

        let windowed = hann_400_into_512(&self.window);
        let mut re = [0.0f32; FFT_N];
        let mut im = [0.0f32; FFT_N];
        fft_radix2_512(&windowed, &mut re, &mut im);
        // Geometric over arithmetic mean of the power spectrum.
        let flatness = {
            let mut total = 0.0f64;
            let mut log_sum = 0.0f64;
            for bin in 1..FFT_N / 2 {
                let power = f64::from(re[bin]) * f64::from(re[bin])
                    + f64::from(im[bin]) * f64::from(im[bin]);
                total += power;
                log_sum += (power + 1e-20).ln();
            }
            let mean = total / (FFT_N / 2 - 1) as f64;
            if mean > 0.0 {
                ((log_sum / (FFT_N / 2 - 1) as f64).exp() / mean).clamp(0.0, 1.0) as f32
            } else {
                // A silent window has no shape; call it flat.
                1.0
            }
        };

        let audible = db >= (self.peak - PEAK_GATE_DB).max(ABSOLUTE_GATE_DB);
        let is_speech = audible
            && (db - floor >= SPEECH_SNR_DB
                || (flatness < HARMONIC_FLATNESS && db >= mean + RISE_DB));

        self.energy.push(rms);
        self.speech.push(is_speech);
        self.last = FrameFeatures {
            rms,
            db: db as f32,
            floor_db: floor as f32,
            snr_db: (db - floor) as f32,
            peak_db: self.peak as f32,
            mean_db: mean as f32,
            flatness,
            is_speech,
        };
    }

    /// Number of hops scored so far.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.speech.len()
    }

    /// Per-hop RMS, for the valley splitter.
    #[must_use]
    pub fn energy(&self) -> &[f32] {
        &self.energy
    }

    /// Per-hop speech flags, for the segment builder.
    #[must_use]
    pub fn speech(&self) -> &[bool] {
        &self.speech
    }

    /// The features of the most recently scored hop.
    #[must_use]
    pub fn last_frame(&self) -> FrameFeatures {
        self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Speech-like: a glottal pulse train with four formants, amplitude
    /// modulated at a syllabic rate.
    fn voiced(t: f64) -> f32 {
        let pitch = 120.0 + 20.0 * (2.0 * PI * 0.7 * t).sin();
        let pulse = (2.0 * PI * pitch * t).sin();
        let s = pulse
            + 0.6 * (2.0 * PI * 700.0 * t).sin()
            + 0.4 * (2.0 * PI * 1_220.0 * t).sin()
            + 0.2 * (2.0 * PI * 2_600.0 * t).sin();
        let syllable = 0.5 + 0.5 * (2.0 * PI * 4.0 * t).sin();
        (0.2 * syllable * s) as f32
    }

    /// Deterministic white noise.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }
    const SEED: u64 = 0x9E37_79B9;

    fn push_signal(vad: &mut Vad, seconds: f64, mut sample: impl FnMut(f64) -> f32) {
        let t0 = vad.frames() as f64 * HOP as f64 / 16_000.0;
        for frame in 0..(seconds * 100.0).round() as usize {
            let start = t0 + frame as f64 * HOP as f64 / 16_000.0;
            let hop: Vec<f32> = (0..HOP)
                .map(|i| sample(start + i as f64 / 16_000.0))
                .collect();
            vad.push(&hop);
        }
    }

    #[test]
    fn speech_then_silence_then_speech() {
        let mut vad = Vad::new();
        push_signal(&mut vad, 1.0, voiced);
        push_signal(&mut vad, 1.0, |_| 0.0);
        push_signal(&mut vad, 1.0, voiced);
        let flags = vad.speech();
        let first: usize = flags[30..90].iter().filter(|&&s| s).count();
        let middle: usize = flags[120..180].iter().filter(|&&s| s).count();
        let last: usize = flags[230..290].iter().filter(|&&s| s).count();
        assert!(first > 50, "first second: {first}/60 frames are speech");
        assert!(middle < 5, "silent second: {middle}/60 frames are speech");
        assert!(last > 50, "last second: {last}/60 frames are speech");
        assert_eq!(vad.energy().len(), vad.frames());
        assert!(vad.last_frame().is_speech);
    }

    #[test]
    fn stationary_noise_is_never_speech_whatever_its_level() {
        for level in [0.002f32, 0.02, 0.2] {
            let mut vad = Vad::new();
            let mut noise = Noise(SEED);
            push_signal(&mut vad, 4.0, |_| noise.next() * level);
            let flags = vad.speech();
            let loud: usize = flags.iter().filter(|&&s| s).count();
            assert_eq!(loud, 0, "white noise at {level}: {loud} speech frames");
            assert!(!vad.last_frame().is_speech);
        }
    }

    #[test]
    fn a_recording_that_starts_in_noise_does_not_begin_with_speech() {
        // Noise from the first sample, for two seconds, then speech.
        let mut vad = Vad::new();
        let mut noise = Noise(SEED);
        push_signal(&mut vad, 2.0, |_| 0.1 * noise.next());
        let noise_frames: usize = vad.speech().iter().filter(|&&s| s).count();
        assert_eq!(
            noise_frames, 0,
            "{noise_frames} frames of leading noise called speech"
        );
        push_signal(&mut vad, 1.0, |t| voiced(t) + 0.1 * noise.next());
        let speech_frames: usize = vad.speech()[200..].iter().filter(|&&s| s).count();
        assert!(
            speech_frames > 50,
            "speech after noise: {speech_frames}/100 frames"
        );
    }

    #[test]
    fn speech_that_never_pauses_is_detected_from_its_first_frames() {
        // No silence anywhere to measure a floor from: the first second is
        // all speech, and the floor sits on its quietest syllables.
        let mut vad = Vad::new();
        push_signal(&mut vad, 3.0, voiced);
        let flags = vad.speech();
        let first_second: usize = flags[..100].iter().filter(|&&s| s).count();
        let last_second: usize = flags[200..].iter().filter(|&&s| s).count();
        assert!(first_second > 50, "first second: {first_second}/100");
        assert!(last_second > 50, "last second: {last_second}/100");
    }

    #[test]
    fn speech_is_found_against_noise_at_every_level() {
        // 20 dB between the speech and the noise it sits on.
        for level in [0.002f32, 0.02] {
            let mut vad = Vad::new();
            let mut noise = Noise(SEED);
            push_signal(&mut vad, 1.0, |_| level * noise.next());
            push_signal(&mut vad, 2.0, |t| (voiced(t) * 10.0) + level * noise.next());
            push_signal(&mut vad, 1.0, |_| level * noise.next());
            let flags = vad.speech();
            let in_speech: usize = flags[110..190].iter().filter(|&&s| s).count();
            let after: usize = flags[320..].iter().filter(|&&s| s).count();
            assert!(
                in_speech > 60,
                "noise {level}: {in_speech}/80 speech frames"
            );
            assert_eq!(after, 0, "noise {level}: {after} frames of trailing noise");
        }
    }

    #[test]
    fn the_noise_floor_finds_the_noise_and_stays_there() {
        let mut vad = Vad::new();
        let mut noise = Noise(SEED);
        push_signal(&mut vad, 2.0, |_| 0.02 * noise.next());
        let floor = vad.last_frame().floor_db;
        // 0.02 uniform noise has an RMS of 0.0116: -38.7 dBFS.
        assert!((floor + 38.7).abs() < 2.5, "floor {floor} dBFS");
        // A long speech run must not drag the floor up with it.
        push_signal(&mut vad, 4.0, |t| voiced(t) + 0.02 * noise.next());
        let after = vad.last_frame().floor_db;
        assert!(
            after - floor < 2.5,
            "the floor rose {:.1} dB during 4 s of speech",
            after - floor
        );
    }

    #[test]
    fn the_ring_of_the_high_pass_after_a_word_is_not_speech() {
        // A word that stops dead in digital silence leaves the high-pass
        // filter ringing for tens of milliseconds. That tail is not speech.
        let mut vad = Vad::new();
        push_signal(&mut vad, 1.0, voiced);
        let last_speech_hop = vad.speech().iter().rposition(|&s| s);
        push_signal(&mut vad, 1.0, |_| 0.0);
        let flags = vad.speech();
        let mut end = 100; // the hop where the word stopped
        while end < flags.len() && flags[end] {
            end += 1;
        }
        assert_eq!(
            last_speech_hop,
            Some(99),
            "the word itself is speech to its last hop"
        );
        // The 25 ms window is what carries the word one hop further.
        assert!(end <= 102, "the tail ran on to hop {end}");
        assert!(flags[end..].iter().all(|&s| !s));
    }

    #[test]
    fn a_passage_far_quieter_than_what_came_before_is_still_heard() {
        // Voiced speech here is about -17 dBFS. A passage 30 dB below it is
        // heard; a residue 70 dB below it is not.
        let mut vad = Vad::new();
        push_signal(&mut vad, 1.0, voiced);
        push_signal(&mut vad, 2.0, |t| 0.03 * voiced(t));
        let heard: usize = vad.speech()[110..190].iter().filter(|&&s| s).count();
        assert!(heard > 50, "the quiet passage: {heard}/80 frames of speech");

        let mut vad = Vad::new();
        push_signal(&mut vad, 1.0, voiced);
        push_signal(&mut vad, 2.0, |t| 0.0003 * voiced(t));
        let ignored: usize = vad.speech()[110..190].iter().filter(|&&s| s).count();
        assert_eq!(ignored, 0, "a residue 70 dB down was heard");
    }

    #[test]
    fn the_held_peak_decays_and_follows_the_loudest_frame() {
        let mut vad = Vad::new();
        push_signal(&mut vad, 0.1, |t| 0.5 * voiced(t));
        let loud = vad.last_frame().peak_db;
        push_signal(&mut vad, 0.5, |_| 0.0);
        let decayed = vad.last_frame().peak_db;
        // 50 frames at 0.12 dB each.
        assert!(
            (decayed - (loud - 6.0)).abs() < 0.5,
            "peak {decayed} from {loud}"
        );
    }

    #[test]
    fn features_stay_in_their_ranges() {
        let mut vad = Vad::new();
        push_signal(&mut vad, 1.0, voiced);
        let frame = vad.last_frame();
        assert!((0.0..=1.0).contains(&frame.flatness), "{}", frame.flatness);
        assert!(frame.mean_db.is_finite());
        assert!(
            frame.mean_db >= frame.floor_db - 1e-3,
            "the average is never below the floor"
        );
        assert!(frame.snr_db.is_finite());
        assert!(
            frame.peak_db >= frame.db - 1e-3,
            "the peak is never below the frame"
        );
    }

    #[test]
    fn a_voiced_frame_is_harmonic_and_noise_is_not() {
        let mut vad = Vad::new();
        push_signal(&mut vad, 0.5, voiced);
        let speech = vad.last_frame();
        let mut noise = Noise(SEED);
        push_signal(&mut vad, 0.5, |_| 0.2 * noise.next());
        let hiss = vad.last_frame();
        assert!(
            speech.flatness < HARMONIC_FLATNESS,
            "voiced flatness {}",
            speech.flatness
        );
        assert!(
            hiss.flatness > HARMONIC_FLATNESS,
            "white noise flatness {}",
            hiss.flatness
        );
    }

    #[test]
    fn a_steady_drone_is_not_speech_however_harmonic_it_is() {
        // A chord in the speech band, with the level of loud speech. It has
        // the shape of voiced speech and none of its modulation.
        let mut vad = Vad::new();
        push_signal(&mut vad, 4.0, |t| {
            (0.3 * (2.0 * PI * 180.0 * t).sin()
                + 0.2 * (2.0 * PI * 270.0 * t).sin()
                + 0.15 * (2.0 * PI * 410.0 * t).sin()) as f32
        });
        let loud: usize = vad.speech().iter().filter(|&&s| s).count();
        assert!(loud <= 20, "{loud} frames of a drone called speech");
        assert!(
            vad.last_frame().flatness < HARMONIC_FLATNESS,
            "it is harmonic"
        );
        assert!(
            vad.last_frame().mean_db - vad.last_frame().floor_db < 6.0,
            "and it sits on its own floor"
        );
    }

    #[test]
    fn hiss_that_rises_and_falls_is_not_speech() {
        // Noise swelling and fading three times a second, 7 dB from trough
        // to crest, like wind gusting or a crowd murmuring. Its crests stand
        // above the average level around them, which is what a run of
        // unbroken speech is known by; only its shape, flat where speech is
        // harmonic, tells it apart.
        let mut vad = Vad::new();
        let mut noise = Noise(SEED);
        push_signal(&mut vad, 4.0, |t| {
            let swell = 0.5 + 0.5 * (2.0 * PI * 3.0 * t).sin();
            ((1.0 + 1.2 * swell) * 0.05) as f32 * noise.next()
        });
        let flags = vad.speech();
        let db: Vec<f64> = vad
            .energy()
            .iter()
            .map(|&rms| 20.0 * f64::from(rms.max(1e-9)).log10())
            .collect();
        let (mut crests, mut crests_taken) = (0usize, 0usize);
        for i in 150..db.len() {
            let mean = db[i - 150..i].iter().sum::<f64>() / 150.0;
            if db[i] >= mean + RISE_DB {
                crests += 1;
                crests_taken += usize::from(flags[i]);
            }
        }
        assert!(crests > 40, "only {crests} crests rise above the average");
        assert!(
            crests_taken <= 10,
            "{crests_taken} of {crests} crests of swelling hiss called speech"
        );
    }

    #[test]
    fn a_drone_under_speech_does_not_swallow_the_pauses() {
        // Speech 20 dB over a harmonic drone: the pauses between the words
        // stay pauses.
        let drone = |t: f64| {
            (0.02 * (2.0 * PI * 190.0 * t).sin() + 0.02 * (2.0 * PI * 330.0 * t).sin()) as f32
        };
        let mut vad = Vad::new();
        push_signal(&mut vad, 1.0, drone);
        push_signal(&mut vad, 2.0, |t| voiced(t) * 4.0 + drone(t));
        push_signal(&mut vad, 1.5, drone);
        let in_speech: usize = vad.speech()[110..190].iter().filter(|&&s| s).count();
        let in_pause: usize = vad.speech()[320..].iter().filter(|&&s| s).count();
        assert!(in_speech > 60, "speech: {in_speech}/80");
        assert!(
            in_pause <= 8,
            "pause: {in_pause} frames of a drone called speech"
        );
    }

    #[test]
    fn capacity_and_flags_grow_together() {
        let mut vad = Vad::with_capacity(1_000);
        push_signal(&mut vad, 0.3, voiced);
        assert_eq!(vad.frames(), 30);
        assert_eq!(vad.speech().len(), 30);
        assert_eq!(vad.energy().len(), 30);
        assert!(vad.energy().iter().all(|&e| e.is_finite() && e >= 0.0));
    }
}
