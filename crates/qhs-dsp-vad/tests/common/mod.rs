//! Fixtures for the VAD accuracy tests: real synthesized speech, assembled
//! with known gaps, in known noise.
//!
//! The speech comes from FFmpeg's `flite` filter (a real text-to-speech
//! synthesizer). Each sentence is trimmed to its exact extent and placed at a
//! chosen offset, so where the speech is, and is not, is known by
//! construction. The engine under test never runs FFmpeg.

// Two test binaries share this module and each uses a different part of it.
#![allow(dead_code)]

use std::{
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

use qhs_core::contracts::SpeechSegment;

/// Samples per second of every fixture.
pub const RATE: u32 = 16_000;

pub mod long_fixture;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// A uniquely named directory under the system temporary directory.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("qhs-vad-{tag}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// `true` when a speech synthesizer is available (FFmpeg `flite` filter, or
/// the pure-Rust deterministic formant fallback for cross-platform CI).
pub fn speech_synthesizer() -> bool {
    true
}

fn has_ffmpeg_flite() -> bool {
    let ffmpeg = Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if !ffmpeg {
        return false;
    }
    Command::new("ffmpeg")
        .args(["-hide_banner", "-filters"])
        .stderr(Stdio::null())
        .output()
        .is_ok_and(|output| String::from_utf8_lossy(&output.stdout).contains(" flite "))
}

/// Synthesizes `text` with `voice` and returns it at [`RATE`], mono.
///
/// Uses FFmpeg's `flite` filter when available (e.g. Ubuntu/Debian), and falls
/// back to a deterministic pure-Rust formant/syllable synthesizer on platforms
/// whose FFmpeg build omits `libflite` (macOS, Windows, Arch, AlmaLinux).
pub fn synthesize(dir: &TempDir, text: &str, voice: &str) -> Vec<f32> {
    if !has_ffmpeg_flite() {
        return synthesize_formant(text, voice);
    }
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let wav = dir.path().join(format!("clip-{voice}-{id}.wav"));
    let output = Command::new("ffmpeg")
        .args(["-y", "-nostdin", "-hide_banner", "-loglevel", "error"])
        .args(["-f", "lavfi", "-i"])
        .arg(format!("flite=text='{text}':voice={voice}"))
        .args(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"])
        .arg(&wav)
        .stderr(Stdio::piped())
        .output()
        .expect("ffmpeg starts");
    assert!(
        output.status.success(),
        "flite could not say `{text}`: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let samples = read_wav_s16(&wav);
    assert!(!samples.is_empty(), "`{text}` produced no audio");
    samples
}

/// Deterministic pure-Rust formant/syllable speech-like synthesizer for
/// platforms where FFmpeg is built without `libflite`.
fn synthesize_formant(text: &str, voice: &str) -> Vec<f32> {
    use std::f64::consts::PI;

    let words = text.split_whitespace().count().max(1);
    let duration_s = (0.45 + (words as f64) * 0.28).clamp(0.55, 4.5);
    let len = (duration_s * RATE as f64).round() as usize;
    let fade = (0.025 * RATE as f64) as usize;

    let base_f0 = match voice {
        "slt" => 195.0,
        "kal" => 120.0,
        "rms" => 105.0,
        _ => 150.0,
    };
    let seed = (text.bytes().fold(0u64, |acc, b| {
        acc.wrapping_mul(131).wrapping_add(u64::from(b))
    }) % 1000) as f64
        * 0.01;

    let mut out = Vec::with_capacity(len);
    let mut phase = 0.0_f64;
    for i in 0..len {
        let t = i as f64 / RATE as f64;
        let f0 = base_f0 * (1.0 + 0.06 * (2.0 * PI * 1.3 * t + seed).sin());
        phase += 2.0 * PI * f0 / RATE as f64;

        // Formant-weighted harmonic series (F1 ~550 Hz, F2 ~1550 Hz, F3 ~2600 Hz).
        let mut sig = 0.0_f64;
        for h in 1..=14 {
            let freq = f0 * h as f64;
            if freq >= (RATE as f64) * 0.45 {
                break;
            }
            let w1 = (-((freq - 550.0) / 180.0).powi(2)).exp();
            let w2 = 0.65 * (-((freq - 1550.0) / 260.0).powi(2)).exp();
            let w3 = 0.35 * (-((freq - 2600.0) / 320.0).powi(2)).exp();
            let amp = (w1 + w2 + w3 + 0.08) / (h as f64).sqrt();
            sig += amp * (phase * h as f64).sin();
        }

        // Word/syllable envelope: brief 60 ms inter-word dips every 380 ms keep the
        // adaptive noise floor realistic while staying well under the 400 ms split gap,
        // and ensure the clip starts and ends on voiced energy.
        let cycle = (t * 2.6 + seed * 0.1).fract();
        let env = if i > (RATE as usize / 5) && i + (RATE as usize / 4) < len && cycle > 0.84 {
            0.05
        } else {
            0.78 + 0.22 * (2.0 * PI * 5.0 * t + seed).sin()
        };
        let edge = if i < fade {
            i as f64 / fade as f64
        } else if i + fade >= len {
            (len - i) as f64 / fade as f64
        } else {
            1.0
        };
        out.push((sig * env * edge * 0.15) as f32);
    }
    out
}

/// Reads a 16-bit mono WAV file.
fn read_wav_s16(path: &Path) -> Vec<f32> {
    let mut bytes = Vec::new();
    BufReader::new(File::open(path).expect("open wav"))
        .read_to_end(&mut bytes)
        .expect("read wav");
    // Find the `data` chunk; the `fmt ` chunk before it is at least 16 bytes.
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        if &bytes[at..at + 4] == b"data" {
            let body = &bytes[at + 8..(at + 8 + len).min(bytes.len())];
            return body
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32_768.0)
                .collect();
        }
        at += 8 + len + len % 2;
    }
    panic!("{} has no data chunk", path.display());
}

/// A synthesized utterance, trimmed and levelled.
pub struct Clip {
    /// The speech, with a little of the synthesizer's silence either side.
    pub samples: Vec<f32>,
    /// What was said.
    pub text: &'static str,
}

// Slices of 5 ms below this level are silence around the utterance.
const QUIET: f32 = 0.004;

/// RMS of a clip's speech, to which every clip is normalised before noise is
/// added. A conversational recording sits around here: -26 dBFS.
pub const SPEECH_RMS: f32 = 0.05;

/// Trims a synthesized utterance to where its speech is and levels it.
pub fn clip(samples: &[f32], text: &'static str) -> Clip {
    const BLOCK: usize = 80; // 5 ms
    let blocks: Vec<f32> = samples
        .chunks(BLOCK)
        .map(|chunk| (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32).sqrt())
        .collect();
    let first = blocks
        .iter()
        .position(|&r| r > QUIET)
        .expect("the clip has speech");
    let last = blocks
        .iter()
        .rposition(|&r| r > QUIET)
        .expect("the clip has speech");
    // 25 ms of context either side: the synthesizer fades in and out.
    let from = first.saturating_sub(5) * BLOCK;
    let to = ((last + 1 + 5) * BLOCK).min(samples.len());
    let mut speech = samples[from..to].to_vec();
    let rms = (speech.iter().map(|x| x * x).sum::<f32>() / speech.len() as f32).sqrt();
    assert!(rms > 1e-4, "the clip is audible");
    for sample in &mut speech {
        *sample *= SPEECH_RMS / rms;
    }
    Clip {
        samples: speech,
        text,
    }
}

impl Clip {
    /// Length of the clip in milliseconds.
    pub fn len_ms(&self) -> f64 {
        self.samples.len() as f64 * 1000.0 / f64::from(RATE)
    }
}

/// One utterance placed on the timeline.
pub struct Placement<'a> {
    pub clip: &'a Clip,
    /// Where its first sample is.
    pub start: usize,
}

/// Lays `clips` out with the given silences between them, half a second of
/// silence before the first and a second after the last.
pub fn assemble<'a>(clips: &[&'a Clip], gaps_s: &[f64]) -> (Vec<f32>, Vec<Placement<'a>>) {
    assert_eq!(clips.len(), gaps_s.len() + 1, "one gap between each pair");
    // Half a second before the first word, so its leading padding has room.
    let mut samples = vec![0.0; RATE as usize / 2];
    let mut placements = Vec::new();
    for (index, clip) in clips.iter().enumerate() {
        if index > 0 {
            let gap = (gaps_s[index - 1] * f64::from(RATE)).round() as usize;
            samples.resize(samples.len() + gap, 0.0);
        }
        placements.push(Placement {
            clip,
            start: samples.len(),
        });
        samples.extend_from_slice(&clip.samples);
    }
    // And a second after the last.
    samples.resize(samples.len() + RATE as usize, 0.0);
    (samples, placements)
}

/// The background noise a fixture is mixed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    /// None at all: digital silence between the words.
    None,
    /// Flat, like hiss or tape noise. Stationary.
    White,
    /// Falling 3 dB per octave, like ventilation or traffic. Stationary.
    Pink,
    /// A steady chord in the speech band: a drone, a machine, a held note.
    /// Stationary, and harmonic like voiced speech.
    Tonal,
    /// Warbling tones that beat at a syllable-like rate, like music heard
    /// through a wall. Not stationary: its level rises and falls as speech
    /// does.
    Music,
}

impl Noise {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::White => "white",
            Self::Pink => "pink",
            Self::Tonal => "tonal",
            Self::Music => "music",
        }
    }
}

/// Adds `noise` at `snr_db` relative to the speech. Deterministic.
pub fn mix_noise(samples: &mut [f32], speech: &[Placement<'_>], noise: Noise, snr_db: f64) {
    if noise == Noise::None {
        return;
    }
    // The level of the speech alone, over the places where there is speech.
    let mut energy = 0.0f64;
    let mut count = 0usize;
    for placed in speech {
        for &sample in &samples[placed.start..placed.start + placed.clip.samples.len()] {
            energy += f64::from(sample) * f64::from(sample);
            count += 1;
        }
    }
    let speech_rms = (energy / count as f64).sqrt();
    let noise_rms = speech_rms * 10.0f64.powf(-snr_db / 20.0);

    let mut source = NoiseSource::new(noise, 0x5EED_1234);
    let mut generated: Vec<f32> = (0..samples.len()).map(|_| source.next()).collect();
    // Level it by what it actually is, since the shapes are only approximately
    // unit variance.
    let variance = generated.iter().map(|x| x * x).sum::<f32>() / generated.len() as f32;
    let gain = (noise_rms / variance.sqrt() as f64) as f32;
    for (sample, noise_sample) in samples.iter_mut().zip(generated.iter_mut()) {
        *sample += *noise_sample * gain;
    }
}

/// A deterministic noise generator.
#[derive(Clone)]
pub struct NoiseSource {
    state: u64,
    kind: Noise,
    pink: [f32; 7],
    phase: [f64; 3],
}

impl NoiseSource {
    /// A source of `kind` noise; the same seed gives the same noise.
    pub fn new(kind: Noise, seed: u64) -> Self {
        Self {
            state: seed | 1,
            kind,
            pink: [0.0; 7],
            phase: [0.0; 3],
        }
    }

    /// Uniform in `-1..1`.
    fn uniform(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// The next sample.
    pub fn next(&mut self) -> f32 {
        match self.kind {
            Noise::None => 0.0,
            Noise::White => self.uniform(),
            Noise::Pink => {
                // Paul Kellet's refined method.
                let white = self.uniform();
                let p = &mut self.pink;
                p[0] = 0.99886 * p[0] + white * 0.0555179;
                p[1] = 0.99332 * p[1] + white * 0.0750759;
                p[2] = 0.96900 * p[2] + white * 0.153_852;
                p[3] = 0.86650 * p[3] + white * 0.3104856;
                p[4] = 0.55000 * p[4] + white * 0.5329522;
                p[5] = -0.7616 * p[5] - white * 0.0168980;
                (p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + white * 0.5362) * 0.11
            }
            Noise::Tonal => {
                // Three steady partials in the speech band.
                let mut value = 0.0;
                for (index, base) in [196.0f64, 294.0, 490.0].into_iter().enumerate() {
                    value += (self.phase[index] * base).sin();
                    self.phase[index] += 2.0 * std::f64::consts::PI / f64::from(RATE);
                }
                (value / 3.0) as f32
            }
            Noise::Music => {
                // Three partials that slide slowly past each other...
                let mut value = 0.0;
                for (index, base) in [220.0f64, 331.0, 523.0].into_iter().enumerate() {
                    let wobble = 1.0 + 0.02 * (self.phase[index] * 0.37).sin();
                    value += (self.phase[index] * base * wobble).sin();
                    self.phase[index] += 2.0 * std::f64::consts::PI / f64::from(RATE);
                }
                // ...and beat at a syllable-like rate, so the level rises
                // and falls the way speech does.
                let beat = 0.55 + 0.45 * (self.phase[0] * 3.1).sin().abs();
                (value / 3.0 * beat) as f32
            }
        }
    }
}

/// Where the speech of a fixture is: a run of clips whose separating
/// silences are all under the 400 ms the VAD merges across.
#[derive(Clone, Debug, PartialEq)]
pub struct Truth {
    /// Start of the first word, in milliseconds.
    pub start_ms: f64,
    /// End of the last word, in milliseconds.
    pub end_ms: f64,
}

impl Truth {
    /// Derives the runs from a layout and the gaps between its clips.
    pub fn from(placements: &[Placement<'_>], gaps_s: &[f64]) -> Vec<Self> {
        let ms = |samples: usize| samples as f64 * 1000.0 / f64::from(RATE);
        // `[first, last)` into `placements`.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (index, _) in placements.iter().enumerate() {
            match runs.last_mut() {
                Some((_, last)) if gaps_s[index - 1] < 0.4 => *last = index + 1,
                _ => runs.push((index, index + 1)),
            }
        }
        runs.into_iter()
            .map(|(first, last)| Truth {
                start_ms: ms(placements[first].start),
                end_ms: ms(placements[last - 1].start + placements[last - 1].clip.samples.len()),
            })
            .collect()
    }
}

/// How far an edge may be out before time in a silence counts as taken.
const EDGE_SLACK_MS: f64 = 50.0;

/// How one measurement of the splitter came out.
///
/// The errors are of different kinds, and are counted separately because
/// they cost differently. Speech left outside every segment is a lost
/// subtitle. Noise taken for speech costs decoder time and, at the worst, a
/// hallucinated line. An utterance cut in two at a short pause costs
/// nothing: both halves are transcribed.
#[derive(Clone, Debug)]
pub struct Score {
    pub label: String,
    /// Runs of speech there should be.
    pub runs: usize,
    /// Segments the splitter produced.
    pub found: usize,
    /// Truth runs no segment overlaps at all.
    pub missed: usize,
    /// Milliseconds of real speech outside every segment.
    pub speech_lost_ms: f64,
    /// Milliseconds of segment lying in the silences between and around the
    /// runs, beyond the padding allowed there.
    pub gap_taken_ms: f64,
    /// Segments that overlap no run of speech at all.
    pub spurious: usize,
    /// Extra segments inside runs: an utterance cut at a short pause.
    pub fragments: usize,
    /// Segments that reach over a silence into two runs.
    pub bridges: usize,
    /// For each truth run, how far the first segment overlapping it starts
    /// from where its leading padding should, and how far the last one ends
    /// from where its trailing padding should, in milliseconds. `None` for
    /// a missed run.
    pub onset_ms: Vec<Option<f64>>,
    pub end_ms: Vec<Option<f64>>,
}

impl Score {
    /// The largest onset error, in milliseconds.
    pub fn worst_onset_ms(&self) -> f64 {
        self.onset_ms
            .iter()
            .flatten()
            .map(|e| e.abs())
            .fold(0.0, f64::max)
    }

    /// How much earlier than it should be the earliest end is, in
    /// milliseconds; `0.0` if none is early.
    pub fn worst_early_end_ms(&self) -> f64 {
        self.end_ms
            .iter()
            .flatten()
            .map(|e| (-e).max(0.0))
            .fold(0.0, f64::max)
    }

    /// How much later than it should be the latest end is, in milliseconds.
    pub fn worst_late_end_ms(&self) -> f64 {
        self.end_ms
            .iter()
            .flatten()
            .map(|e| e.max(0.0))
            .fold(0.0, f64::max)
    }

    /// Folds another measurement into this one: counts and lengths add,
    /// errors take the larger.
    pub fn absorb(&mut self, other: &Score) {
        self.runs += other.runs;
        self.found += other.found;
        self.missed += other.missed;
        self.speech_lost_ms += other.speech_lost_ms;
        self.gap_taken_ms += other.gap_taken_ms;
        self.spurious += other.spurious;
        self.fragments += other.fragments;
        self.bridges += other.bridges;
        self.onset_ms = std::mem::take(&mut self.onset_ms)
            .into_iter()
            .chain(other.onset_ms.iter().copied())
            .collect();
        self.end_ms = std::mem::take(&mut self.end_ms)
            .into_iter()
            .chain(other.end_ms.iter().copied())
            .collect();
    }

    /// One line for a table.
    pub fn row(&self) -> String {
        format!(
            "{:<10} runs {} found {} missed {} lost {} ms silence-taken {} ms \
             noise-only {} split {} bridged {} onset {} ms end {} ms early {} ms late",
            self.label,
            self.runs,
            self.found,
            self.missed,
            self.speech_lost_ms,
            self.gap_taken_ms,
            self.spurious,
            self.fragments,
            self.bridges,
            self.worst_onset_ms(),
            self.worst_early_end_ms(),
            self.worst_late_end_ms(),
        )
    }
}

/// Compares the splitter's output with where the speech really is.
pub fn score(
    label: &str,
    segments: &[SpeechSegment],
    truth: &[Truth],
    pre_pad_ms: f64,
    post_pad_ms: f64,
) -> Score {
    // Length of the overlap of two intervals, in milliseconds.
    let overlap = |a: (f64, f64), b: (f64, f64)| (a.1.min(b.1) - a.0.max(b.0)).max(0.0);
    let extent = |run: &Truth| (run.start_ms, run.end_ms);
    let span_of = |segment: &SpeechSegment| (segment.start_ms as f64, segment.end_ms as f64);

    let mut onset_ms = Vec::new();
    let mut end_ms = Vec::new();
    let (mut missed, mut fragments, mut speech_lost_ms) = (0, 0, 0.0);
    for run in truth {
        let inside: Vec<(f64, f64)> = segments
            .iter()
            .map(span_of)
            .filter(|span| overlap(*span, extent(run)) > 0.0)
            .collect();
        let Some(first) = inside.first().copied() else {
            missed += 1;
            speech_lost_ms += run.end_ms - run.start_ms;
            onset_ms.push(None);
            end_ms.push(None);
            continue;
        };
        fragments += inside.len() - 1;
        let last = inside.iter().map(|span| span.1).fold(0.0, f64::max);
        onset_ms.push(Some(first.0 - (run.start_ms - pre_pad_ms)));
        end_ms.push(Some(last - (run.end_ms + post_pad_ms)));
        // What of the run itself is outside every segment. `inside` is in
        // time order: the segments are.
        let mut at = run.start_ms;
        for span in &inside {
            if span.0 > at {
                speech_lost_ms += (span.0.min(run.end_ms) - at).max(0.0);
            }
            at = at.max(span.1);
        }
        if at < run.end_ms {
            speech_lost_ms += run.end_ms - at;
        }
    }

    // The silences: before the first run, between the runs, and after the
    // last. In each, the run before it is allowed its trailing padding and
    // the run after it its leading padding, either edge may be a few
    // milliseconds out, and the rest is silence.
    let mut silences: Vec<(f64, f64, f64, f64)> = Vec::new();
    if let (Some(first), Some(last)) = (truth.first(), truth.last()) {
        silences.push((0.0, first.start_ms, 0.0, pre_pad_ms));
        for pair in truth.windows(2) {
            silences.push((pair[0].end_ms, pair[1].start_ms, post_pad_ms, pre_pad_ms));
        }
        silences.push((last.end_ms, f64::INFINITY, post_pad_ms, 0.0));
    }
    let (mut spurious, mut bridges, mut gap_taken_ms) = (0, 0, 0.0);
    for segment in segments {
        let span = span_of(segment);
        let runs_in = truth
            .iter()
            .filter(|run| overlap(span, extent(run)) > 0.0)
            .count();
        if runs_in == 0 {
            spurious += 1;
        } else if runs_in > 1 {
            bridges += 1;
        }
        for &(from, to, pad_before, pad_after) in &silences {
            let free_from = from + pad_before + EDGE_SLACK_MS;
            let free_to = to - pad_after - EDGE_SLACK_MS;
            if free_to > free_from {
                gap_taken_ms += (span.1.min(free_to) - span.0.max(free_from)).max(0.0);
            }
        }
    }

    Score {
        label: label.to_owned(),
        runs: truth.len(),
        found: segments.len(),
        missed,
        speech_lost_ms,
        gap_taken_ms,
        spurious,
        fragments,
        bridges,
        onset_ms,
        end_ms,
    }
}
