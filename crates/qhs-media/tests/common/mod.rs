//! Shared helpers for `qhs-media` integration tests.
//!
//! Every file here is written by this module or, for the compressed
//! containers, generated once with an external `ffmpeg`. The engine under
//! test never calls FFmpeg unless a test explicitly passes
//! `ffmpeg_fallback: true`.
#![allow(dead_code)]

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// A uniquely named directory under the system temporary directory.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Creates the directory. `tag` must be a plain file-name fragment.
    pub fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("qhs-{tag}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    /// The path of the directory.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// The sample formats of the RIFF/WAVE `fmt ` chunk that matter here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WavFormat {
    /// Unsigned 8-bit PCM.
    U8,
    /// Signed 16-bit little-endian PCM.
    S16,
    /// Signed 24-bit little-endian PCM.
    S24,
    /// Signed 32-bit little-endian PCM.
    S32,
    /// 32-bit IEEE float.
    F32,
    /// 64-bit IEEE float.
    F64,
}

impl WavFormat {
    fn tag(self) -> u16 {
        if matches!(self, Self::F32 | Self::F64) {
            3 // IEEE float
        } else {
            1 // PCM
        }
    }

    fn bits(self) -> u16 {
        match self {
            Self::U8 => 8,
            Self::S16 => 16,
            Self::S24 => 24,
            Self::S32 => 32,
            Self::F32 => 32,
            Self::F64 => 64,
        }
    }

    fn encode(self, sample: f64, out: &mut Vec<u8>) {
        match self {
            Self::U8 => out.push(((sample * 128.0 + 128.0).round()).clamp(0.0, 255.0) as u8),
            Self::S16 => {
                let v = (sample * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::S24 => {
                let v = (sample * 8_388_608.0)
                    .round()
                    .clamp(-8_388_608.0, 8_388_607.0) as i32;
                out.extend_from_slice(&v.to_le_bytes()[..3]);
            }
            Self::S32 => {
                let v = (sample * 2_147_483_648.0)
                    .round()
                    .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::F32 => out.extend_from_slice(&(sample as f32).to_le_bytes()),
            Self::F64 => out.extend_from_slice(&sample.to_le_bytes()),
        }
    }
}

/// Writes a RIFF/WAVE file of interleaved samples in `-1.0..1.0`.
pub fn write_wav(path: &Path, sample_rate: u32, channels: u16, format: WavFormat, samples: &[f64]) {
    assert_eq!(samples.len() % usize::from(channels), 0, "partial frame");
    let mut body = Vec::with_capacity(samples.len() * 8);
    for &sample in samples {
        format.encode(sample, &mut body);
    }
    let block_align = u32::from(channels) * u32::from(format.bits()) / 8;
    let mut file = BufWriter::new(File::create(path).expect("create wav"));
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(36 + body.len() as u32).to_le_bytes())
        .unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&format.tag().to_le_bytes()).unwrap();
    file.write_all(&channels.to_le_bytes()).unwrap();
    file.write_all(&sample_rate.to_le_bytes()).unwrap();
    file.write_all(&(sample_rate * block_align).to_le_bytes())
        .unwrap();
    file.write_all(&(block_align as u16).to_le_bytes()).unwrap();
    file.write_all(&format.bits().to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&(body.len() as u32).to_le_bytes()).unwrap();
    file.write_all(&body).unwrap();
    file.flush().unwrap();
}

/// Writes a RIFF/WAVE file of 16-bit PCM samples, interleaved.
pub fn write_wav_s16(path: &Path, sample_rate: u32, channels: u16, samples: &[i16]) {
    let floats: Vec<f64> = samples.iter().map(|&s| f64::from(s) / 32_768.0).collect();
    write_wav(path, sample_rate, channels, WavFormat::S16, &floats);
}

/// A mono sine, `seconds` long, as samples in `-amp..amp`.
pub fn sine(sample_rate: u32, freq: f64, seconds: f64, amp: f64) -> Vec<f64> {
    let n = (seconds * f64::from(sample_rate)) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(sample_rate);
            amp * (std::f64::consts::TAU * freq * t).sin()
        })
        .collect()
}

/// A mono 16-bit sine.
pub fn sine_s16(sample_rate: u32, freq: f64, seconds: f64, amp: f64) -> Vec<i16> {
    sine(sample_rate, freq, seconds, amp)
        .iter()
        .map(|&s| (s * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16)
        .collect()
}

/// A stereo interleaved 16-bit sine, `0.5` amplitude in each channel.
pub fn sine_stereo_s16(sample_rate: u32, freq_l: f64, freq_r: f64, seconds: f64) -> Vec<i16> {
    let frames = (seconds * f64::from(sample_rate)) as usize;
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        let to_i16 = |f: f64| (0.5 * (std::f64::consts::TAU * f * t).sin() * 32_768.0) as i16;
        out.push(to_i16(freq_l));
        out.push(to_i16(freq_r));
    }
    out
}

/// Interleaves equal-length channel vectors into frames.
pub fn interleave(channels: &[&[f64]]) -> Vec<f64> {
    let frames = channels[0].len();
    assert!(
        channels.iter().all(|channel| channel.len() == frames),
        "every channel must have the same length"
    );
    let mut out = Vec::with_capacity(frames * channels.len());
    for frame in 0..frames {
        for channel in channels {
            out.push(channel[frame]);
        }
    }
    out
}

/// Reads a little-endian `f32le` file back as samples.
pub fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read pcm");
    assert_eq!(bytes.len() % 4, 0, "audio.f32 is a whole number of samples");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Rising zero crossings per second, a cheap frequency estimate.
pub fn rising_crossings_per_sec(samples: &[f32], sample_rate: u32) -> f64 {
    let crossings = samples
        .windows(2)
        .filter(|w| w[0] < 0.0 && w[1] >= 0.0)
        .count() as f64;
    crossings * f64::from(sample_rate) / samples.len() as f64
}

/// Peak absolute value.
pub fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
}

/// Amplitude of a pure tone, from its RMS over many periods.
///
/// The largest sample is not the amplitude of a tone unless a sample lands
/// on a crest.
pub fn amplitude(samples: &[f32]) -> f32 {
    let energy: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (2.0 * energy / samples.len() as f64).sqrt() as f32
}

/// Whether `ffmpeg` can be executed (fixture generation only).
pub fn has_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Whether `ffmpeg` has a given audio/video encoder compiled in.
pub fn has_encoder(name: &str) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .stderr(Stdio::null())
        .output()
        .is_ok_and(|out| {
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .any(|line| line.split_whitespace().nth(1) == Some(name))
        })
}

/// Tries to build a fixture: `ffmpeg -y <args> <out>`. `false` when this
/// FFmpeg build cannot produce it. For choosing between two fixtures.
pub fn ffmpeg_encodes(args: &[&str], out: &Path) -> bool {
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-nostdin")
        .arg("-loglevel")
        .arg("error")
        .args(args)
        .arg(out)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    matches!(status, Ok(status) if status.success())
}

/// Builds a fixture, or fails the test.
///
/// A fixture that cannot be built must fail the test that needs it. Skipping
/// the case instead would let a test pass without having checked anything,
/// which is how a broken fixture hides a broken engine.
pub fn encode(args: &[&str], out: &Path) {
    if ffmpeg_encodes(args, out) {
        return;
    }
    // Run it again with FFmpeg's own explanation kept, so the failure says
    // what was wrong with the fixture.
    let output = Command::new("ffmpeg")
        .arg("-y")
        .arg("-nostdin")
        .arg("-hide_banner")
        .args(args)
        .arg(out)
        .output()
        .expect("ffmpeg starts");
    panic!(
        "ffmpeg could not build the fixture `{}`: {}",
        out.display(),
        String::from_utf8_lossy(&output.stderr).trim()
    );
}

/// `true` when `ffmpeg` is installed. Prints a skip note and returns `false`
/// when it is not: the tests that need FFmpeg-built fixtures then skip, and
/// only the pure-Rust WAV tests run.
pub fn require_ffmpeg(test: &str) -> bool {
    if has_ffmpeg() {
        return true;
    }
    eprintln!("skipping {test}: ffmpeg is not on PATH, cannot build the fixture");
    false
}
