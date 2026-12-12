//! The long-stream fixture: 2.5 hours of H.264 video with a stereo AAC track
//! of synthesized speech over pink noise, laid out so where every word is
//! known (`plan/05`, Phase 2; `plan/06`, section 4).
//!
//! The file is a movie in miniature: 24 frames a second at 2 Mbit/s of
//! incompressible video, and a 48 kHz stereo AAC track at 128 kbit/s. Its
//! audio is a conversation a minute: ten turns of real synthesized speech
//! with known silences between them, over pink noise 30 dB down, and then
//! silence to the end of the minute.
//!
//! Building it takes minutes, so it is built once under the directory the
//! caller names and used from there. What it holds is fixed: the truth list
//! and the audio track come out the same at every build. The video bitstream
//! does not, because the noise is drawn by several threads, so the gate
//! checks what the movie weighs and never what its bits are.

use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use super::{Clip, Noise, NoiseSource, RATE, SPEECH_RMS, TempDir, clip, synthesize};

/// Length of the fixture, in seconds.
pub const SECONDS: u64 = 2 * 3600 + 1800;
/// One conversation a minute.
const BLOCK_SECONDS: u64 = 60;
/// Conversations in the whole program.
pub const MINUTES: u64 = SECONDS / BLOCK_SECONDS;
/// The least the movie can weigh. Its video at 2 Mbit/s and its audio at
/// 128 kbit/s come to 2.39 GB; the encoder may come in a little under that.
pub const BYTES_AT_LEAST: u64 = 2_200_000_000;
/// Silence before the first word of each conversation.
const BLOCK_LEAD: f64 = 0.5;
/// The least silence left after the last word of a conversation.
const BLOCK_TAIL: f64 = 0.5;
/// Silences between the turns of a conversation, in seconds. Two turns less
/// than 400 ms apart are one run of speech.
pub const GAPS: [f64; 9] = [0.15, 0.9, 0.25, 1.5, 0.6, 0.2, 2.0, 0.1, 1.2];
/// How far the pink noise is below the speech.
const NOISE_DB: f64 = 30.0;

/// Sentences of varied length. None contains a `'`, a `:` or a `\`, which
/// would need escaping on the way to the synthesizer.
const SENTENCES: [&str; 12] = [
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs.",
    "Sphinx of black quartz, judge my vow.",
    "How vexingly quick daft zebras jump!",
    "The five boxing wizards jump quickly.",
    "Bright vixens jump; dozy fowl quack.",
    "Jackdaws love my big sphinx of quartz.",
    "Serve the hot crepes to the young children.",
    "Never jump over a fence that is too high for you.",
    "A tidy sum.",
    "She sells sea shells by the sea shore every Saturday morning.",
    "The ship sailed on the calm sea until the sun went down.",
];

const VOICES: [&str; 3] = ["slt", "kal", "rms"];

/// A built fixture: the movie and where its speech is.
#[derive(Debug)]
pub struct Fixture {
    /// The movie: H.264 video and a stereo AAC track.
    pub mp4: PathBuf,
    /// Every run of speech in it, as `(start_ms, end_ms)` of the words.
    pub runs: Vec<(u64, u64)>,
}

/// An utterance of the program: clip `clip` begins at 16 kHz sample `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub clip: usize,
    pub start: usize,
}

/// Turns in one conversation.
const TURNS: usize = 10;

/// Lays the conversations out over the whole [`SECONDS`]: one a minute, each
/// starting half a second in and leaving half a second of silence before the
/// next. Clips and gaps cycle, so no two minutes are quite the same. A turn
/// that would not fit its minute is left for the next one, which it opens.
pub fn layout(clips: &[Clip]) -> Vec<Placed> {
    let samples = |seconds: f64| (seconds * f64::from(RATE)).round() as usize;
    let total = SECONDS as usize * RATE as usize;
    let (block, lead, tail) = (
        samples(BLOCK_SECONDS as f64),
        samples(BLOCK_LEAD),
        samples(BLOCK_TAIL),
    );
    let mut placed = Vec::new();
    let (mut next_clip, mut next_gap, mut turns) = (0usize, 0usize, 0usize);
    let mut at = lead;
    while at < total {
        let index = next_clip % clips.len();
        let block_end = (at / block + 1) * block;
        if turns == TURNS || at + clips[index].samples.len() + tail > block_end {
            // The conversation is over, full or out of room.
            at = block_end + lead;
            turns = 0;
            continue;
        }
        placed.push(Placed {
            clip: index,
            start: at,
        });
        at += clips[index].samples.len() + samples(GAPS[next_gap % GAPS.len()]);
        next_clip += 1;
        next_gap += 1;
        turns += 1;
    }
    placed
}

/// The runs of speech of a layout: turns under 400 ms apart are one run.
pub fn runs(placed: &[Placed], clips: &[Clip]) -> Vec<(u64, u64)> {
    let ms = |samples: usize| samples as f64 * 1000.0 / f64::from(RATE);
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (index, turn) in placed.iter().enumerate() {
        let end = turn.start + clips[turn.clip].samples.len();
        let previous_end = index
            .checked_sub(1)
            .map(|previous| placed[previous].start + clips[placed[previous].clip].samples.len());
        // A silence under 400 ms is a pause inside one run of speech.
        let joined = previous_end.is_some_and(|end| ms(turn.start) - ms(end) < 400.0);
        match (runs.last_mut(), joined) {
            (Some(last), true) => last.1 = ms(end).round() as u64,
            _ => runs.push((ms(turn.start).round() as u64, ms(end).round() as u64)),
        }
    }
    runs
}

/// The program as 16 kHz mono `f32le`, written to `out` a second at a time.
///
/// Every clip sits at its planned sample; pink noise at the chosen level is
/// under everything, everywhere, so the VAD's noise floor has something to
/// find from the first second to the last.
fn write_program(placed: &[Placed], clips: &[Clip], out: &mut impl Write) -> std::io::Result<()> {
    let total = SECONDS as usize * RATE as usize;
    // The level of the noise source, measured on its own first ten seconds.
    let mut probe = NoiseSource::new(Noise::Pink, 0x5EED_CAFE);
    let warm: Vec<f32> = (0..10 * RATE as usize).map(|_| probe.next()).collect();
    let variance = warm.iter().map(|x| x * x).sum::<f32>() / warm.len() as f32;
    let noise_rms = f64::from(SPEECH_RMS) * 10.0f64.powf(-NOISE_DB / 20.0);
    let gain = (noise_rms / f64::from(variance.sqrt())) as f32;
    let mut noise = NoiseSource::new(Noise::Pink, 0x5EED_CAFE);

    let mut next = 0usize;
    let mut chunk = vec![0u8; RATE as usize * 4];
    for from in (0..total).step_by(RATE as usize) {
        let count = (total - from).min(RATE as usize);
        for (offset, bytes) in chunk[..count * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let at = from + offset;
            // Turns come in order, so one cursor walks them.
            while let Some(turn) = placed.get(next)
                && at >= turn.start + clips[turn.clip].samples.len()
            {
                next += 1;
            }
            let speech = placed
                .get(next)
                .filter(|turn| at >= turn.start)
                .map_or(0.0, |turn| clips[turn.clip].samples[at - turn.start]);
            bytes.copy_from_slice(&(speech + noise.next() * gain).to_le_bytes());
        }
        out.write_all(&chunk[..count * 4])?;
    }
    Ok(())
}

/// Whether FFmpeg can encode H.264, which the fixture's video needs.
fn has_libx264() -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .is_ok_and(|output| String::from_utf8_lossy(&output.stdout).contains("libx264"))
}

/// Builds the fixture in `dir`: the movie, then the list of where its speech is.
///
/// The movie is written under a partial name and renamed once it is complete,
/// and the speech is written down before that, so a build that is killed
/// leaves nothing a later run would take for a finished fixture.
fn build(dir: &Path) -> Fixture {
    assert!(
        super::speech_synthesizer(),
        "the long fixture needs ffmpeg with its flite filter to synthesize its speech"
    );
    let work = TempDir::new("long-corpus");
    let clips: Vec<Clip> = VOICES
        .iter()
        .flat_map(|voice| {
            SENTENCES
                .iter()
                .map(|text| clip(&synthesize(&work, text, voice), text))
                .collect::<Vec<_>>()
        })
        .collect();
    let placed = layout(&clips);
    let runs = runs(&placed, &clips);

    let mp4 = dir.join("twoh30_av.mp4");
    let partial = dir.join("twoh30_av.part.mp4");
    let truth = dir.join("twoh30_av.truth");
    let mut truth_text = format!("qhsub-long-truth 1\nseconds {SECONDS}\n");
    for (start, end) in &runs {
        truth_text.push_str(&format!("run {start} {end}\n"));
    }

    // Incompressible video: random luma, upscaled in blocks, which holds the
    // encoder at its rate the way real footage does.
    let video = format!(
        "nullsrc=s=80x45:r=24:d={SECONDS},geq=random(1)*255:128:128,\
         scale=320x180:flags=neighbor"
    );
    let mut ffmpeg = Command::new("ffmpeg");
    ffmpeg
        .args([
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-stats",
        ])
        .args(["-f", "lavfi", "-i", &video])
        .args(["-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "pipe:0"])
        .args(["-map", "0:v:0", "-map", "1:a:0"])
        .args(["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]);
    if has_libx264() {
        ffmpeg.args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-b:v",
            "2000k",
            "-maxrate",
            "2200k",
            "-bufsize",
            "4000k",
            "-pix_fmt",
            "yuv420p",
        ]);
    } else {
        // No H.264 encoder in this FFmpeg. MPEG-4 part 2 is always built in,
        // and a demuxer skips either the same way.
        ffmpeg.args(["-c:v", "mpeg4", "-b:v", "2000k"]);
    }
    // The output goes last. An option after it belongs to an output that is
    // not there, and is dropped without a word at this log level: the video
    // would be encoded by the defaults instead.
    ffmpeg.arg(&partial);
    ffmpeg.stdin(Stdio::piped()).stderr(Stdio::inherit());
    let mut child = ffmpeg.spawn().expect("ffmpeg starts");
    let mut stdin = child
        .stdin
        .take()
        .expect("ffmpeg reads the program from a pipe");
    let written = write_program(
        &placed,
        &clips,
        &mut BufWriter::with_capacity(1 << 20, &mut stdin),
    );
    drop(stdin);
    let status = child.wait().expect("ffmpeg is waited for");
    written.expect("ffmpeg took the whole program");
    assert!(
        status.success(),
        "ffmpeg could not build the long fixture: {status}"
    );
    fs::write(&truth, truth_text).expect("write the truth list");
    fs::rename(&partial, &mp4).expect("publish the fixture");

    Fixture { mp4, runs }
}

/// The fixture in `dir`, built there first if it is not there yet.
pub fn ensure(dir: &Path) -> Fixture {
    fs::create_dir_all(dir).expect("create the fixture directory");
    let mp4 = dir.join("twoh30_av.mp4");
    let truth = dir.join("twoh30_av.truth");
    if mp4.is_file() && truth.is_file() {
        let text = fs::read_to_string(&truth).expect("read the truth list");
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some("qhsub-long-truth 1"),
            "unknown truth file"
        );
        let runs = lines
            .filter_map(|line| {
                let mut fields = line.split_whitespace();
                match (fields.next(), fields.next(), fields.next(), fields.next()) {
                    (Some("run"), Some(start), Some(end), None) => {
                        Some((start.parse().expect("ms"), end.parse().expect("ms")))
                    }
                    _ => None,
                }
            })
            .collect();
        return Fixture { mp4, runs };
    }
    // A build that was killed left a partial movie behind; it is not reused.
    let _ = fs::remove_file(dir.join("twoh30_av.part.mp4"));
    build(dir)
}
