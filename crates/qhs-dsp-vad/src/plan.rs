//! Turns VAD hops into `SpeechSegment`s and checkpoints the plan into
//! `wal.jsonl` (`plan/03`, section 2).
//!
//! From the VAD's per-hop flags the builder:
//!
//! 1. removes isolated flickers;
//! 2. joins bursts that are less than 400 ms apart, which bridges the
//!    dropouts inside a word, then drops what is still too short to be one;
//! 3. pads each run with 200 ms before and 300 ms after, where a run's
//!    trailing padding never eats into the next run's leading padding;
//! 4. cuts anything longer than 28 s at the quietest point between 20 s and
//!    28 s in, so every chunk fits Whisper's 30 s window with the cut in a
//!    pause rather than inside a word.
//!
//! The VAD runs on the high-passed audio. The AGC is for the decoder (see
//! [`crate::filter::Conditioner`]): the VAD's decisions are all relative to
//! an adaptive noise floor, so it needs no help with level, and a
//! time-varying gain can only blur its picture.

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use qhs_core::{
    contracts::SpeechSegment,
    error::{Error, Result},
    wal::{WalRecord, WalState, WalWriter},
};

use crate::{
    filter::Biquad,
    vad::{HOP, SAMPLE_RATE, Vad},
};

/// Milliseconds in one VAD hop.
const MS_PER_HOP: u64 = (HOP as u64 * 1_000) / SAMPLE_RATE as u64;

/// Tuning of the splitter. The defaults are the numbers of `plan/03`,
/// section 2. Every duration is rounded down to a whole 10 ms hop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VadConfig {
    /// Silence added before every run of speech.
    pub pre_pad_ms: u64,
    /// Silence added after every run of speech. It yields, where the next
    /// run begins, to that run's leading padding.
    pub post_pad_ms: u64,
    /// Runs of speech less than this far apart are one segment.
    pub merge_gap_ms: u64,
    /// A segment longer than this is cut at a valley.
    pub max_chunk_ms: u64,
    /// Earliest cut of an over-long segment, measured from its start.
    pub valley_lo_ms: u64,
    /// Latest cut of an over-long segment, measured from its start.
    pub valley_hi_ms: u64,
    /// A burst of detected speech shorter than this is a click, not a word.
    pub min_burst_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            pre_pad_ms: 200,
            post_pad_ms: 300,
            merge_gap_ms: 400,
            max_chunk_ms: 28_000,
            valley_lo_ms: 20_000,
            valley_hi_ms: 28_000,
            min_burst_ms: 100,
        }
    }
}

/// Rounds a duration in milliseconds down to a whole number of hops.
fn hops(ms: u64) -> usize {
    (ms / MS_PER_HOP) as usize
}

/// Samples of `16 kHz` audio read from a file at a time: one second.
const READ_SAMPLES: usize = SAMPLE_RATE as usize;

/// Builds the VAD plan from a finished `16 kHz` mono `f32le` file.
///
/// The file is streamed a second at a time, so a 2.5-hour movie never loads
/// its audio into the heap. The plan itself is four bytes per hop for the
/// energy and one for the flag.
pub fn plan_from_pcm_file(path: &Path, config: &VadConfig) -> Result<Vec<SpeechSegment>> {
    let file = File::open(path)
        .map_err(|source| Error::file_io("cannot open the decoded PCM", path, source))?;
    let bytes = file
        .metadata()
        .map_err(|source| Error::file_io("cannot size the decoded PCM", path, source))?
        .len();
    let expected_frames = (bytes / 4 / HOP as u64) as usize;
    let mut scorer = Scorer::new(expected_frames + 1);
    let mut reader = BufReader::with_capacity(READ_SAMPLES * 4, file);
    let mut chunk: Vec<f32> = Vec::with_capacity(READ_SAMPLES);
    let mut bytes: Vec<u8> = Vec::with_capacity(READ_SAMPLES * 4);
    loop {
        read_f32_chunk(&mut reader, path, &mut bytes, &mut chunk, READ_SAMPLES)?;
        if chunk.is_empty() {
            break;
        }
        scorer.push(&mut chunk);
    }
    let (vad, total) = scorer.finish();
    Ok(build_segments(&vad, total, config))
}

/// Builds the VAD plan from a in-memory `16 kHz` mono buffer, streaming
/// in 1-second chunks to avoid cloning the full input buffer.
pub fn plan_from_samples(pcm: &[f32], config: &VadConfig) -> Vec<SpeechSegment> {
    let mut scorer = Scorer::new(pcm.len() / HOP + 1);
    let mut chunk = Vec::with_capacity(READ_SAMPLES);
    for slice in pcm.chunks(READ_SAMPLES) {
        chunk.clear();
        chunk.extend_from_slice(slice);
        scorer.push(&mut chunk);
    }
    let (vad, total) = scorer.finish();
    build_segments(&vad, total, config)
}

/// Plans, and writes (or reuses) the `vad_plan` checkpoint of a job.
///
/// When `resume` is set and the log already holds a plan, that plan is
/// returned without scoring the audio again.
pub fn plan_job(
    pcm_path: &Path,
    wal_path: &Path,
    resume: bool,
    config: &VadConfig,
) -> Result<Vec<SpeechSegment>> {
    if resume && let Some(segments) = WalState::load(wal_path)?.vad_plan {
        return Ok(segments);
    }
    let segments = plan_from_pcm_file(pcm_path, config)?;
    let mut wal = if resume {
        WalWriter::resume(wal_path)?
    } else {
        WalWriter::restart(wal_path)?
    };
    wal.append(&WalRecord::VadPlan {
        segments: segments.clone(),
    })?;
    Ok(segments)
}

/// High-pass filters and scores a stream of `16 kHz` mono samples.
struct Scorer {
    hpf: Biquad,
    vad: Vad,
    /// Samples of the hop still being filled, fewer than [`HOP`].
    carry: Vec<f32>,
    samples: usize,
}

impl Scorer {
    fn new(frames: usize) -> Self {
        Self {
            hpf: Biquad::hpf_80hz_16k(),
            vad: Vad::with_capacity(frames),
            carry: Vec::with_capacity(HOP),
            samples: 0,
        }
    }

    /// Feeds more samples. They are high-pass filtered in place.
    fn push(&mut self, samples: &mut [f32]) {
        self.hpf.process(samples);
        self.samples += samples.len();
        let mut rest: &mut [f32] = samples;
        if !self.carry.is_empty() {
            let need = HOP - self.carry.len();
            let take = need.min(rest.len());
            let (head, tail) = rest.split_at_mut(take);
            self.carry.extend_from_slice(head);
            rest = tail;
            if self.carry.len() < HOP {
                // Still short of a hop; the caller's whole buffer was used.
                debug_assert!(rest.is_empty());
                return;
            }
            let hop = std::mem::take(&mut self.carry);
            self.vad.push(&hop);
        }
        let whole = rest.len() / HOP * HOP;
        let (body, tail) = rest.split_at(whole);
        for hop in body.as_chunks::<HOP>().0 {
            self.vad.push(hop);
        }
        self.carry.extend_from_slice(tail);
    }

    /// Scores the final partial hop, padded with silence, so the last word
    /// is not lost.
    fn finish(mut self) -> (Vad, usize) {
        if !self.carry.is_empty() {
            self.carry.resize(HOP, 0.0);
            self.vad.push(&self.carry);
        }
        (self.vad, self.samples)
    }
}

/// Reads up to `max` `f32le` samples into `out`, which is replaced.
///
/// `bytes` is scratch space reused from one call to the next. A file that
/// ends in the middle of a sample loses that fragment.
fn read_f32_chunk(
    reader: &mut impl Read,
    path: &Path,
    bytes: &mut Vec<u8>,
    out: &mut Vec<f32>,
    max: usize,
) -> Result<()> {
    bytes.clear();
    bytes.resize(max * 4, 0);
    let mut filled = 0usize;
    while filled < bytes.len() {
        let n = reader
            .read(&mut bytes[filled..])
            .map_err(|source| Error::file_io("cannot read the decoded PCM", path, source))?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    bytes.truncate(filled - filled % 4);
    out.clear();
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|le| f32::from_le_bytes(*le)),
    );
    Ok(())
}

/// Converts VAD hops into padded, merged, valley-split [`SpeechSegment`]s.
fn build_segments(vad: &Vad, total_samples: usize, config: &VadConfig) -> Vec<SpeechSegment> {
    let flags = majority5(vad.speech());
    let total_frames = flags.len();

    // 1. Flickers are gone.
    let runs = boolean_runs(&flags);

    // 2. Bursts less than `merge_gap` apart are one run. That bridges the
    //    dropouts inside a word, where a soft phoneme dipped under the
    //    threshold for a few hops. A faint last syllable after such a dip is
    //    a burst too, and only once it has been joined to the word can what
    //    stands alone be told from it.
    let mut runs = merge_runs(runs, hops(config.merge_gap_ms));

    // 3. What is still too short to be a word is a click.
    let min_burst = hops(config.min_burst_ms).max(1);
    runs.retain(|&(start, end)| end - start >= min_burst);

    // 4. Padding, with trailing padding yielding to the next leading one.
    let pre = hops(config.pre_pad_ms);
    let post = hops(config.post_pad_ms);
    let mut padded: Vec<(usize, usize)> = runs
        .iter()
        .map(|&(start, end)| (start.saturating_sub(pre), (end + post).min(total_frames)))
        .collect();
    for index in 0..padded.len().saturating_sub(1) {
        let next_start = padded[index + 1].0;
        if padded[index].1 > next_start {
            padded[index].1 = next_start;
        }
    }

    // 5. Over-long segments are cut at a valley.
    let energy = vad.energy();
    let max_chunk = hops(config.max_chunk_ms).max(1);
    let valley_lo = hops(config.valley_lo_ms).min(max_chunk);
    let valley_hi = hops(config.valley_hi_ms).clamp(valley_lo, max_chunk);
    let mut pieces: Vec<(usize, usize)> = Vec::with_capacity(padded.len());
    for &(start, end) in &padded {
        split_at_valleys(
            energy,
            start,
            end,
            max_chunk,
            valley_lo,
            valley_hi,
            &mut pieces,
        );
    }

    let duration_ms = total_samples as u64 * 1_000 / u64::from(SAMPLE_RATE);
    let mut segments = Vec::with_capacity(pieces.len());
    for &(start, end) in &pieces {
        let start_ms = start as u64 * MS_PER_HOP;
        let end_ms = (end as u64 * MS_PER_HOP).min(duration_ms);
        let pcm_start = (start * HOP).min(total_samples);
        let pcm_end = (end * HOP).min(total_samples);
        // Nothing is left of a segment that only reached into the final,
        // zero-padded hop.
        if end_ms <= start_ms || pcm_end <= pcm_start {
            continue;
        }
        segments.push(SpeechSegment {
            id: 0,
            start_ms,
            end_ms,
            pcm_range: (pcm_start, pcm_end),
        });
    }
    for (id, segment) in segments.iter_mut().enumerate() {
        segment.id = u32::try_from(id).expect("fewer than 2^32 segments");
    }
    segments
}

/// Vote over the 5 hops around each one: a hit needs three of them. A lone
/// hit, or a run of one or two hops, is noise and goes; a lone dropout
/// inside speech is bridged. Beyond the start and the end of the stream
/// there is silence, so the same three of five are needed at the edges.
fn majority5(flags: &[bool]) -> Vec<bool> {
    flags
        .iter()
        .enumerate()
        .map(|(i, _)| {
            (i.saturating_sub(2)..=(i + 2).min(flags.len() - 1))
                .filter(|&j| flags[j])
                .count()
                >= 3
        })
        .collect()
}

/// Half-open `[start, end)` ranges of hops where the flag is set.
fn boolean_runs(flags: &[bool]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &on) in flags.iter().enumerate() {
        if on && start.is_none() {
            start = Some(i);
        } else if !on && let Some(from) = start.take() {
            runs.push((from, i));
        }
    }
    if let Some(from) = start {
        runs.push((from, flags.len()));
    }
    runs
}

/// Joins runs that are at most `max_gap` apart, repeatedly: three bursts
/// 300 ms apart are one run even though the first and third are 600 ms apart.
fn merge_runs(runs: Vec<(usize, usize)>, max_gap: usize) -> Vec<(usize, usize)> {
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (start, end) in runs {
        match merged.last_mut() {
            Some(last) if start.saturating_sub(last.1) <= max_gap => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

/// Cuts `[start, end)` at the lowest smoothed-energy hop in the window
/// `search_from ..= search_to` hops after `start`, until every piece is at
/// most `max` long. The pieces come out in time order, each starting where
/// the one before it ended.
///
/// Every piece but the last is between `search_from` and `max` long: the
/// first cut lands in the window, and what follows is cut again from its own
/// start.
fn split_at_valleys(
    energy: &[f32],
    mut start: usize,
    end: usize,
    max: usize,
    search_from: usize,
    search_to: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let max = max.max(1);
    while end > start {
        if end - start <= max {
            out.push((start, end));
            break;
        }
        // The window never reaches past the limit, so a cut always leaves the
        // piece before it within the limit.
        let lo = (start + search_from).min(end.saturating_sub(1));
        let hi = (start + search_to).min(start + max).min(end);
        let cut = if lo < hi {
            smoothed_argmin(energy, lo, hi, hops(100))
        } else {
            // No window to look in; the cut goes where the limit is.
            start + max
        };
        // Always advance by at least 1 hop so the loop strictly terminates.
        let cut = cut.clamp(start + 1, end - 1);
        out.push((start, cut));
        start = cut;
    }
}

/// Index of the lowest mean of `energy` over a `radius`-wide window on each
/// side, in `[lo, hi)`.
fn smoothed_argmin(energy: &[f32], lo: usize, hi: usize, radius: usize) -> usize {
    (lo..hi)
        .min_by(|&a, &b| {
            let mean = |i: usize| {
                let from = i.saturating_sub(radius);
                let to = (i + radius + 1).min(energy.len());
                let sum: f32 = energy[from..to].iter().sum();
                sum / (to - from) as f32
            };
            mean(a).total_cmp(&mean(b)).then(a.cmp(&b))
        })
        .unwrap_or(lo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Speech-shaped: three harmonics that rise and fall at a syllabic rate.
    /// Its RMS, over any stretch of a second or more, is [`SPEECH_RMS`].
    fn speech(t: f64) -> f32 {
        let syllable = 0.5 + 0.5 * (2.0 * PI * 4.0 * t).sin();
        let tone = (2.0 * PI * 180.0 * t).sin()
            + 0.5 * (2.0 * PI * 540.0 * t).sin()
            + 0.25 * (2.0 * PI * 1080.0 * t).sin();
        (SYLLABLE * syllable * tone) as f32
    }

    /// The RMS of [`speech`], which the noise levels are set against.
    const SPEECH_RMS: f32 = 0.05;
    /// What multiplies the tone inside [`speech`] to give it that RMS: the
    /// tone's mean square is (1 + 1/4 + 1/16) / 2 and the envelope's is 3/8.
    const SYLLABLE: f64 = 0.100_791;

    /// Deterministic white noise.
    struct Hiss(u64);

    impl Hiss {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        /// White noise of a given RMS.
        fn rms(&mut self, rms: f32) -> f32 {
            // Uniform in -1..1 has an RMS of 1 / sqrt(3).
            self.next() * rms * 3.0f64.sqrt() as f32
        }
    }

    /// What is under everything, everywhere in the timeline.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Bed {
        /// Digital silence.
        Silence,
        /// White noise 20 dB below the speech.
        Noise20,
        /// White noise 10 dB below the speech.
        Noise10,
    }

    impl Bed {
        fn noise_rms(self) -> f32 {
            // How far the bed is below the speech, in decibels.
            let down_db = match self {
                Self::Silence => return 0.0,
                Self::Noise20 => 20.0,
                Self::Noise10 => 10.0,
            };
            SPEECH_RMS / 10.0f64.powf(down_db / 20.0) as f32
        }
    }

    /// Lays out a timeline from `(seconds, is_speech)` parts over `bed`, and
    /// returns its samples with where the speech is: `[start, end)` in
    /// seconds, one run per stretch of consecutive speech parts.
    fn timeline(bed: Bed, parts: &[(f64, bool)]) -> (Vec<f32>, Vec<(f64, f64)>) {
        let mut samples = Vec::new();
        let mut runs: Vec<(f64, f64)> = Vec::new();
        let mut hiss = Hiss(0x51ED_270B);
        let noise = bed.noise_rms();
        let mut t = 0.0;
        for &(seconds, is_speech) in parts {
            let count = (seconds * 16_000.0).round() as usize;
            let from = t;
            for i in 0..count {
                let here = t + i as f64 / 16_000.0;
                let sample = hiss.rms(noise);
                samples.push(if is_speech {
                    speech(here) + sample
                } else {
                    sample
                });
            }
            t += seconds;
            match runs.last_mut() {
                Some(last) if is_speech && (last.1 - from).abs() < 1e-9 => last.1 = t,
                _ if is_speech => runs.push((from, t)),
                _ => {}
            }
        }
        (samples, runs)
    }

    fn plan(bed: Bed, parts: &[(f64, bool)]) -> Vec<SpeechSegment> {
        plan_from_samples(&timeline(bed, parts).0, &VadConfig::default())
    }

    /// A part that is speech, and one that is not.
    const fn s(seconds: f64) -> (f64, bool) {
        (seconds, true)
    }
    const fn gap(seconds: f64) -> (f64, bool) {
        (seconds, false)
    }

    const CLEAN: Bed = Bed::Silence;
    const NOISY: Bed = Bed::Noise20;
    const LOUD_NOISE: Bed = Bed::Noise10;

    /// That [`speech`] really has the RMS the noise levels are set against.
    #[test]
    fn the_speech_fixture_has_the_level_it_claims() {
        let ten_seconds: Vec<f32> = (0..160_000).map(|i| speech(i as f64 / 16_000.0)).collect();
        let rms = (ten_seconds.iter().map(|x| x * x).sum::<f32>() / 160_000.0).sqrt();
        assert!((rms - SPEECH_RMS).abs() < 0.002, "speech RMS {rms}");
        // And the noise generator is white at the RMS asked for.
        let mut hiss = Hiss(7);
        let noise: Vec<f32> = (0..160_000).map(|_| hiss.rms(0.005)).collect();
        let rms = (noise.iter().map(|x| x * x).sum::<f32>() / 160_000.0).sqrt();
        assert!((rms - 0.005).abs() < 0.0002, "noise RMS {rms}");
    }

    /// How far from where a run of speech starts and ends its segment's
    /// padded edges may be, over digital silence.
    ///
    /// A start is exact to the hop. An end is up to three hops late: the hop
    /// after the last one still has the word in its 25 ms window, and the
    /// high-pass filter rings on for one or two more before it has faded
    /// under the gate.
    const CLEAN_EDGE_MS: f64 = 40.0;

    /// Asserts that `segment` is the run of speech `[start, end]` with the
    /// configured padding, its edges within the given distances in ms.
    #[track_caller]
    fn assert_padded(segment: &SpeechSegment, start: f64, end: f64, tolerance_ms: f64) {
        let config = VadConfig::default();
        let wanted_start = ((start * 1000.0 - config.pre_pad_ms as f64).max(0.0)).round();
        let wanted_end = (end * 1000.0 + config.post_pad_ms as f64).round();
        assert!(
            (segment.start_ms as f64 - wanted_start).abs() <= tolerance_ms,
            "start {} ms, wanted {wanted_start}",
            segment.start_ms
        );
        assert!(
            (segment.end_ms as f64 - wanted_end).abs() <= tolerance_ms,
            "end {} ms, wanted {wanted_end}",
            segment.end_ms
        );
    }

    #[test]
    fn the_fixture_reports_where_it_put_the_speech() {
        let (_, runs) = timeline(
            CLEAN,
            &[
                gap(1.0),
                s(2.0),
                gap(0.6),
                s(1.5),
                gap(1.0),
                s(2.0),
                gap(0.5),
            ],
        );
        assert_eq!(runs, vec![(1.0, 3.0), (3.6, 5.1), (6.1, 8.1)]);
        // Consecutive speech parts are one run.
        let (_, runs) = timeline(CLEAN, &[s(1.0), s(2.0), gap(1.0), s(1.0)]);
        assert_eq!(runs, vec![(0.0, 3.0), (4.0, 5.0)]);
    }

    #[test]
    fn three_utterances_become_three_segments() {
        // 1 s silence, 2 s speech, 0.6 s silence, 1.5 s speech, 1 s silence,
        // 2 s speech, 0.5 s silence.
        let parts = [
            gap(1.0),
            s(2.0),
            gap(0.6),
            s(1.5),
            gap(1.0),
            s(2.0),
            gap(0.5),
        ];
        let (_, runs) = timeline(CLEAN, &parts);
        let segments = plan(CLEAN, &parts);
        assert_eq!(segments.len(), 3, "{segments:#?}");
        for (segment, &(start, end)) in segments.iter().zip(&runs) {
            assert_padded(segment, start, end, CLEAN_EDGE_MS);
        }
        for pair in segments.windows(2) {
            assert!(pair[0].end_ms <= pair[1].start_ms, "{pair:?}");
            assert_eq!(pair[1].id, pair[0].id + 1);
        }
        for segment in &segments {
            // 16 samples to the millisecond.
            assert_eq!(segment.pcm_range.0, segment.start_ms as usize * 16);
            assert_eq!(segment.pcm_range.1, segment.end_ms as usize * 16);
        }
    }

    #[test]
    fn bursts_less_than_400ms_apart_are_one_segment() {
        // Three bursts, each 300 ms from the next: the first and third are
        // 1.4 s apart and still one segment.
        let parts = [
            gap(1.0),
            s(1.0),
            gap(0.3),
            s(1.0),
            gap(0.3),
            s(1.0),
            gap(1.0),
        ];
        let segments = plan(CLEAN, &parts);
        assert_eq!(segments.len(), 1, "{segments:#?}");
        assert_padded(&segments[0], 1.0, 4.6, CLEAN_EDGE_MS);
    }

    #[test]
    fn a_faint_last_syllable_after_a_dip_is_part_of_its_word() {
        // Speech, a 60 ms dip inside the word, then a 50 ms final syllable.
        // The syllable is too short to be a word on its own; it must not be
        // dropped as a click before it has been joined to the word.
        let parts = [gap(0.5), s(1.0), gap(0.06), s(0.05), gap(1.0)];
        let segments = plan(CLEAN, &parts);
        assert_eq!(segments.len(), 1, "{segments:#?}");
        // One run from 0.5 s to the end of the syllable at 1.61 s.
        assert_padded(&segments[0], 0.5, 1.61, CLEAN_EDGE_MS);
    }

    #[test]
    fn bursts_half_a_second_apart_or_more_stay_apart_and_never_overlap() {
        for gap_s in [0.5, 0.6, 0.9, 1.5] {
            let parts = [gap(1.0), s(1.0), gap(gap_s), s(1.0), gap(1.0)];
            let segments = plan(CLEAN, &parts);
            assert_eq!(segments.len(), 2, "gap {gap_s} s: {segments:#?}");
            let (first, second) = (&segments[0], &segments[1]);
            assert!(
                first.end_ms <= second.start_ms,
                "gap {gap_s} s: {first:?} {second:?}"
            );
            // The second keeps its whole 200 ms of leading padding.
            assert_padded(second, 2.0 + gap_s, 3.0 + gap_s, CLEAN_EDGE_MS);
            // The first keeps its leading padding, and as much of its
            // trailing 300 ms as the gap leaves after the next one's 200 ms.
            let room = (gap_s * 1000.0 - 200.0).min(300.0);
            assert_padded(first, 1.0, 2.0, CLEAN_EDGE_MS + (300.0 - room).max(0.0));
        }
    }

    #[test]
    fn a_gap_of_exactly_400ms_is_on_the_line() {
        // Detection sees a gap from the last hop whose window touches the
        // word before it to the hop the next word starts in. A gap of
        // 400 ms therefore reads as about 390 ms, which merges. Around the
        // line the outcome is not promised either way; this test records
        // which side it lands on.
        let parts = [gap(1.0), s(1.0), gap(0.4), s(1.0), gap(1.0)];
        let segments = plan(CLEAN, &parts);
        assert_eq!(segments.len(), 1, "{segments:#?}");
        assert_padded(&segments[0], 1.0, 3.4, CLEAN_EDGE_MS);
    }

    #[test]
    fn a_click_is_not_a_segment_but_a_short_word_is() {
        // Detection runs 10 to 30 ms past a burst, and 100 ms of detected
        // speech is a word: so anything up to about 70 ms is a click.
        for burst in [0.01, 0.05] {
            assert!(
                plan(CLEAN, &[gap(1.0), s(burst), gap(1.0)]).is_empty(),
                "a {burst} s burst became a segment"
            );
        }
        let segments = plan(CLEAN, &[gap(1.0), s(0.1), gap(1.0)]);
        assert_eq!(segments.len(), 1, "{segments:#?}");
        assert_padded(&segments[0], 1.0, 1.1, CLEAN_EDGE_MS);
        let segments = plan(CLEAN, &[gap(1.0), s(0.25), gap(1.0)]);
        assert_eq!(segments.len(), 1, "{segments:#?}");
        assert_padded(&segments[0], 1.0, 1.25, CLEAN_EDGE_MS);
    }

    #[test]
    fn silence_and_noise_alone_are_not_speech() {
        assert!(plan(CLEAN, &[gap(3.0)]).is_empty());
        assert!(plan(NOISY, &[gap(3.0)]).is_empty());
        assert!(plan(LOUD_NOISE, &[gap(3.0)]).is_empty());
    }

    #[test]
    fn speech_over_noise_is_one_segment_and_the_noise_around_it_is_not() {
        // A second of noise, two of speech, a second of noise.
        for bed in [NOISY, LOUD_NOISE] {
            let parts = [gap(1.0), s(2.0), gap(1.0)];
            let segments = plan(bed, &parts);
            assert_eq!(segments.len(), 1, "{bed:?}: {segments:#?}");
            // The first and the last syllable fade into the noise and fall
            // below the threshold before they have quite come and gone, so
            // both edges are allowed further than over silence.
            let tolerance = if bed == NOISY { 100.0 } else { 150.0 };
            assert_padded(&segments[0], 1.0, 3.0, tolerance);
        }
    }

    #[test]
    fn a_long_run_is_cut_at_its_quietest_point_between_20_and_28_seconds() {
        // 35 s of unbroken speech, then silence.
        let segments = plan(CLEAN, &[s(35.0), gap(1.0)]);
        assert!(segments.len() >= 2, "{} segments", segments.len());
        assert_eq!(segments[0].start_ms, 0, "the run begins at time zero");
        for segment in &segments {
            assert!(
                segment.end_ms - segment.start_ms <= 28_000,
                "segment {} is {} ms long",
                segment.id,
                segment.end_ms - segment.start_ms
            );
        }
        let cut = segments[0].end_ms;
        assert!((20_000..=28_000).contains(&cut), "first cut at {cut} ms");
        // The pieces cover the whole run with no hole and no overlap, and
        // the last one ends with the speech.
        assert_eq!(segments[0].end_ms, segments[1].start_ms);
        let last_end = segments.last().unwrap().end_ms;
        assert!(
            (last_end as i64 - 35_300).abs() <= 40,
            "last piece ends at {last_end}"
        );
    }

    #[test]
    fn a_long_run_is_cut_in_a_pause_not_inside_a_word() {
        // Nine sentences of 4.7 s with 0.3 s pauses between them: the pauses
        // run from 4.7, 9.7, 14.7 and so on up to 39.7 s.
        let mut parts = Vec::new();
        for _ in 0..8 {
            parts.push(s(4.7));
            parts.push(gap(0.3));
        }
        parts.push(s(4.0));
        parts.push(gap(1.0));
        let (samples, runs) = timeline(CLEAN, &parts);
        let segments = plan_from_samples(&samples, &VadConfig::default());
        assert!(segments.len() >= 2, "{} segments", segments.len());

        let pauses: Vec<(f64, f64)> = runs.windows(2).map(|w| (w[0].1, w[1].0)).collect();
        assert_eq!(pauses.len(), 8);
        for pair in segments.windows(2) {
            let cut_ms = pair[0].end_ms;
            assert_eq!(
                pair[0].end_ms, pair[1].start_ms,
                "pieces neither overlap nor leave a hole"
            );
            let in_a_pause = pauses.iter().any(|&(from, to)| {
                cut_ms > (from * 1000.0) as u64 && cut_ms < (to * 1000.0) as u64
            });
            assert!(
                in_a_pause,
                "cut at {cut_ms} ms is inside a word; pauses at {pauses:?}"
            );
            assert!((20_000..=28_000).contains(&cut_ms), "cut at {cut_ms} ms");
        }
        // No word is lost: every instant of speech is inside a segment.
        for &(from, to) in &runs {
            let mut at = from;
            while at < to {
                let at_ms = (at * 1000.0) as u64;
                assert!(
                    segments
                        .iter()
                        .any(|g| g.start_ms <= at_ms && at_ms <= g.end_ms),
                    "speech at {at_ms} ms is in no segment"
                );
                at += 0.2;
            }
        }
        let last_end = segments.last().unwrap().end_ms;
        assert!(
            (last_end as i64 - 44_300).abs() <= 40,
            "last piece ends at {last_end}"
        );
    }

    #[test]
    fn segments_end_with_the_audio() {
        // Speech that runs right up to the last sample.
        let segments = plan(CLEAN, &[gap(1.0), s(1.0)]);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].end_ms, 2_000);
        assert_eq!(segments[0].pcm_range.1, 32_000);
        // A whole number of hops plus a partial one: the length is exact.
        let samples: Vec<f32> = (0..16_161).map(|i| speech(i as f64 / 16_000.0)).collect();
        let segments = plan_from_samples(&samples, &VadConfig::default());
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].end_ms, 1_010);
        assert_eq!(segments[0].pcm_range.1, 16_161);
        assert!(plan_from_samples(&[], &VadConfig::default()).is_empty());
    }

    #[test]
    fn feeding_the_audio_in_pieces_of_any_size_changes_nothing() {
        // The scorer carries a partial hop from one call to the next.
        let whole = timeline(CLEAN, &[gap(0.3), s(0.5), gap(0.2), s(0.4), gap(0.3)]).0;
        let mut scorer = Scorer::new(0);
        for chunk in whole.chunks(7) {
            scorer.push(&mut chunk.to_vec());
        }
        let (vad, total) = scorer.finish();
        assert_eq!(total, whole.len());
        let in_pieces = build_segments(&vad, total, &VadConfig::default());
        assert_eq!(in_pieces, plan_from_samples(&whole, &VadConfig::default()));
        assert_eq!(in_pieces.len(), 1, "{in_pieces:#?}");
        assert_padded(&in_pieces[0], 0.3, 1.4, CLEAN_EDGE_MS);
    }

    #[test]
    fn a_plan_survives_a_file_and_the_checkpoint() {
        let parts = [gap(0.5), s(1.0), gap(0.8), s(1.2), gap(0.5)];
        let (samples, _) = timeline(CLEAN, &parts);
        let dir = TempDir::new("plan-file");
        let pcm = dir.0.join("audio.f32");
        let mut bytes = Vec::new();
        for sample in &samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(&pcm, &bytes).unwrap();
        let from_file = plan_from_pcm_file(&pcm, &VadConfig::default()).unwrap();
        assert_eq!(
            from_file,
            plan_from_samples(&samples, &VadConfig::default())
        );

        let wal = dir.0.join("wal.jsonl");
        let first = plan_job(&pcm, &wal, false, &VadConfig::default()).unwrap();
        assert_eq!(first, from_file);
        assert_eq!(WalState::load(&wal).unwrap().vad_plan, Some(first.clone()));
        assert_eq!(
            plan_job(&pcm, &wal, true, &VadConfig::default()).unwrap(),
            first
        );
        // A file of a size that is not a whole number of samples still plans.
        bytes.push(0xab);
        std::fs::write(&pcm, &bytes).unwrap();
        assert_eq!(
            plan_from_pcm_file(&pcm, &VadConfig::default()).unwrap(),
            from_file
        );
    }

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("qhs-plan-{tag}-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn runs_are_found_closed_and_merged() {
        assert_eq!(
            boolean_runs(&[false, true, true, false, true]),
            vec![(1, 3), (4, 5)]
        );
        assert_eq!(boolean_runs(&[true, true]), vec![(0, 2)]);
        assert!(boolean_runs(&[false, false]).is_empty());
        assert!(boolean_runs(&[]).is_empty());

        // A gap of exactly the limit is closed.
        assert_eq!(merge_runs(vec![(0, 10), (20, 30)], 10), vec![(0, 30)]);
        // One hop more is not.
        assert_eq!(
            merge_runs(vec![(0, 10), (21, 30)], 10),
            vec![(0, 10), (21, 30)]
        );
        // And it chains: three bursts 40 hops apart are one run, although
        // the first and the last are 90 apart.
        assert_eq!(
            merge_runs(vec![(0, 10), (50, 60), (100, 110)], 40),
            vec![(0, 110)]
        );
    }

    #[test]
    fn the_majority_vote_removes_flickers_and_bridges_dropouts() {
        let vote = |flags: &[bool]| majority5(flags);
        assert_eq!(
            vote(&[false, false, false, true, false, false, false]),
            vec![false; 7],
            "a lone hit"
        );
        assert_eq!(
            vote(&[false, false, true, true, false, false]),
            vec![false; 6],
            "two hops are still a click"
        );
        assert_eq!(
            vote(&[false, true, true, true, false]),
            vec![false, true, true, true, false],
            "three hops are a word"
        );
        assert_eq!(
            vote(&[true, true, true, false, true, true, true]),
            vec![true; 7],
            "a lone dropout is bridged"
        );
        // At the edges too: the hops beyond the stream count as silence.
        assert_eq!(
            vote(&[true, true, false, false]),
            vec![false; 4],
            "a click at the start"
        );
        assert_eq!(
            vote(&[false, false, true, true]),
            vec![false; 4],
            "a click at the end"
        );
        assert_eq!(
            vote(&[true, true, true, false]),
            vec![true, true, true, false]
        );
        assert!(vote(&[]).is_empty());
    }

    #[test]
    fn the_valley_is_the_centre_of_the_quietest_stretch() {
        let energy = [1.0, 1.0, 1.0, 0.2, 0.1, 0.2, 1.0, 1.0, 1.0];
        assert_eq!(smoothed_argmin(&energy, 0, 9, 1), 4);
        // Without smoothing a single low hop would win wherever it stood.
        let energy = [0.5, 0.5, 0.5, 0.4, 0.9, 0.9, 0.1, 0.9, 0.9];
        assert_eq!(smoothed_argmin(&energy, 0, 9, 2), 1);
        // Ties go to the earliest, so a cut is always where it was before.
        let energy = [0.0f32, 0.0, 0.0];
        assert_eq!(smoothed_argmin(&energy, 0, 3, 1), 0);
    }

    #[test]
    fn a_cut_is_always_inside_the_run() {
        // A run just over the limit with a window that starts past its end.
        let energy = vec![1.0f32; 30];
        let mut out = Vec::new();
        split_at_valleys(&energy, 0, 11, 10, 20, 28, &mut out);
        assert_eq!(out, vec![(0, 10), (10, 11)]);
        assert_eq!(out.iter().map(|&(s, e)| e - s).sum::<usize>(), 11);
    }

    #[test]
    fn every_cut_is_searched_for_from_the_start_of_its_own_piece() {
        // A flat run of 149.5 s. With a cut every 20 to 28 s that is eight
        // pieces at most, and on a flat run, where every hop ties and the
        // earliest wins, exactly eight: seven of 20 s and the rest. If the
        // search window were carried over from one level of the recursion to
        // the next it would run off the end of the run, and the splitter
        // would peel off one hop at a time: thousands of segments of 10 ms.
        let energy = vec![1.0f32; 15_000];
        let mut out = Vec::new();
        split_at_valleys(&energy, 50, 15_000, 2_800, 2_000, 2_800, &mut out);
        assert_eq!(out.len(), 8, "{out:?}");
        // In time order, end to end, with no hole and no overlap.
        assert_eq!(out[0].0, 50);
        assert_eq!(out.last().unwrap().1, 15_000);
        for pair in out.windows(2) {
            assert_eq!(pair[0].1, pair[1].0, "{out:?}");
        }
        for &(start, end) in &out[..out.len() - 1] {
            let len = end - start;
            assert!((2_000..=2_800).contains(&len), "a {len}-hop piece");
        }
    }

    #[test]
    fn a_window_asked_for_past_the_limit_never_makes_a_piece_too_long() {
        // The limit is 10 and the window is asked for at 20 to 28: there is
        // nothing to search, and the cut goes at the limit.
        let energy = vec![1.0f32; 50];
        let mut out = Vec::new();
        split_at_valleys(&energy, 0, 25, 10, 20, 28, &mut out);
        assert_eq!(out, vec![(0, 10), (10, 20), (20, 25)]);
    }

    #[test]
    fn durations_round_down_to_whole_hops() {
        assert_eq!(MS_PER_HOP, 10);
        assert_eq!(hops(400), 40);
        assert_eq!(hops(399), 39);
        assert_eq!(hops(0), 0);
        let config = VadConfig::default();
        assert_eq!(hops(config.pre_pad_ms), 20);
        assert_eq!(hops(config.post_pad_ms), 30);
        assert_eq!(hops(config.merge_gap_ms), 40);
        assert_eq!(hops(config.max_chunk_ms), 2_800);
        assert_eq!(hops(config.valley_lo_ms), 2_000);
        assert_eq!(hops(config.valley_hi_ms), 2_800);
    }

    #[test]
    fn invalid_vad_config_does_not_panic_or_overflow_stack() {
        let speech = timeline(CLEAN, &[s(12.0)]).0;
        for max_chunk_ms in [0, 10] {
            let cfg = VadConfig {
                max_chunk_ms,
                valley_lo_ms: 500,
                valley_hi_ms: 1_000,
                ..VadConfig::default()
            };
            let segs = plan_from_samples(&speech, &cfg);
            assert!(!segs.is_empty());
        }
    }
}
