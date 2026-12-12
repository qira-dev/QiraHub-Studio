//! The long-stream gates: 2.5 hours of a real movie through extraction and
//! the VAD planner, with every word accounted for (`plan/05`, Phase 2 exit
//! criteria; `plan/06`, section 4).
//!
//! The fixture is a 2.5-hour MP4 of H.264 video and a stereo AAC track whose
//! speech is synthesized and laid out at known times. The test extracts it,
//! plans it, and holds the engine to:
//!
//! * **Peak heap `<= 64 MiB`** over both stages. The audio is 576 MiB as
//!   `f32`; none of it may sit in the heap.
//! * **The timeline is exact at the end of two and a half hours.** The
//!   extracted stream is exactly as long as the program, and every one of the
//!   runs of speech is found where it was put.
//! * **Nothing is lost.** No run is missed, no word falls outside every
//!   segment, and no segment is silence alone.
//!
//! It is ignored by default: building the fixture the first time takes
//! minutes of encoding and 2.4 GB of disk, and the run itself writes a
//! 576 MiB stream. Run it with
//! `cargo test --release -p qhs-dsp-vad --test long_stream -- --ignored --nocapture`.
//! The fixture and the stream go under `CARGO_TARGET_TMPDIR`, never `/tmp`.
//!
//! The seconds each stage took are printed, not asserted: on the target host
//! they are a property of its disk as much as of this code. The wall time of
//! the extraction is the number the 10 s of `plan/06` is about, and the CPU
//! time beside it says how much of that wall was work rather than waiting.
//! To fail the test when the extraction is slower than those 10 s, set
//! `QHS_ASSERT_SPEED_GATE=1`.

mod common;

use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

use common::long_fixture::Placed;
use common::{Clip, Truth, long_fixture, score};
use qhs_core::blake3::Hasher;
use qhs_core::contracts::SpeechSegment;
use qhs_core::wal::WalState;
use qhs_dsp_vad::{VadConfig, plan_job};
use qhs_media::{ExtractOptions, extract_pcm, probe};

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct TrackingAlloc;

unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let cur = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(cur, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            if new_size >= layout.size() {
                let grew = new_size - layout.size();
                let cur = CURRENT.fetch_add(grew, Ordering::Relaxed) + grew;
                PEAK.fetch_max(cur, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAlloc = TrackingAlloc;

fn peak_mib() -> f64 {
    PEAK.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
}

/// CPU seconds this process has used, from `/proc/self/stat`; `None` where
/// there is no such file.
///
/// The kernel counts in ticks, 100 to the second on every Linux architecture
/// but Alpha.
fn cpu_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // The field before is `comm` in parentheses, and may hold spaces.
    let after = &stat[stat.rfind(')')? + 1..];
    let mut fields = after.split_whitespace().skip(11);
    let user: u64 = fields.next()?.parse().ok()?;
    let system: u64 = fields.next()?.parse().ok()?;
    Some((user + system) as f64 / 100.0)
}

/// BLAKE3 of a whole file, read a megabyte at a time.
fn blake3_of(path: &Path) -> [u8; 32] {
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path).expect("open the stream"));
    let mut hasher = Hasher::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let filled = reader.read(&mut buffer).expect("read the stream");
        if filled == 0 {
            return hasher.finalize();
        }
        hasher.update(&buffer[..filled]);
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The heap gate of `plan/06`, section 4.
const HEAP_LIMIT_MIB: f64 = 64.0;
/// The extraction gate of `plan/06`, section 4, in seconds.
const SPEED_GATE_SECONDS: f64 = 10.0;
/// How far an edge may be out over the whole program: an onset late, an end
/// early and an end late, in milliseconds. It is what the same speech over
/// the same noise is held to when it is a minute long (`split_accuracy`, 30
/// dB down): the length of the stream must not cost exactness.
const EDGES: (f64, f64, f64) = (100.0, 200.0, 50.0);
/// The whole program, in 16 kHz samples.
const PROGRAM_SAMPLES: u64 = long_fixture::SECONDS * 16_000;

/// Where the fixture and the extracted stream live: on the build target's
/// disk, which is not a RAM-backed `/tmp`.
fn bench_dir(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("long")
        .join(tag);
    std::fs::create_dir_all(&dir).expect("create the bench directory");
    dir
}

// ---------------------------------------------------------------------------
// The layout itself, on clips of a known length.
// ---------------------------------------------------------------------------

fn fake_clips(lengths: &[f64]) -> Vec<Clip> {
    lengths
        .iter()
        .map(|&seconds| Clip {
            samples: vec![0.1; (seconds * 16_000.0).round() as usize],
            text: "a clip",
        })
        .collect()
}

/// Where a turn's speech is, in milliseconds.
fn turn_ms(turn: &Placed, clips: &[Clip]) -> (f64, f64) {
    let start = turn.start as f64 * 1000.0 / 16_000.0;
    (
        start,
        start + clips[turn.clip].samples.len() as f64 * 1000.0 / 16_000.0,
    )
}

/// Where each turn begins, in whole milliseconds.
fn starts_ms(placed: &[Placed]) -> Vec<u64> {
    placed
        .iter()
        .map(|turn| turn.start as u64 * 1_000 / 16_000)
        .collect()
}

#[test]
fn every_turn_sits_inside_its_minute_and_leaves_room_for_the_next() {
    // Clips of 0.7 s to 6.3 s: short enough for ten to fit a minute with room
    // to spare, long enough that ten run out of it.
    let clips = fake_clips(&[0.7, 2.1, 4.0, 6.3, 1.5, 3.3]);
    let placed = long_fixture::layout(&clips);
    assert!(placed.len() > 1_000, "{} turns", placed.len());
    for (index, turn) in placed.iter().enumerate() {
        let (start, end) = turn_ms(turn, &clips);
        let minute_start = (start / 60_000.0).floor() * 60_000.0;
        assert!(
            start >= minute_start + 500.0 && end <= minute_start + 59_500.0,
            "turn {index} runs {start}..{end} ms"
        );
        if index > 0 {
            let (_, previous_end) = turn_ms(&placed[index - 1], &clips);
            let gap = start - previous_end;
            // Inside a conversation the gap is one of the nine; between two
            // conversations there is at least a second of silence.
            let known = long_fixture::GAPS
                .iter()
                .any(|&known| (gap - known * 1_000.0).abs() < 0.01);
            assert!(
                known || gap >= 1_000.0,
                "gap of {gap} ms before turn {index}"
            );
        }
    }
    // The program runs to its end: the last turn is in the last minute.
    let (last_start, last_end) = turn_ms(placed.last().unwrap(), &clips);
    assert!(
        last_start >= (long_fixture::SECONDS - 60) as f64 * 1_000.0,
        "the last turn starts at {last_start} ms"
    );
    assert!(
        last_end <= long_fixture::SECONDS as f64 * 1_000.0 - 500.0,
        "the last turn ends at {last_end} ms"
    );
}

#[test]
fn a_conversation_is_ten_turns_and_six_runs() {
    // Ten clips of 2 s fit one minute with half a minute to spare.
    let clips = fake_clips(&[2.0]);
    let placed = long_fixture::layout(&clips);

    // Each turn follows the last one by its 2 s and its gap.
    let starts = starts_ms(&placed);
    assert_eq!(
        starts[..10],
        [
            500, 2_650, 5_550, 7_800, 11_300, 13_900, 16_100, 20_100, 22_200, 25_400
        ]
    );
    // The eleventh opens the next minute: a conversation is ten turns, and
    // the silence after it is at least a second.
    assert_eq!(starts[10], 60_500);
    // And so it goes to the end of the program.
    assert_eq!(starts.len(), 150 * 10);
    assert_eq!(starts[149 * 10], 149 * 60_000 + 500);

    let runs = long_fixture::runs(&placed, &clips);
    // Six runs a conversation, one conversation a minute, for 150 minutes.
    assert_eq!(runs.len(), 150 * 6);
    assert_eq!(
        runs[..6],
        [
            (500, 4_650),   // two turns, 150 ms apart
            (5_550, 9_800), // two turns, 250 ms apart
            (11_300, 13_300),
            (13_900, 18_100), // two turns, 200 ms apart
            (20_100, 24_200), // two turns, 100 ms apart
            (25_400, 27_400),
        ]
    );
    // The first run of the next minute is where its conversation begins, on
    // its own: the gaps carry on from where the last conversation left them,
    // so this one opens with the 0.9 s gap and its runs fall otherwise.
    assert_eq!(
        runs[6..12],
        [
            (60_500, 62_500),
            (63_400, 67_650),
            (69_150, 71_150),
            (71_750, 75_950),
            (77_950, 82_050),
            (83_250, 87_400),
        ]
    );
    for pair in runs.windows(2) {
        assert!(pair[1].0 >= pair[0].1, "{pair:?}");
    }
}

#[test]
fn a_turn_that_would_end_in_the_minute_s_last_half_second_waits_too() {
    // Every clip 6.7 s. The eighth turn would end at 59.7 s: inside the
    // minute, but inside the half second of silence that has to end it. It
    // waits for the next minute, and the turn after it, 100 ms on, joins it.
    let clips = fake_clips(&[6.7]);
    let placed = long_fixture::layout(&clips);
    assert_eq!(
        starts_ms(&placed)[..9],
        [
            500, 7_350, 14_950, 21_900, 30_100, 37_400, 44_300, 60_500, 67_300
        ]
    );
}

#[test]
fn a_turn_that_would_not_fit_its_minute_opens_the_next_one() {
    // Every clip 6 s. Eight turns and their gaps fill the first minute to
    // 54.1 s; the ninth would end at 60.2 s, past the half second of
    // silence a conversation has to leave. It waits for the next minute,
    // and the turn after it takes the gap that was next in sequence, 1.2 s.
    let clips = fake_clips(&[6.0]);
    let placed = long_fixture::layout(&clips);
    assert_eq!(
        starts_ms(&placed)[..10],
        [
            500, 6_650, 13_550, 19_800, 27_300, 33_900, 40_100, 48_100, 60_500, 67_700
        ]
    );
    // Every turn ends inside its own minute, with its half second after it.
    for turn in &placed {
        let (start, end) = turn_ms(turn, &clips);
        let minute_start = (start / 60_000.0).floor() * 60_000.0;
        assert!(
            start >= minute_start + 500.0 && end <= minute_start + 59_500.0,
            "a turn runs {start}..{end} ms"
        );
    }
}

// ---------------------------------------------------------------------------
// The gate.
// ---------------------------------------------------------------------------

/// Prints the worst few edge errors with the run and segments behind them.
fn print_worst(
    what: &str,
    mut errors: Vec<(f64, usize)>,
    segments: &[SpeechSegment],
    truth: &[Truth],
) {
    errors.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(error, index) in errors.iter().take(5) {
        let run = &truth[index];
        let covering: Vec<String> = segments
            .iter()
            .filter(|segment| {
                segment.end_ms as f64 > run.start_ms && (segment.start_ms as f64) < run.end_ms
            })
            .map(|segment| format!("{}..{}", segment.start_ms, segment.end_ms))
            .collect();
        println!(
            "  {what} {error:>7.1} ms: run {index} at {}..{} ms, segments {}",
            run.start_ms,
            run.end_ms,
            covering.join(", ")
        );
    }
}

/// `(size of the error, run)` for every run that was found.
fn sizes(errors: &[Option<f64>], size: impl Fn(f64) -> f64) -> Vec<(f64, usize)> {
    errors
        .iter()
        .enumerate()
        .filter_map(|(index, &error)| error.map(|error| (size(error), index)))
        .collect()
}

#[test]
#[ignore = "builds a 2.4 GB fixture (minutes of encoding), then decodes 2.5 h; run with --ignored --nocapture"]
fn two_and_a_half_hours_extract_and_plan_inside_the_gates() {
    let dir = bench_dir("run");
    let started = Instant::now();
    eprintln!(
        "building or finding the 2.5 h fixture under {}",
        dir.display()
    );
    let fixture = long_fixture::ensure(&dir);
    eprintln!("fixture ready in {:.0} s", started.elapsed().as_secs_f64());

    // Every minute opens with its conversation, to the end of the program.
    // How many runs a conversation has depends on the lengths of its clips.
    let opens: Vec<u64> = fixture.runs.iter().map(|&(start, _)| start).collect();
    for minute in 0..long_fixture::MINUTES {
        let at = minute * 60_000 + 500;
        assert!(
            opens.contains(&at),
            "minute {minute} does not open with speech at {at} ms"
        );
    }

    // The file is the movie it is meant to be.
    let info = probe(&fixture.mp4).unwrap();
    assert_eq!(info.container, "isomp4");
    assert_eq!(info.audio_tracks.len(), 1, "{info:?}");
    assert_eq!(info.audio_tracks[0].codec, "AAC");
    assert_eq!(info.audio_tracks[0].sample_rate, Some(48_000));
    assert_eq!(info.audio_tracks[0].channels, Some(2));
    let bytes = std::fs::metadata(&fixture.mp4).unwrap().len();
    // The movie carries the video it was built with, 2 Mbit/s of it for the
    // demuxer to skip. A lighter file would make the extraction look faster
    // than it is on a real one.
    assert!(
        bytes >= long_fixture::BYTES_AT_LEAST,
        "the fixture is only {bytes} bytes: its video is not at its rate"
    );
    println!(
        "fixture: {} ({:.2} GiB, {} runs of speech)",
        fixture.mp4.display(),
        bytes as f64 / (1u64 << 30) as f64,
        fixture.runs.len()
    );

    // 1. Extract.
    let out = dir.join("audio.f32");
    let _ = std::fs::remove_file(&out);
    let cpu_before = cpu_seconds();
    let started = Instant::now();
    let pcm = extract_pcm(&fixture.mp4, &out, &ExtractOptions::default())
        .unwrap_or_else(|err| panic!("extract: {err}"));
    let extract_seconds = started.elapsed().as_secs_f64();
    let extract_cpu_seconds = cpu_seconds()
        .zip(cpu_before)
        .map(|(after, before)| after - before);
    let extract_peak_mib = peak_mib();
    assert!(!pcm.used_ffmpeg);
    assert_eq!(pcm.codec, "AAC");
    assert_eq!(pcm.source_rate, 48_000);
    assert_eq!(pcm.source_channels, 2);

    // 2. Plan, and checkpoint the plan.
    let wal = dir.join("wal.jsonl");
    let _ = std::fs::remove_file(&wal);
    let started = Instant::now();
    let config = VadConfig::default();
    let segments = plan_job(&out, &wal, false, &config).unwrap_or_else(|err| panic!("plan: {err}"));
    let plan_seconds = started.elapsed().as_secs_f64();
    let peak_mib = peak_mib();
    let checkpointed = WalState::load(&wal).unwrap().vad_plan == Some(segments.clone());
    // A resumed job reuses the plan without scoring the audio again.
    let resumed = plan_job(&out, &wal, true, &config).is_ok_and(|plan| plan == segments);

    // 3. Every word where it was put.
    let truth: Vec<Truth> = fixture
        .runs
        .iter()
        .map(|&(start, end)| Truth {
            start_ms: start as f64,
            end_ms: end as f64,
        })
        .collect();
    let score = score(
        "2.5 h",
        &segments,
        &truth,
        config.pre_pad_ms as f64,
        config.post_pad_ms as f64,
    );
    println!("{}", score.row());
    print_worst(
        "onset   ",
        sizes(&score.onset_ms, f64::abs),
        &segments,
        &truth,
    );
    print_worst(
        "end early",
        sizes(&score.end_ms, |error| (-error).max(0.0)),
        &segments,
        &truth,
    );
    print_worst(
        "end late ",
        sizes(&score.end_ms, |error| error.max(0.0)),
        &segments,
        &truth,
    );

    // 4. What the stream was, so a later build can be held to the same bits.
    let started = Instant::now();
    let digest = blake3_of(&out);
    let hash_seconds = started.elapsed().as_secs_f64();
    let file_samples = std::fs::metadata(&out).unwrap().len() / 4;

    let speed_gate = if extract_seconds <= SPEED_GATE_SECONDS {
        "met"
    } else {
        "NOT met"
    };
    println!(
        "extract: wall {:.3} s, cpu {} ({:.0}x real time); peak heap {:.1} MiB",
        extract_seconds,
        extract_cpu_seconds.map_or_else(|| "n/a".to_owned(), |cpu| format!("{cpu:.3} s")),
        long_fixture::SECONDS as f64 / extract_seconds.max(1e-9),
        extract_peak_mib
    );
    println!(
        "plan:    {plan_seconds:.3} s ({} segments); peak heap {peak_mib:.1} MiB",
        segments.len()
    );
    println!(
        "stream:  {file_samples} samples on disk, {} reported; BLAKE3 {} ({hash_seconds:.1} s to hash)",
        pcm.samples,
        hex(&digest)
    );
    println!("speed gate (plan/06 section 4: <= {SPEED_GATE_SECONDS} s wall): {speed_gate}");

    // The gates.
    assert_eq!(
        pcm.samples, PROGRAM_SAMPLES,
        "2.5 h is exactly {PROGRAM_SAMPLES} samples: the timeline never drifts"
    );
    assert_eq!(file_samples, PROGRAM_SAMPLES, "the stream on disk matches");
    assert!(checkpointed, "the plan is in the checkpoint");
    assert!(resumed, "a resumed job reuses the plan");
    for pair in segments.windows(2) {
        assert!(pair[0].end_ms <= pair[1].start_ms, "{pair:?}");
    }
    for (index, segment) in segments.iter().enumerate() {
        assert_eq!(segment.id, index as u32);
        assert!(
            segment.end_ms - segment.start_ms <= config.max_chunk_ms,
            "{segment:?}"
        );
    }
    assert_eq!(score.missed, 0, "{}", score.row());
    assert_eq!(score.speech_lost_ms, 0.0, "{}", score.row());
    assert_eq!(score.spurious, 0, "{}", score.row());
    assert_eq!(score.bridges, 0, "{}", score.row());
    assert_eq!(score.found, score.runs, "{}", score.row());
    // The edges, as exact as the same speech is over the same noise when it
    // is a minute long. Over the whole 2.5 hours the worst have been an
    // onset 50 ms late and an end 145 ms early, with no end late.
    assert!(score.worst_onset_ms() <= EDGES.0, "{}", score.row());
    assert!(score.worst_early_end_ms() <= EDGES.1, "{}", score.row());
    assert!(score.worst_late_end_ms() <= EDGES.2, "{}", score.row());
    assert!(
        extract_peak_mib < HEAP_LIMIT_MIB && peak_mib < HEAP_LIMIT_MIB,
        "2.5 h of extract and planning peaked at {peak_mib:.1} MiB (limit {HEAP_LIMIT_MIB})"
    );

    // 576 MiB of stream is not left on the disk.
    drop(std::fs::remove_file(&out));
    if std::env::var_os("QHS_ASSERT_SPEED_GATE").is_some() {
        assert!(
            extract_seconds <= SPEED_GATE_SECONDS,
            "extracting 2.5 h took {extract_seconds:.3} s (limit {SPEED_GATE_SECONDS})"
        );
    }
}
