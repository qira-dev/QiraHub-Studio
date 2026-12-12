//! Phase 2 memory gate: a long PCM stream must never pin the decoded audio
//! in the heap (`plan/05` Phase 2, `plan/06` section 4: peak heap `< 64 MiB`).
//!
//! This integration test installs a counting global allocator for its own
//! test binary only, so the peak is the peak of this process.

mod common;

use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

use common::{TempDir, write_wav_s16};
use qhs_media::{ExtractOptions, extract_pcm};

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

const LIMIT_MIB: f64 = 64.0;

/// Writes a 16-bit mono WAV of `seconds` seconds at 16 kHz without holding
/// the samples in a `Vec`.
fn write_long_wav(path: &Path, seconds: usize) {
    let file = File::create(path).expect("create wav");
    let mut file = BufWriter::with_capacity(64 * 1024, file);
    let sample_rate = 16_000u32;
    let data_len = (seconds * sample_rate as usize * 2) as u32;
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(36 + data_len).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&sample_rate.to_le_bytes()).unwrap();
    file.write_all(&(sample_rate * 2).to_le_bytes()).unwrap();
    file.write_all(&2u16.to_le_bytes()).unwrap();
    file.write_all(&16u16.to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&data_len.to_le_bytes()).unwrap();
    // One second of a 440 Hz tone followed by one second of silence,
    // repeated. The tone is what the VAD (if run later) will find.
    let mut one_sec = Vec::with_capacity(sample_rate as usize);
    for i in 0..sample_rate as usize {
        let t = i as f64 / f64::from(sample_rate);
        let s = if t < 0.5 {
            (std::f64::consts::TAU * 440.0 * t).sin() * 8000.0
        } else {
            0.0
        };
        one_sec.push(s as i16);
    }
    for _ in 0..seconds {
        file.write_all(&bytemuck_of(&one_sec)).unwrap();
    }
    file.flush().unwrap();
}

/// `i16` to little-endian bytes, without a new dependency.
fn bytemuck_of(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn a_one_minute_stream_stays_far_below_the_heap_gate() {
    let dir = TempDir::new("heap-60s");
    let src = dir.path().join("long.wav");
    write_long_wav(&src, 60);
    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &ExtractOptions::default()).unwrap();
    assert_eq!(pcm.samples, 60 * 16_000);
    let peak = peak_mib();
    assert!(
        peak < LIMIT_MIB,
        "60 s extract peaked at {peak:.1} MiB (limit {LIMIT_MIB})"
    );
}

/// The Phase 2 gate itself: 2.5 hours of synthetic PCM.
///
/// Ignored by default because it writes a ~288 MiB WAV; run it with
/// `cargo test -p qhs-media --test peak_heap -- --ignored --nocapture`.
#[test]
#[ignore = "writes a 2.5 h WAV (~288 MiB); run with --ignored"]
fn a_two_and_a_half_hour_stream_stays_below_64_mib() {
    let dir = TempDir::new("heap-2h30");
    let src = dir.path().join("movie.wav");
    let seconds = 2 * 3600 + 1800;
    write_long_wav(&src, seconds);
    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &ExtractOptions::default()).unwrap();
    assert_eq!(pcm.samples, seconds as u64 * 16_000);
    let peak = peak_mib();
    println!("2.5 h extract peak heap: {peak:.1} MiB");
    assert!(
        peak < LIMIT_MIB,
        "2.5 h extract peaked at {peak:.1} MiB (limit {LIMIT_MIB})"
    );
}

// `write_wav_s16` is used by the short sanity path below so the common
// module is not flagged as unused in this binary.
#[test]
fn a_short_wav_still_decodes_under_the_allocator() {
    let dir = TempDir::new("heap-short");
    let src = dir.path().join("short.wav");
    let samples: Vec<i16> = (0..16_000)
        .map(|i| {
            let t = i as f64 / 16_000.0;
            (std::f64::consts::TAU * 440.0 * t).sin() as i16 * 1000
        })
        .collect();
    write_wav_s16(&src, 16_000, 1, &samples);
    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &ExtractOptions::default()).unwrap();
    assert_eq!(pcm.samples, 16_000);
}
