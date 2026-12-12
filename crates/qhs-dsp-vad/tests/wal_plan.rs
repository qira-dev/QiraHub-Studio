//! The VAD plan must land in `wal.jsonl` and resume from it
//! (`plan/03`, section 2; `plan/00`, decision 12).

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use qhs_core::{contracts::SpeechSegment, wal::WalState};
use qhs_dsp_vad::{VadConfig, plan_from_pcm_file, plan_from_samples, plan_job};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("qhs-{tag}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// 16 kHz mono `f32le`: 1 s speech-like, 1 s silence, 1 s speech-like.
fn write_pcm(path: &Path) {
    use std::io::Write;
    let mut file = std::io::BufWriter::new(fs::File::create(path).unwrap());
    for i in 0..48_000usize {
        let t = i as f64 / 16_000.0;
        let sample = if (1.0..2.0).contains(&t) {
            0.0f32
        } else {
            let env = 0.5 * (1.0 + (std::f64::consts::TAU * 4.0 * t).sin());
            (0.2 * env * (std::f64::consts::TAU * 220.0 * t).sin()) as f32
        };
        file.write_all(&sample.to_le_bytes()).unwrap();
    }
    file.flush().unwrap();
}

#[test]
fn plan_from_pcm_file_matches_plan_from_samples() {
    let dir = TempDir::new("plan-file");
    let pcm_path = dir.path().join("audio.f32");
    write_pcm(&pcm_path);
    let from_file = plan_from_pcm_file(&pcm_path, &VadConfig::default()).unwrap();
    // Rebuild the same samples in memory for the comparison.
    let bytes = fs::read(&pcm_path).unwrap();
    let samples: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let from_mem = plan_from_samples(&samples, &VadConfig::default());
    assert_eq!(from_file, from_mem);
    assert!(!from_file.is_empty(), "two speech runs expected");
}

#[test]
fn plan_job_writes_vad_plan_and_resumes_from_it() {
    let dir = TempDir::new("plan-wal");
    let pcm = dir.path().join("audio.f32");
    let wal = dir.path().join("wal.jsonl");
    write_pcm(&pcm);

    let first = plan_job(&pcm, &wal, false, &VadConfig::default()).unwrap();
    assert!(!first.is_empty());
    assert!(wal.exists());

    let state = WalState::load(&wal).unwrap();
    assert_eq!(state.vad_plan.as_deref(), Some(first.as_slice()));

    // A resumed call must not re-score (and must not change the plan).
    let second = plan_job(&pcm, &wal, true, &VadConfig::default()).unwrap();
    assert_eq!(first, second);

    // A fresh (non-resume) call overwrites.
    let third = plan_job(&pcm, &wal, false, &VadConfig::default()).unwrap();
    assert_eq!(first, third);
}

#[test]
fn resume_without_a_log_scores_fresh() {
    let dir = TempDir::new("plan-fresh");
    let pcm = dir.path().join("audio.f32");
    let wal = dir.path().join("wal.jsonl");
    write_pcm(&pcm);
    let segments = plan_job(&pcm, &wal, true, &VadConfig::default()).unwrap();
    assert!(!segments.is_empty());
}

#[test]
fn segments_carry_dense_ids_and_ordered_times() {
    let dir = TempDir::new("plan-order");
    let pcm = dir.path().join("audio.f32");
    write_pcm(&pcm);
    let segments = plan_from_pcm_file(&pcm, &VadConfig::default()).unwrap();
    assert!(segments.len() >= 2, "{segments:#?}");
    for (i, segment) in segments.iter().enumerate() {
        assert_eq!(segment.id, i as u32);
        assert!(segment.start_ms < segment.end_ms);
        assert!(segment.pcm_range.0 < segment.pcm_range.1);
        // 16 samples per millisecond.
        assert_eq!(segment.pcm_range.0, segment.start_ms as usize * 16);
    }
    for pair in segments.windows(2) {
        assert!(pair[0].end_ms <= pair[1].start_ms, "{pair:?}");
    }
}

#[test]
fn a_missing_pcm_file_is_file_io() {
    let dir = TempDir::new("plan-missing");
    let err = plan_from_pcm_file(&dir.path().join("gone.f32"), &VadConfig::default()).unwrap_err();
    assert!(matches!(err, qhs_core::Error::FileIo { .. }), "got {err}");
}

// Keep `SpeechSegment` in scope for the doc comment; the type is what the
// plan returns.
#[allow(dead_code)]
fn _type_check(_: Vec<SpeechSegment>) {}
