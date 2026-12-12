//! Phase 8 integration & exit-criteria tests:
//! Dual-Tap 48kHz/16kHz extraction, 3-stem separation bleed bound, diarization +
//! neutral fallback, OverlapGroup <= 3 lanes, OOM/circuit-breaker resilience, and
//! `CanonicalPlate` reuse + torn-line WAL recovery.

use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use qhs_core::{Iso639_1, NllbLangCode};
use qhs_dub::providers::AsrProvider;
use qhs_dub::{
    AuthCircuitBreaker, DiarizationProvider, DiarizedTurn, DubWalRecord, MAX_OVERLAP_LANES,
    PureRustDiarizer, PureRustStemSeparator, SeparationProvider, append_dub_wal,
    build_or_reuse_canonical_plate, build_overlap_groups, build_voice_profiles, redact_secrets,
    replay_and_repair_dub_wal, run_with_oom_backoff,
};
use qhs_media::{ExtractOptions, Resampler};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-p8-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_stereo_wav(path: &Path, sample_rate: u32, duration_secs: u32) {
    let total_frames = sample_rate * duration_secs;
    let data_bytes = total_frames * 2 * 2; // stereo 16-bit
    let riff_size = 36 + data_bytes;
    let file = File::create(path).unwrap();
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    w.write_all(b"RIFF").unwrap();
    w.write_all(&riff_size.to_le_bytes()).unwrap();
    w.write_all(b"WAVEfmt ").unwrap();
    w.write_all(&16u32.to_le_bytes()).unwrap();
    w.write_all(&1u16.to_le_bytes()).unwrap();
    w.write_all(&2u16.to_le_bytes()).unwrap();
    w.write_all(&sample_rate.to_le_bytes()).unwrap();
    w.write_all(&(sample_rate * 4).to_le_bytes()).unwrap();
    w.write_all(&4u16.to_le_bytes()).unwrap();
    w.write_all(&16u16.to_le_bytes()).unwrap();
    w.write_all(b"data").unwrap();
    w.write_all(&data_bytes.to_le_bytes()).unwrap();

    for i in 0..total_frames {
        let t = i as f32 / sample_rate as f32;
        // Speaker A (0.5..4.5s, 150 Hz voiced) and Speaker B (5.5..7.0s, 230 Hz voiced, <3s)
        let (l, r) = if (0.5..4.5).contains(&t) {
            let v = 0.35 * (2.0 * std::f32::consts::PI * 150.0 * t).sin();
            (v, v)
        } else if (5.5..7.0).contains(&t) {
            let v = 0.30 * (2.0 * std::f32::consts::PI * 230.0 * t).sin();
            (v, v)
        } else {
            (0.0, 0.0)
        };
        w.write_all(&((l * 32_767.0) as i16).to_le_bytes()).unwrap();
        w.write_all(&((r * 32_767.0) as i16).to_le_bytes()).unwrap();
    }
    w.flush().unwrap();
}

struct CountingAsr {
    calls: AtomicUsize,
}

impl AsrProvider for CountingAsr {
    fn transcribe_segment(
        &self,
        _mono_16k: &[f32],
        start_ms: u64,
        end_ms: u64,
        force_lang: Option<Iso639_1>,
    ) -> qhs_dub::Result<(Iso639_1, String)> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let en =
            force_lang.unwrap_or_else(|| NllbLangCode::from_iso("en").unwrap().iso639_1().unwrap());
        Ok((en, format!("Line {start_ms}..{end_ms} [laughter]")))
    }
}

#[test]
fn canonical_plate_builds_reuses_and_handles_neutral_fallback() {
    let dir = temp_dir("plate");
    let wav = dir.join("input.wav");
    write_stereo_wav(&wav, 44_100, 8);

    let dub_dir = dir.join("dub");
    let asr = CountingAsr {
        calls: AtomicUsize::new(0),
    };
    let separator = PureRustStemSeparator;
    let diarizer = PureRustDiarizer;
    let job_key = [0x42u8; 32];

    let plate1 = build_or_reuse_canonical_plate(
        &wav,
        &dub_dir,
        job_key,
        None,
        &ExtractOptions::default(),
        &separator,
        &diarizer,
        &asr,
    )
    .unwrap();

    assert_eq!(plate1.sample_rate, 48_000);
    assert!(plate1.stems.dialogue_wav.is_file());
    assert!(plate1.stems.music_wav.is_file());
    assert!(plate1.stems.sfx_nature_wav.is_file());
    assert!(
        (-35.0..=-25.0).contains(&plate1.stems.music_bleed_db_est),
        "bleed {} outside [-35, -25] dB",
        plate1.stems.music_bleed_db_est
    );
    assert_eq!(plate1.speakers.len(), 2);
    // Speaker 0 has 4.0s >= 3.0s -> real WAV clip; Speaker 1 has 1.5s < 3.0s -> neutral fallback
    let sp0 = plate1.speakers.iter().find(|s| s.speaker_id == 0).unwrap();
    let sp1 = plate1.speakers.iter().find(|s| s.speaker_id == 1).unwrap();
    assert!(!sp0.uses_neutral_fallback);
    assert!(sp0.ref_clip_wav.as_ref().unwrap().is_file());
    assert!(sp1.uses_neutral_fallback);
    assert!(sp1.ref_clip_wav.is_none());

    let first_asr_calls = asr.calls.load(Ordering::Relaxed);
    assert!(first_asr_calls >= 2);

    // Second call (e.g., adding a second dub language) must reuse CanonicalPlate with 0 ASR calls!
    let plate2 = build_or_reuse_canonical_plate(
        &wav,
        &dub_dir,
        job_key,
        None,
        &ExtractOptions::default(),
        &separator,
        &diarizer,
        &asr,
    )
    .unwrap();
    assert_eq!(plate1, plate2);
    assert_eq!(asr.calls.load(Ordering::Relaxed), first_asr_calls);
}

#[test]
fn handles_malformed_silent_streams_overlap_cap_and_resilience_guards() {
    // 1. Silent & NaN stream: 0 panics
    let sep = PureRustStemSeparator;
    let diarizer = PureRustDiarizer;
    let silent = vec![0.0f32; 48_000 * 2];
    let stems = sep.separate_stems(&silent, 8).unwrap();
    assert_eq!(stems.dialogue.len(), silent.len());
    assert!(
        diarizer
            .diarize(&stems.dialogue, 48_000)
            .unwrap()
            .is_empty()
    );

    let corrupt_nan = vec![f32::NAN, f32::INFINITY, -f32::INFINITY, 0.0];
    let stems_nan = sep.separate_stems(&corrupt_nan, 8).unwrap();
    assert!(stems_nan.dialogue.iter().all(|x| x.is_finite()));

    // Odd-length stereo buffer returns clean error, never panics
    assert!(sep.separate_stems(&[0.1, 0.2, 0.3], 8).is_err());

    // >384 kHz resampler OOM guard
    assert!(Resampler::try_new_with_target(500_000, 48_000).is_err());

    // 2. OverlapGroup caps at <= 3 simultaneous active lanes
    let turns: Vec<DiarizedTurn> = (0..5)
        .map(|i| DiarizedTurn {
            speaker_id: i,
            start_ms: 1_000 + u64::from(i) * 100,
            end_ms: 4_000,
            is_singing: false,
            embedding: vec![0.4],
        })
        .collect();
    let (groups, map) = build_overlap_groups(&turns);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].active_segment_ids.len(), MAX_OVERLAP_LANES);
    assert_eq!(groups[0].ducked_segment_ids.len(), 2);
    assert!(map.iter().all(|g| *g == Some(0)));

    // 3. VRAM OOM backoff (8 -> 4 -> 1 -> CPU) + AuthCircuitBreaker + secret redaction
    let mut seen_batches = Vec::new();
    let val = run_with_oom_backoff("roformer", |b| {
        seen_batches.push(b);
        if b > 0 {
            Err("CUDA out of memory (OOM)".to_owned())
        } else {
            Ok(42usize)
        }
    })
    .unwrap();
    assert_eq!(val, 42);
    assert_eq!(seen_batches, vec![8, 4, 1, 0]);

    let cb = AuthCircuitBreaker::new();
    for _ in 0..9 {
        cb.record_http_status("tts-api", 401).unwrap();
        assert!(!cb.is_open());
    }
    assert!(cb.record_http_status("tts-api", 403).is_err());
    assert!(cb.is_open());

    let redacted = redact_secrets("failed with Bearer secret_abc_123 and sk-xyz999");
    assert!(!redacted.contains("secret_abc_123"));
    assert!(!redacted.contains("sk-xyz999"));

    // 4. Torn-line WAL crash recovery + build_voice_profiles empty turns
    let dir = temp_dir("wal-torn");
    let wal_path = dir.join("wal.jsonl");
    append_dub_wal(
        &wal_path,
        &DubWalRecord::PlateReady {
            plate_path: dir.join("canonical_plate.json"),
        },
    )
    .unwrap();
    let mut raw = fs::read(&wal_path).unwrap();
    raw.extend_from_slice(br#"{"kind":"dub_segment_done","target_lang":"ben_"#); // torn tail!
    fs::write(&wal_path, &raw).unwrap();

    let replayed = replay_and_repair_dub_wal(&wal_path).unwrap();
    assert_eq!(replayed.len(), 1);
    let profiles = build_voice_profiles(&silent, 48_000, &[], &dir.join("refs")).unwrap();
    assert!(profiles.is_empty());
}
