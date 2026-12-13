//! End-to-end 2.5-hour audio stress & simulated `SIGKILL` crash-resume parity test (`plan/05` Phase 6).

use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use qhs_asr::{AsrChunkDecoder, ChunkDecodeOutput};
use qhs_cli::runner::{
    SubtitleJobConfig, compute_job_key, resolve_job_dir, run_subtitle_job_with_engines,
};
use qhs_core::{
    EngineProfile, Iso639_1, NllbLangCode,
    contracts::{SpeechSegment, WordSpan},
};
use qhs_subtitle::SubtitleFormat;
use qhs_translate::TextTranslator;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes a valid 16 kHz mono 16-bit PCM WAV with periodic speech bursts every 30 seconds.
fn write_synthetic_wav(path: &Path, duration_secs: u32) {
    const SAMPLE_RATE: u32 = 16_000;
    let total_samples = SAMPLE_RATE as u64 * duration_secs as u64;
    let data_bytes = (total_samples * 2) as u32;
    let riff_size = 36 + data_bytes;

    let file = File::create(path).unwrap();
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    w.write_all(b"RIFF").unwrap();
    w.write_all(&riff_size.to_le_bytes()).unwrap();
    w.write_all(b"WAVEfmt ").unwrap();
    w.write_all(&16u32.to_le_bytes()).unwrap();
    w.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
    w.write_all(&1u16.to_le_bytes()).unwrap(); // Mono
    w.write_all(&SAMPLE_RATE.to_le_bytes()).unwrap();
    w.write_all(&(SAMPLE_RATE * 2).to_le_bytes()).unwrap();
    w.write_all(&2u16.to_le_bytes()).unwrap();
    w.write_all(&16u16.to_le_bytes()).unwrap();
    w.write_all(b"data").unwrap();
    w.write_all(&data_bytes.to_le_bytes()).unwrap();

    // 1-second chunk buffers: 2s tone burst every 30s (300 segments total), silence otherwise.
    let mut tone_sec = Vec::with_capacity(SAMPLE_RATE as usize * 2);
    for i in 0..SAMPLE_RATE as usize {
        let t = i as f32 / SAMPLE_RATE as f32;
        let sample = ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 14_000.0) as i16;
        tone_sec.extend_from_slice(&sample.to_le_bytes());
    }
    let silence_sec = vec![0u8; SAMPLE_RATE as usize * 2];

    for sec in 0..duration_secs {
        if (sec % 30) >= 2 && (sec % 30) < 4 {
            w.write_all(&tone_sec).unwrap();
        } else {
            w.write_all(&silence_sec).unwrap();
        }
    }
    w.flush().unwrap();
}

struct DeterministicAsr {
    calls: AtomicUsize,
    fail_after: Option<usize>,
}

impl AsrChunkDecoder for DeterministicAsr {
    fn transcribe_chunk(
        &self,
        _pcm_16k: &[f32],
        segment: &SpeechSegment,
        _force_lang: Option<Iso639_1>,
    ) -> qhs_asr::Result<ChunkDecodeOutput> {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        if let Some(limit) = self.fail_after
            && n >= limit
        {
            return Err(qhs_asr::AsrError::InvalidInput(
                "simulated SIGKILL crash at 50%".to_owned(),
            ));
        }
        let dur = segment.end_ms.saturating_sub(segment.start_ms);
        let mid = segment.start_ms + dur / 2;
        Ok(ChunkDecodeOutput {
            text: format!("Segment {}", segment.id),
            detected_lang: "en".parse().unwrap(),
            lang_prob: 0.99,
            no_speech_prob: 0.01,
            avg_logprob: -0.1,
            suppressed: false,
            words: vec![
                WordSpan {
                    word: "Segment".to_owned(),
                    start_ms: segment.start_ms,
                    end_ms: mid,
                    prob: 0.98,
                },
                WordSpan {
                    word: format!("{}", segment.id),
                    start_ms: mid,
                    end_ms: segment.end_ms,
                    prob: 0.98,
                },
            ],
        })
    }
}

struct DeterministicTranslator;
impl TextTranslator for DeterministicTranslator {
    fn translate(
        &self,
        text: &str,
        _src_lang: NllbLangCode,
        dst_lang: NllbLangCode,
    ) -> qhs_translate::Result<String> {
        Ok(format!("[{}] {}", dst_lang.as_str(), text))
    }
}

#[test]
fn fast_crash_resume_is_bit_identical() {
    run_crash_resume_parity("fast-120s", 120, 2);
}

#[test]
#[ignore = "2.5h end-to-end stress test; run in --release -- --ignored"]
fn two_point_five_hour_crash_resume_is_bit_identical() {
    run_crash_resume_parity("stress-2h30", 9_000, 150);
}

fn run_crash_resume_parity(tag: &str, duration_secs: u32, fail_after: usize) {
    let dir = temp_dir(tag);
    let wav = dir.join(format!("{tag}.wav"));
    write_synthetic_wav(&wav, duration_secs);

    let out_clean = dir.join("out_clean");
    let out_resumed = dir.join("out_resumed");
    let cache_clean = dir.join("cache_clean");
    let cache_resumed = dir.join("cache_resumed");

    let cfg_clean = SubtitleJobConfig {
        video_path: wav.clone(),
        target_langs: vec![
            NllbLangCode::from_tag("eng_Latn").unwrap(),
            NllbLangCode::from_tag("ben_Beng").unwrap(),
        ],
        formats: vec![
            SubtitleFormat::Srt,
            SubtitleFormat::Vtt,
            SubtitleFormat::Ass,
        ],
        profile: EngineProfile::Fast,
        force_lang: Some("en".parse().unwrap()),
        audio_track: None,
        dual: true,
        overwrite: false,
        resume: true,
        bom: false,
        model_dir: None,
        output_dir: Some(out_clean.clone()),
        cache_dir_override: Some(cache_clean.clone()),
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let asr_clean = DeterministicAsr {
        calls: AtomicUsize::new(0),
        fail_after: None,
    };
    let rec_clean = run_subtitle_job_with_engines(
        &cfg_clean,
        &asr_clean,
        &DeterministicTranslator,
        &cancel,
        |_| {},
    )
    .unwrap();
    assert!(rec_clean.audit_passed);
    let total_cues = *rec_clean.cue_counts.get("ben_Beng").unwrap();
    let expected_min = (duration_secs / 30) as usize;
    assert!(
        total_cues >= expected_min,
        "expected >= {expected_min} cues, got {total_cues}"
    );

    // Crash run: abort halfway through ASR
    let mut cfg_crash = cfg_clean.clone();
    cfg_crash.output_dir = Some(out_resumed.clone());
    cfg_crash.cache_dir_override = Some(cache_resumed.clone());

    let asr_crash = DeterministicAsr {
        calls: AtomicUsize::new(0),
        fail_after: Some(fail_after),
    };
    let err = run_subtitle_job_with_engines(
        &cfg_crash,
        &asr_crash,
        &DeterministicTranslator,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert!(err.to_string().contains("simulated SIGKILL"), "{err}");

    // Simulate a torn last line in `wal.jsonl` (typical SIGKILL mid-write artifact)
    let key = compute_job_key(&cfg_crash).unwrap();
    let wal_path = resolve_job_dir(Some(&cache_resumed), &key.to_hex())
        .unwrap()
        .join("wal.jsonl");
    let mut wal_file = fs::OpenOptions::new().append(true).open(&wal_path).unwrap();
    wal_file
        .write_all(b"{\"kind\":\"asr_done\",\"torn_line")
        .unwrap();
    wal_file.flush().unwrap();
    drop(wal_file);

    // Resume and verify bit-identical outputs!
    let asr_resume = DeterministicAsr {
        calls: AtomicUsize::new(0),
        fail_after: None,
    };
    let rec_resumed = run_subtitle_job_with_engines(
        &cfg_crash,
        &asr_resume,
        &DeterministicTranslator,
        &cancel,
        |_| {},
    )
    .unwrap();
    assert!(rec_resumed.audit_passed);
    assert!(
        asr_resume.calls.load(Ordering::Relaxed) < total_cues,
        "resume should skip already-checkpointed WAL segments"
    );

    assert_eq!(rec_clean.output_files.len(), rec_resumed.output_files.len());
    for (p_clean, p_resumed) in rec_clean
        .output_files
        .iter()
        .zip(rec_resumed.output_files.iter())
    {
        assert_eq!(
            fs::read(p_clean).unwrap(),
            fs::read(p_resumed).unwrap(),
            "output mismatch between clean and resumed runs: {} vs {}",
            p_clean.display(),
            p_resumed.display()
        );
    }

    // Check Linux peak RSS (`VmHWM`) is well within 4.5 GiB.
    #[cfg(target_os = "linux")]
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: u64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                assert!(
                    kb <= 4_500_000,
                    "peak RSS exceeded 4.5 GiB budget: {kb} KiB"
                );
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn batch_9_1_concurrency_symlink_and_panic_recovery() {
    use qhs_cli::runner::{
        JobRegistry, RegistryJobTelemetry, RegistryStage, canonicalize_io_paths,
    };
    use qhs_core::job::JobKind;
    use std::{sync::mpsc, time::Duration};

    let dir = std::env::temp_dir().join(format!("qhs_batch_9_1_int_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let input = dir.join("input.mp4");
    fs::write(&input, b"dummy media bytes").unwrap();

    // 1. Symlink input == output rejection (Unix symlink test)
    #[cfg(unix)]
    {
        let link_out = dir.join("alias_out.mp4");
        std::os::unix::fs::symlink(&input, &link_out).unwrap();
        let err = canonicalize_io_paths(&input, &link_out).unwrap_err();
        assert_eq!(err.error_code(), "ERR_INVALID_ARGS");
    }

    // 2. ERR_OUTPUT_BUSY on concurrent same-output jobs & ERR_QUEUE_FULL on capacity=1
    let reg = JobRegistry::with_max_concurrent(1);
    let out_busy = dir.join("shared_out.mp4");
    let out_other = dir.join("other_out.mp4");

    let (tx_started, rx_started) = mpsc::channel();
    let (tx_release, rx_release) = mpsc::channel();

    let h1 = reg
        .spawn_job(JobKind::Dub, input.clone(), out_busy.clone(), move |ctx| {
            ctx.update_stage(RegistryStage::Decoding, 20.0);
            fs::write(ctx.part_path(), b"in-flight-part").unwrap();
            let _ = tx_started.send(());
            let _ = rx_release.recv_timeout(Duration::from_secs(5));
            Ok(RegistryJobTelemetry {
                audit_passed: true,
                ..Default::default()
            })
        })
        .unwrap();

    rx_started.recv_timeout(Duration::from_secs(2)).unwrap();

    // Same output path -> ERR_OUTPUT_BUSY
    let err_busy = reg
        .spawn_job(JobKind::Dub, input.clone(), out_busy.clone(), |_| {
            Ok(RegistryJobTelemetry::default())
        })
        .unwrap_err();
    assert_eq!(err_busy.error_code(), "ERR_OUTPUT_BUSY");

    // Different output path while max_concurrent=1 is occupied -> ERR_QUEUE_FULL
    let err_full = reg
        .spawn_job(JobKind::Remux, input.clone(), out_other.clone(), |_| {
            Ok(RegistryJobTelemetry::default())
        })
        .unwrap_err();
    assert_eq!(err_full.error_code(), "ERR_QUEUE_FULL");

    let _ = tx_release.send(());
    let done1 = reg
        .wait_for_job(&h1.job_id, Duration::from_secs(2))
        .unwrap();
    assert_eq!(done1.stage, RegistryStage::Completed);

    // 3. Panic recovery via catch_unwind -> Failed + ERR_INTERNAL + .part cleanup + lock release
    let h_panic = reg
        .spawn_job(JobKind::Remux, input.clone(), out_busy.clone(), |ctx| {
            fs::write(ctx.part_path(), b"partial-before-panic").unwrap();
            panic!("simulated worker panic");
        })
        .unwrap();
    let done_panic = reg
        .wait_for_job(&h_panic.job_id, Duration::from_secs(2))
        .unwrap();
    assert_eq!(done_panic.stage, RegistryStage::Failed);
    assert_eq!(done_panic.error_code.as_deref(), Some("ERR_INTERNAL"));
    assert!(
        !h_panic.part_path.exists(),
        ".part should be cleaned up on panic"
    );

    // Lock was released after panic, so spawning on the same output path succeeds now.
    let h_recover = reg
        .spawn_job(JobKind::Remux, input.clone(), out_busy.clone(), |_| {
            Ok(RegistryJobTelemetry {
                audit_passed: true,
                ..Default::default()
            })
        })
        .unwrap();
    let done_recover = reg
        .wait_for_job(&h_recover.job_id, Duration::from_secs(2))
        .unwrap();
    assert_eq!(done_recover.stage, RegistryStage::Completed);

    // 4. Cancellation via AtomicBool cleans up .part and marks Cancelled
    let (tx_c_start, rx_c_start) = mpsc::channel();
    let h_cancel = reg
        .spawn_job(JobKind::Sub, input, out_other, move |ctx| {
            fs::write(ctx.part_path(), b"partial-before-cancel").unwrap();
            let _ = tx_c_start.send(());
            for _ in 0..200 {
                ctx.check_cancelled()?;
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(RegistryJobTelemetry::default())
        })
        .unwrap();
    rx_c_start.recv_timeout(Duration::from_secs(2)).unwrap();
    reg.cancel(&h_cancel.job_id).unwrap();
    let done_cancel = reg
        .wait_for_job(&h_cancel.job_id, Duration::from_secs(2))
        .unwrap();
    assert_eq!(done_cancel.stage, RegistryStage::Cancelled);
    assert!(
        !h_cancel.part_path.exists(),
        ".part should be cleaned up on cancel"
    );

    let _ = fs::remove_dir_all(&dir);
}
