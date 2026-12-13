//! End-to-end subtitle pipeline runner, disk-backed `job.json` state, and SRT/VTT/ASS re-translator.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use qhs_asr::{AsrChunkDecoder, GgufFile, WhisperModel, transcribe_segments};
use qhs_core::{
    EngineProfile, Iso639_1, NllbLangCode,
    contracts::MasterTranscript,
    job::{JobKey, JobSpec},
    paths::BaseDirs,
    threading::CorePool,
    wal::{WalState, WalWriter},
};
use qhs_dsp_vad::{VadConfig, plan_job};
use qhs_media::{ExtractOptions, extract_pcm};
use qhs_subtitle::{
    AssStyleConfig, CueConfig, JobTelemetry, RenderOptions, SubtitleCue, SubtitleFormat,
    TrackTelemetry, render_ass, render_dual_ass, render_dual_srt, render_dual_vtt,
    render_json_telemetry, render_srt, render_vtt, segment_master, segment_translated,
    write_subtitle_file,
};
use qhs_translate::{NllbModel, TextTranslator, translate_transcript};
use serde::{Deserialize, Serialize};

use crate::{
    audit::run_post_gen_audit,
    error::{CliError, Result},
    models::{asr_model_for_profile, resolve_models_dir},
};

/// Execution status of a `qhs` job persisted in `job.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// Active pipeline stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStage {
    Queued,
    Demux,
    Vad,
    Asr,
    Translate,
    Render,
    Audit,
    Done,
}

/// Compact sample cue included in `job.json` for `sub_status`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleCue {
    pub index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

/// Persistent job state written atomically to `<cache>/qhs/jobs/<job_id>/job.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub video_path: PathBuf,
    pub status: JobStatus,
    pub stage: JobStage,
    pub progress_pct: f32,
    pub eta_secs: Option<f64>,
    pub audit_passed: bool,
    pub output_files: Vec<PathBuf>,
    pub cue_counts: BTreeMap<String, usize>,
    pub detected_langs: Vec<String>,
    pub rtf: Option<f64>,
    pub sample_cues: Vec<SampleCue>,
    pub error: Option<String>,
}

/// Configuration for a subtitle generation job.
#[derive(Clone, Debug)]
pub struct SubtitleJobConfig {
    pub video_path: PathBuf,
    pub target_langs: Vec<NllbLangCode>,
    pub formats: Vec<SubtitleFormat>,
    pub profile: EngineProfile,
    pub force_lang: Option<Iso639_1>,
    pub audio_track: Option<usize>,
    pub dual: bool,
    pub overwrite: bool,
    pub resume: bool,
    pub bom: bool,
    pub ffmpeg_fallback: bool,
    pub model_dir: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    pub cache_dir_override: Option<PathBuf>,
}

/// Progress update emitted at stage boundaries.
#[derive(Clone, Debug)]
pub struct ProgressEvent {
    pub stage: JobStage,
    pub progress_pct: f32,
    pub eta_secs: Option<f64>,
    pub message: String,
}

/// Writes `job.json` atomically via `.tmp` + rename.
pub fn write_job_record(job_dir: &Path, record: &JobRecord) -> Result<()> {
    fs::create_dir_all(job_dir)?;
    let tmp = job_dir.join("job.json.tmp");
    let final_path = job_dir.join("job.json");
    let mut f = File::create(&tmp)?;
    serde_json::to_writer_pretty(&mut f, record)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    fs::rename(&tmp, &final_path)?;
    Ok(())
}

/// Reads `job.json` for `job_id`.
pub fn read_job_record(job_dir: &Path) -> Result<JobRecord> {
    let path = job_dir.join("job.json");
    let data = fs::read(&path)?;
    Ok(serde_json::from_slice(&data)?)
}

/// Resolves job directory for `job_id` using `cache_dir_override` or `BaseDirs`.
pub fn resolve_job_dir(cache_dir_override: Option<&Path>, job_id: &str) -> Result<PathBuf> {
    let cache = match cache_dir_override {
        Some(dir) => dir.to_path_buf(),
        None => BaseDirs::from_env()?.cache_home().to_path_buf(),
    };
    Ok(cache.join("qhs").join("jobs").join(job_id))
}

/// Computes the deterministic `JobKey` for `cfg`.
pub fn compute_job_key(cfg: &SubtitleJobConfig) -> Result<JobKey> {
    let base_model_id = match cfg.profile {
        EngineProfile::Fast => "whisper-small-q8_0+nllb-600m-q4km",
        EngineProfile::Precision => "whisper-large-v3-turbo-q8_0+nllb-600m-q4km",
    };
    let mut model_id = base_model_id.to_owned();
    if let Ok(models_dir) = resolve_models_dir(cfg.model_dir.as_deref()) {
        let asr_path = models_dir.join(asr_model_for_profile(cfg.profile));
        if let Ok(meta) = fs::metadata(&asr_path)
            && meta.is_file()
        {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            model_id.push_str(&format!(":asr={}:{mtime}", meta.len()));
        }
    }
    Ok(JobKey::compute(&JobSpec {
        media_path: &cfg.video_path,
        audio_track: cfg.audio_track,
        model_id: &model_id,
        force_lang: cfg.force_lang,
        target_langs: &cfg.target_langs,
    })?)
}

fn load_pcm_16k(audio_path: &Path) -> Result<Vec<f32>> {
    let mut file = File::open(audio_path)?;
    let byte_len = file.metadata()?.len();
    if byte_len % 4 != 0 {
        return Err(CliError::Media(format!(
            "corrupt PCM cache `{}`: byte length {byte_len} is not a multiple of 4",
            audio_path.display()
        )));
    }
    let sample_count = (byte_len / 4) as usize;
    let mut pcm = vec![0.0f32; sample_count];
    file.read_exact(bytemuck::cast_slice_mut(&mut pcm))?;
    Ok(pcm)
}

/// Runs the full subtitle generation pipeline using real GGUF models from `models_dir`.
pub fn run_subtitle_job<F>(
    cfg: &SubtitleJobConfig,
    cancel_flag: &Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<JobRecord>
where
    F: FnMut(ProgressEvent),
{
    let models_dir = resolve_models_dir(cfg.model_dir.as_deref())?;
    let asr_path = models_dir.join(asr_model_for_profile(cfg.profile));
    if !asr_path.is_file() {
        return Err(CliError::Model(format!(
            "ASR model missing at `{}` — run `qhs models pull` or pass `--model-dir`",
            asr_path.display()
        )));
    }
    let nllb_model_path = models_dir.join("nllb-200-distilled-600M-q4_k_m.gguf");

    // Pre-check output conflicts when `--overwrite` is false before running heavy work.
    check_output_conflicts(cfg)?;

    let key = compute_job_key(cfg)?;
    let job_dir = resolve_job_dir(cfg.cache_dir_override.as_deref(), &key.to_hex())?;
    fs::create_dir_all(&job_dir)?;

    let mut record = initial_job_record(&key.to_hex(), &cfg.video_path);
    write_job_record(&job_dir, &record)?;

    let job_start = Instant::now();
    let audio_path = job_dir.join("audio.f32");
    let wal_path = job_dir.join("wal.jsonl");

    // Stage 1: Demux + Decode -> 16kHz Mono f32
    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Demux,
        5.0,
        None,
        "extracting 16kHz mono audio",
        &mut on_progress,
    )?;

    let sample_count = if cfg.resume
        && audio_path.is_file()
        && fs::metadata(&audio_path).is_ok_and(|m| m.len() > 0 && m.len().is_multiple_of(4))
    {
        (fs::metadata(&audio_path)?.len() / 4) as usize
    } else {
        extract_pcm(
            &cfg.video_path,
            &audio_path,
            &ExtractOptions {
                audio_track: cfg.audio_track,
                ffmpeg_fallback: cfg.ffmpeg_fallback,
            },
        )
        .map_err(|e| CliError::Media(e.to_string()))?
        .samples as usize
    };

    // Stage 2: VAD plan + WAL
    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Vad,
        15.0,
        None,
        "running VAD speech segmentation",
        &mut on_progress,
    )?;

    let segments = plan_job(&audio_path, &wal_path, cfg.resume, &VadConfig::default())
        .map_err(|e| CliError::Vad(e.to_string()))?;

    let wal_state = if cfg.resume {
        WalState::load(&wal_path)?
    } else {
        WalState::default()
    };
    let wal_writer = WalWriter::resume(&wal_path)?;

    let pcm_16k = load_pcm_16k(&audio_path)?;

    // Stage 3: ASR (Sequential stage handoff: drop WhisperModel before NLLB!)
    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Asr,
        35.0,
        None,
        "transcribing speech segments",
        &mut on_progress,
    )?;

    let pool = CorePool::detect();
    let wal_mtx = Mutex::new(wal_writer);
    let master = {
        let gguf = GgufFile::open(&asr_path)?;
        let whisper = WhisperModel::from_gguf(&gguf)?;
        transcribe_segments(
            &whisper,
            &pcm_16k,
            &segments,
            cfg.force_lang,
            Some(&wal_state),
            Some(&wal_mtx),
            &pool,
        )?
    };
    drop(pcm_16k);

    // Stage 4: Translation (only load NLLB if any target differs from detected source)
    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Translate,
        70.0,
        None,
        "translating subtitles",
        &mut on_progress,
    )?;

    drop(wal_mtx);
    let wal_state_after_asr = if cfg.resume {
        WalState::load(&wal_path)?
    } else {
        WalState::default()
    };
    let wal_mtx = Mutex::new(WalWriter::resume(&wal_path)?);

    let needs_nllb = master.segments.iter().any(|seg| {
        cfg.target_langs
            .iter()
            .any(|&t| seg.detected_lang.nllb_code() != Some(t))
    });

    let translated_tracks = if needs_nllb {
        if !nllb_model_path.is_file() {
            return Err(CliError::Model(format!(
                "NLLB translation model missing at `{}` — run `qhs models pull` or pass `--model-dir`",
                nllb_model_path.display()
            )));
        }
        let gguf = GgufFile::open(&nllb_model_path)?;
        let nllb = NllbModel::from_gguf(&gguf)?;
        translate_transcript(
            &nllb,
            &master,
            &cfg.target_langs,
            Some(&wal_state_after_asr),
            Some(&wal_mtx),
        )?
    } else {
        let passthrough = PassthroughTranslator;
        translate_transcript(
            &passthrough,
            &master,
            &cfg.target_langs,
            Some(&wal_state_after_asr),
            Some(&wal_mtx),
        )?
    };

    finalize_outputs(
        cfg,
        &job_dir,
        &mut record,
        &master,
        &translated_tracks,
        sample_count,
        job_start,
        &mut on_progress,
    )
}

/// Runs the full pipeline with caller-provided ASR and Translation engines (used by tests & 2.5h stress test).
#[allow(clippy::too_many_arguments)]
pub fn run_subtitle_job_with_engines<D, T, F>(
    cfg: &SubtitleJobConfig,
    decoder: &D,
    translator: &T,
    cancel_flag: &Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<JobRecord>
where
    D: AsrChunkDecoder,
    T: TextTranslator,
    F: FnMut(ProgressEvent),
{
    check_output_conflicts(cfg)?;
    let key = compute_job_key(cfg)?;
    let job_dir = resolve_job_dir(cfg.cache_dir_override.as_deref(), &key.to_hex())?;
    fs::create_dir_all(&job_dir)?;

    let mut record = initial_job_record(&key.to_hex(), &cfg.video_path);
    write_job_record(&job_dir, &record)?;
    let job_start = Instant::now();

    let audio_path = job_dir.join("audio.f32");
    let wal_path = job_dir.join("wal.jsonl");

    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Demux,
        5.0,
        None,
        "extracting 16kHz mono audio",
        &mut on_progress,
    )?;

    let sample_count = if cfg.resume
        && audio_path.is_file()
        && fs::metadata(&audio_path).is_ok_and(|m| m.len() > 0 && m.len().is_multiple_of(4))
    {
        (fs::metadata(&audio_path)?.len() / 4) as usize
    } else {
        extract_pcm(
            &cfg.video_path,
            &audio_path,
            &ExtractOptions {
                audio_track: cfg.audio_track,
                ffmpeg_fallback: cfg.ffmpeg_fallback,
            },
        )
        .map_err(|e| CliError::Media(e.to_string()))?
        .samples as usize
    };

    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Vad,
        15.0,
        None,
        "running VAD speech segmentation",
        &mut on_progress,
    )?;

    let segments = plan_job(&audio_path, &wal_path, cfg.resume, &VadConfig::default())
        .map_err(|e| CliError::Vad(e.to_string()))?;

    let wal_state = if cfg.resume {
        WalState::load(&wal_path)?
    } else {
        WalState::default()
    };
    let wal_writer = WalWriter::resume(&wal_path)?;

    let pcm_16k = load_pcm_16k(&audio_path)?;

    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Asr,
        40.0,
        None,
        "transcribing speech segments",
        &mut on_progress,
    )?;

    let pool = CorePool::detect();
    let wal_mtx = Mutex::new(wal_writer);
    let master = transcribe_segments(
        decoder,
        &pcm_16k,
        &segments,
        cfg.force_lang,
        Some(&wal_state),
        Some(&wal_mtx),
        &pool,
    )?;
    drop(pcm_16k);

    check_cancelled(cancel_flag, &job_dir, &mut record)?;
    update_stage(
        &job_dir,
        &mut record,
        JobStage::Translate,
        75.0,
        None,
        "translating subtitles",
        &mut on_progress,
    )?;

    drop(wal_mtx);
    let wal_state_after_asr = if cfg.resume {
        WalState::load(&wal_path)?
    } else {
        WalState::default()
    };
    let wal_mtx = Mutex::new(WalWriter::resume(&wal_path)?);
    let translated_tracks = translate_transcript(
        translator,
        &master,
        &cfg.target_langs,
        Some(&wal_state_after_asr),
        Some(&wal_mtx),
    )?;

    finalize_outputs(
        cfg,
        &job_dir,
        &mut record,
        &master,
        &translated_tracks,
        sample_count,
        job_start,
        &mut on_progress,
    )
}

/// Re-translates an existing `.srt` / `.vtt` / `.ass` subtitle file into `target_langs`
/// while preserving inline formatting tags (`<i>`, `<b>`, `<u>`, `{\an8}`).
pub fn translate_subtitle_file<T: TextTranslator>(
    input_path: &Path,
    target_langs: &[NllbLangCode],
    formats: &[SubtitleFormat],
    translator: &T,
    src_lang: NllbLangCode,
    overwrite: bool,
    output_dir: Option<&Path>,
) -> Result<Vec<PathBuf>> {
    if !input_path.is_file() {
        return Err(CliError::MissingInput(input_path.to_path_buf()));
    }
    let raw = fs::read_to_string(input_path)?;
    let cues = parse_srt_cues(&raw)?;
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("subtitles");
    let out_dir =
        output_dir.unwrap_or_else(|| input_path.parent().unwrap_or_else(|| Path::new(".")));
    fs::create_dir_all(out_dir)?;

    let mut written = Vec::new();
    let mut audit_tracks = Vec::new();
    let render_opts = RenderOptions {
        overwrite,
        ..RenderOptions::default()
    };

    for &lang in target_langs {
        let mut translated_cues = Vec::with_capacity(cues.len());
        for cue in &cues {
            let joined = cue.lines.join("\n");
            let (masked, tags) = mask_inline_tags(&joined);
            let tr_masked = translator.translate(&masked, src_lang, lang)?;
            let restored = restore_inline_tags(&tr_masked, &tags);
            let lines: Vec<String> = restored.lines().map(str::to_owned).collect();
            let raw_text = lines.join("\n");
            translated_cues.push(SubtitleCue {
                index: cue.index,
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
                lines,
                raw_text,
            });
        }

        for &fmt in formats {
            let out_path = out_dir.join(format!(
                "{stem}.{}.{ext}",
                lang.as_str(),
                ext = fmt.extension()
            ));
            let content = match fmt {
                SubtitleFormat::Srt => render_srt(&translated_cues, render_opts.bom),
                SubtitleFormat::Vtt => render_vtt(&translated_cues),
                SubtitleFormat::Ass => render_ass(
                    &translated_cues,
                    Some(lang.script()),
                    &AssStyleConfig::default(),
                ),
                SubtitleFormat::Json => serde_json::to_string_pretty(&translated_cues)?,
            };
            write_subtitle_file(&out_path, &content, render_opts.overwrite)?;
            written.push(out_path);
        }
        audit_tracks.push((lang.as_str().to_owned(), translated_cues));
    }

    let report = run_post_gen_audit(&written, &audit_tracks, cues.len());
    if !report.audit_passed {
        return Err(CliError::AuditFailed(report.errors.join("; ")));
    }
    Ok(written)
}

#[allow(clippy::too_many_arguments)]
fn finalize_outputs<F>(
    cfg: &SubtitleJobConfig,
    job_dir: &Path,
    record: &mut JobRecord,
    master: &MasterTranscript,
    translated_tracks: &[qhs_translate::TranslatedTrackSegments],
    sample_count: usize,
    job_start: Instant,
    on_progress: &mut F,
) -> Result<JobRecord>
where
    F: FnMut(ProgressEvent),
{
    update_stage(
        job_dir,
        record,
        JobStage::Render,
        90.0,
        Some(0.5),
        "rendering subtitle files",
        on_progress,
    )?;

    let cue_cfg = CueConfig::default();
    let master_cues = segment_master(master, &cue_cfg);

    let out_dir = cfg
        .output_dir
        .as_deref()
        .unwrap_or_else(|| cfg.video_path.parent().unwrap_or_else(|| Path::new(".")));
    fs::create_dir_all(out_dir)?;
    let stem = cfg
        .video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    let render_opts = RenderOptions {
        bom: cfg.bom,
        overwrite: cfg.overwrite,
        ..RenderOptions::default()
    };

    let mut output_files = Vec::new();
    let mut audit_tracks = Vec::new();
    let mut telemetry_tracks = Vec::new();
    let mut cue_counts = BTreeMap::new();

    let audio_dur_secs = (sample_count as f64) / 16_000.0;
    let proc_secs = job_start.elapsed().as_secs_f64();
    let rtf = if audio_dur_secs > 0.0 {
        Some(proc_secs / audio_dur_secs)
    } else {
        None
    };

    for track in translated_tracks {
        let cues = segment_translated(track, Some(master), &cue_cfg);
        cue_counts.insert(track.target_lang.as_str().to_owned(), cues.len());
        audit_tracks.push((track.target_lang.as_str().to_owned(), cues.clone()));
        telemetry_tracks.push(TrackTelemetry {
            lang: track.target_lang,
            cues: cues.clone(),
            no_speech_prob: None,
            rtf: rtf.map(|v| v as f32),
        });

        let master_script = master
            .segments
            .first()
            .and_then(|s| s.detected_lang.nllb_code())
            .map(|c| c.script());

        for &fmt in &cfg.formats {
            if fmt == SubtitleFormat::Json {
                continue;
            }
            let suffix = if cfg.dual {
                format!("{}.dual", track.target_lang.as_str())
            } else {
                track.target_lang.as_str().to_owned()
            };
            let out_path = out_dir.join(format!("{stem}.{suffix}.{}", fmt.extension()));
            let body = if cfg.dual {
                match fmt {
                    SubtitleFormat::Srt => render_dual_srt(
                        &cues,
                        &master_cues,
                        render_opts.dual_target_top,
                        render_opts.bom,
                    ),
                    SubtitleFormat::Vtt => {
                        render_dual_vtt(&cues, &master_cues, render_opts.dual_target_top)
                    }
                    SubtitleFormat::Ass => render_dual_ass(
                        &cues,
                        Some(track.target_lang.script()),
                        &master_cues,
                        master_script,
                        render_opts.dual_target_top,
                        &render_opts.ass_style,
                    ),
                    SubtitleFormat::Json => unreachable!(),
                }
            } else {
                match fmt {
                    SubtitleFormat::Srt => render_srt(&cues, render_opts.bom),
                    SubtitleFormat::Vtt => render_vtt(&cues),
                    SubtitleFormat::Ass => render_ass(
                        &cues,
                        Some(track.target_lang.script()),
                        &render_opts.ass_style,
                    ),
                    SubtitleFormat::Json => unreachable!(),
                }
            };
            write_subtitle_file(&out_path, &body, render_opts.overwrite)?;
            output_files.push(out_path);
        }
    }

    if cfg.formats.contains(&SubtitleFormat::Json) {
        let json_path = out_dir.join(format!("{stem}.qhs.json"));
        let telemetry = JobTelemetry {
            master: master.clone(),
            tracks: telemetry_tracks,
        };
        let body = render_json_telemetry(&telemetry)?;
        write_subtitle_file(&json_path, &body, render_opts.overwrite)?;
        output_files.push(json_path);
    }

    update_stage(
        job_dir,
        record,
        JobStage::Audit,
        98.0,
        Some(0.05),
        "running post-generation precision audit",
        on_progress,
    )?;

    let audit = run_post_gen_audit(&output_files, &audit_tracks, master_cues.len());
    if !audit.audit_passed {
        record.status = JobStatus::Failed;
        record.audit_passed = false;
        record.error = Some(audit.errors.join("; "));
        write_job_record(job_dir, record)?;
        return Err(CliError::AuditFailed(audit.errors.join("; ")));
    }

    let mut detected_langs: Vec<String> = master
        .segments
        .iter()
        .map(|s| s.detected_lang.as_str().to_owned())
        .collect();
    detected_langs.sort();
    detected_langs.dedup();

    let sample_cues: Vec<SampleCue> = audit_tracks
        .first()
        .map(|(_, cues)| {
            cues.iter()
                .take(3)
                .map(|c| SampleCue {
                    index: c.index as usize,
                    start_ms: c.start_ms,
                    end_ms: c.end_ms,
                    text: c.lines.join(" "),
                })
                .collect()
        })
        .unwrap_or_default();

    record.status = JobStatus::Completed;
    record.stage = JobStage::Done;
    record.progress_pct = 100.0;
    record.eta_secs = Some(0.0);
    record.audit_passed = true;
    record.output_files = output_files;
    record.cue_counts = cue_counts;
    record.detected_langs = detected_langs;
    record.rtf = rtf;
    record.sample_cues = sample_cues;
    write_job_record(job_dir, record)?;

    on_progress(ProgressEvent {
        stage: JobStage::Done,
        progress_pct: 100.0,
        eta_secs: Some(0.0),
        message: "completed".to_owned(),
    });

    Ok(record.clone())
}

fn check_output_conflicts(cfg: &SubtitleJobConfig) -> Result<()> {
    if cfg.overwrite {
        return Ok(());
    }
    let out_dir = cfg
        .output_dir
        .as_deref()
        .unwrap_or_else(|| cfg.video_path.parent().unwrap_or_else(|| Path::new(".")));
    let stem = cfg
        .video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    for lang in &cfg.target_langs {
        for &fmt in &cfg.formats {
            if fmt == SubtitleFormat::Json {
                continue;
            }
            let suffix = if cfg.dual {
                format!("{}.dual", lang.as_str())
            } else {
                lang.as_str().to_owned()
            };
            let p = out_dir.join(format!("{stem}.{suffix}.{}", fmt.extension()));
            if p.exists() {
                return Err(CliError::OutputExists(p));
            }
        }
    }
    if cfg.formats.contains(&SubtitleFormat::Json) {
        let p = out_dir.join(format!("{stem}.qhs.json"));
        if p.exists() {
            return Err(CliError::OutputExists(p));
        }
    }
    Ok(())
}

fn initial_job_record(job_id: &str, video_path: &Path) -> JobRecord {
    JobRecord {
        job_id: job_id.to_owned(),
        video_path: video_path.to_path_buf(),
        status: JobStatus::Running,
        stage: JobStage::Queued,
        progress_pct: 0.0,
        eta_secs: None,
        audit_passed: false,
        output_files: Vec::new(),
        cue_counts: BTreeMap::new(),
        detected_langs: Vec::new(),
        rtf: None,
        sample_cues: Vec::new(),
        error: None,
    }
}

fn update_stage<F: FnMut(ProgressEvent)>(
    job_dir: &Path,
    record: &mut JobRecord,
    stage: JobStage,
    progress_pct: f32,
    eta_secs: Option<f64>,
    message: &str,
    on_progress: &mut F,
) -> Result<()> {
    record.stage = stage;
    record.progress_pct = progress_pct;
    record.eta_secs = eta_secs;
    write_job_record(job_dir, record)?;
    on_progress(ProgressEvent {
        stage,
        progress_pct,
        eta_secs,
        message: message.to_owned(),
    });
    Ok(())
}

fn check_cancelled(cancel_flag: &AtomicBool, job_dir: &Path, record: &mut JobRecord) -> Result<()> {
    if cancel_flag.load(Ordering::Relaxed) {
        record.status = JobStatus::Cancelled;
        record.error = Some("cancelled by user".to_owned());
        let _ = write_job_record(job_dir, record);
        return Err(CliError::Cancelled(record.job_id.clone()));
    }
    Ok(())
}

struct PassthroughTranslator;
impl TextTranslator for PassthroughTranslator {
    fn translate(
        &self,
        text: &str,
        _src_lang: NllbLangCode,
        _dst_lang: NllbLangCode,
    ) -> qhs_translate::Result<String> {
        Ok(text.to_owned())
    }
}

/// Parses `.srt` cues (also tolerant of basic `.vtt` timestamps).
pub fn parse_srt_cues(raw: &str) -> Result<Vec<SubtitleCue>> {
    let normalized = raw
        .strip_prefix('\u{FEFF}')
        .unwrap_or(raw)
        .replace("\r\n", "\n");
    let mut cues = Vec::new();
    let mut index = 1usize;
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block.lines().collect();
        if lines.is_empty() {
            continue;
        }
        let Some(arrow_pos) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let timing = lines[arrow_pos];
        let Some((s_str, e_str)) = timing.split_once("-->") else {
            continue;
        };
        let start_ms = parse_ts_ms(s_str.trim())?;
        let end_ms = parse_ts_ms(e_str.split_whitespace().next().unwrap_or("").trim())?;
        let text_lines: Vec<String> = lines[arrow_pos + 1..]
            .iter()
            .map(|l| (*l).to_owned())
            .collect();
        if !text_lines.is_empty() {
            let raw_text = text_lines.join("\n");
            cues.push(SubtitleCue {
                index: index as u32,
                start_ms,
                end_ms,
                lines: text_lines,
                raw_text,
            });
            index += 1;
        }
    }
    Ok(cues)
}

fn parse_ts_ms(ts: &str) -> Result<u64> {
    let clean = ts.replace(',', ".");
    let parts: Vec<&str> = clean.split(':').collect();
    if parts.len() != 3 {
        return Err(CliError::InvalidArgs(format!("invalid timestamp `{ts}`")));
    }
    let h: u64 = parts[0]
        .parse()
        .map_err(|_| CliError::InvalidArgs(format!("invalid hours in `{ts}`")))?;
    let m: u64 = parts[1]
        .parse()
        .map_err(|_| CliError::InvalidArgs(format!("invalid minutes in `{ts}`")))?;
    let (s_str, ms_str) = parts[2].split_once('.').unwrap_or((parts[2], "0"));
    let s: u64 = s_str
        .parse()
        .map_err(|_| CliError::InvalidArgs(format!("invalid seconds in `{ts}`")))?;
    if !ms_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CliError::InvalidArgs(format!("invalid millis in `{ts}`")));
    }
    let ms_padded = format!("{ms_str:0<3}");
    let ms: u64 = ms_padded[..3]
        .parse()
        .map_err(|_| CliError::InvalidArgs(format!("invalid millis in `{ts}`")))?;
    Ok(h * 3_600_000 + m * 60_000 + s * 1_000 + ms)
}

/// Protects inline formatting tags (`<i>`, `<b>`, `<u>`, `{\an8}`) before NLLB-200 calls.
pub fn mask_inline_tags(text: &str) -> (String, Vec<String>) {
    let mut out = String::with_capacity(text.len());
    let mut tags = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(end) = text[i..].find('>')
        {
            let tag = &text[i..=i + end];
            out.push_str(&format!("[[TAG_{}]]", tags.len()));
            tags.push(tag.to_owned());
            i += end + 1;
            continue;
        }
        if text[i..].starts_with("{\\")
            && let Some(end) = text[i..].find('}')
        {
            let tag = &text[i..=i + end];
            out.push_str(&format!("[[TAG_{}]]", tags.len()));
            tags.push(tag.to_owned());
            i += end + 1;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, tags)
}

/// Restores protected inline tags after NLLB-200 translation.
pub fn restore_inline_tags(text: &str, tags: &[String]) -> String {
    let mut out = text.to_owned();
    for (idx, tag) in tags.iter().enumerate() {
        out = out.replace(&format!("[[TAG_{idx}]]"), tag);
    }
    out
}

/// Helper used by `sub_status` to read a range of cues from a generated subtitle file.
pub fn read_cue_slice(path: &Path, offset: usize, limit: usize) -> Result<Vec<SampleCue>> {
    let raw = fs::read_to_string(path)?;
    let cues = parse_srt_cues(&raw)?;
    Ok(cues
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|c| SampleCue {
            index: c.index as usize,
            start_ms: c.start_ms,
            end_ms: c.end_ms,
            text: c.lines.join(" "),
        })
        .collect())
}
