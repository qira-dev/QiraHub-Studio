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

// ============================================================================
// Phase 9 (Batch 9.1): Path Canonicalization & Thread-Safe JobRegistry
// ============================================================================

/// Canonicalizes `input` and `output` paths and enforces regular-file + distinct-path invariants.
///
/// - Rejects empty paths or paths containing NUL bytes (`ERR_INVALID_ARGS`).
/// - Canonicalizes `input` and verifies `metadata().is_file()` (rejecting directories, FIFOs,
///   and device nodes with `CliError::NotRegularFile` / `ERR_NOT_REGULAR_FILE`).
/// - Canonicalizes `output` (resolving existing symlinks or canonicalizing the nearest existing
///   ancestor directory joined with the remaining relative components and file name).
/// - Rejects `canon_in == canon_out` (`CliError::InvalidArgs`).
pub fn canonicalize_io_paths(input: &Path, output: &Path) -> Result<(PathBuf, PathBuf)> {
    validate_raw_path(input, "input")?;
    validate_raw_path(output, "output")?;

    let canon_in = fs::canonicalize(input).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            CliError::MissingInput(input.to_path_buf())
        } else {
            CliError::Io(e)
        }
    })?;
    let in_meta = fs::metadata(&canon_in)?;
    if !in_meta.is_file() {
        return Err(CliError::NotRegularFile(canon_in));
    }

    let canon_out = canonicalize_output_path(output)?;
    if canon_in == canon_out {
        return Err(CliError::InvalidArgs(format!(
            "input and output resolve to the same path: `{}`",
            canon_in.display()
        )));
    }
    Ok((canon_in, canon_out))
}

/// Canonicalizes an output path even when the target file or some parent directories do not yet exist.
pub fn canonicalize_output_path(output: &Path) -> Result<PathBuf> {
    validate_raw_path(output, "output")?;

    if output.file_name().is_none() {
        return Err(CliError::InvalidArgs(format!(
            "output path `{}` has no file name",
            output.display()
        )));
    }

    if let Ok(resolved) = fs::canonicalize(output) {
        return Ok(resolved);
    }

    // Handle dangling symlinks by resolving the symlink target relative to its canonicalized parent.
    if let Ok(meta) = fs::symlink_metadata(output)
        && meta.file_type().is_symlink()
        && let Ok(target) = fs::read_link(output)
    {
        let base_parent = match output.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let joined = if target.is_absolute() {
            target
        } else {
            base_parent.join(target)
        };
        return canonicalize_nonexistent_path(&joined);
    }

    canonicalize_nonexistent_path(output)
}

fn canonicalize_nonexistent_path(path: &Path) -> Result<PathBuf> {
    let abs_candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };

    let mut suffix_components: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = abs_candidate.as_path();
    loop {
        if let Ok(canon) = fs::canonicalize(cursor) {
            let mut out = canon;
            for comp in suffix_components.iter().rev() {
                out.push(comp);
            }
            return Ok(out);
        }
        match (cursor.file_name(), cursor.parent()) {
            (Some(name), Some(parent)) => {
                suffix_components.push(name.to_os_string());
                cursor = parent;
            }
            _ => {
                return Err(CliError::InvalidArgs(format!(
                    "cannot canonicalize output path `{}`",
                    path.display()
                )));
            }
        }
    }
}

fn validate_raw_path(path: &Path, label: &str) -> Result<()> {
    let raw = path.as_os_str();
    if raw.is_empty() {
        return Err(CliError::InvalidArgs(format!("{label} path is empty")));
    }
    if raw.to_string_lossy().contains('\0') {
        return Err(CliError::InvalidArgs(format!(
            "{label} path contains a NUL byte"
        )));
    }
    Ok(())
}

/// Returns the job-scoped temporary `.part` path (`<output>.<job_id>.part`).
pub fn part_path_for(output: &Path, job_id: &str) -> PathBuf {
    let mut os = output.as_os_str().to_os_string();
    os.push(format!(".{job_id}.part"));
    PathBuf::from(os)
}

/// Exact pipeline stage enum for the shared `JobRegistry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegistryStage {
    Queued,
    Probing,
    Decoding,
    Vad,
    Asr,
    Translating,
    Tts,
    Mastering,
    Muxing,
    Verifying,
    Completed,
    Failed,
    Cancelled,
}

impl RegistryStage {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Optional quality/verification telemetry recorded upon job completion.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RegistryJobTelemetry {
    pub audit_passed: bool,
    pub lufs_integrated: Option<f64>,
    pub true_peak_dbtp: Option<f64>,
    pub timeline_drift_ms: Option<f64>,
    pub video_sha256_match: Option<bool>,
    pub dv_preserved: Option<bool>,
    pub hdr10_plus_preserved: Option<bool>,
    pub co64_used: Option<bool>,
    pub mkv_timecode_scale_ns: Option<u64>,
    pub temp_wav_files_created: u64,
}

/// Summary snapshot of an active or terminal job in `JobRegistry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegistryJobSummary {
    pub job_id: String,
    pub job_kind: qhs_core::job::JobKind,
    pub stage: RegistryStage,
    pub progress_pct: f32,
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub part_path: PathBuf,
    pub started_at: String,
    pub updated_at: String,
    pub finished_at: Option<String>,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub telemetry: RegistryJobTelemetry,
}

struct ActiveJobEntry {
    summary: RegistryJobSummary,
    cancel_flag: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct RegistryInner {
    active: std::collections::HashMap<String, ActiveJobEntry>,
    output_locks: std::collections::HashMap<PathBuf, String>,
    completed_ring: std::collections::VecDeque<RegistryJobSummary>,
}

/// Context passed into a `JobRegistry` worker closure.
#[derive(Clone)]
pub struct JobContext {
    job_id: String,
    part_path: PathBuf,
    cancel_flag: Arc<AtomicBool>,
    registry: Arc<JobRegistry>,
}

impl JobContext {
    pub fn job_id(&self) -> &str {
        &self.job_id
    }

    pub fn part_path(&self) -> &Path {
        &self.part_path
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Relaxed)
    }

    pub fn check_cancelled(&self) -> Result<()> {
        if self.is_cancelled() {
            return Err(CliError::Cancelled(self.job_id.clone()));
        }
        Ok(())
    }

    pub fn update_stage(&self, stage: RegistryStage, progress_pct: f32) {
        self.registry
            .update_active_stage(&self.job_id, stage, progress_pct);
    }
}

/// Handle returned to callers after spawning a job in `JobRegistry`.
#[derive(Clone, Debug)]
pub struct JobHandle {
    pub job_id: String,
    pub part_path: PathBuf,
    pub output_path: PathBuf,
}

/// Thread-safe, bounded job registry shared across stdio MCP, HTTP MCP, and CLI runners.
///
/// Enforces:
/// - Per-output canonicalized path lock (`ERR_OUTPUT_BUSY`)
/// - Bounded active concurrency (`max_concurrent_jobs`, `ERR_QUEUE_FULL`)
/// - Bounded `256`-entry ring buffer for completed/failed/cancelled job summaries
/// - Job-scoped `.part` artifacts, `AtomicBool` cancellation, `catch_unwind` recovery,
///   and immediate `JoinHandle` drop on terminal state.
pub struct JobRegistry {
    inner: Mutex<RegistryInner>,
    max_concurrent_jobs: usize,
    ring_capacity: usize,
}

impl JobRegistry {
    pub const DEFAULT_RING_CAPACITY: usize = 256;

    /// Creates a new `JobRegistry` bounded by physical/available CPU cores and a 256-entry ring.
    pub fn new() -> Arc<Self> {
        let cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .max(1);
        Self::with_max_concurrent(cores)
    }

    /// Creates a new `JobRegistry` with an explicit `max_concurrent_jobs` cap (clamped to `>= 1`).
    pub fn with_max_concurrent(max_concurrent_jobs: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(RegistryInner {
                active: std::collections::HashMap::new(),
                output_locks: std::collections::HashMap::new(),
                completed_ring: std::collections::VecDeque::with_capacity(
                    Self::DEFAULT_RING_CAPACITY,
                ),
            }),
            max_concurrent_jobs: max_concurrent_jobs.max(1),
            ring_capacity: Self::DEFAULT_RING_CAPACITY,
        })
    }

    pub fn max_concurrent_jobs(&self) -> usize {
        self.max_concurrent_jobs
    }

    pub fn active_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active
            .len()
    }

    pub fn completed_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .completed_ring
            .len()
    }

    /// Spawns a background job under per-output lock and concurrency cap.
    pub fn spawn_job<F>(
        self: &Arc<Self>,
        job_kind: qhs_core::job::JobKind,
        input_path: PathBuf,
        output_path: PathBuf,
        work: F,
    ) -> Result<JobHandle>
    where
        F: FnOnce(JobContext) -> Result<RegistryJobTelemetry> + Send + 'static,
    {
        let canon_out = canonicalize_output_path(&output_path)?;
        let job_id = generate_job_id();
        let part_path = part_path_for(&canon_out, &job_id);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let now = now_utc_iso8601();

        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.output_locks.contains_key(&canon_out) {
                return Err(CliError::OutputBusy(canon_out));
            }
            if guard.active.len() >= self.max_concurrent_jobs {
                return Err(CliError::QueueFull(self.max_concurrent_jobs));
            }

            let summary = RegistryJobSummary {
                job_id: job_id.clone(),
                job_kind,
                stage: RegistryStage::Queued,
                progress_pct: 0.0,
                input_path,
                output_path: canon_out.clone(),
                part_path: part_path.clone(),
                started_at: now.clone(),
                updated_at: now,
                finished_at: None,
                error_code: None,
                error_message: None,
                telemetry: RegistryJobTelemetry::default(),
            };
            guard.output_locks.insert(canon_out.clone(), job_id.clone());
            guard.active.insert(
                job_id.clone(),
                ActiveJobEntry {
                    summary,
                    cancel_flag: Arc::clone(&cancel_flag),
                    handle: None,
                },
            );
        }

        let reg = Arc::clone(self);
        let worker_job_id = job_id.clone();
        let worker_part = part_path.clone();
        let worker_cancel = Arc::clone(&cancel_flag);
        let spawn_res = std::thread::Builder::new()
            .name(format!("qhs-job-{}", &job_id[..8]))
            .spawn(move || {
                let ctx = JobContext {
                    job_id: worker_job_id.clone(),
                    part_path: worker_part.clone(),
                    cancel_flag: Arc::clone(&worker_cancel),
                    registry: Arc::clone(&reg),
                };

                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(ctx)));

                let (stage, progress, error_code, error_message, telemetry) = match outcome {
                    Ok(Ok(telemetry)) => {
                        if worker_cancel.load(Ordering::Relaxed) {
                            let _ = fs::remove_file(&worker_part);
                            (
                                RegistryStage::Cancelled,
                                0.0,
                                Some("ERR_CANCELLED".to_owned()),
                                Some("job cancelled".to_owned()),
                                RegistryJobTelemetry::default(),
                            )
                        } else {
                            (RegistryStage::Completed, 100.0, None, None, telemetry)
                        }
                    }
                    Ok(Err(err)) => {
                        let _ = fs::remove_file(&worker_part);
                        let is_cancel = matches!(err, CliError::Cancelled(_))
                            || worker_cancel.load(Ordering::Relaxed);
                        let st = if is_cancel {
                            RegistryStage::Cancelled
                        } else {
                            RegistryStage::Failed
                        };
                        (
                            st,
                            0.0,
                            Some(err.error_code().to_owned()),
                            Some(err.to_string()),
                            RegistryJobTelemetry::default(),
                        )
                    }
                    Err(panic_payload) => {
                        let _ = fs::remove_file(&worker_part);
                        let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                            (*s).to_owned()
                        } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "worker thread panicked".to_owned()
                        };
                        (
                            RegistryStage::Failed,
                            0.0,
                            Some("ERR_INTERNAL".to_owned()),
                            Some(format!("internal worker panic: {msg}")),
                            RegistryJobTelemetry::default(),
                        )
                    }
                };

                reg.finish_job(
                    &worker_job_id,
                    stage,
                    progress,
                    error_code,
                    error_message,
                    telemetry,
                );
            });

        match spawn_res {
            Ok(handle) => {
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = guard.active.get_mut(&job_id) {
                    // Only store handle if the job has not already finished and been moved.
                    entry.handle = Some(handle);
                } else {
                    drop(handle);
                }
                Ok(JobHandle {
                    job_id,
                    part_path,
                    output_path: canon_out,
                })
            }
            Err(e) => {
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                guard.output_locks.remove(&canon_out);
                guard.active.remove(&job_id);
                let _ = fs::remove_file(&part_path);
                Err(CliError::Io(e))
            }
        }
    }

    fn update_active_stage(&self, job_id: &str, stage: RegistryStage, progress_pct: f32) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.active.get_mut(job_id) {
            entry.summary.stage = stage;
            entry.summary.progress_pct = progress_pct.clamp(0.0, 100.0);
            entry.summary.updated_at = now_utc_iso8601();
        }
    }

    fn finish_job(
        &self,
        job_id: &str,
        stage: RegistryStage,
        progress_pct: f32,
        error_code: Option<String>,
        error_message: Option<String>,
        telemetry: RegistryJobTelemetry,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut entry) = guard.active.remove(job_id) {
            guard.output_locks.remove(&entry.summary.output_path);
            // Drop JoinHandle immediately on terminal state so no OS handle/lock lingers.
            drop(entry.handle.take());
            let now = now_utc_iso8601();
            entry.summary.stage = stage;
            entry.summary.progress_pct = progress_pct;
            entry.summary.updated_at = now.clone();
            entry.summary.finished_at = Some(now);
            entry.summary.error_code = error_code;
            entry.summary.error_message = error_message;
            entry.summary.telemetry = telemetry;
            if guard.completed_ring.len() >= self.ring_capacity {
                guard.completed_ring.pop_front();
            }
            guard.completed_ring.push_back(entry.summary);
        }
    }

    /// Requests cancellation of an active job and removes its `.part` artifact if present.
    pub fn cancel(&self, job_id: &str) -> Result<RegistryJobSummary> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.active.get_mut(job_id) {
            entry.cancel_flag.store(true, Ordering::SeqCst);
            entry.summary.updated_at = now_utc_iso8601();
            let _ = fs::remove_file(&entry.summary.part_path);
            return Ok(entry.summary.clone());
        }
        if let Some(done) = guard
            .completed_ring
            .iter()
            .rev()
            .find(|s| s.job_id == job_id)
        {
            return Ok(done.clone());
        }
        Err(CliError::JobNotFound(job_id.to_owned()))
    }

    /// Queries the current summary for an active or recently completed job.
    pub fn status(&self, job_id: &str) -> Result<RegistryJobSummary> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.active.get(job_id) {
            return Ok(entry.summary.clone());
        }
        if let Some(done) = guard
            .completed_ring
            .iter()
            .rev()
            .find(|s| s.job_id == job_id)
        {
            return Ok(done.clone());
        }
        Err(CliError::JobNotFound(job_id.to_owned()))
    }

    /// Waits up to `timeout` for a job to reach a terminal state.
    pub fn wait_for_job(
        &self,
        job_id: &str,
        timeout: std::time::Duration,
    ) -> Result<RegistryJobSummary> {
        let deadline = Instant::now() + timeout;
        loop {
            let summary = self.status(job_id)?;
            if summary.stage.is_terminal() {
                return Ok(summary);
            }
            if Instant::now() >= deadline {
                return Ok(summary);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Signals cancellation to all active jobs and cleans up any remaining `.part` files.
    pub fn shutdown_cleanup(&self) {
        let mut handles = Vec::new();
        let mut part_paths = Vec::new();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            for entry in guard.active.values_mut() {
                entry.cancel_flag.store(true, Ordering::SeqCst);
                part_paths.push(entry.summary.part_path.clone());
                if let Some(h) = entry.handle.take() {
                    handles.push(h);
                }
            }
        }
        for h in handles {
            let _ = h.join();
        }
        for p in part_paths {
            let _ = fs::remove_file(p);
        }
    }
}

fn generate_job_id() -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let mut bytes = [0u8; 16];
    if getrandom::getrandom(&mut bytes).is_err() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed) as u128;
        let combined = nanos ^ (seq << 64);
        bytes = combined.to_le_bytes();
    }
    let mut hex = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn now_utc_iso8601() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[cfg(test)]
mod batch_9_1_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn canonicalize_rejects_missing_non_regular_and_same_path() {
        let dir = std::env::temp_dir().join(format!("qhs_canon_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let input = dir.join("in.mp4");
        fs::write(&input, b"dummy").unwrap();
        let output = dir.join("out.srt");

        let (cin, cout) = canonicalize_io_paths(&input, &output).unwrap();
        assert_eq!(cin, fs::canonicalize(&input).unwrap());
        assert_eq!(cout, fs::canonicalize(&dir).unwrap().join("out.srt"));

        // Rejects directory as input (ERR_NOT_REGULAR_FILE)
        let err = canonicalize_io_paths(&dir, &output).unwrap_err();
        assert_eq!(err.error_code(), "ERR_NOT_REGULAR_FILE");

        // Rejects same path via relative `./` or `../`
        let same_rel = dir.join(".").join("in.mp4");
        let err_same = canonicalize_io_paths(&input, &same_rel).unwrap_err();
        assert_eq!(err_same.error_code(), "ERR_INVALID_ARGS");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn job_registry_bounds_ring_to_256_entries() {
        let reg = JobRegistry::with_max_concurrent(4);
        let dir = std::env::temp_dir().join(format!("qhs_ring_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.mp4");
        fs::write(&input, b"dummy").unwrap();

        let mut last_id = String::new();
        for idx in 0..260 {
            let out = dir.join(format!("out_{idx}.srt"));
            let handle = reg
                .spawn_job(qhs_core::job::JobKind::Sub, input.clone(), out, |ctx| {
                    ctx.update_stage(RegistryStage::Verifying, 95.0);
                    Ok(RegistryJobTelemetry {
                        audit_passed: true,
                        ..Default::default()
                    })
                })
                .unwrap();
            assert_eq!(handle.job_id.len(), 32);
            last_id = handle.job_id.clone();
            let done = reg
                .wait_for_job(&handle.job_id, Duration::from_secs(2))
                .unwrap();
            assert_eq!(done.stage, RegistryStage::Completed);
            assert!(done.telemetry.audit_passed);
        }
        assert_eq!(reg.completed_count(), 256);
        assert!(reg.status(&last_id).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }
}
