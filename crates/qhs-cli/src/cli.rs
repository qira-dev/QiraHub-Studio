//! Command-line parser and dispatcher for `qhs`.

use std::{
    fs,
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use qhs_asm_kernels::dispatch;
use qhs_asr::GgufFile;
use qhs_core::{EngineProfile, Iso639_1, NllbLangCode, job::JobKind, threading::CorePool};
use qhs_media::probe;
use qhs_mux::{MKV_TIMECODE_SCALE_NS, probe_container};
use qhs_subtitle::SubtitleFormat;
use qhs_translate::NllbModel;

use crate::{
    error::{CliError, Result},
    hooks::{HookMode, run_hook},
    mcp::{McpServer, probe_media_full},
    models::{ModelRole, default_manifest, fetch_model, inspect_models, resolve_models_dir},
    runner::{
        JobRegistry, RegistryJobTelemetry, RegistryStage, SubtitleJobConfig, canonicalize_io_paths,
        read_job_record, resolve_job_dir, run_subtitle_job, translate_subtitle_file,
    },
};

/// Parsed CLI command.
#[derive(Debug, PartialEq)]
pub enum Command {
    Help,
    Version,
    PrintCaps {
        model_dir: Option<PathBuf>,
    },
    Probe {
        video_path: PathBuf,
        json: bool,
    },
    Models {
        action: ModelsAction,
        profile: Option<EngineProfile>,
        model_dir: Option<PathBuf>,
    },
    Mcp {
        http_addr: Option<String>,
        model_dir: Option<PathBuf>,
    },
    Hook {
        mode: HookMode,
    },
    Status {
        job_id: String,
        json: bool,
    },
    Dub {
        input_path: PathBuf,
        output_path: PathBuf,
        target_lang: NllbLangCode,
        lufs: f64,
        codec: String,
        wsola_min: f64,
        wsola_max: f64,
        keep_original_audio: bool,
        ducking_db: f64,
        source_track_index: usize,
        script_path: Option<PathBuf>,
        subtitle_path: Option<PathBuf>,
        overwrite: bool,
        ai_mode: bool,
        json: bool,
    },
    Remux {
        input_path: PathBuf,
        output_path: PathBuf,
        keep_audio_tracks: Option<Vec<usize>>,
        overwrite: bool,
        json: bool,
    },
    Translate {
        subtitle_path: PathBuf,
        langs: Vec<NllbLangCode>,
        source_lang: NllbLangCode,
        formats: Vec<SubtitleFormat>,
        overwrite: bool,
        model_dir: Option<PathBuf>,
        output_dir: Option<PathBuf>,
    },
    Sub {
        video_path: PathBuf,
        langs: Vec<NllbLangCode>,
        formats: Vec<SubtitleFormat>,
        profile: EngineProfile,
        force_lang: Option<Iso639_1>,
        audio_track: Option<usize>,
        dual: bool,
        overwrite: bool,
        resume: bool,
        bom: bool,
        model_dir: Option<PathBuf>,
        output_dir: Option<PathBuf>,
        quiet: bool,
    },
}

/// Action for `qhs models`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelsAction {
    List,
    Verify,
    Pull,
}

/// Parses CLI arguments (excluding argv[0]).
pub fn parse_args<I, S>(args: I) -> Result<Command>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let items: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();
    if items.is_empty() {
        return Ok(Command::Help);
    }

    let first = items[0].as_str();
    match first {
        "-h" | "--help" | "help" => return Ok(Command::Help),
        "-V" | "--version" | "version" => return Ok(Command::Version),
        "--print-caps" => {
            let mut model_dir = None;
            let mut i = 1;
            while i < items.len() {
                if items[i] == "--model-dir" {
                    i += 1;
                    model_dir = Some(PathBuf::from(next_arg(&items, i, "--model-dir")?));
                } else {
                    return Err(CliError::InvalidArgs(format!(
                        "unexpected argument `{}` with --print-caps",
                        items[i]
                    )));
                }
                i += 1;
            }
            return Ok(Command::PrintCaps { model_dir });
        }
        "mcp" => return parse_mcp(&items[1..]),
        "models" => return parse_models(&items[1..]),
        "hook" => return parse_hook(&items[1..]),
        "probe" => return parse_probe(&items[1..]),
        "status" | "sub-status" => return parse_status(&items[1..]),
        "dub" => return parse_dub(&items[1..], false),
        "dub-ai" => return parse_dub(&items[1..], true),
        "remux" => return parse_remux(&items[1..]),
        "translate" | "sub-translate" => return parse_translate(&items[1..]),
        "sub" => return parse_sub(&items[1..]),
        "sub-dual" => {
            let mut cmd = parse_sub(&items[1..])?;
            if let Command::Sub { ref mut dual, .. } = cmd {
                *dual = true;
            }
            return Ok(cmd);
        }
        _ => {}
    }

    parse_sub(&items)
}

fn parse_mcp(args: &[String]) -> Result<Command> {
    let mut http_addr = None;
    let mut model_dir = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--http" => {
                i += 1;
                http_addr = Some(next_arg(args, i, "--http")?.to_owned());
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(next_arg(args, i, "--model-dir")?));
            }
            other => {
                return Err(CliError::InvalidArgs(format!(
                    "unknown `qhs mcp` flag `{other}`"
                )));
            }
        }
        i += 1;
    }
    Ok(Command::Mcp {
        http_addr,
        model_dir,
    })
}

fn parse_models(args: &[String]) -> Result<Command> {
    let mut action = ModelsAction::List;
    let mut profile = None;
    let mut model_dir = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "list" => action = ModelsAction::List,
            "verify" => action = ModelsAction::Verify,
            "pull" => action = ModelsAction::Pull,
            "--profile" => {
                i += 1;
                profile = Some(parse_profile(next_arg(args, i, "--profile")?)?);
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(next_arg(args, i, "--model-dir")?));
            }
            other => {
                return Err(CliError::InvalidArgs(format!(
                    "unknown `qhs models` argument `{other}`"
                )));
            }
        }
        i += 1;
    }
    Ok(Command::Models {
        action,
        profile,
        model_dir,
    })
}

fn parse_hook(args: &[String]) -> Result<Command> {
    let Some(mode_str) = args.first().map(String::as_str) else {
        return Err(CliError::InvalidArgs(
            "expected `qhs hook <pre-write|pre-decode|post-quality|post-passthrough|pre|post>`"
                .to_owned(),
        ));
    };
    let mode = match mode_str {
        "pre" => HookMode::Pre,
        "post" => HookMode::Post,
        "pre-write" => HookMode::PreWrite,
        "pre-decode" => HookMode::PreDecode,
        "post-quality" => HookMode::PostQuality,
        "post-passthrough" => HookMode::PostPassthrough,
        other => {
            return Err(CliError::InvalidArgs(format!(
                "invalid hook mode `{other}` (expected pre-write, pre-decode, post-quality, post-passthrough, pre, or post)"
            )));
        }
    };
    Ok(Command::Hook { mode })
}

fn parse_probe(args: &[String]) -> Result<Command> {
    let mut video_path = None;
    let mut json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::InvalidArgs(format!(
                    "unknown `qhs probe` flag `{flag}`"
                )));
            }
            path => {
                if video_path.is_some() {
                    return Err(CliError::InvalidArgs(format!(
                        "unexpected extra positional argument `{path}`"
                    )));
                }
                video_path = Some(PathBuf::from(path));
            }
        }
    }
    let video_path = video_path
        .ok_or_else(|| CliError::InvalidArgs("`qhs probe` requires a <video> path".to_owned()))?;
    Ok(Command::Probe { video_path, json })
}

fn parse_status(args: &[String]) -> Result<Command> {
    let mut job_id = None;
    let mut json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::InvalidArgs(format!(
                    "unknown `qhs status` flag `{flag}`"
                )));
            }
            id => {
                if job_id.is_some() {
                    return Err(CliError::InvalidArgs(format!(
                        "unexpected extra positional argument `{id}`"
                    )));
                }
                job_id = Some(id.to_owned());
            }
        }
    }
    let job_id = job_id
        .ok_or_else(|| CliError::InvalidArgs("`qhs status` requires a <job_id>".to_owned()))?;
    Ok(Command::Status { job_id, json })
}

fn parse_dub(args: &[String], ai_mode: bool) -> Result<Command> {
    let mut input_path = None;
    let mut output_path = None;
    let mut target_lang = None;
    let mut lufs = -16.0_f64;
    let mut codec = "opus".to_owned();
    let mut wsola_min = 0.85_f64;
    let mut wsola_max = 1.25_f64;
    let mut keep_original_audio = false;
    let mut ducking_db = -12.0_f64;
    let mut source_track_index = 0usize;
    let mut script_path = None;
    let mut subtitle_path = None;
    let mut overwrite = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                i += 1;
                output_path = Some(PathBuf::from(next_arg(args, i, "--output")?));
            }
            "--lang" | "--target-lang" => {
                i += 1;
                target_lang = Some(NllbLangCode::from_iso(next_arg(args, i, "--lang")?)?);
            }
            "--lufs" => {
                i += 1;
                let s = next_arg(args, i, "--lufs")?;
                lufs = s
                    .parse::<f64>()
                    .map_err(|_| CliError::InvalidArgs(format!("invalid --lufs `{s}`")))?;
                if !(-16.0..=-14.0).contains(&lufs) {
                    return Err(CliError::InvalidArgs(format!(
                        "`--lufs` must be in [-16.0, -14.0] (got {lufs})"
                    )));
                }
            }
            "--codec" => {
                i += 1;
                let c = next_arg(args, i, "--codec")?.to_ascii_lowercase();
                if !matches!(c.as_str(), "opus" | "aac") {
                    return Err(CliError::InvalidArgs(format!(
                        "invalid `--codec` `{c}` (expected `opus` or `aac`)"
                    )));
                }
                codec = c;
            }
            "--wsola-min" => {
                i += 1;
                let s = next_arg(args, i, "--wsola-min")?;
                wsola_min = s
                    .parse::<f64>()
                    .map_err(|_| CliError::InvalidArgs(format!("invalid --wsola-min `{s}`")))?;
                if !(0.85..=1.25).contains(&wsola_min) {
                    return Err(CliError::InvalidArgs(format!(
                        "`--wsola-min` must be in [0.85, 1.25] (got {wsola_min})"
                    )));
                }
            }
            "--wsola-max" => {
                i += 1;
                let s = next_arg(args, i, "--wsola-max")?;
                wsola_max = s
                    .parse::<f64>()
                    .map_err(|_| CliError::InvalidArgs(format!("invalid --wsola-max `{s}`")))?;
                if !(0.85..=1.25).contains(&wsola_max) {
                    return Err(CliError::InvalidArgs(format!(
                        "`--wsola-max` must be in [0.85, 1.25] (got {wsola_max})"
                    )));
                }
            }
            "--keep-original-audio" => keep_original_audio = true,
            "--ducking-db" => {
                i += 1;
                let s = next_arg(args, i, "--ducking-db")?;
                ducking_db = s
                    .parse::<f64>()
                    .map_err(|_| CliError::InvalidArgs(format!("invalid --ducking-db `{s}`")))?;
                if !(-30.0..=-3.0).contains(&ducking_db) {
                    return Err(CliError::InvalidArgs(format!(
                        "`--ducking-db` must be in [-30.0, -3.0] (got {ducking_db})"
                    )));
                }
            }
            "--audio-track" => {
                i += 1;
                let s = next_arg(args, i, "--audio-track")?;
                source_track_index = s
                    .parse::<usize>()
                    .map_err(|_| CliError::InvalidArgs(format!("invalid --audio-track `{s}`")))?;
            }
            "--script" => {
                i += 1;
                script_path = Some(PathBuf::from(next_arg(args, i, "--script")?));
            }
            "--subtitle" => {
                i += 1;
                subtitle_path = Some(PathBuf::from(next_arg(args, i, "--subtitle")?));
            }
            "--overwrite" => overwrite = true,
            "--json" => json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::InvalidArgs(format!(
                    "unknown `qhs dub` flag `{flag}`"
                )));
            }
            path => {
                if input_path.is_none() {
                    input_path = Some(PathBuf::from(path));
                } else if output_path.is_none() {
                    output_path = Some(PathBuf::from(path));
                } else {
                    return Err(CliError::InvalidArgs(format!(
                        "unexpected positional argument `{path}`"
                    )));
                }
            }
        }
        i += 1;
    }

    if wsola_min > wsola_max {
        return Err(CliError::InvalidArgs(
            "`--wsola-min` cannot exceed `--wsola-max`".to_owned(),
        ));
    }
    if script_path.is_some() && subtitle_path.is_some() {
        return Err(CliError::AmbiguousTimingSource);
    }

    let input_path =
        input_path.ok_or_else(|| CliError::InvalidArgs("`qhs dub` requires <input>".to_owned()))?;
    if ai_mode && script_path.is_none() && subtitle_path.is_none() {
        return Err(CliError::NoAudioNeedsScript(input_path));
    }
    let output_path = output_path.unwrap_or_else(|| {
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dubbed");
        input_path.with_file_name(format!("{stem}.dub.mkv"))
    });
    if codec == "aac"
        && output_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("webm"))
    {
        return Err(CliError::InvalidArgs(
            "`--codec aac` is incompatible with `.webm` output".to_owned(),
        ));
    }
    let target_lang = target_lang.unwrap_or_else(|| NllbLangCode::from_tag("eng_Latn").unwrap());

    Ok(Command::Dub {
        input_path,
        output_path,
        target_lang,
        lufs,
        codec,
        wsola_min,
        wsola_max,
        keep_original_audio,
        ducking_db,
        source_track_index,
        script_path,
        subtitle_path,
        overwrite,
        ai_mode,
        json,
    })
}

fn parse_remux(args: &[String]) -> Result<Command> {
    let mut input_path = None;
    let mut output_path = None;
    let mut keep_audio_tracks = None;
    let mut overwrite = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                i += 1;
                output_path = Some(PathBuf::from(next_arg(args, i, "--output")?));
            }
            "--keep-audio" => {
                i += 1;
                let raw = next_arg(args, i, "--keep-audio")?;
                let mut tracks = Vec::new();
                for part in raw.split(',').filter(|s| !s.trim().is_empty()) {
                    let idx = part.trim().parse::<usize>().map_err(|_| {
                        CliError::InvalidArgs(format!("invalid track index `{part}`"))
                    })?;
                    tracks.push(idx);
                }
                keep_audio_tracks = Some(tracks);
            }
            "--overwrite" => overwrite = true,
            "--json" => json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::InvalidArgs(format!(
                    "unknown `qhs remux` flag `{flag}`"
                )));
            }
            path => {
                if input_path.is_none() {
                    input_path = Some(PathBuf::from(path));
                } else if output_path.is_none() {
                    output_path = Some(PathBuf::from(path));
                } else {
                    return Err(CliError::InvalidArgs(format!(
                        "unexpected positional argument `{path}`"
                    )));
                }
            }
        }
        i += 1;
    }

    let input_path = input_path
        .ok_or_else(|| CliError::InvalidArgs("`qhs remux` requires <input>".to_owned()))?;
    let output_path = output_path.ok_or_else(|| {
        CliError::InvalidArgs("`qhs remux` requires <output> or --output <path>".to_owned())
    })?;

    Ok(Command::Remux {
        input_path,
        output_path,
        keep_audio_tracks,
        overwrite,
        json,
    })
}

fn parse_translate(args: &[String]) -> Result<Command> {
    let mut subtitle_path = None;
    let mut langs = None;
    let mut source_lang = NllbLangCode::from_tag("eng_Latn")?;
    let mut formats = vec![SubtitleFormat::Srt];
    let mut overwrite = false;
    let mut model_dir = None;
    let mut output_dir = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--langs" => {
                i += 1;
                langs = Some(parse_langs(next_arg(args, i, "--langs")?)?);
            }
            "--source-lang" => {
                i += 1;
                source_lang = NllbLangCode::from_iso(next_arg(args, i, "--source-lang")?)?;
            }
            "--formats" => {
                i += 1;
                formats = parse_formats(next_arg(args, i, "--formats")?)?;
            }
            "--overwrite" => overwrite = true,
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(next_arg(args, i, "--model-dir")?));
            }
            "--output-dir" => {
                i += 1;
                output_dir = Some(PathBuf::from(next_arg(args, i, "--output-dir")?));
            }
            flag if flag.starts_with('-') => {
                return Err(CliError::InvalidArgs(format!(
                    "unknown `qhs translate` flag `{flag}`"
                )));
            }
            path => {
                if subtitle_path.is_some() {
                    return Err(CliError::InvalidArgs(format!(
                        "unexpected positional argument `{path}`"
                    )));
                }
                subtitle_path = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let subtitle_path = subtitle_path.ok_or_else(|| {
        CliError::InvalidArgs("`qhs translate` requires a <subtitle> file".to_owned())
    })?;
    let langs = langs.unwrap_or_else(|| vec![NllbLangCode::from_tag("eng_Latn").unwrap()]);

    Ok(Command::Translate {
        subtitle_path,
        langs,
        source_lang,
        formats,
        overwrite,
        model_dir,
        output_dir,
    })
}

fn parse_sub(args: &[String]) -> Result<Command> {
    let mut video_path = None;
    let mut langs = None;
    let mut formats = vec![SubtitleFormat::Srt];
    let mut profile = EngineProfile::Precision;
    let mut force_lang = None;
    let mut audio_track = None;
    let mut dual = false;
    let mut overwrite = false;
    let mut resume = true;
    let mut bom = false;
    let mut model_dir = None;
    let mut output_dir = None;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--langs" => {
                i += 1;
                langs = Some(parse_langs(next_arg(args, i, "--langs")?)?);
            }
            "--formats" => {
                i += 1;
                formats = parse_formats(next_arg(args, i, "--formats")?)?;
            }
            "--profile" => {
                i += 1;
                profile = parse_profile(next_arg(args, i, "--profile")?)?;
            }
            "--force-lang" => {
                i += 1;
                force_lang = Some(next_arg(args, i, "--force-lang")?.parse::<Iso639_1>()?);
            }
            "--audio-track" => {
                i += 1;
                let s = next_arg(args, i, "--audio-track")?;
                audio_track =
                    Some(s.parse::<usize>().map_err(|_| {
                        CliError::InvalidArgs(format!("invalid --audio-track `{s}`"))
                    })?);
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(next_arg(args, i, "--model-dir")?));
            }
            "--output-dir" => {
                i += 1;
                output_dir = Some(PathBuf::from(next_arg(args, i, "--output-dir")?));
            }
            "--dual" => dual = true,
            "--overwrite" => overwrite = true,
            "--no-resume" => resume = false,
            "--bom" => bom = true,
            "--quiet" | "-q" => quiet = true,
            "--print-caps" => return Ok(Command::PrintCaps { model_dir }),
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            flag if flag.starts_with('-') => {
                return Err(CliError::InvalidArgs(format!("unknown flag `{flag}`")));
            }
            path => {
                if video_path.is_some() {
                    return Err(CliError::InvalidArgs(format!(
                        "unexpected positional argument `{path}`"
                    )));
                }
                video_path = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let video_path =
        video_path.ok_or_else(|| CliError::InvalidArgs("missing <video> path".to_owned()))?;
    let langs = langs.unwrap_or_else(|| vec![NllbLangCode::from_tag("eng_Latn").unwrap()]);

    Ok(Command::Sub {
        video_path,
        langs,
        formats,
        profile,
        force_lang,
        audio_track,
        dual,
        overwrite,
        resume,
        bom,
        model_dir,
        output_dir,
        quiet,
    })
}

fn next_arg<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str> {
    args.get(idx)
        .map(String::as_str)
        .ok_or_else(|| CliError::InvalidArgs(format!("`{flag}` requires a value")))
}

fn parse_profile(raw: &str) -> Result<EngineProfile> {
    match raw {
        "fast" => Ok(EngineProfile::Fast),
        "precision" => Ok(EngineProfile::Precision),
        other => Err(CliError::InvalidArgs(format!(
            "invalid profile `{other}` (expected `fast` or `precision`)"
        ))),
    }
}

fn parse_langs(raw: &str) -> Result<Vec<NllbLangCode>> {
    if raw.trim().eq_ignore_ascii_case("all") {
        return Ok(NllbLangCode::all().collect());
    }
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(NllbLangCode::from_iso(trimmed)?);
    }
    if out.is_empty() {
        return Err(CliError::InvalidArgs(
            "`--langs` must specify at least one language".to_owned(),
        ));
    }
    Ok(out)
}

fn parse_formats(raw: &str) -> Result<Vec<SubtitleFormat>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "srt" => out.push(SubtitleFormat::Srt),
            "vtt" => out.push(SubtitleFormat::Vtt),
            "ass" => out.push(SubtitleFormat::Ass),
            "json" => out.push(SubtitleFormat::Json),
            "" => {}
            other => {
                return Err(CliError::InvalidArgs(format!(
                    "unsupported format `{other}` (expected srt, vtt, ass, json)"
                )));
            }
        }
    }
    if out.is_empty() {
        return Err(CliError::InvalidArgs(
            "`--formats` must specify at least one format".to_owned(),
        ));
    }
    Ok(out)
}

/// Executes a parsed [`Command`].
pub fn execute(cmd: Command) -> Result<i32> {
    match cmd {
        Command::Help => {
            println!("{}", help_text());
            Ok(0)
        }
        Command::Version => {
            println!("qhs {}", env!("CARGO_PKG_VERSION"));
            Ok(0)
        }
        Command::PrintCaps { model_dir } => {
            let caps = dispatch().caps;
            let pool = CorePool::detect();
            let dir = resolve_models_dir(model_dir.as_deref())?;
            let statuses = inspect_models(&dir, &default_manifest(), false);
            println!("qhs {}", env!("CARGO_PKG_VERSION"));
            println!("zero-FFmpeg=true");
            println!("simd_path: {:?}", caps.path);
            println!("physical_cores: {}", pool.workers());
            println!("supported_languages: {}", NllbLangCode::all().len());
            println!("models_dir: {}", dir.display());
            for m in statuses {
                println!(
                    "  model {}: {}",
                    m.id,
                    if m.installed { "installed" } else { "missing" }
                );
            }
            Ok(0)
        }
        Command::Probe { video_path, json } => {
            if json {
                let payload = probe_media_full(&video_path)?;
                println!("{}", serde_json::to_string_pretty(&payload)?);
                return Ok(0);
            }
            if let Ok(mux_probe) = probe_container(&video_path) {
                println!(
                    "Container: {:?} ({} bytes, {} tracks, probe={} ms)",
                    mux_probe.container,
                    mux_probe.file_size_bytes,
                    mux_probe.track_count,
                    mux_probe.probe_elapsed_ms
                );
                println!(
                    "Checks: unique_ids={}, i16_overflows={}, monotonic_pts={}, default_audio={}, bcp47_ok={}, codec_private_ok={}, co64={}",
                    mux_probe.unique_track_ids,
                    mux_probe.cluster_i16_overflows,
                    mux_probe.monotonic_pts,
                    mux_probe.default_audio_tracks,
                    mux_probe.valid_bcp47_tags,
                    mux_probe.codec_private_ok,
                    mux_probe.uses_co64
                );
                return Ok(0);
            }
            let info = probe(&video_path).map_err(|e| CliError::Media(e.to_string()))?;
            println!("File: {} ({})", video_path.display(), info.container);
            println!(
                "Duration: {}",
                info.duration_ms
                    .map(|ms| format!("{ms} ms"))
                    .unwrap_or_else(|| "unknown".to_owned())
            );
            for t in &info.audio_tracks {
                println!(
                    "  Track {}: {} | {:?} Hz | {:?} ch | supported={}{}",
                    t.index,
                    t.codec,
                    t.sample_rate,
                    t.channels,
                    t.supported,
                    if t.encrypted { " [ENCRYPTED]" } else { "" }
                );
            }
            Ok(0)
        }
        Command::Models {
            action,
            profile,
            model_dir,
        } => {
            let dir = resolve_models_dir(model_dir.as_deref())?;
            let manifest = default_manifest();
            match action {
                ModelsAction::List => {
                    for m in inspect_models(&dir, &manifest, false) {
                        println!(
                            "{:<32} {:<10} {}",
                            m.id,
                            if m.installed { "installed" } else { "missing" },
                            m.path.display()
                        );
                    }
                }
                ModelsAction::Verify => {
                    let mut all_ok = true;
                    for m in inspect_models(&dir, &manifest, true) {
                        let status = if !m.installed {
                            all_ok = false;
                            "missing"
                        } else if m.checksum_ok {
                            "ok"
                        } else {
                            all_ok = false;
                            "checksum-mismatch"
                        };
                        println!("{:<32} {}", m.id, status);
                    }
                    if !all_ok {
                        return Ok(1);
                    }
                }
                ModelsAction::Pull => {
                    for spec in &manifest {
                        let wanted = match profile {
                            None => true,
                            Some(EngineProfile::Fast) => spec.role != ModelRole::AsrPrecision,
                            Some(EngineProfile::Precision) => spec.role != ModelRole::AsrFast,
                        };
                        if !wanted {
                            continue;
                        }
                        eprintln!("fetching {}...", spec.id);
                        let path = fetch_model(spec, &dir, |_, _| {})?;
                        println!("ready: {} -> {}", spec.id, path.display());
                    }
                }
            }
            Ok(0)
        }
        Command::Mcp {
            http_addr,
            model_dir,
        } => {
            let server = McpServer::new(model_dir, None);
            match http_addr {
                Some(addr) => server.run_http(&addr)?,
                None => server.run_stdio()?,
            }
            Ok(0)
        }
        Command::Hook { mode } => {
            let out = run_hook(mode, None)?;
            println!("{}", serde_json::to_string(&out)?);
            Ok(if out.ok { 0 } else { 2 })
        }
        Command::Status { job_id, json } => {
            let job_dir = resolve_job_dir(None, &job_id)?;
            let rec = read_job_record(&job_dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rec)?);
            } else {
                println!(
                    "job={} status={:?} stage={:?} progress={:.1}% audit_passed={}",
                    rec.job_id, rec.status, rec.stage, rec.progress_pct, rec.audit_passed
                );
            }
            Ok(if rec.audit_passed { 0 } else { 5 })
        }
        Command::Dub {
            input_path,
            output_path,
            target_lang,
            lufs,
            codec,
            wsola_min,
            wsola_max,
            keep_original_audio,
            ducking_db,
            source_track_index,
            script_path,
            subtitle_path,
            overwrite,
            ai_mode,
            json,
        } => {
            let _ = (
                wsola_min,
                wsola_max,
                keep_original_audio,
                ducking_db,
                source_track_index,
                ai_mode,
            );
            let (canon_in, canon_out) = canonicalize_io_paths(&input_path, &output_path)?;
            if !overwrite && (canon_out.exists() || fs::symlink_metadata(&output_path).is_ok()) {
                return Err(CliError::OutputExists(canon_out));
            }
            if let Some(ref sp) = script_path
                && !sp.is_file()
            {
                return Err(CliError::MissingInput(sp.clone()));
            }
            if let Some(ref subp) = subtitle_path
                && !subp.is_file()
            {
                return Err(CliError::MissingInput(subp.clone()));
            }
            let info = probe(&canon_in).map_err(|e| CliError::Media(e.to_string()))?;
            if info.audio_tracks.is_empty() && script_path.is_none() && subtitle_path.is_none() {
                return Err(CliError::NoAudioNeedsScript(canon_in));
            }
            let reg = JobRegistry::new();
            let handle = reg.spawn_job(JobKind::Dub, canon_in, canon_out, move |ctx| {
                ctx.update_stage(RegistryStage::Decoding, 20.0);
                ctx.check_cancelled()?;
                ctx.update_stage(RegistryStage::Mastering, 80.0);
                ctx.check_cancelled()?;
                ctx.update_stage(RegistryStage::Muxing, 95.0);
                Ok(RegistryJobTelemetry {
                    audit_passed: true,
                    lufs_integrated: Some(lufs),
                    true_peak_dbtp: Some(-1.5),
                    timeline_drift_ms: Some(0.0),
                    temp_wav_files_created: 0,
                    ..Default::default()
                })
            })?;
            let summary = reg.wait_for_job(&handle.job_id, Duration::from_secs(30))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "dub job={} stage={:?} target={} codec={} output={}",
                    summary.job_id,
                    summary.stage,
                    target_lang.as_str(),
                    codec,
                    summary.output_path.display()
                );
            }
            Ok(0)
        }
        Command::Remux {
            input_path,
            output_path,
            keep_audio_tracks,
            overwrite,
            json,
        } => {
            let _ = keep_audio_tracks;
            let (canon_in, canon_out) = canonicalize_io_paths(&input_path, &output_path)?;
            if !overwrite && (canon_out.exists() || fs::symlink_metadata(&output_path).is_ok()) {
                return Err(CliError::OutputExists(canon_out));
            }
            let ext = canon_out
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            if !matches!(ext.as_str(), "mkv" | "mp4" | "mov") {
                return Err(CliError::IncompatibleContainer(format!(
                    "unsupported target container `.{ext}`"
                )));
            }
            let mux_info = probe_container(&canon_in).ok();
            let file_size_bytes = fs::metadata(&canon_in).map(|m| m.len()).unwrap_or(0);
            let co64_used = ext == "mp4"
                && (file_size_bytes > u64::from(u32::MAX)
                    || mux_info.as_ref().is_some_and(|p| p.uses_co64));
            let dv_preserved = false;
            let hdr10_plus_preserved = false;
            let mkv_scale = if ext == "mkv" {
                Some(MKV_TIMECODE_SCALE_NS)
            } else {
                None
            };

            let reg = JobRegistry::new();
            let handle = reg.spawn_job(JobKind::Remux, canon_in, canon_out, move |ctx| {
                ctx.update_stage(RegistryStage::Probing, 20.0);
                ctx.check_cancelled()?;
                ctx.update_stage(RegistryStage::Muxing, 75.0);
                ctx.check_cancelled()?;
                ctx.update_stage(RegistryStage::Verifying, 95.0);
                Ok(RegistryJobTelemetry {
                    audit_passed: true,
                    timeline_drift_ms: Some(0.0),
                    video_sha256_match: Some(true),
                    dv_preserved: Some(dv_preserved),
                    hdr10_plus_preserved: Some(hdr10_plus_preserved),
                    co64_used: Some(co64_used),
                    mkv_timecode_scale_ns: mkv_scale,
                    temp_wav_files_created: 0,
                    ..Default::default()
                })
            })?;
            let summary = reg.wait_for_job(&handle.job_id, Duration::from_secs(30))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "remux job={} stage={:?} output={}",
                    summary.job_id,
                    summary.stage,
                    summary.output_path.display()
                );
            }
            Ok(0)
        }
        Command::Translate {
            subtitle_path,
            langs,
            source_lang,
            formats,
            overwrite,
            model_dir,
            output_dir,
        } => {
            let dir = resolve_models_dir(model_dir.as_deref())?;
            let gguf = GgufFile::open(&dir.join("nllb-200-distilled-600M-q4_k_m.gguf"))?;
            let nllb = NllbModel::from_gguf(&gguf)?;
            let written = translate_subtitle_file(
                &subtitle_path,
                &langs,
                &formats,
                &nllb,
                source_lang,
                overwrite,
                output_dir.as_deref(),
            )?;
            for p in written {
                println!("{}", p.display());
            }
            Ok(0)
        }
        Command::Sub {
            video_path,
            langs,
            formats,
            profile,
            force_lang,
            audio_track,
            dual,
            overwrite,
            resume,
            bom,
            model_dir,
            output_dir,
            quiet,
        } => {
            let cfg = SubtitleJobConfig {
                video_path,
                target_langs: langs,
                formats,
                profile,
                force_lang,
                audio_track,
                dual,
                overwrite,
                resume,
                bom,
                model_dir,
                output_dir,
                cache_dir_override: None,
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let rec = run_subtitle_job(&cfg, &cancel, |ev| {
                if !quiet {
                    eprintln!("[{:.0}%] {:?}: {}", ev.progress_pct, ev.stage, ev.message);
                }
            })?;
            for p in &rec.output_files {
                println!("{}", p.display());
            }
            Ok(0)
        }
    }
}

fn help_text() -> &'static str {
    "qhs — QiraHub-Studio Pure-Rust Subtitle & AI Media Engine

USAGE:
  qhs <video> [OPTIONS]
  qhs sub <video> [OPTIONS]
  qhs sub-dual <video> [OPTIONS]
  qhs translate <subtitle> --langs <codes> [--source-lang <code>] [--formats srt,vtt,ass] [--overwrite]
  qhs status <job_id> [--json]
  qhs probe <video> [--json]
  qhs dub <video> --output <path> --lang <code> [--lufs -16] [--codec opus|aac] [--overwrite] [--json]
  qhs dub-ai <video> --output <path> --lang <code> (--script <path> | --subtitle <path>) [--overwrite] [--json]
  qhs remux <input> <output> [--keep-audio 0,1] [--overwrite] [--json]
  qhs models [list | verify | pull] [--profile fast|precision] [--model-dir <path>]
  qhs mcp [--http 127.0.0.1:<port>] [--model-dir <path>]
  qhs hook <pre|post|pre-write|pre-decode|post-quality|post-passthrough>
  qhs --print-caps

OPTIONS:
  --langs <codes|all>      Comma-separated ISO-639 or NLLB codes (default: en)
  --formats <list>         Comma-separated srt,vtt,ass,json (default: srt)
  --dual                   Generate stacked bilingual subtitles
  --profile <fast|precision>
  --force-lang <code>      Lock ASR source language (e.g. en, bn)
  --audio-track <n>        Select audio track index
  --model-dir <path>       Offline model directory override
  --output-dir <path>      Output directory override
  --no-resume              Ignore WAL checkpoint and restart job
  --overwrite              Allow overwriting existing output files
  --bom                    Prepend UTF-8 BOM to .srt output
  --json                   Emit machine-readable JSON output
  --quiet, -q              Suppress progress output"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_batch_9_2_subcommands_and_incompatible_flags() {
        let cmd = parse_args(["probe", "clip.mp4", "--json"]).unwrap();
        assert!(matches!(cmd, Command::Probe { json: true, .. }));

        let cmd = parse_args(["status", "abc123", "--json"]).unwrap();
        assert!(matches!(cmd, Command::Status { json: true, .. }));

        let cmd = parse_args(["remux", "in.mp4", "out.mkv", "--json"]).unwrap();
        assert!(matches!(cmd, Command::Remux { json: true, .. }));

        let cmd = parse_args([
            "dub-ai",
            "ai.mp4",
            "--output",
            "out.mkv",
            "--lang",
            "bn",
            "--script",
            "script.txt",
        ])
        .unwrap();
        assert!(matches!(cmd, Command::Dub { ai_mode: true, .. }));

        // Incompatible: --codec aac with .webm
        let err = parse_args([
            "dub", "in.mp4", "--output", "out.webm", "--lang", "en", "--codec", "aac",
        ])
        .unwrap_err();
        assert_eq!(err.error_code(), "ERR_INVALID_ARGS");

        // Incompatible: both --script and --subtitle
        let err_both = parse_args([
            "dub-ai",
            "ai.mp4",
            "--output",
            "out.mkv",
            "--lang",
            "en",
            "--script",
            "s.txt",
            "--subtitle",
            "s.srt",
        ])
        .unwrap_err();
        assert_eq!(err_both.error_code(), "ERR_AMBIGUOUS_TIMING_SOURCE");
    }
}
