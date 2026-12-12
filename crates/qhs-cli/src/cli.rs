//! Command-line parser and dispatcher for `qhs`.

use std::{
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};

use qhs_asm_kernels::dispatch;
use qhs_asr::GgufFile;
use qhs_core::{EngineProfile, Iso639_1, NllbLangCode, threading::CorePool};
use qhs_media::probe;
use qhs_subtitle::SubtitleFormat;
use qhs_translate::NllbModel;

use crate::{
    error::{CliError, Result},
    hooks::{HookMode, run_hook},
    mcp::McpServer,
    models::{ModelRole, default_manifest, fetch_model, inspect_models, resolve_models_dir},
    runner::{SubtitleJobConfig, run_subtitle_job, translate_subtitle_file},
};

/// Parsed CLI command.
#[derive(Debug, PartialEq, Eq)]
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
        ffmpeg_fallback: bool,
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
        "translate" => return parse_translate(&items[1..]),
        "sub" => return parse_sub(&items[1..]),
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
            "expected `qhs hook pre` or `qhs hook post`".to_owned(),
        ));
    };
    let mode = match mode_str {
        "pre" => HookMode::Pre,
        "post" => HookMode::Post,
        other => {
            return Err(CliError::InvalidArgs(format!(
                "invalid hook mode `{other}` (expected `pre` or `post`)"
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
    let mut ffmpeg_fallback = false;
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
            "--ffmpeg-fallback" => ffmpeg_fallback = true,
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
        ffmpeg_fallback,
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
            if let Ok(mux_probe) = qhs_mux::probe_container(&video_path) {
                if json {
                    println!("{}", serde_json::to_string_pretty(&mux_probe)?);
                } else {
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
                }
                return Ok(0);
            }
            let info = probe(&video_path).map_err(|e| CliError::Media(e.to_string()))?;
            if json {
                let payload = serde_json::json!({
                    "video_path": video_path,
                    "container": info.container,
                    "duration_ms": info.duration_ms,
                    "tracks": info.audio_tracks.iter().map(|t| serde_json::json!({
                        "index": t.index,
                        "codec": t.codec,
                        "sample_rate": t.sample_rate,
                        "channels": t.channels,
                        "supported": t.supported,
                        "encrypted": t.encrypted,
                    })).collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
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
            ffmpeg_fallback,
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
                ffmpeg_fallback,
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
  qhs translate <subtitle> --langs <codes> [--source-lang <code>] [--formats srt,vtt,ass] [--overwrite]
  qhs probe <video> [--json]
  qhs models [list | verify | pull] [--profile fast|precision] [--model-dir <path>]
  qhs mcp [--http 127.0.0.1:<port>] [--model-dir <path>]
  qhs hook <pre|post>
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
  --overwrite              Allow overwriting existing subtitle files
  --bom                    Prepend UTF-8 BOM to .srt output
  --ffmpeg-fallback        Allow FFmpeg subprocess fallback for proprietary codecs
  --quiet, -q              Suppress progress output"
}
