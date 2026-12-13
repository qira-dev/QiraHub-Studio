//! Subtitle format renderers (`.srt`, `.vtt`, `.ass`, `--dual`, `.json`)
//! and non-destructive atomic file writer.

use std::{
    fs::{self, File},
    io::Write,
    path::Path,
};

use qhs_core::{NllbLangCode, Script, contracts::MasterTranscript};
use serde::{Deserialize, Serialize};

use crate::{
    cue::SubtitleCue,
    error::{Result, SubtitleError},
    unicode::UTF8_BOM,
};

/// Output subtitle file formats supported by `qhs-subtitle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubtitleFormat {
    /// SubRip (`.srt`).
    Srt,
    /// WebVTT (`.vtt`).
    Vtt,
    /// Advanced SubStation Alpha (`.ass`).
    Ass,
    /// Structured JSON telemetry (`.json`).
    Json,
}

impl SubtitleFormat {
    /// Canonical lowercase file extension without a leading dot.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Ass => "ass",
            Self::Json => "json",
        }
    }
}

/// Styling parameters for `.ass` rendering.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssStyleConfig {
    /// PlayResX canvas width (default `1920`).
    pub play_res_x: u32,
    /// PlayResY canvas height (default `1080`).
    pub play_res_y: u32,
    /// Primary font family (default `"Noto Sans"`).
    pub font_name: String,
    /// Primary font size in PlayRes pixels (default `52`).
    pub font_size: u32,
    /// Secondary/original font size for `--dual` mode (default `42`).
    pub secondary_font_size: u32,
    /// Bottom safe margin in PlayRes pixels (default `54`).
    pub margin_v: u32,
}

impl AssStyleConfig {
    /// Scales `PlayResX`/`PlayResY`, font sizes, and vertical margin proportionally to `width x height`.
    #[must_use]
    pub fn for_resolution(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let scale = f64::from(h) / 1080.0;
        Self {
            play_res_x: w,
            play_res_y: h,
            font_name: "Noto Sans".to_owned(),
            font_size: (52.0 * scale).round().max(12.0) as u32,
            secondary_font_size: (42.0 * scale).round().max(10.0) as u32,
            margin_v: (54.0 * scale).round().max(10.0) as u32,
        }
    }
}

impl Default for AssStyleConfig {
    fn default() -> Self {
        Self {
            play_res_x: 1920,
            play_res_y: 1080,
            font_name: "Noto Sans".to_owned(),
            font_size: 52,
            secondary_font_size: 42,
            margin_v: 54,
        }
    }
}

/// Rendering and file-writing options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderOptions {
    /// Prepend UTF-8 BOM (`\u{FEFF}`) to standalone `.srt` files for legacy Windows players.
    pub bom: bool,
    /// Allow replacing existing subtitle files (`false` by default).
    pub overwrite: bool,
    /// In `--dual` mode, place the target language on top and original below (`true` by default).
    pub dual_target_top: bool,
    /// ASS style configuration.
    pub ass_style: AssStyleConfig,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            bom: false,
            overwrite: false,
            dual_target_top: true,
            ass_style: AssStyleConfig::default(),
        }
    }
}

/// Per-language track entry in `.json` telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackTelemetry {
    /// Target language NLLB-200 tag.
    pub lang: NllbLangCode,
    /// Rendered cues for this language.
    pub cues: Vec<SubtitleCue>,
    /// Optional mean `no_speech_prob` across segments.
    pub no_speech_prob: Option<f32>,
    /// Optional measured Real-Time Factor for the job.
    pub rtf: Option<f32>,
}

/// Complete `.json` telemetry document (`plan/04`, section 2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobTelemetry {
    /// Master transcript with word timestamps, `detected_lang`, `lang_prob`.
    pub master: MasterTranscript,
    /// Per-language subtitle cue tracks.
    pub tracks: Vec<TrackTelemetry>,
}

/// Formats milliseconds as `HH:MM:SS,mmm` (SRT).
#[must_use]
pub fn format_srt_time(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1_000) % 60;
    let rem = ms % 1_000;
    format!("{h:02}:{m:02}:{s:02},{rem:03}")
}

/// Formats milliseconds as `HH:MM:SS.mmm` (WebVTT).
#[must_use]
pub fn format_vtt_time(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1_000) % 60;
    let rem = ms % 1_000;
    format!("{h:02}:{m:02}:{s:02}.{rem:03}")
}

/// Formats milliseconds as `H:MM:SS.cc` (ASS centiseconds).
#[must_use]
pub fn format_ass_time(ms: u64) -> String {
    let total_cs = (ms + 5) / 10;
    let h = total_cs / 360_000;
    let m = (total_cs / 6_000) % 60;
    let s = (total_cs / 100) % 60;
    let cs = total_cs % 100;
    format!("{h}:{m:02}:{s:02}.{cs:02}")
}

/// Renders cues as UTF-8 SubRip (`.srt`).
///
/// Prepends `\u{FEFF}` ONLY when `bom == true`. Never use `bom == true` for MKV muxing.
#[must_use]
pub fn render_srt(cues: &[SubtitleCue], bom: bool) -> String {
    let mut out = String::new();
    if bom {
        out.push(UTF8_BOM);
    }
    for (idx, cue) in cues.iter().enumerate() {
        let num = idx + 1;
        out.push_str(&format!(
            "{num}\n{} --> {}\n{}\n\n",
            format_srt_time(cue.start_ms),
            format_srt_time(cue.end_ms),
            cue.text_multiline()
        ));
    }
    out
}

/// Renders cues as WebVTT (`.vtt`).
#[must_use]
pub fn render_vtt(cues: &[SubtitleCue]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for (idx, cue) in cues.iter().enumerate() {
        let num = idx + 1;
        out.push_str(&format!(
            "{num}\n{} --> {}\n{}\n\n",
            format_vtt_time(cue.start_ms),
            format_vtt_time(cue.end_ms),
            cue.text_multiline()
        ));
    }
    out
}

/// Renders cues as Advanced SubStation Alpha (`.ass`).
#[must_use]
pub fn render_ass(cues: &[SubtitleCue], script: Option<Script>, style: &AssStyleConfig) -> String {
    let encoding = ass_encoding(script);
    let mut out = String::new();
    out.push_str(&format!(
        "[Script Info]\n\
         Title: QiraHub-Studio Subtitles\n\
         ScriptType: v4.00+\n\
         WrapStyle: 0\n\
         ScaledBorderAndShadow: yes\n\
         PlayResX: {}\n\
         PlayResY: {}\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,{},{},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.5,1.0,2,60,60,{},{}\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        style.play_res_x, style.play_res_y, style.font_name, style.font_size, style.margin_v, encoding
    ));

    for cue in cues {
        let text = escape_ass_lines(&cue.lines);
        out.push_str(&format!(
            "Dialogue: 0,{},{},Default,,0,0,0,,{}\n",
            format_ass_time(cue.start_ms),
            format_ass_time(cue.end_ms),
            text
        ));
    }
    out
}

/// Renders stacked bilingual `--dual` SubRip (`.srt`).
#[must_use]
pub fn render_dual_srt(
    target: &[SubtitleCue],
    original: &[SubtitleCue],
    target_on_top: bool,
    bom: bool,
) -> String {
    let paired = pair_dual_cues(target, original, target_on_top);
    render_srt(&paired, bom)
}

/// Renders stacked bilingual `--dual` WebVTT (`.vtt`).
#[must_use]
pub fn render_dual_vtt(
    target: &[SubtitleCue],
    original: &[SubtitleCue],
    target_on_top: bool,
) -> String {
    let paired = pair_dual_cues(target, original, target_on_top);
    render_vtt(&paired)
}

/// Renders stacked bilingual `--dual` Advanced SubStation Alpha (`.ass`)
/// with distinct `Target` and `Original` styles.
#[must_use]
pub fn render_dual_ass(
    target: &[SubtitleCue],
    target_script: Option<Script>,
    original: &[SubtitleCue],
    original_script: Option<Script>,
    target_on_top: bool,
    style: &AssStyleConfig,
) -> String {
    let target_enc = ass_encoding(target_script);
    let orig_enc = ass_encoding(original_script);
    let mut out = String::new();
    out.push_str(&format!(
        "[Script Info]\n\
         Title: QiraHub-Studio Dual Subtitles\n\
         ScriptType: v4.00+\n\
         WrapStyle: 0\n\
         ScaledBorderAndShadow: yes\n\
         PlayResX: {}\n\
         PlayResY: {}\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Target,{},{},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.5,1.0,2,60,60,{},{}\n\
         Style: Original,{},{},&H00D0E8FF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.0,1.0,2,60,60,{},{}\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        style.play_res_x,
        style.play_res_y,
        style.font_name,
        style.font_size,
        style.margin_v,
        target_enc,
        style.font_name,
        style.secondary_font_size,
        style.margin_v,
        orig_enc,
    ));

    let pairs = align_dual_pairs(target, original);
    for (t_cue, o_cue) in pairs {
        let start = t_cue
            .map(|c| c.start_ms)
            .into_iter()
            .chain(o_cue.map(|c| c.start_ms))
            .min()
            .unwrap_or(0);
        let end = t_cue
            .map(|c| c.end_ms)
            .into_iter()
            .chain(o_cue.map(|c| c.end_ms))
            .max()
            .unwrap_or(start + 1);

        let top_text = if target_on_top {
            t_cue.map(|c| escape_ass_lines(&c.lines))
        } else {
            o_cue.map(|c| escape_ass_lines(&c.lines))
        };
        let bot_text = if target_on_top {
            o_cue.map(|c| escape_ass_lines(&c.lines))
        } else {
            t_cue.map(|c| escape_ass_lines(&c.lines))
        };

        let body = match (top_text, bot_text) {
            (Some(top), Some(bot)) => {
                if target_on_top {
                    format!("{top}\\N{{\\rOriginal}}{bot}")
                } else {
                    format!("{{\\rOriginal}}{top}\\N{{\\rTarget}}{bot}")
                }
            }
            (Some(only), None) => only,
            (None, Some(only)) => only,
            (None, None) => continue,
        };

        out.push_str(&format!(
            "Dialogue: 0,{},{},Target,,0,0,0,,{}\n",
            format_ass_time(start),
            format_ass_time(end),
            body
        ));
    }

    out
}

/// Renders structured `.json` telemetry.
pub fn render_json_telemetry(telemetry: &JobTelemetry) -> Result<String> {
    Ok(serde_json::to_string_pretty(telemetry)?)
}

/// Writes `content` atomically to `path`, refusing to overwrite existing files
/// unless `overwrite == true`.
pub fn write_subtitle_file(path: &Path, content: &str, overwrite: bool) -> Result<()> {
    if path.exists() && !overwrite {
        return Err(SubtitleError::AlreadyExists {
            path: path.to_path_buf(),
        });
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name =
        path.file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| SubtitleError::InvalidPath {
                path: path.to_path_buf(),
            })?;

    fs::create_dir_all(parent).map_err(|source| SubtitleError::Io {
        path: parent.to_path_buf(),
        source,
    })?;

    let tmp_path = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    {
        let mut file = File::create(&tmp_path).map_err(|source| SubtitleError::Io {
            path: tmp_path.clone(),
            source,
        })?;
        file.write_all(content.as_bytes())
            .map_err(|source| SubtitleError::Io {
                path: tmp_path.clone(),
                source,
            })?;
        file.flush().map_err(|source| SubtitleError::Io {
            path: tmp_path.clone(),
            source,
        })?;
    }

    if path.exists() && overwrite {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp_path, path).map_err(|source| {
        let _ = fs::remove_file(&tmp_path);
        SubtitleError::Io {
            path: path.to_path_buf(),
            source,
        }
    })?;
    Ok(())
}

fn ass_encoding(script: Option<Script>) -> u32 {
    match script {
        Some(Script::Arab) => 178, // Arabic codepage hint alongside UTF-8
        Some(Script::Hebr) => 177, // Hebrew codepage hint alongside UTF-8
        _ => 1,                    // Default / UTF-8 Unicode
    }
}

fn escape_ass_lines(lines: &[String]) -> String {
    lines
        .iter()
        .map(|l| l.replace('{', "\\{").replace('}', "\\}"))
        .collect::<Vec<_>>()
        .join("\\N")
}

fn pair_dual_cues(
    target: &[SubtitleCue],
    original: &[SubtitleCue],
    target_on_top: bool,
) -> Vec<SubtitleCue> {
    align_dual_pairs(target, original)
        .into_iter()
        .enumerate()
        .filter_map(|(idx, (t_cue, o_cue))| {
            let start_ms = t_cue
                .map(|c| c.start_ms)
                .into_iter()
                .chain(o_cue.map(|c| c.start_ms))
                .min()?;
            let end_ms = t_cue
                .map(|c| c.end_ms)
                .into_iter()
                .chain(o_cue.map(|c| c.end_ms))
                .max()?;

            let mut lines = Vec::new();
            let (first, second) = if target_on_top {
                (t_cue, o_cue)
            } else {
                (o_cue, t_cue)
            };
            if let Some(c) = first {
                lines.extend(c.lines.iter().cloned());
            }
            if let Some(c) = second {
                lines.extend(c.lines.iter().cloned());
            }
            let raw_text = lines.join("\n");
            Some(SubtitleCue {
                index: (idx + 1) as u32,
                start_ms,
                end_ms,
                lines,
                raw_text,
            })
        })
        .collect()
}

fn align_dual_pairs<'a>(
    target: &'a [SubtitleCue],
    original: &'a [SubtitleCue],
) -> Vec<(Option<&'a SubtitleCue>, Option<&'a SubtitleCue>)> {
    if target.len() == original.len() {
        return target
            .iter()
            .zip(original.iter())
            .map(|(t, o)| (Some(t), Some(o)))
            .collect();
    }

    let mut pairs = Vec::with_capacity(target.len().max(original.len()));
    let mut o_idx = 0usize;
    for t in target {
        while o_idx < original.len() && original[o_idx].end_ms <= t.start_ms {
            pairs.push((None, Some(&original[o_idx])));
            o_idx += 1;
        }
        if o_idx < original.len() && original[o_idx].start_ms < t.end_ms {
            pairs.push((Some(t), Some(&original[o_idx])));
            o_idx += 1;
        } else {
            pairs.push((Some(t), None));
        }
    }
    while o_idx < original.len() {
        pairs.push((None, Some(&original[o_idx])));
        o_idx += 1;
    }
    pairs
}
