//! Container policy, fail-closed `output != input` guard, and atomic single-pass muxer (`plan/08`, §6).

use std::{fs, path::PathBuf};

use crate::{
    contracts::{
        AudioCodec, ContainerFormat, MAX_MUX_TRACKS, MuxReport, MuxRequest, SubtitleCodec,
        VideoCodec,
    },
    error::{MuxError, Result},
    mkv::write_mkv,
    mp4::write_mp4,
    probe::probe_container,
};

/// Resolves target container format and policy warnings (`plan/08`, §6).
///
/// Defaults to `.mkv` whenever `> 4` tracks, ASS styles, `Opus`, or `VP9` are present.
#[must_use]
pub fn resolve_container_policy(req: &MuxRequest) -> (ContainerFormat, PathBuf, Vec<String>) {
    let mut warnings = Vec::new();
    let total_tracks = 1 + req.audio_tracks.len() + req.subtitle_tracks.len();
    let has_opus = req.audio_tracks.iter().any(|a| a.codec == AudioCodec::Opus);
    let has_ass = req
        .subtitle_tracks
        .iter()
        .any(|s| s.codec == SubtitleCodec::Ass);
    let has_vp9 = req.video.codec == VideoCodec::Vp9;

    let wants_mp4 = req
        .output_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mp4") || e.eq_ignore_ascii_case("mov"));

    if wants_mp4 && !req.force_mp4 && (total_tracks > 4 || has_opus || has_ass || has_vp9) {
        warnings.push(
            "Requested .mp4/.mov with >4 tracks, Opus, ASS, or VP9; defaulting to .mkv container"
                .to_owned(),
        );
        return (
            ContainerFormat::Mkv,
            req.output_path.with_extension("mkv"),
            warnings,
        );
    }

    if wants_mp4 || req.force_mp4 {
        (
            ContainerFormat::Mp4,
            req.output_path.with_extension("mp4"),
            warnings,
        )
    } else {
        (
            ContainerFormat::Mkv,
            req.output_path.with_extension("mkv"),
            warnings,
        )
    }
}

/// Executes single-pass muxing to `<out>.tmp.{mkv,mp4}`, runs mandatory `qhs probe`,
/// and atomically renames into place only if all probe checks pass 100%.
pub fn mux_single_pass(req: &MuxRequest) -> Result<MuxReport> {
    if req.output_path == req.input_path {
        return Err(MuxError::SameInputOutputPath(req.output_path.clone()));
    }
    let total_tracks = 1 + req.audio_tracks.len() + req.subtitle_tracks.len();
    if total_tracks > MAX_MUX_TRACKS {
        return Err(MuxError::InvalidInput(format!(
            "track count {total_tracks} exceeds MAX_MUX_TRACKS ({MAX_MUX_TRACKS})"
        )));
    }
    for (idx, a) in req.audio_tracks.iter().enumerate() {
        let mut prev_pts = 0u64;
        for (pi, p) in a.packets.iter().enumerate() {
            if pi > 0 && p.pts_ns < prev_pts {
                return Err(MuxError::InvalidInput(format!(
                    "audio track {idx} has non-monotonic PTS ({} < {prev_pts})",
                    p.pts_ns
                )));
            }
            prev_pts = p.pts_ns;
        }
    }
    for (idx, s) in req.subtitle_tracks.iter().enumerate() {
        for c in &s.cues {
            if c.end_ms < c.start_ms {
                return Err(MuxError::InvalidInput(format!(
                    "subtitle track {idx} has cue with end_ms < start_ms ({} < {})",
                    c.end_ms, c.start_ms
                )));
            }
        }
    }

    let (container, final_path, warnings) = resolve_container_policy(req);
    if final_path == req.input_path {
        return Err(MuxError::SameInputOutputPath(final_path));
    }
    if let Some(parent) = final_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| MuxError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let ext = match container {
        ContainerFormat::Mkv => "tmp.mkv",
        ContainerFormat::Mp4 => "tmp.mp4",
    };
    let tmp_path = final_path.with_extension(ext);

    match container {
        ContainerFormat::Mkv => write_mkv(&tmp_path, req)?,
        ContainerFormat::Mp4 => write_mp4(&tmp_path, req)?,
    }

    let probe = match probe_container(&tmp_path) {
        Ok(p) => p,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    };

    if probe.track_count != total_tracks {
        let _ = fs::remove_file(&tmp_path);
        return Err(MuxError::ProbeFailed(format!(
            "expected {total_tracks} tracks, probed {}",
            probe.track_count
        )));
    }

    fs::rename(&tmp_path, &final_path).map_err(|source| MuxError::Io {
        path: final_path.clone(),
        source,
    })?;

    Ok(MuxReport {
        output_path: final_path,
        container,
        warnings,
        probe,
    })
}
