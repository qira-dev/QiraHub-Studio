//! `CanonicalPlate` builder, atomic persistence & isolated `dub/wal.jsonl` (`plan/08`, §2 & §7).

use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use qhs_core::Iso639_1;
use qhs_dsp_vad::{DUB_SAMPLE_RATE, analyze_prosody, extract_paralinguistic_tags};
use qhs_media::{ExtractOptions, extract_dual_tap};
use serde::{Deserialize, Serialize};

use crate::{
    contracts::{CANONICAL_PLATE_SCHEMA_VERSION, CanonicalPlate, DubSegment, StemPaths},
    diarization::{build_overlap_groups, build_voice_profiles},
    error::{DubError, Result},
    providers::{AsrProvider, DiarizationProvider, SeparationProvider, run_with_oom_backoff},
    separation::write_stereo_f32_wav,
};

/// Isolated `dub/wal.jsonl` checkpoint record (`plan/08`, §7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DubWalRecord {
    /// `CanonicalPlate` built and persisted.
    PlateReady {
        /// Path to `canonical_plate.json`.
        plate_path: PathBuf,
    },
    /// One dub segment translated & synthesized for `target_lang`.
    DubSegmentDone {
        /// Target language tag (`ben_Beng`, etc.).
        target_lang: String,
        /// Segment ID.
        segment_id: u32,
        /// Path to the synthesized segment WAV.
        wav_path: PathBuf,
    },
}

/// Loads `CanonicalPlate` from `dub_dir/canonical_plate.json` if it already exists and
/// its stems are intact (enabling instant reuse when adding new dub languages).
pub fn load_canonical_plate(dub_dir: &Path) -> Result<Option<Arc<CanonicalPlate>>> {
    let plate_path = dub_dir.join("canonical_plate.json");
    if !plate_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&plate_path).map_err(|source| DubError::Io {
        path: plate_path.clone(),
        source,
    })?;
    let plate: CanonicalPlate = serde_json::from_str(&raw)?;
    if plate.schema_version != CANONICAL_PLATE_SCHEMA_VERSION {
        return Ok(None);
    }
    if !plate.stems.dialogue_wav.is_file()
        || !plate.stems.music_wav.is_file()
        || !plate.stems.sfx_nature_wav.is_file()
    {
        return Ok(None);
    }
    Ok(Some(Arc::new(plate)))
}

/// Replays complete `\n`-terminated lines from `dub/wal.jsonl` and safely truncates any
/// incomplete torn tail line left by a `SIGKILL` crash (`plan/08`, §7).
pub fn replay_and_repair_dub_wal(wal_path: &Path) -> Result<Vec<DubWalRecord>> {
    if !wal_path.is_file() {
        return Ok(Vec::new());
    }
    let bytes = fs::read(wal_path).map_err(|source| DubError::Io {
        path: wal_path.to_path_buf(),
        source,
    })?;
    if bytes.is_empty() {
        return Ok(Vec::new());
    }

    let valid_len = bytes
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |pos| pos + 1);
    if valid_len < bytes.len() {
        let file = OpenOptions::new()
            .write(true)
            .open(wal_path)
            .map_err(|source| DubError::Io {
                path: wal_path.to_path_buf(),
                source,
            })?;
        file.set_len(valid_len as u64)
            .map_err(|source| DubError::Io {
                path: wal_path.to_path_buf(),
                source,
            })?;
    }

    let file = File::open(wal_path).map_err(|source| DubError::Io {
        path: wal_path.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|source| DubError::Io {
            path: wal_path.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<DubWalRecord>(trimmed) {
            records.push(rec);
        }
    }
    Ok(records)
}

/// Appends one `DubWalRecord` atomically as a `\n`-terminated JSON line.
pub fn append_dub_wal(wal_path: &Path, rec: &DubWalRecord) -> Result<()> {
    if let Some(parent) = wal_path.parent() {
        fs::create_dir_all(parent).map_err(|source| DubError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(wal_path)
        .map_err(|source| DubError::Io {
            path: wal_path.to_path_buf(),
            source,
        })?;
    let mut line = serde_json::to_string(rec)?;
    line.push('\n');
    file.write_all(line.as_bytes())
        .map_err(|source| DubError::Io {
            path: wal_path.to_path_buf(),
            source,
        })?;
    file.flush().map_err(|source| DubError::Io {
        path: wal_path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Builds or reuses an immutable `Arc<CanonicalPlate>` under `dub_dir`:
/// 1. If `canonical_plate.json` + stems already exist, returns it immediately.
/// 2. Otherwise runs Dual-Tap `qhs-media` extraction (`16 kHz` Mono + `48 kHz` Stereo),
///    3-stem separation (`Dialogue`, `Music`, `SFX/Nature`), speaker diarization + clean
///    `3.0s..15.0s` reference clip extraction, `20 Hz` HPF prosody analysis, and atomic persistence.
#[allow(clippy::too_many_arguments)]
pub fn build_or_reuse_canonical_plate(
    media_path: &Path,
    dub_dir: &Path,
    job_key: [u8; 32],
    force_lang: Option<Iso639_1>,
    extract_opts: &ExtractOptions,
    separator: &dyn SeparationProvider,
    diarizer: &dyn DiarizationProvider,
    asr: &dyn AsrProvider,
) -> Result<Arc<CanonicalPlate>> {
    if let Some(existing) = load_canonical_plate(dub_dir)? {
        return Ok(existing);
    }

    fs::create_dir_all(dub_dir).map_err(|source| DubError::Io {
        path: dub_dir.to_path_buf(),
        source,
    })?;
    let mono_path = dub_dir.join("audio_16k_mono.f32");
    let stereo_path = dub_dir.join("audio_48k_stereo.f32");

    let dual = extract_dual_tap(media_path, &mono_path, &stereo_path, extract_opts)?;

    let mono_bytes = fs::read(&mono_path).map_err(|source| DubError::Io {
        path: mono_path.clone(),
        source,
    })?;
    let stereo_bytes = fs::read(&stereo_path).map_err(|source| DubError::Io {
        path: stereo_path.clone(),
        source,
    })?;

    let mono_16k = bytes_to_f32(&mono_bytes)?;
    let stereo_48k = bytes_to_f32(&stereo_bytes)?;

    let stems = run_with_oom_backoff(separator.name(), |batch| {
        separator
            .separate_stems(&stereo_48k, batch)
            .map_err(|e| e.to_string())
    })?;

    let stems_dir = dub_dir.join("stems");
    let dialogue_wav = stems_dir.join("dialogue.wav");
    let music_wav = stems_dir.join("music.wav");
    let sfx_nature_wav = stems_dir.join("sfx_nature.wav");
    write_stereo_f32_wav(&dialogue_wav, &stems.dialogue, DUB_SAMPLE_RATE)?;
    write_stereo_f32_wav(&music_wav, &stems.music, DUB_SAMPLE_RATE)?;
    write_stereo_f32_wav(&sfx_nature_wav, &stems.sfx_nature, DUB_SAMPLE_RATE)?;

    let turns = diarizer.diarize(&stems.dialogue, DUB_SAMPLE_RATE)?;
    let refs_dir = dub_dir.join("speakers");
    let speakers = build_voice_profiles(&stems.dialogue, DUB_SAMPLE_RATE, &turns, &refs_dir)?;
    let (overlap_groups, group_map) = build_overlap_groups(&turns);

    let mut segments = Vec::with_capacity(turns.len());
    for (idx, turn) in turns.iter().enumerate() {
        let (source_lang, source_text) =
            asr.transcribe_segment(&mono_16k, turn.start_ms, turn.end_ms, force_lang)?;
        let s_frame = ((turn.start_ms * u64::from(DUB_SAMPLE_RATE)) / 1_000) as usize;
        let e_frame = ((turn.end_ms * u64::from(DUB_SAMPLE_RATE)) / 1_000) as usize;
        let s_idx = (s_frame * 2).min(stems.dialogue.len());
        let e_idx = (e_frame * 2).min(stems.dialogue.len());
        let mono_seg: Vec<f32> = stems.dialogue[s_idx..e_idx]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| 0.5 * (c[0] + c[1]))
            .collect();
        let prosody = analyze_prosody(&mono_seg, DUB_SAMPLE_RATE, &source_text);
        let paralinguistic_tags = extract_paralinguistic_tags(&source_text);

        segments.push(DubSegment {
            id: idx as u32,
            speaker_id: turn.speaker_id,
            overlap_group_id: group_map[idx],
            start_ms: turn.start_ms,
            end_ms: turn.end_ms,
            source_lang,
            source_text,
            paralinguistic_tags,
            prosody,
            is_singing: turn.is_singing,
        });
    }

    let plate = CanonicalPlate {
        schema_version: CANONICAL_PLATE_SCHEMA_VERSION,
        job_key,
        sample_rate: DUB_SAMPLE_RATE,
        track0_effective_start_ns: dual.track0_effective_start_ns,
        video_duration_ns: dual.video_duration_ns,
        stems: StemPaths {
            dialogue_wav,
            music_wav,
            sfx_nature_wav,
            music_bleed_db_est: stems.music_bleed_db_est,
        },
        speakers,
        segments,
        overlap_groups,
    };

    let plate_path = dub_dir.join("canonical_plate.json");
    let tmp_path = dub_dir.join("canonical_plate.json.tmp");
    let json = serde_json::to_string_pretty(&plate)?;
    fs::write(&tmp_path, json).map_err(|source| DubError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    fs::rename(&tmp_path, &plate_path).map_err(|source| DubError::Io {
        path: plate_path.clone(),
        source,
    })?;

    let wal_path = dub_dir.join("wal.jsonl");
    append_dub_wal(&wal_path, &DubWalRecord::PlateReady { plate_path })?;

    Ok(Arc::new(plate))
}

fn bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(DubError::InvalidAudio(
            "PCM f32 byte length is not a multiple of 4".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}
