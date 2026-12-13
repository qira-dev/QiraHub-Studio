//! Magic-byte container probing and bounded head+tail duration scan.
//!
//! Never reads an entire multi-gigabyte file into RAM to probe.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use qhs_core::{Error, Result};

use super::{DemuxContainer, bmff, mpeg_ts};

/// Result of fast magic-byte + bounded head/tail probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastProbeResult {
    /// Detected container family.
    pub container: DemuxContainer,
    /// Total file size in bytes.
    pub file_size: u64,
    /// Detected MPEG-TS stride (`188`, `192`, `204`), if `MpegTs`.
    pub ts_stride: Option<usize>,
    /// Estimated duration in milliseconds from bounded head/tail scan, if available.
    pub duration_ms: Option<u64>,
}

/// Maximum head or tail read window during fast probe (`256 KiB`).
const PROBE_WINDOW_BYTES: usize = 256 * 1024;

/// Probes container magic bytes and estimates duration using only bounded head+tail reads.
pub fn probe_container_fast(path: &Path) -> Result<FastProbeResult> {
    let mut file = File::open(path)
        .map_err(|source| Error::file_io("cannot open media file for probe", path, source))?;
    let file_size = file
        .metadata()
        .map_err(|source| Error::file_io("cannot stat media file", path, source))?
        .len();

    let head_len = (file_size as usize).min(PROBE_WINDOW_BYTES);
    let mut head = vec![0u8; head_len];
    file.read_exact(&mut head)
        .map_err(|source| Error::file_io("failed reading probe header", path, source))?;

    if head.len() >= 12 && &head[4..8] == b"ftyp" {
        let mut dur_ms = None;
        if let Ok(mut f2) = File::open(path)
            && let Some(moov) = bmff::read_moov(&mut f2)
            && let (Some(ts), Some(d)) = (moov.movie_timescale, moov.movie_duration)
            && ts > 0
        {
            dur_ms = Some((u128::from(d) * 1000 / u128::from(ts)) as u64);
        }
        return Ok(FastProbeResult {
            container: DemuxContainer::Bmff,
            file_size,
            ts_stride: None,
            duration_ms: dur_ms,
        });
    }

    if head.starts_with(b"\x1A\x45\xDF\xA3") {
        return Ok(FastProbeResult {
            container: DemuxContainer::Matroska,
            file_size,
            ts_stride: None,
            duration_ms: None,
        });
    }

    if head.starts_with(&[
        0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE,
        0x6C,
    ]) {
        return Ok(FastProbeResult {
            container: DemuxContainer::Asf,
            file_size,
            ts_stride: None,
            duration_ms: None,
        });
    }

    if head.len() >= 12 && (&head[0..4] == b"RIFF" || &head[0..4] == b"RF64") {
        return Ok(FastProbeResult {
            container: DemuxContainer::Riff,
            file_size,
            ts_stride: None,
            duration_ms: None,
        });
    }

    if head.starts_with(b"OggS") {
        return Ok(FastProbeResult {
            container: DemuxContainer::Ogg,
            file_size,
            ts_stride: None,
            duration_ms: None,
        });
    }

    if let Some(stride) = mpeg_ts::detect_ts_stride(&head) {
        let tail_start = file_size.saturating_sub(PROBE_WINDOW_BYTES as u64);
        let mut tail = Vec::new();
        if tail_start > 0 && file.seek(SeekFrom::Start(tail_start)).is_ok() {
            let tail_len = (file_size - tail_start) as usize;
            tail.resize(tail_len, 0);
            let _ = file.read_exact(&mut tail);
        }
        let dur_ms = mpeg_ts::estimate_ts_duration_ms(&head, &tail, stride);
        return Ok(FastProbeResult {
            container: DemuxContainer::MpegTs,
            file_size,
            ts_stride: Some(stride),
            duration_ms: dur_ms,
        });
    }

    Ok(FastProbeResult {
        container: DemuxContainer::Elementary,
        file_size,
        ts_stride: None,
        duration_ms: None,
    })
}
