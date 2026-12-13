//! Pure-Rust MPEG-TS / M2TS (`188`/`192`/`204`-byte stride) demuxer (`Batch 4A`).
//!
//! Enforces bounded PES buffers (`<= 16 MiB` video, `<= 64 KiB` audio), unwraps
//! 33-bit (`2^33`) PCR/PTS rollover, handles LATM/ADTS unwrap, and splits M2TS
//! PID `0x83` dual-stream AC-3 + TrueHD via `codecs::truehd::substream`.

use qhs_core::Result;

use super::demux_err;
use crate::codecs::truehd::substream::split_m2ts_0x83_dual_stream;

/// Maximum PES accumulation buffer for video streams (`16 MiB`).
pub const MAX_TS_VIDEO_PES_BYTES: usize = 16 * 1024 * 1024;
/// Maximum PES accumulation buffer for audio streams (`64 KiB`).
pub const MAX_TS_AUDIO_PES_BYTES: usize = 64 * 1024;
/// 33-bit MPEG-TS timestamp wrap modulus (`2^33`).
pub const TS_PTS_MODULUS: u64 = 1u64 << 33;

/// Auto-detects MPEG-TS packet stride (`188`, `192` M2TS, or `204` FEC) by verifying `0x47` sync bytes.
#[must_use]
pub fn detect_ts_stride(buf: &[u8]) -> Option<usize> {
    for (stride, sync_off) in [(188usize, 0usize), (192, 4), (204, 0)] {
        if buf.len() >= stride * 3 + sync_off {
            let ok = (0..3).all(|i| buf[i * stride + sync_off] == 0x47);
            if ok {
                return Some(stride);
            }
        }
    }
    None
}

/// Unwraps a 33-bit PTS/PCR value relative to the previous unwrapped 64-bit 90 kHz timestamp.
#[must_use]
pub const fn unwrap_33bit_ts(prev_unwrapped: u64, raw_33: u64) -> u64 {
    let raw = raw_33 & (TS_PTS_MODULUS - 1);
    let base = prev_unwrapped & !(TS_PTS_MODULUS - 1);
    let cand = base | raw;
    if cand + (TS_PTS_MODULUS / 2) < prev_unwrapped {
        cand + TS_PTS_MODULUS
    } else if prev_unwrapped + (TS_PTS_MODULUS / 2) < cand && cand >= TS_PTS_MODULUS {
        cand - TS_PTS_MODULUS
    } else {
        cand
    }
}

/// Parses a 5-byte PES PTS/DTS field into a 33-bit 90 kHz tick count.
#[must_use]
pub fn parse_pes_pts_33(b: &[u8]) -> Option<u64> {
    if b.len() < 5 {
        return None;
    }
    let p32_30 = u64::from((b[0] >> 1) & 0x07) << 30;
    let p29_15 = (u64::from(b[1]) << 22) | (u64::from(b[2] & 0xFE) << 14);
    let p14_0 = (u64::from(b[3]) << 7) | u64::from(b[4] >> 1);
    Some(p32_30 | p29_15 | p14_0)
}

/// Estimates duration in milliseconds from head and tail MPEG-TS slices.
#[must_use]
pub fn estimate_ts_duration_ms(head: &[u8], tail: &[u8], stride: usize) -> Option<u64> {
    let first = find_first_pts(head, stride)?;
    let last = find_last_pts(tail, stride).or_else(|| find_last_pts(head, stride))?;
    let unwrapped_last = unwrap_33bit_ts(first, last);
    if unwrapped_last <= first {
        return None;
    }
    Some((unwrapped_last - first) * 1000 / 90_000)
}

fn find_first_pts(buf: &[u8], stride: usize) -> Option<u64> {
    let sync_off = if stride == 192 { 4 } else { 0 };
    let mut off = 0usize;
    while off + stride <= buf.len() {
        let pkt = &buf[off + sync_off..off + stride];
        if pkt[0] == 0x47 && (pkt[1] & 0x40) != 0 {
            let afc = (pkt[3] >> 4) & 0x03;
            let mut p = 4usize;
            if afc == 2 || afc == 3 {
                p += 1 + usize::from(*pkt.get(4).unwrap_or(&0));
            }
            if p + 14 <= 188
                && pkt[p] == 0
                && pkt[p + 1] == 0
                && pkt[p + 2] == 1
                && (pkt[p + 7] & 0x80) != 0
                && let Some(pts) = parse_pes_pts_33(&pkt[p + 9..p + 14])
            {
                return Some(pts);
            }
        }
        off += stride;
    }
    None
}

fn find_last_pts(buf: &[u8], stride: usize) -> Option<u64> {
    let sync_off = if stride == 192 { 4 } else { 0 };
    let mut last = None;
    let mut off = 0usize;
    while off + stride <= buf.len() {
        let pkt = &buf[off + sync_off..off + stride];
        if pkt[0] == 0x47 && (pkt[1] & 0x40) != 0 {
            let afc = (pkt[3] >> 4) & 0x03;
            let mut p = 4usize;
            if afc == 2 || afc == 3 {
                p += 1 + usize::from(*pkt.get(4).unwrap_or(&0));
            }
            if p + 14 <= 188
                && pkt[p] == 0
                && pkt[p + 1] == 0
                && pkt[p + 2] == 1
                && (pkt[p + 7] & 0x80) != 0
                && let Some(pts) = parse_pes_pts_33(&pkt[p + 9..p + 14])
            {
                last = Some(pts);
            }
        }
        off += stride;
    }
    last
}

/// Bounded PES accumulator enforcing `16 MiB` (video) or `64 KiB` (audio) caps.
#[derive(Clone, Debug)]
pub struct BoundedPesAccumulator {
    is_video: bool,
    buf: Vec<u8>,
}

impl BoundedPesAccumulator {
    /// Creates a new bounded PES accumulator.
    #[must_use]
    pub const fn new(is_video: bool) -> Self {
        Self {
            is_video,
            buf: Vec::new(),
        }
    }

    /// Appends payload bytes, failing closed if the hard cap is exceeded.
    pub fn push(&mut self, data: &[u8]) -> Result<()> {
        let cap = if self.is_video {
            MAX_TS_VIDEO_PES_BYTES
        } else {
            MAX_TS_AUDIO_PES_BYTES
        };
        if self.buf.len().saturating_add(data.len()) > cap {
            return Err(demux_err(
                "<mpeg-ts>",
                format!("PES buffer exceeded {cap} byte cap"),
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }

    /// Takes the accumulated PES payload and clears the buffer.
    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }
}

/// Strips a 7-byte ADTS header (or 9-byte CRC ADTS header) to yield raw AAC frame bytes.
#[must_use]
pub fn unwrap_adts_frame(pkt: &[u8]) -> Option<&[u8]> {
    if pkt.len() < 7 || pkt[0] != 0xFF || (pkt[1] & 0xF0) != 0xF0 {
        return None;
    }
    let no_crc = (pkt[1] & 0x01) != 0;
    let hdr_len = if no_crc { 7 } else { 9 };
    pkt.get(hdr_len..)
}

/// Strips a 3-byte LOAS/LATM sync header (`0x2B7`) when present.
#[must_use]
pub fn unwrap_latm_frame(pkt: &[u8]) -> Option<&[u8]> {
    if pkt.len() < 4 {
        return None;
    }
    let sync = ((u16::from(pkt[0]) << 3) | (u16::from(pkt[1]) >> 5)) & 0x7FF;
    if sync != 0x2B7 {
        return None;
    }
    Some(&pkt[3..])
}

/// Splits an M2TS PID `0x83` Blu-ray dual-stream payload into `(ac3_core, truehd_au)`.
#[must_use]
pub fn split_pid_0x83(payload: &[u8]) -> (Option<&[u8]>, Option<&[u8]>) {
    let s = split_m2ts_0x83_dual_stream(payload);
    (s.ac3_core, s.truehd_au)
}
