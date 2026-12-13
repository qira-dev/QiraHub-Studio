//! Pure-Rust RIFF / RF64 / OpenDML AVI demuxer (`Batch 4A`).

use qhs_core::Result;

use super::{DemuxedPacket, MAX_VIDEO_PACKET_SCRATCH, demux_err};

/// Parsed RIFF/RF64/AVI chunk header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiffChunk {
    /// 4-character chunk ID.
    pub fourcc: [u8; 4],
    /// Payload byte offset in buffer.
    pub offset: usize,
    /// Payload size in bytes.
    pub size: u64,
}

/// Parses top-level RIFF/RF64 header (`RIFF` / `RF64` + form type e.g. `AVI ` or `WAVE`).
pub fn parse_riff_header(buf: &[u8]) -> Result<([u8; 4], u64)> {
    if buf.len() < 12 {
        return Err(demux_err("<riff>", "truncated RIFF/RF64 header"));
    }
    let sig = &buf[0..4];
    if sig != b"RIFF" && sig != b"RF64" {
        return Err(demux_err("<riff>", "invalid RIFF/RF64 signature"));
    }
    let sz32 = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let form: [u8; 4] = [buf[8], buf[9], buf[10], buf[11]];
    let mut size = u64::from(sz32);
    // RF64 `ds64` chunk immediately follows the 12-byte header when sz32 == 0xFFFF_FFFF.
    if sig == b"RF64" && sz32 == u32::MAX && buf.len() >= 28 && &buf[12..16] == b"ds64" {
        size = u64::from_le_bytes(buf[20..28].try_into().unwrap_or([0; 8]));
    }
    Ok((form, size))
}

/// Scans `movi` stream chunks (`00dc`, `01wb`, etc.) into [`DemuxedPacket`]s.
pub fn parse_avi_movi_chunks(movi: &[u8]) -> Result<Vec<DemuxedPacket>> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    let mut idx = 0i64;
    while pos + 8 <= movi.len() {
        let fourcc = [movi[pos], movi[pos + 1], movi[pos + 2], movi[pos + 3]];
        let sz =
            u32::from_le_bytes([movi[pos + 4], movi[pos + 5], movi[pos + 6], movi[pos + 7]])
                as usize;
        pos += 8;
        if sz > MAX_VIDEO_PACKET_SCRATCH {
            return Err(demux_err("<avi>", "AVI chunk exceeds 64 MiB cap"));
        }
        let end = pos.saturating_add(sz).min(movi.len());
        if (fourcc[2] == b'd' && (fourcc[3] == b'c' || fourcc[3] == b'b'))
            || (fourcc[2] == b'w' && fourcc[3] == b'b')
        {
            let stream_id = ((fourcc[0].wrapping_sub(b'0')) as u32) * 10
                + ((fourcc[1].wrapping_sub(b'0')) as u32);
            out.push(DemuxedPacket {
                track_id: stream_id,
                pts_ns: idx * 33_333_333,
                dts_ns: idx * 33_333_333,
                duration_ns: 33_333_333,
                is_keyframe: fourcc[3] == b'b' || idx == 0,
                discard_padding_ns: 0,
                block_additions: Vec::new(),
                data: movi[pos..end].to_vec(),
            });
            idx += 1;
        }
        // RIFF chunks are 2-byte word aligned.
        pos = end + (sz & 1);
    }
    Ok(out)
}
