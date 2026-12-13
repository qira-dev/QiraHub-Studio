//! Pure-Rust ASF / WMV / WMA packet demuxer (`0x0160..0x0163`, `Batch 4A`).

use qhs_core::Result;

use super::{DemuxedPacket, MAX_VIDEO_PACKET_SCRATCH, demux_err};
use crate::codecs::wma::tables::WmaVersion;

/// ASF Header Object GUID (`30 26 B2 75 8E 66 CF 11 A6 D9 00 AA 00 62 CE 6C`).
pub const ASF_HEADER_GUID: [u8; 16] = [
    0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];
/// ASF Data Object GUID (`36 26 B2 75 8E 66 CF 11 A6 D9 00 AA 00 62 CE 6C`).
pub const ASF_DATA_GUID: [u8; 16] = [
    0x36, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];
/// ASF Stream Properties Object GUID.
pub const ASF_STREAM_PROPS_GUID: [u8; 16] = [
    0x91, 0x07, 0xDC, 0xB7, 0xB7, 0xA9, 0xCF, 0x11, 0x8E, 0xE6, 0x00, 0xC0, 0x0C, 0x20, 0x53, 0x65,
];
/// ASF Audio Media Type GUID (`40 9E 69 F8 4D 5B CF 11 A8 FD 00 80 5F 5C 44 2B`).
pub const ASF_AUDIO_MEDIA_GUID: [u8; 16] = [
    0x40, 0x9E, 0x69, 0xF8, 0x4D, 0x5B, 0xCF, 0x11, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44, 0x2B,
];

/// Parsed ASF stream descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsfStreamInfo {
    /// Stream number (`1..=127`).
    pub stream_number: u8,
    /// True if audio stream.
    pub is_audio: bool,
    /// `WAVEFORMATEX.wFormatTag` (`0x0160..=0x0163` for WMA).
    pub format_tag: Option<u16>,
    /// WMA version if `format_tag` is `0x0160..=0x0163`.
    pub wma_version: Option<WmaVersion>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u16,
    /// Block align (packet size).
    pub block_align: u16,
}

/// Parses ASF Header Object to extract stream metadata.
pub fn parse_asf_header(buf: &[u8]) -> Result<Vec<AsfStreamInfo>> {
    if buf.len() < 30 || buf[0..16] != ASF_HEADER_GUID {
        return Err(demux_err("<asf>", "missing ASF Header Object GUID"));
    }
    let header_size = u64::from_le_bytes(buf[16..24].try_into().unwrap_or([0; 8])) as usize;
    let obj_count = u32::from_le_bytes(buf[24..28].try_into().unwrap_or([0; 4])) as usize;
    let limit = header_size.min(buf.len());
    let mut pos = 30usize;
    let mut streams = Vec::new();

    for _ in 0..obj_count.min(256) {
        if pos + 24 > limit {
            break;
        }
        let guid = &buf[pos..pos + 16];
        let sz = u64::from_le_bytes(buf[pos + 16..pos + 24].try_into().unwrap_or([0; 8])) as usize;
        if sz < 24 || pos + sz > limit {
            break;
        }
        if guid == ASF_STREAM_PROPS_GUID && sz >= 78 {
            let body = &buf[pos + 24..pos + sz];
            let is_audio = body[0..16] == ASF_AUDIO_MEDIA_GUID;
            let flags = u16::from_le_bytes([body[48], body[49]]);
            let stream_number = (flags & 0x7F) as u8;
            let mut format_tag = None;
            let mut wma_version = None;
            let mut sample_rate = 0u32;
            let mut channels = 0u16;
            let mut block_align = 0u16;
            if is_audio && body.len() >= 54 + 14 {
                let ts = &body[54..];
                let tag = u16::from_le_bytes([ts[0], ts[1]]);
                format_tag = Some(tag);
                wma_version = WmaVersion::from_format_tag(tag);
                channels = u16::from_le_bytes([ts[2], ts[3]]);
                sample_rate = u32::from_le_bytes([ts[4], ts[5], ts[6], ts[7]]);
                block_align = u16::from_le_bytes([ts[12], ts[13]]);
            }
            streams.push(AsfStreamInfo {
                stream_number,
                is_audio,
                format_tag,
                wma_version,
                sample_rate,
                channels,
                block_align,
            });
        }
        pos += sz;
    }

    Ok(streams)
}

/// Parses a single fixed-size ASF Data Packet into [`DemuxedPacket`] payloads.
pub fn parse_asf_data_packet(pkt: &[u8]) -> Result<Vec<DemuxedPacket>> {
    if pkt.len() < 12 {
        return Err(demux_err("<asf>", "truncated ASF data packet"));
    }
    if pkt.len() > MAX_VIDEO_PACKET_SCRATCH {
        return Err(demux_err("<asf>", "ASF packet exceeds 64 MiB cap"));
    }
    let mut pos = 0usize;
    let err_flags = pkt[pos];
    pos += 1;
    if (err_flags & 0x80) != 0 {
        let ecc_len = usize::from(err_flags & 0x0F);
        pos += ecc_len;
    }
    if pos + 2 > pkt.len() {
        return Ok(Vec::new());
    }
    let len_flags = pkt[pos];
    let prop_flags = pkt[pos + 1];
    pos += 2;

    let pkt_len_type = (len_flags >> 5) & 0x03;
    let pad_len_type = (len_flags >> 3) & 0x03;
    let seq_type = (len_flags >> 1) & 0x03;
    let multi_payload = (len_flags & 0x01) != 0;

    let read_var = |buf: &[u8], p: &mut usize, t: u8| -> usize {
        match t {
            1 => {
                let v = buf.get(*p).copied().unwrap_or(0) as usize;
                *p += 1;
                v
            }
            2 => {
                let v = buf
                    .get(*p..*p + 2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]) as usize)
                    .unwrap_or(0);
                *p += 2;
                v
            }
            3 => {
                let v = buf
                    .get(*p..*p + 4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
                    .unwrap_or(0);
                *p += 4;
                v
            }
            _ => 0,
        }
    };

    let _pkt_len = read_var(pkt, &mut pos, pkt_len_type);
    let _seq = read_var(pkt, &mut pos, seq_type);
    let pad_len = read_var(pkt, &mut pos, pad_len_type);
    if pos + 6 > pkt.len() {
        return Ok(Vec::new());
    }
    let send_time_ms = u32::from_le_bytes([pkt[pos], pkt[pos + 1], pkt[pos + 2], pkt[pos + 3]]);
    let dur_ms = u16::from_le_bytes([pkt[pos + 4], pkt[pos + 5]]);
    pos += 6;

    let end_limit = pkt.len().saturating_sub(pad_len);
    let mut out = Vec::new();
    let payload_count = if multi_payload {
        let nf = pkt.get(pos).copied().unwrap_or(0);
        pos += 1;
        usize::from(nf & 0x3F).max(1)
    } else {
        1
    };

    let _ = prop_flags;
    if payload_count > 0 && pos + 4 <= end_limit {
        let stream_byte = pkt[pos];
        pos += 1;
        let stream_num = stream_byte & 0x7F;
        let is_keyframe = (stream_byte & 0x80) != 0;
        let pts_ns = i64::from(send_time_ms) * 1_000_000;
        let data = pkt[pos..end_limit].to_vec();
        out.push(DemuxedPacket {
            track_id: u32::from(stream_num),
            pts_ns,
            dts_ns: pts_ns,
            duration_ns: u64::from(dur_ms) * 1_000_000,
            is_keyframe,
            discard_padding_ns: 0,
            block_additions: Vec::new(),
            data,
        });
    }
    Ok(out)
}
