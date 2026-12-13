//! Pure-Rust Ogg page & granule demuxer (`Batch 4A`).

use qhs_core::Result;

use super::demux_err;

/// Parsed Ogg page header and packet segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OggPage {
    /// Bitstream serial number.
    pub serial: u32,
    /// Page sequence number.
    pub sequence: u32,
    /// Absolute granule position (`-1` if no packet ends on this page).
    pub granule_pos: i64,
    /// True if Beginning-Of-Stream (`header_type & 0x02`).
    pub is_bos: bool,
    /// True if End-Of-Stream (`header_type & 0x04`).
    pub is_eos: bool,
    /// Extracted lacing segments / packets on this page.
    pub packets: Vec<Vec<u8>>,
}

/// Parses a single Ogg page starting at `buf[0..]`, returning `(OggPage, bytes_consumed)`.
pub fn parse_ogg_page(buf: &[u8]) -> Result<(OggPage, usize)> {
    if buf.len() < 27 || &buf[0..4] != b"OggS" {
        return Err(demux_err("<ogg>", "invalid or truncated OggS page"));
    }
    let header_type = buf[5];
    let granule_pos = i64::from_le_bytes(buf[6..14].try_into().unwrap_or([0; 8]));
    let serial = u32::from_le_bytes([buf[14], buf[15], buf[16], buf[17]]);
    let sequence = u32::from_le_bytes([buf[18], buf[19], buf[20], buf[21]]);
    let num_segments = usize::from(buf[26]);
    let seg_end = 27 + num_segments;
    if buf.len() < seg_end {
        return Err(demux_err("<ogg>", "truncated Ogg segment table"));
    }

    let lacing = &buf[27..seg_end];
    let payload_len: usize = lacing.iter().map(|&b| usize::from(b)).sum();
    if buf.len() < seg_end + payload_len {
        return Err(demux_err("<ogg>", "truncated Ogg page payload"));
    }

    let mut packets = Vec::new();
    let mut cur = Vec::new();
    let mut off = seg_end;
    for &seg in lacing {
        let len = usize::from(seg);
        cur.extend_from_slice(&buf[off..off + len]);
        off += len;
        if seg < 255 {
            packets.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        packets.push(cur);
    }

    Ok((
        OggPage {
            serial,
            sequence,
            granule_pos,
            is_bos: (header_type & 0x02) != 0,
            is_eos: (header_type & 0x04) != 0,
            packets,
        },
        seg_end + payload_len,
    ))
}
