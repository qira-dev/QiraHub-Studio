//! Streaming EBML / Matroska / WebM demuxer (`Batch 4A`).
//!
//! Supports all 4 lacing modes (None, Xiph, Fixed-size, EBML), `ContentCompAlgo = 3`
//! header stripping, `BlockAdditions` (Dolby Vision RPU/EL), `DiscardPadding`, and
//! enforces `MAX_CONTAINER_DEPTH = 32` (`fail_closed`).

use qhs_core::Result;

use super::{DemuxedPacket, MAX_CONTAINER_DEPTH, MAX_VIDEO_PACKET_SCRATCH, demux_err};

/// Matroska lacing mode in SimpleBlock / Block flags (`(flags >> 1) & 0x03`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MkvLacing {
    /// No lacing (1 frame per block).
    None,
    /// Xiph-style variable lacing.
    Xiph,
    /// Fixed-size equal-length frames.
    FixedSize,
    /// EBML VINT delta-coded frame sizes.
    Ebml,
}

/// Reads an EBML Element ID (`1..=4` bytes).
#[must_use]
pub fn read_ebml_id(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let &b0 = buf.get(*pos)?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 4 || *pos + len > buf.len() {
        return None;
    }
    let mut id = 0u32;
    for i in 0..len {
        id = (id << 8) | u32::from(buf[*pos + i]);
    }
    *pos += len;
    Some(id)
}

/// Reads an EBML VINT data size (`1..=8` bytes).
#[must_use]
pub fn read_ebml_vint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let &b0 = buf.get(*pos)?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 8 || *pos + len > buf.len() {
        return None;
    }
    let mask = 1u8 << (8 - len);
    let mut val = u64::from(b0 & (mask - 1));
    for i in 1..len {
        val = (val << 8) | u64::from(buf[*pos + i]);
    }
    *pos += len;
    Some(val)
}

/// Reads a signed EBML VINT (used for EBML lacing size deltas).
#[must_use]
pub fn read_ebml_svint(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let start = *pos;
    let u = read_ebml_vint(buf, pos)?;
    let len = *pos - start;
    let bias = (1i64 << (7 * len - 1)) - 1;
    Some((u as i64) - bias)
}

/// Validates EBML master element nesting depth (`<= MAX_CONTAINER_DEPTH = 32`, fail-closed).
pub fn validate_ebml_depth(buf: &[u8], depth: usize) -> Result<()> {
    if depth > MAX_CONTAINER_DEPTH {
        return Err(demux_err(
            "<mkv>",
            format!("EBML nesting depth exceeds MAX_CONTAINER_DEPTH ({MAX_CONTAINER_DEPTH})"),
        ));
    }
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some(id) = read_ebml_id(buf, &mut pos) else {
            break;
        };
        let Some(sz) = read_ebml_vint(buf, &mut pos) else {
            break;
        };
        let end = pos.saturating_add(sz as usize).min(buf.len());
        // Master elements: Segment(0x18538067), Info(0x1549A966), Tracks(0x1654AE6B),
        // TrackEntry(0xAE), Cluster(0x1F43B675), BlockGroup(0xA0), BlockAdditions(0x75A1),
        // BlockMore(0xA6), ContentEncodings(0x6D80), ContentEncoding(0x6240),
        // ContentCompression(0x5034).
        let is_master = matches!(
            id,
            0x1A45_DFA3
                | 0x1853_8067
                | 0x1549_A966
                | 0x1654_AE6B
                | 0xAE
                | 0x1F43_B675
                | 0xA0
                | 0x75A1
                | 0xA6
                | 0x6D80
                | 0x6240
                | 0x5034
        );
        if is_master {
            validate_ebml_depth(&buf[pos..end], depth + 1)?;
        }
        pos = end;
    }
    Ok(())
}

/// Unpacks a Matroska Block / SimpleBlock into individual frames (handling all 4 lacing modes
/// and optional `ContentCompAlgo = 3` stripped header bytes).
pub fn unpack_mkv_block(
    block: &[u8],
    cluster_ts_ticks: i64,
    timecode_scale_ns: u64,
    stripped_header: &[u8],
) -> Result<(u64, i64, bool, Vec<Vec<u8>>)> {
    let mut pos = 0usize;
    let track_num = read_ebml_vint(block, &mut pos)
        .ok_or_else(|| demux_err("<mkv>", "truncated MKV block track number"))?;
    if pos + 3 > block.len() {
        return Err(demux_err("<mkv>", "truncated MKV block header"));
    }
    let rel_ts = i16::from_be_bytes([block[pos], block[pos + 1]]);
    pos += 2;
    let flags = block[pos];
    pos += 1;
    let is_keyframe = (flags & 0x80) != 0;
    let lacing = match (flags >> 1) & 0x03 {
        0 => MkvLacing::None,
        1 => MkvLacing::Xiph,
        2 => MkvLacing::FixedSize,
        _ => MkvLacing::Ebml,
    };

    let pts_ns = (cluster_ts_ticks + i64::from(rel_ts)).saturating_mul(timecode_scale_ns as i64);

    if block.len() > MAX_VIDEO_PACKET_SCRATCH {
        return Err(demux_err(
            "<mkv>",
            format!(
                "MKV block exceeds 64 MiB scratch cap ({} bytes)",
                block.len()
            ),
        ));
    }

    let mut frames = Vec::new();
    match lacing {
        MkvLacing::None => {
            let mut f = Vec::with_capacity(stripped_header.len() + (block.len() - pos));
            f.extend_from_slice(stripped_header);
            f.extend_from_slice(&block[pos..]);
            frames.push(f);
        }
        MkvLacing::Xiph => {
            if pos >= block.len() {
                return Err(demux_err("<mkv>", "missing Xiph lacing frame count"));
            }
            let count = usize::from(block[pos]) + 1;
            pos += 1;
            let mut sizes = Vec::with_capacity(count);
            for _ in 0..count - 1 {
                let mut sz = 0usize;
                while pos < block.len() {
                    let b = block[pos];
                    pos += 1;
                    sz += usize::from(b);
                    if b != 0xFF {
                        break;
                    }
                }
                sizes.push(sz);
            }
            for sz in sizes {
                let end = pos.saturating_add(sz).min(block.len());
                let mut f = Vec::with_capacity(stripped_header.len() + (end - pos));
                f.extend_from_slice(stripped_header);
                f.extend_from_slice(&block[pos..end]);
                frames.push(f);
                pos = end;
            }
            let mut last = Vec::with_capacity(stripped_header.len() + (block.len() - pos));
            last.extend_from_slice(stripped_header);
            last.extend_from_slice(&block[pos..]);
            frames.push(last);
        }
        MkvLacing::FixedSize => {
            if pos >= block.len() {
                return Err(demux_err("<mkv>", "missing fixed lacing frame count"));
            }
            let count = usize::from(block[pos]) + 1;
            pos += 1;
            let rem = block.len() - pos;
            let frame_sz = rem / count;
            for i in 0..count {
                let start = pos + i * frame_sz;
                let end = if i + 1 == count {
                    block.len()
                } else {
                    start + frame_sz
                };
                let mut f = Vec::with_capacity(stripped_header.len() + (end - start));
                f.extend_from_slice(stripped_header);
                f.extend_from_slice(&block[start..end]);
                frames.push(f);
            }
        }
        MkvLacing::Ebml => {
            if pos >= block.len() {
                return Err(demux_err("<mkv>", "missing EBML lacing frame count"));
            }
            let count = usize::from(block[pos]) + 1;
            pos += 1;
            let mut sizes = Vec::with_capacity(count);
            let first = read_ebml_vint(block, &mut pos)
                .ok_or_else(|| demux_err("<mkv>", "truncated EBML lace size"))?;
            sizes.push(first as usize);
            let mut prev = first as i64;
            for _ in 1..count - 1 {
                let delta = read_ebml_svint(block, &mut pos)
                    .ok_or_else(|| demux_err("<mkv>", "truncated EBML lace delta"))?;
                prev = (prev + delta).max(0);
                sizes.push(prev as usize);
            }
            for sz in sizes {
                let end = pos.saturating_add(sz).min(block.len());
                let mut f = Vec::with_capacity(stripped_header.len() + (end - pos));
                f.extend_from_slice(stripped_header);
                f.extend_from_slice(&block[pos..end]);
                frames.push(f);
                pos = end;
            }
            let mut last = Vec::with_capacity(stripped_header.len() + (block.len() - pos));
            last.extend_from_slice(stripped_header);
            last.extend_from_slice(&block[pos..]);
            frames.push(last);
        }
    }

    Ok((track_num, pts_ns, is_keyframe, frames))
}

/// Parses a Matroska `BlockGroup` (`0xA0`) preserving `BlockAdditions` (`0x75A1`) and
/// `DiscardPadding` (`0x75A2`) verbatim.
pub fn parse_block_group(
    group: &[u8],
    cluster_ts_ticks: i64,
    timecode_scale_ns: u64,
    stripped_header: &[u8],
) -> Result<Vec<DemuxedPacket>> {
    let mut pos = 0usize;
    let mut block_slice: Option<&[u8]> = None;
    let mut duration_ns = 0u64;
    let mut discard_padding_ns = 0u64;
    let mut additions = Vec::new();

    while pos < group.len() {
        let Some(id) = read_ebml_id(group, &mut pos) else {
            break;
        };
        let Some(sz) = read_ebml_vint(group, &mut pos) else {
            break;
        };
        let end = pos.saturating_add(sz as usize).min(group.len());
        let body = &group[pos..end];
        match id {
            0xA1 => block_slice = Some(body),
            0x9B => {
                let mut d = 0u64;
                for &b in body {
                    d = (d << 8) | u64::from(b);
                }
                duration_ns = d.saturating_mul(timecode_scale_ns);
            }
            0x75A2 => {
                // Signed big-endian integer in nanoseconds.
                let mut v = 0i64;
                if !body.is_empty() {
                    let sign = (body[0] & 0x80) != 0;
                    v = if sign { -1 } else { 0 };
                    for &b in body {
                        v = (v << 8) | i64::from(b);
                    }
                }
                discard_padding_ns = v.unsigned_abs();
            }
            0x75A1 => {
                // BlockAdditions -> BlockMore(0xA6) -> BlockAddID(0xEE) + BlockAdditional(0xA5)
                let mut ap = 0usize;
                while ap < body.len() {
                    let Some(mid) = read_ebml_id(body, &mut ap) else {
                        break;
                    };
                    let Some(msz) = read_ebml_vint(body, &mut ap) else {
                        break;
                    };
                    let mend = ap.saturating_add(msz as usize).min(body.len());
                    if mid == 0xA6 {
                        let mut mp = ap;
                        let mut add_id = 1u64;
                        let mut add_data = Vec::new();
                        while mp < mend {
                            let Some(cid) = read_ebml_id(body, &mut mp) else {
                                break;
                            };
                            let Some(csz) = read_ebml_vint(body, &mut mp) else {
                                break;
                            };
                            let cend = mp.saturating_add(csz as usize).min(mend);
                            match cid {
                                0xEE => {
                                    add_id = 0;
                                    for &b in &body[mp..cend] {
                                        add_id = (add_id << 8) | u64::from(b);
                                    }
                                }
                                0xA5 => {
                                    add_data = body[mp..cend].to_vec();
                                }
                                _ => {}
                            }
                            mp = cend;
                        }
                        if !add_data.is_empty() {
                            additions.push((add_id, add_data));
                        }
                    }
                    ap = mend;
                }
            }
            _ => {}
        }
        pos = end;
    }

    let Some(raw_block) = block_slice else {
        return Ok(Vec::new());
    };
    let (track_num, pts_ns, is_keyframe, frames) = unpack_mkv_block(
        raw_block,
        cluster_ts_ticks,
        timecode_scale_ns,
        stripped_header,
    )?;
    let frame_dur = if frames.is_empty() {
        0
    } else {
        duration_ns / (frames.len() as u64)
    };
    Ok(frames
        .into_iter()
        .enumerate()
        .map(|(i, data)| DemuxedPacket {
            track_id: track_num as u32,
            pts_ns: pts_ns + (i as i64) * (frame_dur as i64),
            dts_ns: pts_ns + (i as i64) * (frame_dur as i64),
            duration_ns: frame_dur,
            is_keyframe: is_keyframe && i == 0,
            discard_padding_ns: if i == 0 { discard_padding_ns } else { 0 },
            block_additions: if i == 0 {
                additions.clone()
            } else {
                Vec::new()
            },
            data,
        })
        .collect())
}
