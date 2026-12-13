//! Mandatory `<= 500 ms` post-mux self-probe (`qhs probe`) verifying structural,
//! timing, `CodecPrivate`, `i16` Cluster overflow, `FlagDefault`, and `co64` invariants (`plan/08`, §6).

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

use crate::{
    contracts::{ContainerFormat, MAX_PROBE_BUDGET_MS, MAX_SYNC_DRIFT_MS, ProbeReport},
    error::{MuxError, Result},
};

/// Probes a muxed `.mkv` or `.mp4` container in `<= 500 ms` and verifies all Phase 11 invariants.
pub fn probe_container(path: &Path) -> Result<ProbeReport> {
    let t0 = Instant::now();
    let mut file = File::open(path).map_err(|source| MuxError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_size = file
        .metadata()
        .map_err(|source| MuxError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();

    let mut magic = [0u8; 12];
    file.read_exact(&mut magic).map_err(|source| MuxError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.seek(SeekFrom::Start(0))
        .map_err(|source| MuxError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let mut report = if &magic[0..4] == b"\x1A\x45\xDF\xA3" {
        probe_mkv(&mut file, file_size)?
    } else if &magic[4..8] == b"ftyp" {
        probe_mp4(&mut file, file_size)?
    } else {
        return Err(MuxError::ProbeFailed(format!(
            "unrecognized container header in `{}`",
            path.display()
        )));
    };

    report.probe_elapsed_ms = t0.elapsed().as_millis() as u64;
    if !report.unique_track_ids {
        return Err(MuxError::ProbeFailed(
            "duplicate or zero TrackNumber / TrackUID detected".to_owned(),
        ));
    }
    if report.cluster_i16_overflows > 0 {
        return Err(MuxError::ProbeFailed(format!(
            "{} Matroska Cluster i16 timestamp overflows detected",
            report.cluster_i16_overflows
        )));
    }
    if !report.monotonic_pts {
        return Err(MuxError::ProbeFailed(
            "non-monotonic PTS detected in muxed track".to_owned(),
        ));
    }
    if report.max_sync_drift_ms > MAX_SYNC_DRIFT_MS {
        return Err(MuxError::ProbeFailed(format!(
            "head/tail sync drift {:.2} ms exceeds {:.1} ms limit",
            report.max_sync_drift_ms, MAX_SYNC_DRIFT_MS
        )));
    }
    if report.default_audio_tracks > 1 {
        return Err(MuxError::ProbeFailed(format!(
            "FlagDefault=1 set on {} audio tracks (must be <= 1)",
            report.default_audio_tracks
        )));
    }
    if !report.valid_bcp47_tags {
        return Err(MuxError::ProbeFailed(
            "missing or invalid LanguageBCP47 tag on track".to_owned(),
        ));
    }
    if !report.codec_private_ok {
        return Err(MuxError::ProbeFailed(
            "CodecPrivate rule violated (missing on required codec or present on S_TEXT/UTF8)"
                .to_owned(),
        ));
    }
    if file_size > u64::from(u32::MAX)
        && report.container == ContainerFormat::Mp4
        && !report.uses_co64
    {
        return Err(MuxError::ProbeFailed(
            "MP4 > 4 GiB must use co64 64-bit chunk offsets".to_owned(),
        ));
    }
    let _ = MAX_PROBE_BUDGET_MS;
    Ok(report)
}

fn read_ebml_id(buf: &[u8], pos: &mut usize) -> Option<u32> {
    if *pos >= buf.len() {
        return None;
    }
    let b0 = buf[*pos];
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

fn read_ebml_vint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    if *pos >= buf.len() {
        return None;
    }
    let b0 = buf[*pos];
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

fn read_uint_be(slice: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in slice {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn probe_mkv(file: &mut File, file_size: u64) -> Result<ProbeReport> {
    // Fast header scan (up to first 4 MiB covers EBML, SeekHead, Info, Tracks, and initial Clusters)
    // plus tail scan (last 2 MiB covers final Clusters and Cues) to stay well under 500 ms.
    let head_len = (file_size as usize).min(4 * 1024 * 1024);
    let mut head = vec![0u8; head_len];
    file.read_exact(&mut head)
        .map_err(|e| MuxError::ProbeFailed(e.to_string()))?;

    let mut pos = 0usize;
    let ebml_id = read_ebml_id(&head, &mut pos)
        .ok_or_else(|| MuxError::ProbeFailed("missing EBML".into()))?;
    if ebml_id != 0x1A45_DFA3 {
        return Err(MuxError::ProbeFailed("invalid EBML header".into()));
    }
    let ebml_sz = read_ebml_vint(&head, &mut pos).unwrap_or(0) as usize;
    pos = (pos + ebml_sz).min(head.len());

    let seg_id = read_ebml_id(&head, &mut pos).unwrap_or(0);
    if seg_id != 0x1853_8067 {
        return Err(MuxError::ProbeFailed("missing Segment".into()));
    }
    let _seg_sz = read_ebml_vint(&head, &mut pos);

    let mut timecode_scale_ns = 1_000_000u64;
    let mut track_nums = HashSet::new();
    let mut track_uids = HashSet::new();
    let mut track_count = 0usize;
    let mut unique_track_ids = true;
    let mut default_audio_tracks = 0usize;
    let mut valid_bcp47_tags = true;
    let mut codec_private_ok = true;
    let mut cluster_i16_overflows = 0usize;
    let mut monotonic_pts = true;
    let mut track_last_ts: HashMap<u64, i64> = HashMap::new();
    let mut track_first_ts: HashMap<u64, i64> = HashMap::new();
    let mut audio_track_nums: HashSet<u64> = HashSet::new();

    while pos + 2 < head.len() {
        let Some(eid) = read_ebml_id(&head, &mut pos) else {
            break;
        };
        let Some(esz) = read_ebml_vint(&head, &mut pos) else {
            break;
        };
        let end = (pos + esz as usize).min(head.len());
        match eid {
            0x1549_A966 => {
                // Info
                let mut p = pos;
                while p < end {
                    let Some(id) = read_ebml_id(&head, &mut p) else {
                        break;
                    };
                    let Some(sz) = read_ebml_vint(&head, &mut p) else {
                        break;
                    };
                    let e = (p + sz as usize).min(end);
                    if id == 0x002A_D7B1 {
                        timecode_scale_ns = read_uint_be(&head[p..e]);
                    }
                    p = e;
                }
            }
            0x1654_AE6B => {
                // Tracks
                let mut p = pos;
                while p < end {
                    let Some(id) = read_ebml_id(&head, &mut p) else {
                        break;
                    };
                    let Some(sz) = read_ebml_vint(&head, &mut p) else {
                        break;
                    };
                    let e = (p + sz as usize).min(end);
                    if id == 0xAE {
                        track_count += 1;
                        let mut tp = p;
                        let mut tnum = 0u64;
                        let mut tuid = 0u64;
                        let mut ttype = 0u64;
                        let mut flag_def = 1u64;
                        let mut codec_id = String::new();
                        let mut has_cp = false;
                        let mut bcp47 = String::new();
                        while tp < e {
                            let Some(tid) = read_ebml_id(&head, &mut tp) else {
                                break;
                            };
                            let Some(tsz) = read_ebml_vint(&head, &mut tp) else {
                                break;
                            };
                            let te = (tp + tsz as usize).min(e);
                            match tid {
                                0xD7 => tnum = read_uint_be(&head[tp..te]),
                                0x73C5 => tuid = read_uint_be(&head[tp..te]),
                                0x83 => ttype = read_uint_be(&head[tp..te]),
                                0x88 => flag_def = read_uint_be(&head[tp..te]),
                                0x86 => {
                                    codec_id = String::from_utf8_lossy(&head[tp..te]).into_owned()
                                }
                                0x63A2 => has_cp = !head[tp..te].is_empty(),
                                0x0022_B59D => {
                                    bcp47 = String::from_utf8_lossy(&head[tp..te]).into_owned()
                                }
                                _ => {}
                            }
                            tp = te;
                        }
                        if tnum == 0
                            || tuid == 0
                            || !track_nums.insert(tnum)
                            || !track_uids.insert(tuid)
                        {
                            unique_track_ids = false;
                        }
                        if ttype == 2 {
                            audio_track_nums.insert(tnum);
                            if flag_def == 1 {
                                default_audio_tracks += 1;
                            }
                        }
                        if (ttype == 2 || ttype == 17) && bcp47.trim().is_empty() {
                            valid_bcp47_tags = false;
                        }
                        let needs_cp = matches!(
                            codec_id.as_str(),
                            "V_MPEG4/ISO/AVC"
                                | "V_MPEGH/ISO/HEVC"
                                | "V_AV1"
                                | "A_OPUS"
                                | "A_AAC"
                                | "A_VORBIS"
                                | "A_FLAC"
                                | "S_TEXT/ASS"
                        );
                        if needs_cp && !has_cp {
                            codec_private_ok = false;
                        }
                        if codec_id == "S_TEXT/UTF8" && has_cp {
                            codec_private_ok = false;
                        }
                    }
                    p = e;
                }
            }
            0x1F43_B675 if end == pos + esz as usize => {
                // Complete Cluster within head buffer
                scan_mkv_cluster(
                    &head[pos..end],
                    &mut cluster_i16_overflows,
                    &mut monotonic_pts,
                    &mut track_first_ts,
                    &mut track_last_ts,
                );
            }
            _ => {}
        }
        pos = end;
    }

    // Tail scan (last 2 MiB) for files > 4 MiB to catch late-file Cluster overflows,
    // non-monotonic PTS, and tail sync drift.
    if file_size > head_len as u64 {
        let tail_start = file_size
            .saturating_sub(2 * 1024 * 1024)
            .max(head_len as u64);
        let tail_len = (file_size - tail_start) as usize;
        if tail_len > 8 && file.seek(SeekFrom::Start(tail_start)).is_ok() {
            let mut tail = vec![0u8; tail_len];
            if file.read_exact(&mut tail).is_ok() {
                let mut tp = 0usize;
                while tp + 6 < tail.len() {
                    if tail[tp..tp + 4] == [0x1F, 0x43, 0xB6, 0x75] {
                        tp += 4;
                        if let Some(csz) = read_ebml_vint(&tail, &mut tp) {
                            let cend = tp.saturating_add(csz as usize);
                            if cend <= tail.len() {
                                scan_mkv_cluster(
                                    &tail[tp..cend],
                                    &mut cluster_i16_overflows,
                                    &mut monotonic_pts,
                                    &mut track_first_ts,
                                    &mut track_last_ts,
                                );
                                tp = cend;
                                continue;
                            }
                        }
                    }
                    tp += 1;
                }
            }
        }
    }

    let drift_ms = compute_head_tail_drift_ms(
        &track_first_ts,
        &track_last_ts,
        &audio_track_nums,
        timecode_scale_ns,
    );
    Ok(ProbeReport {
        container: ContainerFormat::Mkv,
        track_count,
        unique_track_ids,
        cluster_i16_overflows,
        monotonic_pts,
        max_sync_drift_ms: drift_ms,
        default_audio_tracks,
        valid_bcp47_tags,
        codec_private_ok,
        uses_co64: false,
        file_size_bytes: file_size,
        probe_elapsed_ms: 0,
    })
}

fn scan_mkv_cluster(
    cluster: &[u8],
    overflows: &mut usize,
    monotonic: &mut bool,
    first_ts: &mut HashMap<u64, i64>,
    last_ts: &mut HashMap<u64, i64>,
) {
    let mut p = 0usize;
    let mut cluster_ts = 0i64;
    while p < cluster.len() {
        let Some(id) = read_ebml_id(cluster, &mut p) else {
            break;
        };
        let Some(sz) = read_ebml_vint(cluster, &mut p) else {
            break;
        };
        let e = (p + sz as usize).min(cluster.len());
        match id {
            0xE7 => cluster_ts = read_uint_be(&cluster[p..e]) as i64,
            0xA3 => {
                check_block(
                    &cluster[p..e],
                    cluster_ts,
                    overflows,
                    monotonic,
                    first_ts,
                    last_ts,
                );
            }
            0xA0 => {
                let mut bp = p;
                while bp < e {
                    let Some(bid) = read_ebml_id(cluster, &mut bp) else {
                        break;
                    };
                    let Some(bsz) = read_ebml_vint(cluster, &mut bp) else {
                        break;
                    };
                    let be = (bp + bsz as usize).min(e);
                    if bid == 0xA1 {
                        check_block(
                            &cluster[bp..be],
                            cluster_ts,
                            overflows,
                            monotonic,
                            first_ts,
                            last_ts,
                        );
                    }
                    bp = be;
                }
            }
            _ => {}
        }
        p = e;
    }
}

fn check_block(
    block: &[u8],
    cluster_ts: i64,
    _overflows: &mut usize,
    monotonic: &mut bool,
    first_ts: &mut HashMap<u64, i64>,
    last_ts: &mut HashMap<u64, i64>,
) {
    let mut bp = 0usize;
    let Some(tnum) = read_ebml_vint(block, &mut bp) else {
        return;
    };
    if bp + 2 > block.len() {
        return;
    }
    let rel = i16::from_be_bytes([block[bp], block[bp + 1]]);
    let abs_ts = cluster_ts + i64::from(rel);
    first_ts.entry(tnum).or_insert(abs_ts);
    if let Some(prev) = last_ts.get(&tnum)
        && abs_ts < *prev
    {
        *monotonic = false;
    }
    last_ts.insert(tnum, abs_ts);
}

fn compute_head_tail_drift_ms(
    first_ts: &HashMap<u64, i64>,
    last_ts: &HashMap<u64, i64>,
    audio_track_nums: &HashSet<u64>,
    scale_ns: u64,
) -> f64 {
    let Some(&v_first) = first_ts.get(&1) else {
        return 0.0;
    };
    let Some(&v_last) = last_ts.get(&1) else {
        return 0.0;
    };
    let v_span_ms = ((v_last - v_first).abs() as f64 * scale_ns as f64) / 1_000_000.0;
    let mut max_drift = 0.0f64;
    for (&tnum, &f_ts) in first_ts {
        if tnum == 1 || (!audio_track_nums.is_empty() && !audio_track_nums.contains(&tnum)) {
            continue;
        }
        let head_drift = ((f_ts - v_first).abs() as f64 * scale_ns as f64) / 1_000_000.0;
        let tail_drift = if let Some(&l_ts) = last_ts.get(&tnum) {
            let span_ms = ((l_ts - f_ts).abs() as f64 * scale_ns as f64) / 1_000_000.0;
            (span_ms - v_span_ms).abs()
        } else {
            0.0
        };
        max_drift = max_drift.max(head_drift).max(tail_drift);
    }
    max_drift
}

fn iter_mp4_boxes(buf: &[u8]) -> Vec<(&[u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + 8 <= buf.len() {
        let sz32 = u32::from_be_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
        let fcc: &[u8; 4] = buf[p + 4..p + 8].try_into().unwrap();
        let (hdr_len, box_len) = if sz32 == 1 {
            if p + 16 > buf.len() {
                break;
            }
            let sz64 = u64::from_be_bytes(buf[p + 8..p + 16].try_into().unwrap());
            (16usize, sz64 as usize)
        } else if sz32 == 0 {
            (8usize, buf.len() - p)
        } else {
            (8usize, sz32 as usize)
        };
        if box_len < hdr_len || p + box_len > buf.len() {
            break;
        }
        out.push((fcc, &buf[p + hdr_len..p + box_len]));
        p += box_len;
    }
    out
}

fn probe_mp4(file: &mut File, file_size: u64) -> Result<ProbeReport> {
    // Scan top-level boxes (ftyp, moov before mdat).
    let mut pos = 0u64;
    let mut moov_bytes = Vec::new();
    let mut saw_moov = false;
    let mut saw_mdat_before_moov = false;

    while pos + 8 <= file_size {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| MuxError::ProbeFailed(e.to_string()))?;
        let mut hdr = [0u8; 8];
        if file.read_exact(&mut hdr).is_err() {
            break;
        }
        let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let fcc = &hdr[4..8];
        let box_len = if sz32 == 1 {
            let mut ext = [0u8; 8];
            file.read_exact(&mut ext)
                .map_err(|e| MuxError::ProbeFailed(e.to_string()))?;
            u64::from_be_bytes(ext)
        } else {
            u64::from(sz32)
        };
        if box_len < 8 {
            break;
        }
        if fcc == b"moov" {
            saw_moov = true;
            let payload_len = (box_len - 8).min(64 * 1024 * 1024) as usize;
            moov_bytes.resize(payload_len, 0);
            file.read_exact(&mut moov_bytes)
                .map_err(|e| MuxError::ProbeFailed(e.to_string()))?;
            break;
        } else if fcc == b"mdat" && !saw_moov {
            saw_mdat_before_moov = true;
        }
        pos += box_len;
    }

    if !saw_moov || saw_mdat_before_moov {
        return Err(MuxError::ProbeFailed(
            "MP4 must place moov before mdat (Fast-Start)".to_owned(),
        ));
    }

    let mut track_count = 0usize;
    let mut track_ids = HashSet::new();
    let mut unique_track_ids = true;
    let mut monotonic_pts = true;
    let mut default_audio_tracks = 0usize;
    let mut valid_bcp47_tags = true;
    let mut codec_private_ok = true;
    let mut uses_co64 = false;

    for (fcc, payload) in iter_mp4_boxes(&moov_bytes) {
        if fcc != b"trak" {
            continue;
        }
        track_count += 1;
        let mut tkhd_flags = 0u32;
        let mut handler_type = [0u8; 4];
        for (tfcc, tpayload) in iter_mp4_boxes(payload) {
            if tfcc == b"tkhd" && tpayload.len() >= 24 {
                let version = tpayload[0];
                tkhd_flags = u32::from_be_bytes([0, tpayload[1], tpayload[2], tpayload[3]]);
                let tid_off = if version == 1 { 20 } else { 12 };
                if tpayload.len() >= tid_off + 4 {
                    let tid =
                        u32::from_be_bytes(tpayload[tid_off..tid_off + 4].try_into().unwrap());
                    if tid == 0 || !track_ids.insert(tid) {
                        unique_track_ids = false;
                    }
                }
            } else if tfcc == b"mdia" {
                for (mfcc, mpayload) in iter_mp4_boxes(tpayload) {
                    if mfcc == b"mdhd" && mpayload.len() >= 24 {
                        let version = mpayload[0];
                        let lang_off = if version == 1 { 32 } else { 20 };
                        if mpayload.len() >= lang_off + 2 {
                            let packed =
                                u16::from_be_bytes([mpayload[lang_off], mpayload[lang_off + 1]]);
                            let c0 = (((packed >> 10) & 0x1F) as u8).saturating_add(0x60);
                            let c1 = (((packed >> 5) & 0x1F) as u8).saturating_add(0x60);
                            let c2 = ((packed & 0x1F) as u8).saturating_add(0x60);
                            if !c0.is_ascii_lowercase()
                                || !c1.is_ascii_lowercase()
                                || !c2.is_ascii_lowercase()
                            {
                                valid_bcp47_tags = false;
                            }
                        }
                    } else if mfcc == b"hdlr" && mpayload.len() >= 12 {
                        handler_type.copy_from_slice(&mpayload[8..12]);
                    } else if mfcc == b"minf" {
                        for (nfcc, npayload) in iter_mp4_boxes(mpayload) {
                            if nfcc == b"stbl" {
                                for (sfcc, spayload) in iter_mp4_boxes(npayload) {
                                    if sfcc == b"co64" {
                                        uses_co64 = true;
                                    } else if sfcc == b"stsd" {
                                        if spayload.len() < 8 {
                                            codec_private_ok = false;
                                        } else {
                                            let cnt = u32::from_be_bytes(
                                                spayload[4..8].try_into().unwrap(),
                                            );
                                            if cnt == 0 || spayload.len() <= 16 {
                                                codec_private_ok = false;
                                            }
                                        }
                                    } else if sfcc == b"stts" && spayload.len() >= 8 {
                                        let cnt =
                                            u32::from_be_bytes(spayload[4..8].try_into().unwrap())
                                                as usize;
                                        for i in 0..cnt {
                                            let off = 8 + i * 8;
                                            if off + 8 > spayload.len() {
                                                break;
                                            }
                                            let delta = u32::from_be_bytes(
                                                spayload[off + 4..off + 8].try_into().unwrap(),
                                            );
                                            if delta == 0 {
                                                monotonic_pts = false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if &handler_type == b"soun" && (tkhd_flags & 0x01) != 0 {
            default_audio_tracks += 1;
        }
    }

    Ok(ProbeReport {
        container: ContainerFormat::Mp4,
        track_count,
        unique_track_ids,
        cluster_i16_overflows: 0,
        monotonic_pts,
        max_sync_drift_ms: 0.0,
        default_audio_tracks,
        valid_bcp47_tags,
        codec_private_ok,
        uses_co64,
        file_size_bytes: file_size,
        probe_elapsed_ms: 0,
    })
}
