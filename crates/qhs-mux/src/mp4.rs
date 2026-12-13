//! Pure-Rust Streaming Fast-Start (`moov` before `mdat`) ISO-BMFF (`.mp4`) muxer (`Batch 4B`).
//!
//! - **Zero RAM `mdat_payload`**: streams packets directly to `BufWriter<File>` (`4 MiB`).
//! - **16-byte `mdat` `largesize` reservation + EOF patch** for streaming `> 4 GiB` safety.
//! - **Automatic `stco` -> `co64` upgrade** whenever file size exceeds `4 GiB` or `force_co64`.
//! - **`0.5–1.0s` (`750 ms`) temporal chunk interleaving** across video, audio, and subtitle tracks.
//! - **`ctts v1` signed `i32` composition offsets** for B-frame streams, **`elst`** edit lists,
//!   **`tkhd` rotation matrix**, **verbatim `stsd`** (`dvcC`/`dvvC`/`hvcC`/`avcC`/`av1C`/`vpcC`),
//!   and **`tx3g`/`wvtt`** subtitle tracks.

use std::{
    fs::File,
    io::{BufWriter, Seek, SeekFrom, Write},
    path::Path,
};

use qhs_dub::build_esds_payload;

use crate::{
    contracts::{
        AudioCodec, MuxAudioTrack, MuxRequest, MuxSubtitleTrack, MuxVideoTrack, SubtitleCodec,
        VideoCodec,
    },
    error::{MuxError, Result},
};

const TIMESCALE_VIDEO: u32 = 90_000;
const TIMESCALE_SUB: u32 = 1_000;
/// Temporal interleaving bucket size (`750 ms`, within `0.5–1.0s` target).
const INTERLEAVE_BUCKET_NS: u64 = 750_000_000;

fn box_bytes(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = 8u32.saturating_add(payload.len() as u32);
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + payload.len());
    inner.push(version);
    inner.extend_from_slice(&flags.to_be_bytes()[1..4]);
    inner.extend_from_slice(payload);
    box_bytes(fourcc, &inner)
}

#[derive(Clone, Copy)]
enum StreamItemRef {
    Video(usize),
    Audio(usize, usize),
    Subtitle(usize, usize),
}

struct PlannedItem {
    bucket: u64,
    pts_ns: u64,
    track_order: usize,
    kind: StreamItemRef,
    size: u32,
}

fn subtitle_payload_bytes(s: &MuxSubtitleTrack, cue_idx: usize) -> Vec<u8> {
    let c = &s.cues[cue_idx];
    let txt = if c.lines.is_empty() {
        c.raw_text.clone()
    } else {
        c.lines.join("\n")
    };
    let tb = txt.as_bytes();
    if s.codec == SubtitleCodec::Wvtt {
        // WebVTT sample box: `vttc` containing `payl`
        let payl = box_bytes(b"payl", tb);
        box_bytes(b"vttc", &payl)
    } else {
        let len_u16 = (tb.len().min(u16::MAX as usize)) as u16;
        let mut out = Vec::with_capacity(2 + usize::from(len_u16));
        out.extend_from_slice(&len_u16.to_be_bytes());
        out.extend_from_slice(&tb[..usize::from(len_u16)]);
        out
    }
}

/// Writes a Fast-Start (`moov` before `mdat`) `.mp4` file by streaming packets directly
/// to `BufWriter<File>` with 16-byte `mdat` `largesize` reservation + EOF patch,
/// `750 ms` temporal chunk interleaving, and automatic `stco` -> `co64` upgrade.
pub fn write_mp4(tmp_path: &Path, req: &MuxRequest) -> Result<()> {
    // 1. Plan 0.75s temporal chunk interleaving without copying packet payloads into RAM.
    let mut plan: Vec<PlannedItem> = Vec::new();
    for (i, p) in req.video.packets.iter().enumerate() {
        plan.push(PlannedItem {
            bucket: p.pts_ns / INTERLEAVE_BUCKET_NS,
            pts_ns: p.pts_ns,
            track_order: 0,
            kind: StreamItemRef::Video(i),
            size: p.data.len() as u32,
        });
    }
    for (a_idx, a) in req.audio_tracks.iter().enumerate() {
        for (i, p) in a.packets.iter().enumerate() {
            plan.push(PlannedItem {
                bucket: p.pts_ns / INTERLEAVE_BUCKET_NS,
                pts_ns: p.pts_ns,
                track_order: 1 + a_idx,
                kind: StreamItemRef::Audio(a_idx, i),
                size: p.data.len() as u32,
            });
        }
    }
    for (s_idx, s) in req.subtitle_tracks.iter().enumerate() {
        for (i, c) in s.cues.iter().enumerate() {
            let pts_ns = c.start_ms.saturating_mul(1_000_000);
            let sz = subtitle_payload_bytes(s, i).len() as u32;
            plan.push(PlannedItem {
                bucket: pts_ns / INTERLEAVE_BUCKET_NS,
                pts_ns,
                track_order: 1 + req.audio_tracks.len() + s_idx,
                kind: StreamItemRef::Subtitle(s_idx, i),
                size: sz,
            });
        }
    }
    plan.sort_by(|a, b| {
        a.bucket
            .cmp(&b.bucket)
            .then_with(|| a.track_order.cmp(&b.track_order))
            .then_with(|| a.pts_ns.cmp(&b.pts_ns))
    });

    // 2. Assign relative offsets and sizes per track from the interleaved plan.
    let mut video_offsets = vec![0u64; req.video.packets.len()];
    let mut video_sizes = vec![0u32; req.video.packets.len()];
    let mut audio_offsets: Vec<Vec<u64>> = req
        .audio_tracks
        .iter()
        .map(|a| vec![0u64; a.packets.len()])
        .collect();
    let mut audio_sizes: Vec<Vec<u32>> = req
        .audio_tracks
        .iter()
        .map(|a| vec![0u32; a.packets.len()])
        .collect();
    let mut sub_offsets: Vec<Vec<u64>> = req
        .subtitle_tracks
        .iter()
        .map(|s| vec![0u64; s.cues.len()])
        .collect();
    let mut sub_sizes: Vec<Vec<u32>> = req
        .subtitle_tracks
        .iter()
        .map(|s| vec![0u32; s.cues.len()])
        .collect();

    let mut mdat_payload_len = 0u64;
    for item in &plan {
        match item.kind {
            StreamItemRef::Video(i) => {
                video_offsets[i] = mdat_payload_len;
                video_sizes[i] = item.size;
            }
            StreamItemRef::Audio(a_idx, i) => {
                audio_offsets[a_idx][i] = mdat_payload_len;
                audio_sizes[a_idx][i] = item.size;
            }
            StreamItemRef::Subtitle(s_idx, i) => {
                sub_offsets[s_idx][i] = mdat_payload_len;
                sub_sizes[s_idx][i] = item.size;
            }
        }
        mdat_payload_len += u64::from(item.size);
    }

    // 3. Build ftyp
    let mut ftyp_payload = Vec::with_capacity(20);
    ftyp_payload.extend_from_slice(b"isom");
    ftyp_payload.extend_from_slice(&0x0000_0200u32.to_be_bytes());
    ftyp_payload.extend_from_slice(b"isomiso2avc1mp41");
    let ftyp = box_bytes(b"ftyp", &ftyp_payload);

    // 4. Two-pass moov size measurement with 16-byte mdat largesize reservation.
    let probe_moov = build_moov(
        req,
        0,
        req.force_co64,
        &video_offsets,
        &video_sizes,
        &audio_offsets,
        &audio_sizes,
        &sub_offsets,
        &sub_sizes,
    );
    let mdat_header_size = 16u64; // Always reserve 16-byte largesize header for streaming safety
    let est_total =
        ftyp.len() as u64 + probe_moov.len() as u64 + mdat_header_size + mdat_payload_len;
    let use_co64 = req.force_co64 || est_total > u64::from(u32::MAX);

    let dummy_moov = if use_co64 == req.force_co64 {
        probe_moov
    } else {
        build_moov(
            req,
            0,
            use_co64,
            &video_offsets,
            &video_sizes,
            &audio_offsets,
            &audio_sizes,
            &sub_offsets,
            &sub_sizes,
        )
    };
    let mdat_data_start = ftyp.len() as u64 + dummy_moov.len() as u64 + mdat_header_size;
    let final_moov = build_moov(
        req,
        mdat_data_start,
        use_co64,
        &video_offsets,
        &video_sizes,
        &audio_offsets,
        &audio_sizes,
        &sub_offsets,
        &sub_sizes,
    );

    // 5. Stream ftyp -> moov -> 16-byte mdat largesize reservation -> packets -> EOF size patch.
    let file = File::create(tmp_path).map_err(|source| MuxError::Io {
        path: tmp_path.to_path_buf(),
        source,
    })?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let io_err = |source: std::io::Error| MuxError::Io {
        path: tmp_path.to_path_buf(),
        source,
    };

    w.write_all(&ftyp).map_err(io_err)?;
    w.write_all(&final_moov).map_err(io_err)?;

    let mdat_box_start = w.stream_position().map_err(io_err)?;
    w.write_all(&1u32.to_be_bytes()).map_err(io_err)?;
    w.write_all(b"mdat").map_err(io_err)?;
    w.write_all(&0u64.to_be_bytes()).map_err(io_err)?;

    for item in &plan {
        match item.kind {
            StreamItemRef::Video(i) => {
                w.write_all(&req.video.packets[i].data).map_err(io_err)?;
            }
            StreamItemRef::Audio(a_idx, i) => {
                w.write_all(&req.audio_tracks[a_idx].packets[i].data)
                    .map_err(io_err)?;
            }
            StreamItemRef::Subtitle(s_idx, i) => {
                let bytes = subtitle_payload_bytes(&req.subtitle_tracks[s_idx], i);
                w.write_all(&bytes).map_err(io_err)?;
            }
        }
    }

    let file_end = w.stream_position().map_err(io_err)?;
    let actual_mdat_size = file_end - mdat_box_start;
    w.seek(SeekFrom::Start(mdat_box_start + 8))
        .map_err(io_err)?;
    w.write_all(&actual_mdat_size.to_be_bytes())
        .map_err(io_err)?;
    w.flush().map_err(io_err)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_moov(
    req: &MuxRequest,
    mdat_data_start: u64,
    use_co64: bool,
    video_offsets: &[u64],
    video_sizes: &[u32],
    audio_offsets: &[Vec<u64>],
    audio_sizes: &[Vec<u32>],
    sub_offsets: &[Vec<u64>],
    sub_sizes: &[Vec<u32>],
) -> Vec<u8> {
    let mut moov_inner = Vec::new();
    let max_end_ns = req
        .video
        .packets
        .iter()
        .map(|p| p.pts_ns + p.duration_ns)
        .max()
        .unwrap_or(0);
    let mvhd_dur = ((max_end_ns as u128 * u128::from(TIMESCALE_VIDEO)) / 1_000_000_000) as u32;
    let next_track_id = (2 + req.audio_tracks.len() + req.subtitle_tracks.len()) as u32;
    moov_inner.extend_from_slice(&build_mvhd(TIMESCALE_VIDEO, mvhd_dur.max(1), next_track_id));

    moov_inner.extend_from_slice(&build_video_trak(
        1,
        &req.video,
        mdat_data_start,
        use_co64,
        video_offsets,
        video_sizes,
    ));

    let mut tid = 2u32;
    let mut saw_default_audio = false;
    for (idx, a) in req.audio_tracks.iter().enumerate() {
        let is_def = if a.is_default && !saw_default_audio {
            saw_default_audio = true;
            true
        } else {
            false
        };
        moov_inner.extend_from_slice(&build_audio_trak(
            tid,
            a,
            is_def,
            mdat_data_start,
            use_co64,
            &audio_offsets[idx],
            &audio_sizes[idx],
        ));
        tid += 1;
    }

    for (idx, s) in req.subtitle_tracks.iter().enumerate() {
        moov_inner.extend_from_slice(&build_subtitle_trak(
            tid,
            s,
            mdat_data_start,
            use_co64,
            &sub_offsets[idx],
            &sub_sizes[idx],
        ));
        tid += 1;
    }

    box_bytes(b"moov", &moov_inner)
}

fn build_mvhd(timescale: u32, duration: u32, next_track_id: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(96);
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    p.extend_from_slice(&0x0100u16.to_be_bytes());
    p.extend_from_slice(&[0u8; 10]);
    for v in [0x0001_0000i32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&[0u8; 24]);
    p.extend_from_slice(&next_track_id.to_be_bytes());
    full_box(b"mvhd", 0, 0, &p)
}

fn build_tkhd(
    track_id: u32,
    duration: u32,
    width: u32,
    height: u32,
    is_audio: bool,
    rotation: Option<[i32; 9]>,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(80);
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&track_id.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&[0u8; 8]);
    p.extend_from_slice(&0u16.to_be_bytes());
    p.extend_from_slice(&(if is_audio { 1u16 } else { 0u16 }).to_be_bytes());
    p.extend_from_slice(&(if is_audio { 0x0100u16 } else { 0u16 }).to_be_bytes());
    p.extend_from_slice(&0u16.to_be_bytes());
    let matrix = rotation.unwrap_or([0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000]);
    for v in matrix {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&(width << 16).to_be_bytes());
    p.extend_from_slice(&(height << 16).to_be_bytes());
    full_box(b"tkhd", 0, 0x0000_0007, &p)
}

fn build_mdhd(timescale: u32, duration: u32, lang_iso639_2: &str) -> Vec<u8> {
    let mut p = Vec::with_capacity(20);
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    let mut b = lang_iso639_2.as_bytes().to_vec();
    while b.len() < 3 {
        b.push(b'u');
    }
    let packed = ((u16::from(b[0].saturating_sub(0x60)) & 0x1F) << 10)
        | ((u16::from(b[1].saturating_sub(0x60)) & 0x1F) << 5)
        | (u16::from(b[2].saturating_sub(0x60)) & 0x1F);
    p.extend_from_slice(&packed.to_be_bytes());
    p.extend_from_slice(&0u16.to_be_bytes());
    full_box(b"mdhd", 0, 0, &p)
}

fn build_hdlr(handler_type: &[u8; 4], name: &str) -> Vec<u8> {
    let mut p = Vec::with_capacity(24 + name.len());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(handler_type);
    p.extend_from_slice(&[0u8; 12]);
    p.extend_from_slice(name.as_bytes());
    p.push(0);
    full_box(b"hdlr", 0, 0, &p)
}

#[allow(clippy::too_many_arguments)]
fn build_stbl(
    stsd_entry: Vec<u8>,
    sample_deltas: &[u32],
    ctts_offsets: Option<&[i32]>,
    sample_sizes: &[u32],
    chunk_offsets: &[u64],
    mdat_data_start: u64,
    use_co64: bool,
    sync_indices_1based: Option<&[u32]>,
) -> Vec<u8> {
    let mut stsd_p = Vec::with_capacity(8 + stsd_entry.len());
    stsd_p.extend_from_slice(&1u32.to_be_bytes());
    stsd_p.extend_from_slice(&stsd_entry);
    let stsd = full_box(b"stsd", 0, 0, &stsd_p);

    let mut stts_p = Vec::with_capacity(4 + sample_deltas.len() * 8);
    stts_p.extend_from_slice(&(sample_deltas.len() as u32).to_be_bytes());
    for &d in sample_deltas {
        stts_p.extend_from_slice(&1u32.to_be_bytes());
        stts_p.extend_from_slice(&d.max(1).to_be_bytes());
    }
    let stts = full_box(b"stts", 0, 0, &stts_p);

    let mut stsc_p = Vec::with_capacity(16);
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    let stsc = full_box(b"stsc", 0, 0, &stsc_p);

    let mut stsz_p = Vec::with_capacity(8 + sample_sizes.len() * 4);
    stsz_p.extend_from_slice(&0u32.to_be_bytes());
    stsz_p.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
    for &sz in sample_sizes {
        stsz_p.extend_from_slice(&sz.to_be_bytes());
    }
    let stsz = full_box(b"stsz", 0, 0, &stsz_p);

    let chunk_box = if use_co64 {
        let mut p = Vec::with_capacity(4 + chunk_offsets.len() * 8);
        p.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
        for &off in chunk_offsets {
            p.extend_from_slice(&(mdat_data_start + off).to_be_bytes());
        }
        full_box(b"co64", 0, 0, &p)
    } else {
        let mut p = Vec::with_capacity(4 + chunk_offsets.len() * 4);
        p.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
        for &off in chunk_offsets {
            p.extend_from_slice(&((mdat_data_start + off) as u32).to_be_bytes());
        }
        full_box(b"stco", 0, 0, &p)
    };

    let mut inner = Vec::new();
    inner.extend_from_slice(&stsd);
    inner.extend_from_slice(&stts);
    if let Some(ctts) = ctts_offsets
        && ctts.iter().any(|&c| c != 0)
    {
        let mut ctts_p = Vec::with_capacity(4 + ctts.len() * 8);
        ctts_p.extend_from_slice(&(ctts.len() as u32).to_be_bytes());
        for &c in ctts {
            ctts_p.extend_from_slice(&1u32.to_be_bytes());
            ctts_p.extend_from_slice(&c.to_be_bytes());
        }
        inner.extend_from_slice(&full_box(b"ctts", 1, 0, &ctts_p));
    }
    if let Some(syncs) = sync_indices_1based {
        let mut stss_p = Vec::with_capacity(4 + syncs.len() * 4);
        stss_p.extend_from_slice(&(syncs.len() as u32).to_be_bytes());
        for &s in syncs {
            stss_p.extend_from_slice(&s.to_be_bytes());
        }
        inner.extend_from_slice(&full_box(b"stss", 0, 0, &stss_p));
    }
    inner.extend_from_slice(&stsc);
    inner.extend_from_slice(&stsz);
    inner.extend_from_slice(&chunk_box);
    box_bytes(b"stbl", &inner)
}

fn build_dinf() -> Vec<u8> {
    let url = full_box(b"url ", 0, 1, &[]);
    let mut dref_p = Vec::with_capacity(4 + url.len());
    dref_p.extend_from_slice(&1u32.to_be_bytes());
    dref_p.extend_from_slice(&url);
    let dref = full_box(b"dref", 0, 0, &dref_p);
    box_bytes(b"dinf", &dref)
}

fn build_video_trak(
    track_id: u32,
    v: &MuxVideoTrack,
    mdat_data_start: u64,
    use_co64: bool,
    offsets: &[u64],
    sizes: &[u32],
) -> Vec<u8> {
    let dur_ns: u64 = v.packets.iter().map(|p| p.duration_ns).sum();
    let dur_ticks = ((dur_ns as u128 * u128::from(TIMESCALE_VIDEO)) / 1_000_000_000) as u32;
    let deltas: Vec<u32> = v
        .packets
        .iter()
        .map(|p| ((p.duration_ns as u128 * u128::from(TIMESCALE_VIDEO)) / 1_000_000_000) as u32)
        .collect();

    // Compute signed ctts v1 offsets if presentation timestamps are reordered (B-frames).
    let mut dts_ns_acc = 0u64;
    let mut ctts_offsets = Vec::with_capacity(v.packets.len());
    for p in &v.packets {
        let pts_ticks = ((p.pts_ns as u128 * u128::from(TIMESCALE_VIDEO)) / 1_000_000_000) as i64;
        let dts_ticks = ((dts_ns_acc as u128 * u128::from(TIMESCALE_VIDEO)) / 1_000_000_000) as i64;
        ctts_offsets.push((pts_ticks - dts_ticks) as i32);
        dts_ns_acc = dts_ns_acc.saturating_add(p.duration_ns);
    }

    let syncs: Vec<u32> = v
        .packets
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_keyframe)
        .map(|(i, _)| i as u32 + 1)
        .collect();

    let (sample_fcc, cfg_fcc) = match v.codec {
        VideoCodec::H264 => (*b"avc1", *b"avcC"),
        VideoCodec::Hevc => (*b"hvc1", *b"hvcC"),
        VideoCodec::Av1 => (*b"av01", *b"av1C"),
        VideoCodec::Vp9 => (*b"vp09", *b"vpcC"),
    };
    let mut se = Vec::with_capacity(128 + v.codec_private.len());
    se.extend_from_slice(&[0u8; 6]);
    se.extend_from_slice(&1u16.to_be_bytes());
    se.extend_from_slice(&[0u8; 16]);
    se.extend_from_slice(&(v.width as u16).to_be_bytes());
    se.extend_from_slice(&(v.height as u16).to_be_bytes());
    se.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    se.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    se.extend_from_slice(&0u32.to_be_bytes());
    se.extend_from_slice(&1u16.to_be_bytes());
    se.extend_from_slice(&[0u8; 32]);
    se.extend_from_slice(&0x0018u16.to_be_bytes());
    se.extend_from_slice(&(-1i16).to_be_bytes());
    if !v.codec_private.is_empty() {
        se.extend_from_slice(&box_bytes(&cfg_fcc, &v.codec_private));
    }
    for (atom_name, atom_data) in &v.hdr_atoms {
        if atom_name.len() == 4 {
            let mut fcc = [0u8; 4];
            fcc.copy_from_slice(atom_name.as_bytes());
            se.extend_from_slice(&box_bytes(&fcc, atom_data));
        }
    }
    let stsd_entry = box_bytes(&sample_fcc, &se);
    let stbl = build_stbl(
        stsd_entry,
        &deltas,
        Some(&ctts_offsets),
        sizes,
        offsets,
        mdat_data_start,
        use_co64,
        Some(&syncs),
    );
    let vmhd = full_box(b"vmhd", 0, 1, &[0u8; 8]);
    let mut minf_i = Vec::new();
    minf_i.extend_from_slice(&vmhd);
    minf_i.extend_from_slice(&build_dinf());
    minf_i.extend_from_slice(&stbl);
    let minf = box_bytes(b"minf", &minf_i);

    let mut mdia_i = Vec::new();
    mdia_i.extend_from_slice(&build_mdhd(TIMESCALE_VIDEO, dur_ticks.max(1), "und"));
    mdia_i.extend_from_slice(&build_hdlr(b"vide", "VideoHandler"));
    mdia_i.extend_from_slice(&minf);
    let mdia = box_bytes(b"mdia", &mdia_i);

    let mut trak_i = Vec::new();
    trak_i.extend_from_slice(&build_tkhd(
        track_id,
        dur_ticks.max(1),
        v.width,
        v.height,
        false,
        v.rotation_matrix,
    ));
    if v.effective_start_ns != 0 {
        let mut elst_p = Vec::with_capacity(28);
        if v.effective_start_ns > 0 {
            let lead_ticks = ((v.effective_start_ns as u128 * u128::from(TIMESCALE_VIDEO))
                / 1_000_000_000) as u32;
            elst_p.extend_from_slice(&2u32.to_be_bytes());
            elst_p.extend_from_slice(&lead_ticks.to_be_bytes());
            elst_p.extend_from_slice(&(-1i32).to_be_bytes());
            elst_p.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            elst_p.extend_from_slice(&dur_ticks.max(1).to_be_bytes());
            elst_p.extend_from_slice(&0i32.to_be_bytes());
            elst_p.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        } else {
            let skip_ticks = (((-v.effective_start_ns) as u128 * u128::from(TIMESCALE_VIDEO))
                / 1_000_000_000) as i32;
            elst_p.extend_from_slice(&1u32.to_be_bytes());
            elst_p.extend_from_slice(&dur_ticks.max(1).to_be_bytes());
            elst_p.extend_from_slice(&skip_ticks.to_be_bytes());
            elst_p.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        }
        trak_i.extend_from_slice(&box_bytes(b"edts", &full_box(b"elst", 0, 0, &elst_p)));
    }
    trak_i.extend_from_slice(&mdia);
    box_bytes(b"trak", &trak_i)
}

fn build_audio_trak(
    track_id: u32,
    a: &MuxAudioTrack,
    is_default: bool,
    mdat_data_start: u64,
    use_co64: bool,
    offsets: &[u64],
    sizes: &[u32],
) -> Vec<u8> {
    let sr = a.sample_rate.max(1);
    let dur_ns: u64 = a.packets.iter().map(|p| p.duration_ns).sum();
    let dur_ticks = ((dur_ns as u128 * u128::from(sr)) / 1_000_000_000) as u32;
    let deltas: Vec<u32> = a
        .packets
        .iter()
        .map(|p| ((p.duration_ns as u128 * u128::from(sr)) / 1_000_000_000) as u32)
        .collect();

    let mut se = Vec::with_capacity(64);
    se.extend_from_slice(&[0u8; 6]);
    se.extend_from_slice(&1u16.to_be_bytes());
    se.extend_from_slice(&[0u8; 8]);
    se.extend_from_slice(&a.channels.to_be_bytes());
    se.extend_from_slice(&16u16.to_be_bytes());
    se.extend_from_slice(&[0u8; 4]);
    se.extend_from_slice(&(sr << 16).to_be_bytes());
    if a.codec == AudioCodec::AacLc && a.codec_private.len() >= 2 {
        let asc = [a.codec_private[0], a.codec_private[1]];
        let esds = build_esds_payload(&asc, 128_000, 96_000);
        se.extend_from_slice(&box_bytes(b"esds", &esds));
    }
    let stsd_entry = box_bytes(b"mp4a", &se);
    let stbl = build_stbl(
        stsd_entry,
        &deltas,
        None,
        sizes,
        offsets,
        mdat_data_start,
        use_co64,
        None,
    );

    let smhd = full_box(b"smhd", 0, 0, &[0u8; 4]);
    let mut minf_i = Vec::new();
    minf_i.extend_from_slice(&smhd);
    minf_i.extend_from_slice(&build_dinf());
    minf_i.extend_from_slice(&stbl);
    let minf = box_bytes(b"minf", &minf_i);

    let mut mdia_i = Vec::new();
    mdia_i.extend_from_slice(&build_mdhd(sr, dur_ticks.max(1), &a.language_legacy));
    mdia_i.extend_from_slice(&build_hdlr(b"soun", &a.name));
    mdia_i.extend_from_slice(&minf);
    let mdia = box_bytes(b"mdia", &mdia_i);

    let mut trak_i = Vec::new();
    let tkhd_flags: u32 = if is_default { 0x0000_0007 } else { 0x0000_0002 };
    let mut tkhd = build_tkhd(track_id, dur_ticks.max(1), 0, 0, true, None);
    tkhd[9..12].copy_from_slice(&tkhd_flags.to_be_bytes()[1..4]);
    trak_i.extend_from_slice(&tkhd);

    if a.priming_samples > 0 {
        let mut elst_p = Vec::with_capacity(16);
        elst_p.extend_from_slice(&1u32.to_be_bytes());
        elst_p.extend_from_slice(&dur_ticks.max(1).to_be_bytes());
        elst_p.extend_from_slice(&a.priming_samples.to_be_bytes());
        elst_p.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        let edts = box_bytes(b"edts", &full_box(b"elst", 0, 0, &elst_p));
        trak_i.extend_from_slice(&edts);
    }

    trak_i.extend_from_slice(&mdia);
    box_bytes(b"trak", &trak_i)
}

fn build_subtitle_trak(
    track_id: u32,
    s: &MuxSubtitleTrack,
    mdat_data_start: u64,
    use_co64: bool,
    offsets: &[u64],
    sizes: &[u32],
) -> Vec<u8> {
    let dur_ms: u32 = s
        .cues
        .iter()
        .map(|c| c.end_ms.saturating_sub(c.start_ms) as u32)
        .sum();
    let deltas: Vec<u32> = s
        .cues
        .iter()
        .map(|c| c.end_ms.saturating_sub(c.start_ms).max(1) as u32)
        .collect();

    let stsd_entry = if s.codec == SubtitleCodec::Wvtt {
        let vttc_cfg = box_bytes(b"vttC", b"WEBVTT\n\n");
        let mut wvtt_p = Vec::with_capacity(8 + vttc_cfg.len());
        wvtt_p.extend_from_slice(&[0u8; 6]);
        wvtt_p.extend_from_slice(&1u16.to_be_bytes());
        wvtt_p.extend_from_slice(&vttc_cfg);
        box_bytes(b"wvtt", &wvtt_p)
    } else {
        let mut tx3g_p = vec![0u8; 38];
        tx3g_p[7] = 1;
        box_bytes(b"tx3g", &tx3g_p)
    };

    let stbl = build_stbl(
        stsd_entry,
        &deltas,
        None,
        sizes,
        offsets,
        mdat_data_start,
        use_co64,
        None,
    );
    let nmhd = full_box(b"nmhd", 0, 0, &[]);
    let mut minf_i = Vec::new();
    minf_i.extend_from_slice(&nmhd);
    minf_i.extend_from_slice(&build_dinf());
    minf_i.extend_from_slice(&stbl);
    let minf = box_bytes(b"minf", &minf_i);

    let mut mdia_i = Vec::new();
    mdia_i.extend_from_slice(&build_mdhd(
        TIMESCALE_SUB,
        dur_ms.max(1),
        &s.language_legacy,
    ));
    mdia_i.extend_from_slice(&build_hdlr(b"sbtl", &s.name));
    mdia_i.extend_from_slice(&minf);
    let mdia = box_bytes(b"mdia", &mdia_i);

    let mut trak_i = Vec::new();
    let mut tkhd = build_tkhd(track_id, dur_ms.max(1), 0, 0, false, None);
    let tkhd_flags: u32 = if s.is_default {
        0x0000_0007
    } else {
        0x0000_0002
    };
    tkhd[9..12].copy_from_slice(&tkhd_flags.to_be_bytes()[1..4]);
    trak_i.extend_from_slice(&tkhd);
    trak_i.extend_from_slice(&mdia);
    box_bytes(b"trak", &trak_i)
}
