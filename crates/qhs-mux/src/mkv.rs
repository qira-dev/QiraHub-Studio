//! Pure-Rust Matroska (`oxideav-mkv`) 250-track single-pass muxer (`plan/08`, §6).

use std::{
    cmp::Ordering,
    fs::File,
    io::{BufWriter, Seek, SeekFrom, Write},
    path::Path,
};

use crate::{
    contracts::{
        MKV_MAX_CLUSTER_DELTA_TICKS, MKV_TIMECODE_SCALE_NS, MuxAttachment, MuxAudioTrack,
        MuxRequest, MuxSubtitleTrack, MuxVideoTrack, SubtitleCodec,
    },
    error::{MuxError, Result},
};

// EBML / Matroska Element IDs
const ID_EBML: u32 = 0x1A45_DFA3;
const ID_EBML_VERSION: u32 = 0x4286;
const ID_EBML_READ_VERSION: u32 = 0x42F7;
const ID_EBML_MAX_ID_LENGTH: u32 = 0x42F2;
const ID_EBML_MAX_SIZE_LENGTH: u32 = 0x42F3;
const ID_DOC_TYPE: u32 = 0x4282;
const ID_DOC_TYPE_VERSION: u32 = 0x4287;
const ID_DOC_TYPE_READ_VERSION: u32 = 0x4285;

const ID_SEGMENT: u32 = 0x1853_8067;
const ID_SEEK_HEAD: u32 = 0x114D_9B74;
const ID_SEEK: u32 = 0x4DBB;
const ID_SEEK_ID: u32 = 0x53AB;
const ID_SEEK_POSITION: u32 = 0x53AC;
const ID_VOID: u32 = 0xEC;

const ID_INFO: u32 = 0x1549_A966;
const ID_TIMECODE_SCALE: u32 = 0x002A_D7B1;
const ID_DURATION: u32 = 0x4489;
const ID_MUXING_APP: u32 = 0x4D80;
const ID_WRITING_APP: u32 = 0x5741;

const ID_TRACKS: u32 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_UID: u32 = 0x73C5;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_FLAG_DEFAULT: u32 = 0x88;
const ID_FLAG_LACING: u32 = 0x9C;
const ID_CODEC_ID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_CODEC_DELAY: u32 = 0x56AA;
const ID_SEEK_PRE_ROLL: u32 = 0x56BB;
const ID_NAME: u32 = 0x536E;
const ID_LANGUAGE: u32 = 0x0022_B59C;
const ID_LANGUAGE_BCP47: u32 = 0x0022_B59D;
const ID_BLOCK_ADDITION_MAPPING: u32 = 0x41E4;
const ID_BLOCK_ADD_ID_VALUE: u32 = 0x41F0;
const ID_BLOCK_ADD_ID_NAME: u32 = 0x41A4;
const ID_BLOCK_ADD_ID_TYPE: u32 = 0x41E7;
const ID_BLOCK_ADD_ID_EXTRA_DATA: u32 = 0x41ED;

const ID_VIDEO: u32 = 0xE0;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;
const ID_DISPLAY_WIDTH: u32 = 0x54B0;
const ID_DISPLAY_HEIGHT: u32 = 0x54BA;

const ID_AUDIO: u32 = 0xE1;
const ID_SAMPLING_FREQUENCY: u32 = 0xB5;
const ID_CHANNELS: u32 = 0x9F;

const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_TIMESTAMP: u32 = 0xE7;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_DISCARD_PADDING: u32 = 0x75A2;

const ID_CUES: u32 = 0x1C53_BB6B;
const ID_CUE_POINT: u32 = 0xBB;
const ID_CUE_TIME: u32 = 0xB3;
const ID_CUE_TRACK_POSITIONS: u32 = 0xB7;
const ID_CUE_TRACK: u32 = 0xF7;
const ID_CUE_CLUSTER_POSITION: u32 = 0xF1;
const ID_CUE_RELATIVE_POSITION: u32 = 0xF0;

const ID_ATTACHMENTS: u32 = 0x1941_A469;
const ID_ATTACHED_FILE: u32 = 0x61A7;
const ID_FILE_NAME: u32 = 0x466E;
const ID_FILE_MIME_TYPE: u32 = 0x4660;
const ID_FILE_DATA: u32 = 0x465C;
const ID_FILE_UID: u32 = 0x46AE;

/// Encodes an EBML element ID in big-endian bytes (1..=4 bytes).
#[inline]
fn encode_id(id: u32, buf: &mut Vec<u8>) {
    if id <= 0xFF {
        buf.push(id as u8);
    } else if id <= 0xFFFF {
        buf.extend_from_slice(&(id as u16).to_be_bytes());
    } else if id <= 0xFF_FFFF {
        let b = id.to_be_bytes();
        buf.extend_from_slice(&b[1..4]);
    } else {
        buf.extend_from_slice(&id.to_be_bytes());
    }
}

/// Encodes an EBML VINT unsigned value (data size or Block track number).
/// Tracks `1..=126` use 1-byte VINT (`0x80 | n`); tracks `127..=16382` use 2-byte VINT (`0x4000 | n`).
#[inline]
pub fn encode_ebml_vint(val: u64, buf: &mut Vec<u8>) {
    if val < 0x7F {
        buf.push(0x80 | (val as u8));
    } else if val < 0x3FFF {
        let v = 0x4000u16 | (val as u16);
        buf.extend_from_slice(&v.to_be_bytes());
    } else if val < 0x1F_FFFF {
        let v = 0x20_0000u32 | (val as u32);
        buf.extend_from_slice(&v.to_be_bytes()[1..4]);
    } else if val < 0x0FFF_FFFF {
        let v = 0x1000_0000u32 | (val as u32);
        buf.extend_from_slice(&v.to_be_bytes());
    } else {
        let v = 0x0100_0000_0000_0000u64 | val;
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

/// Encodes an EBML 8-byte fixed VINT size (`0x0100_0000_0000_0000 | size`) for back-patching.
#[inline]
fn encode_vint_8byte(val: u64) -> [u8; 8] {
    (0x0100_0000_0000_0000u64 | val).to_be_bytes()
}

fn push_uint(buf: &mut Vec<u8>, id: u32, val: u64) {
    encode_id(id, buf);
    let bytes = val.to_be_bytes();
    let first_nz = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    let slice = &bytes[first_nz..];
    encode_ebml_vint(slice.len() as u64, buf);
    buf.extend_from_slice(slice);
}

fn push_sint(buf: &mut Vec<u8>, id: u32, val: i64) {
    encode_id(id, buf);
    let bytes = val.to_be_bytes();
    encode_ebml_vint(bytes.len() as u64, buf);
    buf.extend_from_slice(&bytes);
}

fn push_float64(buf: &mut Vec<u8>, id: u32, val: f64) {
    encode_id(id, buf);
    encode_ebml_vint(8, buf);
    buf.extend_from_slice(&val.to_be_bytes());
}

fn push_str(buf: &mut Vec<u8>, id: u32, s: &str) {
    encode_id(id, buf);
    encode_ebml_vint(s.len() as u64, buf);
    buf.extend_from_slice(s.as_bytes());
}

fn push_bytes(buf: &mut Vec<u8>, id: u32, data: &[u8]) {
    encode_id(id, buf);
    encode_ebml_vint(data.len() as u64, buf);
    buf.extend_from_slice(data);
}

fn push_master(buf: &mut Vec<u8>, id: u32, inner: &[u8]) {
    encode_id(id, buf);
    encode_ebml_vint(inner.len() as u64, buf);
    buf.extend_from_slice(inner);
}

#[derive(Clone)]
struct InterleavedItem<'a> {
    track_number: u64,
    pts_ticks: i64,
    duration_ticks: u64,
    is_video_keyframe: bool,
    is_subtitle: bool,
    discard_padding_ns: u64,
    payload: std::borrow::Cow<'a, [u8]>,
}

impl Ord for InterleavedItem<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.pts_ticks
            .cmp(&other.pts_ticks)
            .then_with(|| self.track_number.cmp(&other.track_number))
    }
}

impl PartialOrd for InterleavedItem<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for InterleavedItem<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.pts_ticks == other.pts_ticks && self.track_number == other.track_number
    }
}

impl Eq for InterleavedItem<'_> {}

struct CueEntry {
    time_ticks: u64,
    track_number: u64,
    cluster_pos_in_segment: u64,
    relative_pos_in_cluster: u64,
}

/// Writes a complete Matroska (`.mkv`) file in a single pass with `4 MiB` `BufWriter`,
/// `0.1 ms` `TimecodeScale`, `i16` Cluster split guard (`delta_ticks > 30_000`),
/// 2-byte VINT `TrackNumber`s for tracks `127+`, `BlockGroup` + `BlockDuration` for subtitles,
/// `SeekHead` + `Void` back-patching, `Cues`, and `Attachments`.
pub fn write_mkv(tmp_path: &Path, req: &MuxRequest) -> Result<()> {
    let file = File::create(tmp_path).map_err(|source| MuxError::Io {
        path: tmp_path.to_path_buf(),
        source,
    })?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let io_err = |source: std::io::Error| MuxError::Io {
        path: tmp_path.to_path_buf(),
        source,
    };

    // 1. EBML Header
    let mut ebml_inner = Vec::with_capacity(48);
    push_uint(&mut ebml_inner, ID_EBML_VERSION, 1);
    push_uint(&mut ebml_inner, ID_EBML_READ_VERSION, 1);
    push_uint(&mut ebml_inner, ID_EBML_MAX_ID_LENGTH, 4);
    push_uint(&mut ebml_inner, ID_EBML_MAX_SIZE_LENGTH, 8);
    push_str(&mut ebml_inner, ID_DOC_TYPE, "matroska");
    push_uint(&mut ebml_inner, ID_DOC_TYPE_VERSION, 4);
    push_uint(&mut ebml_inner, ID_DOC_TYPE_READ_VERSION, 2);
    let mut ebml_hdr = Vec::with_capacity(64);
    push_master(&mut ebml_hdr, ID_EBML, &ebml_inner);
    w.write_all(&ebml_hdr).map_err(io_err)?;

    // 2. Segment Header (8-byte VINT placeholder for back-patching)
    let mut seg_hdr = Vec::with_capacity(12);
    encode_id(ID_SEGMENT, &mut seg_hdr);
    let seg_size_pos = w.stream_position().map_err(io_err)? + seg_hdr.len() as u64;
    seg_hdr.extend_from_slice(&encode_vint_8byte(0));
    w.write_all(&seg_hdr).map_err(io_err)?;
    let segment_data_start = w.stream_position().map_err(io_err)?;

    // 3. Reserve SeekHead + Void area (128 bytes fixed)
    let seek_head_pos = w.stream_position().map_err(io_err)?;
    let seek_reserve = vec![0u8; 128];
    w.write_all(&seek_reserve).map_err(io_err)?;

    // 4. Compute total duration in 0.1 ms ticks & build SegmentInfo
    let max_end_ns = compute_max_end_ns(req);
    let duration_ticks = (max_end_ns as f64) / (MKV_TIMECODE_SCALE_NS as f64);
    let info_pos_rel = w.stream_position().map_err(io_err)? - segment_data_start;
    let mut info_inner = Vec::with_capacity(64);
    push_uint(&mut info_inner, ID_TIMECODE_SCALE, MKV_TIMECODE_SCALE_NS);
    push_float64(&mut info_inner, ID_DURATION, duration_ticks.max(1.0));
    push_str(&mut info_inner, ID_MUXING_APP, "QiraHub-Studio");
    push_str(&mut info_inner, ID_WRITING_APP, "oxideav-mkv/0.1");
    let mut info_elem = Vec::with_capacity(80);
    push_master(&mut info_elem, ID_INFO, &info_inner);
    w.write_all(&info_elem).map_err(io_err)?;

    // 5. Tracks (1 = Video, 2.. = Audio, ... = Subtitles)
    let tracks_pos_rel = w.stream_position().map_err(io_err)? - segment_data_start;
    let tracks_elem = build_tracks_element(&req.video, &req.audio_tracks, &req.subtitle_tracks)?;
    w.write_all(&tracks_elem).map_err(io_err)?;

    // 6. Gather & sort interleaved packets (Sparse-Cluster Interleaving)
    let mut items = collect_interleaved_items(req);
    items.sort();

    // 7. Write Clusters with i16 Cluster Split Guard (delta_ticks > 30_000)
    let mut cues = Vec::new();
    let mut cluster_start_ticks: Option<i64> = None;
    let mut cluster_buf: Vec<u8> = Vec::with_capacity(256 * 1024);
    let mut cluster_blocks_count = 0usize;

    let flush_cluster =
        |w: &mut BufWriter<File>, start_ticks: i64, buf: &mut Vec<u8>| -> Result<()> {
            if buf.is_empty() {
                return Ok(());
            }
            let mut inner = Vec::with_capacity(16 + buf.len());
            push_uint(&mut inner, ID_TIMESTAMP, start_ticks.max(0) as u64);
            inner.extend_from_slice(buf);
            let mut cluster = Vec::with_capacity(16 + inner.len());
            push_master(&mut cluster, ID_CLUSTER, &inner);
            w.write_all(&cluster).map_err(io_err)?;
            buf.clear();
            Ok(())
        };

    // Track cluster start file offset for Cues
    let mut current_cluster_seg_pos = w.stream_position().map_err(io_err)? - segment_data_start;
    let mut current_cluster_header_overhead = 0u64;

    for item in &items {
        let need_new_cluster = match cluster_start_ticks {
            None => true,
            Some(base) => {
                let delta = item.pts_ticks - base;
                delta > MKV_MAX_CLUSTER_DELTA_TICKS
                    || (item.is_video_keyframe && delta > 10_000 && cluster_blocks_count > 0)
            }
        };

        if need_new_cluster {
            if let Some(base) = cluster_start_ticks {
                flush_cluster(&mut w, base, &mut cluster_buf)?;
            }
            cluster_start_ticks = Some(item.pts_ticks);
            cluster_blocks_count = 0;
            current_cluster_seg_pos = w.stream_position().map_err(io_err)? - segment_data_start;
            let mut ts_probe = Vec::with_capacity(16);
            push_uint(&mut ts_probe, ID_TIMESTAMP, item.pts_ticks.max(0) as u64);
            // Relative byte offset inside the Cluster data payload (after Cluster ID + size VINT).
            current_cluster_header_overhead = ts_probe.len() as u64;
        }

        let base = cluster_start_ticks.unwrap_or(0);
        let rel_i16 = (item.pts_ticks - base).clamp(-32_768, 32_767) as i16;
        let block_rel_pos = current_cluster_header_overhead + cluster_buf.len() as u64;

        if item.is_video_keyframe {
            cues.push(CueEntry {
                time_ticks: item.pts_ticks.max(0) as u64,
                track_number: item.track_number,
                cluster_pos_in_segment: current_cluster_seg_pos,
                relative_pos_in_cluster: block_rel_pos,
            });
        }

        if item.is_subtitle || item.discard_padding_ns > 0 {
            // Mandatory BlockGroup + Block + BlockDuration (for subtitles) / DiscardPadding (for Opus EOS)
            let mut block_payload = Vec::with_capacity(8 + item.payload.len());
            encode_ebml_vint(item.track_number, &mut block_payload);
            block_payload.extend_from_slice(&rel_i16.to_be_bytes());
            block_payload.push(0x00); // flags: no lacing
            block_payload.extend_from_slice(&item.payload);

            let mut bg_inner = Vec::with_capacity(32 + block_payload.len());
            push_bytes(&mut bg_inner, ID_BLOCK, &block_payload);
            if item.is_subtitle {
                push_uint(&mut bg_inner, ID_BLOCK_DURATION, item.duration_ticks.max(1));
            }
            if item.discard_padding_ns > 0 {
                push_sint(
                    &mut bg_inner,
                    ID_DISCARD_PADDING,
                    item.discard_padding_ns as i64,
                );
            }
            push_master(&mut cluster_buf, ID_BLOCK_GROUP, &bg_inner);
        } else {
            let mut sb_payload = Vec::with_capacity(8 + item.payload.len());
            encode_ebml_vint(item.track_number, &mut sb_payload);
            sb_payload.extend_from_slice(&rel_i16.to_be_bytes());
            sb_payload.push(if item.is_video_keyframe { 0x80 } else { 0x00 });
            sb_payload.extend_from_slice(&item.payload);
            push_bytes(&mut cluster_buf, ID_SIMPLE_BLOCK, &sb_payload);
        }
        cluster_blocks_count += 1;
    }

    if let Some(base) = cluster_start_ticks {
        flush_cluster(&mut w, base, &mut cluster_buf)?;
    }

    // 8. Cues
    let cues_pos_rel = w.stream_position().map_err(io_err)? - segment_data_start;
    let cues_elem = build_cues_element(&cues);
    w.write_all(&cues_elem).map_err(io_err)?;

    // 9. Attachments (preserved TTF/OTF fonts)
    let attachments_pos_rel = if !req.attachments.is_empty() {
        let pos = w.stream_position().map_err(io_err)? - segment_data_start;
        let att_elem = build_attachments_element(&req.attachments);
        w.write_all(&att_elem).map_err(io_err)?;
        Some(pos)
    } else {
        None
    };

    // 10. Back-patch Segment size and SeekHead + Void
    let file_end = w.stream_position().map_err(io_err)?;
    let segment_payload_len = file_end - segment_data_start;
    w.seek(SeekFrom::Start(seg_size_pos)).map_err(io_err)?;
    w.write_all(&encode_vint_8byte(segment_payload_len))
        .map_err(io_err)?;

    let seek_head_buf = build_seek_head_with_void(
        info_pos_rel,
        tracks_pos_rel,
        cues_pos_rel,
        attachments_pos_rel,
        128,
    );
    w.seek(SeekFrom::Start(seek_head_pos)).map_err(io_err)?;
    w.write_all(&seek_head_buf).map_err(io_err)?;
    w.flush().map_err(io_err)?;
    Ok(())
}

fn compute_max_end_ns(req: &MuxRequest) -> u64 {
    let mut max_ns = 0u64;
    for p in &req.video.packets {
        max_ns = max_ns.max(p.pts_ns.saturating_add(p.duration_ns));
    }
    for a in &req.audio_tracks {
        for p in &a.packets {
            max_ns = max_ns.max(p.pts_ns.saturating_add(p.duration_ns));
        }
    }
    for s in &req.subtitle_tracks {
        for c in &s.cues {
            max_ns = max_ns.max(c.end_ms.saturating_mul(1_000_000));
        }
    }
    max_ns
}

fn deterministic_track_uid(track_number: u64) -> u64 {
    0x5148_5300_0000_0000u64 | track_number
}

fn build_tracks_element(
    video: &MuxVideoTrack,
    audio_tracks: &[MuxAudioTrack],
    subtitle_tracks: &[MuxSubtitleTrack],
) -> Result<Vec<u8>> {
    let mut tracks_inner = Vec::with_capacity(64 * 1024);

    // Track 1: Video (TrackType = 1)
    let mut vid_entry = Vec::with_capacity(256);
    push_uint(&mut vid_entry, ID_TRACK_NUMBER, 1);
    push_uint(&mut vid_entry, ID_TRACK_UID, deterministic_track_uid(1));
    push_uint(&mut vid_entry, ID_TRACK_TYPE, 1);
    push_uint(&mut vid_entry, ID_FLAG_DEFAULT, 1);
    push_uint(&mut vid_entry, ID_FLAG_LACING, 0);
    push_str(&mut vid_entry, ID_CODEC_ID, video.codec.mkv_codec_id());
    if !video.codec_private.is_empty() {
        push_bytes(&mut vid_entry, ID_CODEC_PRIVATE, &video.codec_private);
    }
    let mut v_box = Vec::with_capacity(32);
    push_uint(&mut v_box, ID_PIXEL_WIDTH, u64::from(video.width));
    push_uint(&mut v_box, ID_PIXEL_HEIGHT, u64::from(video.height));
    if video.display_width > 0 && video.display_height > 0 {
        push_uint(&mut v_box, ID_DISPLAY_WIDTH, u64::from(video.display_width));
        push_uint(
            &mut v_box,
            ID_DISPLAY_HEIGHT,
            u64::from(video.display_height),
        );
    }
    push_master(&mut vid_entry, ID_VIDEO, &v_box);
    for (atom_name, atom_data) in &video.hdr_atoms {
        if (atom_name == "dvcC" || atom_name == "dvvC") && !atom_data.is_empty() {
            let mut bam = Vec::with_capacity(32 + atom_data.len());
            push_uint(&mut bam, ID_BLOCK_ADD_ID_VALUE, 1);
            push_str(&mut bam, ID_BLOCK_ADD_ID_NAME, "Dolby Vision RPU/EL");
            // 'dvcC' = 0x64766343, 'dvvC' = 0x64767643
            let mapping_type = if atom_name == "dvvC" {
                0x6476_7643u64
            } else {
                0x6476_6343u64
            };
            push_uint(&mut bam, ID_BLOCK_ADD_ID_TYPE, mapping_type);
            push_bytes(&mut bam, ID_BLOCK_ADD_ID_EXTRA_DATA, atom_data);
            push_master(&mut vid_entry, ID_BLOCK_ADDITION_MAPPING, &bam);
        }
    }
    push_master(&mut tracks_inner, ID_TRACK_ENTRY, &vid_entry);

    // Tracks 2..: Audio (TrackType = 2), enforcing FlagDefault=1 on at most 1 audio track.
    let mut next_track_num = 2u64;
    let mut saw_default_audio = false;
    for a in audio_tracks {
        let mut entry = Vec::with_capacity(256);
        let is_def = if a.is_default && !saw_default_audio {
            saw_default_audio = true;
            1u64
        } else {
            0u64
        };
        push_uint(&mut entry, ID_TRACK_NUMBER, next_track_num);
        push_uint(
            &mut entry,
            ID_TRACK_UID,
            deterministic_track_uid(next_track_num),
        );
        push_uint(&mut entry, ID_TRACK_TYPE, 2);
        push_uint(&mut entry, ID_FLAG_DEFAULT, is_def);
        push_uint(&mut entry, ID_FLAG_LACING, 0);
        push_str(&mut entry, ID_NAME, &a.name);
        push_str(&mut entry, ID_LANGUAGE, &a.language_legacy);
        push_str(&mut entry, ID_LANGUAGE_BCP47, &a.language_bcp47);
        push_str(&mut entry, ID_CODEC_ID, a.codec.mkv_codec_id());
        if a.codec_delay_ns > 0 {
            push_uint(&mut entry, ID_CODEC_DELAY, a.codec_delay_ns);
        }
        if a.seek_pre_roll_ns > 0 {
            push_uint(&mut entry, ID_SEEK_PRE_ROLL, a.seek_pre_roll_ns);
        }
        if !a.codec_private.is_empty() {
            push_bytes(&mut entry, ID_CODEC_PRIVATE, &a.codec_private);
        }
        let mut a_box = Vec::with_capacity(32);
        push_float64(&mut a_box, ID_SAMPLING_FREQUENCY, f64::from(a.sample_rate));
        push_uint(&mut a_box, ID_CHANNELS, u64::from(a.channels));
        push_master(&mut entry, ID_AUDIO, &a_box);
        push_master(&mut tracks_inner, ID_TRACK_ENTRY, &entry);
        next_track_num += 1;
    }

    // Subtitles (TrackType = 17)
    for s in subtitle_tracks {
        let mut entry = Vec::with_capacity(256);
        push_uint(&mut entry, ID_TRACK_NUMBER, next_track_num);
        push_uint(
            &mut entry,
            ID_TRACK_UID,
            deterministic_track_uid(next_track_num),
        );
        push_uint(&mut entry, ID_TRACK_TYPE, 17);
        push_uint(&mut entry, ID_FLAG_DEFAULT, u64::from(s.is_default));
        push_uint(&mut entry, ID_FLAG_LACING, 0);
        push_str(&mut entry, ID_NAME, &s.name);
        push_str(&mut entry, ID_LANGUAGE, &s.language_legacy);
        push_str(&mut entry, ID_LANGUAGE_BCP47, &s.language_bcp47);
        push_str(&mut entry, ID_CODEC_ID, s.codec.mkv_codec_id());
        // Strict CodecPrivate rule: S_TEXT/ASS carries header; S_TEXT/UTF8 MUST omit CodecPrivate.
        if s.codec == SubtitleCodec::Ass {
            if s.codec_private.is_empty() {
                return Err(MuxError::InvalidInput(format!(
                    "ASS subtitle track `{}` requires non-empty CodecPrivate",
                    s.name
                )));
            }
            push_bytes(&mut entry, ID_CODEC_PRIVATE, &s.codec_private);
        }
        push_master(&mut tracks_inner, ID_TRACK_ENTRY, &entry);
        next_track_num += 1;
    }

    let mut out = Vec::with_capacity(tracks_inner.len() + 16);
    push_master(&mut out, ID_TRACKS, &tracks_inner);
    Ok(out)
}

fn collect_interleaved_items<'a>(req: &'a MuxRequest) -> Vec<InterleavedItem<'a>> {
    let mut items = Vec::new();
    let scale = MKV_TIMECODE_SCALE_NS as i64;
    let anchor = req.video.effective_start_ns;

    for p in &req.video.packets {
        let anchored_ns = (p.pts_ns as i64 + anchor).max(0);
        items.push(InterleavedItem {
            track_number: 1,
            pts_ticks: anchored_ns / scale,
            duration_ticks: (p.duration_ns / MKV_TIMECODE_SCALE_NS).max(1),
            is_video_keyframe: p.is_keyframe,
            is_subtitle: false,
            discard_padding_ns: p.discard_padding_ns,
            payload: std::borrow::Cow::Borrowed(&p.data),
        });
    }

    let mut next_track_num = 2u64;
    for a in &req.audio_tracks {
        for p in &a.packets {
            let anchored_ns = (p.pts_ns as i64 + anchor).max(0);
            items.push(InterleavedItem {
                track_number: next_track_num,
                pts_ticks: anchored_ns / scale,
                duration_ticks: (p.duration_ns / MKV_TIMECODE_SCALE_NS).max(1),
                is_video_keyframe: false,
                is_subtitle: false,
                discard_padding_ns: p.discard_padding_ns,
                payload: std::borrow::Cow::Borrowed(&p.data),
            });
        }
        next_track_num += 1;
    }

    for s in &req.subtitle_tracks {
        for (cue_idx, cue) in s.cues.iter().enumerate() {
            let start_ns = (cue.start_ms as i64) * 1_000_000 + anchor;
            let dur_ns = cue.end_ms.saturating_sub(cue.start_ms).max(1) * 1_000_000;
            let payload_str = match s.codec {
                SubtitleCodec::Ass => {
                    // Matroska S_TEXT/ASS Block payload: ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
                    let text = if cue.lines.is_empty() {
                        cue.raw_text.replace('\n', "\\N")
                    } else {
                        cue.lines.join("\\N")
                    };
                    format!("{cue_idx},0,Default,,0,0,0,,{text}")
                }
                SubtitleCodec::SrtUtf8 | SubtitleCodec::Tx3g | SubtitleCodec::Wvtt => {
                    if cue.lines.is_empty() {
                        cue.raw_text.clone()
                    } else {
                        cue.lines.join("\n")
                    }
                }
            };
            items.push(InterleavedItem {
                track_number: next_track_num,
                pts_ticks: start_ns.max(0) / scale,
                duration_ticks: (dur_ns / MKV_TIMECODE_SCALE_NS).max(1),
                is_video_keyframe: false,
                is_subtitle: true,
                discard_padding_ns: 0,
                payload: std::borrow::Cow::Owned(payload_str.into_bytes()),
            });
        }
        next_track_num += 1;
    }

    items
}

fn build_cues_element(cues: &[CueEntry]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(cues.len() * 24);
    for c in cues {
        let mut pos_inner = Vec::with_capacity(24);
        push_uint(&mut pos_inner, ID_CUE_TRACK, c.track_number);
        push_uint(
            &mut pos_inner,
            ID_CUE_CLUSTER_POSITION,
            c.cluster_pos_in_segment,
        );
        push_uint(
            &mut pos_inner,
            ID_CUE_RELATIVE_POSITION,
            c.relative_pos_in_cluster,
        );

        let mut pt_inner = Vec::with_capacity(32);
        push_uint(&mut pt_inner, ID_CUE_TIME, c.time_ticks);
        push_master(&mut pt_inner, ID_CUE_TRACK_POSITIONS, &pos_inner);
        push_master(&mut inner, ID_CUE_POINT, &pt_inner);
    }
    let mut out = Vec::with_capacity(inner.len() + 16);
    push_master(&mut out, ID_CUES, &inner);
    out
}

fn build_attachments_element(attachments: &[MuxAttachment]) -> Vec<u8> {
    let mut inner = Vec::new();
    for (idx, att) in attachments.iter().enumerate() {
        let mut file_inner = Vec::with_capacity(64 + att.data.len());
        push_str(&mut file_inner, ID_FILE_NAME, &att.file_name);
        push_str(&mut file_inner, ID_FILE_MIME_TYPE, &att.mime_type);
        push_bytes(&mut file_inner, ID_FILE_DATA, &att.data);
        push_uint(
            &mut file_inner,
            ID_FILE_UID,
            0x4154_5400_0000_0001u64 + idx as u64,
        );
        push_master(&mut inner, ID_ATTACHED_FILE, &file_inner);
    }
    let mut out = Vec::with_capacity(inner.len() + 16);
    push_master(&mut out, ID_ATTACHMENTS, &inner);
    out
}

fn build_seek_head_with_void(
    info_pos: u64,
    tracks_pos: u64,
    cues_pos: u64,
    attachments_pos: Option<u64>,
    total_reserved: usize,
) -> Vec<u8> {
    let mut sh_inner = Vec::with_capacity(96);
    let mut add_seek = |id: u32, pos: u64| {
        let mut s_inner = Vec::with_capacity(20);
        let mut id_bytes = Vec::with_capacity(4);
        encode_id(id, &mut id_bytes);
        push_bytes(&mut s_inner, ID_SEEK_ID, &id_bytes);
        push_uint(&mut s_inner, ID_SEEK_POSITION, pos);
        push_master(&mut sh_inner, ID_SEEK, &s_inner);
    };
    add_seek(ID_INFO, info_pos);
    add_seek(ID_TRACKS, tracks_pos);
    add_seek(ID_CUES, cues_pos);
    if let Some(att_pos) = attachments_pos {
        add_seek(ID_ATTACHMENTS, att_pos);
    }

    let mut out = Vec::with_capacity(total_reserved);
    push_master(&mut out, ID_SEEK_HEAD, &sh_inner);
    if out.len() + 2 <= total_reserved {
        let void_payload_len = total_reserved - out.len() - 2;
        encode_id(ID_VOID, &mut out);
        encode_ebml_vint(void_payload_len as u64, &mut out);
        out.resize(total_reserved, 0);
    }
    out
}
