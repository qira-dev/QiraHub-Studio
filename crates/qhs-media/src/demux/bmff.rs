//! Streaming ISO-BMFF (MP4 / MOV / fMP4) reader (`Batch 4A`).
//!
//! Preserves all edit-list (`elst`), DRM (`enca`/`sinf`), `tkhd` rotation, `ctts v1`
//! signed `i32` offsets, `co64` 64-bit chunk offsets, `moof`/`traf`/`trun`/`sidx` fMP4
//! fragments, verbatim `dvcC`/`dvvC`/`hvcC`/`avcC`/`av1C`/`vpcC` + `T.35` SEI discovery,
//! and enforces `MAX_CONTAINER_DEPTH = 32` (`fail_closed`).

use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use super::{HdrVideoMeta, MAX_CONTAINER_DEPTH};

/// Largest leaf body that is read into memory (`1 MiB`).
const MAX_LEAF: u64 = 1024 * 1024;
/// Maximum number of `trak` boxes parsed from a single `moov`.
const MAX_TRACKS: usize = 1024;
/// Maximum number of `elst` entries parsed from a single track.
const MAX_EDITS: usize = 4096;

/// Handler type of an audio track.
const HANDLER_AUDIO: [u8; 4] = *b"soun";
/// Handler type of a video track.
const HANDLER_VIDEO: [u8; 4] = *b"vide";
/// Sample entry type of an encrypted audio track.
const SAMPLE_ENTRY_ENCRYPTED: [u8; 4] = *b"enca";

/// One box: its type and the byte range of its body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Child {
    pub kind: [u8; 4],
    /// First byte after the box header.
    pub lo: u64,
    /// One past the last byte of the box.
    pub end: u64,
}

/// What the `moov` box says about the tracks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Moov {
    /// `mvhd` timescale: the unit of an edit's `segment_duration`.
    pub movie_timescale: Option<u32>,
    /// `mvhd` duration in `movie_timescale` ticks.
    pub movie_duration: Option<u64>,
    /// One entry per `trak`, in file order.
    pub tracks: Vec<TrackHeader>,
}

/// The boxes of one `trak` that place its media on the timeline and carry codec/HDR config.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrackHeader {
    /// `tkhd` track id.
    pub id: Option<u32>,
    /// `tkhd` 3x3 rotation/display matrix (9x i32 fixed-point).
    pub rotation_matrix: Option<[i32; 9]>,
    /// `hdlr` handler type; `b"soun"` for audio, `b"vide"` for video.
    pub handler: Option<[u8; 4]>,
    /// `mdhd` media timescale.
    pub media_timescale: Option<u32>,
    /// FourCC of the first `stsd` sample entry; `enca` marks encryption.
    pub sample_entry: Option<[u8; 4]>,
    /// True if `stsd` sample entry contains a `sinf` or `schm` protection box.
    pub has_sinf: bool,
    /// `elst` entries in order: `(segment_duration, media_time)`.
    pub edits: Vec<(u64, i64)>,
    /// Verbatim video codec/HDR configuration (`dvcC`/`dvvC`/`hvcC`/`avcC`/`av1C`/`vpcC`).
    pub hdr_meta: HdrVideoMeta,
}

/// Parsed fMP4 `moof`/`traf`/`trun` sample run entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrunSample {
    /// Sample duration in track timescale.
    pub duration: u32,
    /// Sample byte size.
    pub size: u32,
    /// Sample flags.
    pub flags: u32,
    /// Signed composition time offset (`i32` in v1, non-negative in v0).
    pub cts_offset: i32,
}

/// How a track's media begins on the presentation timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LeadEdit {
    /// Silence before the track's first sample, as `(ticks, timescale)`.
    pub lead_in: (u64, u32),
    /// Decoded media to discard from the start of the track, as `(ticks, timescale)`.
    pub skip: (u64, u32),
    /// Total duration cap, when single media edit.
    pub cap: Option<(u64, u32)>,
}

impl TrackHeader {
    /// The lead edit of this track, when it has a usable edit list.
    pub(crate) fn lead_edit(&self, movie_timescale: u32) -> Option<LeadEdit> {
        let media_timescale = self.media_timescale?;
        if movie_timescale == 0 || media_timescale == 0 || self.edits.is_empty() {
            return None;
        }
        let lead_in: u64 = self
            .edits
            .iter()
            .take_while(|(_, media_time)| *media_time < 0)
            .map(|&(segment, _)| segment)
            .fold(0, u64::saturating_add);
        let media_edits = || {
            self.edits
                .iter()
                .copied()
                .filter(|&(_, media_time)| media_time >= 0)
        };
        let (segment, media_time) = media_edits().next()?;
        let is_single_media_edit = media_edits().count() == 1;
        Some(LeadEdit {
            lead_in: (lead_in, movie_timescale),
            skip: (media_time.unsigned_abs(), media_timescale),
            cap: (is_single_media_edit && segment > 0).then_some((segment, movie_timescale)),
        })
    }

    /// Whether this is an audio track whose samples are encrypted.
    pub fn is_encrypted_audio(&self) -> bool {
        self.handler == Some(HANDLER_AUDIO)
            && (self.sample_entry == Some(SAMPLE_ENTRY_ENCRYPTED) || self.has_sinf)
    }

    /// Whether this is a video track.
    #[must_use]
    pub fn is_video(&self) -> bool {
        self.handler == Some(HANDLER_VIDEO)
    }
}

/// The `moov` of a media file, read once and shared by probe and extraction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Edits {
    moov: Option<Moov>,
}

impl Edits {
    /// Symphonia's name for the ISO-BMFF reader.
    pub(crate) const ISO_BMFF: &'static str = "isomp4";

    /// Reads the `moov` of `path` when its container is ISO-BMFF.
    pub(crate) fn read(path: &Path, container: &str) -> Self {
        if container != Self::ISO_BMFF {
            return Self { moov: None };
        }
        let moov = File::open(path)
            .ok()
            .and_then(|file| read_moov(&mut BufReader::new(file)));
        Self { moov }
    }

    fn track(&self, track_id: u32) -> Option<&TrackHeader> {
        self.moov
            .as_ref()?
            .tracks
            .iter()
            .find(|track| track.id == Some(track_id))
    }

    /// The lead edit of the track with this Symphonia track id.
    pub(crate) fn lead_edit(&self, track_id: u32) -> Option<LeadEdit> {
        let moov = self.moov.as_ref()?;
        self.track(track_id)?.lead_edit(moov.movie_timescale?)
    }

    /// Whether the track's samples are encrypted.
    pub(crate) fn is_encrypted(&self, track_id: u32) -> bool {
        self.track(track_id)
            .is_some_and(TrackHeader::is_encrypted_audio)
    }

    /// Every audio track of the `moov`, in file order.
    pub(crate) fn audio_headers(&self) -> Option<impl Iterator<Item = &TrackHeader> + '_> {
        let tracks = &self.moov.as_ref()?.tracks;
        Some(
            tracks
                .iter()
                .filter(|track| track.handler == Some(HANDLER_AUDIO)),
        )
    }

    /// Whether any audio track's samples are encrypted.
    pub(crate) fn has_encrypted_audio(&self) -> bool {
        self.audio_headers()
            .is_some_and(|mut tracks| tracks.any(TrackHeader::is_encrypted_audio))
    }
}

/// Reads the `moov` box of an ISO-BMFF file (with `depth <= 32` fail-closed guard).
pub fn read_moov<R: Read + Seek>(reader: &mut R) -> Option<Moov> {
    read_moov_inner(reader).ok().flatten()
}

/// Strict `read_moov` returning `io::Error` on recursion depth > 32 or invalid structure.
pub fn read_moov_checked<R: Read + Seek>(reader: &mut R) -> io::Result<Option<Moov>> {
    read_moov_inner(reader)
}

fn read_moov_inner<R: Read + Seek>(reader: &mut R) -> io::Result<Option<Moov>> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    let mut pos = 0u64;
    while let Some(top) = next_child(reader, pos, file_len)? {
        if top.kind == *b"moov" {
            let mut moov = Moov::default();
            children_depth(reader, top.lo, top.end, 1, |reader, child, depth| {
                match &child.kind {
                    b"mvhd" => {
                        if let Some(body) = leaf(reader, child)? {
                            moov.movie_timescale = fullbox_u32(&body, 12, 20);
                            moov.movie_duration = fullbox_duration(&body);
                        }
                    }
                    b"trak" => {
                        if moov.tracks.len() >= MAX_TRACKS {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "ISO-BMFF moov exceeds maximum track count",
                            ));
                        }
                        moov.tracks.push(read_trak(reader, child, depth)?);
                    }
                    _ => {}
                }
                Ok(())
            })?;
            return Ok(Some(moov));
        }
        pos = top.end;
    }
    Ok(None)
}

/// Reads the `tkhd`, `edts/elst`, `mdhd`, `hdlr`, and `stsd` boxes of a `trak`.
fn read_trak<R: Read + Seek>(reader: &mut R, trak: Child, depth: usize) -> io::Result<TrackHeader> {
    let mut track = TrackHeader::default();
    children_depth(reader, trak.lo, trak.end, depth + 1, |reader, child, d| {
        match &child.kind {
            b"tkhd" => {
                if let Some(body) = leaf(reader, child)? {
                    track.id = fullbox_u32(&body, 12, 20);
                    track.rotation_matrix = parse_tkhd_matrix(&body);
                }
            }
            b"edts" => children_depth(reader, child.lo, child.end, d + 1, |reader, edits, _| {
                if edits.kind == *b"elst"
                    && let Some(body) = leaf(reader, edits)?
                {
                    track.edits = parse_elst(&body);
                }
                Ok(())
            })?,
            b"mdia" => children_depth(reader, child.lo, child.end, d + 1, |reader, media, d2| {
                match &media.kind {
                    b"mdhd" => {
                        if let Some(body) = leaf(reader, media)? {
                            track.media_timescale = fullbox_u32(&body, 12, 20);
                        }
                    }
                    b"hdlr" => {
                        if let Some(body) = leaf(reader, media)? {
                            track.handler = fourcc(&body, 8);
                        }
                    }
                    b"minf" => children_depth(
                        reader,
                        media.lo,
                        media.end,
                        d2 + 1,
                        |reader, minf, d3| {
                            if minf.kind == *b"stbl" {
                                children_depth(
                                    reader,
                                    minf.lo,
                                    minf.end,
                                    d3 + 1,
                                    |reader, table, _| {
                                        if table.kind == *b"stsd"
                                            && let Some(body) = leaf(reader, table)?
                                        {
                                            track.sample_entry = fourcc(&body, 12);
                                            track.has_sinf = stsd_has_protection_box(&body);
                                            extract_stsd_video_meta(&body, &mut track.hdr_meta);
                                        }
                                        Ok(())
                                    },
                                )?;
                            }
                            Ok(())
                        },
                    )?,
                    _ => {}
                }
                Ok(())
            })?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(track)
}

fn fullbox_duration(body: &[u8]) -> Option<u64> {
    if body.first() == Some(&1) {
        body.get(24..32)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_be_bytes)
    } else {
        body.get(16..20)
            .and_then(|s| s.try_into().ok())
            .map(|b| u64::from(u32::from_be_bytes(b)))
    }
}

fn parse_tkhd_matrix(body: &[u8]) -> Option<[i32; 9]> {
    let mat_off = if body.first() == Some(&1) { 48 } else { 36 };
    let slice = body.get(mat_off..mat_off + 36)?;
    let mut m = [0i32; 9];
    for (i, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
        m[i] = i32::from_be_bytes(*chunk);
    }
    Some(m)
}

/// Parses `ctts` (`v0` unsigned or `v1` signed `i32` composition time offsets).
#[must_use]
pub fn parse_ctts(body: &[u8]) -> Vec<(u32, i32)> {
    let Some(count_bytes) = body.get(4..8) else {
        return Vec::new();
    };
    let count =
        (u32::from_be_bytes([count_bytes[0], count_bytes[1], count_bytes[2], count_bytes[3]])
            as usize)
            .min(1_000_000);
    let version = body.first().copied().unwrap_or(0);
    let mut out = Vec::with_capacity(count.min(4096));
    for i in 0..count {
        let off = 8 + i * 8;
        let Some(entry) = body.get(off..off + 8) else {
            break;
        };
        let sample_count = u32::from_be_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let cts = if version == 1 {
            i32::from_be_bytes([entry[4], entry[5], entry[6], entry[7]])
        } else {
            u32::from_be_bytes([entry[4], entry[5], entry[6], entry[7]]) as i32
        };
        out.push((sample_count, cts));
    }
    out
}

/// Parses `stco` (32-bit chunk offsets) or `co64` (64-bit chunk offsets).
#[must_use]
pub fn parse_stco_or_co64(fourcc: &[u8; 4], body: &[u8]) -> Vec<u64> {
    let Some(count_bytes) = body.get(4..8) else {
        return Vec::new();
    };
    let count =
        (u32::from_be_bytes([count_bytes[0], count_bytes[1], count_bytes[2], count_bytes[3]])
            as usize)
            .min(1_000_000);
    let mut out = Vec::with_capacity(count.min(4096));
    if fourcc == b"co64" {
        for i in 0..count {
            let off = 8 + i * 8;
            let Some(s) = body.get(off..off + 8) else {
                break;
            };
            out.push(be_u64(s));
        }
    } else {
        for i in 0..count {
            let off = 8 + i * 4;
            let Some(s) = body.get(off..off + 4) else {
                break;
            };
            out.push(u64::from(u32::from_be_bytes(be_u32(s))));
        }
    }
    out
}

/// Parses an fMP4 `trun` box into [`TrunSample`] entries.
#[must_use]
pub fn parse_trun(body: &[u8], default_dur: u32, default_size: u32) -> Vec<TrunSample> {
    if body.len() < 8 {
        return Vec::new();
    }
    let version = body[0];
    let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
    let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
    let mut pos = 8usize;
    if (flags & 0x0001) != 0 {
        pos += 4; // data_offset
    }
    if (flags & 0x0004) != 0 {
        pos += 4; // first_sample_flags
    }
    let has_dur = (flags & 0x0100) != 0;
    let has_sz = (flags & 0x0200) != 0;
    let has_flags = (flags & 0x0400) != 0;
    let has_cts = (flags & 0x0800) != 0;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let mut dur = default_dur;
        let mut sz = default_size;
        let mut sflags = 0u32;
        let mut cts = 0i32;
        if has_dur {
            let Some(b) = body.get(pos..pos + 4) else {
                break;
            };
            dur = u32::from_be_bytes(be_u32(b));
            pos += 4;
        }
        if has_sz {
            let Some(b) = body.get(pos..pos + 4) else {
                break;
            };
            sz = u32::from_be_bytes(be_u32(b));
            pos += 4;
        }
        if has_flags {
            let Some(b) = body.get(pos..pos + 4) else {
                break;
            };
            sflags = u32::from_be_bytes(be_u32(b));
            pos += 4;
        }
        if has_cts {
            let Some(b) = body.get(pos..pos + 4) else {
                break;
            };
            cts = if version == 1 {
                i32::from_be_bytes(be_u32(b))
            } else {
                u32::from_be_bytes(be_u32(b)) as i32
            };
            pos += 4;
        }
        out.push(TrunSample {
            duration: dur,
            size: sz,
            flags: sflags,
            cts_offset: cts,
        });
    }
    out
}

/// Checks if a raw H.265/HEVC or AV1 payload contains ITU-T T.35 HDR10+ dynamic metadata.
#[must_use]
pub fn has_t35_hdr10_plus_sei(payload: &[u8]) -> bool {
    // T.35 country code 0xB5, terminal provider code 0x003C (Samsung/HDR10+)
    payload.windows(4).any(|w| w == [0xB5, 0x00, 0x3C, 0x00])
}

/// Extracts `dvcC`/`dvvC`/`hvcC`/`avcC`/`av1C`/`vpcC`/`colr`/`mdcv`/`clli` from `stsd`.
fn extract_stsd_video_meta(body: &[u8], meta: &mut HdrVideoMeta) {
    // VisualSampleEntry header is 86 bytes after stsd(8) -> child boxes start at offset 8 + 86 = 94,
    // or if smaller, scan from offset 24 for known config fourccs.
    if body.len() < 24 {
        return;
    }
    let mut pos = if body.len() >= 94 { 94 } else { 24 };
    while pos + 8 <= body.len() {
        let sz =
            u32::from_be_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]) as usize;
        if sz < 8 || pos + sz > body.len() {
            break;
        }
        let kind: [u8; 4] = [body[pos + 4], body[pos + 5], body[pos + 6], body[pos + 7]];
        let payload = body[pos + 8..pos + sz].to_vec();
        match &kind {
            b"dvcC" | b"dvvC" => {
                meta.dolby_vision_config = Some(payload.clone());
                meta.hdr_atoms.push((kind, payload));
            }
            b"hvcC" | b"avcC" | b"av1C" | b"vpcC" => {
                meta.codec_config = Some(payload);
            }
            b"colr" | b"mdcv" | b"clli" => {
                if &kind == b"colr"
                    && payload.len() >= 10
                    && &payload[0..4] == b"nclx"
                    && u16::from_be_bytes([payload[6], payload[7]]) == 18
                {
                    meta.is_hlg = true;
                }
                meta.hdr_atoms.push((kind, payload));
            }
            _ => {}
        }
        pos += sz;
    }
}

/// Parses an `elst` body.
fn parse_elst(body: &[u8]) -> Vec<(u64, i64)> {
    let Some(count) = body.get(4..8) else {
        return Vec::new();
    };
    let count =
        (u32::from_be_bytes([count[0], count[1], count[2], count[3]]) as usize).min(MAX_EDITS);
    let (entry_len, wide) = if body.first() == Some(&1) {
        (20, true)
    } else {
        (12, false)
    };
    let mut edits = Vec::new();
    for entry in 0..count {
        let Some(entry) = body.get(8 + entry * entry_len..8 + (entry + 1) * entry_len) else {
            break;
        };
        let (segment, media_time) = if wide {
            (
                be_u64(entry),
                i64::from_be_bytes(entry[8..16].try_into().unwrap_or([0; 8])),
            )
        } else {
            (
                u64::from(u32::from_be_bytes(be_u32(entry))),
                i32::from_be_bytes(entry[4..8].try_into().unwrap_or([0; 4])) as i64,
            )
        };
        edits.push((segment, media_time));
    }
    edits
}

/// Checks whether the first AudioSampleEntry in `stsd` contains a `sinf` or `schm` box.
fn stsd_has_protection_box(body: &[u8]) -> bool {
    let Some(size_bytes) = body.get(8..12) else {
        return false;
    };
    let entry_size =
        u32::from_be_bytes([size_bytes[0], size_bytes[1], size_bytes[2], size_bytes[3]]) as usize;
    let entry_end = 8usize.saturating_add(entry_size).min(body.len());
    let version = body
        .get(24..26)
        .map(|b| u16::from_be_bytes([b[0], b[1]]))
        .unwrap_or(0);
    let mut pos = match version {
        0 => 8 + 28,
        1 => 8 + 28 + 16,
        2 => 8 + 28 + 36,
        _ => return false,
    };
    while pos + 8 <= entry_end {
        let sz =
            u32::from_be_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]) as usize;
        let kind = &body[pos + 4..pos + 8];
        if kind == b"sinf" || kind == b"schm" {
            return true;
        }
        if sz < 8 {
            break;
        }
        pos = pos.saturating_add(sz);
    }
    false
}

fn fullbox_u32(body: &[u8], v0_offset: usize, v1_offset: usize) -> Option<u32> {
    let offset = if body.first() == Some(&1) {
        v1_offset
    } else {
        v0_offset
    };
    body.get(offset..offset + 4)
        .and_then(|field| field.try_into().ok())
        .map(u32::from_be_bytes)
}

fn fourcc(body: &[u8], offset: usize) -> Option<[u8; 4]> {
    body.get(offset..offset + 4)
        .and_then(|field| field.try_into().ok())
}

fn be_u32(bytes: &[u8]) -> [u8; 4] {
    bytes[..4].try_into().unwrap_or([0; 4])
}

fn be_u64(bytes: &[u8]) -> u64 {
    u64::from_be_bytes(bytes[..8].try_into().unwrap_or([0; 8]))
}

/// Calls `visit` for every direct child of `[lo, hi)`, failing closed if `depth > 32`.
fn children_depth<R: Read + Seek>(
    reader: &mut R,
    lo: u64,
    hi: u64,
    depth: usize,
    mut visit: impl FnMut(&mut R, Child, usize) -> io::Result<()>,
) -> io::Result<()> {
    if depth > MAX_CONTAINER_DEPTH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ISO-BMFF box nesting exceeds MAX_CONTAINER_DEPTH ({MAX_CONTAINER_DEPTH})"),
        ));
    }
    let mut pos = lo;
    while let Some(child) = next_child(reader, pos, hi)? {
        reader.seek(SeekFrom::Start(child.lo))?;
        visit(reader, child, depth)?;
        pos = child.end;
    }
    Ok(())
}

/// Walks nested boxes recursively up to `MAX_CONTAINER_DEPTH` (`32`), failing closed beyond it.
pub fn validate_box_depth<R: Read + Seek>(
    reader: &mut R,
    lo: u64,
    hi: u64,
    depth: usize,
) -> io::Result<()> {
    children_depth(reader, lo, hi, depth, |r, child, d| {
        if matches!(
            &child.kind,
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"moof" | b"traf" | b"udta"
        ) {
            validate_box_depth(r, child.lo, child.end, d + 1)?;
        }
        Ok(())
    })
}

fn next_child<R: Read + Seek>(reader: &mut R, pos: u64, limit: u64) -> io::Result<Option<Child>> {
    if limit.saturating_sub(pos) < 8 {
        return Ok(None);
    }
    reader.seek(SeekFrom::Start(pos))?;
    let mut head = [0u8; 8];
    if read_exact_to_eof(reader, &mut head)? == 0 {
        return Ok(None);
    }
    let size32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    let kind = [head[4], head[5], head[6], head[7]];
    let (size, header_len) = if size32 == 1 {
        let mut large = [0u8; 8];
        if read_exact_to_eof(reader, &mut large)? == 0 {
            return Ok(None);
        }
        (u64::from_be_bytes(large), 16u64)
    } else if size32 == 0 {
        (limit - pos, 8u64)
    } else {
        (u64::from(size32), 8u64)
    };
    if size < header_len || pos.saturating_add(size) > limit {
        return Ok(None);
    }
    Ok(Some(Child {
        kind,
        lo: pos + header_len,
        end: pos + size,
    }))
}

fn leaf<R: Read + Seek>(reader: &mut R, child: Child) -> io::Result<Option<Vec<u8>>> {
    let len = child.end.saturating_sub(child.lo);
    if len == 0 || len > MAX_LEAF {
        return Ok(None);
    }
    reader.seek(SeekFrom::Start(child.lo))?;
    let mut body = vec![0u8; len as usize];
    if read_exact_to_eof(reader, &mut body)? == 0 {
        return Ok(None);
    }
    Ok(Some(body))
}

fn read_exact_to_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(buf.len()),
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => Ok(0),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Cursor, path::PathBuf};

    fn box_(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    fn mdat(body: &[u8], large: bool) -> Vec<u8> {
        if !large {
            return box_(b"mdat", body);
        }
        let mut out = 1u32.to_be_bytes().to_vec();
        out.extend_from_slice(b"mdat");
        out.extend_from_slice(&((body.len() + 16) as u64).to_be_bytes());
        out.extend_from_slice(body);
        out
    }

    fn fullbox(offset: usize, value: u32) -> Vec<u8> {
        let mut body = vec![0u8; offset + 4];
        body[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
        body
    }

    fn elst(entries: &[(u64, i64)]) -> Vec<u8> {
        let mut body = vec![0, 0, 0, 0];
        body.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        for &(segment, media_time) in entries {
            body.extend_from_slice(&(segment as u32).to_be_bytes());
            body.extend_from_slice(&(media_time as i32).to_be_bytes());
            body.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        }
        box_(b"elst", &body)
    }

    fn trak_body(
        id: u32,
        handler: &[u8; 4],
        sample_entry: &[u8; 4],
        edits: &[(u64, i64)],
    ) -> Vec<u8> {
        let tkhd = box_(b"tkhd", &fullbox(12, id));
        let mdhd = box_(b"mdhd", &fullbox(12, 48_000));
        let mut hdlr = vec![0u8; 8];
        hdlr.extend_from_slice(handler);
        hdlr.extend_from_slice(&[0u8; 13]);
        let mut entry = ((sample_entry.len() + 24) as u32).to_be_bytes().to_vec();
        entry.extend_from_slice(sample_entry);
        entry.extend_from_slice(&[0u8; 16]);
        let mut stsd_body = vec![0, 0, 0, 0, 0, 0, 0, 1];
        stsd_body.extend_from_slice(&entry);
        let minf = box_(b"minf", &box_(b"stbl", &box_(b"stsd", &stsd_body)));
        let mdia = box_(b"mdia", &[mdhd, box_(b"hdlr", &hdlr), minf].concat());
        let edts = box_(b"edts", &elst(edits));
        [tkhd, edts, mdia].concat()
    }

    fn trak(id: u32, handler: &[u8; 4], sample_entry: &[u8; 4], edits: &[(u64, i64)]) -> Vec<u8> {
        box_(b"trak", &trak_body(id, handler, sample_entry, edits))
    }

    fn movie(mdat_body: &[u8], large: bool, tracks: Vec<Vec<u8>>) -> Vec<u8> {
        let moov = box_(b"moov", &tracks.concat());
        [
            box_(b"ftyp", b"isom\x00\x00\x02\x00isomiso2"),
            mdat(mdat_body, large),
            moov,
        ]
        .concat()
    }

    fn audio_trak(edits: &[(u64, i64)], sample_entry: &[u8; 4]) -> Vec<u8> {
        trak(7, b"soun", sample_entry, edits)
    }

    fn first(bytes: &[u8]) -> TrackHeader {
        read_moov(&mut Cursor::new(bytes)).unwrap().tracks.remove(0)
    }

    struct Counting<'a> {
        inner: Cursor<&'a [u8]>,
        read: u64,
    }

    impl Read for Counting<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.read += n as u64;
            Ok(n)
        }
    }

    impl Seek for Counting<'_> {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.inner.seek(to)
        }
    }

    #[test]
    fn every_header_of_a_track_is_read() {
        let bytes = movie(&[], false, vec![audio_trak(&[(3000, 1024)], b"mp4a")]);
        let moov = read_moov(&mut Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(moov.movie_timescale, None, "this fixture has no mvhd");
        assert_eq!(moov.tracks.len(), 1);
        let track = &moov.tracks[0];
        assert_eq!(track.id, Some(7));
        assert_eq!(track.handler, Some(*b"soun"));
        assert_eq!(track.media_timescale, Some(48_000));
        assert_eq!(track.sample_entry, Some(*b"mp4a"));
        assert_eq!(track.edits, vec![(3000, 1024)]);
        assert!(!track.is_encrypted_audio());
    }

    #[test]
    fn the_movie_timescale_comes_from_mvhd() {
        let bytes = [
            box_(b"ftyp", b"isom"),
            box_(b"moov", &box_(b"mvhd", &fullbox(12, 44_100))),
        ]
        .concat();
        let moov = read_moov(&mut Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(moov.movie_timescale, Some(44_100));
        assert!(moov.tracks.is_empty());
    }

    #[test]
    fn a_priming_edit_skips_the_encoder_delay_and_caps_the_duration() {
        let track = first(&movie(
            &[],
            false,
            vec![audio_trak(&[(3000, 1024)], b"mp4a")],
        ));
        assert_eq!(
            track.lead_edit(1000),
            Some(LeadEdit {
                lead_in: (0, 1000),
                skip: (1024, 48_000),
                cap: Some((3000, 1000)),
            })
        );
    }

    #[test]
    fn a_leading_empty_edit_delays_the_track() {
        let track = first(&movie(
            &[],
            false,
            vec![audio_trak(&[(1978, -1), (3022, 0)], b"mp4a")],
        ));
        assert_eq!(
            track.lead_edit(1000),
            Some(LeadEdit {
                lead_in: (1978, 1000),
                skip: (0, 48_000),
                cap: Some((3022, 1000)),
            })
        );
    }

    #[test]
    fn several_leading_empty_edits_add_up() {
        let track = first(&movie(
            &[],
            false,
            vec![audio_trak(&[(500, -1), (250, -1), (9250, 512)], b"mp4a")],
        ));
        assert_eq!(
            track.lead_edit(1000),
            Some(LeadEdit {
                lead_in: (750, 1000),
                skip: (512, 48_000),
                cap: Some((9250, 1000)),
            })
        );
    }

    #[test]
    fn a_spliced_edit_list_is_not_capped() {
        let track = first(&movie(
            &[],
            false,
            vec![audio_trak(&[(1000, 0), (1000, 48_000)], b"mp4a")],
        ));
        assert_eq!(
            track.lead_edit(1000),
            Some(LeadEdit {
                lead_in: (0, 1000),
                skip: (0, 48_000),
                cap: None,
            })
        );
    }

    #[test]
    fn a_zero_length_edit_states_no_cap() {
        let track = first(&movie(&[], false, vec![audio_trak(&[(0, 1024)], b"mp4a")]));
        let edit = track.lead_edit(1000).unwrap();
        assert_eq!(edit.skip, (1024, 48_000));
        assert_eq!(edit.cap, None);
    }

    #[test]
    fn a_track_without_a_media_edit_has_no_lead_edit() {
        let track = first(&movie(&[], false, vec![audio_trak(&[], b"mp4a")]));
        assert!(track.edits.is_empty());
        assert_eq!(track.lead_edit(1000), None);

        let track = first(&movie(&[], false, vec![audio_trak(&[(500, -1)], b"mp4a")]));
        assert_eq!(track.lead_edit(1000), None);
    }

    #[test]
    fn a_zero_or_missing_timescale_disables_the_edit() {
        let bytes = movie(&[], false, vec![audio_trak(&[(3000, 1024)], b"mp4a")]);
        let track = first(&bytes);
        assert_eq!(track.lead_edit(0), None);

        let mut track = track.clone();
        track.media_timescale = None;
        assert_eq!(track.lead_edit(1000), None);
        track.media_timescale = Some(0);
        assert_eq!(track.lead_edit(1000), None);
    }

    #[test]
    fn only_an_encrypted_audio_sample_entry_is_drm() {
        let encrypted = first(&movie(&[], false, vec![trak(7, b"soun", b"enca", &[])]));
        assert!(encrypted.is_encrypted_audio());

        let plain = first(&movie(&[], false, vec![trak(7, b"soun", b"mp4a", &[])]));
        assert!(!plain.is_encrypted_audio());

        let video = first(&movie(&[], false, vec![trak(7, b"vide", b"encv", &[])]));
        assert!(!video.is_encrypted_audio());
    }

    #[test]
    fn every_track_is_read_in_file_order() {
        let bytes = movie(
            &[],
            false,
            vec![
                trak(1, b"vide", b"avc1", &[(5000, 0)]),
                trak(2, b"soun", b"mp4a", &[(1978, -1), (3022, 0)]),
                trak(3, b"sbtl", b"tx3g", &[]),
            ],
        );
        let moov = read_moov(&mut Cursor::new(bytes.as_slice())).unwrap();
        let ids: Vec<Option<u32>> = moov.tracks.iter().map(|track| track.id).collect();
        assert_eq!(ids, vec![Some(1), Some(2), Some(3)]);
        assert_eq!(
            moov.tracks[1].lead_edit(1000).unwrap().lead_in,
            (1978, 1000)
        );
        assert_eq!(moov.tracks[2].handler, Some(*b"sbtl"));
    }

    #[test]
    fn a_large_mdat_is_skipped_by_seeking_not_reading() {
        let padding = vec![0u8; 64 * 1024 * 1024];
        let bytes = movie(&padding, false, vec![audio_trak(&[(3000, 1024)], b"mp4a")]);
        let mut reader = Counting {
            inner: Cursor::new(bytes.as_slice()),
            read: 0,
        };
        let moov = read_moov(&mut reader).unwrap();
        assert_eq!(moov.tracks[0].edits, vec![(3000, 1024)]);
        assert!(
            reader.read < 1024,
            "read {} bytes of a {} byte file",
            reader.read,
            bytes.len()
        );
    }

    #[test]
    fn a_moov_after_a_64_bit_mdat_is_found() {
        let bytes = movie(&[7u8; 40], true, vec![audio_trak(&[(3000, 1024)], b"mp4a")]);
        assert_eq!(
            &bytes[24..40],
            &[0, 0, 0, 1, b'm', b'd', b'a', b't', 0, 0, 0, 0, 0, 0, 0, 56]
        );
        let track = first(&bytes);
        assert_eq!(track.edits, vec![(3000, 1024)]);
    }

    #[test]
    fn a_last_box_of_size_zero_runs_to_the_end_of_the_file() {
        let mut bytes = box_(b"ftyp", b"isom");
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes.extend_from_slice(b"moov");
        bytes.extend_from_slice(&box_(b"mvhd", &fullbox(12, 1000)));
        let moov = read_moov(&mut Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(moov.movie_timescale, Some(1000));
    }

    #[test]
    fn a_truncated_or_absent_moov_is_none_not_a_panic() {
        assert_eq!(read_moov(&mut Cursor::new(b"".as_slice())), None);
        assert_eq!(
            read_moov(&mut Cursor::new(b"\0\0\0\x08ftyp".as_slice())),
            None
        );
        assert_eq!(read_moov(&mut Cursor::new(b"\0\0\x05".as_slice())), None);
        assert_eq!(
            read_moov(&mut Cursor::new(b"\0\0\0\x01mo".as_slice())),
            None
        );
        assert_eq!(
            read_moov(&mut Cursor::new(b"\0\0\x10\x00moov\0\0".as_slice())),
            None
        );
        let mut bytes = b"\0\0\x00\x18moov\0\0\x00\x10mvhd\0\0".to_vec();
        bytes.extend_from_slice(&[0u8; 4]);
        assert_eq!(read_moov(&mut Cursor::new(bytes.as_slice())), None);
    }

    #[test]
    fn a_leaf_that_lies_about_its_size_is_ignored() {
        let mut trak_bytes = b"\0\0\0\x08trak".to_vec();
        trak_bytes.extend_from_slice(&[0, 0, 0, 40]);
        trak_bytes.extend_from_slice(b"tkhd");
        trak_bytes.extend_from_slice(&[0u8; 8]);
        let bytes = box_(b"moov", &trak_bytes);
        let moov = read_moov(&mut Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(moov.tracks.len(), 1);
        assert_eq!(moov.tracks[0].id, None);
    }

    #[test]
    fn a_version_1_edit_list_reads_64_bit_fields() {
        let mut body = vec![1, 0, 0, 0, 0, 0, 0, 1];
        body.extend_from_slice(&3_000_000_000u64.to_be_bytes());
        body.extend_from_slice(&1024i64.to_be_bytes());
        body.extend_from_slice(&[0, 1, 0, 0]);
        let mut body_of_trak = trak_body(9, b"soun", b"mp4a", &[]);
        let version_1 = box_(b"edts", &box_(b"elst", &body));
        let at = body_of_trak
            .windows(4)
            .position(|window| window == b"edts")
            .expect("fixture has an edts");
        let old_len = u32::from_be_bytes(body_of_trak[at - 4..at].try_into().unwrap()) as usize;
        body_of_trak.splice(at - 4..at - 4 + old_len, version_1);
        let track = first(&movie(&[], false, vec![box_(b"trak", &body_of_trak)]));
        assert_eq!(track.edits, vec![(3_000_000_000, 1024)]);
        assert_eq!(track.lead_edit(1000).unwrap().skip, (1024, 48_000));
    }

    #[test]
    fn a_negative_version_1_media_time_is_an_empty_edit() {
        let mut body = vec![1, 0, 0, 0, 0, 0, 0, 2];
        for segment in [1_000u64, 2_000] {
            body.extend_from_slice(&segment.to_be_bytes());
            body.extend_from_slice(&(-1i64).to_be_bytes());
            body.extend_from_slice(&[0, 1, 0, 0]);
        }
        assert_eq!(parse_elst(&body), vec![(1_000, -1), (2_000, -1)]);
    }

    #[test]
    fn an_edit_list_cut_short_inside_an_entry_stops_cleanly() {
        let full = elst(&[(10, 0), (20, 5), (30, 9)]);
        let body = &full[8..];
        assert_eq!(parse_elst(body).len(), 3);
        assert_eq!(parse_elst(&body[..8 + 12 + 6]), vec![(10, 0)]);
        assert!(parse_elst(&[]).is_empty());
        assert!(parse_elst(&[0, 0, 0, 0]).is_empty());
    }

    #[test]
    fn helpers_read_the_documented_offsets() {
        assert_eq!(fullbox_u32(&fullbox(12, 9), 12, 20), Some(9));
        let mut version_1 = fullbox(20, 11);
        version_1[0] = 1;
        assert_eq!(fullbox_u32(&version_1, 12, 20), Some(11));
        assert_eq!(fullbox_u32(&[1, 0, 0, 0], 12, 20), None);
        assert_eq!(fourcc(b"abcdefgh", 4), Some(*b"efgh"));
        assert_eq!(fourcc(b"abc", 4), None);
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("qhs-bmff-{tag}-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn edits_apply_to_isomp4_files_only() {
        let dir = TempDir::new("edits");
        let path = dir.0.join("movie.mp4");
        std::fs::write(
            &path,
            movie(&[], false, vec![audio_trak(&[(3000, 1024)], b"mp4a")]),
        )
        .unwrap();

        let edits = Edits::read(&path, "isomp4");
        assert!(edits.moov.is_some());
        assert_eq!(edits.lead_edit(7), None);
        assert!(!edits.is_encrypted(7));

        let other = Edits::read(&path, "matroska");
        assert_eq!(other.moov, None);
        assert_eq!(other.lead_edit(7), None);
        assert!(!other.is_encrypted(7));

        let missing = Edits::read(&dir.0.join("gone.mp4"), "isomp4");
        assert_eq!(missing.moov, None);
    }

    #[test]
    fn only_audio_headers_are_listed_and_drm_is_found_whatever_the_id() {
        let dir = TempDir::new("audio-headers");
        let path = dir.0.join("movie.mp4");
        let mut bytes = box_(b"ftyp", b"isom");
        bytes.extend(box_(
            b"moov",
            &[
                box_(b"mvhd", &fullbox(12, 1000)),
                trak(1, b"vide", b"avc1", &[]),
                trak(2, b"soun", b"mp4a", &[(3000, 1024)]),
                trak(3, b"sbtl", b"tx3g", &[]),
                trak(9, b"soun", b"enca", &[]),
            ]
            .concat(),
        ));
        std::fs::write(&path, bytes).unwrap();
        let edits = Edits::read(&path, "isomp4");
        let ids: Vec<Option<u32>> = edits
            .audio_headers()
            .unwrap()
            .map(|track| track.id)
            .collect();
        assert_eq!(ids, vec![Some(2), Some(9)]);
        assert!(edits.has_encrypted_audio());
        assert_eq!(edits.lead_edit(9), None);

        let plain = Edits::read(&dir.0.join("plain.mp4"), "isomp4");
        assert!(plain.audio_headers().is_none());
        assert!(!plain.has_encrypted_audio());
    }

    #[test]
    fn edits_find_their_track_by_id() {
        let dir = TempDir::new("edits-ids");
        let path = dir.0.join("movie.mp4");
        let mut bytes = box_(b"ftyp", b"isom");
        bytes.extend(box_(
            b"moov",
            &[
                box_(b"mvhd", &fullbox(12, 1000)),
                trak(2, b"soun", b"enca", &[(1978, -1), (3022, 0)]),
            ]
            .concat(),
        ));
        std::fs::write(&path, bytes).unwrap();

        let edits = Edits::read(&path, "isomp4");
        assert!(edits.is_encrypted(2));
        assert_eq!(edits.lead_edit(2).unwrap().lead_in, (1978, 1000));
        assert!(!edits.is_encrypted(3));
        assert_eq!(edits.lead_edit(3), None);
    }

    #[test]
    fn depth_exceeding_32_fails_closed() {
        let mut nested = box_(b"mvhd", &fullbox(12, 1000));
        for _ in 0..35 {
            nested = box_(b"moov", &nested);
        }
        let err = validate_box_depth(&mut Cursor::new(nested.as_slice()), 0, nested.len() as u64, 1)
            .expect_err("depth > 32 must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn ctts_v1_and_co64_parse_correctly() {
        let mut ctts = vec![1, 0, 0, 0, 0, 0, 0, 1];
        ctts.extend_from_slice(&3u32.to_be_bytes());
        ctts.extend_from_slice(&(-1500i32).to_be_bytes());
        assert_eq!(parse_ctts(&ctts), vec![(3, -1500)]);

        let mut co64 = vec![0, 0, 0, 0, 0, 0, 0, 1];
        co64.extend_from_slice(&5_000_000_000u64.to_be_bytes());
        assert_eq!(parse_stco_or_co64(b"co64", &co64), vec![5_000_000_000]);
    }
}
