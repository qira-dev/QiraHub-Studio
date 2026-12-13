//! A streaming reader for the few ISO-BMFF boxes the engine needs that the
//! Symphonia demuxer does not apply: the movie and track headers, the audio
//! sample entry, and each track's edit list (`plan/03`, section 1).
//!
//! Symphonia's `isomp4` reader parses edit lists but never applies them. An
//! edit list is where an MP4 or MOV says that a track starts late (a leading
//! *empty* edit) or that its first samples are encoder priming
//! (`media_time > 0`). Ignoring it shifts every subtitle by that amount: by
//! about 21 ms on an ordinary AAC track, and by whole seconds on a file whose
//! audio starts after its video.
//!
//! The reader walks box headers and seeks past everything it does not need,
//! so a multi-gigabyte movie costs a few dozen small reads and no memory. It
//! is a best-effort supplement to the demuxer: anything it cannot make sense
//! of yields `None`, which leaves the decoded stream exactly as Symphonia
//! produced it.

use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

/// Largest leaf body that is read into memory. An edit list only needs
/// 12–20 bytes per entry; anything bigger than this is not trusted.
const MAX_LEAF: u64 = 1024 * 1024;
/// Maximum number of `trak` boxes parsed from a single `moov`.
const MAX_TRACKS: usize = 1024;
/// Maximum number of `elst` entries parsed from a single track.
const MAX_EDITS: usize = 4096;

/// Handler type of an audio track.
const HANDLER_AUDIO: [u8; 4] = *b"soun";
/// Sample entry type of an encrypted audio track.
const SAMPLE_ENTRY_ENCRYPTED: [u8; 4] = *b"enca";

/// One box: its type and the byte range of its body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Child {
    kind: [u8; 4],
    /// First byte after the box header.
    lo: u64,
    /// One past the last byte of the box.
    end: u64,
}

/// What the `moov` box says about the tracks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Moov {
    /// `mvhd` timescale: the unit of an edit's `segment_duration`.
    pub movie_timescale: Option<u32>,
    /// One entry per `trak`, in file order.
    pub tracks: Vec<TrackHeader>,
}

/// The boxes of one `trak` that place its media on the timeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TrackHeader {
    /// `tkhd` track id. Symphonia reports the same number as the track's id.
    pub id: Option<u32>,
    /// `hdlr` handler type; `b"soun"` for audio.
    pub handler: Option<[u8; 4]>,
    /// `mdhd` media timescale: the unit of an edit's `media_time`.
    pub media_timescale: Option<u32>,
    /// FourCC of the first `stsd` sample entry; `enca` marks encryption.
    pub sample_entry: Option<[u8; 4]>,
    /// True if `stsd` sample entry contains a `sinf` or `schm` protection box.
    pub has_sinf: bool,
    /// `elst` entries in order: `(segment_duration, media_time)`. An *empty*
    /// edit, which presents silence, has `media_time == -1`.
    pub edits: Vec<(u64, i64)>,
}

/// How a track's media begins on the presentation timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LeadEdit {
    /// Silence before the track's first sample, as `(ticks, timescale)`.
    pub lead_in: (u64, u32),
    /// Decoded media to discard from the start of the track, as
    /// `(ticks, timescale)`.
    pub skip: (u64, u32),
    /// How much media is presented after that, as `(ticks, timescale)`, when
    /// the edit list is a single media edit and therefore covers the whole
    /// track. `None` when later edits follow, or the length is not stated.
    pub cap: Option<(u64, u32)>,
}

impl TrackHeader {
    /// The lead edit of this track, when it has a usable edit list.
    pub(crate) fn lead_edit(&self, movie_timescale: u32) -> Option<LeadEdit> {
        let media_timescale = self.media_timescale?;
        if movie_timescale == 0 || media_timescale == 0 || self.edits.is_empty() {
            return None;
        }
        // Empty edits at the head of the list delay the track.
        let lead_in: u64 = self
            .edits
            .iter()
            .take_while(|(_, media_time)| *media_time < 0)
            .map(|&(segment, _)| segment)
            .fold(0, u64::saturating_add);
        // The first media edit says where in the media presentation begins.
        let media_edits = || {
            self.edits
                .iter()
                .copied()
                .filter(|&(_, media_time)| media_time >= 0)
        };
        let (segment, media_time) = media_edits().next()?;
        // Only a lone media edit describes the whole track. A list with
        // several media edits splices the media, which this reader does not
        // follow beyond its first edit.
        let is_single_media_edit = media_edits().count() == 1;
        Some(LeadEdit {
            lead_in: (lead_in, movie_timescale),
            skip: (media_time.unsigned_abs(), media_timescale),
            cap: (is_single_media_edit && segment > 0).then_some((segment, movie_timescale)),
        })
    }

    /// Whether this is an audio track whose samples are encrypted.
    pub(crate) fn is_encrypted_audio(&self) -> bool {
        self.handler == Some(HANDLER_AUDIO)
            && (self.sample_entry == Some(SAMPLE_ENTRY_ENCRYPTED) || self.has_sinf)
    }
}

/// The `moov` of a media file, read once and shared by probe and extraction.
///
/// Only ISO-BMFF files (MP4, M4V, MOV, M4A) have one. For every other
/// container this is empty and answers "nothing to apply".
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Edits {
    moov: Option<Moov>,
}

impl Edits {
    /// Symphonia's name for the ISO-BMFF reader.
    pub(crate) const ISO_BMFF: &'static str = "isomp4";

    /// Reads the `moov` of `path` when its container is ISO-BMFF.
    ///
    /// A file whose boxes cannot be read is treated as having no edit list
    /// and no DRM flag: the demuxer has already accepted it, and the stream
    /// is then decoded exactly as Symphonia produces it.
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

/// Reads the `moov` box of an ISO-BMFF file.
///
/// `None` when the file has no readable `moov`, or when its boxes make no
/// sense. The reader's position is left wherever the walk stopped.
pub(crate) fn read_moov<R: Read + Seek>(reader: &mut R) -> Option<Moov> {
    read_moov_inner(reader).ok().flatten()
}

fn read_moov_inner<R: Read + Seek>(reader: &mut R) -> io::Result<Option<Moov>> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    let mut pos = 0u64;
    // `moov` may sit before or after `mdat`; everything else is skipped by
    // seeking, never read.
    while let Some(top) = next_child(reader, pos, file_len)? {
        if top.kind == *b"moov" {
            let mut moov = Moov::default();
            children(reader, top.lo, top.end, |reader, child| {
                match &child.kind {
                    b"mvhd" => {
                        if let Some(body) = leaf(reader, child)? {
                            moov.movie_timescale = fullbox_u32(&body, 12, 20);
                        }
                    }
                    b"trak" => {
                        if moov.tracks.len() >= MAX_TRACKS {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "ISO-BMFF moov exceeds maximum track count",
                            ));
                        }
                        moov.tracks.push(read_trak(reader, child)?);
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

/// Reads the `tkhd`, `edts/elst`, `mdhd`, `hdlr` and `stsd` boxes of a `trak`.
fn read_trak<R: Read + Seek>(reader: &mut R, trak: Child) -> io::Result<TrackHeader> {
    let mut track = TrackHeader::default();
    children(reader, trak.lo, trak.end, |reader, child| {
        match &child.kind {
            b"tkhd" => {
                if let Some(body) = leaf(reader, child)? {
                    track.id = fullbox_u32(&body, 12, 20);
                }
            }
            b"edts" => children(reader, child.lo, child.end, |reader, edits| {
                if edits.kind == *b"elst"
                    && let Some(body) = leaf(reader, edits)?
                {
                    track.edits = parse_elst(&body);
                }
                Ok(())
            })?,
            b"mdia" => children(reader, child.lo, child.end, |reader, media| {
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
                    b"minf" => children(reader, media.lo, media.end, |reader, minf| {
                        if minf.kind == *b"stbl" {
                            children(reader, minf.lo, minf.end, |reader, table| {
                                if table.kind == *b"stsd"
                                    && let Some(body) = leaf(reader, table)?
                                {
                                    // stsd: version/flags, entry_count, then
                                    // the first sample entry's size and type.
                                    track.sample_entry = fourcc(&body, 12);
                                    track.has_sinf = stsd_has_protection_box(&body);
                                }
                                Ok(())
                            })?;
                        }
                        Ok(())
                    })?,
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

/// Parses an `elst` body: version/flags, `entry_count`, then entries of
/// `(segment_duration, media_time, media_rate)`.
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
    // AudioSampleEntry version is at offset 16 inside the sample entry (8 + 16 = 24).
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

/// A version 0 / version 1 full box keeps the same 32-bit field at two
/// different offsets, because the version 1 box has 64-bit timestamps.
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

/// The four bytes at `offset` of a body, when they exist.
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

/// Calls `visit` for every direct child of the box body `[lo, hi)`.
///
/// Each child starts with the reader positioned at its body. A visitor may
/// read or seek freely; the walk then moves on to the next child.
fn children<R: Read + Seek>(
    reader: &mut R,
    lo: u64,
    hi: u64,
    mut visit: impl FnMut(&mut R, Child) -> io::Result<()>,
) -> io::Result<()> {
    let mut pos = lo;
    while let Some(child) = next_child(reader, pos, hi)? {
        reader.seek(SeekFrom::Start(child.lo))?;
        visit(reader, child)?;
        pos = child.end;
    }
    Ok(())
}

/// Reads the box header at `pos`. `limit` is where the enclosing box (or the
/// file) ends; a box of size 0 extends to there.
///
/// `None` at the end of the range, and for a header that is truncated or
/// describes a box reaching past `limit`.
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
        // 64-bit size follows the type.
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

/// Reads a whole leaf body. `None` when it is empty, too large to trust, or
/// shorter than its box claims.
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

/// `read_exact` that treats an end-of-file as a short read instead of an error.
/// Returns how many bytes were read.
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

    /// A box with a 32-bit size.
    fn box_(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    /// An `mdat` of `body` bytes, with a 64-bit size when `large` is set.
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

    /// A version 0 full box whose field of interest sits at `offset`.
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
            body.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]); // media rate 1.0
        }
        box_(b"elst", &body)
    }

    /// The body of a `trak`: `tkhd`, `edts`, `mdia`.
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

    /// A file: `ftyp`, an `mdat`, then a `moov` holding the tracks.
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

    /// Counts how many bytes a reader actually reads.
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
        // The priming edit list ffmpeg writes for every AAC track it muxes:
        // one edit whose media_time is the encoder delay.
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
        // Two media edits splice the media; only the first skip is applied,
        // and nothing may be cut off the end.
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
        assert_eq!(track.lead_edit(1000), None, "silence alone is not a track");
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

        // An encrypted *video* track says nothing about the audio.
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
        // After the 24-byte `ftyp` comes an `mdat` with a 64-bit size.
        assert_eq!(
            &bytes[24..40],
            &[0, 0, 0, 1, b'm', b'd', b'a', b't', 0, 0, 0, 0, 0, 0, 0, 56]
        );
        let track = first(&bytes);
        assert_eq!(track.edits, vec![(3000, 1024)]);
    }

    #[test]
    fn a_last_box_of_size_zero_runs_to_the_end_of_the_file() {
        // size 0 in a top-level box means "to the end".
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
            None,
            "cut inside a 64-bit header"
        );
        // A moov whose size runs past the end of the file.
        assert_eq!(
            read_moov(&mut Cursor::new(b"\0\0\x10\x00moov\0\0".as_slice())),
            None
        );
        // A moov cut short inside its first child.
        let mut bytes = b"\0\0\x00\x18moov\0\0\x00\x10mvhd\0\0".to_vec();
        bytes.extend_from_slice(&[0u8; 4]);
        assert_eq!(read_moov(&mut Cursor::new(bytes.as_slice())), None);
    }

    #[test]
    fn a_leaf_that_lies_about_its_size_is_ignored() {
        // tkhd claims 40 bytes of body but the trak ends early.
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

    /// A uniquely named directory that is removed when dropped.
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
        assert!(edits.moov.is_some(), "the file is ISO-BMFF");
        // Without an mvhd there is no timescale to interpret the edit with.
        assert_eq!(edits.lead_edit(7), None);
        assert!(!edits.is_encrypted(7));

        // The same bytes behind another container name are not touched.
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
        assert_eq!(
            edits.lead_edit(9),
            None,
            "nothing is applied to a DRM track"
        );

        let plain = Edits::read(&dir.0.join("plain.mp4"), "isomp4");
        assert!(plain.audio_headers().is_none(), "not an ISO-BMFF file");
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
        assert!(!edits.is_encrypted(3), "a track the file does not have");
        assert_eq!(edits.lead_edit(3), None);
    }
}
