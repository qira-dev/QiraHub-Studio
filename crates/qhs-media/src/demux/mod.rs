//! Pure-Rust container demuxers (`Batch 4A`): BMFF/MP4/MOV/fMP4, MKV/WebM,
//! MPEG-TS/M2TS, ASF/WMA/WMV, RIFF/RF64/OpenDML AVI, and Ogg.

pub mod asf;
pub mod bmff;
pub mod mkv_demux;
pub mod mpeg_ts;
pub mod ogg;
pub mod probe;
pub mod riff_avi;

use qhs_core::Error;
use std::path::PathBuf;

/// Maximum container box / EBML master recursion depth (`<= 32`, fail-closed).
pub const MAX_CONTAINER_DEPTH: usize = 32;

/// Maximum video packet scratch buffer size (`64 MiB`).
pub const MAX_VIDEO_PACKET_SCRATCH: usize = 64 * 1024 * 1024;

/// Detected container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemuxContainer {
    /// ISO Base Media File Format (MP4, M4V, M4A, MOV, fMP4).
    Bmff,
    /// Matroska / WebM.
    Matroska,
    /// MPEG Transport Stream (`188`/`192`/`204`-byte packets).
    MpegTs,
    /// Microsoft ASF / WMV / WMA.
    Asf,
    /// RIFF / RF64 / OpenDML AVI / WAV.
    Riff,
    /// Ogg container.
    Ogg,
    /// Raw or elementary audio stream (FLAC, MP3, ADTS, AC-3, DTS, TrueHD).
    Elementary,
}

/// Verbatim HDR / Dolby Vision metadata extracted from container boxes or packets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HdrVideoMeta {
    /// Raw `dvcC` or `dvvC` Dolby Vision configuration box payload.
    pub dolby_vision_config: Option<Vec<u8>>,
    /// Raw `hvcC` / `avcC` / `av1C` / `vpcC` codec configuration payload.
    pub codec_config: Option<Vec<u8>>,
    /// Verbatim HDR atoms (`colr`, `mdcv`, `clli`, `dvcC`, `dvvC`).
    pub hdr_atoms: Vec<([u8; 4], Vec<u8>)>,
    /// True if ITU-T T.35 HDR10+ dynamic metadata SEI was observed.
    pub has_hdr10_plus_t35: bool,
    /// True if HLG (`transfer_characteristics == 18`) was observed.
    pub is_hlg: bool,
}

/// Demuxed elementary packet with rational/nanosecond timing and optional MKV side-data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemuxedPacket {
    /// Container track ID.
    pub track_id: u32,
    /// Presentation timestamp in nanoseconds.
    pub pts_ns: i64,
    /// Decoding timestamp in nanoseconds.
    pub dts_ns: i64,
    /// Duration in nanoseconds.
    pub duration_ns: u64,
    /// Keyframe / sync sample flag.
    pub is_keyframe: bool,
    /// Optional MKV `DiscardPadding` in nanoseconds.
    pub discard_padding_ns: u64,
    /// Optional MKV `BlockAdditions` payloads (e.g. Dolby Vision RPU/EL).
    pub block_additions: Vec<(u64, Vec<u8>)>,
    /// Raw packet payload bytes.
    pub data: Vec<u8>,
}

/// Helper to build a bounded `Error::DecodeFailed`.
pub(crate) fn demux_err(path_label: &str, detail: impl Into<String>) -> Error {
    Error::DecodeFailed {
        path: PathBuf::from(path_label),
        detail: detail.into(),
    }
}
