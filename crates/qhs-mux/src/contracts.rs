//! Data contracts for 250-track single-pass muxing (`oxideav-mkv` + `co64` MP4) and `qhs probe` (`plan/08`, §6).

use std::path::PathBuf;

use qhs_subtitle::SubtitleCue;
use serde::{Deserialize, Serialize};

/// Matroska `TimecodeScale` (`100,000 ns` = `0.1 ms` resolution).
pub const MKV_TIMECODE_SCALE_NS: u64 = 100_000;
/// Maximum Cluster relative-timestamp delta in `0.1 ms` ticks (`30_000` ticks = `3,000 ms`)
/// to prevent signed `i16` (`[-32768, 32767]`) overflow (`plan/08`, §6).
pub const MKV_MAX_CLUSTER_DELTA_TICKS: i64 = 30_000;
/// Maximum supported tracks in a single-pass mux (`1` video + `50` audio + `200` subtitles = `251+`).
pub const MAX_MUX_TRACKS: usize = 256;
/// Maximum allowed post-mux head/tail sync drift in milliseconds (`40.0 ms`).
pub const MAX_SYNC_DRIFT_MS: f64 = 40.0;
/// Maximum allowed post-mux self-probe duration in milliseconds (`500 ms`).
pub const MAX_PROBE_BUDGET_MS: u64 = 500;

/// Target container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContainerFormat {
    /// Matroska (`.mkv`) via `oxideav-mkv`.
    Mkv,
    /// ISO Base Media File Format (`.mp4`) with Fast-Start `moov` and `co64` support.
    Mp4,
}

/// Video codec identifier for read-only passthrough muxing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoCodec {
    /// H.264 / AVC (`V_MPEG4/ISO/AVC`).
    H264,
    /// H.265 / HEVC (`V_MPEGH/ISO/HEVC`).
    Hevc,
    /// AV1 (`V_AV1`).
    Av1,
    /// VP9 (`V_VP9`).
    Vp9,
}

impl VideoCodec {
    /// Matroska `CodecID` string.
    #[must_use]
    pub const fn mkv_codec_id(self) -> &'static str {
        match self {
            Self::H264 => "V_MPEG4/ISO/AVC",
            Self::Hevc => "V_MPEGH/ISO/HEVC",
            Self::Av1 => "V_AV1",
            Self::Vp9 => "V_VP9",
        }
    }
}

/// Audio codec identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioCodec {
    /// Opus (`A_OPUS`).
    Opus,
    /// AAC-LC (`A_AAC`).
    AacLc,
    /// FLAC (`A_FLAC`).
    Flac,
    /// Vorbis (`A_VORBIS`).
    Vorbis,
    /// IEEE Float PCM (`A_PCM/FLOAT/IEEE`).
    Pcm,
}

impl AudioCodec {
    /// Matroska `CodecID` string.
    #[must_use]
    pub const fn mkv_codec_id(self) -> &'static str {
        match self {
            Self::Opus => "A_OPUS",
            Self::AacLc => "A_AAC",
            Self::Flac => "A_FLAC",
            Self::Vorbis => "A_VORBIS",
            Self::Pcm => "A_PCM/FLOAT/IEEE",
        }
    }
}

/// Subtitle codec identifier (`0-FD` RAM tracks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubtitleCodec {
    /// `S_TEXT/UTF8` (SRT — `CodecPrivate` MUST be omitted).
    SrtUtf8,
    /// `S_TEXT/ASS` (ASS — `CodecPrivate` MUST contain `[Script Info]+[V4+ Styles]+[Events]`).
    Ass,
    /// `tx3g` (MP4 timed text).
    Tx3g,
}

impl SubtitleCodec {
    /// Matroska `CodecID` string.
    #[must_use]
    pub const fn mkv_codec_id(self) -> &'static str {
        match self {
            Self::SrtUtf8 => "S_TEXT/UTF8",
            Self::Ass => "S_TEXT/ASS",
            Self::Tx3g => "S_TEXT/UTF8",
        }
    }
}

/// One encoded media packet on the canonical nanosecond timeline (`Track-0` post-`elst` anchored).
#[derive(Debug, Clone)]
pub struct MuxPacket {
    /// Presentation timestamp in nanoseconds (`>= 0` after `Track-0` anchoring).
    pub pts_ns: u64,
    /// Packet duration in nanoseconds.
    pub duration_ns: u64,
    /// True for video keyframes (I / IDR / HEVC CRA/IDR).
    pub is_keyframe: bool,
    /// Optional MKV `DiscardPadding` in nanoseconds (final zero-padded Opus EOS packet).
    pub discard_padding_ns: u64,
    /// Encoded payload bytes.
    pub data: Vec<u8>,
}

/// Video track descriptor (100% read-only passthrough, zero re-encode).
#[derive(Debug, Clone)]
pub struct MuxVideoTrack {
    /// Video codec.
    pub codec: VideoCodec,
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
    /// Display aspect width (0 = `width`).
    pub display_width: u32,
    /// Display aspect height (0 = `height`).
    pub display_height: u32,
    /// `Track-0` effective post-`elst` anchor in nanoseconds.
    pub effective_start_ns: i64,
    /// Mandatory `CodecPrivate` (`avcC`, `hvcC`, `av1C`, etc.).
    pub codec_private: Vec<u8>,
    /// Optional MP4 `tkhd` 3x3 rotation matrix (9x i32 fixed-point) for preservation.
    pub rotation_matrix: Option<[i32; 9]>,
    /// Optional HDR `colr` / `mdcv` / `clli` / `dvcC` raw atom bytes for MP4 preservation.
    pub hdr_atoms: Vec<(String, Vec<u8>)>,
    /// Video packets in chronological order.
    pub packets: Vec<MuxPacket>,
}

/// Audio track descriptor (Original or AI Dubbed).
#[derive(Debug, Clone)]
pub struct MuxAudioTrack {
    /// Track display name (`"English (Original)"`, `"Bengali (AI Dub)"`, etc.).
    pub name: String,
    /// BCP-47 language tag (`"en"`, `"bn"`, `"ar"`, `"zh"`).
    pub language_bcp47: String,
    /// Legacy ISO 639-2/B 3-letter code (`"eng"`, `"ben"`, `"ara"`, `"chi"`).
    pub language_legacy: String,
    /// `FlagDefault` (`1` on at most 1 audio track).
    pub is_default: bool,
    /// Audio codec.
    pub codec: AudioCodec,
    /// Sample rate in Hz (typically `48_000`).
    pub sample_rate: u32,
    /// Channel count (typically `2`).
    pub channels: u16,
    /// `CodecDelay` in nanoseconds (`6_500_000` for Opus).
    pub codec_delay_ns: u64,
    /// `SeekPreRoll` in nanoseconds (`80_000_000` for Opus).
    pub seek_pre_roll_ns: u64,
    /// `elst` priming trim in samples (`1024`/`2112` for AAC-LC).
    pub priming_samples: u32,
    /// Mandatory `CodecPrivate` (`OpusHead`, `AudioSpecificConfig`, etc.).
    pub codec_private: Vec<u8>,
    /// Encoded audio packets.
    pub packets: Vec<MuxPacket>,
}

/// `0-FD` in-memory subtitle track (`Vec<SubtitleCue>` kept in RAM until single-pass mux).
#[derive(Debug, Clone)]
pub struct MuxSubtitleTrack {
    /// Track display name (`"Bengali (Subtitles)"`).
    pub name: String,
    /// BCP-47 language tag.
    pub language_bcp47: String,
    /// Legacy ISO 639-2 3-letter code.
    pub language_legacy: String,
    /// `FlagDefault`.
    pub is_default: bool,
    /// Subtitle codec (`S_TEXT/UTF8`, `S_TEXT/ASS`, or `tx3g`).
    pub codec: SubtitleCodec,
    /// ASS `CodecPrivate` (`[Script Info]+[V4+ Styles]+[Events]`); empty for `S_TEXT/UTF8`!
    pub codec_private: Vec<u8>,
    /// In-memory cues (`0` open file descriptors).
    pub cues: Vec<SubtitleCue>,
}

/// Preserved font attachment (`TTF`/`OTF` for ASS subtitles).
#[derive(Debug, Clone)]
pub struct MuxAttachment {
    /// Filename (e.g., `"NotoSansBengali-Regular.ttf"`).
    pub file_name: String,
    /// MIME type (`"application/x-truetype-font"` or `"font/otf"`).
    pub mime_type: String,
    /// Raw font bytes.
    pub data: Vec<u8>,
}

/// Single-pass mux request.
#[derive(Debug, Clone)]
pub struct MuxRequest {
    /// Source input path (for fail-closed `output != input` check).
    pub input_path: PathBuf,
    /// Requested output path (`.mkv` or `.mp4`).
    pub output_path: PathBuf,
    /// Force `.mp4` even when `.mkv` is recommended (`--out-format mp4`).
    pub force_mp4: bool,
    /// Force MP4 `co64` 64-bit chunk offsets (auto-enabled when size > 4 GiB, or forced for tests).
    pub force_co64: bool,
    /// Video track.
    pub video: MuxVideoTrack,
    /// Up to `50+` audio tracks.
    pub audio_tracks: Vec<MuxAudioTrack>,
    /// Up to `200+` `0-FD` RAM subtitle tracks.
    pub subtitle_tracks: Vec<MuxSubtitleTrack>,
    /// Preserved font attachments (`TTF`/`OTF`).
    pub attachments: Vec<MuxAttachment>,
}

/// Report returned after single-pass muxing + mandatory `qhs probe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuxReport {
    /// Final atomic output path.
    pub output_path: PathBuf,
    /// Container chosen (`Mkv` or `Mp4`).
    pub container: ContainerFormat,
    /// Non-fatal policy warnings (e.g., `.mp4` requested with `Opus`/`VP9`/`ASS` -> defaulted to `.mkv`).
    pub warnings: Vec<String>,
    /// Post-mux self-probe verification report.
    pub probe: ProbeReport,
}

/// Mandatory `qhs probe` verification report (`<= 500 ms` budget).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeReport {
    /// Detected container format.
    pub container: ContainerFormat,
    /// Total `TrackEntry` / `trak` count.
    pub track_count: usize,
    /// True if all `TrackNumber`s and `TrackUID`s are unique & non-zero.
    pub unique_track_ids: bool,
    /// Number of MKV Cluster relative-timestamp `i16` overflows (must be `0`).
    pub cluster_i16_overflows: usize,
    /// True if every track's PTS is monotonically non-decreasing.
    pub monotonic_pts: bool,
    /// Maximum head/tail sync drift in milliseconds (must be `<= 40.0`).
    pub max_sync_drift_ms: f64,
    /// Number of audio tracks with `FlagDefault = 1` (must be `<= 1`).
    pub default_audio_tracks: usize,
    /// True if all tracks carry valid non-empty `LanguageBCP47` tags.
    pub valid_bcp47_tags: bool,
    /// True if `CodecPrivate` presence strictly matches codec rules (`S_TEXT/ASS` non-empty, `S_TEXT/UTF8` empty, etc.).
    pub codec_private_ok: bool,
    /// True if MP4 uses `co64` 64-bit chunk offsets (`> 4 GiB` or forced).
    pub uses_co64: bool,
    /// Total file size in bytes.
    pub file_size_bytes: u64,
    /// Elapsed `qhs probe` wall time in milliseconds (budget `<= 500 ms`).
    pub probe_elapsed_ms: u64,
}
