//! 250-Track Single-Pass Muxer (`oxideav-mkv` + Fast-Start `co64` MP4) & `<= 500 ms`
//! mandatory post-mux self-probe (`qhs probe`) (`plan/08`, §6).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contracts;
pub mod error;
pub mod mkv;
pub mod mp4;
pub mod muxer;
pub mod passthrough;
pub mod probe;

pub use contracts::{
    AudioCodec, ContainerFormat, DolbyVisionMeta, HdrFormat, MAX_MUX_TRACKS, MAX_PROBE_BUDGET_MS,
    MAX_SYNC_DRIFT_MS, MKV_MAX_CLUSTER_DELTA_TICKS, MKV_TIMECODE_SCALE_NS, MuxAttachment,
    MuxAudioTrack, MuxPacket, MuxReport, MuxRequest, MuxSubtitleTrack, MuxVideoTrack, ProbeReport,
    SubtitleCodec, VideoCodec,
};
pub use error::{MuxError, Result};
pub use mkv::{encode_ebml_vint, write_mkv};
pub use mp4::write_mp4;
pub use muxer::{mux_single_pass, resolve_container_policy};
pub use probe::probe_container;
