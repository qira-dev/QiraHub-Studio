//! Pure-Rust audio codec decoders outputting native sample rates (`44.1/48/96/192 kHz`).
//!
//! Resampling is strictly downstream (`qhs-asm-kernels::resample`); decoders never
//! resample internally (`p2_338`).

pub mod ac3;
pub mod dts;
pub mod truehd;
pub mod wma;

use qhs_core::{
    Result,
    contracts::{AudioTrackMeta, SpeakerMask},
    time::RationalTime,
};

/// Spatial / bed decoding mode for object-capable codecs (E-AC-3 JOC, TrueHD Atmos).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecoderMode {
    /// Decode only the 5.1/7.1 core bed (fast ASR path).
    CoreBedOnly,
    /// Full spatial object reconstruction (64-band QMF + JOC matrix + OAMD).
    #[default]
    FullAtmosJoc,
}

/// Reusable pre-allocated planar `f32` frame buffer (zero per-packet heap alloc).
#[derive(Clone, Debug, Default)]
pub struct AudioFrameBuf {
    /// Planar channel buffers (`planes[ch][frame]`).
    pub planes: Vec<Vec<f32>>,
    /// Native sample rate in Hz.
    pub sample_rate: u32,
    /// Number of active channels.
    pub channels: u8,
    /// Number of valid frames per channel in `planes`.
    pub frames: usize,
    /// Discrete speaker layout mask.
    pub speaker_mask: SpeakerMask,
    /// Optional presentation timestamp of the first sample in this frame.
    pub pts: Option<RationalTime>,
}

impl AudioFrameBuf {
    /// Creates an empty reusable frame buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resizes `planes` to `channels x frames` reusing existing heap allocations.
    pub fn prepare(
        &mut self,
        channels: u8,
        frames: usize,
        sample_rate: u32,
        speaker_mask: SpeakerMask,
        pts: Option<RationalTime>,
    ) {
        let ch_usize = usize::from(channels);
        if self.planes.len() < ch_usize {
            self.planes.resize_with(ch_usize, Vec::new);
        }
        for plane in self.planes.iter_mut().take(ch_usize) {
            plane.resize(frames, 0.0);
        }
        self.channels = channels;
        self.frames = frames;
        self.sample_rate = sample_rate;
        self.speaker_mask = speaker_mask;
        self.pts = pts;
    }
}

/// Result of decoding one packet/frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeStatus {
    /// Decoded `frames` samples per channel into [`AudioFrameBuf`].
    Decoded {
        /// Number of output frames per channel.
        frames: usize,
    },
    /// More packet bytes are required before an access unit can be emitted.
    NeedMoreData,
    /// Spatial/extension layer failed CRC; fell back cleanly to Core Bed output.
    FallbackToCoreBed,
}

/// Unified pure-Rust audio decoder interface.
pub trait AudioDecoder {
    /// Decodes a single container packet/frame into `out` at native sample rate.
    fn decode_packet(&mut self, pkt: &[u8], out: &mut AudioFrameBuf) -> Result<DecodeStatus>;

    /// Resets internal overlap-add, QMF, and bit-reservoir state on seek/flush.
    fn flush(&mut self);

    /// Returns static/dynamic track metadata (including `dialnorm`/`dynrng`).
    fn track_meta(&self) -> &AudioTrackMeta;
}
