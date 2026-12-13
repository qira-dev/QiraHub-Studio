//! Pure-Rust Dolby TrueHD (`0xF8726FBA`), MLP (`0xF8726FBB`), and TrueHD Atmos decoder.
//!
//! Enforces explicit VBR TrueHD vs CBR MLP access-unit timing (`p2_220`) and
//! outputs native sample rates (`44.1/48/96/192 kHz`, `p2_338`).

pub mod filter;
pub mod huffman;
pub mod substream;
pub mod sync;

use crate::codecs::{AudioDecoder, AudioFrameBuf, DecodeStatus, DecoderMode};
use filter::{MlpChannelFilter, MlpNoiseGen};
use qhs_asm_kernels::{MsbBitReader, flush_denormals_and_sanitize};
use qhs_core::{
    Result,
    contracts::{AudioCodecProfile, AudioTrackMeta, SpeakerMask},
};
use substream::{TRUEHD_MAX_CHANNELS, decode_substreams_i32};
use sync::{AccessUnitTiming, TrueHdMajorSync, parse_major_sync};

/// Pure-Rust TrueHD / MLP / Atmos decoder.
#[derive(Clone, Debug)]
pub struct TrueHdDecoder {
    mode: DecoderMode,
    meta: AudioTrackMeta,
    last_timing: Option<AccessUnitTiming>,
    filters: Vec<MlpChannelFilter>,
    noise: MlpNoiseGen,
    scratch_i32: Vec<Vec<i32>>,
}

impl TrueHdDecoder {
    /// Creates a new TrueHD / MLP decoder in the requested [`DecoderMode`].
    #[must_use]
    pub fn new(mode: DecoderMode) -> Self {
        Self {
            mode,
            meta: AudioTrackMeta {
                codec: AudioCodecProfile::TrueHd,
                dialnorm_db: None,
                dynrng_db: None,
                speaker_mask: SpeakerMask::SURROUND_5_1,
                sample_rate: 48_000,
                bit_depth: 24,
            },
            last_timing: None,
            filters: vec![MlpChannelFilter::default(); TRUEHD_MAX_CHANNELS],
            noise: MlpNoiseGen::default(),
            scratch_i32: vec![Vec::new(); TRUEHD_MAX_CHANNELS],
        }
    }

    /// Returns the last parsed VBR TrueHD vs CBR MLP timing descriptor (`p2_220`).
    #[must_use]
    pub const fn last_timing(&self) -> Option<AccessUnitTiming> {
        self.last_timing
    }

    /// Decodes a TrueHD/MLP packet directly to bit-exact `i32` planar samples (`0 LSB`).
    pub fn decode_packet_lossless_i32(
        &mut self,
        pkt: &[u8],
    ) -> Result<(TrueHdMajorSync, Vec<Vec<i32>>)> {
        let (hdr, hdr_bytes) = parse_major_sync(pkt)?;
        self.last_timing = Some(hdr.timing);
        let mut r = MsbBitReader::new(&pkt[hdr_bytes.min(pkt.len())..]);
        let (ch_count, _) = decode_substreams_i32(
            &mut r,
            &hdr,
            self.mode,
            &mut self.filters,
            &mut self.noise,
            &mut self.scratch_i32,
        );
        Ok((hdr, self.scratch_i32[..usize::from(ch_count)].to_vec()))
    }
}

impl AudioDecoder for TrueHdDecoder {
    fn decode_packet(&mut self, pkt: &[u8], out: &mut AudioFrameBuf) -> Result<DecodeStatus> {
        let (hdr, hdr_bytes) = parse_major_sync(pkt)?;
        self.last_timing = Some(hdr.timing);

        let mut r = MsbBitReader::new(&pkt[hdr_bytes.min(pkt.len())..]);
        let (active_ch, _oamd) = decode_substreams_i32(
            &mut r,
            &hdr,
            self.mode,
            &mut self.filters,
            &mut self.noise,
            &mut self.scratch_i32,
        );

        let mask = match (self.mode, active_ch) {
            (DecoderMode::CoreBedOnly, ch) if ch >= 8 => SpeakerMask::SURROUND_7_1,
            (DecoderMode::CoreBedOnly, ch) if ch >= 6 => SpeakerMask::SURROUND_5_1,
            (DecoderMode::CoreBedOnly, _) => SpeakerMask::STEREO,
            _ => hdr.speaker_mask,
        };

        out.prepare(active_ch, hdr.block_size, hdr.sample_rate, mask, None);
        let scale = 1.0f32 / ((1u32 << (hdr.bit_depth.saturating_sub(1).min(23))) as f32);
        for (ch, dst) in out
            .planes
            .iter_mut()
            .take(usize::from(active_ch))
            .enumerate()
        {
            for (i, &s) in self.scratch_i32[ch].iter().take(hdr.block_size).enumerate() {
                dst[i] = (s as f32) * scale;
            }
            flush_denormals_and_sanitize(dst);
        }

        self.meta.codec = hdr.codec;
        self.meta.speaker_mask = mask;
        self.meta.sample_rate = hdr.sample_rate;
        self.meta.bit_depth = hdr.bit_depth;

        Ok(DecodeStatus::Decoded {
            frames: hdr.block_size,
        })
    }

    fn flush(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
        self.noise.reset(0x001A_4B0F);
        self.last_timing = None;
    }

    fn track_meta(&self) -> &AudioTrackMeta {
        &self.meta
    }
}
