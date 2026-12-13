//! Pure-Rust WMA decoder (`0x0160` v1, `0x0161` v2, `0x0162` Pro, `0x0163` Lossless).
//!
//! Outputs native sample rates (`44.1/48/96/192 kHz`, `p2_338`).

pub mod lossless;
pub mod lossy;
pub mod tables;

use crate::codecs::{AudioDecoder, AudioFrameBuf, DecodeStatus};
use lossless::{WmaLosslessChannel, decode_wma_lossless_frame};
use lossy::{WmaBitReservoir, WmaLossyChannel, WmaProMclms, decode_wma_lossy_frame};
use qhs_asm_kernels::{LsbBitReader, flush_denormals_and_sanitize};
use qhs_core::{
    Result,
    contracts::{AudioTrackMeta, SpeakerMask},
};
use tables::WmaVersion;

const MAX_WMA_CHANNELS: usize = 8;

/// Pure-Rust WMA v1 / v2 / Pro / Lossless decoder.
#[derive(Clone, Debug)]
pub struct WmaDecoder {
    version: WmaVersion,
    meta: AudioTrackMeta,
    channels: u8,
    block_align: usize,
    reservoir: WmaBitReservoir,
    lossy_ch: Vec<WmaLossyChannel>,
    mclms: WmaProMclms,
    lossless_ch: Vec<WmaLosslessChannel>,
    scratch_i32: Vec<Vec<i32>>,
}

impl WmaDecoder {
    /// Creates a new WMA decoder for `version` at native `sample_rate` and `channels`.
    #[must_use]
    pub fn new(version: WmaVersion, sample_rate: u32, channels: u8, block_align: usize) -> Self {
        let ch_clamped = channels.clamp(1, MAX_WMA_CHANNELS as u8);
        let speaker_mask = match ch_clamped {
            1 => SpeakerMask::MONO,
            2 => SpeakerMask::STEREO,
            6 => SpeakerMask::SURROUND_5_1,
            8 => SpeakerMask::SURROUND_7_1,
            _ => SpeakerMask::STEREO,
        };
        let bit_depth = if version == WmaVersion::Lossless {
            24
        } else {
            32
        };

        Self {
            version,
            meta: AudioTrackMeta {
                codec: version.to_profile(),
                dialnorm_db: None,
                dynrng_db: None,
                speaker_mask,
                sample_rate,
                bit_depth,
            },
            channels: ch_clamped,
            block_align: block_align.max(1),
            reservoir: WmaBitReservoir::new(),
            lossy_ch: vec![WmaLossyChannel::new(); usize::from(ch_clamped)],
            mclms: WmaProMclms::default(),
            lossless_ch: vec![WmaLosslessChannel::default(); usize::from(ch_clamped)],
            scratch_i32: vec![Vec::new(); usize::from(ch_clamped)],
        }
    }

    /// Decodes a WMA Lossless (`0x0163`) packet directly to bit-exact `i32` samples (`0 LSB`).
    pub fn decode_packet_lossless_i32(
        &mut self,
        pkt: &[u8],
        num_samples: usize,
    ) -> Result<Vec<Vec<i32>>> {
        let mut r = LsbBitReader::new(pkt);
        decode_wma_lossless_frame(
            &mut r,
            usize::from(self.channels),
            num_samples,
            &mut self.lossless_ch,
            &mut self.scratch_i32,
        );
        Ok(self.scratch_i32.clone())
    }
}

impl AudioDecoder for WmaDecoder {
    fn decode_packet(&mut self, pkt: &[u8], out: &mut AudioFrameBuf) -> Result<DecodeStatus> {
        if pkt.is_empty() {
            return Ok(DecodeStatus::NeedMoreData);
        }

        if self.version == WmaVersion::Lossless {
            let mut r = LsbBitReader::new(pkt);
            let n_samples = (r.read_bits(12).unwrap_or(256) as usize).clamp(1, 2048);
            decode_wma_lossless_frame(
                &mut r,
                usize::from(self.channels),
                n_samples,
                &mut self.lossless_ch,
                &mut self.scratch_i32,
            );
            out.prepare(
                self.channels,
                n_samples,
                self.meta.sample_rate,
                self.meta.speaker_mask,
                None,
            );
            let scale = 1.0f32 / ((1u32 << 23) as f32);
            for (ch, dst) in out
                .planes
                .iter_mut()
                .take(usize::from(self.channels))
                .enumerate()
            {
                for (i, &s) in self.scratch_i32[ch].iter().take(n_samples).enumerate() {
                    dst[i] = (s as f32) * scale;
                }
                flush_denormals_and_sanitize(dst);
            }
            return Ok(DecodeStatus::Decoded { frames: n_samples });
        }

        // Lossy path (WMA v1 / v2 / Pro) via 64 KiB bit-reservoir ring
        self.reservoir.push_packet(pkt);
        if self.reservoir.as_slice().len() < self.block_align.min(pkt.len()) {
            return Ok(DecodeStatus::NeedMoreData);
        }

        let half_len = 512usize;
        out.prepare(
            self.channels,
            half_len,
            self.meta.sample_rate,
            self.meta.speaker_mask,
            None,
        );
        let mut r = LsbBitReader::new(self.reservoir.as_slice());
        decode_wma_lossy_frame(
            &mut r,
            usize::from(self.channels),
            half_len,
            &mut self.lossy_ch,
            &mut out.planes,
        );
        if self.version == WmaVersion::Pro {
            self.mclms.apply_tile(&mut out.planes, half_len);
        }
        self.reservoir.consume(pkt.len());

        for plane in out.planes.iter_mut().take(usize::from(self.channels)) {
            flush_denormals_and_sanitize(plane);
        }

        Ok(DecodeStatus::Decoded { frames: half_len })
    }

    fn flush(&mut self) {
        self.reservoir.clear();
        for ch in &mut self.lossy_ch {
            ch.reset();
        }
        for ch in &mut self.lossless_ch {
            ch.reset();
        }
    }

    fn track_meta(&self) -> &AudioTrackMeta {
        &self.meta
    }
}
