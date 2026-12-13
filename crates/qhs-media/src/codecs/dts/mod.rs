//! Pure-Rust DTS Coherent Acoustics decoder (Core, ES, 96/24, HD-HR, HD-MA XLL).
//!
//! Strictly normalizes 14-bit/16-bit LE/BE input into a reusable scratch buffer (`p2_094`),
//! separates Band 0 (48 kHz) and Band 1 (96 kHz) XLL channel sets (`p2_105`), and outputs
//! native sample rates (`p2_338`).

pub mod core;
pub mod extensions;
pub mod sync;
pub mod xll;

use crate::codecs::{AudioDecoder, AudioFrameBuf, DecodeStatus, DecoderMode};
use core::{DTS_BLOCK_SAMPLES, DtsCoreChannelState, decode_dts_core_blocks};
use extensions::{DtsX96State, parse_exss_header, xxch_speaker_mask};
use qhs_asm_kernels::{MsbBitReader, flush_denormals_and_sanitize};
use qhs_core::{
    Result,
    contracts::{AudioCodecProfile, AudioTrackMeta, SpeakerMask},
};
use sync::{
    DTS_SYNC_EXSS, DTS_SYNC_XLL, classify_dts_profile, find_extension_sync,
    normalize_dts_bitstream, parse_dts_core_header,
};
use xll::{XllFrame, decode_xll_frame};

const MAX_DTS_CHANNELS: usize = 8;

/// Pure-Rust DTS Core / DTS-HD / XLL decoder.
#[derive(Clone, Debug)]
pub struct DtsDecoder {
    mode: DecoderMode,
    meta: AudioTrackMeta,
    norm_scratch: Vec<u8>,
    core_states: Vec<DtsCoreChannelState>,
    x96_state: DtsX96State,
}

impl DtsDecoder {
    /// Creates a new DTS decoder in the requested [`DecoderMode`].
    #[must_use]
    pub fn new(mode: DecoderMode) -> Self {
        Self {
            mode,
            meta: AudioTrackMeta {
                codec: AudioCodecProfile::DtsCore,
                dialnorm_db: None,
                dynrng_db: None,
                speaker_mask: SpeakerMask::SURROUND_5_1,
                sample_rate: 48_000,
                bit_depth: 24,
            },
            norm_scratch: Vec::new(),
            core_states: vec![DtsCoreChannelState::default(); MAX_DTS_CHANNELS],
            x96_state: DtsX96State::new(MAX_DTS_CHANNELS),
        }
    }

    /// Decodes an XLL (`0x41A29547`) payload directly to bit-exact `i32` samples (`0 LSB`).
    pub fn decode_xll_lossless_i32(&self, xll_bytes: &[u8]) -> Result<XllFrame> {
        decode_xll_frame(xll_bytes).map_err(|_| qhs_core::Error::DecodeFailed {
            path: std::path::PathBuf::from("<dts-xll>"),
            detail: "XLL CRC or structure check failed".to_owned(),
        })
    }
}

impl AudioDecoder for DtsDecoder {
    fn decode_packet(&mut self, pkt: &[u8], out: &mut AudioFrameBuf) -> Result<DecodeStatus> {
        let mut scratch = ::core::mem::take(&mut self.norm_scratch);
        let res = self.decode_inner(pkt, out, &mut scratch);
        self.norm_scratch = scratch;
        res
    }

    fn flush(&mut self) {
        for st in &mut self.core_states {
            st.reset();
        }
        self.x96_state.reset();
    }

    fn track_meta(&self) -> &AudioTrackMeta {
        &self.meta
    }
}

impl DtsDecoder {
    fn decode_inner(
        &mut self,
        pkt: &[u8],
        out: &mut AudioFrameBuf,
        scratch: &mut Vec<u8>,
    ) -> Result<DecodeStatus> {
        let (norm, _packing) = normalize_dts_bitstream(pkt, scratch)?;
        let hdr = parse_dts_core_header(norm)?;

        let core_frames = hdr.num_blocks * DTS_BLOCK_SAMPLES;
        out.prepare(
            hdr.channels,
            core_frames,
            hdr.sample_rate,
            hdr.speaker_mask,
            None,
        );

        let mut r = MsbBitReader::new(&norm[..hdr.frame_bytes]);
        let _ = r.skip_bits(hdr.audio_bit_offset);
        decode_dts_core_blocks(
            &mut r,
            usize::from(hdr.channels),
            hdr.num_blocks,
            &mut self.core_states,
            &mut out.planes,
        );

        let mut status = DecodeStatus::Decoded {
            frames: core_frames,
        };
        let tail = &norm[hdr.frame_bytes..];
        let exss = find_extension_sync(tail, DTS_SYNC_EXSS)
            .and_then(|pos| parse_exss_header(&tail[pos..]));
        let xll_pos = find_extension_sync(tail, DTS_SYNC_XLL);

        let mut has_xll = false;
        let has_x96 = exss.as_ref().is_some_and(|e| e.has_x96);
        let has_xxch = exss.as_ref().is_some_and(|e| e.has_xxch);
        let has_xbr = exss.as_ref().is_some_and(|e| e.has_xbr);

        if has_xxch {
            let ext_mask = xxch_speaker_mask(hdr.speaker_mask);
            out.speaker_mask = ext_mask;
        }

        if self.mode == DecoderMode::FullAtmosJoc
            && let Some(pos) = xll_pos
        {
            match decode_xll_frame(&tail[pos..]) {
                Ok(xll) => {
                    has_xll = true;
                    let is_96k = xll.num_freq_bands == 2 && xll.band1.is_some();
                    let target_sr = if is_96k {
                        hdr.sample_rate.saturating_mul(2)
                    } else {
                        hdr.sample_rate
                    };
                    let active_set = xll.band1.as_ref().unwrap_or(&xll.band0);
                    let scale = 1.0f32 / ((1u32 << (active_set.bit_resolution - 1)) as f32);
                    let n_samp = xll.samples_per_band0;
                    out.prepare(
                        active_set.channels,
                        n_samp,
                        target_sr,
                        active_set.speaker_mask,
                        None,
                    );
                    for (ch, dst) in out
                        .planes
                        .iter_mut()
                        .take(usize::from(active_set.channels))
                        .enumerate()
                    {
                        for (i, &s) in active_set.samples[ch].iter().take(n_samp).enumerate() {
                            dst[i] = (s as f32) * scale;
                        }
                    }
                    status = DecodeStatus::Decoded { frames: n_samp };
                }
                Err(_) => {
                    status = DecodeStatus::FallbackToCoreBed;
                }
            }
        }

        self.meta.codec = classify_dts_profile(has_xll, has_x96, has_xxch, has_xbr);
        self.meta.speaker_mask = out.speaker_mask;
        self.meta.sample_rate = out.sample_rate;

        for plane in out.planes.iter_mut().take(usize::from(out.channels)) {
            flush_denormals_and_sanitize(plane);
        }

        Ok(status)
    }
}
