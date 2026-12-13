//! Pure-Rust Dolby Digital (AC-3), Dolby Digital Plus (E-AC-3), and Atmos JOC decoders.
//!
//! Outputs native sample rates (`44.1/48/96/192 kHz`, `p2_338`) and preserves
//! `dialnorm`/`dynrng` in [`AudioTrackMeta`] while bypassing DRC/dialnorm gain
//! scaling on raw decoded PCM.

pub mod bitalloc;
pub mod exponents;
pub mod imdct;
pub mod joc;
pub mod mantissa;
pub mod sync;

use crate::codecs::{AudioDecoder, AudioFrameBuf, DecodeStatus, DecoderMode};
use bitalloc::{BitAllocParams, compute_bit_alloc};
use exponents::{ExpStrategy, unpack_exponents};
use imdct::{AC3_BLOCK_SAMPLES, Ac3ImdctChannel, Ac3Windows, synth_block};
use joc::{JocSynthState, parse_emdf_joc};
use mantissa::{DitherLfsr, MantissaGroupState, unpack_mantissas};
use qhs_asm_kernels::{MsbBitReader, flush_denormals_and_sanitize};
use qhs_core::{
    Result,
    contracts::{AudioCodecProfile, AudioTrackMeta, SpeakerMask},
};
use sync::{
    MAX_CHANNELS, MAX_FBW_CHANNELS, normalize_byte_order, parse_frame_header,
    speaker_mask_from_acmod,
};

/// Pure-Rust AC-3 / E-AC-3 / Atmos JOC decoder.
#[derive(Clone, Debug)]
pub struct Ac3Decoder {
    mode: DecoderMode,
    meta: AudioTrackMeta,
    windows: Ac3Windows,
    imdct_ch: [Ac3ImdctChannel; MAX_CHANNELS],
    lfsr: DitherLfsr,
    joc_state: JocSynthState,
    swap_scratch: Vec<u8>,
    exps: [[u8; 256]; MAX_CHANNELS],
    bap: [[u8; 256]; MAX_CHANNELS],
    bap_dirty: [bool; MAX_CHANNELS],
    ba_params: BitAllocParams,
    dithflag: [bool; MAX_FBW_CHANNELS],
    blksw: [bool; MAX_FBW_CHANNELS],
    cplinu: bool,
    chincpl: [bool; MAX_FBW_CHANNELS],
    endmant: [usize; MAX_FBW_CHANNELS],
    cplbegmant: usize,
    cplendmant: usize,
}

impl Ac3Decoder {
    /// Creates a new AC-3 / E-AC-3 decoder in the requested [`DecoderMode`].
    #[must_use]
    pub fn new(mode: DecoderMode) -> Self {
        Self {
            mode,
            meta: AudioTrackMeta {
                codec: AudioCodecProfile::Ac3,
                dialnorm_db: None,
                dynrng_db: None,
                speaker_mask: SpeakerMask::STEREO,
                sample_rate: 48_000,
                bit_depth: 32,
            },
            windows: Ac3Windows::new(),
            imdct_ch: core::array::from_fn(|_| Ac3ImdctChannel::default()),
            lfsr: DitherLfsr::default(),
            joc_state: JocSynthState::new(MAX_CHANNELS),
            swap_scratch: Vec::new(),
            exps: [[0; 256]; MAX_CHANNELS],
            bap: [[0; 256]; MAX_CHANNELS],
            bap_dirty: [true; MAX_CHANNELS],
            ba_params: BitAllocParams::default(),
            dithflag: [false; MAX_FBW_CHANNELS],
            blksw: [false; MAX_FBW_CHANNELS],
            cplinu: false,
            chincpl: [false; MAX_FBW_CHANNELS],
            endmant: [253; MAX_FBW_CHANNELS],
            cplbegmant: 0,
            cplendmant: 0,
        }
    }

    /// Decodes a packet with an optional explicit EMDF/JOC payload slice (for container
    /// muxes or tests that pass JOC metadata alongside the E-AC-3 frame).
    pub fn decode_packet_with_emdf(
        &mut self,
        pkt: &[u8],
        emdf_joc: Option<&[u8]>,
        out: &mut AudioFrameBuf,
    ) -> Result<DecodeStatus> {
        let mut scratch = core::mem::take(&mut self.swap_scratch);
        let res = self.decode_inner(pkt, emdf_joc, out, &mut scratch);
        self.swap_scratch = scratch;
        res
    }

    fn decode_inner(
        &mut self,
        pkt: &[u8],
        emdf_joc: Option<&[u8]>,
        out: &mut AudioFrameBuf,
        scratch: &mut Vec<u8>,
    ) -> Result<DecodeStatus> {
        let frame_be = normalize_byte_order(pkt, scratch)?;
        let hdr = parse_frame_header(frame_be)?;

        let mask = speaker_mask_from_acmod(hdr.acmod, hdr.lfeon);
        let total_frames = usize::from(hdr.num_blocks) * AC3_BLOCK_SAMPLES;
        out.prepare(hdr.channels, total_frames, hdr.sample_rate, mask, None);

        self.meta.codec = hdr.codec;
        self.meta.dialnorm_db = hdr.dialnorm_db;
        self.meta.speaker_mask = mask;
        self.meta.sample_rate = hdr.sample_rate;

        let nfbw = usize::from(hdr.nfbwchans);
        let frame_slice = &frame_be[..hdr.frame_bytes];
        let mut r = MsbBitReader::new(frame_slice);
        let _ = r.skip_bits(hdr.audio_data_bit_offset);

        let mut grp = MantissaGroupState::default();
        let mut spec = [0.0f32; AC3_BLOCK_SAMPLES];
        let mut time_blk = [0.0f32; AC3_BLOCK_SAMPLES];
        let mut cpl_spec = [0.0f32; AC3_BLOCK_SAMPLES];

        // E-AC-3 frame-level dithflage (`p1_054`: if 0, all dithflag[ch] = false)
        if hdr.is_eac3 {
            let dithflage = r.read_bits(1).unwrap_or(0) != 0;
            if !dithflage {
                self.dithflag.fill(false);
            }
        }

        for blk in 0..usize::from(hdr.num_blocks) {
            if r.bits_remaining() < 8 {
                // Remaining blocks synthesize cleanly from overlap tail if bitstream ends early
                for ch in 0..usize::from(hdr.channels) {
                    spec.fill(0.0);
                    let blksw = if ch < nfbw { self.blksw[ch] } else { false };
                    synth_block(
                        &spec,
                        blksw,
                        &self.windows,
                        &mut self.imdct_ch[ch],
                        &mut time_blk,
                    );
                    let start = blk * AC3_BLOCK_SAMPLES;
                    out.planes[ch][start..start + AC3_BLOCK_SAMPLES].copy_from_slice(&time_blk);
                }
                continue;
            }

            // 1. blksw & dithflag
            for b in self.blksw.iter_mut().take(nfbw) {
                *b = r.read_bits(1).unwrap_or(0) != 0;
            }
            if !hdr.is_eac3 {
                for d in self.dithflag.iter_mut().take(nfbw) {
                    *d = r.read_bits(1).unwrap_or(0) != 0;
                }
            } else {
                // E-AC-3 dithflage was parsed at frame level or per-block if present; keep `false`
                // unless explicitly set (`p1_054`).
            }

            // 2. dynrng (metadata only, never applied to raw PCM)
            if r.read_bits(1).unwrap_or(0) != 0 {
                let dynrng_raw = r.read_bits(8).unwrap_or(0) as u8;
                self.meta.dynrng_db = Some(decode_dynrng_db(dynrng_raw));
            }

            // 3. Coupling strategy (`p1_055`: block 0 cplstre == 0 is valid -> cplinu = false)
            let cplstre = r.read_bits(1).unwrap_or(0) != 0;
            if cplstre {
                self.cplinu = r.read_bits(1).unwrap_or(0) != 0;
                if self.cplinu {
                    for c in self.chincpl.iter_mut().take(nfbw) {
                        *c = r.read_bits(1).unwrap_or(0) != 0;
                    }
                    let cplbegf = r.read_bits(4).unwrap_or(0) as usize;
                    let cplendf = r.read_bits(4).unwrap_or(0) as usize;
                    self.cplbegmant = cplbegf * 12 + 37;
                    self.cplendmant = (cplendf + 3) * 12 + 37;
                    for ch in 0..nfbw {
                        if self.chincpl[ch] {
                            self.endmant[ch] = self.cplbegmant.min(253);
                        }
                    }
                } else {
                    for ch in 0..nfbw {
                        self.chincpl[ch] = false;
                        self.endmant[ch] = 253;
                    }
                }
            } else if blk == 0 {
                // `p1_055`: explicit valid block 0 with cplstre == 0
                self.cplinu = false;
                for ch in 0..nfbw {
                    self.chincpl[ch] = false;
                    self.endmant[ch] = 253;
                }
            }

            // 4. Exponent strategies & unpacking
            let mut ch_exp_str = [ExpStrategy::Reuse; MAX_FBW_CHANNELS];
            for s in ch_exp_str.iter_mut().take(nfbw) {
                let raw = r.read_bits(2).unwrap_or(0);
                *s = ExpStrategy::from_bits(raw);
            }
            let lfe_exp_str = if hdr.lfeon {
                let raw = r.read_bits(1).unwrap_or(0) as u8;
                if raw == 0 {
                    ExpStrategy::Reuse
                } else {
                    ExpStrategy::D15
                }
            } else {
                ExpStrategy::Reuse
            };

            for ch in 0..nfbw {
                if ch_exp_str[ch] != ExpStrategy::Reuse {
                    let chbwcod = r.read_bits(6).unwrap_or(50) as usize;
                    if !self.chincpl[ch] {
                        self.endmant[ch] = ((chbwcod + 12) * 3 + 37).min(253);
                    }
                    let absexp = r.read_bits(4).unwrap_or(0) as u8;
                    let grp_sz = ch_exp_str[ch].group_size().max(1);
                    let ngrps = self.endmant[ch].saturating_sub(1).div_ceil(grp_sz * 3);
                    let _ = unpack_exponents(
                        &mut r,
                        ch_exp_str[ch],
                        ngrps,
                        absexp,
                        0,
                        self.endmant[ch],
                        &mut self.exps[ch],
                    );
                    self.bap_dirty[ch] = true;
                }
            }
            if hdr.lfeon && lfe_exp_str != ExpStrategy::Reuse {
                let absexp = r.read_bits(4).unwrap_or(0) as u8;
                let lfe_idx = nfbw;
                let _ = unpack_exponents(
                    &mut r,
                    lfe_exp_str,
                    2,
                    absexp,
                    0,
                    7,
                    &mut self.exps[lfe_idx],
                );
                self.bap_dirty[lfe_idx] = true;
            }

            // 5. Bit allocation parameters (`baie` + `snroffste`)
            if r.read_bits(1).unwrap_or(0) != 0 {
                self.ba_params.sdcycod = r.read_bits(2).unwrap_or(0) as usize;
                self.ba_params.fdcycod = r.read_bits(2).unwrap_or(0) as usize;
                self.ba_params.sgaincod = r.read_bits(2).unwrap_or(0) as usize;
                self.ba_params.dbpbcod = r.read_bits(2).unwrap_or(0) as usize;
                self.ba_params.floorcod = r.read_bits(3).unwrap_or(0) as usize;
                self.bap_dirty.fill(true);
            }
            if r.read_bits(1).unwrap_or(0) != 0 {
                let csnr_raw = r.read_bits(6).unwrap_or(0) as i16;
                self.ba_params.csnroffst = csnr_raw;
                self.ba_params.fsnroffst = r.read_bits(4).unwrap_or(0) as i16;
                self.ba_params.fgaincod = r.read_bits(3).unwrap_or(0) as usize;
                self.bap_dirty.fill(true);
            }

            // Compute bit allocation (never shortcuts csnroffst == 0 && fsnroffst == 0 per `p1_107`)
            for ch in 0..nfbw {
                compute_bit_alloc(
                    &self.exps[ch],
                    0,
                    self.endmant[ch],
                    &self.ba_params,
                    &mut self.bap[ch],
                    self.bap_dirty[ch],
                );
                self.bap_dirty[ch] = false;
            }
            if hdr.lfeon {
                let lfe_idx = nfbw;
                compute_bit_alloc(
                    &self.exps[lfe_idx],
                    0,
                    7,
                    &self.ba_params,
                    &mut self.bap[lfe_idx],
                    self.bap_dirty[lfe_idx],
                );
                self.bap_dirty[lfe_idx] = false;
            }

            // 6. Unpack mantissas + IMDCT + KBD window + OLA
            cpl_spec.fill(0.0);
            for ch in 0..nfbw {
                spec.fill(0.0);
                unpack_mantissas(
                    &mut r,
                    &self.exps[ch],
                    &self.bap[ch],
                    0,
                    self.endmant[ch],
                    self.dithflag[ch],
                    &mut self.lfsr,
                    &mut grp,
                    &mut spec,
                );
                synth_block(
                    &spec,
                    self.blksw[ch],
                    &self.windows,
                    &mut self.imdct_ch[ch],
                    &mut time_blk,
                );
                let start = blk * AC3_BLOCK_SAMPLES;
                out.planes[ch][start..start + AC3_BLOCK_SAMPLES].copy_from_slice(&time_blk);
            }
            if hdr.lfeon {
                let lfe_idx = nfbw;
                spec.fill(0.0);
                unpack_mantissas(
                    &mut r,
                    &self.exps[lfe_idx],
                    &self.bap[lfe_idx],
                    0,
                    7,
                    false,
                    &mut self.lfsr,
                    &mut grp,
                    &mut spec,
                );
                synth_block(
                    &spec,
                    false,
                    &self.windows,
                    &mut self.imdct_ch[lfe_idx],
                    &mut time_blk,
                );
                let start = blk * AC3_BLOCK_SAMPLES;
                out.planes[lfe_idx][start..start + AC3_BLOCK_SAMPLES].copy_from_slice(&time_blk);
            }
        }

        // 7. Optional E-AC-3 JOC spatial reconstruction (`q014`)
        let mut status = DecodeStatus::Decoded {
            frames: total_frames,
        };
        if self.mode == DecoderMode::FullAtmosJoc && hdr.is_eac3 {
            let emdf_slice = emdf_joc.or_else(|| {
                if pkt.len() > hdr.frame_bytes {
                    Some(&pkt[hdr.frame_bytes..])
                } else {
                    None
                }
            });
            if let Some(emdf) = emdf_slice {
                match parse_emdf_joc(emdf) {
                    Ok((oamd, _tail)) => {
                        self.meta.codec = AudioCodecProfile::Eac3AtmosJoc;
                        self.joc_state
                            .process_frame(&oamd, &mut out.planes, total_frames);
                    }
                    Err(_) => {
                        // EMDF / JOC CRC or parse failure -> clean fallback to Core Bed (`q014`)
                        status = DecodeStatus::FallbackToCoreBed;
                    }
                }
            }
        }

        // Flush denormals and sanitize NaNs/Infs on every output plane.
        for plane in out.planes.iter_mut().take(usize::from(hdr.channels)) {
            flush_denormals_and_sanitize(plane);
        }

        Ok(status)
    }
}

/// Type alias for E-AC-3 / Atmos JOC usage (`Ac3Decoder` handles both `bsid <= 8` and `10..=16`).
pub type Eac3Decoder = Ac3Decoder;

impl AudioDecoder for Ac3Decoder {
    fn decode_packet(&mut self, pkt: &[u8], out: &mut AudioFrameBuf) -> Result<DecodeStatus> {
        self.decode_packet_with_emdf(pkt, None, out)
    }

    fn flush(&mut self) {
        for ch in &mut self.imdct_ch {
            ch.reset();
        }
        self.lfsr.reset();
        self.joc_state.reset();
        self.bap_dirty.fill(true);
        self.cplinu = false;
    }

    fn track_meta(&self) -> &AudioTrackMeta {
        &self.meta
    }
}

/// Converts 8-bit A/52 `dynrng` code to dB (`[-24.0, +24.0]` dB).
#[inline]
fn decode_dynrng_db(code: u8) -> f32 {
    let signed = (code as i8) >> 5;
    let frac = f32::from(code & 0x1F) / 32.0;
    (f32::from(signed) + frac) * 6.0206
}
