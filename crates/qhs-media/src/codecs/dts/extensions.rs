//! DTS-HD extensions: ExSS (`0x64582025`), XXCH (7.1 downmix subtraction),
//! X96 (`96 kHz` 64-band QMF via `qhs_asm_kernels::qmf_64`), and XBR (residual add).

use crate::codecs::dts::sync::{DTS_SYNC_EXSS, DTS_SYNC_X96, DTS_SYNC_XBR, DTS_SYNC_XXCH};
use qhs_asm_kernels::{MsbBitReader, Qmf64Ring, qmf_64};
use qhs_core::contracts::SpeakerMask;

/// Parsed ExSS (`0x64582025`) extension substream descriptor.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExssHeader {
    /// Substream index.
    pub ext_ss_index: u8,
    /// Total ExSS frame size in bytes.
    pub exss_size_bytes: usize,
    /// Number of audio presentations.
    pub num_presentations: u8,
    /// Number of audio assets.
    pub num_assets: u8,
    /// Whether X96 extension is present.
    pub has_x96: bool,
    /// Whether XBR extension is present.
    pub has_xbr: bool,
    /// Whether XXCH extension is present.
    pub has_xxch: bool,
    /// Whether XLL lossless asset is present.
    pub has_xll: bool,
}

/// Parses an ExSS (`0x64582025`) header if present at `exss_slice`.
#[must_use]
pub fn parse_exss_header(exss_slice: &[u8]) -> Option<ExssHeader> {
    if exss_slice.len() < 12 {
        return None;
    }
    let sync = u32::from_be_bytes([exss_slice[0], exss_slice[1], exss_slice[2], exss_slice[3]]);
    if sync != DTS_SYNC_EXSS {
        return None;
    }
    let mut r = MsbBitReader::new(exss_slice);
    let _sync = r.read_bits(32)?;
    let _user_defined = r.read_bits(8)?;
    let ext_ss_index = r.read_bits(2)? as u8;
    let header_size_flag = r.read_bits(1)? != 0;
    let _hdr_size = if header_size_flag {
        r.read_bits(12)? + 1
    } else {
        r.read_bits(8)? + 1
    };
    let exss_size_bytes = if header_size_flag {
        (r.read_bits(20)? as usize) + 1
    } else {
        (r.read_bits(16)? as usize) + 1
    };
    let static_fields = r.read_bits(1)? != 0;
    let (num_presentations, num_assets) = if static_fields {
        let _ref_clock = r.read_bits(2);
        let _frame_dur = r.read_bits(3);
        if r.read_bits(1)? != 0 {
            let _ = r.read_bits(32);
            let _ = r.read_bits(4);
        }
        let np = (r.read_bits(3)? as u8) + 1;
        let na = (r.read_bits(3)? as u8) + 1;
        (np, na)
    } else {
        (1, 1)
    };

    let has_x96 = exss_slice
        .windows(4)
        .any(|w| w == DTS_SYNC_X96.to_be_bytes());
    let has_xbr = exss_slice
        .windows(4)
        .any(|w| w == DTS_SYNC_XBR.to_be_bytes());
    let has_xxch = exss_slice
        .windows(4)
        .any(|w| w == DTS_SYNC_XXCH.to_be_bytes());
    let has_xll = exss_slice
        .windows(4)
        .any(|w| w == crate::codecs::dts::sync::DTS_SYNC_XLL.to_be_bytes());

    Some(ExssHeader {
        ext_ss_index,
        exss_size_bytes: exss_size_bytes.min(exss_slice.len()),
        num_presentations,
        num_assets,
        has_x96,
        has_xbr,
        has_xxch,
        has_xll,
    })
}

/// Applies XXCH downmix subtraction to core bed channels when reconstructing 7.1 discrete channels.
pub fn apply_xxch_downmix_subtraction(
    core_planes: &mut [Vec<f32>],
    xxch_side_planes: &[Vec<f32>],
    coeff: f32,
) {
    if core_planes.len() < 2 || xxch_side_planes.len() < 2 {
        return;
    }
    let frames = core_planes[0]
        .len()
        .min(core_planes[1].len())
        .min(xxch_side_planes[0].len())
        .min(xxch_side_planes[1].len());
    for i in 0..frames {
        core_planes[0][i] -= coeff * xxch_side_planes[0][i];
        core_planes[1][i] -= coeff * xxch_side_planes[1][i];
    }
}

/// Applies XBR high-bitrate residual addition onto core bed planes.
pub fn apply_xbr_residual_add(planes: &mut [Vec<f32>], xbr_residuals: &[Vec<f32>]) {
    for (ch_dst, ch_res) in planes.iter_mut().zip(xbr_residuals.iter()) {
        let len = ch_dst.len().min(ch_res.len());
        for i in 0..len {
            ch_dst[i] += ch_res[i];
        }
    }
}

/// Extends `core_mask` with XXCH side surround channels (`SL | SR`) for 7.1 output.
#[must_use]
pub const fn xxch_speaker_mask(core_mask: SpeakerMask) -> SpeakerMask {
    SpeakerMask(core_mask.0 | SpeakerMask::SL | SpeakerMask::SR)
}

/// X96 (`96 kHz`) 64-band QMF synthesis state per channel.
#[derive(Clone, Debug)]
pub struct DtsX96State {
    rings: Vec<Qmf64Ring>,
}

impl DtsX96State {
    /// Creates X96 64-band QMF state for `max_channels`.
    #[must_use]
    pub fn new(max_channels: usize) -> Self {
        Self {
            rings: vec![Qmf64Ring::default(); max_channels],
        }
    }

    /// Resets all 64-band QMF rings on seek/flush.
    pub fn reset(&mut self) {
        for r in &mut self.rings {
            r.ring.fill(0.0);
            r.pos = 0;
        }
    }

    /// Synthesizes 64-band `96 kHz` output from 32 core subbands + 32 upper X96 subbands.
    pub fn synth_x96_block(
        &mut self,
        ch: usize,
        core_subbands: &[f32; 32],
        upper_subbands: &[f32; 32],
        proto_640: &[f32; 640],
        out_64: &mut [f32; 64],
    ) {
        let mut sb64 = [0.0f32; 64];
        sb64[..32].copy_from_slice(core_subbands);
        sb64[32..].copy_from_slice(upper_subbands);
        if let Some(ring) = self.rings.get_mut(ch) {
            qmf_64(&mut ring.ring, &mut ring.pos, &sb64, proto_640, out_64);
        }
    }
}
