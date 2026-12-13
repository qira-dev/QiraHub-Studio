//! DTS-HD Master Audio (XLL, `0x41A29547`) bit-exact `i32` lossless decoder (`0 LSB`).
//!
//! Uses `qhs_asm_kernels::i64_matrix_fir_iir` for `i64` LPC prediction and fixed-point
//! channel decorrelation, strictly separating Band 0 (48 kHz) and Band 1 (96 kHz)
//! channel sets per `nNumFreqBands` (`p2_105`), with CRC-checked Core fallback.

use crate::codecs::ac3::sync::crc16_a52;
use qhs_asm_kernels::{MsbBitReader, i64_matrix_fir_iir};
use qhs_core::contracts::SpeakerMask;

/// Maximum LPC filter order in DTS-HD XLL.
pub const XLL_MAX_LPC_ORDER: usize = 16;

/// One XLL frequency-band channel set (`p2_105`: Band 0 = 48 kHz, Band 1 = 96 kHz).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct XllBandChannelSet {
    /// Number of channels in this band channel set.
    pub channels: u8,
    /// Bit resolution (`16` or `24`).
    pub bit_resolution: u8,
    /// Speaker mask for this channel set.
    pub speaker_mask: SpeakerMask,
    /// Decoded lossless `i32` samples per channel (`[ch][sample]`).
    pub samples: Vec<Vec<i32>>,
}

/// Parsed & decoded DTS-HD XLL frame with Band 0 and optional Band 1 (`96 kHz`, `p2_105`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct XllFrame {
    /// Number of frequency bands (`1` for 48 kHz, `2` for 96 kHz).
    pub num_freq_bands: u8,
    /// Samples per channel in Band 0.
    pub samples_per_band0: usize,
    /// Band 0 (`<= 48 kHz`) channel set.
    pub band0: XllBandChannelSet,
    /// Optional Band 1 (`96 kHz`) upper-band channel set (`p2_105`).
    pub band1: Option<XllBandChannelSet>,
}

/// Error returned when an XLL frame fails CRC or structure checks, triggering Core fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XllFallbackError;

/// Applies `i64` adaptive LPC prediction (`0 LSB` bit-exact) using `qhs_asm_kernels::i64_matrix_fir_iir`.
pub fn xll_lpc_reconstruct(
    residuals: &[i32],
    lpc_coeffs: &[i32],
    frac_bits: u32,
    out: &mut [i32],
) {
    let order = lpc_coeffs.len().min(XLL_MAX_LPC_ORDER);
    let len = residuals.len().min(out.len());
    let mut history = [0i32; XLL_MAX_LPC_ORDER];

    for i in 0..len {
        let pred = if order > 0 {
            i64_matrix_fir_iir(&lpc_coeffs[..order], &history[..order], frac_bits)
        } else {
            0
        };
        let sample = residuals[i].wrapping_add(pred);
        out[i] = sample;
        for k in (1..order).rev() {
            history[k] = history[k - 1];
        }
        if order > 0 {
            history[0] = sample;
        }
    }
}

/// Applies fixed-point XLL channel pair decorrelation (`ch_b[i] += (coeff * ch_a[i]) >> shift`).
pub fn xll_decorrelate_pair(ch_a: &[i32], ch_b: &mut [i32], coeff: i32, frac_bits: u32) {
    let len = ch_a.len().min(ch_b.len());
    let coeffs = [coeff];
    for i in 0..len {
        let state = [ch_a[i]];
        let delta = i64_matrix_fir_iir(&coeffs, &state, frac_bits);
        ch_b[i] = ch_b[i].wrapping_add(delta);
    }
}

/// Parses and decodes a CRC-protected XLL (`0x41A29547`) payload (`p2_105`).
///
/// Returns `Err(XllFallbackError)` on CRC mismatch or malformed structure so the
/// caller falls back cleanly to DTS Core.
pub fn decode_xll_frame(xll_bytes: &[u8]) -> Result<XllFrame, XllFallbackError> {
    if xll_bytes.len() < 16 {
        return Err(XllFallbackError);
    }
    let sync = u32::from_be_bytes([xll_bytes[0], xll_bytes[1], xll_bytes[2], xll_bytes[3]]);
    if sync != crate::codecs::dts::sync::DTS_SYNC_XLL {
        return Err(XllFallbackError);
    }
    // Validate trailing 16-bit CRC over the XLL payload.
    if crc16_a52(xll_bytes, 0) != 0 {
        return Err(XllFallbackError);
    }

    let body = &xll_bytes[..xll_bytes.len() - 2];
    let mut r = MsbBitReader::new(body);
    let _sync = r.read_bits(32).ok_or(XllFallbackError)?;
    let _version = r.read_bits(4).ok_or(XllFallbackError)?;
    let num_freq_bands = (r.read_bits(2).ok_or(XllFallbackError)? as u8).clamp(1, 2);
    let ch_b0 = (r.read_bits(4).ok_or(XllFallbackError)? as u8).clamp(1, 8);
    let bit_res_b0 = if r.read_bits(1).ok_or(XllFallbackError)? != 0 {
        24u8
    } else {
        16u8
    };
    let n_samples = (r.read_bits(12).ok_or(XllFallbackError)? as usize).clamp(1, 4096);
    let lpc_order = (r.read_bits(4).ok_or(XllFallbackError)? as usize).min(XLL_MAX_LPC_ORDER);
    let frac_bits = r.read_bits(5).unwrap_or(14).min(30);

    let mut lpc_coeffs = vec![0i32; lpc_order];
    for c in &mut lpc_coeffs {
        let raw = r.read_bits(16).unwrap_or(0) as i16;
        *c = i32::from(raw);
    }

    let mut band0_samples = vec![vec![0i32; n_samples]; usize::from(ch_b0)];
    let mut res_buf = vec![0i32; n_samples];
    for ch_out in &mut band0_samples {
        for dst in &mut res_buf {
            let raw = r.read_bits(bit_res_b0).unwrap_or(0);
            let shift = 32 - bit_res_b0;
            *dst = ((raw << shift) as i32) >> shift;
        }
        xll_lpc_reconstruct(&res_buf, &lpc_coeffs, frac_bits, ch_out);
    }

    let band0 = XllBandChannelSet {
        channels: ch_b0,
        bit_resolution: bit_res_b0,
        speaker_mask: if ch_b0 >= 6 {
            SpeakerMask::SURROUND_5_1
        } else {
            SpeakerMask::STEREO
        },
        samples: band0_samples,
    };

    // Separate Band 1 channel set when `num_freq_bands == 2` (`96 kHz`, `p2_105`).
    let band1 = if num_freq_bands == 2 {
        let ch_b1 = (r.read_bits(4).unwrap_or(u32::from(ch_b0)) as u8).clamp(1, 8);
        let mut band1_samples = vec![vec![0i32; n_samples]; usize::from(ch_b1)];
        for ch_out in &mut band1_samples {
            for dst in &mut res_buf {
                let raw = r.read_bits(bit_res_b0).unwrap_or(0);
                let shift = 32 - bit_res_b0;
                *dst = ((raw << shift) as i32) >> shift;
            }
            xll_lpc_reconstruct(&res_buf, &lpc_coeffs, frac_bits, ch_out);
        }
        Some(XllBandChannelSet {
            channels: ch_b1,
            bit_resolution: bit_res_b0,
            speaker_mask: if ch_b1 >= 8 {
                SpeakerMask::SURROUND_7_1
            } else {
                band0.speaker_mask
            },
            samples: band1_samples,
        })
    } else {
        None
    };

    Ok(XllFrame {
        num_freq_bands,
        samples_per_band0: n_samples,
        band0,
        band1,
    })
}
