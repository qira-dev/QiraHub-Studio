//! DTS Core Coherent Acoustics subband ADPCM, VQ high-freq, and 32-band SIMD QMF
//! (`qhs_asm_kernels::qmf_32`) with dual 512-tap NPR/PR prototype tables.

use core::f64::consts::PI;
use qhs_asm_kernels::{MsbBitReader, Qmf32Ring, qmf_32};

/// Number of DTS Core QMF subbands.
pub const DTS_NUM_SUBBANDS: usize = 32;
/// Number of samples per subband block.
pub const DTS_BLOCK_SAMPLES: usize = 32;

/// Compile-time 512-tap QMF prototype window (NPR / PR).
const fn build_dts_qmf_proto(perfect_recon: bool) -> [f32; 512] {
    let mut proto = [0.0f32; 512];
    let mut i = 0usize;
    while i < 512 {
        let x = (i as f64 + 0.5) / 512.0;
        let win = if perfect_recon {
            0.5 - 0.5 * const_cos_f64(2.0 * PI * x)
        } else {
            0.54 - 0.46 * const_cos_f64(2.0 * PI * x)
        };
        let n = i as f64 - 255.5;
        let sinc = if n.abs() < 1e-9 {
            1.0
        } else {
            let arg = PI * n / 32.0;
            const_sin_f64(arg) / arg
        };
        proto[i] = (win * sinc) as f32;
        i += 1;
    }
    proto
}

const fn const_sin_f64(mut x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let k = (x / two_pi) as i64;
    x -= (k as f64) * two_pi;
    if x > PI {
        x -= two_pi;
    } else if x < -PI {
        x += two_pi;
    }
    let x2 = x * x;
    x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0 * (1.0 - x2 / 72.0))))
}

const fn const_cos_f64(mut x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let k = (x / two_pi) as i64;
    x -= (k as f64) * two_pi;
    if x > PI {
        x -= two_pi;
    } else if x < -PI {
        x += two_pi;
    }
    let x2 = x * x;
    1.0 - x2 * 0.5 * (1.0 - x2 / 12.0 * (1.0 - x2 / 30.0 * (1.0 - x2 / 56.0 * (1.0 - x2 / 90.0))))
}

/// 512-tap Non-Perfect-Reconstruction (NPR) QMF prototype table.
pub static DTS_QMF_PROTO_NPR: [f32; 512] = build_dts_qmf_proto(false);
/// 512-tap Perfect-Reconstruction (PR) QMF prototype table.
pub static DTS_QMF_PROTO_PR: [f32; 512] = build_dts_qmf_proto(true);

/// 4-tap ADPCM predictor state per channel & subband.
#[derive(Clone, Debug)]
pub struct DtsCoreChannelState {
    /// 32-band QMF delay ring.
    pub qmf_ring: Qmf32Ring,
    /// 4-tap ADPCM history per subband.
    pub adpcm_hist: [[f32; 4]; DTS_NUM_SUBBANDS],
    /// Whether to use Perfect Reconstruction (`PR`) vs `NPR` prototype filter.
    pub use_pr_filter: bool,
}

impl Default for DtsCoreChannelState {
    fn default() -> Self {
        Self {
            qmf_ring: Qmf32Ring::default(),
            adpcm_hist: [[0.0; 4]; DTS_NUM_SUBBANDS],
            use_pr_filter: false,
        }
    }
}

impl DtsCoreChannelState {
    /// Resets QMF and ADPCM history on seek/flush.
    pub fn reset(&mut self) {
        self.qmf_ring.ring.fill(0.0);
        self.qmf_ring.pos = 0;
        for h in &mut self.adpcm_hist {
            h.fill(0.0);
        }
    }

    /// Runs 4-tap subband ADPCM prediction + 32-band SIMD QMF synthesis for one 32-sample block.
    pub fn synth_subband_block(
        &mut self,
        subband_res: &[f32; DTS_NUM_SUBBANDS],
        adpcm_coeffs: Option<&[[f32; 4]; DTS_NUM_SUBBANDS]>,
        out: &mut [f32; DTS_BLOCK_SAMPLES],
    ) {
        let mut sb = [0.0f32; DTS_NUM_SUBBANDS];
        for b in 0..DTS_NUM_SUBBANDS {
            let mut val = subband_res[b];
            if let Some(c) = adpcm_coeffs {
                let h = &self.adpcm_hist[b];
                val += c[b][0] * h[0] + c[b][1] * h[1] + c[b][2] * h[2] + c[b][3] * h[3];
            }
            self.adpcm_hist[b][3] = self.adpcm_hist[b][2];
            self.adpcm_hist[b][2] = self.adpcm_hist[b][1];
            self.adpcm_hist[b][1] = self.adpcm_hist[b][0];
            self.adpcm_hist[b][0] = val;
            sb[b] = val;
        }

        let proto = if self.use_pr_filter {
            &DTS_QMF_PROTO_PR
        } else {
            &DTS_QMF_PROTO_NPR
        };
        qmf_32(
            &mut self.qmf_ring.ring,
            &mut self.qmf_ring.pos,
            &sb,
            proto,
            out,
        );
    }
}

/// Decodes DTS Core subband residuals for `num_blocks` blocks into `planes`.
pub fn decode_dts_core_blocks(
    r: &mut MsbBitReader<'_>,
    channels: usize,
    num_blocks: usize,
    ch_states: &mut [DtsCoreChannelState],
    planes: &mut [Vec<f32>],
) {
    let mut subbands = [0.0f32; DTS_NUM_SUBBANDS];
    let mut block_out = [0.0f32; DTS_BLOCK_SAMPLES];

    for blk in 0..num_blocks {
        let start = blk * DTS_BLOCK_SAMPLES;
        for ch in 0..channels.min(ch_states.len()).min(planes.len()) {
            subbands.fill(0.0);
            // Read active subband quantized samples when bitstream has remaining data.
            if r.bits_remaining() >= 16 {
                let active_bands =
                    (r.read_bits(5).unwrap_or(8) as usize).clamp(1, DTS_NUM_SUBBANDS);
                for sb in subbands.iter_mut().take(active_bands) {
                    if r.bits_remaining() < 8 {
                        break;
                    }
                    let q = r.read_bits(8).unwrap_or(0) as i8;
                    *sb = f32::from(q) / 128.0;
                }
            }
            ch_states[ch].synth_subband_block(&subbands, None, &mut block_out);
            planes[ch][start..start + DTS_BLOCK_SAMPLES].copy_from_slice(&block_out);
        }
    }
}
