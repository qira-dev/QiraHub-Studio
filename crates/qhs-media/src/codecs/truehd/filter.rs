//! TrueHD / MLP FIR/IIR prediction (`order <= 8`), `i64` primitive matrix
//! (`frac_bits = 14`) via `qhs_asm_kernels::i64_matrix_fir_iir`, and 23-bit LFSR `noisegen`.

use qhs_asm_kernels::i64_matrix_fir_iir;

/// Maximum FIR/IIR filter order in TrueHD / MLP.
pub const MLP_MAX_FILTER_ORDER: usize = 8;
/// Fixed-point fractional bits for MLP primitive matrices.
pub const MLP_MATRIX_FRAC_BITS: u32 = 14;

/// 23-bit LFSR noise generator (`noisegen`, ATSC/MLP §4.3) for lossless/dithered channels.
#[derive(Clone, Debug)]
pub struct MlpNoiseGen {
    seed: u32,
}

impl Default for MlpNoiseGen {
    fn default() -> Self {
        Self { seed: 0x001A_4B0F }
    }
}

impl MlpNoiseGen {
    /// Resets LFSR seed at restart header.
    pub fn reset(&mut self, seed: u32) {
        self.seed = seed & 0x007F_FFFF;
    }

    /// Steps the 23-bit LFSR and returns signed 8-bit noise word.
    #[inline]
    pub fn next_i32(&mut self, noise_shift: u8) -> i32 {
        let bit = ((self.seed >> 22) ^ (self.seed >> 17)) & 1;
        self.seed = ((self.seed << 1) | bit) & 0x007F_FFFF;
        let signed = ((self.seed as i32) << 9) >> 24;
        signed << (noise_shift & 15)
    }
}

/// Per-channel FIR/IIR filter state (`order <= 8`).
#[derive(Clone, Debug, Default)]
pub struct MlpChannelFilter {
    /// FIR history (`[0..8]`).
    pub fir_state: [i32; MLP_MAX_FILTER_ORDER],
    /// IIR history (`[0..8]`).
    pub iir_state: [i32; MLP_MAX_FILTER_ORDER],
}

impl MlpChannelFilter {
    /// Resets filter delay lines on restart/flush.
    pub fn reset(&mut self) {
        self.fir_state.fill(0);
        self.iir_state.fill(0);
    }

    /// Reconstructs one sample using FIR + IIR prediction (`i64_matrix_fir_iir`, `0 LSB` exact).
    #[inline]
    pub fn step(
        &mut self,
        residual: i32,
        fir_coeffs: &[i32],
        iir_coeffs: &[i32],
        frac_bits: u32,
    ) -> i32 {
        let fir_ord = fir_coeffs.len().min(MLP_MAX_FILTER_ORDER);
        let iir_ord = iir_coeffs.len().min(MLP_MAX_FILTER_ORDER);

        let fir_pred = if fir_ord > 0 {
            i64_matrix_fir_iir(
                &fir_coeffs[..fir_ord],
                &self.fir_state[..fir_ord],
                frac_bits,
            )
        } else {
            0
        };
        let iir_pred = if iir_ord > 0 {
            i64_matrix_fir_iir(
                &iir_coeffs[..iir_ord],
                &self.iir_state[..iir_ord],
                frac_bits,
            )
        } else {
            0
        };

        let sample = residual.wrapping_add(fir_pred).wrapping_add(iir_pred);

        for k in (1..MLP_MAX_FILTER_ORDER).rev() {
            self.fir_state[k] = self.fir_state[k - 1];
            self.iir_state[k] = self.iir_state[k - 1];
        }
        self.fir_state[0] = sample;
        self.iir_state[0] = sample.wrapping_sub(fir_pred);
        sample
    }
}

/// Applies one MLP primitive matrix stage (`frac_bits = 14`, `0 LSB` bit-exact via `i64_matrix_fir_iir`).
pub fn apply_primitive_matrix(
    channels: &mut [Vec<i32>],
    out_ch: usize,
    matrix_coeffs: &[i32],
    sample_idx: usize,
) {
    let n_ch = channels.len().min(matrix_coeffs.len());
    if out_ch >= channels.len() {
        return;
    }
    let mut state = [0i32; 16];
    let used = n_ch.min(16);
    for (i, st) in state.iter_mut().take(used).enumerate() {
        *st = channels[i][sample_idx];
    }
    let delta = i64_matrix_fir_iir(&matrix_coeffs[..used], &state[..used], MLP_MATRIX_FRAC_BITS);
    channels[out_ch][sample_idx] = channels[out_ch][sample_idx].wrapping_add(delta);
}
