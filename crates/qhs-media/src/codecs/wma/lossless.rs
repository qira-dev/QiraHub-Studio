//! WMA Lossless (`0x0163`) 256-tap CDLMS (`qhs_asm_kernels::cdlms_256`) +
//! Golomb-Rice / RL-VLC bit-exact `i32` reconstruction (`0 LSB`).

use qhs_asm_kernels::{LsbBitReader, cdlms_256};

/// 256-tap CDLMS state per channel for WMA Lossless (`0x0163`).
#[derive(Clone, Debug)]
pub struct WmaLosslessChannel {
    /// 256-tap adaptive filter coefficients (`wrapping_i32`).
    pub coeffs: [i32; 256],
    /// 256-tap sample history (`[0]` is most recent).
    pub history: [i32; 256],
    /// Right-shift scaling factor.
    pub shift: u32,
}

impl Default for WmaLosslessChannel {
    fn default() -> Self {
        Self {
            coeffs: [0; 256],
            history: [0; 256],
            shift: 8,
        }
    }
}

impl WmaLosslessChannel {
    /// Resets CDLMS coefficients and history on seek/flush.
    pub fn reset(&mut self) {
        self.coeffs.fill(0);
        self.history.fill(0);
    }

    /// Reconstructs one bit-exact `i32` sample from `residual` via `qhs_asm_kernels::cdlms_256`.
    #[inline]
    pub fn step(&mut self, residual: i32) -> i32 {
        let sample = cdlms_256(&mut self.coeffs, &self.history, residual, self.shift);
        self.history.rotate_right(1);
        self.history[0] = sample;
        sample
    }
}

/// Reads one signed Golomb-Rice residual from `r` (unary quotient + `k`-bit remainder + sign).
#[inline]
pub fn read_golomb_rice_signed(r: &mut LsbBitReader<'_>, k: u8) -> Option<i32> {
    let mut q: u32 = 0;
    while r.read_bits(1)? == 1 {
        q = q.saturating_add(1);
        if q > 1024 {
            return None;
        }
    }
    let rem = if k > 0 { r.read_bits(k)? } else { 0 };
    let uval = (q << k) | rem;
    // Zig-zag map: 0 -> 0, 1 -> -1, 2 -> 1, 3 -> -2, 4 -> 2, ...
    let mag = uval.div_ceil(2) as i32;
    Some(if (uval & 1) != 0 { -mag } else { mag })
}

/// Decodes a WMA Lossless (`0x0163`) frame of `num_samples` per channel into `i32` planes (`0 LSB`).
pub fn decode_wma_lossless_frame(
    r: &mut LsbBitReader<'_>,
    channels: usize,
    num_samples: usize,
    ch_states: &mut [WmaLosslessChannel],
    out_i32: &mut [Vec<i32>],
) {
    let ch_count = channels.min(ch_states.len()).min(out_i32.len());
    let rice_k = (r.read_bits(4).unwrap_or(2) as u8).min(15);
    let shift = r.read_bits(5).unwrap_or(8).min(31);
    for st in ch_states.iter_mut().take(ch_count) {
        st.shift = shift;
    }
    for plane in out_i32.iter_mut().take(ch_count) {
        plane.resize(num_samples, 0);
    }

    #[allow(clippy::needless_range_loop)]
    for s in 0..num_samples {
        for ch in 0..ch_count {
            let res = read_golomb_rice_signed(r, rice_k).unwrap_or(0);
            out_i32[ch][s] = ch_states[ch].step(res);
        }
    }
}
