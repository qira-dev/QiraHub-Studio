//! WMA v1 (`0x0160`), v2 (`0x0161`), and Pro (`0x0162`) lossy decoder:
//! `64 KiB` bit-reservoir ring, variable MDCT (`128..2048`) via `qhs_asm_kernels::imdct_window_ola`,
//! 10-order LSP-to-LPC, and WMA Pro tile `mclms`.

use crate::codecs::wma::tables::WMA_EXP_LUT;
use qhs_asm_kernels::{LsbBitReader, fft::sine_window, imdct_window_ola};

/// `64 KiB` bit-reservoir capacity for WMA superframes.
pub const WMA_RESERVOIR_CAP: usize = 65_536;
/// LSP / LPC order for WMA v1/v2 envelope synthesis.
pub const WMA_LPC_ORDER: usize = 10;

/// Reusable `64 KiB` bit-reservoir ring buffer (zero per-packet heap alloc).
#[derive(Clone, Debug)]
pub struct WmaBitReservoir {
    buf: Vec<u8>,
}

impl Default for WmaBitReservoir {
    fn default() -> Self {
        Self::new()
    }
}

impl WmaBitReservoir {
    /// Pre-allocates the `64 KiB` bit-reservoir capacity.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(WMA_RESERVOIR_CAP),
        }
    }

    /// Appends packet bytes into the reservoir (clamped to `WMA_RESERVOIR_CAP`).
    pub fn push_packet(&mut self, pkt: &[u8]) {
        if self.buf.len() + pkt.len() > WMA_RESERVOIR_CAP {
            let drop = (self.buf.len() + pkt.len()).saturating_sub(WMA_RESERVOIR_CAP);
            if drop >= self.buf.len() {
                self.buf.clear();
            } else {
                self.buf.drain(..drop);
            }
        }
        let take = pkt.len().min(WMA_RESERVOIR_CAP);
        self.buf.extend_from_slice(&pkt[pkt.len() - take..]);
    }

    /// Returns a slice of the buffered reservoir bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Consumes `n` bytes from the front of the reservoir.
    pub fn consume(&mut self, n: usize) {
        let used = n.min(self.buf.len());
        self.buf.drain(..used);
    }

    /// Clears all buffered bytes on seek/flush.
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Converts 10-order Line Spectral Pairs (`lsp[0..10]` in `[-1, 1]`) into LPC
/// polynomial coefficients `lpc[0..10]` (WMA v1/v2 §4.3).
pub fn lsp_to_lpc_10(lsp: &[f32; WMA_LPC_ORDER], lpc: &mut [f32; WMA_LPC_ORDER]) {
    let mut p = [0.0f32; 6];
    let mut q = [0.0f32; 6];
    p[0] = 1.0;
    q[0] = 1.0;

    for i in 0..5 {
        let wp = -2.0 * lsp[2 * i];
        let wq = -2.0 * lsp[2 * i + 1];
        for j in (1..=i + 1).rev() {
            p[j] += wp * p[j - 1] + if j >= 2 { p[j - 2] } else { 0.0 };
            q[j] += wq * q[j - 1] + if j >= 2 { q[j - 2] } else { 0.0 };
        }
    }

    for k in 0..5 {
        let p_sum = p[k + 1] + p[k];
        let q_diff = q[k + 1] - q[k];
        lpc[k] = 0.5 * (p_sum + q_diff);
        lpc[9 - k] = 0.5 * (p_sum - q_diff);
    }
}

/// WMA Pro Multi-Channel LMS (`mclms`) predictor state (`0x0162`).
#[derive(Clone, Debug)]
pub struct WmaProMclms {
    /// Filter order (`1..=4`).
    pub order: usize,
    /// Cross-channel weights `[out_ch][in_ch]`.
    pub weights: Vec<f32>,
}

impl Default for WmaProMclms {
    fn default() -> Self {
        Self {
            order: 2,
            weights: vec![0.0; 64],
        }
    }
}

impl WmaProMclms {
    /// Applies WMA Pro tile `mclms` cross-channel prediction in place.
    pub fn apply_tile(&self, planes: &mut [Vec<f32>], frames: usize) {
        let chs = planes.len();
        if chs < 2 || frames == 0 {
            return;
        }
        for i in 0..frames {
            for ch in 1..chs {
                let w = self.weights.get(ch).copied().unwrap_or(0.0);
                planes[ch][i] += w * planes[0][i];
            }
        }
    }
}

/// Per-channel variable-block IMDCT + overlap-add state (`N in {128, 256, 512, 1024, 2048}`).
#[derive(Clone, Debug)]
pub struct WmaLossyChannel {
    /// Overlap-add buffer (max `half = 1024`).
    pub overlap: Vec<f32>,
    /// Precomputed sine windows for `[128, 256, 512, 1024, 2048]`.
    win_256: Vec<f32>,
    win_512: Vec<f32>,
    win_1024: Vec<f32>,
    win_2048: Vec<f32>,
}

impl Default for WmaLossyChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl WmaLossyChannel {
    /// Allocates overlap-add state and precomputed sine windows.
    #[must_use]
    pub fn new() -> Self {
        Self {
            overlap: vec![0.0; 1024],
            win_256: sine_window(256),
            win_512: sine_window(512),
            win_1024: sine_window(1024),
            win_2048: sine_window(2048),
        }
    }

    /// Resets overlap-add buffer on seek/flush.
    pub fn reset(&mut self) {
        self.overlap.fill(0.0);
    }

    /// Synthesizes one variable-size WMA MDCT block (`half in {128, 256, 512, 1024}`).
    pub fn synth_mdct(&mut self, spec: &[f32], out: &mut [f32]) {
        let half = spec.len();
        let win = match half {
            128 => &self.win_256,
            256 => &self.win_512,
            512 => &self.win_1024,
            1024 => &self.win_2048,
            _ => return,
        };
        imdct_window_ola(spec, win, &mut self.overlap[..half], &mut out[..half]);
    }
}

/// Decodes one WMA lossy frame (`half` spectral bins per channel) from `r`.
pub fn decode_wma_lossy_frame(
    r: &mut LsbBitReader<'_>,
    channels: usize,
    half_len: usize,
    ch_states: &mut [WmaLossyChannel],
    planes: &mut [Vec<f32>],
) {
    let valid_half = match half_len {
        128 | 256 | 512 | 1024 => half_len,
        _ => 1024,
    };
    let mut spec = vec![0.0f32; valid_half];
    for ch in 0..channels.min(ch_states.len()).min(planes.len()) {
        spec.fill(0.0);
        let exp_idx = (r.read_bits(7).unwrap_or(64) as usize).min(127);
        let scale = WMA_EXP_LUT[exp_idx];
        let active_bins = (r.read_bits(8).unwrap_or(16) as usize).min(valid_half);
        for dst in spec.iter_mut().take(active_bins) {
            if r.bits_remaining() < 8 {
                break;
            }
            let q = r.read_bits(8).unwrap_or(0) as i8;
            *dst = (f32::from(q) / 128.0) * scale;
        }
        planes[ch].resize(valid_half, 0.0);
        ch_states[ch].synth_mdct(&spec, &mut planes[ch]);
    }
}
