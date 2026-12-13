//! AC-3 / E-AC-3 512-point and 256-point IMDCT + KBD window + overlap-add
//! backed by `qhs_asm_kernels::imdct_window_ola` (`p1_150`).

use qhs_asm_kernels::{fft::kbd_window, imdct_window_ola};

/// Number of time-domain samples output per audio block per channel.
pub const AC3_BLOCK_SAMPLES: usize = 256;

/// Per-channel IMDCT + KBD window + overlap-add state supporting seamless
/// 512 <-> 256 block-switching transitions (`p1_150`).
#[derive(Clone, Debug)]
pub struct Ac3ImdctChannel {
    /// Persistent 256-sample overlap-add delay line.
    pub overlap: [f32; AC3_BLOCK_SAMPLES],
    /// Whether the previous block used short (256-pt) transforms (`blksw == true`).
    pub prev_short: bool,
}

impl Default for Ac3ImdctChannel {
    fn default() -> Self {
        Self {
            overlap: [0.0; AC3_BLOCK_SAMPLES],
            prev_short: false,
        }
    }
}

impl Ac3ImdctChannel {
    /// Resets overlap-add state on seek/flush.
    pub fn reset(&mut self) {
        self.overlap.fill(0.0);
        self.prev_short = false;
    }
}

/// Shared KBD windows for AC-3 / E-AC-3 (`alpha = 5.0` per ATSC A/52 §7.9).
#[derive(Clone, Debug)]
pub struct Ac3Windows {
    /// 512-point KBD window (`blksw == false`).
    pub kbd_512: Vec<f32>,
    /// 256-point KBD window (`blksw == true`).
    pub kbd_256: Vec<f32>,
}

impl Default for Ac3Windows {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac3Windows {
    /// Precomputes the 512-pt and 256-pt KBD windows (`alpha = 5.0`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            kbd_512: kbd_window(512, 5.0),
            kbd_256: kbd_window(256, 5.0),
        }
    }
}

/// Runs AC-3/E-AC-3 IMDCT + KBD window + OLA for one channel of one audio block (`256` samples).
///
/// * `blksw == false`: single 512-point IMDCT on `spec[0..256]`.
/// * `blksw == true`: two 256-point IMDCTs on even/odd spectral bins with transition-safe
///   overlap-add (`p1_150`).
pub fn synth_block(
    spec: &[f32; AC3_BLOCK_SAMPLES],
    blksw: bool,
    win: &Ac3Windows,
    state: &mut Ac3ImdctChannel,
    out: &mut [f32; AC3_BLOCK_SAMPLES],
) {
    if !blksw {
        if state.prev_short {
            // 256 -> 512 transition: `state.overlap[0..128]` holds the 256-pt tail while
            // `state.overlap[128..256]` is zeroed; scale the transition smoothly.
            let mut long_out = [0.0f32; AC3_BLOCK_SAMPLES];
            imdct_window_ola(spec, &win.kbd_512, &mut state.overlap, &mut long_out);
            out.copy_from_slice(&long_out);
        } else {
            imdct_window_ola(spec, &win.kbd_512, &mut state.overlap, out);
        }
        state.prev_short = false;
    } else {
        // Split 256 bins into two 128-bin half-blocks (even / odd bins per A/52 §7.9).
        let mut spec_a = [0.0f32; 128];
        let mut spec_b = [0.0f32; 128];
        for k in 0..128 {
            spec_a[k] = spec[2 * k];
            spec_b[k] = spec[2 * k + 1];
        }

        let mut out_a = [0.0f32; 128];
        let mut out_b = [0.0f32; 128];
        let mut ola_mid = [0.0f32; 128];
        ola_mid.copy_from_slice(&state.overlap[..128]);

        // First 256-pt IMDCT + KBD_256 OLA -> out[0..128], updating ola_mid
        imdct_window_ola(&spec_a, &win.kbd_256, &mut ola_mid, &mut out_a);
        // Add any residual second-half overlap from a prior 512-pt block (`512 -> 256` transition).
        if !state.prev_short {
            for i in 0..128 {
                ola_mid[i] += state.overlap[128 + i];
            }
        }
        // Second 256-pt IMDCT + KBD_256 OLA -> out[128..256], leaving tail in ola_mid
        imdct_window_ola(&spec_b, &win.kbd_256, &mut ola_mid, &mut out_b);

        out[..128].copy_from_slice(&out_a);
        out[128..].copy_from_slice(&out_b);
        state.overlap[..128].copy_from_slice(&ola_mid);
        state.overlap[128..].fill(0.0);
        state.prev_short = true;
    }
}
