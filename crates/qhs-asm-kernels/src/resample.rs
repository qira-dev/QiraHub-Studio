//! 32-tap (ASR 16 kHz) and 64-tap (dubbing 44.1/48/96 kHz) Kaiser polyphase
//! rational resampler with `u128`/`u64` Bresenham phase stepping.

use core::f64::consts::PI;

/// Exact rational Bresenham phase accumulator for arbitrary `src_rate -> dst_rate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BresenhamPhase {
    /// Current integer sample index in input.
    pub pos: usize,
    /// Current fractional numerator in `[0, den)`.
    pub num: u64,
    /// Reduced denominator (`dst_rate / gcd`).
    pub den: u64,
    /// Integer step per output sample.
    pub step_int: usize,
    /// Fractional numerator step per output sample.
    pub step_num: u64,
}

impl BresenhamPhase {
    /// Initializes exact rational stepping from `src_rate` to `dst_rate`.
    ///
    /// # Panics
    /// Panics if `src_rate == 0` or `dst_rate == 0`.
    #[must_use]
    pub const fn new(src_rate: u32, dst_rate: u32) -> Self {
        assert!(src_rate != 0 && dst_rate != 0, "sample rates must be > 0");
        let num_u128 = src_rate as u128;
        let den_u128 = dst_rate as u128;
        let step_int = (num_u128 / den_u128) as usize;
        let step_num = (num_u128 % den_u128) as u64;
        Self {
            pos: 0,
            num: 0,
            den: dst_rate as u64,
            step_int,
            step_num,
        }
    }

    /// Advances the phase by one output sample, returning `(input_index, frac_num)`.
    #[inline]
    pub fn step(&mut self) -> (usize, u64) {
        let cur = (self.pos, self.num);
        self.pos += self.step_int;
        self.num += self.step_num;
        if self.num >= self.den {
            self.num -= self.den;
            self.pos += 1;
        }
        cur
    }
}

/// Generates a normalized `phases x n_taps` Kaiser polyphase filter bank.
#[must_use]
pub fn build_kaiser_polyphase_bank(
    n_taps: usize,
    phases: usize,
    cutoff: f64,
    beta: f64,
) -> Vec<f32> {
    fn bessel_i0(x: f64) -> f64 {
        let mut sum = 1.0;
        let mut term = 1.0;
        let y = (x * 0.5) * (x * 0.5);
        for k in 1..32 {
            term *= y / (f64::from(k) * f64::from(k));
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        sum
    }

    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let half_taps = (n_taps as f64) * 0.5;
    let mut bank = vec![0.0f32; phases * n_taps];

    for p in 0..phases {
        let frac = (p as f64) / (phases as f64);
        let row = &mut bank[p * n_taps..(p + 1) * n_taps];
        let mut sum = 0.0f64;
        for t in 0..n_taps {
            let x = (t as f64) - half_taps + 1.0 - frac;
            let sinc = if x.abs() < 1e-12 {
                cutoff
            } else {
                (PI * cutoff * x).sin() / (PI * x)
            };
            let norm_x = x / half_taps;
            let win = if norm_x.abs() >= 1.0 {
                0.0
            } else {
                bessel_i0(beta * (1.0 - norm_x * norm_x).sqrt()) * inv_i0_beta
            };
            let w = sinc * win;
            row[t] = w as f32;
            sum += w;
        }
        if sum.abs() > 1e-12 {
            let inv = (1.0 / sum) as f32;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
    bank
}

/// Polyphase rational resampler (scalar oracle).
///
/// * `input`: input PCM samples (with at least `n_taps` valid tail padding or clamped at ends)
/// * `taps`: `phases * n_taps` polyphase filter bank
/// * `n_taps`: `32` (ASR 16 kHz) or `64` (dubbing 44.1/48/96 kHz)
/// * `phases`: number of polyphase phases (e.g. `256`)
/// * `src_rate` / `dst_rate`: rational sample rate pair
/// * `output`: destination buffer; returns number of output samples written.
pub fn resample_polyphase_scalar(
    input: &[f32],
    taps: &[f32],
    n_taps: usize,
    phases: usize,
    src_rate: u32,
    dst_rate: u32,
    output: &mut [f32],
) -> usize {
    if input.len() < n_taps || output.is_empty() || phases == 0 {
        return 0;
    }
    assert!(taps.len() >= phases * n_taps);
    let max_pos = input.len() - n_taps;
    let mut phase = BresenhamPhase::new(src_rate, dst_rate);
    let mut written = 0;

    while written < output.len() {
        let (pos, num) = phase.step();
        if pos > max_pos {
            break;
        }
        let p_idx = ((u128::from(num) * phases as u128) / u128::from(phase.den)) as usize;
        let p_idx = p_idx.min(phases - 1);
        let row = &taps[p_idx * n_taps..(p_idx + 1) * n_taps];
        let win = &input[pos..pos + n_taps];

        let mut acc = 0.0f32;
        for i in 0..n_taps {
            acc += row[i] * win[i];
        }
        output[written] = acc;
        written += 1;
    }
    written
}
