//! Polyphase sinc resampler to `16 kHz` mono (`plan/03`, section 1).
//!
//! The resampler is a rational `L/M` polyphase filter. Output sample `n` is
//! the centered windowed-sinc estimate of the input at time `n * M / L`, so
//! the mapping from output index to source time carries no filter group
//! delay.
//!
//! The filter is a Kaiser-windowed sinc whose passband is flat to within
//! 0.1 dB up to 6 kHz and which is more than 60 dB down past the transition
//! band. What decides that shape is how long the filter is *in time*, so
//! every source gets the same 2.7 ms of it: the tap count scales with the
//! source rate (128 at 48 kHz, 256 at 96 kHz) and never with the number of
//! phases. The inner product of one phase with its window is the hot kernel
//! of the audio stage and runs as `core::arch::asm!` through
//! [`qhs_asm_kernels::vec_dot_f32`].
//!
//! A same-rate request bypasses the filter entirely.

use std::f64::consts::PI;

use qhs_asm_kernels::{
    resample::{build_kaiser_polyphase_bank, resample_polyphase_scalar},
    vec_dot_f32,
};

/// Resamples a contiguous `f32` block via `qhs-asm-kernels::resample`
/// (`32`-tap for 16 kHz ASR, `64`-tap for dubbing).
#[must_use]
pub fn resample_kaiser_block(
    input: &[f32],
    src_rate: u32,
    dst_rate: u32,
    output: &mut [f32],
) -> usize {
    if src_rate == 0 || dst_rate == 0 || input.is_empty() || output.is_empty() {
        return 0;
    }
    if src_rate == dst_rate {
        let n = input.len().min(output.len());
        output[..n].copy_from_slice(&input[..n]);
        return n;
    }
    let n_taps = if dst_rate <= TARGET_RATE { 32 } else { 64 };
    let phases = 256usize;
    let cutoff = ((f64::from(dst_rate) / f64::from(src_rate)).min(1.0)) * 0.92;
    let bank = build_kaiser_polyphase_bank(n_taps, phases, cutoff, KAISER_BETA);
    resample_polyphase_scalar(input, &bank, n_taps, phases, src_rate, dst_rate, output)
}

/// Target rate of every subtitle/ASR decoded stream, in Hz.
pub const TARGET_RATE: u32 = 16_000;
/// Target rate of every dubbing/mastering decoded stream, in Hz (`plan/08`, §2).
pub const DUB_TARGET_RATE: u32 = 48_000;
/// Maximum supported input sample rate (`384 kHz`), guarding against malformed container headers.
pub const MAX_INPUT_RATE: u32 = 384_000;
/// Maximum polyphase coefficient table size (`4M` floats = `16 MiB`) to prevent OOM on coprime rates.
const MAX_COEFF_ELEMS: usize = 4 * 1024 * 1024;

/// Kaiser window shape. `beta = 9` puts the first stopband lobe near `-90 dB`,
/// which is well below anything a subtitle pipeline can hear.
const KAISER_BETA: f64 = 9.0;

/// Fraction of the output Nyquist that is kept. `0.92` leaves a guard band so
/// the transition of a finite filter does not fold into the passband.
const ROLLOFF: f64 = 0.92;

/// Taps per phase at the reference rate of 48 kHz.
const TAPS_AT_48K: u64 = 128;
/// The reference rate of [`TAPS_AT_48K`], in Hz.
const REFERENCE_RATE: u64 = 48_000;
/// Taps are rounded up to this many, so the vector kernel never needs its
/// scalar tail.
const TAP_GRANULARITY: u64 = 32;

/// Taps per phase that give a `rate` Hz source the same filter length in
/// time as 128 taps give a 48 kHz one.
#[must_use]
fn taps_for(rate: u32) -> usize {
    let scaled = (TAPS_AT_48K * u64::from(rate) + REFERENCE_RATE / 2) / REFERENCE_RATE;
    let whole = scaled.div_ceil(TAP_GRANULARITY) * TAP_GRANULARITY;
    usize::try_from(whole.max(TAP_GRANULARITY)).unwrap_or(usize::MAX)
}

/// A streaming resampler from any source rate to [`TARGET_RATE`].
///
/// Output sample `n` corresponds to input time `n * input_rate / TARGET_RATE`
/// seconds, so timestamps do not drift.
pub struct Resampler {
    inner: Inner,
}

enum Inner {
    /// Same rate in or no usable rate: copy through untouched.
    Identity,
    Poly(Poly),
}

struct Poly {
    /// Interpolation factor `L = TARGET_RATE / gcd`.
    up: usize,
    /// Decimation factor `M = input_rate / gcd`.
    down: usize,
    /// Taps per phase; see [`taps_for`].
    taps: usize,
    /// Flattened `up * taps` coefficients, phase-major.
    coeffs: Vec<f32>,
    /// Input samples starting at absolute index `buf_start`. The tail may
    /// hold zero padding that stands in for the silence after the stream.
    buf: Vec<f32>,
    /// Samples at the front of `buf` that every output has read that ever
    /// will. They are dropped together, once enough have piled up
    /// ([`Poly::COMPACT_AT`]), instead of moved for every output sample.
    consumed: usize,
    /// Absolute index of `buf[0]`.
    buf_start: i64,
    /// Number of real input samples, the end of the unpadded stream.
    input_len: i64,
    /// Index of the next output sample.
    next_out: i64,
    /// Set once `flush()` has been called so repeated flushes or post-flush writes are safe no-ops.
    finished: bool,
}

impl Resampler {
    /// Builds a resampler from `input_rate` Hz to [`TARGET_RATE`] Hz, returning an error
    /// if `input_rate > MAX_INPUT_RATE` or the polyphase filter table would exceed [`MAX_COEFF_ELEMS`].
    ///
    /// A source rate of `0` is not a rate; it is treated as a copy.
    pub fn try_new(input_rate: u32) -> std::result::Result<Self, String> {
        Self::try_new_with_target(input_rate, TARGET_RATE)
    }

    /// Builds a resampler from `input_rate` Hz to `target_rate` Hz with the `>384 kHz`
    /// and [`MAX_COEFF_ELEMS`] OOM guard.
    pub fn try_new_with_target(
        input_rate: u32,
        target_rate: u32,
    ) -> std::result::Result<Self, String> {
        if input_rate == 0 || target_rate == 0 || input_rate == target_rate {
            return Ok(Self {
                inner: Inner::Identity,
            });
        }
        if input_rate > MAX_INPUT_RATE {
            return Err(format!(
                "unsupported sample rate {input_rate} Hz (exceeds {MAX_INPUT_RATE} Hz limit)"
            ));
        }
        let g = gcd(input_rate, target_rate);
        let up = (target_rate / g) as usize;
        let down = (input_rate / g) as usize;
        let taps = taps_for(input_rate);
        let table_elems = up.saturating_mul(taps);
        if table_elems > MAX_COEFF_ELEMS {
            return Err(format!(
                "resampler filter table for {input_rate}->{target_rate} Hz ({up}x{taps} taps) exceeds safety cap"
            ));
        }
        Ok(Self {
            inner: Inner::Poly(Poly {
                up,
                down,
                taps,
                coeffs: design(up, down, taps),
                buf: Vec::new(),
                consumed: 0,
                buf_start: 0,
                input_len: 0,
                next_out: 0,
                finished: false,
            }),
        })
    }

    /// Builds a resampler from `input_rate` Hz to [`TARGET_RATE`] Hz.
    ///
    /// Panics if `input_rate` violates [`Resampler::try_new`] bounds.
    #[must_use]
    pub fn new(input_rate: u32) -> Self {
        Self::try_new(input_rate).expect("invalid resampler input rate")
    }

    /// The output rate, always [`TARGET_RATE`].
    #[must_use]
    pub const fn output_rate() -> u32 {
        TARGET_RATE
    }

    /// Replaces `out` with the samples produced from `input`.
    ///
    /// `out` is cleared first, so the caller can reuse one buffer per packet.
    /// A call may produce nothing while the filter waits for look-ahead; the
    /// samples still owed come out of [`flush`](Resampler::flush).
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        match &mut self.inner {
            Inner::Identity => out.extend_from_slice(input),
            Inner::Poly(poly) => {
                if poly.finished {
                    return;
                }
                poly.buf.extend_from_slice(input);
                poly.input_len += input.len() as i64;
                poly.drain(out);
            }
        }
    }

    /// Replaces `out` with every remaining output whose center still falls
    /// inside the input.
    ///
    /// Taps that reach past the input read silence. Call this once, after the
    /// last [`process`](Resampler::process). It has the same contract as
    /// [`process`](Resampler::process): `out` holds only this call's samples.
    pub fn flush(&mut self, out: &mut Vec<f32>) {
        out.clear();
        if let Inner::Poly(poly) = &mut self.inner {
            if poly.finished {
                return;
            }
            poly.finished = true;
            // Stand in for the silence after the stream, so the last outputs
            // read a whole window without special cases.
            poly.buf.resize(poly.buf.len() + poly.taps, 0.0);
            poly.drain(out);
        }
    }
}

impl Poly {
    /// Spent samples are dropped from the front of the buffer together once
    /// this many have piled up: one short move every so often, where moving
    /// them one output at a time would move the whole window for each of the
    /// 144 million outputs of a film.
    const COMPACT_AT: usize = 8_192;

    /// Produces every output whose fractional center still lies inside the
    /// real input, as long as the whole filter window is available.
    ///
    /// The center of each output follows from the last by two additions. A
    /// division for every output costs more than the product it places.
    fn drain(&mut self, out: &mut Vec<f32>) {
        let up = self.up as i64;
        let down = self.down as i64;
        let taps = self.taps;
        let half = (taps / 2) as i64;
        // The center of output `n` is input time `n * down / up`, kept as a
        // whole number `whole` of input samples and a `phase` past them. The
        // next center is `down` input samples on: `step` whole samples, and
        // `carry` past them, which makes one more whole sample once it
        // reaches `up`.
        let (step, carry) = (down / up, down % up);
        let limit = self.input_len * up;
        let mut center = self.next_out * down;
        let mut whole = center / up;
        let mut phase = center % up;
        while center < limit {
            let start = whole - half;
            let end = start + taps as i64 - 1;
            // The window runs `[start, end]`. Samples it may read lie in
            // `[buf_start, buf_start + buf.len())`; before the stream they
            // are implicitly zero.
            if end >= self.buf_start + self.buf.len() as i64 {
                break;
            }
            // Samples before the window are spent. The window is read where
            // it lies; they are counted, and not moved.
            let mut first = start - self.buf_start - self.consumed as i64;
            if first > 0 {
                self.consumed += first as usize;
                first = 0;
            }

            let index = phase as usize;
            let row = &self.coeffs[index * taps..(index + 1) * taps];
            out.push(if first == 0 {
                // The whole window is real input.
                let from = self.consumed;
                vec_dot_f32(row, &self.buf[from..from + taps])
            } else {
                // The stream begins inside the window: zero-padded. This
                // only ever happens in the first half-window of a stream,
                // where nothing has been consumed yet.
                let mut window = vec![0.0f32; taps];
                window[(self.buf_start - start) as usize..]
                    .copy_from_slice(&self.buf[..(end - self.buf_start + 1) as usize]);
                vec_dot_f32(row, &window)
            });
            self.next_out += 1;
            center += down;
            whole += step;
            phase += carry;
            if phase >= up {
                phase -= up;
                whole += 1;
            }
        }
        self.compact();
    }

    /// Drops the spent samples from the buffer, once enough have piled up.
    fn compact(&mut self) {
        if self.consumed >= Self::COMPACT_AT {
            self.buf.drain(..self.consumed);
            self.buf_start += self.consumed as i64;
            self.consumed = 0;
        }
    }
}

/// Designs the polyphase prototype: a Kaiser-windowed sinc, cutoff at
/// `ROLLOFF * min(fin, fout) / 2`, DC-normalized per phase.
fn design(up: usize, down: usize, taps: usize) -> Vec<f32> {
    let half = (taps as f64 - 1.0) / 2.0;
    // Cutoff in cycles per *input* sample. When decimating, the output
    // Nyquist is `fout / 2 = fin * up / (2 * down)`; when interpolating the
    // input Nyquist is the limit.
    let fc = 0.5 * (up as f64 / down.max(1) as f64).min(1.0) * ROLLOFF;
    let i0_beta = bessel_i0(KAISER_BETA);
    let mut coeffs = vec![0.0f32; up * taps];
    for phase in 0..up {
        // How far this phase's center sits past a whole input sample.
        let frac = phase as f64 / up as f64;
        let row = &mut coeffs[phase * taps..(phase + 1) * taps];
        for (t, slot) in row.iter_mut().enumerate() {
            // Distance from the fractional center to tap `t`, in input samples.
            let d = half + frac - t as f64;
            let sinc = if d.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * d).sin() / (PI * d)
            };
            let x = d / half;
            let window = if x.abs() >= 1.0 {
                0.0
            } else {
                bessel_i0(KAISER_BETA * (1.0 - x * x).sqrt()) / i0_beta
            };
            *slot = (sinc * window) as f32;
        }
        // Normalize the phase to unity DC gain so a constant input stays a
        // constant output (the phases do not sum to the same value otherwise).
        let sum: f64 = row.iter().map(|&c| f64::from(c)).sum();
        if sum.abs() > 1e-12 {
            for c in row.iter_mut() {
                *c = (f64::from(*c) / sum) as f32;
            }
        }
    }
    coeffs
}

/// Modified Bessel function of the first kind, order zero, by power series.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..40u32 {
        term *= (x / 2.0) * (x / 2.0) / f64::from(k * k);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Greatest common divisor of two rates.
fn gcd(a: u32, b: u32) -> u32 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Peak of the `k`-cycle-per-buffer sine after resampling, as a rough
    /// passband / stopband probe.
    fn sine_peak(rate: u32, freq: f64, n: usize) -> Vec<f32> {
        let mut r = Resampler::new(rate);
        let mut src = vec![0.0f32; n];
        for (i, s) in src.iter_mut().enumerate() {
            *s = (2.0 * PI * freq * i as f64 / f64::from(rate)).sin() as f32;
        }
        let mut out = Vec::new();
        // Feed in 480-sample packets like a decoder would.
        for chunk in src.chunks(480) {
            let mut part = Vec::new();
            r.process(chunk, &mut part);
            out.extend_from_slice(&part);
        }
        let mut part = Vec::new();
        r.flush(&mut part);
        out.extend_from_slice(&part);
        out
    }

    fn peak_of(signal: &[f32]) -> f32 {
        signal.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
    }

    /// Amplitude of a pure tone after resampling, measured in steady state.
    ///
    /// A signal that starts and stops abruptly is a step at both ends, and a
    /// bandlimited step overshoots by design, so the edges are left out. The
    /// amplitude is taken from the RMS over half a second: the largest
    /// *sample* of a tone is not its amplitude unless a sample happens to
    /// land on a crest, and an RMS over a fraction of a period is not either.
    fn amplitude(rate: u32, freq: f64) -> f32 {
        assert!(freq >= 100.0, "half a second must hold many periods");
        let n = (rate / 2) as usize;
        let mut src = vec![0.0f32; n];
        for (i, sample) in src.iter_mut().enumerate() {
            *sample = (2.0 * PI * freq * i as f64 / f64::from(rate)).sin() as f32;
        }
        let mut r = Resampler::new(rate);
        let mut out = Vec::new();
        for chunk in src.chunks(480) {
            let mut part = Vec::new();
            r.process(chunk, &mut part);
            out.extend_from_slice(&part);
        }
        let mut tail = Vec::new();
        r.flush(&mut tail);
        out.extend_from_slice(&tail);
        let body = &out[256..out.len() - 256];
        let energy: f64 = body.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        (2.0 * energy / body.len() as f64).sqrt() as f32
    }

    #[test]
    fn same_rate_is_a_passthrough() {
        let mut r = Resampler::new(16_000);
        let src: Vec<f32> = (0..100).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut out = Vec::new();
        r.process(&src, &mut out);
        let mut tail = Vec::new();
        r.flush(&mut tail);
        assert!(tail.is_empty(), "identity has nothing left to flush");
        assert_eq!(out.len(), src.len());
        assert_eq!(out, src);
    }

    #[test]
    fn flush_replaces_its_output_like_process_does() {
        // A caller that reuses one buffer must never see a packet twice.
        let mut r = Resampler::new(48_000);
        let src = vec![0.25f32; 4_800];
        let mut out = vec![9.0; 3];
        r.process(&src, &mut out);
        let produced = out.len();
        assert!(
            produced > 1_500 && produced < 1_600,
            "most samples arrive during process, the last few wait for look-ahead"
        );
        r.flush(&mut out);
        assert_eq!(
            out.len(),
            1_600 - produced,
            "flush holds only what was owed"
        );
        // The stale sentinel is gone, no earlier packet was written twice,
        // and every sample is a real one from the end of this signal.
        assert!(out.iter().all(|&x| (0.0..=0.5).contains(&x)), "{out:?}");
        assert_ne!(out[0], 9.0);
        assert_eq!(out.len(), 21, "only the last look-ahead's worth");
    }

    #[test]
    fn output_rate_is_always_16k() {
        assert_eq!(Resampler::output_rate(), 16_000);
        assert_eq!(Resampler::output_rate(), TARGET_RATE);
    }

    #[test]
    fn length_is_input_times_rate_ratio() {
        // 48 kHz -> 16 kHz is exactly 1/3.
        let out = sine_peak(48_000, 440.0, 4_800);
        assert_eq!(out.len(), 1_600, "48000/16000 must be an exact 3:1");

        // 44.1 kHz -> 16 kHz is 160/441.
        let out = sine_peak(44_100, 440.0, 4_410);
        let expected = (4_410u64 * 160).div_ceil(441);
        assert!(
            (out.len() as i64 - expected as i64).abs() <= 1,
            "len {} vs expected {expected}",
            out.len()
        );
    }

    #[test]
    fn a_passband_tone_keeps_its_amplitude_and_period() {
        // 440 Hz is far inside every passband used here.
        let out = sine_peak(48_000, 440.0, 4_800);
        let level = amplitude(48_000, 440.0);
        assert!(
            (level - 1.0).abs() < 0.01,
            "440 Hz level {level} should stay near 1.0"
        );
        // Zero crossings of a 440 Hz tone at 16 kHz: 2 * 440 / 16000 per sample.
        let crossings = out.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        let expected = (out.len() as f64 * 440.0 / 16_000.0).round() as i64;
        assert!(
            (crossings as i64 - expected).abs() <= 2,
            "rising crossings {crossings} vs {expected}"
        );
    }

    #[test]
    fn a_tone_above_the_output_nyquist_is_rejected() {
        // 12 kHz at 48 kHz would fold to 4 kHz at 16 kHz if the filter leaked.
        // The design puts it about 99 dB down; hold the filter to -60 dB.
        let level = amplitude(48_000, 12_000.0);
        assert!(level < 1e-3, "12 kHz leaks through at {level}");

        // 9 kHz is just past the output Nyquist of 8 kHz.
        let level = amplitude(48_000, 9_000.0);
        assert!(level < 1e-3, "9 kHz leaks through at {level}");

        // And from 96 kHz, where the decimation is 6:1, and from 44.1 kHz,
        // whose 160 phases must each be as sharp as the single 48 kHz one.
        for rate in [96_000u32, 44_100] {
            let level = amplitude(rate, 12_000.0);
            assert!(
                level < 1e-3,
                "12 kHz from {rate} Hz leaks through at {level}"
            );
        }
    }

    #[test]
    fn the_passband_is_flat_where_speech_lives() {
        for freq in [100.0, 440.0, 1_000.0, 3_400.0, 4_000.0, 6_000.0] {
            for rate in [48_000u32, 44_100, 22_050, 96_000] {
                let level = amplitude(rate, freq);
                assert!(
                    (level - 1.0).abs() < 0.02,
                    "{freq} Hz from {rate} Hz came out at {level}"
                );
            }
        }
    }

    #[test]
    fn an_abrupt_edge_rings_like_a_bandlimited_step() {
        // The filter is centred: output `n` is the input at `n * M / L`.
        // A step therefore comes out symmetric, overshooting equally on
        // both sides, and the stream ends exactly one output period past
        // the last input sample's centre.
        // 128 taps at 48 kHz: the window reaches 64 samples either side.
        let mut r = Resampler::new(48_000);
        let mut out = Vec::new();
        r.process(&vec![0.5f32; 4_800], &mut out);
        let produced = out.len();
        let mut tail = Vec::new();
        r.flush(&mut tail);
        out.extend_from_slice(&tail);
        assert_eq!(out.len(), 1_600);
        // The last output whose whole window had arrived is centred on input
        // 4734; the 21 after it need the flush.
        assert_eq!(produced, 1_579);
        assert_eq!(tail.len(), 21);
        // Head and tail are mirror images: output `n` pairs with `1600 - n`.
        for n in 1..=12 {
            let (head, tail) = (out[n], out[1_600 - n]);
            assert!((head - tail).abs() < 1e-6, "n={n}: head {head} tail {tail}");
        }
        // Half the filter sees the signal at the very first sample.
        assert!((out[0] - 0.25).abs() < 1e-4, "first sample {}", out[0]);
        // The classic bandlimited-step overshoot: near 9%, never a spike.
        let overshoot = peak_of(&out[..64]) / 0.5 - 1.0;
        assert!((overshoot - 0.09).abs() < 0.01, "overshoot {overshoot}");
    }

    #[test]
    fn eight_khz_upsamples_without_imaging() {
        // 1 kHz at 8 kHz, upsampled to 16 kHz: the image at 7 kHz must be gone.
        // An 8 kHz source has nothing above 4 kHz, so the image of 1 kHz at
        // 7 kHz must come out of the filter at nothing.
        let level = amplitude(8_000, 1_000.0);
        assert!(
            (level - 1.0).abs() < 0.02,
            "1 kHz upsampled level {level} should stay near 1.0"
        );
    }

    #[test]
    fn forty_four_point_one_resamples_with_the_right_period() {
        let out = sine_peak(44_100, 1_000.0, 4_410);
        let level = amplitude(44_100, 1_000.0);
        assert!(
            (level - 1.0).abs() < 0.02,
            "1 kHz from 44.1 kHz level {level}"
        );
        let crossings = out.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        let expected = (out.len() as f64 * 1_000.0 / 16_000.0).round() as i64;
        assert!(
            (crossings as i64 - expected).abs() <= 2,
            "crossings {crossings} vs {expected}"
        );
    }

    #[test]
    fn a_constant_input_stays_constant() {
        let mut r = Resampler::new(48_000);
        let src = vec![0.5f32; 9_600];
        let mut out = Vec::new();
        r.process(&src, &mut out);
        let produced = out.len();
        let mut tail = Vec::new();
        r.flush(&mut tail);
        out.extend_from_slice(&tail);
        assert_eq!(out.len(), 3_200, "9600 in, 3200 out, nothing repeated");
        assert_eq!(produced + tail.len(), 3_200);
        // The first and last `taps` outputs ramp through the zero padding.
        let guard = 128;
        let body = &out[guard..out.len() - guard];
        let mean = body.iter().sum::<f32>() / body.len() as f32;
        let dev = body.iter().fold(0.0f32, |m, &x| m.max((x - mean).abs()));
        assert!(
            (mean - 0.5).abs() < 0.01 && dev < 0.05,
            "mean {mean} deviation {dev}"
        );
    }

    #[test]
    fn flushing_after_a_short_packet_still_fills_the_ratio() {
        let mut r = Resampler::new(48_000);
        let mut out = Vec::new();
        r.process(&[0.25, -0.25, 0.5], &mut out);
        let after_process = out.len();
        r.flush(&mut out);
        assert_eq!(out.len(), 1, "3 samples at 48 kHz are exactly 1 at 16 kHz");
        assert_eq!(after_process, 0, "the single output needs the flush");
    }

    #[test]
    fn twenty_two_point_five_resamples() {
        let out = sine_peak(22_050, 440.0, 2_205);
        assert!(out.len() > 1_400, "{} outputs", out.len());
        let expected = (2_205u64 * 320).div_ceil(441);
        assert!((out.len() as i64 - expected as i64).abs() <= 1);
    }

    #[test]
    fn ninety_six_khz_resamples() {
        let out = sine_peak(96_000, 440.0, 9_600);
        assert_eq!(out.len(), 1_600);
    }

    #[test]
    fn packet_boundaries_do_not_change_the_result() {
        let mut src = vec![0.0f32; 2_000];
        for (i, s) in src.iter_mut().enumerate() {
            *s = (2.0 * PI * 440.0 * i as f64 / 48_000.0).sin() as f32;
        }
        let mut whole = Resampler::new(48_000);
        let mut a = Vec::new();
        whole.process(&src, &mut a);
        let mut tail = Vec::new();
        whole.flush(&mut tail);
        a.extend_from_slice(&tail);

        let mut chunked = Resampler::new(48_000);
        let mut b = Vec::new();
        for chunk in src.chunks(7) {
            let mut part = Vec::new();
            chunked.process(chunk, &mut part);
            b.extend_from_slice(&part);
        }
        let mut part = Vec::new();
        chunked.flush(&mut part);
        b.extend_from_slice(&part);

        assert_eq!(a.len(), b.len());
        let max_diff = a
            .iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            max_diff < 1e-5,
            "packet split changed the output by {max_diff}"
        );
    }

    #[test]
    fn every_source_gets_the_same_filter_length_in_time() {
        // 128 taps at 48 kHz, rounded out to whole vectors.
        assert_eq!(taps_for(48_000), 128);
        assert_eq!(taps_for(44_100), 128);
        // Twice the rate needs twice the taps for the same transition width.
        assert_eq!(taps_for(96_000), 256);
        assert_eq!(taps_for(88_200), 256);
        // And half the rate needs half.
        assert_eq!(taps_for(22_050), 64);
        assert_eq!(taps_for(8_000), 32);
        // Never fewer than one vector.
        assert_eq!(taps_for(1), 32);
        // Always a whole number of vectors, whatever the rate.
        for rate in [
            1u32,
            8_000,
            11_025,
            22_050,
            32_000,
            44_100,
            48_000,
            88_200,
            96_000,
            192_000,
            u32::MAX,
        ] {
            assert_eq!(taps_for(rate) % 32, 0, "{rate} Hz");
            assert!(taps_for(rate) >= 32, "{rate} Hz");
        }
    }

    #[test]
    fn gcd_reduces_the_ratio() {
        assert_eq!(gcd(48_000, 16_000), 16_000);
        assert_eq!(gcd(44_100, 16_000), 100);
        assert_eq!(gcd(16_000, 16_000), 16_000);
        assert_eq!(gcd(96_000, 16_000), 16_000);
        assert_eq!(gcd(22_050, 16_000), 50);
    }

    /// What the resampler computes, said once and plainly: output `n` is the
    /// inner product of its phase's coefficients with the `taps` input samples
    /// centred on input time `n * down / up`, where samples beyond either end
    /// of the stream are silence.
    ///
    /// It shares the coefficients and the kernel with the resampler, and
    /// nothing else: there is no buffer and no streaming in it. So it holds
    /// the streaming code to its meaning, bit for bit.
    fn reference(input: &[f32], rate: u32) -> Vec<f32> {
        let g = gcd(rate, TARGET_RATE);
        let up = (TARGET_RATE / g) as i64;
        let down = (rate / g) as i64;
        let taps = taps_for(rate);
        let coeffs = design(up as usize, down as usize, taps);
        (0..)
            .map(|n| n * down)
            .take_while(|&center| center < input.len() as i64 * up)
            .map(|center| {
                let start = center.div_euclid(up) - (taps / 2) as i64;
                let phase = center.rem_euclid(up) as usize;
                let row = &coeffs[phase * taps..(phase + 1) * taps];
                let window: Vec<f32> = (0..taps)
                    .map(|t| {
                        let index = start + t as i64;
                        usize::try_from(index)
                            .ok()
                            .and_then(|index| input.get(index).copied())
                            .unwrap_or(0.0)
                    })
                    .collect();
                vec_dot_f32(row, &window)
            })
            .collect()
    }

    /// Half a second of each kind of input at `rate` Hz.
    fn signals(rate: u32) -> Vec<(&'static str, Vec<f32>)> {
        let n = (rate as usize / 2).max(8);
        let sine = (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                ((2.0 * PI * 440.0 * t).sin() + (2.0 * PI * 3_100.0 * t).sin()) as f32 * 0.25
            })
            .collect();
        let mut state = 0x1234_5678_9abc_def0u64;
        let noise: Vec<f32> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        // One sample: the output is then the phase rows themselves, each where
        // it belongs, which shows up a shift by so much as one sample.
        let impulse: Vec<f32> = (0..n).map(|i| if i == n / 3 { 1.0 } else { 0.0 }).collect();
        vec![
            ("a sine", sine),
            ("noise", noise),
            ("an impulse", impulse),
            ("five samples", vec![0.25, -0.5, 0.75, -1.0, 0.5]),
            ("nothing", Vec::new()),
        ]
    }

    /// Resamples `input` in packets of `packet` samples, and returns the whole
    /// output and how much of it `process` had given before the flush.
    fn resample(input: &[f32], rate: u32, packet: usize) -> (Vec<f32>, usize) {
        let mut resampler = Resampler::new(rate);
        let mut out = Vec::new();
        let mut part = Vec::new();
        for chunk in input.chunks(packet) {
            resampler.process(chunk, &mut part);
            out.extend_from_slice(&part);
        }
        let before_flush = out.len();
        resampler.flush(&mut part);
        out.extend_from_slice(&part);
        (out, before_flush)
    }

    /// Fails with the first sample that is not the same bits, or with the
    /// lengths if those differ.
    #[track_caller]
    fn assert_same(actual: &[f32], expected: &[f32], what: &str) {
        let difference = if actual.len() != expected.len() {
            Some(format!(
                "{} outputs against {}",
                actual.len(),
                expected.len()
            ))
        } else {
            actual
                .iter()
                .zip(expected)
                .position(|(x, y)| x.to_bits() != y.to_bits())
                .map(|at| format!("output {at} is {:?}, not {:?}", actual[at], expected[at]))
        };
        assert!(
            difference.is_none(),
            "{what}: {}",
            difference.unwrap_or_default()
        );
    }

    #[test]
    fn every_output_is_its_phase_dot_product_with_its_window() {
        for rate in [
            4_000u32, 8_000, 11_025, 22_050, 24_000, 44_100, 48_000, 96_000, 192_000,
        ] {
            for (name, signal) in signals(rate) {
                let expected = reference(&signal, rate);
                for packet in [1usize, 7, 480, 1_024, 4_096, usize::MAX] {
                    let (out, before_flush) = resample(&signal, rate, packet);
                    // Bit for bit, whichever way the input is cut up.
                    assert_same(
                        &out,
                        &expected,
                        &format!("{name} at {rate} Hz in packets of {packet}"),
                    );
                    // What `process` gave before the flush is the front of it:
                    // the flush adds the end, and nothing else.
                    assert_same(
                        &out[..before_flush],
                        &expected[..before_flush],
                        &format!("{name} at {rate} Hz in packets of {packet}, before the flush"),
                    );
                }
            }
        }
    }

    #[test]
    fn the_buffered_input_stays_a_window_however_long_the_stream() {
        // A minute in packets of seven samples. Were the spent samples never
        // dropped, the buffer would hold the whole minute by the end.
        let mut resampler = Resampler::new(48_000);
        let (mut out, mut held) = (Vec::new(), 0usize);
        for _ in 0..60 * 16_000 / 7 {
            resampler.process(&[0.1; 7], &mut out);
            let Inner::Poly(poly) = &resampler.inner else {
                unreachable!("48 kHz is resampled")
            };
            held = held.max(poly.buf.len());
        }
        let Inner::Poly(poly) = &resampler.inner else {
            unreachable!("48 kHz is resampled")
        };
        // The window, and at most the spent samples waiting to be dropped.
        assert!(
            held <= Poly::COMPACT_AT + poly.taps + 64,
            "the buffer held {held} samples where the window is {}",
            poly.taps
        );
    }

    #[test]
    fn rejects_excessive_and_coprime_oom_sample_rates() {
        assert!(Resampler::try_new(384_000).is_ok());
        assert!(Resampler::try_new(384_001).is_err());
        assert!(Resampler::try_new(u32::MAX).is_err());
        // Coprime rate with 16_000 that would exceed MAX_COEFF_ELEMS (16_000 * 1024 = 16M > 4M)
        assert!(Resampler::try_new(383_999).is_err());
    }

    #[test]
    fn upsampling_preserves_3khz_speech_passband() {
        for rate in [8_000u32, 11_025, 12_000] {
            let n = rate as usize;
            let input: Vec<f32> = (0..n)
                .map(|i| (2.0 * PI * 3_000.0 * i as f64 / f64::from(rate)).sin() as f32)
                .collect();
            let mut r = Resampler::new(rate);
            let mut out = Vec::new();
            let mut tail = Vec::new();
            r.process(&input, &mut out);
            r.flush(&mut tail);
            out.extend(tail);
            // Skip edge transients (200 ms) and check RMS is near 1/sqrt(2) = 0.707
            let mid = &out[3_200..out.len() - 3_200];
            let rms = (mid
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                / mid.len() as f64)
                .sqrt();
            assert!(
                (rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.03,
                "rate {rate} Hz 3kHz RMS={rms}"
            );
        }
    }

    #[test]
    fn flush_is_idempotent_and_process_after_flush_is_noop() {
        let mut r = Resampler::new(48_000);
        let mut out = Vec::new();
        r.process(&[0.5; 480], &mut out);
        r.flush(&mut out);
        assert!(!out.is_empty());
        r.flush(&mut out);
        assert!(out.is_empty(), "second flush must be a no-op");
        r.process(&[0.5; 480], &mut out);
        assert!(out.is_empty(), "process after flush must be a no-op");
    }
}
