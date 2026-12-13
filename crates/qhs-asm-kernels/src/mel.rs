//! A 512-point radix-2 FFT, a 400-sample Hann window, and a triangular mel
//! filterbank (`plan/02`, section 3.3).

use std::f64::consts::PI;

/// Number of FFT points (`plan/02`: 512-point real-to-complex, hop 160).
pub const FFT_N: usize = 512;
/// Whisper window length.
pub const WIN_N: usize = 400;
/// Spectral bins of a real 512-point FFT.
pub const N_BINS: usize = FFT_N / 2 + 1;

/// Precomputed bit-reversal and twiddles for a 512-point DIT FFT.
pub struct Fft512 {
    pub(crate) bitrev: [u16; FFT_N],
    pub(crate) tw_re: [f32; FFT_N / 2],
    pub(crate) tw_im: [f32; FFT_N / 2],
}

impl Fft512 {
    /// Builds the tables. Twiddles are computed in `f64` and rounded to `f32`.
    #[must_use]
    pub fn new() -> Self {
        let mut bitrev = [0u16; FFT_N];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut r = 0u16;
            let mut x = i;
            for _ in 0..9 {
                r = (r << 1) | (x & 1) as u16;
                x >>= 1;
            }
            *slot = r;
        }
        let mut tw_re = [0f32; FFT_N / 2];
        let mut tw_im = [0f32; FFT_N / 2];
        for (j, (re, im)) in tw_re.iter_mut().zip(tw_im.iter_mut()).enumerate() {
            let ang = -2.0 * PI * j as f64 / FFT_N as f64;
            *re = ang.cos() as f32;
            *im = ang.sin() as f32;
        }
        Self {
            bitrev,
            tw_re,
            tw_im,
        }
    }

    /// In-place radix-2 DIT FFT of a 512-point real signal (zero imaginary).
    ///
    /// `re`/`im` receive the full 512 complex outputs; for real input the
    /// upper half is the conjugate of the lower.
    pub fn fft(&self, input: &[f32], re: &mut [f32], im: &mut [f32]) {
        assert!(input.len() >= FFT_N && re.len() >= FFT_N && im.len() >= FFT_N);
        for i in 0..FFT_N {
            re[i] = input[self.bitrev[i] as usize];
            im[i] = 0.0;
        }
        let mut len = 2usize;
        while len <= FFT_N {
            let half = len / 2;
            let step = FFT_N / len;
            for start in (0..FFT_N).step_by(len) {
                for j in 0..half {
                    let even = start + j;
                    let odd = even + half;
                    let t = j * step;
                    let tr = re[odd] * self.tw_re[t] - im[odd] * self.tw_im[t];
                    let ti = re[odd] * self.tw_im[t] + im[odd] * self.tw_re[t];
                    re[odd] = re[even] - tr;
                    im[odd] = im[even] - ti;
                    re[even] += tr;
                    im[even] += ti;
                }
            }
            len *= 2;
        }
    }
}

impl Default for Fft512 {
    fn default() -> Self {
        Self::new()
    }
}

/// Applies a periodic Hann window of length 400 and zero-pads to 512.
#[must_use]
pub fn hann_400_into_512(input: &[f32]) -> [f32; FFT_N] {
    let mut out = [0.0f32; FFT_N];
    let n = WIN_N.min(input.len());
    for i in 0..n {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / WIN_N as f64).cos());
        out[i] = input[i] * w as f32;
    }
    out
}

/// Triangular mel filterbank (Whisper / HTK mel scale: `1127 · ln(1 + f/700)`).
pub struct MelFilterbank {
    /// Number of mel channels (80 or 128).
    pub n_mel: usize,
    /// Number of spectral bins (`FFT_N / 2 + 1`).
    pub n_bins: usize,
    /// First spectral bin of each channel.
    pub start: Vec<u32>,
    /// Number of bins in each channel.
    pub len: Vec<u32>,
    /// Concatenated triangle weights.
    pub weight: Vec<f32>,
}

impl MelFilterbank {
    /// Builds an `n_mel`-channel filterbank over `n_fft` bins at `sample_rate`.
    #[must_use]
    pub fn htk(n_mel: usize, n_fft: usize, sample_rate: f32) -> Self {
        assert!(n_fft >= 2, "n_fft must be at least 2");
        assert!(sample_rate > 0.0, "sample_rate must be positive");
        let n_bins = n_fft / 2 + 1;
        let bin_hz = sample_rate / n_fft as f32;
        let mel_of = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
        let hz_of = |mel: f32| 700.0 * (mel / 1127.0).exp();
        let mel_max = mel_of(sample_rate / 2.0);
        let np = n_mel + 2;
        let mut pts = vec![0f32; np];
        for (i, p) in pts.iter_mut().enumerate() {
            let mel = mel_max * i as f32 / np as f32;
            *p = hz_of(mel) / bin_hz;
        }
        let mut start = vec![0u32; n_mel];
        let mut len = vec![0u32; n_mel];
        let mut weight = Vec::with_capacity(n_mel * 8);
        for m in 0..n_mel {
            let lo = pts[m];
            let mid = pts[m + 1];
            let hi = pts[m + 2];
            let first = lo.floor().max(0.0) as usize;
            let last = hi.ceil().min(n_bins as f32 - 1.0) as usize;
            let s = first.min(last);
            let l = last.saturating_sub(s) + 1;
            start[m] = s as u32;
            len[m] = l as u32;
            for b in s..=last {
                let c = b as f32;
                let w = if c <= mid {
                    if mid <= lo {
                        1.0
                    } else {
                        (c - lo) / (mid - lo)
                    }
                } else if hi <= mid {
                    1.0
                } else {
                    (hi - c) / (hi - mid)
                };
                weight.push(w.max(0.0));
            }
        }
        Self {
            n_mel,
            n_bins,
            start,
            len,
            weight,
        }
    }

    /// `out[m] = Σ spec[start + k] · weight[m][k]`.
    pub fn dot(&self, spec: &[f32], out: &mut [f32]) {
        assert!(spec.len() >= self.n_bins && out.len() >= self.n_mel);
        let mut cursor = 0usize;
        for m in 0..self.n_mel {
            let s = self.start[m] as usize;
            let l = self.len[m] as usize;
            let mut acc = 0.0f32;
            for (k, w) in self.weight[cursor..cursor + l].iter().enumerate() {
                acc += spec[s + k] * w;
            }
            cursor += l;
            out[m] = acc;
        }
    }
}

/// Shared precomputed 512-point FFT tables.
#[must_use]
pub fn fft512_tables() -> &'static Fft512 {
    static FFT: std::sync::OnceLock<Fft512> = std::sync::OnceLock::new();
    FFT.get_or_init(Fft512::new)
}

/// Scalar 512-point FFT (see [`Fft512::fft`]).
pub fn fft_radix2_512_scalar(input: &[f32], re: &mut [f32], im: &mut [f32]) {
    fft512_tables().fft(input, re, im);
}

/// Scalar mel projection (see [`MelFilterbank::dot`]).
pub fn mel_filterbank_dot_scalar(spec: &[f32], fb: &MelFilterbank, out: &mut [f32]) {
    fb.dot(spec, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_of_constant_is_dc_only() {
        let fft = Fft512::new();
        let input = [1.0; FFT_N];
        let mut re = [0f32; FFT_N];
        let mut im = [0f32; FFT_N];
        fft.fft(&input, &mut re, &mut im);
        assert!((re[0] - 512.0).abs() < 1e-3, "dc = {}", re[0]);
        assert!(im[0].abs() < 1e-3);
        for i in 1..8 {
            assert!(re[i].abs() < 1e-3, "re[{i}] = {}", re[i]);
            assert!(im[i].abs() < 1e-3);
        }
    }

    #[test]
    fn fft_of_cosine_hits_one_bin() {
        let fft = Fft512::new();
        let mut input = [0f32; FFT_N];
        for (i, v) in input.iter_mut().enumerate() {
            *v = (2.0 * PI * 4.0 * i as f64 / FFT_N as f64).cos() as f32;
        }
        let mut re = [0f32; FFT_N];
        let mut im = [0f32; FFT_N];
        fft.fft(&input, &mut re, &mut im);
        assert!((re[4] - 256.0).abs() < 0.5, "re[4] = {}", re[4]);
        assert!((re[508] - 256.0).abs() < 0.5, "re[508] = {}", re[508]);
        assert!(re[0].abs() < 0.5);
        assert!(re[8].abs() < 0.5);
    }

    #[test]
    fn hann_peaks_in_the_middle() {
        let input = [1.0; WIN_N];
        let w = hann_400_into_512(&input);
        assert!(w[0].abs() < 1e-6);
        assert!((w[200] - 1.0).abs() < 1e-3);
        assert_eq!(w[400], 0.0);
        assert_eq!(w[511], 0.0);
    }

    #[test]
    fn mel_filterbank_shapes() {
        let fb = MelFilterbank::htk(80, 512, 16_000.0);
        assert_eq!(fb.n_mel, 80);
        assert_eq!(fb.n_bins, 257);
        assert_eq!(fb.start.len(), 80);
        let spec = [1.0; 257];
        let mut out = [0f32; 80];
        fb.dot(&spec, &mut out);
        for v in out {
            assert!(v > 0.0, "mel channel should see some bins");
        }
    }

    #[test]
    fn mel_filterbank_supports_more_than_128_channels() {
        let fb = MelFilterbank::htk(160, 2048, 16_000.0);
        assert_eq!(fb.n_mel, 160);
        assert_eq!(fb.n_bins, 1025);
        let spec = [1.0; 1025];
        let mut out = [0f32; 160];
        fb.dot(&spec, &mut out);
        assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|&v| v > 0.0));
    }
}
