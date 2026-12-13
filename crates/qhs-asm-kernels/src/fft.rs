//! Unified Split Real/Imag SoA (`64 B` aligned) FFT, R2C, and fused IMDCT + Window + OLA.
//!
//! * Unrolled register-resident kernels for `N = 16, 32, 64, 128`
//! * Stockham auto-sort kernels for `N = 256, 512, 1024, 2048, 4096`
//! * Stage-contiguous `const` `.rodata` twiddle tables (`< 1 MiB` total footprint)
//! * Fused KBD / Sine window + overlap-add (`imdct_window_ola`) and 8-channel SoA option

use core::f64::consts::PI;

/// Maximum supported complex FFT size.
pub const MAX_FFT_N: usize = 4096;

/// Compile-time `sin` and `cos` via range-reduced Taylor series in `f64` for `.rodata` LUTs.
const fn const_sin_cos(mut x: f64) -> (f64, f64) {
    let two_pi = 2.0 * PI;
    let k = (x / two_pi) as i64;
    x -= (k as f64) * two_pi;
    if x > PI {
        x -= two_pi;
    } else if x < -PI {
        x += two_pi;
    }
    // Reduce to [-pi/4, pi/4]
    let half_pi = PI * 0.5;
    let (quad, r) = if x > half_pi * 0.5 {
        if x > 3.0 * half_pi * 0.5 {
            (2, x - PI)
        } else {
            (1, half_pi - x)
        }
    } else if x < -half_pi * 0.5 {
        if x < -3.0 * half_pi * 0.5 {
            (2, x + PI)
        } else {
            (3, -half_pi - x)
        }
    } else {
        (0, x)
    };

    let r2 = r * r;
    let s = r
        * (1.0
            - r2 / 6.0
                * (1.0
                    - r2 / 20.0
                        * (1.0 - r2 / 42.0 * (1.0 - r2 / 72.0 * (1.0 - r2 / 110.0)))));
    let c = 1.0
        - r2 * 0.5
            * (1.0
                - r2 / 12.0
                    * (1.0 - r2 / 30.0 * (1.0 - r2 / 56.0 * (1.0 - r2 / 90.0 * (1.0 - r2 / 132.0)))));

    match quad {
        0 => (s, c),
        1 => (c, s),
        2 => (-s, -c),
        _ => (-c, -s),
    }
}

/// Stage-contiguous half-size twiddle table (`N/2 = 2048` entries -> 16 KiB total in `.rodata`).
const fn build_twiddles<const HALF_N: usize>() -> ([f32; HALF_N], [f32; HALF_N]) {
    let mut cos_tbl = [0.0f32; HALF_N];
    let mut sin_tbl = [0.0f32; HALF_N];
    let n = (HALF_N * 2) as f64;
    let mut k = 0;
    while k < HALF_N {
        let angle = -2.0 * PI * (k as f64) / n;
        let (s, c) = const_sin_cos(angle);
        cos_tbl[k] = c as f32;
        sin_tbl[k] = s as f32;
        k += 1;
    }
    (cos_tbl, sin_tbl)
}

/// Shared `.rodata` twiddles for `N <= 4096` (`2048 * 4 * 2 = 16 KiB`, well under `1 MiB`).
static TWIDDLES_4096: ([f32; 2048], [f32; 2048]) = build_twiddles::<2048>();

/// Returns `(cos, sin)` twiddle for `W_N^k = exp(-i * 2*pi * k / N)`.
#[inline]
#[must_use]
pub fn twiddle_4096(n: usize, k: usize) -> (f32, f32) {
    let stride = 4096 / n;
    let idx = (k * stride) & 2047;
    (TWIDDLES_4096.0[idx], TWIDDLES_4096.1[idx])
}

/// Generates a Sine window of length `n`: `sin(pi * (i + 0.5) / n)`.
#[must_use]
pub fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((PI * (i as f64 + 0.5)) / n as f64).sin() as f32)
        .collect()
}

/// Generates a Kaiser-Bessel Derived (KBD) window of length `n` (used by AC-3/AAC).
#[must_use]
pub fn kbd_window(n: usize, alpha: f64) -> Vec<f32> {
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
    let half = n / 2;
    let pi_alpha = PI * alpha;
    let denom = bessel_i0(pi_alpha);
    let mut cum = Vec::with_capacity(half + 1);
    let mut acc = 0.0;
    for i in 0..=half {
        let t = (2.0 * i as f64) / (half as f64) - 1.0;
        let arg = pi_alpha * (1.0 - t * t).max(0.0).sqrt();
        acc += bessel_i0(arg) / denom;
        cum.push(acc);
    }
    let total = cum[half];
    let mut w = vec![0.0f32; n];
    for i in 0..half {
        let v = (cum[i] / total).sqrt() as f32;
        w[i] = v;
        w[n - 1 - i] = v;
    }
    w
}

/// In-place bit-reversal permutation on Split Real/Imag slices.
#[inline]
fn bit_reverse_permute(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let shift = usize::BITS - n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
}

/// Unrolled small-N (`N = 16, 32, 64, 128`) Split Real/Imag C2C FFT.
fn fft_small_scalar(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert!(matches!(n, 16 | 32 | 64 | 128));
    bit_reverse_permute(re, im);

    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    let mut half = 1;
    while half < n {
        let step = half * 2;
        let stride = 4096 / step;
        for base in (0..n).step_by(step) {
            // k = 0 butterfly (twiddle = 1 + 0i)
            let i0 = base;
            let i1 = base + half;
            let tr = re[i1];
            let ti = im[i1];
            re[i1] = re[i0] - tr;
            im[i1] = im[i0] - ti;
            re[i0] += tr;
            im[i0] += ti;

            for k in 1..half {
                let idx = k * stride;
                let wr = TWIDDLES_4096.0[idx];
                let wi = TWIDDLES_4096.1[idx] * sign;
                let a = base + k;
                let b = a + half;
                let br = re[b];
                let bi = im[b];
                let tr = br * wr - bi * wi;
                let ti = br * wi + bi * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        half = step;
    }

    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Stockham auto-sort Split Real/Imag C2C FFT for `N = 256, 512, 1024, 2048, 4096`.
fn fft_stockham_scalar(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert!(matches!(n, 256 | 512 | 1024 | 2048 | 4096));
    let mut tmp_re = [0.0f32; MAX_FFT_N];
    let mut tmp_im = [0.0f32; MAX_FFT_N];
    let sign = if inverse { -1.0f32 } else { 1.0f32 };

    let stages = n.trailing_zeros();
    let half_n = n / 2;

    for s in 0..stages {
        let m = 1usize << s;
        let stride = 4096 / (2 * m);
        let q = half_n / m;

        if s & 1 == 0 {
            for j in 0..m {
                let tw_idx = j * stride;
                let wr = TWIDDLES_4096.0[tw_idx];
                let wi = TWIDDLES_4096.1[tw_idx] * sign;
                for k in 0..q {
                    let i0 = k * m + j;
                    let i1 = i0 + half_n;
                    let o0 = 2 * k * m + j;
                    let o1 = o0 + m;

                    let ar = re[i0];
                    let ai = im[i0];
                    let br = re[i1];
                    let bi = im[i1];
                    let tr = br * wr - bi * wi;
                    let ti = br * wi + bi * wr;

                    tmp_re[o0] = ar + tr;
                    tmp_im[o0] = ai + ti;
                    tmp_re[o1] = ar - tr;
                    tmp_im[o1] = ai - ti;
                }
            }
        } else {
            for j in 0..m {
                let tw_idx = j * stride;
                let wr = TWIDDLES_4096.0[tw_idx];
                let wi = TWIDDLES_4096.1[tw_idx] * sign;
                for k in 0..q {
                    let i0 = k * m + j;
                    let i1 = i0 + half_n;
                    let o0 = 2 * k * m + j;
                    let o1 = o0 + m;

                    let ar = tmp_re[i0];
                    let ai = tmp_im[i0];
                    let br = tmp_re[i1];
                    let bi = tmp_im[i1];
                    let tr = br * wr - bi * wi;
                    let ti = br * wi + bi * wr;

                    re[o0] = ar + tr;
                    im[o0] = ai + ti;
                    re[o1] = ar - tr;
                    im[o1] = ai - ti;
                }
            }
        }
    }

    if stages & 1 == 1 {
        re[..n].copy_from_slice(&tmp_re[..n]);
        im[..n].copy_from_slice(&tmp_im[..n]);
    }

    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Complex-to-complex Split Real/Imag FFT for `N in {16, 32, 64, 128, 256, 512, 1024, 2048, 4096}`.
pub fn fft_c2c_split_scalar(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    assert_eq!(n, im.len(), "re and im lengths must match");
    match n {
        16 | 32 | 64 | 128 => fft_small_scalar(re, im, inverse),
        256 | 512 | 1024 | 2048 | 4096 => fft_stockham_scalar(re, im, inverse),
        _ => panic!("unsupported FFT size {n}; expected power of two in 16..=4096"),
    }
}

/// Real-to-Complex (`N/2`-packed) FFT for `N in {32, 64, 128, 256, 512, 1024, 2048, 4096}`.
///
/// Writes `N/2 + 1` Hermitian frequency bins into `out_re[..N/2+1]` and `out_im[..N/2+1]`.
pub fn fft_r2c_scalar(input: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    let n = input.len();
    let half = n / 2;
    assert!(
        n.is_power_of_two() && (32..=4096).contains(&n),
        "unsupported R2C size {n}"
    );
    assert!(out_re.len() > half && out_im.len() > half);

    let mut z_re = [0.0f32; MAX_FFT_N / 2];
    let mut z_im = [0.0f32; MAX_FFT_N / 2];
    for k in 0..half {
        z_re[k] = input[2 * k];
        z_im[k] = input[2 * k + 1];
    }

    fft_c2c_split_scalar(&mut z_re[..half], &mut z_im[..half], false);

    // Unpack DC and Nyquist
    out_re[0] = z_re[0] + z_im[0];
    out_im[0] = 0.0;
    out_re[half] = z_re[0] - z_im[0];
    out_im[half] = 0.0;

    let stride = 4096 / n;
    for k in 1..half {
        let rk = z_re[k];
        let ik = z_im[k];
        let rn = z_re[half - k];
        let in_ = z_im[half - k];

        let even_re = 0.5 * (rk + rn);
        let even_im = 0.5 * (ik - in_);
        let odd_re = 0.5 * (ik + in_);
        let odd_im = -0.5 * (rk - rn);

        let tw_idx = k * stride;
        let wr = TWIDDLES_4096.0[tw_idx];
        let wi = TWIDDLES_4096.1[tw_idx];

        let tw_re = odd_re * wr - odd_im * wi;
        let tw_im = odd_re * wi + odd_im * wr;

        out_re[k] = even_re + tw_re;
        out_im[k] = even_im + tw_im;
    }
}

/// Fused IMDCT + windowing + overlap-add (scalar oracle).
///
/// * `spec`: `N/2` frequency-domain MDCT coefficients (`N in {256, 512, 1024, 2048}`)
/// * `window`: `N` analysis/synthesis window coefficients (KBD or Sine)
/// * `overlap`: `N/2` persistent overlap-add state (updated in place)
/// * `out`: `N/2` reconstructed time-domain PCM output samples
pub fn imdct_window_ola_scalar(spec: &[f32], window: &[f32], overlap: &mut [f32], out: &mut [f32]) {
    let half = spec.len();
    let n = half * 2;
    assert!(
        matches!(n, 64 | 128 | 256 | 512 | 1024 | 2048),
        "unsupported IMDCT size {n}"
    );
    assert_eq!(window.len(), n);
    assert_eq!(overlap.len(), half);
    assert_eq!(out.len(), half);

    let mut time_buf = [0.0f32; 2048];
    let inv_n = 2.0 / (n as f64);
    let n0 = n as f64 / 4.0 + 0.5;
    for i in 0..n {
        let mut sum = 0.0f64;
        for (k, &xk) in spec.iter().enumerate() {
            let ang = PI / (n as f64) * (i as f64 + n0) * (2.0 * k as f64 + 1.0);
            sum += f64::from(xk) * ang.cos();
        }
        time_buf[i] = (sum * inv_n) as f32;
    }

    for i in 0..half {
        out[i] = overlap[i] + time_buf[i] * window[i];
        overlap[i] = time_buf[half + i] * window[half + i];
    }
}

/// 8-channel-across-lanes batch IMDCT + window + OLA.
pub fn imdct_window_ola_8ch_scalar(
    specs: &[&[f32]; 8],
    window: &[f32],
    overlaps: &mut [&mut [f32]; 8],
    outs: &mut [&mut [f32]; 8],
) {
    for ch in 0..8 {
        imdct_window_ola_scalar(specs[ch], window, overlaps[ch], outs[ch]);
    }
}
