//! Portable scalar kernels.
//!
//! These are the correctness oracles for the `core::arch::asm!` kernels and
//! the fallback path when neither AVX2+FMA nor NEON is available. The
//! quantized integer dot products here are written so that an `i32`/`i64`
//! inner sum precedes the `f32` scale, which is the bit-exactness contract
//! with the SIMD kernels (`plan/02`, section 4).

use crate::quants::{BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_0, QK4_K, QK8_0, get_scale_min_k4};

/// Dot of two `Q8_0` sequences: `sum_b d_a[b] * d_b[b] * (sum_i qs_a[i] * qs_b[i])`.
#[must_use]
pub fn vec_dot_q8_0_q8_0(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        let mut sumi: i32 = 0;
        for j in 0..QK8_0 {
            sumi += i32::from(a[i].qs[j]) * i32::from(b[i].qs[j]);
        }
        acc += a[i].scale() * b[i].scale() * sumi as f32;
    }
    acc
}

/// Dot of a `Q4_0` sequence against a `Q8_0` sequence.
#[must_use]
pub fn vec_dot_q4_0_q8_0(a: &[BlockQ4_0], b: &[BlockQ8_0]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        let mut sumi: i32 = 0;
        let mut sumq: i32 = 0;
        for l in 0..QK4_0 {
            let nib = i32::from(a[i].nibble(l));
            let q8 = i32::from(b[i].qs[l]);
            sumi += nib * q8;
            sumq += q8;
        }
        // value = d_a * (nib - 8) * d_b * q8
        acc += a[i].scale() * b[i].scale() * (sumi - 8 * sumq) as f32;
    }
    acc
}

/// Dot of `Q4_K` super-blocks against `Q8_0` blocks.
///
/// Each `Q4_K` super-block (256 weights) consumes the next eight `Q8_0`
/// blocks, so `b.len()` must be at least `8 * a.len()`.
#[must_use]
pub fn vec_dot_q4_k_q8_0(a: &[BlockQ4_K], b: &[BlockQ8_0]) -> f32 {
    assert!(
        a.len().checked_mul(8).is_some_and(|req| b.len() >= req),
        "Q4_K needs 8 Q8_0 blocks per super-block"
    );
    let n = a.len();
    let mut acc = 0.0f32;
    for i in 0..n {
        let d = a[i].scale();
        let dmin = a[i].scale_min();
        for j in 0..8 {
            let (sc, mn) = get_scale_min_k4(j, &a[i].scales);
            let d8 = b[i * 8 + j].scale();
            let mut sumi: i32 = 0;
            let mut sumq: i32 = 0;
            for l in 0..32 {
                let nib = i32::from(a[i].nibble(j, l)) - 8;
                let q8 = i32::from(b[i * 8 + j].qs[l]);
                sumi += nib * q8;
                sumq += q8;
            }
            acc += d8 * (d * sc as f32 * sumi as f32 - dmin * mn as f32 * sumq as f32);
        }
    }
    acc
}

/// `C[m x n] = A[m x k] * B[n x k]^T`, both operands `Q8_0`.
pub fn gemm_q8_0_q8_0(
    a: &[BlockQ8_0],
    b: &[BlockQ8_0],
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
) {
    assert!(
        k > 0 && k.is_multiple_of(QK8_0),
        "k must be a positive multiple of QK8_0"
    );
    let kb = k / QK8_0;
    let need_a = m.checked_mul(kb).expect("m * kb overflow");
    let need_b = n.checked_mul(kb).expect("n * kb overflow");
    let need_c = m.checked_mul(n).expect("m * n overflow");
    assert!(a.len() >= need_a && b.len() >= need_b && c.len() >= need_c);
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = vec_dot_q8_0_q8_0(&a[i * kb..(i + 1) * kb], &b[j * kb..(j + 1) * kb]);
        }
    }
}

/// `C[m x n] = A[m x k] * B[n x k]^T`, `A` is `Q8_0` and `B` is `Q4_K`.
pub fn gemm_q4_k_q8_0(
    a: &[BlockQ8_0],
    b: &[BlockQ4_K],
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
) {
    assert!(
        k > 0 && k.is_multiple_of(QK4_K),
        "k must be a positive multiple of QK4_K"
    );
    let kb = k / QK4_K;
    let kb8 = k / QK8_0;
    let need_a = m.checked_mul(kb8).expect("m * kb8 overflow");
    let need_b = n.checked_mul(kb).expect("n * kb overflow");
    let need_c = m.checked_mul(n).expect("m * n overflow");
    assert!(a.len() >= need_a && b.len() >= need_b && c.len() >= need_c);
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = vec_dot_q4_k_q8_0(&b[j * kb..(j + 1) * kb], &a[i * kb8..(i + 1) * kb8]);
        }
    }
}

/// Numerically stable softmax, in place.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    if x.iter().any(|v| v.is_nan()) {
        x.fill(f32::NAN);
        return;
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        x.fill(1.0 / x.len() as f32);
        return;
    }
    if max == f32::INFINITY {
        let n_inf = x.iter().filter(|&&v| v == f32::INFINITY).count();
        let p = 1.0 / n_inf as f32;
        for v in x.iter_mut() {
            *v = if *v == f32::INFINITY { p } else { 0.0 };
        }
        return;
    }
    let mut sum = 0.0f64;
    for v in x.iter() {
        // f64 exp of the f32 input, then round into the f32 out — the oracle.
        sum += ((*v - max) as f64).exp();
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        let e = ((*v - max) as f64).exp();
        *v = (e * inv) as f32;
    }
}

/// RMSNorm: `y = x / sqrt(mean(x^2) + eps) * g`, in place.
pub fn rmsnorm_f32(x: &mut [f32], weight: &[f32], eps: f32) {
    assert!(weight.len() >= x.len(), "weight length < x length");
    if x.is_empty() {
        return;
    }
    let mut ss = 0.0f64;
    for v in x.iter() {
        ss += f64::from(*v) * f64::from(*v);
    }
    let inv = 1.0 / ((ss / x.len() as f64 + f64::from(eps)).sqrt());
    for (v, g) in x.iter_mut().zip(weight) {
        *v = (f64::from(*v) * inv * f64::from(*g)) as f32;
    }
}

/// LayerNorm: `y = (x - mean) / sqrt(var + eps) * g + b`, in place.
pub fn layernorm_f32(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    assert!(
        weight.len() >= x.len() && bias.len() >= x.len(),
        "weight/bias length < x length"
    );
    if x.is_empty() {
        return;
    }
    let mut mean = 0.0f64;
    for v in x.iter() {
        mean += f64::from(*v);
    }
    mean /= x.len() as f64;
    let mut var = 0.0f64;
    for v in x.iter() {
        let d = f64::from(*v) - mean;
        var += d * d;
    }
    var /= x.len() as f64;
    let inv = 1.0 / (var + f64::from(eps)).sqrt();
    for ((v, g), b) in x.iter_mut().zip(weight).zip(bias) {
        *v = ((f64::from(*v) - mean) * inv * f64::from(*g) + f64::from(*b)) as f32;
    }
}

/// GELU with the tanh approximation Whisper uses, in place.
pub fn gelu_f32(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu_scalar(*v);
    }
}

/// Scalar GELU (tanh approximation).
#[must_use]
pub fn gelu_scalar(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEF: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * (x + COEF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// ReLU, in place.
pub fn relu_f32(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

/// `sum a·b` over `f32` slices: the portable path and the oracle.
///
/// Eight independent lane accumulators, so the compiler can vectorize this
/// on every target (SSE2 on baseline `x86_64`, NEON on `aarch64`).
#[must_use]
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let whole = n - n % 8;
    let mut lanes = [0.0f32; 8];
    for (ca, cb) in a[..whole]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(b[..whole].as_chunks::<8>().0.iter())
    {
        for lane in 0..8 {
            lanes[lane] += ca[lane] * cb[lane];
        }
    }
    let mut sum = (lanes[0] + lanes[1])
        + (lanes[2] + lanes[3])
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for i in whole..n {
        sum += a[i] * b[i];
    }
    sum
}
