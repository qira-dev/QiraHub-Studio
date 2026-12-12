//! `core::arch::asm!` NEON kernels for `aarch64` (`plan/02`, section 1).
//!
//! NEON is baseline on `aarch64`. The integer dots use `smull` + `saddlp`
//! (`i8 → i16 → i32`) so they stay bit-exact against the scalar oracles.
//! `f16` scales are converted in Rust (FP16 `fcvt` is optional on v8.0).

use crate::MelFilterbank;
use crate::quants::{BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_K, QK8_0, get_scale_min_k4};

/// `i32` dot of 32 `i8`s.
///
/// # Safety
/// `a` and `b` must be valid for 32 bytes.
#[target_feature(enable = "neon")]
unsafe fn dot_i8_32(a: *const i8, b: *const i8) -> i32 {
    let mut out = 0i32;
    // SAFETY: 32 bytes at `a` and `b`; NEON host.
    unsafe {
        core::arch::asm!(
            "
            ld1 {{v0.16b, v1.16b}}, [x0]
            ld1 {{v2.16b, v3.16b}}, [x1]
            smull v4.8h, v0.8b, v2.8b
            smull2 v5.8h, v0.16b, v2.16b
            smull v6.8h, v1.8b, v3.8b
            smull2 v7.8h, v1.16b, v3.16b
            saddlp v4.4s, v4.8h
            saddlp v5.4s, v5.8h
            add v4.4s, v4.4s, v5.4s
            saddlp v6.4s, v6.8h
            saddlp v7.4s, v7.8h
            add v6.4s, v6.4s, v7.4s
            add v4.4s, v4.4s, v6.4s
            addv s4, v4.4s
            str s4, [x2]
            ",
            in("x0") a,
            in("x1") b,
            in("x2") core::ptr::addr_of_mut!(out),
            lateout("x0") _,
            lateout("x1") _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            options(nostack),
        );
    }
    out
}

/// `sum a·b` over `Q8_0` blocks on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn vec_dot_q8_0_q8_0(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        let sumi = dot_i8_32(a[i].qs.as_ptr(), b[i].qs.as_ptr());
        acc += a[i].scale() * b[i].scale() * sumi as f32;
    }
    acc
}

/// `sum a·b` over `Q4_0` against `Q8_0` on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn vec_dot_q4_0_q8_0(a: &[BlockQ4_0], b: &[BlockQ8_0]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        let mut qs = [0i8; 32];
        for l in 0..32 {
            qs[l] = a[i].nibble(l) as i8 - 8;
        }
        let sumi = dot_i8_32(qs.as_ptr(), b[i].qs.as_ptr());
        acc += a[i].scale() * b[i].scale() * sumi as f32;
    }
    acc
}

/// `sum a·b` over `Q4_K` against `Q8_0` on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn vec_dot_q4_k_q8_0(a: &[BlockQ4_K], b: &[BlockQ8_0]) -> f32 {
    assert!(
        b.len() >= a.len() * 8,
        "Q4_K needs 8 Q8_0 blocks per super-block"
    );
    let n = a.len();
    let mut acc = 0.0f32;
    for i in 0..n {
        let d = a[i].scale();
        let dmin = a[i].scale_min();
        for j in 0..8 {
            let (sc, mn) = get_scale_min_k4(j, &a[i].scales);
            let dj = d * sc as f32;
            let mj = dmin * mn as f32;
            let mut qs = [0i8; 32];
            for l in 0..32 {
                qs[l] = a[i].nibble(j, l) as i8 - 8;
            }
            let mut sumq = 0i32;
            for l in 0..32 {
                sumq += i32::from(b[i * 8 + j].qs[l]);
            }
            let sumi = dot_i8_32(qs.as_ptr(), b[i * 8 + j].qs.as_ptr());
            acc += dj * sumi as f32 - mj * sumq as f32;
        }
    }
    acc
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ` on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn gemm_q8_0_q8_0(
    a: &[BlockQ8_0],
    b: &[BlockQ8_0],
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
) {
    let kb = k / QK8_0;
    assert!(kb > 0 && a.len() >= m * kb && b.len() >= n * kb && c.len() >= m * n);
    // SAFETY: dimensions checked; NEON host.
    unsafe {
        for i in 0..m {
            let a_row = std::slice::from_raw_parts(a.as_ptr().add(i * kb), kb);
            for j in 0..n {
                let b_row = std::slice::from_raw_parts(b.as_ptr().add(j * kb), kb);
                c[i * n + j] = vec_dot_q8_0_q8_0(a_row, b_row);
            }
        }
    }
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ`, `A` is `Q8_0` and `B` is `Q4_K`, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn gemm_q4_k_q8_0(
    a: &[BlockQ8_0],
    b: &[BlockQ4_K],
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
) {
    let kb = k / QK4_K;
    let kb8 = k / QK8_0;
    assert!(kb > 0 && a.len() >= m * kb8 && b.len() >= n * kb && c.len() >= m * n);
    // SAFETY: dimensions checked; NEON host.
    unsafe {
        for i in 0..m {
            let a_row = std::slice::from_raw_parts(a.as_ptr().add(i * kb8), kb8);
            for j in 0..n {
                let b_row = std::slice::from_raw_parts(b.as_ptr().add(j * kb), kb);
                c[i * n + j] = vec_dot_q4_k_q8_0(b_row, a_row);
            }
        }
    }
}

/// ReLU, in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn relu_f32(x: &mut [f32]) {
    let n = x.len();
    let p = x.as_mut_ptr();
    let vec_end = n - n % 4;
    // SAFETY: whole 4-lane vectors inside `x`; NEON host.
    unsafe {
        core::arch::asm!(
            "
            movi v0.4s, #0
            mov x2, 0
            cbz x3, 2f
            1:
            ld1 {{v1.4s}}, [x0]
            fmax v1.4s, v1.4s, v0.4s
            st1 {{v1.4s}}, [x0], #16
            add x2, x2, 4
            cmp x2, x3
            b.lt 1b
            2:
            ",
            in("x0") p,
            in("x3") vec_end,
            lateout("x0") _,
            lateout("x3") _,
            lateout("x2") _,
            out("v0") _,
            out("v1") _,
            options(nostack),
        );
    }
    // SAFETY: tail indices are in bounds.
    unsafe {
        for v in std::slice::from_raw_parts_mut(p.add(vec_end), n - vec_end) {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
}

/// GELU (tanh approximation), in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn gelu_f32(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = crate::scalar::gelu_scalar(*v);
    }
}

/// Softmax, in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn softmax_inplace(x: &mut [f32]) {
    crate::scalar::softmax_inplace(x);
}

/// RMSNorm, in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn rmsnorm_f32(x: &mut [f32], weight: &[f32], eps: f32) {
    crate::scalar::rmsnorm_f32(x, weight, eps);
}

/// LayerNorm, in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn layernorm_f32(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    crate::scalar::layernorm_f32(x, weight, bias, eps);
}

/// 512-point radix-2 real FFT on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn fft_radix2_512(input: &[f32], re: &mut [f32], im: &mut [f32]) {
    crate::mel::fft_radix2_512_scalar(input, re, im);
}

/// Sparse mel projection on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn mel_filterbank_dot(spec: &[f32], fb: &MelFilterbank, out: &mut [f32]) {
    crate::mel::mel_filterbank_dot_scalar(spec, fb, out);
}
