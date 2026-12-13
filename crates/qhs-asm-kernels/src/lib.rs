//! `core::arch::asm!` hot math kernels for `qhs` (`plan/02`).
//!
//! One universal binary: `AVX-512` → `AVX2+FMA` → `ARM64 NEON` → portable
//! scalar, selected once by CPUID into [`dispatch()`].

#![warn(missing_docs)]
// `asm!` bodies are `unsafe`; public wrappers validate the host path first.
#![allow(clippy::missing_safety_doc)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

pub mod dispatch;
pub mod mel;
pub mod quants;
pub mod scalar;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
#[cfg(target_arch = "x86_64")]
pub mod x86_64;

pub use dispatch::{Capabilities, KernelDispatch, SimdPath, dispatch};
pub use mel::{FFT_N, MelFilterbank, N_BINS, WIN_N, hann_400_into_512};
pub use quants::{
    BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_0, QK4_K, QK8_0, dequantize_q4_0, dequantize_q4_k,
    dequantize_q8_0, f16_to_f32, f32_to_f16, get_scale_min_k4,
};

/// `sum a·b` over `Q8_0` blocks.
#[must_use]
pub fn vec_dot_q8_0_q8_0(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().vec_dot_q8_0_q8_0)(a, b) }
}

/// `sum a·b` over `Q4_0` against `Q8_0`.
#[must_use]
pub fn vec_dot_q4_0_q8_0(a: &[BlockQ4_0], b: &[BlockQ8_0]) -> f32 {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().vec_dot_q4_0_q8_0)(a, b) }
}

/// `sum a·b` over `Q4_K` against `Q8_0`.
#[must_use]
pub fn vec_dot_q4_k_q8_0(a: &[BlockQ4_K], b: &[BlockQ8_0]) -> f32 {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().vec_dot_q4_k_q8_0)(a, b) }
}

/// `sum a[i]·b[i]` over the `a.len()` `f32`s of two slices. `b` must be at
/// least as long as `a`.
///
/// One call is one polyphase filter phase of the resampler in `qhs-media`
/// against its window of samples, which makes it the hottest kernel of the
/// audio stage.
#[must_use]
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().vec_dot_f32)(a, b) }
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ`, both operands `Q8_0`.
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
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().gemm_q8_0_q8_0)(a, b, m, n, k, c) }
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ`, `A` is `Q8_0` and `B` is `Q4_K`.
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
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().gemm_q4_k_q8_0)(a, b, m, n, k, c) }
}

/// Softmax, in place.
pub fn softmax_inplace(x: &mut [f32]) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().softmax_inplace)(x) }
}

/// RMSNorm, in place.
pub fn rmsnorm_f32(x: &mut [f32], weight: &[f32], eps: f32) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().rmsnorm_f32)(x, weight, eps) }
}

/// LayerNorm, in place.
pub fn layernorm_f32(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().layernorm_f32)(x, weight, bias, eps) }
}

/// GELU (tanh approximation), in place.
pub fn gelu_f32(x: &mut [f32]) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().gelu_f32)(x) }
}

/// ReLU, in place.
pub fn relu_f32(x: &mut [f32]) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().relu_f32)(x) }
}

/// 512-point radix-2 real FFT.
pub fn fft_radix2_512(input: &[f32], re: &mut [f32], im: &mut [f32]) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().fft_radix2_512)(input, re, im) }
}

/// Sparse mel projection.
pub fn mel_filterbank_dot(spec: &[f32], fb: &MelFilterbank, out: &mut [f32]) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().mel_filterbank_dot)(spec, fb, out) }
}

/// Applies a 400-sample periodic Hann window into a 512-point buffer.
#[must_use]
pub fn hann_window(input: &[f32]) -> [f32; 512] {
    mel::hann_400_into_512(input)
}

/// Human-readable capabilities for `--print-caps`.
#[must_use]
pub fn caps_line() -> String {
    let d = dispatch();
    let c = &d.caps;
    format!(
        "path={} avx2={} fma={} f16c={} avx512f={} avx512bw={} avx512vnni={} neon={} cores={}",
        c.path.as_str(),
        c.avx2,
        c.fma,
        c.f16c,
        c.avx512f,
        c.avx512bw,
        c.avx512vnni,
        c.neon,
        qhs_core::threading::physical_cores(),
    )
}

fn build_dispatch(caps: Capabilities) -> KernelDispatch {
    #[cfg(target_arch = "x86_64")]
    {
        if caps.has_avx2_fma() {
            KernelDispatch {
                caps,
                vec_dot_q8_0_q8_0: x86_64::vec_dot_q8_0_q8_0,
                vec_dot_q4_0_q8_0: x86_64::vec_dot_q4_0_q8_0,
                vec_dot_q4_k_q8_0: x86_64::vec_dot_q4_k_q8_0,
                vec_dot_f32: x86_64::vec_dot_f32,
                gemm_q8_0_q8_0: x86_64::gemm_q8_0_q8_0,
                gemm_q4_k_q8_0: x86_64::gemm_q4_k_q8_0,
                softmax_inplace: x86_64::softmax_inplace,
                rmsnorm_f32: x86_64::rmsnorm_f32,
                layernorm_f32: x86_64::layernorm_f32,
                gelu_f32: x86_64::gelu_f32,
                relu_f32: x86_64::relu_f32,
                fft_radix2_512: x86_64::fft_radix2_512,
                mel_filterbank_dot: x86_64::mel_filterbank_dot,
            }
        } else {
            scalar_dispatch(caps)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        KernelDispatch {
            caps,
            vec_dot_q8_0_q8_0: aarch64::vec_dot_q8_0_q8_0,
            vec_dot_q4_0_q8_0: aarch64::vec_dot_q4_0_q8_0,
            vec_dot_q4_k_q8_0: aarch64::vec_dot_q4_k_q8_0,
            vec_dot_f32: aarch64::vec_dot_f32,
            gemm_q8_0_q8_0: aarch64::gemm_q8_0_q8_0,
            gemm_q4_k_q8_0: aarch64::gemm_q4_k_q8_0,
            softmax_inplace: aarch64::softmax_inplace,
            rmsnorm_f32: aarch64::rmsnorm_f32,
            layernorm_f32: aarch64::layernorm_f32,
            gelu_f32: aarch64::gelu_f32,
            relu_f32: aarch64::relu_f32,
            fft_radix2_512: aarch64::fft_radix2_512,
            mel_filterbank_dot: aarch64::mel_filterbank_dot,
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        scalar_dispatch(caps)
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn scalar_dispatch(caps: Capabilities) -> KernelDispatch {
    KernelDispatch {
        caps,
        vec_dot_q8_0_q8_0: scalar::vec_dot_q8_0_q8_0,
        vec_dot_q4_0_q8_0: scalar::vec_dot_q4_0_q8_0,
        vec_dot_q4_k_q8_0: scalar::vec_dot_q4_k_q8_0,
        vec_dot_f32: scalar::vec_dot_f32,
        gemm_q8_0_q8_0: scalar::gemm_q8_0_q8_0,
        gemm_q4_k_q8_0: scalar::gemm_q4_k_q8_0,
        softmax_inplace: scalar::softmax_inplace,
        rmsnorm_f32: scalar::rmsnorm_f32,
        layernorm_f32: scalar::layernorm_f32,
        gelu_f32: scalar::gelu_f32,
        relu_f32: scalar::relu_f32,
        fft_radix2_512: mel::fft_radix2_512_scalar,
        mel_filterbank_dot: mel::mel_filterbank_dot_scalar,
    }
}
