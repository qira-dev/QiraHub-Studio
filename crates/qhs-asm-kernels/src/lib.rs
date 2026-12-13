//! `core::arch::asm!` hot math kernels for `qhs` (`plan/02`).
//!
//! One universal binary: `AVX-512` (opt-in) → `AVX2+FMA` → `SSE4.1` → `ARM64 NEON`
//! → portable scalar, selected once by CPUID into [`dispatch()`].

#![warn(missing_docs)]
// `asm!` bodies are `unsafe`; public wrappers validate the host path first.
#![allow(clippy::missing_safety_doc)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

pub mod arena;
pub mod bitreader;
pub mod dispatch;
pub mod fft;
pub mod lossless_int;
pub mod mel;
pub mod qmf;
pub mod quants;
pub mod r128;
pub mod resample;
pub mod scalar;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
#[cfg(target_arch = "x86_64")]
pub mod x86_64;

pub use arena::{AlignedBuffer, ArenaBuffer, DenormalGuard, flush_denormals_and_sanitize};
pub use bitreader::{LsbBitReader, MsbBitReader};
pub use dispatch::{Capabilities, KernelDispatch, SimdPath, dispatch};
pub use mel::{FFT_N, MelFilterbank, N_BINS, WIN_N, hann_400_into_512};
pub use qmf::{Qmf32Ring, Qmf64Ring};
pub use quants::{
    BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_0, QK4_K, QK8_0, dequantize_q4_0, dequantize_q4_k,
    dequantize_q8_0, f16_to_f32, f32_to_f16, get_scale_min_k4,
};
pub use r128::{R128_STAGE1_COEFFS_48K, R128_STAGE2_COEFFS_48K, R128KWeightState8Ch};
pub use resample::{BresenhamPhase, build_kaiser_polyphase_bank};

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

/// Real-to-Complex (`N/2`-packed) FFT for `N in 32..=4096`.
pub fn fft_r2c(input: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().fft_r2c)(input, out_re, out_im) }
}

/// Fused IMDCT + KBD/Sine window + overlap-add.
pub fn imdct_window_ola(spec: &[f32], window: &[f32], overlap: &mut [f32], out: &mut [f32]) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().imdct_window_ola)(spec, window, overlap, out) }
}

/// 32-band polyphase QMF synthesis (DTS Core).
pub fn qmf_32(
    ring: &mut [f32; 1024],
    pos: &mut usize,
    subbands: &[f32; 32],
    proto: &[f32; 512],
    out: &mut [f32; 32],
) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().qmf_32)(ring, pos, subbands, proto, out) }
}

/// 64-band polyphase QMF synthesis (DTS X96 + Atmos JOC).
pub fn qmf_64(
    ring: &mut [f32; 1280],
    pos: &mut usize,
    subbands: &[f32; 64],
    proto: &[f32; 640],
    out: &mut [f32; 64],
) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().qmf_64)(ring, pos, subbands, proto, out) }
}

/// 256-tap `wrapping_i32` CDLMS predict + sign-LMS update (WMA Lossless).
#[must_use]
pub fn cdlms_256(
    coeffs: &mut [i32; 256],
    history: &[i32; 256],
    residual: i32,
    shift: u32,
) -> i32 {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().cdlms_256)(coeffs, history, residual, shift) }
}

/// `i64` accumulator FIR/IIR/matrix dot product (TrueHD/MLP & DTS-HD XLL).
#[must_use]
pub fn i64_matrix_fir_iir(coeffs: &[i32], state: &[i32], frac_bits: u32) -> i32 {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().i64_matrix_fir_iir)(coeffs, state, frac_bits) }
}

/// 32/64-tap Kaiser polyphase rational resampler.
#[must_use]
pub fn resample_polyphase(
    input: &[f32],
    taps: &[f32],
    n_taps: usize,
    phases: usize,
    src_rate: u32,
    dst_rate: u32,
    output: &mut [f32],
) -> usize {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe {
        (dispatch().resample_polyphase)(input, taps, n_taps, phases, src_rate, dst_rate, output)
    }
}

/// 8-lane parallel EBU R128 K-weighting IIR.
pub fn r128_kweight_8ch(
    frames: &mut [[f32; 8]],
    state: &mut R128KWeightState8Ch,
    s1: &[f32; 5],
    s2: &[f32; 5],
) {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().r128_kweight_8ch)(frames, state, s1, s2) }
}

/// 4-phase polyphase 4x TruePeak oversampling.
#[must_use]
pub fn true_peak_4x(samples: &[f32]) -> f32 {
    // SAFETY: dispatch selects a kernel matching the host.
    unsafe { (dispatch().true_peak_4x)(samples) }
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
        "path={} sse41={} avx2={} fma={} f16c={} avx512f={} avx512bw={} avx512vnni={} neon={} cores={}",
        c.path.as_str(),
        c.sse41,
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
                fft_r2c: x86_64::fft_r2c,
                imdct_window_ola: x86_64::imdct_window_ola,
                qmf_32: x86_64::qmf_32,
                qmf_64: x86_64::qmf_64,
                cdlms_256: x86_64::cdlms_256,
                i64_matrix_fir_iir: x86_64::i64_matrix_fir_iir,
                resample_polyphase: x86_64::resample_polyphase,
                r128_kweight_8ch: x86_64::r128_kweight_8ch,
                true_peak_4x: x86_64::true_peak_4x,
            }
        } else if caps.has_sse41() {
            KernelDispatch {
                caps,
                vec_dot_q8_0_q8_0: scalar::vec_dot_q8_0_q8_0,
                vec_dot_q4_0_q8_0: scalar::vec_dot_q4_0_q8_0,
                vec_dot_q4_k_q8_0: scalar::vec_dot_q4_k_q8_0,
                vec_dot_f32: x86_64::vec_dot_f32_sse41,
                gemm_q8_0_q8_0: scalar::gemm_q8_0_q8_0,
                gemm_q4_k_q8_0: scalar::gemm_q4_k_q8_0,
                softmax_inplace: scalar::softmax_inplace,
                rmsnorm_f32: scalar::rmsnorm_f32,
                layernorm_f32: scalar::layernorm_f32,
                gelu_f32: scalar::gelu_f32,
                relu_f32: scalar::relu_f32,
                fft_radix2_512: mel::fft_radix2_512_scalar,
                mel_filterbank_dot: mel::mel_filterbank_dot_scalar,
                fft_r2c: fft::fft_r2c_scalar,
                imdct_window_ola: fft::imdct_window_ola_scalar,
                qmf_32: qmf::qmf_32_scalar,
                qmf_64: qmf::qmf_64_scalar,
                cdlms_256: x86_64::cdlms_256_sse41,
                i64_matrix_fir_iir: x86_64::i64_matrix_fir_iir_sse41,
                resample_polyphase: x86_64::resample_polyphase_sse41,
                r128_kweight_8ch: x86_64::r128_kweight_8ch_sse41,
                true_peak_4x: r128::true_peak_4x_scalar,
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
            fft_r2c: aarch64::fft_r2c,
            imdct_window_ola: aarch64::imdct_window_ola,
            qmf_32: aarch64::qmf_32,
            qmf_64: aarch64::qmf_64,
            cdlms_256: aarch64::cdlms_256,
            i64_matrix_fir_iir: aarch64::i64_matrix_fir_iir,
            resample_polyphase: aarch64::resample_polyphase,
            r128_kweight_8ch: aarch64::r128_kweight_8ch,
            true_peak_4x: aarch64::true_peak_4x,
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
        fft_r2c: fft::fft_r2c_scalar,
        imdct_window_ola: fft::imdct_window_ola_scalar,
        qmf_32: qmf::qmf_32_scalar,
        qmf_64: qmf::qmf_64_scalar,
        cdlms_256: lossless_int::cdlms_predict_update_256_scalar,
        i64_matrix_fir_iir: lossless_int::i64_matrix_fir_iir_scalar,
        resample_polyphase: resample::resample_polyphase_scalar,
        r128_kweight_8ch: r128::r128_kweight_8ch_scalar,
        true_peak_4x: r128::true_peak_4x_scalar,
    }
}
