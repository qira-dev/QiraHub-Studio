//! Runtime CPUID dispatch (`plan/02`, section 1).
//!
//! One universal binary: `AVX-512` (opt-in) → `AVX2+FMA` → `SSE4.1` → `ARM64 NEON`
//! → portable scalar, selected once into a [`KernelDispatch`] and shared through
//! [`dispatch()`].

use crate::MelFilterbank;
use crate::quants::{BlockQ4_0, BlockQ4_K, BlockQ8_0};
use crate::r128::R128KWeightState8Ch;

/// Host SIMD path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdPath {
    /// `AVX-512F` (+ `AVX-512BW` / `VNNI` when present), gated behind opt-in verification.
    Avx512,
    /// `AVX2 + FMA + F16C` — the default high-performance path on `x86_64`.
    Avx2Fma,
    /// `SSE4.1` fallback on `x86_64` when `AVX2+FMA` is unavailable.
    Sse41,
    /// AArch64 `NEON` (baseline on `aarch64`).
    Neon,
    /// Portable scalar Rust.
    Scalar,
}

impl SimdPath {
    /// Name used by `--print-caps` and the MCP capabilities resource.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512 => "AVX-512",
            Self::Avx2Fma => "AVX2+FMA",
            Self::Sse41 => "SSE4.1",
            Self::Neon => "NEON",
            Self::Scalar => "scalar",
        }
    }
}

/// What the host CPU and OS support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// Selected kernel path.
    pub path: SimdPath,
    /// `SSE4.1` (x86_64).
    pub sse41: bool,
    /// `AVX2` (x86_64).
    pub avx2: bool,
    /// `FMA` (x86_64).
    pub fma: bool,
    /// `F16C` half-precision convert (x86_64).
    pub f16c: bool,
    /// `AVX-512F` (x86_64).
    pub avx512f: bool,
    /// `AVX-512BW` (x86_64).
    pub avx512bw: bool,
    /// `AVX-512VNNI` (x86_64).
    pub avx512vnni: bool,
    /// `NEON` (aarch64, always true on that target).
    pub neon: bool,
}

impl Capabilities {
    /// Detects the host path with `CPUID` / `XGETBV` (via `std`, which performs
    /// the same checks, including OSXSAVE and `XCR0`).
    ///
    /// `AVX-512` is gated behind explicit opt-in (`QHS_ENABLE_AVX512=1`) so
    /// `AVX2+FMA` remains the default verified path on `x86_64`.
    #[must_use]
    pub fn detect() -> Self {
        let opt_in_avx512 = std::env::var_os("QHS_ENABLE_AVX512").is_some_and(|v| v == "1");
        Self::detect_with_avx512(opt_in_avx512)
    }

    /// Detects host capabilities with an explicit `AVX-512` opt-in flag.
    #[must_use]
    pub fn detect_with_avx512(enable_avx512: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let sse41 = std::arch::is_x86_feature_detected!("sse4.1");
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let fma = std::arch::is_x86_feature_detected!("fma");
            let f16c = std::arch::is_x86_feature_detected!("f16c");
            let avx512f = std::arch::is_x86_feature_detected!("avx512f");
            let avx512bw = std::arch::is_x86_feature_detected!("avx512bw");
            let avx512vnni = std::arch::is_x86_feature_detected!("avx512vnni");
            let path = if enable_avx512 && avx512f && avx2 && fma && f16c {
                SimdPath::Avx512
            } else if avx2 && fma && f16c {
                SimdPath::Avx2Fma
            } else if sse41 {
                SimdPath::Sse41
            } else {
                SimdPath::Scalar
            };
            Self {
                path,
                sse41,
                avx2,
                fma,
                f16c,
                avx512f,
                avx512bw,
                avx512vnni,
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = enable_avx512;
            // NEON is baseline on aarch64.
            Self {
                path: SimdPath::Neon,
                sse41: false,
                avx2: false,
                fma: false,
                f16c: false,
                avx512f: false,
                avx512bw: false,
                avx512vnni: false,
                neon: true,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = enable_avx512;
            Self {
                path: SimdPath::Scalar,
                sse41: false,
                avx2: false,
                fma: false,
                f16c: false,
                avx512f: false,
                avx512bw: false,
                avx512vnni: false,
                neon: false,
            }
        }
    }

    /// `AVX2+FMA+F16C` (or better) is available.
    #[must_use]
    pub const fn has_avx2_fma(&self) -> bool {
        matches!(self.path, SimdPath::Avx512 | SimdPath::Avx2Fma)
    }

    /// `SSE4.1` fallback is selected.
    #[must_use]
    pub const fn has_sse41(&self) -> bool {
        matches!(
            self.path,
            SimdPath::Avx512 | SimdPath::Avx2Fma | SimdPath::Sse41
        )
    }
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ`.
pub type GemmFn<A, B> = unsafe fn(&[A], &[B], usize, usize, usize, &mut [f32]);

/// Fused IMDCT + window + overlap-add function pointer.
pub type ImdctWindowOlaFn = unsafe fn(&[f32], &[f32], &mut [f32], &mut [f32]);

/// 32-band polyphase QMF synthesis function pointer.
pub type Qmf32Fn = unsafe fn(&mut [f32; 1024], &mut usize, &[f32; 32], &[f32; 512], &mut [f32; 32]);

/// 64-band polyphase QMF synthesis function pointer.
pub type Qmf64Fn = unsafe fn(&mut [f32; 1280], &mut usize, &[f32; 64], &[f32; 640], &mut [f32; 64]);

/// Polyphase rational resampler function pointer.
pub type ResamplePolyphaseFn =
    unsafe fn(&[f32], &[f32], usize, usize, u32, u32, &mut [f32]) -> usize;

/// 8-lane EBU R128 K-weighting IIR function pointer.
pub type R128KWeight8ChFn =
    unsafe fn(&mut [[f32; 8]], &mut R128KWeightState8Ch, &[f32; 5], &[f32; 5]);

/// Function table selected once per process.
pub struct KernelDispatch {
    /// Detected host capabilities.
    pub caps: Capabilities,
    /// `sum a·b` over `Q8_0` blocks.
    pub vec_dot_q8_0_q8_0: unsafe fn(&[BlockQ8_0], &[BlockQ8_0]) -> f32,
    /// `sum a·b` over `Q4_0` against `Q8_0`.
    pub vec_dot_q4_0_q8_0: unsafe fn(&[BlockQ4_0], &[BlockQ8_0]) -> f32,
    /// `sum a·b` over `Q4_K` against `Q8_0` (`b.len() == 8 * a.len()`).
    pub vec_dot_q4_k_q8_0: unsafe fn(&[BlockQ4_K], &[BlockQ8_0]) -> f32,
    /// `sum a[i]·b[i]` over `a.len()` `f32`s, any length and alignment.
    pub vec_dot_f32: unsafe fn(&[f32], &[f32]) -> f32,
    /// `C[m×n] = A[m×k] · B[n×k]ᵀ`, `A`/`B` are `Q8_0`.
    pub gemm_q8_0_q8_0: GemmFn<BlockQ8_0, BlockQ8_0>,
    /// `C[m×n] = A[m×k] · B[n×k]ᵀ`, `A` is `Q8_0` and `B` is `Q4_K`.
    pub gemm_q4_k_q8_0: GemmFn<BlockQ8_0, BlockQ4_K>,
    /// Softmax, in place.
    pub softmax_inplace: unsafe fn(&mut [f32]),
    /// RMSNorm, in place.
    pub rmsnorm_f32: unsafe fn(&mut [f32], &[f32], f32),
    /// LayerNorm, in place.
    pub layernorm_f32: unsafe fn(&mut [f32], &[f32], &[f32], f32),
    /// GELU (tanh approximation), in place.
    pub gelu_f32: unsafe fn(&mut [f32]),
    /// ReLU, in place.
    pub relu_f32: unsafe fn(&mut [f32]),
    /// 512-point real FFT (zero-padded real input).
    pub fft_radix2_512: unsafe fn(&[f32], &mut [f32], &mut [f32]),
    /// Sparse mel projection of a power/magnitude spectrum.
    pub mel_filterbank_dot: unsafe fn(&[f32], &MelFilterbank, &mut [f32]),
    /// Real-to-Complex (`N/2`-packed) FFT for `N in 32..=4096`.
    pub fft_r2c: unsafe fn(&[f32], &mut [f32], &mut [f32]),
    /// Fused IMDCT + KBD/Sine window + overlap-add.
    pub imdct_window_ola: ImdctWindowOlaFn,
    /// 32-band polyphase QMF synthesis (DTS Core).
    pub qmf_32: Qmf32Fn,
    /// 64-band polyphase QMF synthesis (DTS X96 + Atmos JOC).
    pub qmf_64: Qmf64Fn,
    /// 256-tap `wrapping_i32` CDLMS predict + sign-LMS update (WMA Lossless).
    pub cdlms_256: unsafe fn(&mut [i32; 256], &[i32; 256], i32, u32) -> i32,
    /// `i64` accumulator FIR/IIR/matrix dot product (TrueHD/MLP & DTS-HD XLL).
    pub i64_matrix_fir_iir: unsafe fn(&[i32], &[i32], u32) -> i32,
    /// 32/64-tap Kaiser polyphase rational resampler.
    pub resample_polyphase: ResamplePolyphaseFn,
    /// 8-lane parallel EBU R128 K-weighting IIR.
    pub r128_kweight_8ch: R128KWeight8ChFn,
    /// 4-phase polyphase 4x TruePeak oversampling.
    pub true_peak_4x: unsafe fn(&[f32]) -> f32,
}

impl KernelDispatch {
    /// Detects the host and returns the matching kernel table.
    #[must_use]
    pub fn detect() -> Self {
        let caps = Capabilities::detect();
        crate::build_dispatch(caps)
    }
}

static DISPATCH: std::sync::OnceLock<KernelDispatch> = std::sync::OnceLock::new();

/// The process-wide kernel table, detected on first use.
#[must_use]
pub fn dispatch() -> &'static KernelDispatch {
    DISPATCH.get_or_init(KernelDispatch::detect)
}
