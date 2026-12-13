//! Runtime CPUID dispatch (`plan/02`, section 1).
//!
//! One universal binary: `AVX-512` → `AVX2+FMA` → `ARM64 NEON` → portable
//! scalar, selected once into a [`KernelDispatch`] and shared through
//! [`dispatch()`].

use crate::MelFilterbank;
use crate::quants::{BlockQ4_0, BlockQ4_K, BlockQ8_0};

/// Host SIMD path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdPath {
    /// `AVX-512F` (+ `AVX-512BW` / `VNNI` when present), with `AVX2+FMA` implied.
    Avx512,
    /// `AVX2 + FMA + F16C` — the first-class path on the i5-6500.
    Avx2Fma,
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
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let fma = std::arch::is_x86_feature_detected!("fma");
            let f16c = std::arch::is_x86_feature_detected!("f16c");
            let avx512f = std::arch::is_x86_feature_detected!("avx512f");
            let avx512bw = std::arch::is_x86_feature_detected!("avx512bw");
            let avx512vnni = std::arch::is_x86_feature_detected!("avx512vnni");
            let path = if avx512f && avx2 && fma && f16c {
                SimdPath::Avx512
            } else if avx2 && fma && f16c {
                SimdPath::Avx2Fma
            } else {
                SimdPath::Scalar
            };
            Self {
                path,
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
            // NEON is baseline on aarch64.
            Self {
                path: SimdPath::Neon,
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
            Self {
                path: SimdPath::Scalar,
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
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ`.
pub type GemmFn<A, B> = unsafe fn(&[A], &[B], usize, usize, usize, &mut [f32]);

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
