//! `core::arch::asm!` kernels for `x86_64` (`plan/02`, sections 2–4).
//!
//! Quantized integer dots accumulate in `i32` (`vpmovsxbw`/`vpmovzxbw` +
//! `vpmaddwd`) before the `f32` scale — the bit-exactness contract with the
//! scalar oracles. F32 kernels process 8 lanes per `ymm` with a scalar tail
//! so misaligned lengths (`1, 7, 31, 33, 255, …`) are exercised.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::MelFilterbank;
use crate::quants::{BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_K, QK8_0, get_scale_min_k4};

/// `sum a·b` over `Q8_0` blocks on `AVX2+FMA+F16C`.
///
/// # Safety
/// The host must support `avx2`, `fma` and `f16c`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q8_0_q8_0(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut out = 0.0f32;
    let a = a.as_ptr().cast::<u8>();
    let b = b.as_ptr().cast::<u8>();
    // SAFETY: `n` 34-byte blocks are valid at `a`/`b`; AVX2+FMA+F16C host.
    unsafe {
        core::arch::asm!(
            "

            vpxor   xmm0, xmm0, xmm0
            test    rcx, rcx
            jz      4f

            prefetcht0 [rax + 68]
            prefetcht0 [rdx + 68]

            3:
            movzx   r8d,  word ptr [rax]
            movzx   r9d,  word ptr [rdx]
            vmovd   xmm1, r8d
            vmovd   xmm2, r9d
            vcvtph2ps xmm1, xmm1
            vcvtph2ps xmm2, xmm2
            vmulss  xmm1, xmm1, xmm2

            vpmovsxbw ymm2, [rax + 2]
            vpmovsxbw ymm3, [rax + 18]
            vpmovsxbw ymm4, [rdx + 2]
            vpmovsxbw ymm5, [rdx + 18]
            vpmaddwd ymm2, ymm2, ymm4
            vpmaddwd ymm3, ymm3, ymm5

            vextracti128 xmm4, ymm2, 1
            vextracti128 xmm5, ymm3, 1
            vpaddd  xmm2, xmm2, xmm4
            vpaddd  xmm3, xmm3, xmm5
            vpaddd  xmm2, xmm2, xmm3
            vphaddd xmm2, xmm2, xmm2
            vphaddd xmm2, xmm2, xmm2
            vcvtdq2ps xmm2, xmm2
            vmulss  xmm1, xmm1, xmm2
            vaddss  xmm0, xmm0, xmm1

            add     rax, 34
            add     rdx, 34
            dec     rcx
            jnz     3b

            4:
            vmovss  dword ptr [r11], xmm0
            vzeroupper
            ",
            in("rax") a,
            in("rdx") b,
            in("rcx") n,
            in("r11") core::ptr::addr_of_mut!(out),
            lateout("rax") _,
            lateout("rdx") _,
            lateout("rcx") _,
            lateout("r8") _,
            lateout("r9") _,
            lateout("xmm0") _,
            lateout("xmm1") _,
            out("ymm2") _,
            out("ymm3") _,
            out("ymm4") _,
            out("ymm5") _,
            options(nostack),
        );
    }
    out
}

/// `sum a·b` over `f32` slices on `AVX2+FMA`, any length, any alignment.
///
/// The inner product of the polyphase resampler (`qhs-media`): one filter
/// phase against a window of samples, 128 at a time. Four accumulators keep
/// the fused multiply-adds independent of each other, then the 32 lanes are
/// folded in a tree. A scalar tail covers what is not a whole 32-float round.
///
/// # Safety
/// `a` and `b` must hold at least `a.len()` readable `f32`s each; the host
/// must support `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut out = 0.0f32;
    let vec32_end = n - n % 32;
    let vec8_end = n - n % 8;
    // Intel syntax, destination first: `vfmadd231ps acc, x, y` is
    // `acc += x * y`.
    // SAFETY: reads whole 32-byte vectors up to `vec8_end` of `a` and `b`;
    // AVX2+FMA host.
    unsafe {
        core::arch::asm!(
            "
            vxorps  ymm0, ymm0, ymm0
            vxorps  ymm1, ymm1, ymm1
            vxorps  ymm2, ymm2, ymm2
            vxorps  ymm3, ymm3, ymm3
            xor     r9, r9
            test    rcx, rcx
            jz      4f
            3:
            vmovups ymm4, [rax + r9*4]
            vmovups ymm5, [rdx + r9*4]
            vfmadd231ps ymm0, ymm4, ymm5
            vmovups ymm4, [rax + r9*4 + 32]
            vmovups ymm5, [rdx + r9*4 + 32]
            vfmadd231ps ymm1, ymm4, ymm5
            vmovups ymm4, [rax + r9*4 + 64]
            vmovups ymm5, [rdx + r9*4 + 64]
            vfmadd231ps ymm2, ymm4, ymm5
            vmovups ymm4, [rax + r9*4 + 96]
            vmovups ymm5, [rdx + r9*4 + 96]
            vfmadd231ps ymm3, ymm4, ymm5
            add     r9, 32
            cmp     r9, rcx
            jb      3b
            4:
            cmp     r9, r8
            jae     5f
            6:
            vmovups ymm4, [rax + r9*4]
            vmovups ymm5, [rdx + r9*4]
            vfmadd231ps ymm0, ymm4, ymm5
            add     r9, 8
            cmp     r9, r8
            jb      6b
            5:
            vaddps  ymm0, ymm0, ymm1
            vaddps  ymm2, ymm2, ymm3
            vaddps  ymm0, ymm0, ymm2
            vextractf128 xmm1, ymm0, 1
            vaddps  xmm0, xmm0, xmm1
            vhaddps xmm0, xmm0, xmm0
            vhaddps xmm0, xmm0, xmm0
            vmovss  dword ptr [r11], xmm0
            vzeroupper
            ",
            in("rax") a.as_ptr(),
            in("rdx") b.as_ptr(),
            in("rcx") vec32_end,
            in("r8") vec8_end,
            in("r11") core::ptr::addr_of_mut!(out),
            lateout("rax") _,
            lateout("rdx") _,
            lateout("rcx") _,
            lateout("r8") _,
            out("r9") _,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            out("ymm4") _,
            out("ymm5") _,
            options(nostack),
        );
    }
    // SAFETY: indices `vec8_end..n` are in bounds of both slices.
    unsafe {
        for i in vec8_end..n {
            out += *a.get_unchecked(i) * *b.get_unchecked(i);
        }
    }
    out
}

/// `i32` dot of 32 `i8`s on `AVX2`.
///
/// # Safety
/// `a` and `b` must be valid for 32 bytes; AVX2 host.
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_32(a: *const i8, b: *const i8) -> i32 {
    let mut out = 0i32;
    // SAFETY: 32 bytes at `a` and `b`; AVX2 host.
    unsafe {
        core::arch::asm!(
            "
            vpmovsxbw ymm0, [rdi]
            vpmovsxbw ymm1, [rdi + 16]
            vpmovsxbw ymm2, [rsi]
            vpmovsxbw ymm3, [rsi + 16]
            vpmaddwd ymm0, ymm0, ymm2
            vpmaddwd ymm1, ymm1, ymm3
            vpaddd  ymm0, ymm0, ymm1
            vextracti128 xmm1, ymm0, 1
            vpaddd  xmm0, xmm0, xmm1
            vphaddd xmm0, xmm0, xmm0
            vphaddd xmm0, xmm0, xmm0
            vmovd   r8d, xmm0
            mov     dword ptr [r11], r8d
            vzeroupper
            ",
            in("rdi") a,
            in("rsi") b,
            in("r11") core::ptr::addr_of_mut!(out),
            lateout("rdi") _,
            lateout("rsi") _,
            lateout("r8") _,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            options(nostack),
        );
    }
    out
}

/// `sum a·b` over `Q4_0` against `Q8_0` on `AVX2`.
///
/// # Safety
/// The host must support `avx2`, `fma` and `f16c`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q4_0_q8_0(a: &[BlockQ4_0], b: &[BlockQ8_0]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        let mut qs = [0i8; 32];
        for l in 0..32 {
            qs[l] = a[i].nibble(l) as i8 - 8;
        }
        // SAFETY: 32-byte blocks; AVX2 host.
        let sumi = unsafe { dot_i8_32(qs.as_ptr(), b[i].qs.as_ptr()) };
        acc += a[i].scale() * b[i].scale() * sumi as f32;
    }
    acc
}

/// `sum a·b` over `Q4_K` against `Q8_0` on `AVX2`.
///
/// Each `Q4_K` super-block (256 weights) consumes the next eight `Q8_0`
/// blocks, so `b.len()` must be at least `8 * a.len()`.
///
/// # Safety
/// The host must support `avx2`, `fma` and `f16c`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q4_k_q8_0(a: &[BlockQ4_K], b: &[BlockQ8_0]) -> f32 {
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
            let dj = d * sc as f32;
            let mj = dmin * mn as f32;
            let mut qs = [0i8; 32];
            for l in 0..32 {
                qs[l] = a[i].nibble(j, l) as i8 - 8;
            }
            // SAFETY: 32-byte blocks; AVX2 host.
            let mut sumq = 0i32;
            for l in 0..32 {
                sumq += i32::from(b[i * 8 + j].qs[l]);
            }
            let sumi = unsafe { dot_i8_32(qs.as_ptr(), b[i * 8 + j].qs.as_ptr()) };
            acc += d8 * (dj * sumi as f32 - mj * sumq as f32);
        }
    }
    acc
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ` on `AVX2`, cache-tiled, 1×4 register block.
///
/// # Safety
/// The host must support `avx2`, `fma` and `f16c`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm_q8_0_q8_0(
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
    // SAFETY: dimensions checked; AVX2 host.
    unsafe {
        const JT: usize = 64;
        for i in 0..m {
            let a_row = a.as_ptr().add(i * kb);
            for j0 in (0..n).step_by(JT) {
                let jt = JT.min(n - j0);
                let mut j = j0;
                while j + 4 <= j0 + jt {
                    let b_panel = b.as_ptr().add(j * kb);
                    let out = c.as_mut_ptr().add(i * n + j);
                    gemm_1x4_q8_0(a_row, b_panel, kb, out);
                    j += 4;
                }
                while j < j0 + jt {
                    let dot = vec_dot_q8_0_q8_0(
                        std::slice::from_raw_parts(a_row, kb),
                        std::slice::from_raw_parts(b.as_ptr().add(j * kb), kb),
                    );
                    *c.as_mut_ptr().add(i * n + j) = dot;
                    j += 1;
                }
            }
        }
    }
}

/// `C[m×n] = A[m×k] · B[n×k]ᵀ`, `A` is `Q8_0` and `B` is `Q4_K`, on `AVX2`.
///
/// # Safety
/// The host must support `avx2`, `fma` and `f16c`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm_q4_k_q8_0(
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
    // SAFETY: dimensions checked; AVX2 host.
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

/// One `A` row against four consecutive `B` rows (`Q8_0`).
///
/// Entry registers: `rdi = a`, `rsi = b`, `rcx = kb`, `rdx = row stride (bytes)`,
/// `r11 = out` (four `f32`s).
///
/// # Safety
/// `a` is `kb` `Q8_0` blocks; `b` is four consecutive rows of `kb` blocks;
/// `out` is four `f32`s; AVX2 host.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_1x4_q8_0(a: *const BlockQ8_0, b: *const BlockQ8_0, kb: usize, out: *mut f32) {
    let a = a.cast::<u8>();
    let b = b.cast::<u8>();
    let row = kb * 34;
    // SAFETY: caller checked lengths; AVX2 host.
    unsafe {
        core::arch::asm!(
            "

            vpxor   xmm0, xmm0, xmm0
            vpxor   xmm8, xmm8, xmm8
            vpxor   xmm9, xmm9, xmm9
            vpxor   xmm10, xmm10, xmm10

            mov     rax, rdi

            test    rcx, rcx
            jz      4f

            3:
            movzx   r8d,  word ptr [rax]
            vmovd   xmm1, r8d
            vcvtph2ps xmm1, xmm1

            vpmovsxbw ymm14, [rax + 2]
            vpmovsxbw ymm15, [rax + 18]

            /* row 0 */
            movzx   r8d,  word ptr [rsi]
            vmovd   xmm2, r8d
            vcvtph2ps xmm2, xmm2
            vmulss  xmm6, xmm1, xmm2
            vpmovsxbw ymm2, [rsi + 2]
            vpmovsxbw ymm3, [rsi + 18]
            vpmaddwd ymm2, ymm14, ymm2
            vpmaddwd ymm3, ymm15, ymm3
            vextracti128 xmm4, ymm2, 1
            vextracti128 xmm5, ymm3, 1
            vpaddd  xmm2, xmm2, xmm4
            vpaddd  xmm3, xmm3, xmm5
            vpaddd  xmm2, xmm2, xmm3
            vphaddd xmm2, xmm2, xmm2
            vphaddd xmm2, xmm2, xmm2
            vcvtdq2ps xmm2, xmm2
            vmulss  xmm2, xmm2, xmm6
            vaddss  xmm0, xmm0, xmm2

            /* row 1 */
            movzx   r8d,  word ptr [rsi + rdx]
            vmovd   xmm2, r8d
            vcvtph2ps xmm2, xmm2
            vmulss  xmm6, xmm1, xmm2
            vpmovsxbw ymm2, [rsi + rdx + 2]
            vpmovsxbw ymm3, [rsi + rdx + 18]
            vpmaddwd ymm2, ymm14, ymm2
            vpmaddwd ymm3, ymm15, ymm3
            vextracti128 xmm4, ymm2, 1
            vextracti128 xmm5, ymm3, 1
            vpaddd  xmm2, xmm2, xmm4
            vpaddd  xmm3, xmm3, xmm5
            vpaddd  xmm2, xmm2, xmm3
            vphaddd xmm2, xmm2, xmm2
            vphaddd xmm2, xmm2, xmm2
            vcvtdq2ps xmm2, xmm2
            vmulss  xmm2, xmm2, xmm6
            vaddss  xmm8, xmm8, xmm2

            /* row 2 */
            lea     r9, [rdx + rdx]
            movzx   r8d,  word ptr [rsi + r9]
            vmovd   xmm2, r8d
            vcvtph2ps xmm2, xmm2
            vmulss  xmm6, xmm1, xmm2
            vpmovsxbw ymm2, [rsi + r9 + 2]
            vpmovsxbw ymm3, [rsi + r9 + 18]
            vpmaddwd ymm2, ymm14, ymm2
            vpmaddwd ymm3, ymm15, ymm3
            vextracti128 xmm4, ymm2, 1
            vextracti128 xmm5, ymm3, 1
            vpaddd  xmm2, xmm2, xmm4
            vpaddd  xmm3, xmm3, xmm5
            vpaddd  xmm2, xmm2, xmm3
            vphaddd xmm2, xmm2, xmm2
            vphaddd xmm2, xmm2, xmm2
            vcvtdq2ps xmm2, xmm2
            vmulss  xmm2, xmm2, xmm6
            vaddss  xmm9, xmm9, xmm2

            /* row 3 */
            lea     r9, [r9 + rdx]
            movzx   r8d,  word ptr [rsi + r9]
            vmovd   xmm2, r8d
            vcvtph2ps xmm2, xmm2
            vmulss  xmm6, xmm1, xmm2
            vpmovsxbw ymm2, [rsi + r9 + 2]
            vpmovsxbw ymm3, [rsi + r9 + 18]
            vpmaddwd ymm2, ymm14, ymm2
            vpmaddwd ymm3, ymm15, ymm3
            vextracti128 xmm4, ymm2, 1
            vextracti128 xmm5, ymm3, 1
            vpaddd  xmm2, xmm2, xmm4
            vpaddd  xmm3, xmm3, xmm5
            vpaddd  xmm2, xmm2, xmm3
            vphaddd xmm2, xmm2, xmm2
            vphaddd xmm2, xmm2, xmm2
            vcvtdq2ps xmm2, xmm2
            vmulss  xmm2, xmm2, xmm6
            vaddss  xmm10, xmm10, xmm2

            add     rax, 34
            add     rsi, 34
            dec     rcx
            jnz     3b

            4:
            vmovss  dword ptr [r11], xmm0
            vmovss  dword ptr [r11 + 4], xmm8
            vmovss  dword ptr [r11 + 8], xmm9
            vmovss  dword ptr [r11 + 12], xmm10
            vzeroupper
            ",
            in("rdi") a,
            in("rsi") b,
            in("rcx") kb,
            in("rdx") row,
            in("r11") out,
            lateout("rax") _,
            lateout("rsi") _,
            lateout("rcx") _,
            lateout("rdx") _,
            lateout("r8") _,
            lateout("r9") _,
            lateout("xmm0") _,
            lateout("xmm1") _,
            out("ymm2") _,
            out("ymm3") _,
            out("ymm4") _,
            out("ymm5") _,
            lateout("xmm6") _,
            lateout("xmm8") _,
            lateout("xmm9") _,
            lateout("xmm10") _,
            out("ymm14") _,
            out("ymm15") _,
            options(nostack),
        );
    }
}

/// ReLU, in place, on `AVX2`.
///
/// # Safety
/// The host must support `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn relu_f32(x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let p = x.as_mut_ptr();
    let vec_end = n - n % 8;
    // SAFETY: `vec_end` whole vectors inside `x`; AVX2 host.
    unsafe {
        core::arch::asm!(
            "
            vpxor   ymm1, ymm1, ymm1
            xor     rcx, rcx
            test    rdx, rdx
            je      4f
            3:
            vmaxps  ymm0, ymm1, [rdi + rcx*4]
            vmovups [rdi + rcx*4], ymm0
            add     rcx, 8
            cmp     rcx, rdx
            jb      3b
            4:
            vzeroupper
            ",
            in("rdi") p,
            in("rdx") vec_end,
            lateout("rdi") _,
            lateout("rdx") _,
            lateout("rcx") _,
            lateout("ymm0") _,
            lateout("ymm1") _,
            options(nostack),
        );
    }
    // SAFETY: indices `vec_end..n` are in bounds.
    unsafe {
        for v in std::slice::from_raw_parts_mut(p.add(vec_end), n - vec_end) {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
}

#[repr(C, align(32))]
struct ExpConsts {
    clamp_lo: [f32; 8],
    clamp_hi: [f32; 8],
    log2e: [f32; 8],
    ln2_hi: [f32; 8],
    ln2_lo: [f32; 8],
    c5: [f32; 8],
    c4: [f32; 8],
    c3: [f32; 8],
    c2: [f32; 8],
    c1: [f32; 8],
    c0: [f32; 8],
    one: [f32; 8],
    bias127: [i32; 8],
    gelu_k: [f32; 8],
    gelu_c: [f32; 8],
}

static EXP_CONSTS: ExpConsts = ExpConsts {
    clamp_lo: [-87.336_54; 8],
    clamp_hi: [88.0; 8],
    log2e: [std::f32::consts::LOG2_E; 8],
    ln2_hi: [0.693_145_75; 8],
    ln2_lo: [1.428_606_8e-6; 8],
    c5: [1.987_569_1e-4; 8],
    c4: [1.398_199_9e-3; 8],
    c3: [8.333_452e-3; 8],
    c2: [4.166_579_6e-2; 8],
    c1: [1.666_666_5e-1; 8],
    c0: [0.5; 8],
    one: [1.0; 8],
    bias127: [127; 8],
    gelu_k: [-1.595_769_2; 8], // -2 * sqrt(2 / pi)
    gelu_c: [0.044_715; 8],
};

/// GELU (tanh approximation), in place, on `AVX2+FMA`.
///
/// `gelu(x) = x / (1 + exp(-2 · 0.79788456 · (x + 0.044715 · x³)))`.
///
/// # Safety
/// The host must support `avx2`, `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gelu_f32(x: &mut [f32]) {
    let n = x.len();
    let vec_end = n - n % 8;
    if vec_end > 0 {
        let p = x.as_mut_ptr();
        let c = core::ptr::addr_of!(EXP_CONSTS).cast::<u8>();
        // SAFETY: `vec_end` whole 8-float vectors inside `x`; AVX2+FMA host.
        unsafe {
            core::arch::asm!(
                "
                xor     rcx, rcx
                3:
                vmovups ymm4, [rdi + rcx*4]
                vmulps  ymm0, ymm4, ymm4
                vmulps  ymm0, ymm0, ymm4
                vmovaps ymm1, [r8 + 448]
                vfmadd213ps ymm0, ymm1, ymm4
                vmulps  ymm0, ymm0, [r8 + 416]
                vmaxps  ymm0, ymm0, [r8 + 0]
                vminps  ymm0, ymm0, [r8 + 32]
                vmulps  ymm1, ymm0, [r8 + 64]
                vroundps ymm1, ymm1, 0
                vfnmadd231ps ymm0, ymm1, [r8 + 96]
                vfnmadd231ps ymm0, ymm1, [r8 + 128]
                vmovaps ymm2, [r8 + 160]
                vfmadd213ps ymm2, ymm0, [r8 + 192]
                vfmadd213ps ymm2, ymm0, [r8 + 224]
                vfmadd213ps ymm2, ymm0, [r8 + 256]
                vfmadd213ps ymm2, ymm0, [r8 + 288]
                vfmadd213ps ymm2, ymm0, [r8 + 320]
                vmulps  ymm3, ymm0, ymm0
                vfmadd213ps ymm2, ymm3, ymm0
                vaddps  ymm2, ymm2, [r8 + 352]
                vcvtps2dq ymm1, ymm1
                vpaddd  ymm1, ymm1, [r8 + 384]
                vpslld  ymm1, ymm1, 23
                vmulps  ymm0, ymm2, ymm1
                vaddps  ymm0, ymm0, [r8 + 352]
                vdivps  ymm4, ymm4, ymm0
                vmovups [rdi + rcx*4], ymm4
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vzeroupper
                ",
                in("rdi") p,
                in("rdx") vec_end,
                in("r8") c,
                lateout("rdi") _,
                lateout("rdx") _,
                lateout("r8") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                options(nostack),
            );
        }
    }
    for v in &mut x[vec_end..] {
        *v = crate::scalar::gelu_scalar(*v);
    }
}

/// Softmax, in place, on `AVX2+FMA`.
///
/// # Safety
/// The host must support `avx2`, `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn softmax_inplace(x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    if x.iter().any(|v| v.is_nan()) {
        x.fill(f32::NAN);
        return;
    }
    let vec_end = n - n % 8;
    let p = x.as_mut_ptr();
    let mut max = f32::NEG_INFINITY;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 8-float vectors inside `x`; AVX2 host.
        unsafe {
            core::arch::asm!(
                "
                vbroadcastss ymm0, dword ptr [r11]
                xor     rcx, rcx
                3:
                vmaxps  ymm0, ymm0, [rdi + rcx*4]
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vextractf128 xmm1, ymm0, 1
                vmaxps  xmm0, xmm0, xmm1
                vpermilps xmm1, xmm0, 0x4E
                vmaxps  xmm0, xmm0, xmm1
                vpermilps xmm1, xmm0, 0xB1
                vmaxps  xmm0, xmm0, xmm1
                vmovss  dword ptr [r11], xmm0
                vzeroupper
                ",
                in("rdi") p,
                in("rdx") vec_end,
                in("r11") core::ptr::addr_of_mut!(max),
                lateout("rdi") _,
                lateout("rdx") _,
                lateout("r11") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                options(nostack),
            );
        }
    }
    for &v in &x[vec_end..] {
        if v > max {
            max = v;
        }
    }
    if max == f32::NEG_INFINITY {
        x.fill(1.0 / n as f32);
        return;
    }
    if max == f32::INFINITY {
        let n_inf = x.iter().filter(|&&v| v == f32::INFINITY).count();
        let prob = 1.0 / n_inf as f32;
        for v in x.iter_mut() {
            *v = if *v == f32::INFINITY { prob } else { 0.0 };
        }
        return;
    }

    let mut sum_vec = 0.0f32;
    if vec_end > 0 {
        let c = core::ptr::addr_of!(EXP_CONSTS).cast::<u8>();
        // SAFETY: `vec_end` whole 8-float vectors inside `x`; AVX2+FMA host.
        unsafe {
            core::arch::asm!(
                "
                vbroadcastss ymm5, dword ptr [r9]
                vxorps  ymm6, ymm6, ymm6
                xor     rcx, rcx
                3:
                vmovups ymm0, [rdi + rcx*4]
                vsubps  ymm0, ymm0, ymm5
                vmaxps  ymm0, ymm0, [r8 + 0]
                vminps  ymm0, ymm0, [r8 + 32]
                vmulps  ymm1, ymm0, [r8 + 64]
                vroundps ymm1, ymm1, 0
                vfnmadd231ps ymm0, ymm1, [r8 + 96]
                vfnmadd231ps ymm0, ymm1, [r8 + 128]
                vmovaps ymm2, [r8 + 160]
                vfmadd213ps ymm2, ymm0, [r8 + 192]
                vfmadd213ps ymm2, ymm0, [r8 + 224]
                vfmadd213ps ymm2, ymm0, [r8 + 256]
                vfmadd213ps ymm2, ymm0, [r8 + 288]
                vfmadd213ps ymm2, ymm0, [r8 + 320]
                vmulps  ymm3, ymm0, ymm0
                vfmadd213ps ymm2, ymm3, ymm0
                vaddps  ymm2, ymm2, [r8 + 352]
                vcvtps2dq ymm1, ymm1
                vpaddd  ymm1, ymm1, [r8 + 384]
                vpslld  ymm1, ymm1, 23
                vmulps  ymm0, ymm2, ymm1
                vmovups [rdi + rcx*4], ymm0
                vaddps  ymm6, ymm6, ymm0
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vextractf128 xmm0, ymm6, 1
                vaddps  xmm0, xmm0, xmm6
                vhaddps xmm0, xmm0, xmm0
                vhaddps xmm0, xmm0, xmm0
                vmovss  dword ptr [r11], xmm0
                vzeroupper
                ",
                in("rdi") p,
                in("rdx") vec_end,
                in("r8") c,
                in("r9") core::ptr::addr_of!(max),
                in("r11") core::ptr::addr_of_mut!(sum_vec),
                lateout("rdi") _,
                lateout("rdx") _,
                lateout("r8") _,
                lateout("r9") _,
                lateout("r11") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm5") _,
                out("ymm6") _,
                options(nostack),
            );
        }
    }
    let mut sum = f64::from(sum_vec);
    for v in &mut x[vec_end..] {
        let e = (f64::from(*v) - f64::from(max)).exp();
        *v = e as f32;
        sum += e;
    }
    let inv = (1.0 / sum) as f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 8-float vectors inside `x`; AVX2 host.
        unsafe {
            core::arch::asm!(
                "
                vbroadcastss ymm1, dword ptr [r9]
                xor     rcx, rcx
                3:
                vmovups ymm0, [rdi + rcx*4]
                vmulps  ymm0, ymm0, ymm1
                vmovups [rdi + rcx*4], ymm0
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vzeroupper
                ",
                in("rdi") p,
                in("rdx") vec_end,
                in("r9") core::ptr::addr_of!(inv),
                lateout("rdi") _,
                lateout("rdx") _,
                lateout("r9") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                options(nostack),
            );
        }
    }
    for v in &mut x[vec_end..] {
        *v *= inv;
    }
}

/// RMSNorm, in place, on `AVX2+FMA`.
///
/// # Safety
/// The host must support `avx2`, `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rmsnorm_f32(x: &mut [f32], weight: &[f32], eps: f32) {
    assert!(weight.len() >= x.len(), "weight length < x length");
    let n = x.len();
    if n == 0 {
        return;
    }
    let vec_end = n - n % 8;
    let p = x.as_mut_ptr();
    let mut ss_vec = 0.0f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 8-float vectors inside `x`; AVX2+FMA host.
        unsafe {
            core::arch::asm!(
                "
                vxorps  ymm0, ymm0, ymm0
                xor     rcx, rcx
                3:
                vmovups ymm1, [rdi + rcx*4]
                vfmadd231ps ymm0, ymm1, ymm1
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vextractf128 xmm1, ymm0, 1
                vaddps  xmm0, xmm0, xmm1
                vhaddps xmm0, xmm0, xmm0
                vhaddps xmm0, xmm0, xmm0
                vmovss  dword ptr [r11], xmm0
                vzeroupper
                ",
                in("rdi") p,
                in("rdx") vec_end,
                in("r11") core::ptr::addr_of_mut!(ss_vec),
                lateout("rdi") _,
                lateout("rdx") _,
                lateout("r11") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                options(nostack),
            );
        }
    }
    let mut ss = f64::from(ss_vec);
    for &v in &x[vec_end..] {
        ss += f64::from(v) * f64::from(v);
    }
    let inv = (1.0 / (ss / n as f64 + f64::from(eps)).sqrt()) as f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 8-float vectors inside `x` and `weight`; AVX2 host.
        unsafe {
            core::arch::asm!(
                "
                vbroadcastss ymm2, dword ptr [r9]
                xor     rcx, rcx
                3:
                vmovups ymm0, [rdi + rcx*4]
                vmovups ymm1, [rsi + rcx*4]
                vmulps  ymm0, ymm0, ymm2
                vmulps  ymm0, ymm0, ymm1
                vmovups [rdi + rcx*4], ymm0
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vzeroupper
                ",
                in("rdi") p,
                in("rsi") weight.as_ptr(),
                in("rdx") vec_end,
                in("r9") core::ptr::addr_of!(inv),
                lateout("rdi") _,
                lateout("rsi") _,
                lateout("rdx") _,
                lateout("r9") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                options(nostack),
            );
        }
    }
    for (v, &g) in x[vec_end..].iter_mut().zip(&weight[vec_end..]) {
        *v *= inv * g;
    }
}

/// LayerNorm, in place, on `AVX2+FMA`.
///
/// # Safety
/// The host must support `avx2`, `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn layernorm_f32(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    assert!(
        weight.len() >= x.len() && bias.len() >= x.len(),
        "weight/bias length < x length"
    );
    let n = x.len();
    if n == 0 {
        return;
    }
    let vec_end = n - n % 8;
    let p = x.as_mut_ptr();
    let mut sum_vec = 0.0f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 8-float vectors inside `x`; AVX2 host.
        unsafe {
            core::arch::asm!(
                "
                vxorps  ymm0, ymm0, ymm0
                xor     rcx, rcx
                3:
                vaddps  ymm0, ymm0, [rdi + rcx*4]
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vextractf128 xmm1, ymm0, 1
                vaddps  xmm0, xmm0, xmm1
                vhaddps xmm0, xmm0, xmm0
                vhaddps xmm0, xmm0, xmm0
                vmovss  dword ptr [r11], xmm0
                vzeroupper
                ",
                in("rdi") p,
                in("rdx") vec_end,
                in("r11") core::ptr::addr_of_mut!(sum_vec),
                lateout("rdi") _,
                lateout("rdx") _,
                lateout("r11") _,
                out("rcx") _,
                out("ymm0") _,
                out("xmm1") _,
                options(nostack),
            );
        }
    }
    let mut sum = f64::from(sum_vec);
    for &v in &x[vec_end..] {
        sum += f64::from(v);
    }
    let mean = (sum / n as f64) as f32;

    let mut var_vec = 0.0f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 8-float vectors inside `x`; AVX2+FMA host.
        unsafe {
            core::arch::asm!(
                "
                vbroadcastss ymm2, dword ptr [r9]
                vxorps  ymm0, ymm0, ymm0
                xor     rcx, rcx
                3:
                vmovups ymm1, [rdi + rcx*4]
                vsubps  ymm1, ymm1, ymm2
                vfmadd231ps ymm0, ymm1, ymm1
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vextractf128 xmm1, ymm0, 1
                vaddps  xmm0, xmm0, xmm1
                vhaddps xmm0, xmm0, xmm0
                vhaddps xmm0, xmm0, xmm0
                vmovss  dword ptr [r11], xmm0
                vzeroupper
                ",
                in("rdi") p,
                in("rdx") vec_end,
                in("r9") core::ptr::addr_of!(mean),
                in("r11") core::ptr::addr_of_mut!(var_vec),
                lateout("rdi") _,
                lateout("rdx") _,
                lateout("r9") _,
                lateout("r11") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                options(nostack),
            );
        }
    }
    let mut var = f64::from(var_vec);
    for &v in &x[vec_end..] {
        let d = f64::from(v) - f64::from(mean);
        var += d * d;
    }
    let inv = (1.0 / (var / n as f64 + f64::from(eps)).sqrt()) as f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 8-float vectors inside `x`, `weight`, `bias`; AVX2+FMA host.
        unsafe {
            core::arch::asm!(
                "
                vbroadcastss ymm3, dword ptr [r9]
                vbroadcastss ymm4, dword ptr [r10]
                xor     rcx, rcx
                3:
                vmovups ymm0, [rdi + rcx*4]
                vsubps  ymm0, ymm0, ymm3
                vmulps  ymm0, ymm0, ymm4
                vmovups ymm1, [rsi + rcx*4]
                vmovups ymm2, [r8 + rcx*4]
                vfmadd213ps ymm0, ymm1, ymm2
                vmovups [rdi + rcx*4], ymm0
                add     rcx, 8
                cmp     rcx, rdx
                jb      3b
                vzeroupper
                ",
                in("rdi") p,
                in("rsi") weight.as_ptr(),
                in("r8") bias.as_ptr(),
                in("rdx") vec_end,
                in("r9") core::ptr::addr_of!(mean),
                in("r10") core::ptr::addr_of!(inv),
                lateout("rdi") _,
                lateout("rsi") _,
                lateout("r8") _,
                lateout("rdx") _,
                lateout("r9") _,
                lateout("r10") _,
                out("rcx") _,
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                options(nostack),
            );
        }
    }
    for ((v, &g), &b) in x[vec_end..]
        .iter_mut()
        .zip(&weight[vec_end..])
        .zip(&bias[vec_end..])
    {
        *v = (*v - mean) * inv * g + b;
    }
}

/// 512-point radix-2 real FFT on `AVX2+FMA` (bit-reversal + small stages,
/// then AVX2+FMA `asm!` 8-wide butterfly for stages `len >= 16`).
///
/// # Safety
/// The host must support `avx2`, `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fft_radix2_512(input: &[f32], re: &mut [f32], im: &mut [f32]) {
    let tables = crate::mel::fft512_tables();
    assert!(input.len() >= crate::FFT_N && re.len() >= crate::FFT_N && im.len() >= crate::FFT_N);
    for i in 0..crate::FFT_N {
        re[i] = input[tables.bitrev[i] as usize];
        im[i] = 0.0;
    }
    for len in [2usize, 4, 8] {
        let half = len / 2;
        let step = crate::FFT_N / len;
        for start in (0..crate::FFT_N).step_by(len) {
            for j in 0..half {
                let even = start + j;
                let odd = even + half;
                let t = j * step;
                let tr = re[odd] * tables.tw_re[t] - im[odd] * tables.tw_im[t];
                let ti = re[odd] * tables.tw_im[t] + im[odd] * tables.tw_re[t];
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] += tr;
                im[even] += ti;
            }
        }
    }
    let mut len = 16usize;
    while len <= crate::FFT_N {
        let half = len / 2;
        let step = crate::FFT_N / len;
        let mut tw_re_stage = [0.0f32; crate::FFT_N / 2];
        let mut tw_im_stage = [0.0f32; crate::FFT_N / 2];
        for j in 0..half {
            let t = j * step;
            tw_re_stage[j] = tables.tw_re[t];
            tw_im_stage[j] = tables.tw_im[t];
        }
        for start in (0..crate::FFT_N).step_by(len) {
            // SAFETY: `start + half * 2 <= 512`, `half` is a multiple of 8; AVX2+FMA host.
            unsafe {
                core::arch::asm!(
                    "
                    xor     rcx, rcx
                    3:
                    vmovups ymm0, [rdi + rcx*4]
                    vmovups ymm1, [rsi + rcx*4]
                    vmovups ymm2, [r8 + rcx*4]
                    vmovups ymm3, [r9 + rcx*4]
                    vmulps  ymm4, ymm1, ymm3
                    vfmsub231ps ymm4, ymm0, ymm2
                    vmulps  ymm5, ymm1, ymm2
                    vfmadd231ps ymm5, ymm0, ymm3
                    vmovups ymm6, [rax + rcx*4]
                    vmovups ymm7, [rdx + rcx*4]
                    vsubps  ymm0, ymm6, ymm4
                    vsubps  ymm1, ymm7, ymm5
                    vaddps  ymm6, ymm6, ymm4
                    vaddps  ymm7, ymm7, ymm5
                    vmovups [rdi + rcx*4], ymm0
                    vmovups [rsi + rcx*4], ymm1
                    vmovups [rax + rcx*4], ymm6
                    vmovups [rdx + rcx*4], ymm7
                    add     rcx, 8
                    cmp     rcx, r10
                    jb      3b
                    vzeroupper
                    ",
                    in("rax") re.as_mut_ptr().add(start),
                    in("rdx") im.as_mut_ptr().add(start),
                    in("rdi") re.as_mut_ptr().add(start + half),
                    in("rsi") im.as_mut_ptr().add(start + half),
                    in("r8") tw_re_stage.as_ptr(),
                    in("r9") tw_im_stage.as_ptr(),
                    in("r10") half,
                    lateout("rax") _,
                    lateout("rdx") _,
                    lateout("rdi") _,
                    lateout("rsi") _,
                    lateout("r8") _,
                    lateout("r9") _,
                    lateout("r10") _,
                    out("rcx") _,
                    out("ymm0") _,
                    out("ymm1") _,
                    out("ymm2") _,
                    out("ymm3") _,
                    out("ymm4") _,
                    out("ymm5") _,
                    out("ymm6") _,
                    out("ymm7") _,
                    options(nostack),
                );
            }
        }
        len *= 2;
    }
}

/// Sparse mel projection on `AVX2+FMA`.
///
/// # Safety
/// The host must support `avx2`, `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mel_filterbank_dot(spec: &[f32], fb: &MelFilterbank, out: &mut [f32]) {
    assert!(spec.len() >= fb.n_bins && out.len() >= fb.n_mel);
    let mut cursor = 0usize;
    for m in 0..fb.n_mel {
        let s = fb.start[m] as usize;
        let l = fb.len[m] as usize;
        // SAFETY: `s + l <= fb.n_bins <= spec.len()`, `cursor + l <= fb.weight.len()`; AVX2+FMA host.
        out[m] = unsafe { vec_dot_f32(&spec[s..s + l], &fb.weight[cursor..cursor + l]) };
        cursor += l;
    }
}

/// Applies a 400-sample periodic Hann window into a 512-point buffer.
#[must_use]
pub fn hann_400_into_512(input: &[f32]) -> [f32; 512] {
    crate::mel::hann_400_into_512(input)
}
