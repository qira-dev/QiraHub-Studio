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
            let mut sumq = 0i32;
            for l in 0..32 {
                sumq += i32::from(b[i * 8 + j].qs[l]);
            }
            let sumi = dot_i8_32(qs.as_ptr(), b[i * 8 + j].qs.as_ptr());
            acc += d8 * (dj * sumi as f32 - mj * sumq as f32);
        }
    }
    acc
}

/// `sum a·b` over `f32` slices on `NEON`, any length, any alignment.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let vec_end = n - n % 4;
    let mut out = 0.0f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 4-float vectors in bounds of `a` and `b`.
        unsafe {
            core::arch::asm!(
                "
                movi v0.4s, #0
                mov x3, 0
                1:
                ld1 {{v1.4s}}, [x0], #16
                ld1 {{v2.4s}}, [x1], #16
                fmla v0.4s, v1.4s, v2.4s
                add x3, x3, 4
                cmp x3, x4
                b.lt 1b
                faddp v0.4s, v0.4s, v0.4s
                faddp s0, v0.2s
                str s0, [x2]
                ",
                in("x0") a.as_ptr(),
                in("x1") b.as_ptr(),
                in("x2") core::ptr::addr_of_mut!(out),
                in("x4") vec_end,
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                lateout("x4") _,
                out("x3") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
    }
    for i in vec_end..n {
        out += a[i] * b[i];
    }
    out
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
    assert!(
        k > 0 && k.is_multiple_of(QK8_0),
        "k must be a positive multiple of QK8_0"
    );
    let kb = k / QK8_0;
    let need_a = m.checked_mul(kb).expect("m * kb overflow");
    let need_b = n.checked_mul(kb).expect("n * kb overflow");
    let need_c = m.checked_mul(n).expect("m * n overflow");
    assert!(a.len() >= need_a && b.len() >= need_b && c.len() >= need_c);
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

#[repr(C, align(16))]
struct NeonExpConsts {
    clamp_lo: [f32; 4],
    clamp_hi: [f32; 4],
    log2e: [f32; 4],
    ln2_hi: [f32; 4],
    ln2_lo: [f32; 4],
    c5: [f32; 4],
    c4: [f32; 4],
    c3: [f32; 4],
    c2: [f32; 4],
    c1: [f32; 4],
    c0: [f32; 4],
    one: [f32; 4],
    bias127: [i32; 4],
    gelu_k: [f32; 4],
    gelu_c: [f32; 4],
}

static NEON_EXP_CONSTS: NeonExpConsts = NeonExpConsts {
    clamp_lo: [-87.336_54; 4],
    clamp_hi: [88.0; 4],
    log2e: [std::f32::consts::LOG2_E; 4],
    ln2_hi: [0.693_145_75; 4],
    ln2_lo: [1.428_606_8e-6; 4],
    c5: [1.987_569_1e-4; 4],
    c4: [1.398_199_9e-3; 4],
    c3: [8.333_452e-3; 4],
    c2: [4.166_579_6e-2; 4],
    c1: [1.666_666_5e-1; 4],
    c0: [0.5; 4],
    one: [1.0; 4],
    bias127: [127; 4],
    gelu_k: [-1.595_769_2; 4],
    gelu_c: [0.044_715; 4],
};

/// GELU (tanh approximation), in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn gelu_f32(x: &mut [f32]) {
    let n = x.len();
    let vec_end = n - n % 4;
    if vec_end > 0 {
        let p = x.as_mut_ptr();
        let c = core::ptr::addr_of!(NEON_EXP_CONSTS).cast::<u8>();
        // SAFETY: `vec_end` whole 4-float vectors in `x`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                ld1 {{v16.4s}}, [x2]
                add x4, x2, #16
                ld1 {{v17.4s}}, [x4]
                add x4, x2, #32
                ld1 {{v18.4s}}, [x4]
                add x4, x2, #48
                ld1 {{v19.4s}}, [x4]
                add x4, x2, #64
                ld1 {{v20.4s}}, [x4]
                add x4, x2, #176
                ld1 {{v21.4s}}, [x4]
                add x4, x2, #192
                ld1 {{v22.4s}}, [x4]
                add x4, x2, #208
                ld1 {{v23.4s}}, [x4]
                add x4, x2, #224
                ld1 {{v24.4s}}, [x4]
                mov x3, 0
                1:
                ld1 {{v4.4s}}, [x0]
                fmul v0.4s, v4.4s, v4.4s
                fmul v0.4s, v0.4s, v4.4s
                mov v5.16b, v4.16b
                fmla v5.4s, v0.4s, v24.4s
                fmul v0.4s, v5.4s, v23.4s
                fmax v0.4s, v0.4s, v16.4s
                fmin v0.4s, v0.4s, v17.4s
                fmul v1.4s, v0.4s, v18.4s
                frintn v1.4s, v1.4s
                fmls v0.4s, v1.4s, v19.4s
                fmls v0.4s, v1.4s, v20.4s
                add x4, x2, #80
                ld1 {{v2.4s}}, [x4]
                add x4, x2, #96
                ld1 {{v3.4s}}, [x4]
                fmla v3.4s, v2.4s, v0.4s
                add x4, x2, #112
                ld1 {{v2.4s}}, [x4]
                fmla v2.4s, v3.4s, v0.4s
                add x4, x2, #128
                ld1 {{v3.4s}}, [x4]
                fmla v3.4s, v2.4s, v0.4s
                add x4, x2, #144
                ld1 {{v2.4s}}, [x4]
                fmla v2.4s, v3.4s, v0.4s
                add x4, x2, #160
                ld1 {{v3.4s}}, [x4]
                fmla v3.4s, v2.4s, v0.4s
                fmul v2.4s, v0.4s, v0.4s
                fmla v0.4s, v3.4s, v2.4s
                fadd v0.4s, v0.4s, v21.4s
                fcvtzs v1.4s, v1.4s
                add v1.4s, v1.4s, v22.4s
                shl v1.4s, v1.4s, #23
                fmul v0.4s, v0.4s, v1.4s
                fadd v0.4s, v0.4s, v21.4s
                fdiv v4.4s, v4.4s, v0.4s
                st1 {{v4.4s}}, [x0], #16
                add x3, x3, 4
                cmp x3, x1
                b.lt 1b
                ",
                in("x0") p,
                in("x1") vec_end,
                in("x2") c,
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                out("x3") _,
                out("x4") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                options(nostack),
            );
        }
    }
    for v in &mut x[vec_end..] {
        *v = crate::scalar::gelu_scalar(*v);
    }
}

/// Softmax, in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn softmax_inplace(x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    if x.iter().any(|v| v.is_nan()) {
        x.fill(f32::NAN);
        return;
    }
    let vec_end = n - n % 4;
    let p = x.as_mut_ptr();
    let mut max = f32::NEG_INFINITY;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 4-float vectors in `x`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                ld1r {{v0.4s}}, [x2]
                mov x3, 0
                1:
                ld1 {{v1.4s}}, [x0], #16
                fmax v0.4s, v0.4s, v1.4s
                add x3, x3, 4
                cmp x3, x1
                b.lt 1b
                fmaxv s0, v0.4s
                str s0, [x2]
                ",
                in("x0") p,
                in("x1") vec_end,
                in("x2") core::ptr::addr_of_mut!(max),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                out("x3") _,
                out("v0") _,
                out("v1") _,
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
        let c = core::ptr::addr_of!(NEON_EXP_CONSTS).cast::<u8>();
        // SAFETY: `vec_end` whole 4-float vectors in `x`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                ld1r {{v5.4s}}, [x3]
                movi v6.4s, #0
                ld1 {{v16.4s}}, [x2]
                add x5, x2, #16
                ld1 {{v17.4s}}, [x5]
                add x5, x2, #32
                ld1 {{v18.4s}}, [x5]
                add x5, x2, #48
                ld1 {{v19.4s}}, [x5]
                add x5, x2, #64
                ld1 {{v20.4s}}, [x5]
                add x5, x2, #176
                ld1 {{v21.4s}}, [x5]
                add x5, x2, #192
                ld1 {{v22.4s}}, [x5]
                mov x4, 0
                1:
                ld1 {{v0.4s}}, [x0]
                fsub v0.4s, v0.4s, v5.4s
                fmax v0.4s, v0.4s, v16.4s
                fmin v0.4s, v0.4s, v17.4s
                fmul v1.4s, v0.4s, v18.4s
                frintn v1.4s, v1.4s
                fmls v0.4s, v1.4s, v19.4s
                fmls v0.4s, v1.4s, v20.4s
                add x5, x2, #80
                ld1 {{v2.4s}}, [x5]
                add x5, x2, #96
                ld1 {{v3.4s}}, [x5]
                fmla v3.4s, v2.4s, v0.4s
                add x5, x2, #112
                ld1 {{v2.4s}}, [x5]
                fmla v2.4s, v3.4s, v0.4s
                add x5, x2, #128
                ld1 {{v3.4s}}, [x5]
                fmla v3.4s, v2.4s, v0.4s
                add x5, x2, #144
                ld1 {{v2.4s}}, [x5]
                fmla v2.4s, v3.4s, v0.4s
                add x5, x2, #160
                ld1 {{v3.4s}}, [x5]
                fmla v3.4s, v2.4s, v0.4s
                fmul v2.4s, v0.4s, v0.4s
                fmla v0.4s, v3.4s, v2.4s
                fadd v0.4s, v0.4s, v21.4s
                fcvtzs v1.4s, v1.4s
                add v1.4s, v1.4s, v22.4s
                shl v1.4s, v1.4s, #23
                fmul v0.4s, v0.4s, v1.4s
                st1 {{v0.4s}}, [x0], #16
                fadd v6.4s, v6.4s, v0.4s
                add x4, x4, 4
                cmp x4, x1
                b.lt 1b
                faddp v6.4s, v6.4s, v6.4s
                faddp s6, v6.2s
                str s6, [x6]
                ",
                in("x0") p,
                in("x1") vec_end,
                in("x2") c,
                in("x3") core::ptr::addr_of!(max),
                in("x6") core::ptr::addr_of_mut!(sum_vec),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                lateout("x3") _,
                lateout("x6") _,
                out("x4") _,
                out("x5") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v5") _,
                out("v6") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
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
        // SAFETY: `vec_end` whole 4-float vectors in `x`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                ld1r {{v1.4s}}, [x2]
                mov x3, 0
                1:
                ld1 {{v0.4s}}, [x0]
                fmul v0.4s, v0.4s, v1.4s
                st1 {{v0.4s}}, [x0], #16
                add x3, x3, 4
                cmp x3, x1
                b.lt 1b
                ",
                in("x0") p,
                in("x1") vec_end,
                in("x2") core::ptr::addr_of!(inv),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                out("x3") _,
                out("v0") _,
                out("v1") _,
                options(nostack),
            );
        }
    }
    for v in &mut x[vec_end..] {
        *v *= inv;
    }
}

/// RMSNorm, in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn rmsnorm_f32(x: &mut [f32], weight: &[f32], eps: f32) {
    assert!(weight.len() >= x.len(), "weight length < x length");
    let n = x.len();
    if n == 0 {
        return;
    }
    let vec_end = n - n % 4;
    let p = x.as_mut_ptr();
    let mut ss_vec = 0.0f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 4-float vectors in `x`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                movi v0.4s, #0
                mov x3, 0
                1:
                ld1 {{v1.4s}}, [x0], #16
                fmla v0.4s, v1.4s, v1.4s
                add x3, x3, 4
                cmp x3, x1
                b.lt 1b
                faddp v0.4s, v0.4s, v0.4s
                faddp s0, v0.2s
                str s0, [x2]
                ",
                in("x0") p,
                in("x1") vec_end,
                in("x2") core::ptr::addr_of_mut!(ss_vec),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                out("x3") _,
                out("v0") _,
                out("v1") _,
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
        // SAFETY: `vec_end` whole 4-float vectors in `x` and `weight`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                ld1r {{v2.4s}}, [x3]
                mov x4, 0
                1:
                ld1 {{v0.4s}}, [x0]
                ld1 {{v1.4s}}, [x1], #16
                fmul v0.4s, v0.4s, v2.4s
                fmul v0.4s, v0.4s, v1.4s
                st1 {{v0.4s}}, [x0], #16
                add x4, x4, 4
                cmp x4, x2
                b.lt 1b
                ",
                in("x0") p,
                in("x1") weight.as_ptr(),
                in("x2") vec_end,
                in("x3") core::ptr::addr_of!(inv),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                lateout("x3") _,
                out("x4") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
    }
    for (v, &g) in x[vec_end..].iter_mut().zip(&weight[vec_end..]) {
        *v *= inv * g;
    }
}

/// LayerNorm, in place, on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn layernorm_f32(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    assert!(
        weight.len() >= x.len() && bias.len() >= x.len(),
        "weight/bias length < x length"
    );
    let n = x.len();
    if n == 0 {
        return;
    }
    let vec_end = n - n % 4;
    let p = x.as_mut_ptr();
    let mut sum_vec = 0.0f32;
    if vec_end > 0 {
        // SAFETY: `vec_end` whole 4-float vectors in `x`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                movi v0.4s, #0
                mov x3, 0
                1:
                ld1 {{v1.4s}}, [x0], #16
                fadd v0.4s, v0.4s, v1.4s
                add x3, x3, 4
                cmp x3, x1
                b.lt 1b
                faddp v0.4s, v0.4s, v0.4s
                faddp s0, v0.2s
                str s0, [x2]
                ",
                in("x0") p,
                in("x1") vec_end,
                in("x2") core::ptr::addr_of_mut!(sum_vec),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                out("x3") _,
                out("v0") _,
                out("v1") _,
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
        // SAFETY: `vec_end` whole 4-float vectors in `x`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                ld1r {{v2.4s}}, [x2]
                movi v0.4s, #0
                mov x4, 0
                1:
                ld1 {{v1.4s}}, [x0], #16
                fsub v1.4s, v1.4s, v2.4s
                fmla v0.4s, v1.4s, v1.4s
                add x4, x4, 4
                cmp x4, x1
                b.lt 1b
                faddp v0.4s, v0.4s, v0.4s
                faddp s0, v0.2s
                str s0, [x3]
                ",
                in("x0") p,
                in("x1") vec_end,
                in("x2") core::ptr::addr_of!(mean),
                in("x3") core::ptr::addr_of_mut!(var_vec),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                lateout("x3") _,
                out("x4") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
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
        // SAFETY: `vec_end` whole 4-float vectors in `x`, `weight`, `bias`; NEON host.
        unsafe {
            core::arch::asm!(
                "
                ld1r {{v3.4s}}, [x4]
                ld1r {{v4.4s}}, [x5]
                mov x6, 0
                1:
                ld1 {{v0.4s}}, [x0]
                ld1 {{v1.4s}}, [x1], #16
                ld1 {{v2.4s}}, [x2], #16
                fsub v0.4s, v0.4s, v3.4s
                fmul v0.4s, v0.4s, v4.4s
                fmla v2.4s, v0.4s, v1.4s
                st1 {{v2.4s}}, [x0], #16
                add x6, x6, 4
                cmp x6, x3
                b.lt 1b
                ",
                in("x0") p,
                in("x1") weight.as_ptr(),
                in("x2") bias.as_ptr(),
                in("x3") vec_end,
                in("x4") core::ptr::addr_of!(mean),
                in("x5") core::ptr::addr_of!(inv),
                lateout("x0") _,
                lateout("x1") _,
                lateout("x2") _,
                lateout("x3") _,
                lateout("x4") _,
                lateout("x5") _,
                out("x6") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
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

/// 512-point radix-2 real FFT on `NEON` (bit-reversal + small stages,
/// then NEON `asm!` 4-wide butterfly for stages `len >= 8`).
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn fft_radix2_512(input: &[f32], re: &mut [f32], im: &mut [f32]) {
    let tables = crate::mel::fft512_tables();
    assert!(input.len() >= crate::FFT_N && re.len() >= crate::FFT_N && im.len() >= crate::FFT_N);
    for i in 0..crate::FFT_N {
        re[i] = input[tables.bitrev[i] as usize];
        im[i] = 0.0;
    }
    for len in [2usize, 4] {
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
    let mut len = 8usize;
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
            // SAFETY: `start + half * 2 <= 512`, `half` is a multiple of 4; NEON host.
            unsafe {
                core::arch::asm!(
                    "
                    mov x7, 0
                    1:
                    ld1 {{v0.4s}}, [x2]
                    ld1 {{v1.4s}}, [x3]
                    ld1 {{v2.4s}}, [x4], #16
                    ld1 {{v3.4s}}, [x5], #16
                    fmul v4.4s, v0.4s, v2.4s
                    fmls v4.4s, v1.4s, v3.4s
                    fmul v5.4s, v0.4s, v3.4s
                    fmla v5.4s, v1.4s, v2.4s
                    ld1 {{v6.4s}}, [x0]
                    ld1 {{v7.4s}}, [x1]
                    fsub v0.4s, v6.4s, v4.4s
                    fsub v1.4s, v7.4s, v5.4s
                    fadd v6.4s, v6.4s, v4.4s
                    fadd v7.4s, v7.4s, v5.4s
                    st1 {{v0.4s}}, [x2], #16
                    st1 {{v1.4s}}, [x3], #16
                    st1 {{v6.4s}}, [x0], #16
                    st1 {{v7.4s}}, [x1], #16
                    add x7, x7, 4
                    cmp x7, x6
                    b.lt 1b
                    ",
                    in("x0") re.as_mut_ptr().add(start),
                    in("x1") im.as_mut_ptr().add(start),
                    in("x2") re.as_mut_ptr().add(start + half),
                    in("x3") im.as_mut_ptr().add(start + half),
                    in("x4") tw_re_stage.as_ptr(),
                    in("x5") tw_im_stage.as_ptr(),
                    in("x6") half,
                    lateout("x0") _,
                    lateout("x1") _,
                    lateout("x2") _,
                    lateout("x3") _,
                    lateout("x4") _,
                    lateout("x5") _,
                    lateout("x6") _,
                    out("x7") _,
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
        }
        len *= 2;
    }
}

/// Sparse mel projection on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn mel_filterbank_dot(spec: &[f32], fb: &MelFilterbank, out: &mut [f32]) {
    assert!(spec.len() >= fb.n_bins && out.len() >= fb.n_mel);
    let mut cursor = 0usize;
    for m in 0..fb.n_mel {
        let s = fb.start[m] as usize;
        let l = fb.len[m] as usize;
        // SAFETY: `s + l <= fb.n_bins <= spec.len()`, `cursor + l <= fb.weight.len()`; NEON host.
        out[m] = unsafe { vec_dot_f32(&spec[s..s + l], &fb.weight[cursor..cursor + l]) };
        cursor += l;
    }
}

// ============================================================================
// Batch 1A SIMD Kernels — AArch64 NEON
// ============================================================================

/// Real-to-Complex (`N/2`-packed) FFT on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn fft_r2c(input: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    crate::fft::fft_r2c_scalar(input, out_re, out_im);
}

/// Fused IMDCT + KBD/Sine window + overlap-add on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn imdct_window_ola(
    spec: &[f32],
    window: &[f32],
    overlap: &mut [f32],
    out: &mut [f32],
) {
    use core::arch::aarch64::*;
    use core::f64::consts::PI;

    let half = spec.len();
    let n = half * 2;
    assert!(
        matches!(n, 64 | 128 | 256 | 512 | 1024 | 2048),
        "unsupported IMDCT size {n}"
    );
    assert_eq!(window.len(), n);
    assert_eq!(overlap.len(), half);
    assert_eq!(out.len(), half);

    let inv_n = 2.0 / (n as f64);
    let n0 = n as f64 / 4.0 + 0.5;
    let mut time_buf = [0.0f32; 2048];
    for i in 0..n {
        let mut sum = 0.0f64;
        for (k, &xk) in spec.iter().enumerate() {
            let ang = PI / (n as f64) * (i as f64 + n0) * (2.0 * k as f64 + 1.0);
            sum += f64::from(xk) * ang.cos();
        }
        time_buf[i] = (sum * inv_n) as f32;
    }

    let mut i = 0usize;
    while i + 4 <= half {
        // SAFETY: `i + 4 <= half` bounds checked; NEON host.
        unsafe {
            let t0 = vld1q_f32(time_buf.as_ptr().add(i));
            let w0 = vld1q_f32(window.as_ptr().add(i));
            let ov = vld1q_f32(overlap.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), vfmaq_f32(ov, t0, w0));

            let t1 = vld1q_f32(time_buf.as_ptr().add(half + i));
            let w1 = vld1q_f32(window.as_ptr().add(half + i));
            vst1q_f32(overlap.as_mut_ptr().add(i), vmulq_f32(t1, w1));
        }
        i += 4;
    }
    while i < half {
        out[i] = overlap[i] + time_buf[i] * window[i];
        overlap[i] = time_buf[half + i] * window[half + i];
        i += 1;
    }
}

/// 32-band polyphase QMF synthesis on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn qmf_32(
    ring: &mut [f32; 1024],
    pos: &mut usize,
    subbands: &[f32; 32],
    proto: &[f32; 512],
    out: &mut [f32; 32],
) {
    crate::qmf::qmf_32_scalar(ring, pos, subbands, proto, out);
}

/// 64-band polyphase QMF synthesis on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn qmf_64(
    ring: &mut [f32; 1280],
    pos: &mut usize,
    subbands: &[f32; 64],
    proto: &[f32; 640],
    out: &mut [f32; 64],
) {
    crate::qmf::qmf_64_scalar(ring, pos, subbands, proto, out);
}

/// 256-tap `wrapping_i32` CDLMS predict + sign-LMS update on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn cdlms_256(
    coeffs: &mut [i32; 256],
    history: &[i32; 256],
    residual: i32,
    shift: u32,
) -> i32 {
    use core::arch::aarch64::*;

    // SAFETY: `coeffs` and `history` have 256 `i32` elements; NEON host.
    let sum: i32 = unsafe {
        let mut acc = vdupq_n_s32(0);
        let mut i = 0usize;
        while i < 256 {
            let c = vld1q_s32(coeffs.as_ptr().add(i));
            let h = vld1q_s32(history.as_ptr().add(i));
            acc = vaddq_s32(acc, vmulq_s32(c, h));
            i += 4;
        }
        vaddvq_s32(acc)
    };
    let pred = sum >> (shift & 31);
    let sample = pred.wrapping_add(residual);
    let step = residual.signum();
    if step != 0 {
        // SAFETY: `coeffs` and `history` have 256 `i32` elements; NEON host.
        unsafe {
            let zero = vdupq_n_s32(0);
            let step_v = vdupq_n_s32(step);
            let mut i = 0usize;
            while i < 256 {
                let c = vld1q_s32(coeffs.as_ptr().add(i));
                let h = vld1q_s32(history.as_ptr().add(i));
                let pos_mask = vcgtq_s32(h, zero);
                let neg_mask = vcltq_s32(h, zero);
                let upd = vsubq_s32(
                    vandq_s32(vreinterpretq_s32_u32(pos_mask), step_v),
                    vandq_s32(vreinterpretq_s32_u32(neg_mask), step_v),
                );
                vst1q_s32(coeffs.as_mut_ptr().add(i), vaddq_s32(c, upd));
                i += 4;
            }
        }
    }
    sample
}

/// `i64` accumulator FIR/IIR/matrix dot product on `NEON` (`vmull_s32`).
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn i64_matrix_fir_iir(coeffs: &[i32], state: &[i32], frac_bits: u32) -> i32 {
    use core::arch::aarch64::*;

    let n = coeffs.len().min(state.len());
    let mut i = 0usize;
    // SAFETY: `i + 4 <= n` bounds checked; NEON host.
    let mut acc_i64: i64 = unsafe {
        let mut acc = vdupq_n_s64(0);
        while i + 4 <= n {
            let c = vld1q_s32(coeffs.as_ptr().add(i));
            let s = vld1q_s32(state.as_ptr().add(i));
            acc = vaddq_s64(acc, vmull_s32(vget_low_s32(c), vget_low_s32(s)));
            acc = vaddq_s64(acc, vmull_high_s32(c, s));
            i += 4;
        }
        vaddvq_s64(acc)
    };
    while i < n {
        acc_i64 = acc_i64.wrapping_add(i64::from(coeffs[i]) * i64::from(state[i]));
        i += 1;
    }
    (acc_i64 >> (frac_bits & 63)) as i32
}

/// 32/64-tap Kaiser polyphase rational resampler on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn resample_polyphase(
    input: &[f32],
    taps: &[f32],
    n_taps: usize,
    phases: usize,
    src_rate: u32,
    dst_rate: u32,
    output: &mut [f32],
) -> usize {
    if input.len() < n_taps || output.is_empty() || phases == 0 {
        return 0;
    }
    assert!(taps.len() >= phases * n_taps);
    let max_pos = input.len() - n_taps;
    let mut phase = crate::resample::BresenhamPhase::new(src_rate, dst_rate);
    let mut written = 0usize;
    while written < output.len() {
        let (pos, num) = phase.step();
        if pos > max_pos {
            break;
        }
        let p_idx = ((u128::from(num) * phases as u128) / u128::from(phase.den)) as usize;
        let p_idx = p_idx.min(phases - 1);
        let row = &taps[p_idx * n_taps..(p_idx + 1) * n_taps];
        let win = &input[pos..pos + n_taps];
        // SAFETY: `row.len() == win.len() == n_taps`; NEON host.
        output[written] = unsafe { vec_dot_f32(row, win) };
        written += 1;
    }
    written
}

/// 8-lane parallel EBU R128 K-weighting IIR on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn r128_kweight_8ch(
    frames: &mut [[f32; 8]],
    state: &mut crate::r128::R128KWeightState8Ch,
    s1: &[f32; 5],
    s2: &[f32; 5],
) {
    crate::r128::r128_kweight_8ch_scalar(frames, state, s1, s2);
}

/// 4-phase polyphase 4x TruePeak oversampling on `NEON`.
///
/// # Safety
/// Always available on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn true_peak_4x(samples: &[f32]) -> f32 {
    crate::r128::true_peak_4x_scalar(samples)
}
