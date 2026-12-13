//! Lossless integer SIMD kernels (bit-exact `0 LSB` parity):
//!
//! * `cdlms_predict_update_256`: 256-tap wrapping `i32` CDLMS prediction + sign-LMS update
//!   for WMA Lossless (`0x0163`).
//! * `i64_matrix_fir_iir`: `i64` accumulator dot product + arithmetic shift for TrueHD/MLP
//!   and DTS-HD XLL primitive matrices and FIR/IIR filters.

/// 256-tap CDLMS predict + sign-LMS update (scalar oracle, `wrapping_i32`).
///
/// Computes `pred = (sum_{k=0..256} coeffs[k].wrapping_mul(history[k])) >> shift`,
/// reconstructs `sample = pred.wrapping_add(residual)`, and updates `coeffs[k]` by
/// `+sign(history[k])` if `residual > 0`, `-sign(history[k])` if `residual < 0`, or `0`.
#[must_use]
pub fn cdlms_predict_update_256_scalar(
    coeffs: &mut [i32; 256],
    history: &[i32; 256],
    residual: i32,
    shift: u32,
) -> i32 {
    let mut sum: i32 = 0;
    for k in 0..256 {
        sum = sum.wrapping_add(coeffs[k].wrapping_mul(history[k]));
    }
    let pred = sum >> (shift & 31);
    let sample = pred.wrapping_add(residual);
    let step = residual.signum();
    if step != 0 {
        for k in 0..256 {
            let sgn = history[k].signum();
            coeffs[k] = coeffs[k].wrapping_add(step * sgn);
        }
    }
    sample
}

/// `i64` accumulator FIR/IIR/matrix dot product (scalar oracle, `0 LSB` bit-exact).
///
/// Computes `(sum_{i} i64::from(coeffs[i]) * i64::from(state[i])) >> frac_bits` as `i32`.
#[must_use]
pub fn i64_matrix_fir_iir_scalar(coeffs: &[i32], state: &[i32], frac_bits: u32) -> i32 {
    let n = coeffs.len().min(state.len());
    let mut acc: i64 = 0;
    for i in 0..n {
        acc = acc.wrapping_add(i64::from(coeffs[i]) * i64::from(state[i]));
    }
    (acc >> (frac_bits & 63)) as i32
}
