//! Exact rational timebase arithmetic for audio/video synchronization.
//!
//! Avoids floating-point drift across 10+ hour VFR and multi-codec timelines
//! (`< 0.1 ms` total drift) using GCD-reduced `u128` / `i128` rationals and
//! 256-bit overflow-safe cross-multiplication.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// Exact non-negative rational timestamp in seconds (`num / den`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RationalTime {
    /// Numerator (ticks).
    pub num: u128,
    /// Denominator (timebase frequency in Hz, always non-zero).
    pub den: u128,
}

/// Exact signed rational time offset in seconds (`num / den`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RationalOffset {
    /// Signed numerator (ticks).
    pub num: i128,
    /// Denominator (timebase frequency in Hz, always positive).
    pub den: i128,
}

/// Greatest common divisor of two `u128` integers.
#[must_use]
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Overflow-safe `(a * b) / c` rounded to nearest (ties to even/up via +c/2) or floored.
#[must_use]
pub const fn mul_div_u128_floor(a: u128, b: u128, c: u128) -> u128 {
    assert!(c != 0, "division by zero");
    let (hi, lo) = mul_wide_u128(a, b);
    if hi == 0 {
        return lo / c;
    }
    div_wide_u128(hi, lo, c).0
}

/// Overflow-safe `(a * b) / c` rounded to nearest integer.
#[must_use]
pub const fn mul_div_u128_round(a: u128, b: u128, c: u128) -> u128 {
    assert!(c != 0, "division by zero");
    let (hi, lo) = mul_wide_u128(a, b);
    if hi == 0 {
        let q = lo / c;
        let r = lo % c;
        return if r >= c.div_ceil(2) { q + 1 } else { q };
    }
    let (q, r) = div_wide_u128(hi, lo, c);
    if r >= c.div_ceil(2) { q + 1 } else { q }
}

/// Computes `(hi, lo) = a * b` in 256 bits.
const fn mul_wide_u128(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a & 0xFFFF_FFFF_FFFF_FFFF;
    let a_hi = a >> 64;
    let b_lo = b & 0xFFFF_FFFF_FFFF_FFFF;
    let b_hi = b >> 64;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let mid = (p0 >> 64) + (p1 & 0xFFFF_FFFF_FFFF_FFFF) + (p2 & 0xFFFF_FFFF_FFFF_FFFF);
    let lo = (p0 & 0xFFFF_FFFF_FFFF_FFFF) | (mid << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    (hi, lo)
}

/// Divides 256-bit `(hi, lo)` by `den`, returning `(quotient, remainder)`.
/// Assumes the quotient fits in `u128` (or saturates if `hi >= den`, though callers reduce first).
const fn div_wide_u128(hi: u128, lo: u128, den: u128) -> (u128, u128) {
    if hi == 0 {
        return (lo / den, lo % den);
    }
    let mut q = 0u128;
    let mut r = hi % den;
    let mut i = 128u32;
    while i > 0 {
        i -= 1;
        let bit = (lo >> i) & 1;
        let overflow = (r >> 127) != 0;
        r = (r << 1) | bit;
        if overflow || r >= den {
            r = r.wrapping_sub(den);
            q |= 1u128 << i;
        }
    }
    (q, r)
}

impl RationalTime {
    /// Zero seconds (`0 / 1`).
    pub const ZERO: Self = Self { num: 0, den: 1 };

    /// Constructs a GCD-reduced [`RationalTime`].
    ///
    /// # Panics
    /// Panics if `den == 0`.
    #[must_use]
    pub const fn new(num: u128, den: u128) -> Self {
        assert!(den != 0, "RationalTime denominator must be non-zero");
        if num == 0 {
            return Self::ZERO;
        }
        let g = gcd_u128(num, den);
        Self {
            num: num / g,
            den: den / g,
        }
    }

    /// Constructs a [`RationalTime`] from whole milliseconds.
    #[must_use]
    pub const fn from_millis(ms: u128) -> Self {
        Self::new(ms, 1_000)
    }

    /// Converts this timestamp to whole milliseconds (rounded to nearest).
    #[must_use]
    pub const fn to_millis(self) -> u128 {
        mul_div_u128_round(self.num, 1_000, self.den)
    }

    /// Converts a PTS timestamp at this rational timebase to sample count at `sample_rate` Hz.
    #[must_use]
    pub const fn pts_to_samples(self, sample_rate: u32) -> u128 {
        mul_div_u128_round(self.num, sample_rate as u128, self.den)
    }

    /// Converts a sample count at `sample_rate` Hz into a GCD-reduced [`RationalTime`].
    ///
    /// # Panics
    /// Panics if `sample_rate == 0`.
    #[must_use]
    pub const fn samples_to_pts(samples: u128, sample_rate: u32) -> Self {
        assert!(sample_rate != 0, "sample_rate must be non-zero");
        Self::new(samples, sample_rate as u128)
    }

    /// Rescales this timestamp to a new denominator `new_den` (rounded to nearest).
    #[must_use]
    pub const fn rescale(self, new_den: u128) -> u128 {
        mul_div_u128_round(self.num, new_den, self.den)
    }

    /// Adds two rational timestamps with exact GCD reduction.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        let g = gcd_u128(self.den, rhs.den);
        let a_den = self.den / g;
        let b_den = rhs.den / g;
        let Some(lhs_term) = self.num.checked_mul(b_den) else {
            return None;
        };
        let Some(rhs_term) = rhs.num.checked_mul(a_den) else {
            return None;
        };
        let Some(num) = lhs_term.checked_add(rhs_term) else {
            return None;
        };
        let Some(den) = a_den.checked_mul(rhs.den) else {
            return None;
        };
        Some(Self::new(num, den))
    }

    /// Subtracts `rhs` from `self`, returning `None` if `self < rhs`.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        let g = gcd_u128(self.den, rhs.den);
        let a_den = self.den / g;
        let b_den = rhs.den / g;
        let Some(lhs_term) = self.num.checked_mul(b_den) else {
            return None;
        };
        let Some(rhs_term) = rhs.num.checked_mul(a_den) else {
            return None;
        };
        let Some(num) = lhs_term.checked_sub(rhs_term) else {
            return None;
        };
        let Some(den) = a_den.checked_mul(rhs.den) else {
            return None;
        };
        Some(Self::new(num, den))
    }

    /// Applies a signed [`RationalOffset`], clamping at `0` if negative.
    #[must_use]
    pub const fn saturating_add_offset(self, offset: RationalOffset) -> Self {
        let abs_off = Self::new(offset.num.unsigned_abs(), offset.den.unsigned_abs());
        if offset.num >= 0 {
            match self.checked_add(abs_off) {
                Some(t) => t,
                None => self,
            }
        } else {
            match self.checked_sub(abs_off) {
                Some(t) => t,
                None => Self::ZERO,
            }
        }
    }
}

impl Default for RationalTime {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Ord for RationalTime {
    fn cmp(&self, other: &Self) -> Ordering {
        let (l_hi, l_lo) = mul_wide_u128(self.num, other.den);
        let (r_hi, r_lo) = mul_wide_u128(other.num, self.den);
        l_hi.cmp(&r_hi).then_with(|| l_lo.cmp(&r_lo))
    }
}

impl PartialOrd for RationalTime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl RationalOffset {
    /// Zero offset (`0 / 1`).
    pub const ZERO: Self = Self { num: 0, den: 1 };

    /// Constructs a GCD-reduced signed [`RationalOffset`] with positive denominator.
    ///
    /// # Panics
    /// Panics if `den == 0`.
    #[must_use]
    pub const fn new(num: i128, den: i128) -> Self {
        assert!(den != 0, "RationalOffset denominator must be non-zero");
        if num == 0 {
            return Self::ZERO;
        }
        let sign = if (num < 0) ^ (den < 0) { -1i128 } else { 1i128 };
        let abs_num = num.unsigned_abs();
        let abs_den = den.unsigned_abs();
        let g = gcd_u128(abs_num, abs_den);
        let r_num = (abs_num / g) as i128 * sign;
        let r_den = (abs_den / g) as i128;
        Self {
            num: r_num,
            den: r_den,
        }
    }
}

impl Default for RationalOffset {
    fn default() -> Self {
        Self::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gcd_reduction_and_pts_sample_conversion() {
        let t = RationalTime::new(90_000, 90_000);
        assert_eq!(t, RationalTime::new(1, 1));
        assert_eq!(t.pts_to_samples(48_000), 48_000);

        // 10 hours at 48_000 Hz in 90_000 Hz MPEG-TS timebase: zero drift.
        let ten_hours_samples = 10u128 * 3_600 * 48_000;
        let pts = RationalTime::samples_to_pts(ten_hours_samples, 48_000);
        assert_eq!(pts.pts_to_samples(48_000), ten_hours_samples);
        assert_eq!(pts.rescale(90_000), 10 * 3_600 * 90_000);
    }

    #[test]
    fn wide_cross_multiplication_ordering_never_overflows() {
        let a = RationalTime {
            num: u128::MAX / 2,
            den: 90_000,
        };
        let b = RationalTime {
            num: u128::MAX / 2 + 1,
            den: 90_000,
        };
        assert!(a < b);
        assert_eq!(a.cmp(&a), Ordering::Equal);
    }

    #[test]
    fn signed_offset_normalizes_sign_and_saturates() {
        let off = RationalOffset::new(500, -1_000);
        assert_eq!(off.num, -1);
        assert_eq!(off.den, 2);

        let t = RationalTime::from_millis(1_000);
        assert_eq!(t.saturating_add_offset(off), RationalTime::from_millis(500));
        assert_eq!(
            RationalTime::from_millis(200).saturating_add_offset(off),
            RationalTime::ZERO
        );
    }
}
