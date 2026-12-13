//! GGUF-compatible quantized block layouts (`plan/02`, section 2).
//!
//! * [`BlockQ8_0`] — 34 bytes / 32 weights: `d: f16` + `qs: [i8; 32]`.
//! * [`BlockQ4_0`] — 18 bytes / 32 weights: `d: f16` + nibbles, value = `d * (nibble - 8)`.
//! * [`BlockQ4_K`] — 144 bytes / 256 weights: super-block `d`, `dmin`, 8×6-bit
//!   scales/mins packed into 12 bytes, and 128 bytes of nibbles.
//!
//! The dequantizers are the reference definitions the dot-product kernels and
//! the tests are held to.

/// Weights per `Q8_0` / `Q4_0` block.
pub const QK8_0: usize = 32;
/// Weights per `Q4_0` block (same as [`QK8_0`]).
pub const QK4_0: usize = 32;
/// Weights per `Q4_K` super-block.
pub const QK4_K: usize = 256;

/// IEEE 754 binary16 (`ggml_half`) to binary32.
#[must_use]
pub const fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits & 0x7C00) >> 10) as u32;
    let man = (bits & 0x03FF) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // Subnormal half: normalize into a normal f32.
            let mut e = 0u32;
            let mut m = man;
            while m & 0x0400 == 0 {
                m <<= 1;
                e += 1;
            }
            m &= 0x03FF;
            sign | ((127 - 14 - e) << 23) | (m << 13)
        }
        0x1F => sign | 0x7F80_0000 | (man << 13),
        e => sign | ((e + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Binary32 to IEEE 754 binary16 (`ggml_half`), round-to-nearest-even.
#[must_use]
pub const fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (bits >> 23) & 0xFF;
    let man = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf / NaN
        return sign | 0x7C00 | if man != 0 { 0x0200 } else { 0 };
    }

    // Re-bias 127 -> 15.
    let exp = exp as i32 - 127 + 15;

    if exp >= 0x1F {
        return sign | 0x7C00; // overflow -> inf
    }
    if exp <= 0 {
        // Subnormal or zero.
        if exp < -10 {
            return sign;
        }
        let man = man | 0x0080_0000;
        let shift = (14 - exp) as u32;
        let half_man = man >> shift;
        // Round to nearest even.
        let round_bit = (man >> (shift - 1)) & 1;
        let sticky_mask = (1u32 << (shift - 1)) - 1;
        let sticky = (man & sticky_mask) != 0;
        let inc = if round_bit == 1 && (sticky || (half_man & 1) == 1) {
            1
        } else {
            0
        };
        return sign | ((half_man + inc) as u16);
    }

    let half_man = man >> 13;
    let half_exp = exp as u16;
    // Round to nearest even on the dropped 13 bits.
    let round_bit = (man >> 12) & 1;
    let sticky = (man & 0x0FFF) != 0;
    let mut half = sign | (half_exp << 10) | (half_man as u16);
    if round_bit == 1 && (sticky || (half_man & 1) == 1) {
        half += 1;
    }
    half
}

/// A `Q8_0` block: one `f16` scale and 32 `i8` quants.
///
/// Dequantized value: `f16_to_f32(d) * qs[i] as f32`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    /// Scale, as `f16` bits.
    pub d: u16,
    /// Quantized weights.
    pub qs: [i8; QK8_0],
}

impl BlockQ8_0 {
    /// The dequantized scale.
    #[must_use]
    pub const fn scale(&self) -> f32 {
        f16_to_f32(self.d)
    }

    /// Quantizes 32 floats with an explicit scale (tests and the later
    /// activation quantizer).
    #[must_use]
    pub fn from_scaled(values: &[f32; QK8_0], d: f32) -> Self {
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        let mut qs = [0i8; QK8_0];
        for (q, v) in qs.iter_mut().zip(values) {
            let x = v * inv;
            // Round to nearest, clamp to i8.
            let r = if x >= 0.0 { x + 0.5 } else { x - 0.5 };
            *q = r.clamp(-128.0, 127.0) as i8;
        }
        Self {
            d: f32_to_f16(d),
            qs,
        }
    }
}

/// A `Q4_0` block: one `f16` scale and 16 bytes of nibbles.
///
/// Nibble `n` in `0..16` dequantizes to `f16_to_f32(d) * (n - 8)`.
/// Byte `l` holds element `2l` in the low nibble and element `2l + 1` in the high nibble.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_0 {
    /// Scale, as `f16` bits.
    pub d: u16,
    /// Packed 4-bit quants.
    pub qs: [u8; QK4_0 / 2],
}

impl BlockQ4_0 {
    /// The dequantized scale.
    #[must_use]
    pub const fn scale(&self) -> f32 {
        f16_to_f32(self.d)
    }

    /// The stored nibble of element `l` (0..32): `0..16`.
    #[must_use]
    pub fn nibble(&self, l: usize) -> u8 {
        let byte = self.qs[l / 2];
        if l.is_multiple_of(2) {
            byte & 0x0F
        } else {
            byte >> 4
        }
    }
}

/// A `Q4_K` super-block: 256 weights, 8 sub-blocks of 32.
///
/// Dequantized value for sub-block `j` (0..8), element `l` (0..32):
/// `d * sc[j] * nibble - dmin * mn[j]`, where `sc`/`mn` are the 6-bit
/// scale/min unpacked by [`get_scale_min_k4`] and `nibble` is `0..16`.
///
/// Nibble layout: the first 32 bytes hold sub-block 0 in their low nibbles and
/// sub-block 1 in their high nibbles; the next 32 bytes hold sub-blocks 2 and 3;
/// and so on.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_K {
    /// Super-block scale, as `f16` bits.
    pub d: u16,
    /// Super-block min scale, as `f16` bits.
    pub dmin: u16,
    /// 8 × 6-bit scale and min, packed.
    pub scales: [u8; 12],
    /// Packed 4-bit quants, 32 bytes per sub-block pair.
    pub qs: [u8; 128],
}

/// Unpacks the 6-bit scale and min of sub-block `j` (0..8) from the 12 scale bytes.
///
/// This is the GGUF `Q4_K` / k-quants packing.
#[must_use]
pub fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u32, u32) {
    assert!(j < 8, "Q4_K has 8 sub-blocks");
    if j < 4 {
        (u32::from(scales[j] & 0x3F), u32::from(scales[j + 4] & 0x3F))
    } else {
        (
            u32::from(scales[j + 4] & 0x0F) | (u32::from(scales[j - 4] >> 6) << 4),
            u32::from(scales[j + 4] >> 4) | (u32::from(scales[j] >> 6) << 4),
        )
    }
}

impl BlockQ4_K {
    /// The dequantized super-block scale.
    #[must_use]
    pub const fn scale(&self) -> f32 {
        f16_to_f32(self.d)
    }

    /// The dequantized super-block min.
    #[must_use]
    pub const fn scale_min(&self) -> f32 {
        f16_to_f32(self.dmin)
    }

    /// The stored nibble of sub-block `j`, element `l`: `0..16`.
    #[must_use]
    pub fn nibble(&self, j: usize, l: usize) -> u8 {
        // Sub-blocks 2k and 2k+1 share 32 bytes: low nibbles then high nibbles.
        let byte = self.qs[(j / 2) * 32 + l];
        if j.is_multiple_of(2) {
            byte & 0x0F
        } else {
            byte >> 4
        }
    }
}

/// Dequantizes `Q8_0` blocks into `dst` (length must be a multiple of [`QK8_0`]).
///
/// # Panics
/// If `dst.len() != src.len() * QK8_0`.
pub fn dequantize_q8_0(src: &[BlockQ8_0], dst: &mut [f32]) {
    assert_eq!(src.len() * QK8_0, dst.len(), "Q8_0 dequant length mismatch");
    for (block, out) in src.iter().zip(dst.as_chunks_mut::<QK8_0>().0) {
        let d = block.scale();
        for (q, y) in block.qs.iter().zip(out) {
            *y = d * f32::from(*q);
        }
    }
}

/// Dequantizes `Q4_0` blocks into `dst`.
///
/// # Panics
/// If `dst.len() != src.len() * QK4_0`.
pub fn dequantize_q4_0(src: &[BlockQ4_0], dst: &mut [f32]) {
    assert_eq!(src.len() * QK4_0, dst.len(), "Q4_0 dequant length mismatch");
    for (block, out) in src.iter().zip(dst.as_chunks_mut::<QK4_0>().0) {
        let d = block.scale();
        for (l, y) in out.iter_mut().enumerate() {
            *y = d * f32::from(block.nibble(l) as i8 - 8);
        }
    }
}

/// Dequantizes `Q4_K` super-blocks into `dst`.
///
/// # Panics
/// If `dst.len() != src.len() * QK4_K`.
pub fn dequantize_q4_k(src: &[BlockQ4_K], dst: &mut [f32]) {
    assert_eq!(src.len() * QK4_K, dst.len(), "Q4_K dequant length mismatch");
    for (block, out) in src.iter().zip(dst.as_chunks_mut::<QK4_K>().0) {
        let d = block.scale();
        let dmin = block.scale_min();
        for j in 0..8 {
            let (sc, mn) = get_scale_min_k4(j, &block.scales);
            let dj = d * sc as f32;
            let mj = dmin * mn as f32;
            for l in 0..32 {
                out[j * 32 + l] = dj * f32::from(block.nibble(j, l) as i8 - 8) - mj;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_and_specials() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
        // 0.5
        assert_eq!(f16_to_f32(0x3800), 0.5);
        // 65504 is the max finite half.
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        // Round trip of a few values.
        for v in [0.0, 1.0, -1.0, 0.5, 2.0, 100.0, -7.25, 0.25] {
            assert!((f16_to_f32(f32_to_f16(v)) - v).abs() <= f32::EPSILON * v.abs().max(1.0) * 2.0);
        }
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
    }

    #[test]
    fn f16_subnormals_and_rne_ties() {
        // Smallest subnormal: 2^-24
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        // Largest subnormal: 1023 * 2^-24
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
        // Round-to-nearest-even at 1.0 + 0.5 ULP (even LSB=0 stays 0x3C00)
        let half_ulp = 2.0f32.powi(-11);
        assert_eq!(f32_to_f16(1.0 + half_ulp), 0x3C00);
        // 1.0 + 1.5 ULP (odd LSB=1 rounds up to 0x3C02)
        let one_ulp = 2.0f32.powi(-10);
        assert_eq!(f32_to_f16(1.0 + one_ulp + half_ulp), 0x3C02);
        // Subnormal RNE tie: 0.5 * 2^-24 -> 0, 1.5 * 2^-24 -> 2 * 2^-24 (0x0002)
        assert_eq!(f32_to_f16(0.5 * 2.0f32.powi(-24)), 0x0000);
        assert_eq!(f32_to_f16(1.5 * 2.0f32.powi(-24)), 0x0002);
    }

    #[test]
    fn q8_0_dequant_matches_scale_times_int() {
        let mut values = [0.0f32; QK8_0];
        values[0] = 1.0;
        values[1] = -1.0;
        values[2] = 0.5;
        values[3] = -0.5;
        let block = BlockQ8_0::from_scaled(&values, 2.0);
        let mut out = [0f32; QK8_0];
        dequantize_q8_0(&[block], &mut out);
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[1] + 2.0).abs() < 1e-6);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[4], 0.0);
    }

    #[test]
    fn q4_0_nibbles_and_dequant() {
        // Elements: 0..32, nibble = element % 16, so values (nibble - 8).
        let mut block = BlockQ4_0 {
            d: f32_to_f16(0.25),
            qs: [0; 16],
        };
        for l in 0..32 {
            let nib = (l % 16) as u8;
            let byte = l / 2;
            if l % 2 == 0 {
                block.qs[byte] |= nib;
            } else {
                block.qs[byte] |= nib << 4;
            }
        }
        let mut out = [0f32; QK4_0];
        dequantize_q4_0(&[block], &mut out);
        for l in 0..32 {
            let want = 0.25 * ((l % 16) as i8 - 8) as f32;
            assert_eq!(out[l], want, "element {l}");
        }
    }

    #[test]
    fn q4_k_scale_unpack_and_dequant() {
        // Identity scales: sc = 1, mn = 0 for even sub-blocks; sc = 2, mn = 1 for odd.
        let mut block = BlockQ4_K {
            d: f32_to_f16(0.5),
            dmin: f32_to_f16(0.25),
            scales: [0; 12],
            qs: [0; 128],
        };
        // j<4: sc = scales[j] & 63, mn = scales[j+4] & 63
        // j>=4: mixed. Use j=0..4 via scales[0..4] and scales[4..8], then the
        // high bits of scales[0..4] for j=4..8.
        for j in 0..4 {
            block.scales[j] = (j as u8 + 1) & 0x3F; // sc = j+1
            block.scales[j + 4] = (j as u8 * 2) & 0x3F; // mn = 2j
        }
        // For j >= 4 the unpack reads scales[j+4] and the top 2 bits of scales[j-4].
        // scales[4..8] are already the mn of j<4; set their low 4 bits for j>=4 sc.
        for j in 4..8 {
            let sc = (j as u8 + 1) & 0x0F;
            let old = block.scales[j + 4 - 4]; // scales[j-4] = scales[j-4]
            block.scales[j] = (old & 0xC0) | sc;
            let mn = (j as u8) & 0x0F;
            block.scales[j] = (block.scales[j] & 0xF0) | ((mn & 0x3) << 4) | (mn >> 2);
        }

        // Nibbles: sub-block j, element l -> nibble = (j + l) % 16.
        for j in 0..8 {
            for l in 0..32 {
                let nib = ((j + l) % 16) as u8;
                let byte = (j / 2) * 32 + l;
                if j % 2 == 0 {
                    block.qs[byte] |= nib;
                } else {
                    block.qs[byte] |= nib << 4;
                }
            }
        }

        let mut out = [0f32; QK4_K];
        dequantize_q4_k(&[block], &mut out);
        let d = 0.5f32;
        let dmin = 0.25f32;
        for j in 0..8 {
            let (sc, mn) = get_scale_min_k4(j, &block.scales);
            for l in 0..32 {
                let nib = ((j + l) % 16) as i8 - 8;
                let want = d * sc as f32 * nib as f32 - dmin * mn as f32;
                assert!((out[j * 32 + l] - want).abs() < 1e-6, "j={j} l={l}");
            }
        }
    }

    #[test]
    fn block_sizes_are_gguf_layouts() {
        assert_eq!(std::mem::size_of::<BlockQ8_0>(), 34);
        assert_eq!(std::mem::size_of::<BlockQ4_0>(), 18);
        assert_eq!(std::mem::size_of::<BlockQ4_K>(), 144);
    }
}
