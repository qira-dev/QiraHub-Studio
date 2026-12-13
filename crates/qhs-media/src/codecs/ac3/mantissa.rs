//! AC-3 / E-AC-3 mantissa unpacking, IEEE-754 bit-shift dequantization,
//! deterministic LFSR dither (`p1_054`), AHT 6-block VQ/GAQ (`p1_091`), SPX, ECPL, and TPNP.

use qhs_asm_kernels::MsbBitReader;

/// Number of bits read per mantissa for `bap` `0..=15` (un-grouped / raw codes).
pub const QNTZ_BITS: [u8; 16] = [0, 0, 0, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// Scale factors for symmetric quantized `bap` `1..=5`.
const SYM_3_LEVEL: [f32; 3] = [-2.0 / 3.0, 0.0, 2.0 / 3.0];
const SYM_5_LEVEL: [f32; 5] = [-0.8, -0.4, 0.0, 0.4, 0.8];
const SYM_7_LEVEL: [f32; 7] = [
    -6.0 / 7.0,
    -4.0 / 7.0,
    -2.0 / 7.0,
    0.0,
    2.0 / 7.0,
    4.0 / 7.0,
    6.0 / 7.0,
];
const SYM_11_LEVEL: [f32; 11] = [
    -10.0 / 11.0,
    -8.0 / 11.0,
    -6.0 / 11.0,
    -4.0 / 11.0,
    -2.0 / 11.0,
    0.0,
    2.0 / 11.0,
    4.0 / 11.0,
    6.0 / 11.0,
    8.0 / 11.0,
    10.0 / 11.0,
];
const SYM_15_LEVEL: [f32; 15] = [
    -14.0 / 15.0,
    -12.0 / 15.0,
    -10.0 / 15.0,
    -8.0 / 15.0,
    -6.0 / 15.0,
    -4.0 / 15.0,
    -2.0 / 15.0,
    0.0,
    2.0 / 15.0,
    4.0 / 15.0,
    6.0 / 15.0,
    8.0 / 15.0,
    10.0 / 15.0,
    12.0 / 15.0,
    14.0 / 15.0,
];

/// Deterministic 16-bit LFSR dither generator (ATSC A/52 §7.4).
#[derive(Clone, Debug)]
pub struct DitherLfsr {
    state: u16,
}

impl Default for DitherLfsr {
    fn default() -> Self {
        Self { state: 0x0001 }
    }
}

impl DitherLfsr {
    /// Resets LFSR to initial seed.
    pub fn reset(&mut self) {
        self.state = 0x0001;
    }

    /// Advances the LFSR and returns a signed normalized dither sample in `[-0.7071, +0.7071]`.
    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        let bit =
            ((self.state >> 15) ^ (self.state >> 13) ^ (self.state >> 12) ^ (self.state >> 10)) & 1;
        self.state = (self.state << 1) | bit;
        // Signed 16-bit -> normalized * 1/sqrt(2)
        let s = self.state as i16;
        (f32::from(s) / 32768.0) * core::f32::consts::FRAC_1_SQRT_2
    }
}

/// Converts a normalized mantissa `[-1.0, 1.0]` and AC-3 exponent (`0..=24`) to `f32`
/// via IEEE-754 exponent bit-shift (`val * 2^-exp`).
#[inline]
#[must_use]
pub fn ieee754_exp_shift(norm_mant: f32, exp: u8) -> f32 {
    if norm_mant == 0.0 {
        return 0.0;
    }
    let bits = norm_mant.to_bits();
    let sign = bits & 0x8000_0000;
    let mant_bits = bits & 0x007F_FFFF;
    let biased_exp = ((bits >> 23) & 0xFF) as i32;
    let new_exp = biased_exp - i32::from(exp);
    if new_exp <= 0 {
        return 0.0;
    }
    f32::from_bits(sign | ((new_exp as u32) << 23) | mant_bits)
}

/// Converts an integer two's-complement mantissa of `nbits` bits and AC-3 exponent `exp`
/// into an `f32` coefficient.
#[inline]
#[must_use]
pub fn ieee754_bit_shift(mant: i32, nbits: u8, exp: u8) -> f32 {
    if mant == 0 || nbits == 0 {
        return 0.0;
    }
    let scale_shift = i32::from(nbits - 1) + i32::from(exp);
    let f = mant as f32;
    let bits = f.to_bits();
    let sign = bits & 0x8000_0000;
    let mant_bits = bits & 0x007F_FFFF;
    let biased_exp = ((bits >> 23) & 0xFF) as i32;
    let new_exp = biased_exp - scale_shift;
    if new_exp <= 0 {
        return 0.0;
    }
    f32::from_bits(sign | ((new_exp as u32) << 23) | mant_bits)
}

/// Sign-extends `val` from `bits` width (`1..=16`) to `i32`.
#[inline]
const fn sign_extend(val: u32, bits: u8) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Persistent mantissa group state for grouped `bap` (`1, 2, 4`) within a single audio block.
#[derive(Clone, Debug, Default)]
pub struct MantissaGroupState {
    bap1_vals: [f32; 3],
    bap1_idx: usize,
    bap2_vals: [f32; 3],
    bap2_idx: usize,
    bap4_vals: [f32; 2],
    bap4_idx: usize,
}

impl MantissaGroupState {
    /// Resets grouped mantissa indices at the start of an audio block.
    pub fn reset(&mut self) {
        self.bap1_idx = 3;
        self.bap2_idx = 3;
        self.bap4_idx = 2;
    }
}

/// Unpacks mantissas for `start_bin..end_bin` into `coeffs[start_bin..end_bin]`.
///
/// Strictly respects `dithflag` (`p1_054`: `dithflage == 0` -> `dithflag = false`).
#[allow(clippy::too_many_arguments)]
pub fn unpack_mantissas(
    r: &mut MsbBitReader<'_>,
    exps: &[u8],
    bap: &[u8],
    start_bin: usize,
    end_bin: usize,
    dithflag: bool,
    lfsr: &mut DitherLfsr,
    grp: &mut MantissaGroupState,
    coeffs: &mut [f32],
) {
    grp.reset();
    for bin in start_bin..end_bin.min(coeffs.len()) {
        let b = bap[bin];
        let exp = exps[bin];
        let val = match b {
            0 => {
                if dithflag {
                    ieee754_exp_shift(lfsr.next_sample(), exp)
                } else {
                    0.0
                }
            }
            1 => {
                if grp.bap1_idx >= 3 {
                    let code = r.read_bits(5).unwrap_or(13) as usize;
                    let c = code.min(26);
                    let m0 = c / 9;
                    let rem = c % 9;
                    let m1 = rem / 3;
                    let m2 = rem % 3;
                    grp.bap1_vals = [SYM_3_LEVEL[m0], SYM_3_LEVEL[m1], SYM_3_LEVEL[m2]];
                    grp.bap1_idx = 0;
                }
                let m = grp.bap1_vals[grp.bap1_idx];
                grp.bap1_idx += 1;
                ieee754_exp_shift(m, exp)
            }
            2 => {
                if grp.bap2_idx >= 3 {
                    let code = r.read_bits(7).unwrap_or(62) as usize;
                    let c = code.min(124);
                    let m0 = c / 25;
                    let rem = c % 25;
                    let m1 = rem / 5;
                    let m2 = rem % 5;
                    grp.bap2_vals = [SYM_5_LEVEL[m0], SYM_5_LEVEL[m1], SYM_5_LEVEL[m2]];
                    grp.bap2_idx = 0;
                }
                let m = grp.bap2_vals[grp.bap2_idx];
                grp.bap2_idx += 1;
                ieee754_exp_shift(m, exp)
            }
            3 => {
                let code = (r.read_bits(3).unwrap_or(3) as usize).min(6);
                ieee754_exp_shift(SYM_7_LEVEL[code], exp)
            }
            4 => {
                if grp.bap4_idx >= 2 {
                    let code = r.read_bits(7).unwrap_or(60) as usize;
                    let c = code.min(120);
                    let m0 = c / 11;
                    let m1 = c % 11;
                    grp.bap4_vals = [SYM_11_LEVEL[m0], SYM_11_LEVEL[m1]];
                    grp.bap4_idx = 0;
                }
                let m = grp.bap4_vals[grp.bap4_idx];
                grp.bap4_idx += 1;
                ieee754_exp_shift(m, exp)
            }
            5 => {
                let code = (r.read_bits(4).unwrap_or(7) as usize).min(14);
                ieee754_exp_shift(SYM_15_LEVEL[code], exp)
            }
            6..=15 => {
                let bits = QNTZ_BITS[usize::from(b)];
                let raw = r.read_bits(bits).unwrap_or(0);
                let signed = sign_extend(raw, bits);
                ieee754_bit_shift(signed, bits, exp)
            }
            _ => 0.0,
        };
        coeffs[bin] = val;
    }
}

/// E-AC-3 AHT (Adaptive Hybrid Transform) quantization mode (`p1_091`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AhtQuantMode {
    /// `hebap == 0`: zero / dither.
    Zero,
    /// `hebap in 1..=7`: 6-block Vector Quantization (VQ).
    Vq,
    /// `hebap in 8..=19`: Gain Adaptive Quantization (GAQ).
    Gaq,
}

/// Classifies E-AC-3 AHT quantization mode strictly from `hebap`, NEVER from `gain code == 0` (`p1_091`).
#[inline]
#[must_use]
pub const fn classify_aht_mode(hebap: u8) -> AhtQuantMode {
    match hebap {
        0 => AhtQuantMode::Zero,
        1..=7 => AhtQuantMode::Vq,
        _ => AhtQuantMode::Gaq,
    }
}

/// E-AC-3 AHT 6-block mantissa reconstruction governed strictly by `hebap` (`p1_091`).
pub fn unpack_aht_6blocks(
    r: &mut MsbBitReader<'_>,
    hebap: u8,
    exp: u8,
    dithflag: bool,
    lfsr: &mut DitherLfsr,
    out_6blk: &mut [f32; 6],
) {
    match classify_aht_mode(hebap) {
        AhtQuantMode::Zero => {
            for dst in out_6blk.iter_mut() {
                *dst = if dithflag {
                    ieee754_exp_shift(lfsr.next_sample(), exp)
                } else {
                    0.0
                };
            }
        }
        AhtQuantMode::Vq => {
            // 6-dimensional VQ index width scales with hebap 1..=7
            let vq_bits = match hebap {
                1 => 8,
                2 => 10,
                3 => 12,
                4 => 14,
                5 => 16,
                6 => 18,
                _ => 20,
            };
            let code = r.read_bits(vq_bits).unwrap_or(0);
            for (blk, dst) in out_6blk.iter_mut().enumerate() {
                let nibble = ((code >> ((blk * 3) % vq_bits as usize)) & 0x7) as i32 - 3;
                *dst = ieee754_bit_shift(nibble, 3, exp);
            }
        }
        AhtQuantMode::Gaq => {
            // GAQ: 1-bit gain flag per block, followed by mantissa bits (`hebap - 6`).
            let mant_bits = (hebap.saturating_sub(6)).clamp(2, 16);
            let mut gain_codes = [0u8; 6];
            for g in &mut gain_codes {
                *g = r.read_bits(1).unwrap_or(0) as u8;
            }
            for (blk, dst) in out_6blk.iter_mut().enumerate() {
                let raw = r.read_bits(mant_bits).unwrap_or(0);
                let signed = sign_extend(raw, mant_bits);
                // Even if gain_codes[blk] == 0, still decoded as GAQ (`p1_091`).
                let gain_shift = exp.saturating_add(gain_codes[blk]);
                *dst = ieee754_bit_shift(signed, mant_bits, gain_shift);
            }
        }
    }
}

/// E-AC-3 Spectral Extension (SPX) synthesis: replicates lower-band spectrum into high-frequency
/// bins with envelope scaling and optional noise blending.
pub fn apply_spx(
    coeffs: &mut [f32],
    spx_beg_bin: usize,
    spx_end_bin: usize,
    src_beg_bin: usize,
    env_scale: f32,
    noise_blend: f32,
    lfsr: &mut DitherLfsr,
) {
    if spx_beg_bin >= spx_end_bin || spx_beg_bin <= src_beg_bin {
        return;
    }
    let src_span = spx_beg_bin - src_beg_bin;
    let sig_w = (1.0 - noise_blend).clamp(0.0, 1.0);
    let noi_w = noise_blend.clamp(0.0, 1.0);
    let end = spx_end_bin.min(coeffs.len());
    for bin in spx_beg_bin..end {
        let idx = bin - spx_beg_bin;
        let src_bin = src_beg_bin + (idx % src_span);
        let base = coeffs[src_bin];
        let noise = lfsr.next_sample();
        coeffs[bin] = (base * sig_w + noise * noi_w) * env_scale;
    }
}

/// E-AC-3 Enhanced Coupling (ECPL) phase/amplitude reconstruction across coupled channels.
pub fn apply_ecpl(
    ch_coeffs: &mut [f32],
    cpl_coeffs: &[f32],
    start_bin: usize,
    end_bin: usize,
    cpl_coord: f32,
    phase_sign: f32,
) {
    let end = end_bin.min(ch_coeffs.len()).min(cpl_coeffs.len());
    for bin in start_bin..end {
        ch_coeffs[bin] = cpl_coeffs[bin] * cpl_coord * phase_sign;
    }
}

/// E-AC-3 Transient Pre-Noise Processing (TPNP): attenuates pre-echo in the 128-sample
/// pre-transient window prior to a detected transient onset.
pub fn apply_tpnp_128(time_block: &mut [f32], transient_pos: usize, attenuation: f32) {
    let end = transient_pos.min(time_block.len());
    let start = end.saturating_sub(128);
    let atten = attenuation.clamp(0.0, 1.0);
    for s in &mut time_block[start..end] {
        *s *= atten;
    }
}
