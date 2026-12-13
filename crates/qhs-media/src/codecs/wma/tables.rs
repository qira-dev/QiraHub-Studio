//! WMA (`0x0160` v1, `0x0161` v2, `0x0162` Pro, `0x0163` Lossless) Huffman,
//! bark-band, and exponent tables.

use qhs_core::contracts::AudioCodecProfile;

/// WMA codec tag / version (`0x0160..=0x0163`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum WmaVersion {
    /// Windows Media Audio v1 (`0x0160`).
    V1 = 0x0160,
    /// Windows Media Audio v2 (`0x0161`).
    V2 = 0x0161,
    /// Windows Media Audio Professional (`0x0162`).
    Pro = 0x0162,
    /// Windows Media Audio Lossless (`0x0163`).
    Lossless = 0x0163,
}

impl WmaVersion {
    /// Converts a WAVEFORMATEX `wFormatTag` to [`WmaVersion`].
    #[must_use]
    pub const fn from_format_tag(tag: u16) -> Option<Self> {
        match tag {
            0x0160 => Some(Self::V1),
            0x0161 => Some(Self::V2),
            0x0162 => Some(Self::Pro),
            0x0163 => Some(Self::Lossless),
            _ => None,
        }
    }

    /// Maps to [`AudioCodecProfile`].
    #[must_use]
    pub const fn to_profile(self) -> AudioCodecProfile {
        match self {
            Self::V1 => AudioCodecProfile::WmaV1,
            Self::V2 => AudioCodecProfile::WmaV2,
            Self::Pro => AudioCodecProfile::WmaPro,
            Self::Lossless => AudioCodecProfile::WmaLossless,
        }
    }
}

/// 25-band Bark critical-band upper bin boundaries for 44.1/48 kHz 2048-pt MDCT.
#[rustfmt::skip]
pub const WMA_BARK_BANDS_48K: [usize; 25] = [
    4, 8, 12, 16, 20, 24, 29, 34, 40, 47, 55, 64, 75,
    88, 104, 124, 148, 178, 215, 260, 316, 384, 468, 572, 1024,
];

/// Compile-time 128-entry exponent power-of-10 LUT (`10^(exp / 16.0)`).
const fn build_wma_exp_lut() -> [f32; 128] {
    let mut tbl = [0.0f32; 128];
    let mut i = 0usize;
    while i < 128 {
        // Approximate 10^((i - 64) / 16.0) = exp((i - 64) * ln(10) / 16.0)
        let x = (i as f64 - 64.0) * 0.143_911_567_6;
        tbl[i] = const_exp_f64(x) as f32;
        i += 1;
    }
    tbl
}

const fn const_exp_f64(x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1;
    while k < 24 {
        term *= x / (k as f64);
        sum += term;
        k += 1;
    }
    sum
}

/// Precomputed WMA exponent scale LUT.
pub static WMA_EXP_LUT: [f32; 128] = build_wma_exp_lut();

/// Compact Huffman coefficient table for WMA v1/v2/Pro spectral runs.
#[rustfmt::skip]
pub const WMA_COEFF_VLC: [(u8, i8); 16] = [
    (1, 0), (2, 1), (2, -1), (3, 2),
    (3, -2), (4, 3), (4, -3), (5, 4),
    (5, -4), (6, 5), (6, -5), (7, 6),
    (7, -6), (8, 7), (8, -7), (8, 8),
];
