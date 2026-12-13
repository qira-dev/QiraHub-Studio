//! AC-3 / E-AC-3 differential exponent unpacking with `const` 125-entry LUT.

use qhs_asm_kernels::MsbBitReader;
use qhs_core::{Error, Result};
use std::path::PathBuf;

/// Exponent coding strategy per channel/block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpStrategy {
    /// Reuse exponents from the previous block (including E-AC-3 AHT 6-block reuse).
    Reuse = 0,
    /// D15: 1 exponent per bin (3 differential steps per 7-bit group).
    D15 = 1,
    /// D25: 1 exponent per 2 bins.
    D25 = 2,
    /// D45: 1 exponent per 4 bins.
    D45 = 3,
}

impl ExpStrategy {
    /// Parses a 2-bit exponent strategy code.
    #[must_use]
    pub const fn from_bits(v: u32) -> Self {
        match v & 3 {
            0 => Self::Reuse,
            1 => Self::D15,
            2 => Self::D25,
            _ => Self::D45,
        }
    }

    /// Grouping factor (`1`, `2`, or `4`).
    #[must_use]
    pub const fn group_size(self) -> usize {
        match self {
            Self::Reuse => 0,
            Self::D15 => 1,
            Self::D25 => 2,
            Self::D45 => 4,
        }
    }
}

/// Compile-time 125-entry exponent unpack LUT: `g = 25*d0 + 5*d1 + d2` where `d_i in -2..=+2`.
const fn build_exp_lut() -> [[i8; 3]; 125] {
    let mut tbl = [[0i8; 3]; 125];
    let mut g = 0usize;
    while g < 125 {
        let d0 = (g / 25) as i8 - 2;
        let rem = g % 25;
        let d1 = (rem / 5) as i8 - 2;
        let d2 = (rem % 5) as i8 - 2;
        tbl[g] = [d0, d1, d2];
        g += 1;
    }
    tbl
}

/// 125-entry differential exponent LUT (ATSC A/52 Table 7.18).
pub static EXP_UNPACK_LUT: [[i8; 3]; 125] = build_exp_lut();

/// Unpacks `ngrps` 7-bit exponent groups into `exps[start_bin..end_bin]`.
pub fn unpack_exponents(
    reader: &mut MsbBitReader<'_>,
    strategy: ExpStrategy,
    ngrps: usize,
    absexp: u8,
    start_bin: usize,
    end_bin: usize,
    exps: &mut [u8],
) -> Result<()> {
    if strategy == ExpStrategy::Reuse {
        return Ok(());
    }
    let grp_size = strategy.group_size();
    let mut prev = i16::from(absexp);
    if start_bin == 0 && !exps.is_empty() {
        exps[0] = prev.clamp(0, 24) as u8;
    }
    let mut bin = if start_bin == 0 { 1 } else { start_bin };

    for _ in 0..ngrps {
        let code = reader.read_bits(7).ok_or_else(|| Error::DecodeFailed {
            path: PathBuf::from("<ac3-stream>"),
            detail: "truncated exponent group".to_owned(),
        })? as usize;
        if code >= 125 {
            return Err(Error::DecodeFailed {
                path: PathBuf::from("<ac3-stream>"),
                detail: format!("invalid exponent group code {code} >= 125"),
            });
        }
        let deltas = EXP_UNPACK_LUT[code];
        for &d in &deltas {
            prev = (prev + i16::from(d)).clamp(0, 24);
            let exp_val = prev as u8;
            for _ in 0..grp_size {
                if bin < end_bin && bin < exps.len() {
                    exps[bin] = exp_val;
                    bin += 1;
                }
            }
        }
    }
    Ok(())
}
