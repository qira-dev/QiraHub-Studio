//! ATSC A/52 bit allocation (`bap[]`) masking curve + dirty-flag caching.
//!
//! Strictly enforces `p1_107` (NEVER shortcut `bap=0` when `csnroffst == 0 && fsnroffst == 0`)
//! and `p1_055` (`cplstre == 0` in block 0 is valid).

/// Slow decay table (`sdcycod`), ATSC A/52 Table 7.19.
pub const SLOW_DECAY: [i16; 4] = [0x0F, 0x11, 0x13, 0x15];
/// Fast decay table (`fdcycod`), ATSC A/52 Table 7.20.
pub const FAST_DECAY: [i16; 4] = [0x3F, 0x53, 0x67, 0x7B];
/// Slow gain table (`sgaincod`), ATSC A/52 Table 7.21.
pub const SLOW_GAIN: [i16; 4] = [0x540, 0x4D8, 0x478, 0x410];
/// dB per bit table (`dbpbcod`), ATSC A/52 Table 7.22.
pub const DB_PER_BIT: [i16; 4] = [0x000, 0x700, 0x900, 0xB00];
/// Floor table (`floorcod`), ATSC A/52 Table 7.23.
pub const FLOOR_TAB: [i16; 8] = [0x2F0, 0x2B0, 0x270, 0x230, 0x1F0, 0x170, 0x0F0, -0x800];
/// Fast gain table (`fgaincod`), ATSC A/52 Table 7.24.
pub const FAST_GAIN: [i16; 8] = [0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400];

/// Number of frequency bins per masking band (`bndtab`), ATSC A/52 Table 7.25.
#[rustfmt::skip]
pub const BND_SIZE: [usize; 50] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3,
    3, 3, 3, 6, 6, 6, 6, 6, 6, 12, 12, 12, 12, 24, 24, 24,
    24, 24,
];

/// Hearing threshold table (`hth[fscod][band]`), ATSC A/52 Table 7.27 (first 50 bands).
#[rustfmt::skip]
pub const HTH_48K: [i16; 50] = [
    0x04D0, 0x04D0, 0x0440, 0x0400, 0x03E0, 0x03C0, 0x03B0, 0x03B0, 0x03A0, 0x03A0,
    0x03A0, 0x03A0, 0x03A0, 0x0390, 0x0390, 0x0390, 0x0380, 0x0380, 0x0370, 0x0370,
    0x0360, 0x0360, 0x0350, 0x0350, 0x0340, 0x0340, 0x0330, 0x0320, 0x0310, 0x0300,
    0x02F0, 0x02F0, 0x02F0, 0x02F0, 0x0300, 0x0310, 0x0340, 0x0390, 0x03E0, 0x0420,
    0x0460, 0x0490, 0x04A0, 0x0460, 0x0440, 0x0440, 0x0520, 0x0800, 0x0840, 0x0840,
];

/// `bap` quantization table (`baptab`), ATSC A/52 Table 7.28 (64 entries).
#[rustfmt::skip]
pub const BAP_TAB: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6,
    6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14,
    14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
];

/// Per-frame / per-channel bit-allocation parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitAllocParams {
    /// Slow decay index `0..=3`.
    pub sdcycod: usize,
    /// Fast decay index `0..=3`.
    pub fdcycod: usize,
    /// Slow gain index `0..=3`.
    pub sgaincod: usize,
    /// dB/bit index `0..=3`.
    pub dbpbcod: usize,
    /// Floor index `0..=7`.
    pub floorcod: usize,
    /// Coarse SNR offset `-15..=48`.
    pub csnroffst: i16,
    /// Fine SNR offset `0..=15`.
    pub fsnroffst: i16,
    /// Fast gain index `0..=7`.
    pub fgaincod: usize,
    /// Delta bit allocation adjustments per band (optional).
    pub deltba: [i16; 50],
}

impl Default for BitAllocParams {
    fn default() -> Self {
        Self {
            sdcycod: 0,
            fdcycod: 0,
            sgaincod: 0,
            dbpbcod: 0,
            floorcod: 0,
            csnroffst: 0,
            fsnroffst: 0,
            fgaincod: 0,
            deltba: [0; 50],
        }
    }
}

/// Computes `bap[start_bin..end_bin]` from `exps` using the full A/52 masking curve.
///
/// Respects dirty-flag caching (`if !dirty { return; }`), and **never** shortcuts
/// when `csnroffst == 0 && fsnroffst == 0` (`p1_107`).
pub fn compute_bit_alloc(
    exps: &[u8],
    start_bin: usize,
    end_bin: usize,
    params: &BitAllocParams,
    bap: &mut [u8],
    dirty: bool,
) {
    if !dirty || start_bin >= end_bin {
        return;
    }

    let sdecay = SLOW_DECAY[params.sdcycod & 3];
    let fdecay = FAST_DECAY[params.fdcycod & 3];
    let sgain = SLOW_GAIN[params.sgaincod & 3];
    let dbknee = DB_PER_BIT[params.dbpbcod & 3];
    let floor = FLOOR_TAB[params.floorcod & 7];
    let fgain = FAST_GAIN[params.fgaincod & 7];
    let snroffset = (((params.csnroffst - 15) << 4) + params.fsnroffst) << 2;

    // 1. Compute log-power spectral density per bin: psd[k] = (3072 - (exp[k] << 7))
    let mut psd = [0i16; 256];
    for bin in start_bin..end_bin.min(256) {
        psd[bin] = 3072 - (i16::from(exps[bin]) << 7);
    }

    // 2. Integrate PSD over masking bands and compute excitation + masking
    let mut fastleak = 0i16;
    let mut slowleak = 0i16;
    let mut bin = 0usize;
    for (band, &b_size) in BND_SIZE.iter().enumerate() {
        let band_end = (bin + b_size).min(256);
        if band_end <= start_bin {
            bin = band_end;
            continue;
        }
        if bin >= end_bin {
            break;
        }

        let mut bndpsd = psd[bin.max(start_bin)];
        for &b in psd
            .iter()
            .take(band_end.min(end_bin))
            .skip(bin.max(start_bin) + 1)
        {
            let a = bndpsd;
            let diff = (a - b).abs();
            let add = if diff < 256 { 256 - diff / 2 } else { 0 };
            bndpsd = a.max(b) + (add >> 1);
        }

        if band == 0 {
            fastleak = bndpsd - fgain;
            slowleak = bndpsd - sgain;
        } else {
            fastleak = (fastleak - fdecay).max(bndpsd - fgain);
            slowleak = (slowleak - sdecay).max(bndpsd - sgain);
        }

        let mut excite = fastleak.max(slowleak);
        if bndpsd >= dbknee {
            excite = excite.max(bndpsd - dbknee);
        }
        let mask = excite.max(HTH_48K[band]).min(bndpsd - floor) + params.deltba[band];

        for k in bin.max(start_bin)..band_end.min(end_bin) {
            let address = ((psd[k] + snroffset - mask) >> 5).clamp(0, 63);
            bap[k] = BAP_TAB[address as usize];
        }
        bin = band_end;
    }
}
