//! TrueHD (`0xF8726FBA`) / MLP (`0xF8726FBB`) Major Sync, explicit VBR TrueHD vs
//! CBR MLP access-unit timing split (`p2_220`), and `lossless_check` verification.

use qhs_asm_kernels::MsbBitReader;
use qhs_core::{
    Error, Result,
    contracts::{AudioCodecProfile, SpeakerMask},
};
use std::path::PathBuf;

/// TrueHD Major Syncword (`0xF8726FBA`).
pub const TRUEHD_MAJOR_SYNC: u32 = 0xF872_6FBA;
/// MLP (DVD-Audio) Major Syncword (`0xF8726FBB`).
pub const MLP_MAJOR_SYNC: u32 = 0xF872_6FBB;

/// Access-unit timing mode (`p2_220`: VBR TrueHD vs CBR MLP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessUnitTiming {
    /// TrueHD VBR: `input_timing` is a 16-bit FIFO/presentation timestamp delta; AU size varies.
    TrueHdVbr {
        /// 16-bit access-unit input timing stamp.
        input_timing: u16,
    },
    /// MLP CBR: fixed-rate access units with constant bitrate cadence.
    MlpCbr {
        /// Constant bit-rate index / cadence.
        cbr_cadence: u16,
    },
}

/// Parsed TrueHD / MLP Major Sync header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrueHdMajorSync {
    /// `true` for TrueHD (`0xF8726FBA`), `false` for MLP (`0xF8726FBB`).
    pub is_truehd: bool,
    /// Native sample rate in Hz (`48000`, `96000`, `192000`, `44100`, `88200`, `176400`).
    pub sample_rate: u32,
    /// Samples per access unit (`40` @ 48 kHz, `80` @ 96 kHz, `160` @ 192 kHz).
    pub block_size: usize,
    /// Number of substreams (`1..=4`; substream 3 carries up to 16ch Atmos).
    pub num_substreams: u8,
    /// Maximum decoded channel count across active substreams.
    pub channels: u8,
    /// Native bit depth (`16` or `24`).
    pub bit_depth: u8,
    /// Explicit VBR TrueHD vs CBR MLP timing (`p2_220`).
    pub timing: AccessUnitTiming,
    /// Speaker layout mask.
    pub speaker_mask: SpeakerMask,
    /// Codec profile.
    pub codec: AudioCodecProfile,
}

fn decode_err(detail: impl Into<String>) -> Error {
    Error::DecodeFailed {
        path: PathBuf::from("<truehd-stream>"),
        detail: detail.into(),
    }
}

/// Maps TrueHD/MLP 4-bit `ratebits` to `(sample_rate, block_size)`.
#[must_use]
pub const fn decode_rate_bits(ratebits: u8) -> (u32, usize) {
    let base = if (ratebits & 8) != 0 { 44_100 } else { 48_000 };
    let mult = 1u32 << (ratebits & 3);
    (base * mult, 40 * (mult as usize))
}

/// Parses a TrueHD (`0xF8726FBA`) or MLP (`0xF8726FBB`) Major Sync + access-unit header (`p2_220`).
pub fn parse_major_sync(pkt: &[u8]) -> Result<(TrueHdMajorSync, usize)> {
    if pkt.len() < 32 {
        return Err(decode_err("truncated TrueHD/MLP access unit"));
    }
    // First 4 bytes: check_nibble(4) + access_unit_length(12) + input_timing(16)
    let mut r = MsbBitReader::new(pkt);
    let _check_nibble = r.read_bits(4).unwrap_or(0);
    let au_len_words = r.read_bits(12).unwrap_or(0) as usize;
    let au_len_bytes = au_len_words * 2;
    let timing_raw = r.read_bits(16).unwrap_or(0) as u16;

    let sync = r.read_bits(32).unwrap_or(0);
    let is_truehd = match sync {
        TRUEHD_MAJOR_SYNC => true,
        MLP_MAJOR_SYNC => false,
        _ => {
            return Err(decode_err(format!(
                "invalid TrueHD/MLP major sync 0x{sync:08X}"
            )));
        }
    };

    let ratebits = r.read_bits(4).unwrap_or(0) as u8;
    let (sample_rate, block_size) = decode_rate_bits(ratebits);
    let _ = r.read_bits(4);
    let chan_raw = r.read_bits(4).unwrap_or(6) as u8;
    let quant_bits = r.read_bits(4).unwrap_or(0);
    let bit_depth = if is_truehd || quant_bits > 0 {
        24
    } else {
        16
    };
    let _ = r.read_bits(32);
    let is_vbr = r.read_bits(1).unwrap_or(u32::from(is_truehd)) != 0;
    let _peak_data_rate = r.read_bits(15).unwrap_or(0);
    let num_substreams = (r.read_bits(4).unwrap_or(1) as u8).clamp(1, 4);
    let _ = r.read_bits(4);

    // Explicit VBR TrueHD vs CBR MLP timing split (`p2_220`).
    let timing = if is_truehd || is_vbr {
        AccessUnitTiming::TrueHdVbr {
            input_timing: timing_raw,
        }
    } else {
        AccessUnitTiming::MlpCbr {
            cbr_cadence: timing_raw,
        }
    };

    let (channels, speaker_mask, codec) = match num_substreams {
        4 => (
            16,
            SpeakerMask::ATMOS_9_1_6,
            if is_truehd {
                AudioCodecProfile::TrueHdAtmos
            } else {
                AudioCodecProfile::Mlp
            },
        ),
        3 => (
            8,
            SpeakerMask::SURROUND_7_1,
            if is_truehd {
                AudioCodecProfile::TrueHd
            } else {
                AudioCodecProfile::Mlp
            },
        ),
        _ => {
            let ch = chan_raw.clamp(2, 6);
            let mask = if ch >= 6 {
                SpeakerMask::SURROUND_5_1
            } else {
                SpeakerMask::STEREO
            };
            (
                ch,
                mask,
                if is_truehd {
                    AudioCodecProfile::TrueHd
                } else {
                    AudioCodecProfile::Mlp
                },
            )
        }
    };

    let header_bytes = (pkt.len() * 8 - r.bits_remaining()).div_ceil(8);
    let _ = au_len_bytes;

    Ok((
        TrueHdMajorSync {
            is_truehd,
            sample_rate,
            block_size,
            num_substreams,
            channels,
            bit_depth,
            timing,
            speaker_mask,
            codec,
        },
        header_bytes,
    ))
}

/// Computes the MLP/TrueHD `lossless_check` byte across `samples[ch][..]` at restart boundaries.
#[must_use]
pub fn compute_lossless_check(samples: &[Vec<i32>], frame_idx: usize) -> u8 {
    let mut xor_acc: i32 = 0;
    for (ch, plane) in samples.iter().enumerate() {
        if let Some(&s) = plane.get(frame_idx) {
            xor_acc ^= s.wrapping_shl((ch as u32) & 7);
        }
    }
    ((xor_acc >> 16) ^ (xor_acc >> 8) ^ xor_acc) as u8
}
