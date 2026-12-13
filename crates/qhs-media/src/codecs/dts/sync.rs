//! DTS Coherent Acoustics streaming 14-bit/16-bit LE/BE pre-normalizer (`p2_094`),
//! Core header parsing, and ExSS/XLL extension discovery.

use qhs_asm_kernels::MsbBitReader;
use qhs_core::{
    Error, Result,
    contracts::{AudioCodecProfile, SpeakerMask},
};
use std::path::PathBuf;

/// 16-bit big-endian DTS Core syncword.
pub const DTS_SYNC_16BE: u32 = 0x7FFE_8001;
/// 16-bit little-endian DTS Core syncword.
pub const DTS_SYNC_16LE: u32 = 0xFE7F_0180;
/// 14-bit big-endian DTS Core syncword.
pub const DTS_SYNC_14BE: u32 = 0x1FFF_E800;
/// 14-bit little-endian DTS Core syncword.
pub const DTS_SYNC_14LE: u32 = 0xFF1F_00E8;
/// DTS Extension Substream (ExSS) syncword.
pub const DTS_SYNC_EXSS: u32 = 0x6458_2025;
/// DTS-HD Master Audio (XLL) syncword.
pub const DTS_SYNC_XLL: u32 = 0x41A2_9547;
/// DTS-HD X96 syncword.
pub const DTS_SYNC_X96: u32 = 0x1D95_F262;
/// DTS-HD XBR syncword.
pub const DTS_SYNC_XBR: u32 = 0x655E_315E;
/// DTS-HD XXCH syncword.
pub const DTS_SYNC_XXCH: u32 = 0x4700_4A03;

/// DTS Core sample rate table (`sfreq`, ETSI TS 102 114 Table 5.4).
pub const DTS_SAMPLE_RATES: [u32; 16] = [
    0, 8_000, 16_000, 32_000, 0, 0, 11_025, 22_050, 44_100, 0, 0, 12_000, 24_000, 48_000, 0, 0,
];

/// Detected input bitstream packing format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtsPacking {
    /// 16-bit big-endian (native).
    Be16,
    /// 16-bit byte-swapped little-endian.
    Le16,
    /// 14-bit big-endian (14 useful bits per 16-bit word).
    Be14,
    /// 14-bit little-endian (byte-swapped 14 useful bits per 16-bit word).
    Le14,
}

/// Parsed DTS Core frame header.
#[derive(Clone, Debug, PartialEq)]
pub struct DtsCoreHeader {
    /// Normal vs termination frame (`ftype == 1`).
    pub is_normal: bool,
    /// Number of 32-sample PCM blocks per frame (`nblks + 1`, typically `8..=32`).
    pub num_blocks: usize,
    /// Core frame size in bytes (in normalized 16-bit BE domain).
    pub frame_bytes: usize,
    /// Audio channel arrangement (`amode`, `0..=63`).
    pub amode: u8,
    /// Core sample rate in Hz.
    pub sample_rate: u32,
    /// LFE flag (`lfe > 0`).
    pub lfe_present: bool,
    /// Core channel count (including LFE if present).
    pub channels: u8,
    /// Speaker mask for core bed.
    pub speaker_mask: SpeakerMask,
    /// Whether CRC-16 is present in core frame.
    pub crc_present: bool,
    /// Bit offset where core audio subband data begins.
    pub audio_bit_offset: usize,
}

fn decode_err(detail: impl Into<String>) -> Error {
    Error::DecodeFailed {
        path: PathBuf::from("<dts-stream>"),
        detail: detail.into(),
    }
}

/// Streaming pre-normalizer converting 14-bit/16-bit LE/BE DTS packets into a reusable
/// 16-bit big-endian scratch buffer (`p2_094`).
pub fn normalize_dts_bitstream<'a>(
    pkt: &'a [u8],
    scratch: &'a mut Vec<u8>,
) -> Result<(&'a [u8], DtsPacking)> {
    if pkt.len() < 8 {
        return Err(decode_err(format!("DTS packet too short ({} bytes)", pkt.len())));
    }
    let sync = u32::from_be_bytes([pkt[0], pkt[1], pkt[2], pkt[3]]);
    let packing = match sync {
        DTS_SYNC_16BE => return Ok((pkt, DtsPacking::Be16)),
        DTS_SYNC_16LE => DtsPacking::Le16,
        DTS_SYNC_14BE => DtsPacking::Be14,
        DTS_SYNC_14LE => DtsPacking::Le14,
        _ => {
            return Err(decode_err(format!("invalid DTS syncword 0x{sync:08X}")));
        }
    };

    scratch.clear();
    match packing {
        DtsPacking::Be16 => unreachable!(),
        DtsPacking::Le16 => {
            let even = pkt.len() & !1;
            scratch.reserve(even);
            for pair in pkt[..even].as_chunks::<2>().0 {
                scratch.push(pair[1]);
                scratch.push(pair[0]);
            }
        }
        DtsPacking::Be14 | DtsPacking::Le14 => {
            // Pack 14 useful bits from each 16-bit word into MSB-first byte stream.
            let mut acc: u32 = 0;
            let mut bits: u8 = 0;
            for pair in pkt[..(pkt.len() & !1)].as_chunks::<2>().0 {
                let w = if packing == DtsPacking::Be14 {
                    u16::from_be_bytes(*pair)
                } else {
                    u16::from_le_bytes(*pair)
                };
                let w14 = u32::from(w & 0x3FFF);
                acc = (acc << 14) | w14;
                bits += 14;
                while bits >= 8 {
                    bits -= 8;
                    scratch.push(((acc >> bits) & 0xFF) as u8);
                }
            }
            if bits > 0 {
                scratch.push(((acc << (8 - bits)) & 0xFF) as u8);
            }
        }
    }

    Ok((scratch.as_slice(), packing))
}

/// Maps DTS `amode` + `lfe` to [`SpeakerMask`] and channel count.
#[must_use]
pub const fn dts_speaker_mask(amode: u8, lfe: bool) -> (SpeakerMask, u8) {
    let base = match amode {
        0 => SpeakerMask::FC,
        1..=4 => SpeakerMask::FL | SpeakerMask::FR,
        5 => SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::FC,
        6 | 7 => SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::BL,
        8 => SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::FC | SpeakerMask::BL,
        _ => {
            SpeakerMask::FL
                | SpeakerMask::FR
                | SpeakerMask::FC
                | SpeakerMask::BL
                | SpeakerMask::BR
        }
    };
    let mask = SpeakerMask(if lfe { base | SpeakerMask::LFE } else { base });
    (mask, mask.channel_count())
}

/// Parses a normalized 16-bit big-endian DTS Core frame header.
pub fn parse_dts_core_header(frame: &[u8]) -> Result<DtsCoreHeader> {
    if frame.len() < 12 {
        return Err(decode_err("truncated DTS Core frame"));
    }
    let sync = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if sync != DTS_SYNC_16BE {
        return Err(decode_err(format!(
            "expected normalized 0x7FFE8001 syncword, got 0x{sync:08X}"
        )));
    }

    let mut r = MsbBitReader::new(frame);
    let _sync = r.read_bits(32);
    let ftype = r.read_bits(1).unwrap_or(1) != 0;
    let _deficit = r.read_bits(5).unwrap_or(31);
    let crc_present = r.read_bits(1).unwrap_or(0) != 0;
    let nblks = r.read_bits(7).unwrap_or(15) as usize;
    let fsize = r.read_bits(14).unwrap_or(0) as usize;
    let amode = r.read_bits(6).unwrap_or(2) as u8;
    let sfreq = r.read_bits(4).unwrap_or(13) as usize;
    let _rate = r.read_bits(5).unwrap_or(0);
    let _mix = r.read_bits(1);
    let _dynf = r.read_bits(1);
    let _timef = r.read_bits(1);
    let _auxf = r.read_bits(1);
    let _hdcd = r.read_bits(1);
    let _ext_audio_id = r.read_bits(3);
    let _ext_audio = r.read_bits(1);
    let _aspf = r.read_bits(1);
    let lfe = r.read_bits(2).unwrap_or(0) > 0;
    let _predictor_history = r.read_bits(1);
    if crc_present {
        let _h_crc = r.read_bits(16);
    }
    let _multirate_inter = r.read_bits(1);
    let _version = r.read_bits(4);
    let _copy_hist = r.read_bits(2);
    let _pcmr = r.read_bits(3);
    let _sumf = r.read_bits(1);
    let _sums = r.read_bits(1);
    let _dialnorm_flag = r.read_bits(1);
    let _dialnorm_bits = r.read_bits(4);

    let frame_bytes = fsize + 1;
    if frame_bytes < 16 || frame.len() < frame_bytes {
        return Err(decode_err(format!(
            "invalid or truncated DTS frame_bytes={frame_bytes} (have {})",
            frame.len()
        )));
    }
    let sample_rate = DTS_SAMPLE_RATES.get(sfreq).copied().unwrap_or(0);
    if sample_rate == 0 {
        return Err(decode_err(format!("unsupported DTS sfreq={sfreq}")));
    }

    let (speaker_mask, channels) = dts_speaker_mask(amode, lfe);
    let audio_bit_offset = frame.len() * 8 - r.bits_remaining();

    Ok(DtsCoreHeader {
        is_normal: ftype,
        num_blocks: nblks + 1,
        frame_bytes,
        amode,
        sample_rate,
        lfe_present: lfe,
        channels,
        speaker_mask,
        crc_present,
        audio_bit_offset,
    })
}

/// Scans trailing bytes after the Core frame for ExSS (`0x64582025`) or XLL (`0x41A29547`).
#[must_use]
pub fn find_extension_sync(tail: &[u8], target_sync: u32) -> Option<usize> {
    if tail.len() < 4 {
        return None;
    }
    let target = target_sync.to_be_bytes();
    tail.windows(4).position(|w| w == target)
}

/// Classifies the DTS codec profile based on detected extensions.
#[must_use]
pub const fn classify_dts_profile(has_xll: bool, has_x96: bool, has_xxch: bool, has_xbr: bool) -> AudioCodecProfile {
    if has_xll {
        AudioCodecProfile::DtsHdMa
    } else if has_xbr || has_xxch {
        AudioCodecProfile::DtsHdHr
    } else if has_x96 {
        AudioCodecProfile::Dts9624
    } else {
        AudioCodecProfile::DtsCore
    }
}
