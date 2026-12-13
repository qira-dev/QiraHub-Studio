//! AC-3 / E-AC-3 frame synchronization, 256-entry CRC-16 LUT, byte-swap scratch,
//! and Bit Stream Information (BSI) parsing.

use qhs_asm_kernels::MsbBitReader;
use qhs_core::{
    Error, Result,
    contracts::{AudioCodecProfile, SpeakerMask},
};
use std::path::PathBuf;

/// Big-endian AC-3 / E-AC-3 syncword.
pub const SYNCWORD_BE: u16 = 0x0B77;
/// 16-bit byte-swapped (little-endian) AC-3 syncword.
pub const SYNCWORD_LE: u16 = 0x770B;
/// Maximum independent/dependent substreams per E-AC-3 frame (`p1_048`).
pub const MAX_SUBSTREAMS: usize = 8;
/// Maximum full-bandwidth channels per substream.
pub const MAX_FBW_CHANNELS: usize = 5;
/// Total channels including LFE.
pub const MAX_CHANNELS: usize = 6;

/// Compile-time 256-entry CRC-16 LUT (`0x8005` MSB-first per ATSC A/52 §7.15).
const fn build_crc16_lut() -> [u16; 256] {
    let mut tbl = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x8005;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        tbl[i] = crc;
        i += 1;
    }
    tbl
}

static CRC16_LUT: [u16; 256] = build_crc16_lut();

/// Computes ATSC A/52 CRC-16 over `data` starting from `init` (usually `0`).
#[must_use]
pub fn crc16_a52(data: &[u8], mut crc: u16) -> u16 {
    for &b in data {
        let idx = ((crc >> 8) as u8) ^ b;
        crc = (crc << 8) ^ CRC16_LUT[usize::from(idx)];
    }
    crc
}

/// AC-3 frame size in 16-bit words (`[fscod][frmsizecod]`), ATSC A/52 Table 5.18.
#[rustfmt::skip]
const AC3_FRAME_SIZE_WORDS: [[u16; 38]; 3] = [
    // 48 kHz
    [
        64, 64, 80, 80, 96, 96, 112, 112, 128, 128, 160, 160, 192, 192, 224, 224,
        256, 256, 320, 320, 384, 384, 448, 448, 512, 512, 640, 640, 768, 768, 896, 896,
        1024, 1024, 1152, 1152, 1280, 1280,
    ],
    // 44.1 kHz
    [
        69, 70, 87, 88, 104, 105, 121, 122, 139, 140, 174, 175, 208, 209, 243, 244,
        278, 279, 348, 349, 417, 418, 487, 488, 557, 558, 696, 697, 835, 836, 975, 976,
        1114, 1115, 1253, 1254, 1393, 1394,
    ],
    // 32 kHz
    [
        96, 96, 120, 120, 144, 144, 168, 168, 192, 192, 240, 240, 288, 288, 336, 336,
        384, 384, 480, 480, 576, 576, 672, 672, 768, 768, 960, 960, 1152, 1152, 1344, 1344,
        1536, 1536, 1728, 1728, 1920, 1920,
    ],
];

/// Full-bandwidth channel count by `acmod` (`0..=7`).
pub const ACMOD_NFBWCHANS: [u8; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// Maps `(acmod, lfeon)` to a [`SpeakerMask`].
#[must_use]
pub const fn speaker_mask_from_acmod(acmod: u8, lfeon: bool) -> SpeakerMask {
    let base = match acmod {
        0 => SpeakerMask::FL | SpeakerMask::FR, // 1+1 dual mono
        1 => SpeakerMask::FC,                   // 1/0 C
        2 => SpeakerMask::FL | SpeakerMask::FR, // 2/0 L, R
        3 => SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::FC,
        4 => SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::BL,
        5 => SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::FC | SpeakerMask::BL,
        6 => SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::BL | SpeakerMask::BR,
        _ => {
            SpeakerMask::FL | SpeakerMask::FR | SpeakerMask::FC | SpeakerMask::BL | SpeakerMask::BR
        }
    };
    SpeakerMask(if lfeon { base | SpeakerMask::LFE } else { base })
}

/// E-AC-3 stream type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamType {
    /// Independent substream (`strmtyp == 0`).
    Independent,
    /// Dependent substream (`strmtyp == 1`).
    Dependent,
    /// Dual-independent (`strmtyp == 2`).
    DualIndependent,
    /// Reserved (`strmtyp == 3`).
    Reserved,
}

/// Parsed AC-3 or E-AC-3 frame header (BSI).
#[derive(Clone, Debug, PartialEq)]
pub struct Ac3FrameHeader {
    /// `true` when `bsid >= 10` (E-AC-3 / Annex E).
    pub is_eac3: bool,
    /// Stream type (E-AC-3).
    pub strmtyp: StreamType,
    /// Substream id (`0..8`, `p1_048`).
    pub substream_id: u8,
    /// Total frame size in bytes.
    pub frame_bytes: usize,
    /// Sample rate in Hz (`48000`, `44100`, `32000`, or half-rate for `fscod2`).
    pub sample_rate: u32,
    /// Bitstream ID (`0..=8` AC-3, `10..=16` E-AC-3).
    pub bsid: u8,
    /// Audio coding mode (`0..=7`).
    pub acmod: u8,
    /// LFE channel present.
    pub lfeon: bool,
    /// Number of full-bandwidth channels (`1..=5`).
    pub nfbwchans: u8,
    /// Total channels (`nfbwchans + lfeon`).
    pub channels: u8,
    /// Number of audio blocks in this frame (`6` for AC-3; `1, 2, 3, or 6` for E-AC-3).
    pub num_blocks: u8,
    /// Dialogue normalization (`dialnorm`). `dialnorm == 0` is explicitly kept as `Some(0)` per `p1_292`.
    pub dialnorm_db: Option<i8>,
    /// Dynamic range gain in dB if present in BSI/audblk.
    pub dynrng_db: Option<f32>,
    /// Bit offset where audio blocks (`audfrm`/`audblk`) begin.
    pub audio_data_bit_offset: usize,
    /// Codec profile classification.
    pub codec: AudioCodecProfile,
}

fn decode_err(detail: impl Into<String>) -> Error {
    Error::DecodeFailed {
        path: PathBuf::from("<ac3-stream>"),
        detail: detail.into(),
    }
}

/// Normalizes `0x770B` byte-swapped frames into `scratch` and returns a big-endian slice.
pub fn normalize_byte_order<'a>(pkt: &'a [u8], scratch: &'a mut Vec<u8>) -> Result<&'a [u8]> {
    if pkt.len() < 8 {
        return Err(decode_err(format!(
            "packet too short ({} bytes)",
            pkt.len()
        )));
    }
    let sync = u16::from_be_bytes([pkt[0], pkt[1]]);
    if sync == SYNCWORD_BE {
        Ok(pkt)
    } else if sync == SYNCWORD_LE {
        let even_len = pkt.len() & !1;
        scratch.resize(even_len, 0);
        for (dst, src) in scratch
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(pkt[..even_len].as_chunks::<2>().0.iter())
        {
            dst[0] = src[1];
            dst[1] = src[0];
        }
        Ok(scratch.as_slice())
    } else {
        Err(decode_err(format!("invalid AC-3 syncword 0x{sync:04X}")))
    }
}

/// Parses AC-3 or E-AC-3 syncinfo + BSI and validates CRC-16 on AC-3 frames.
pub fn parse_frame_header(frame: &[u8]) -> Result<Ac3FrameHeader> {
    if frame.len() < 8 {
        return Err(decode_err("truncated AC-3 frame"));
    }
    let sync = u16::from_be_bytes([frame[0], frame[1]]);
    if sync != SYNCWORD_BE {
        return Err(decode_err(format!(
            "expected syncword 0x0B77, got 0x{sync:04X}"
        )));
    }

    let bsid = frame[5] >> 3;
    if bsid <= 8 {
        parse_ac3_header(frame, bsid)
    } else if (10..=16).contains(&bsid) {
        parse_eac3_header(frame, bsid)
    } else {
        Err(decode_err(format!("unsupported AC-3 bsid {bsid}")))
    }
}

fn parse_ac3_header(frame: &[u8], bsid: u8) -> Result<Ac3FrameHeader> {
    let fscod = (frame[4] >> 6) as usize;
    let frmsizecod = (frame[4] & 0x3F) as usize;
    if fscod >= 3 || frmsizecod >= 38 {
        return Err(decode_err(format!(
            "invalid fscod={fscod} or frmsizecod={frmsizecod}"
        )));
    }
    let frame_words = usize::from(AC3_FRAME_SIZE_WORDS[fscod][frmsizecod]);
    let frame_bytes = frame_words * 2;
    if frame.len() < frame_bytes {
        return Err(decode_err(format!(
            "truncated AC-3 frame: have {} bytes, need {frame_bytes}",
            frame.len()
        )));
    }

    // Verify crc1 over 5/8 of the frame (bytes 4..crc1_end) and crc2 over full frame.
    let crc1_words = (frame_words >> 1) + (frame_words >> 3);
    let crc1_end = crc1_words * 2;
    let expected_crc1 = u16::from_be_bytes([frame[2], frame[3]]);
    if crc1_end <= frame_bytes && crc16_a52(&frame[4..crc1_end], 0) != expected_crc1 {
        return Err(decode_err("AC-3 crc1 mismatch"));
    }
    if crc16_a52(&frame[2..frame_bytes], 0) != 0 {
        return Err(decode_err("AC-3 crc2 mismatch"));
    }

    let sample_rate = match fscod {
        0 => 48_000,
        1 => 44_100,
        _ => 32_000,
    };

    let mut r = MsbBitReader::new(&frame[..frame_bytes]);
    let _sync = r.read_bits(16);
    let _crc1 = r.read_bits(16);
    let _fscod_b = r.read_bits(2);
    let _frmsizecod_b = r.read_bits(6);
    let _bsid_b = r.read_bits(5);
    let _bsmod = r.read_bits(3);
    let acmod = r.read_bits(3).unwrap_or(2) as u8;
    if (acmod & 1) != 0 && acmod != 1 {
        let _cmixlev = r.read_bits(2);
    }
    if (acmod & 4) != 0 {
        let _surmixlev = r.read_bits(2);
    }
    if acmod == 2 {
        let _dsurmod = r.read_bits(2);
    }
    let lfeon = r.read_bits(1).unwrap_or(0) != 0;
    let dialnorm_raw = r.read_bits(5).unwrap_or(0) as i8;
    // Explicit A/52 reserved handling for dialnorm == 0 (`p1_292`).
    let dialnorm_db = if dialnorm_raw == 0 {
        Some(0)
    } else {
        Some(-dialnorm_raw)
    };

    if r.read_bits(1).unwrap_or(0) != 0 {
        let _compr = r.read_bits(8);
    }
    if r.read_bits(1).unwrap_or(0) != 0 {
        let _langcod = r.read_bits(8);
    }
    if r.read_bits(1).unwrap_or(0) != 0 {
        let _mixlevel = r.read_bits(5);
        let _roomtyp = r.read_bits(2);
    }
    if acmod == 0 {
        let _dialnorm2 = r.read_bits(5);
        if r.read_bits(1).unwrap_or(0) != 0 {
            let _compr2 = r.read_bits(8);
        }
        if r.read_bits(1).unwrap_or(0) != 0 {
            let _langcod2 = r.read_bits(8);
        }
        if r.read_bits(1).unwrap_or(0) != 0 {
            let _mixlevel2 = r.read_bits(5);
            let _roomtyp2 = r.read_bits(2);
        }
    }
    let _copyrightb = r.read_bits(1);
    let _origbs = r.read_bits(1);
    let timecod1e = r.read_bits(1).unwrap_or(0) != 0;
    if timecod1e {
        let _ = r.read_bits(14);
    }
    let timecod2e = r.read_bits(1).unwrap_or(0) != 0;
    if timecod2e {
        let _ = r.read_bits(14);
    }
    if r.read_bits(1).unwrap_or(0) != 0 {
        let addbsil = r.read_bits(6).unwrap_or(0) as usize;
        r.skip_bits((addbsil + 1) * 8);
    }

    let nfbwchans = ACMOD_NFBWCHANS[usize::from(acmod)];
    let channels = nfbwchans + u8::from(lfeon);
    let total_bits = frame_bytes * 8;
    let audio_data_bit_offset = total_bits.saturating_sub(r.bits_remaining());

    Ok(Ac3FrameHeader {
        is_eac3: false,
        strmtyp: StreamType::Independent,
        substream_id: 0,
        frame_bytes,
        sample_rate,
        bsid,
        acmod,
        lfeon,
        nfbwchans,
        channels,
        num_blocks: 6,
        dialnorm_db,
        dynrng_db: None,
        audio_data_bit_offset,
        codec: AudioCodecProfile::Ac3,
    })
}

fn parse_eac3_header(frame: &[u8], bsid: u8) -> Result<Ac3FrameHeader> {
    let mut r = MsbBitReader::new(frame);
    let _sync = r.read_bits(16);
    let strmtyp_raw = r.read_bits(2).unwrap_or(0) as u8;
    let strmtyp = match strmtyp_raw {
        0 => StreamType::Independent,
        1 => StreamType::Dependent,
        2 => StreamType::DualIndependent,
        _ => StreamType::Reserved,
    };
    let substream_id = r.read_bits(3).unwrap_or(0) as u8;
    if usize::from(substream_id) >= MAX_SUBSTREAMS {
        return Err(decode_err(format!(
            "substream_id {substream_id} exceeds max {MAX_SUBSTREAMS}"
        )));
    }
    let frmsiz = r.read_bits(11).unwrap_or(0) as usize;
    let frame_bytes = (frmsiz + 1) * 2;
    if frame.len() < frame_bytes {
        return Err(decode_err(format!(
            "truncated E-AC-3 frame: have {} bytes, need {frame_bytes}",
            frame.len()
        )));
    }

    let fscod = r.read_bits(2).unwrap_or(0) as u8;
    let (sample_rate, num_blocks) = if fscod == 3 {
        let fscod2 = r.read_bits(2).unwrap_or(0);
        let sr = match fscod2 {
            0 => 24_000,
            1 => 22_050,
            2 => 16_000,
            _ => {
                return Err(decode_err("invalid E-AC-3 fscod2 == 3"));
            }
        };
        (sr, 6u8)
    } else {
        let sr = match fscod {
            0 => 48_000,
            1 => 44_100,
            _ => 32_000,
        };
        let numblkscod = r.read_bits(2).unwrap_or(3);
        let nb = match numblkscod {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => 6,
        };
        (sr, nb)
    };

    let acmod = r.read_bits(3).unwrap_or(2) as u8;
    let lfeon = r.read_bits(1).unwrap_or(0) != 0;
    let _bsid_b = r.read_bits(5);
    let dialnorm_raw = r.read_bits(5).unwrap_or(0) as i8;
    let dialnorm_db = if dialnorm_raw == 0 {
        Some(0)
    } else {
        Some(-dialnorm_raw)
    };

    if r.read_bits(1).unwrap_or(0) != 0 {
        let _compr = r.read_bits(8);
    }
    if acmod == 0 {
        let _dialnorm2 = r.read_bits(5);
        if r.read_bits(1).unwrap_or(0) != 0 {
            let _compr2 = r.read_bits(8);
        }
    }
    if strmtyp == StreamType::Dependent && r.read_bits(1).unwrap_or(0) != 0 {
        let _chanmap = r.read_bits(16);
    }
    if r.read_bits(1).unwrap_or(0) != 0 {
        // mixmdate
        if acmod > 2 {
            let _dmixmod = r.read_bits(2);
        }
        if (acmod & 1) != 0 && acmod > 2 {
            let _ltrtcmixlev = r.read_bits(3);
            let _lorocmixlev = r.read_bits(3);
        }
        if (acmod & 4) != 0 {
            let _ltrtsurmixlev = r.read_bits(3);
            let _lorosurmixlev = r.read_bits(3);
        }
        if lfeon && r.read_bits(1).unwrap_or(0) != 0 {
            let _lfemixlevcod = r.read_bits(5);
        }
        if strmtyp == StreamType::Independent {
            if r.read_bits(1).unwrap_or(0) != 0 {
                let _pgmscl = r.read_bits(6);
            }
            if acmod == 0 && r.read_bits(1).unwrap_or(0) != 0 {
                let _pgmscl2 = r.read_bits(6);
            }
            if r.read_bits(1).unwrap_or(0) != 0 {
                let _extpgmscl = r.read_bits(6);
            }
            let mixdef = r.read_bits(2).unwrap_or(0);
            if mixdef == 1 {
                let _ = r.read_bits(5);
            } else if mixdef == 2 {
                let _ = r.read_bits(12);
            } else if mixdef == 3 {
                let mixdeflen = r.read_bits(5).unwrap_or(0) as usize;
                r.skip_bits((mixdeflen + 2) * 8);
            }
            if acmod < 2 {
                if r.read_bits(1).unwrap_or(0) != 0 {
                    let _ = r.read_bits(14);
                }
                if acmod == 0 && r.read_bits(1).unwrap_or(0) != 0 {
                    let _ = r.read_bits(14);
                }
            }
            if r.read_bits(1).unwrap_or(0) != 0 {
                if num_blocks == 1 {
                    let _ = r.read_bits(5);
                } else {
                    for _ in 0..num_blocks {
                        if r.read_bits(1).unwrap_or(0) != 0 {
                            let _ = r.read_bits(5);
                        }
                    }
                }
            }
        }
    }
    if r.read_bits(1).unwrap_or(0) != 0 {
        // infomdate
        let _bsmod = r.read_bits(3);
        let _copyrightb = r.read_bits(1);
        let _origbs = r.read_bits(1);
        if acmod == 2 {
            let _dsurmod = r.read_bits(2);
            let _dheadphonmod = r.read_bits(2);
        }
        if acmod >= 6 {
            let _dsurexmod = r.read_bits(2);
        }
        if r.read_bits(1).unwrap_or(0) != 0 {
            let _ = r.read_bits(8);
        }
        if acmod == 0 && r.read_bits(1).unwrap_or(0) != 0 {
            let _ = r.read_bits(8);
        }
        if fscod < 3 {
            let _ = r.read_bits(1);
        }
    }
    if strmtyp == StreamType::Independent && num_blocks != 6 {
        let _convsnroffst = r.read_bits(1);
    }
    if strmtyp == StreamType::Independent && acmod == 7 && num_blocks == 6 {
        let _blkid = r.read_bits(1);
    }
    if r.read_bits(1).unwrap_or(0) != 0 {
        let addbsil = r.read_bits(6).unwrap_or(0) as usize;
        r.skip_bits((addbsil + 1) * 8);
    }

    let nfbwchans = ACMOD_NFBWCHANS[usize::from(acmod)];
    let channels = nfbwchans + u8::from(lfeon);
    let total_bits = frame.len() * 8;
    let audio_data_bit_offset = total_bits.saturating_sub(r.bits_remaining());

    Ok(Ac3FrameHeader {
        is_eac3: true,
        strmtyp,
        substream_id,
        frame_bytes,
        sample_rate,
        bsid,
        acmod,
        lfeon,
        nfbwchans,
        channels,
        num_blocks,
        dialnorm_db,
        dynrng_db: None,
        audio_data_bit_offset,
        codec: AudioCodecProfile::Eac3,
    })
}
